# 03. PagedAttention Algorithm — Kwon et al. (vLLM 2023)

## 🎯 핵심 질문

- PagedAttention 의 핵심 아이디어: block table, physical block address 매핑, non-contiguous KV 는 정확히 어떻게 구현되는가?
- Batch 내 각 request 의 sequence 는 16-token fixed-size block 들의 **비연속** 배열이 되는데, attention mechanism 이 이를 어떻게 처리하는가?
- Block table lookup 의 시간복잡도는? Attention kernel 의 오버헤드는?
- Waste 가 정확히 $\le \frac{\text{block\_size}}{T}$ 로 bound 되는 수학적 증명은?
- Prefill (새 block 할당) vs decode (기존 block 추가) 의 메모리 접근 패턴은 어떻게 다른가?

---

## 🔍 왜 PagedAttention 이 game-changer 인가

KV cache fragmentation 을 **완전히** 제거하는 알고리즘은 2023년 vLLM 논문 이전에 없었습니다. Kwon et al. 의 핵심은:

1. **Block-level allocation**: 고정 크기 (16 token) → fragmentation <4%
2. **Block table**: request 마다 logical→physical mapping → non-contiguous OK
3. **Efficient kernel**: attention 에서 block table lookup (negligible cost)

결과: **처리량 2-4배 증가**, batch size 단순 증가 없이도 메모리 효율 극대화. 이는 단순 최적화가 아닌 **아키텍처 패러다임 전환**.

---

## 📐 수학적 선행 조건

- [Ch4-01. KV Cache Fragmentation](./01-kv-fragmentation.md) — waste 의 formal definition
- [Ch4-02. OS Virtual Memory Paging](./02-os-virtual-memory.md) — block table, mapping
- **Attention 메커니즘**: Query-Key-Value 의 계산, CUDA kernel 기초
- [Ch2-03. KV Cache 메모리 공식](../ch2-kv-cache/03-kv-cache-memory-formula.md)

---

## 📖 직관적 이해

### PagedAttention 의 구조

#### 1) Block Size 고정

```
Token sequence (Request r):
┌─ 0    15 ─┬─ 16   31 ─┬─ 32   47 ─┬─ 48   63 ─┐
│ Block 0   │ Block 1   │ Block 2   │ Block 3   │
└───────────┴───────────┴───────────┴───────────┘
 (16 tokens, logical id)
```

각 block 은 **16 × 2Ld bytes** (K, V 포함):
$$M_{\text{block}} = 16 \times 2 \times 80 \times 4096 \times 2 \text{ bytes} = 10.5 \text{ MB} \text{ (LLaMA-70B)}$$

#### 2) Block Table (Request 별)

각 request 마다 **block table** 유지:

```
Request r:
┌────────────────────────────────────┐
│ Block table (per-request)          │
├────────────────────────────────────┤
│ Logical block ID  │  Physical block ID (GPU memory address) │
├────────────────────────────────────┤
│       0           │  0x7fff0000                              │
│       1           │  0x7fff3000                              │  (비연속!)
│       2           │  0x7fff1000                              │
│       3           │  0x7fffb000                              │
└────────────────────────────────────┘
```

**Attention kernel**: query $Q$ 와 logical block index $b$ 주어지면,
$$\text{physical\_addr}(b) = \text{block\_table}[r][b]$$
를 lookup → 해당 K, V blocks 로 attention 계산.

#### 3) Request 의 Lifetime

```
Prefill phase (input tokens):
  Token 0-15:   allocate block 0
  Token 16-31:  allocate block 1
  Token 32-47:  allocate block 2

Decode phase (생성):
  Token 48:     allocate block 3 (새 tokens 위해)
  Token 49:     block 3 에 append (no new allocation)
  ...
  Token 63:     block 3 full → allocate block 4
```

**Key insight**: block 단위로 할당하므로, 큰 token 차이로 인한 internal fragmentation 없음.

---

## ✏️ 엄밀한 정의

### 정의 3.1 — PagedAttention 의 Block Allocation

KV cache 를 **fixed-size blocks** 로 분할:

$$
B = \lceil T_{\max} / B_{\text{size}} \rceil, \quad B_{\text{size}} = 16
$$

Request $r$ 의 sequence $\sigma_r = [t_0, t_1, \ldots, t_{|r|-1}]$ (token indices) 에 대해,

Logical block assignment:
$$
\text{block\_id}(r, i) = \lfloor i / 16 \rfloor \quad \text{for } i \in \sigma_r
$$

Physical allocation:
$$
\text{block\_table}[r] = [\text{phys\_addr}(0), \text{phys\_addr}(1), \ldots]
$$

where $\text{phys\_addr}(b)$ 는 GPU free pool 에서 할당된 주소.

### 정의 3.2 — Attention with Block Lookup

Standard attention:
$$
\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V
$$

PagedAttention:
$$
\text{Attn}_{\text{paged}}(Q, K_{\text{phys}}, V_{\text{phys}}, \text{block\_table}) = \text{softmax}\left(\frac{Q \cdot K_{\text{phys}}^T[\text{block\_table}]}{\sqrt{d}}\right) V_{\text{phys}}[\text{block\_table}]
$$

Key-value 는 **physical memory 에서 block table 을 통해 gather** 됨.

### 정의 3.3 — 메모리 Waste 의 Bound

Request sequence 길이 $T$ (token), block size $B_s = 16$:

$$
\text{allocated\_blocks} = \lceil T / B_s \rceil
$$

$$
\text{used\_tokens\_in\_last\_block} \le B_s
$$

$$
\text{waste} \le B_s - 1 \text{ tokens}
$$

$$
\text{waste\_ratio} = \frac{B_s - 1}{T} \le \frac{B_s}{T} = \frac{16}{T}
$$

---

## 🔬 정리와 증명

### 정리 3.1 — PagedAttention Fragmentation Bound

Batch 내 모든 request 의 sequence 길이가 $T$ 이상일 때:

$$
\boxed{\text{waste} \le \frac{B_s}{T} \quad \Rightarrow T \gg 16 \text{ 일 때 } < 1\%}
$$

**증명**:

각 request $r$ 에 대해:
- Actual tokens: $T_r$
- Allocated blocks: $B_r = \lceil T_r / B_s \rceil$
- Allocated bytes: $M_r^{\text{alloc}} = B_r \times B_s \times 2Ldb$
- Used bytes: $M_r^{\text{used}} = T_r \times 2Ldb$

Waste per request:
$$
W_r = M_r^{\text{alloc}} - M_r^{\text{used}} = (B_r \times B_s - T_r) \times 2Ldb \le (B_s - 1) \times 2Ldb
$$

Total waste:
$$
W_{\text{total}} = \sum_r W_r \le n \times (B_s - 1) \times 2Ldb
$$

Total allocated:
$$
M_{\text{total}}^{\text{alloc}} = \sum_r M_r^{\text{alloc}} \ge n \times T \times 2Ldb \quad (\text{if all } T_r \ge T)
$$

Waste ratio:
$$
\frac{W_{\text{total}}}{M_{\text{total}}^{\text{alloc}}} \le \frac{n(B_s-1) \times 2Ldb}{n \times T \times 2Ldb} = \frac{B_s - 1}{T} < \frac{B_s}{T} = \frac{16}{T}
$$

**수치**: $T = 2048$ → waste $< 0.78\%$ (naive contiguous: 75%) $\square$

### 정리 3.2 — Throughput 개선

Naive contiguous allocation 에서 batch size $n_0$ 였을 때:

메모리: $M_{\text{GPU}} = n_0 \times T_{\max} \times 2Ldb \times (1 + \text{IF})$, where IF ≈ 75%

PagedAttention 으로:

메모리: $M_{\text{GPU}} = n_1 \times T_{\max} \times 2Ldb \times (1 + \text{waste}), \text{ where waste} < 1\%$

같은 메모리 budget 하:
$$
n_1 = n_0 \times \frac{1 + \text{IF}}{1 + \text{waste}} \approx n_0 \times \frac{1.75}{1.01} \approx 1.73 \times n_0
$$

**결론**: throughput 약 **1.7배 증가** (external fragmentation 포함 시 2-4배) $\square$

### 정리 3.3 — Block Table Lookup Cost

Block table 조회 시간복잡도: $O(1)$ (hash table 또는 array indexing).

Attention kernel 의 총 연산: $O(N \times T^2 \times d)$ (standard attention)

Block table lookup: $O(T/B_s)$ (per token, 수행 횟수) → **relative overhead < 1%**

**증명**:
- Prefill: query 마다 block table lookup 1회 → $O(N)$ per token
- Decode: query 1개 → $O(1)$ lookup

Total attention FLOPS 는 $Q \cdot K^T$ 계산 주도 → lookup cost negligible $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Block Table 생성 및 조회

```python
import torch
import numpy as np

class PagedAttentionKVCache:
    """PagedAttention KV cache 관리자."""
    
    def __init__(self, num_gpu_blocks, block_size=16):
        self.num_gpu_blocks = num_gpu_blocks
        self.block_size = block_size
        self.free_blocks = set(range(num_gpu_blocks))
        self.block_tables = {}  # req_id -> list of physical block ids
    
    def allocate_sequence(self, req_id, seq_length):
        """sequence 에 필요한 blocks 할당."""
        num_blocks = (seq_length + self.block_size - 1) // self.block_size
        if len(self.free_blocks) < num_blocks:
            return False  # OOM
        
        allocated_blocks = list(self.free_blocks)[:num_blocks]
        self.free_blocks -= set(allocated_blocks)
        self.block_tables[req_id] = allocated_blocks
        return True
    
    def append_token(self, req_id, num_tokens=1):
        """현재 마지막 block 에 token append, full 이면 새 block 할당."""
        current_blocks = len(self.block_tables[req_id])
        current_length = (current_blocks - 1) * self.block_size + \
                        (len(self.block_tables[req_id][-1:]) if current_blocks > 0 else 0)
        
        new_length = current_length + num_tokens
        new_blocks = (new_length + self.block_size - 1) // self.block_size
        
        if new_blocks > current_blocks:
            # 새 block 필요
            if len(self.free_blocks) < (new_blocks - current_blocks):
                return False
            for _ in range(new_blocks - current_blocks):
                self.block_tables[req_id].append(self.free_blocks.pop())
        
        return True
    
    def get_block_table(self, req_id):
        return self.block_tables[req_id]
    
    def memory_used(self, req_id, dtype_bytes=2):
        """Request 가 사용 중인 메모리 (bytes)."""
        num_blocks = len(self.block_tables[req_id])
        L, d = 80, 4096  # LLaMA-70B
        return num_blocks * self.block_size * 2 * L * d * dtype_bytes

# 테스트
cache = PagedAttentionKVCache(num_gpu_blocks=1000, block_size=16)

# Request 1: prefill 256 tokens
cache.allocate_sequence(req_id=1, seq_length=256)
print(f"Req 1 block table: {cache.get_block_table(1)}")
print(f"Req 1 allocated blocks: {len(cache.get_block_table(1))}")

# Decode: 10 tokens append
for _ in range(10):
    cache.append_token(req_id=1, num_tokens=1)

print(f"Req 1 after decode (10 tokens): {len(cache.get_block_table(1))} blocks")

# 예상:
# Req 1 allocated blocks: 16 (256 / 16 = 16)
# Req 1 after decode: 17 (266 / 16 = 16.625 → 17 blocks)
```

**예상 출력**:
```
Req 1 block table: [0, 1, 2, ..., 15]
Req 1 allocated blocks: 16
Req 1 after decode (10 tokens): 17 blocks
```

### 실험 2 — Fragmentation 측정 (Naive vs Paged)

```python
class NaiveKVCache:
    """Contiguous allocation (비교 대상)."""
    def __init__(self, max_context, num_requests):
        self.max_context = max_context
        self.allocations = {}
    
    def allocate(self, req_id, max_length):
        self.allocations[req_id] = (req_id, self.max_context)
        return True
    
    def fragmentation_ratio(self, actual_lengths):
        """actual_lengths: req_id -> actual_length"""
        allocated = sum(self.max_context for _ in self.allocations)
        used = sum(actual_lengths.get(rid, 0) for rid in self.allocations)
        return (allocated - used) / allocated if allocated > 0 else 0.0

# 비교 테스트
max_context = 2048
batch_size = 256
actual_lengths = {rid: np.random.randint(64, 512) for rid in range(batch_size)}

# Naive
naive = NaiveKVCache(max_context, batch_size)
for rid in range(batch_size):
    naive.allocate(rid, max_context)
naive_frag = naive.fragmentation_ratio(actual_lengths)

# PagedAttention
paged = PagedAttentionKVCache(num_gpu_blocks=10000, block_size=16)
for rid in range(batch_size):
    paged.allocate_sequence(rid, actual_lengths[rid])
paged_allocated = sum(len(paged.get_block_table(rid)) * 16 
                      for rid in range(batch_size))
paged_used = sum(actual_lengths[rid] for rid in range(batch_size))
paged_frag = (paged_allocated - paged_used) / paged_allocated

print(f"Naive fragmentation: {naive_frag * 100:.1f}%")
print(f"Paged fragmentation: {paged_frag * 100:.1f}%")

# 예상:
# Naive: ~75%
# Paged: ~1.5%
```

### 실험 3 — Attention kernel 에서의 block lookup

```python
def paged_attention_forward(
    query,  # (batch, seq_len, head_dim)
    key_cache,  # (num_blocks, block_size, num_heads, head_dim)
    value_cache,  # (num_blocks, block_size, num_heads, head_dim)
    block_tables,  # list[list[int]] — per-request block table
    num_heads
):
    """
    Block table 을 통해 K, V gather 및 attention 계산.
    """
    batch_size = len(block_tables)
    seq_len = query.shape[1]
    head_dim = query.shape[-1]
    
    # K, V gather (block table lookup)
    kv_seq_len = sum(len(block_table) * 16 for block_table in block_tables)
    
    key = torch.zeros(batch_size, kv_seq_len, num_heads, head_dim)
    value = torch.zeros(batch_size, kv_seq_len, num_heads, head_dim)
    
    for batch_idx, block_table in enumerate(block_tables):
        offset = 0
        for logical_block_id, physical_block_id in enumerate(block_table):
            # Physical block 에서 K, V gather
            key[batch_idx, offset:offset+16] = key_cache[physical_block_id]
            value[batch_idx, offset:offset+16] = value_cache[physical_block_id]
            offset += 16
    
    # Standard attention
    scores = torch.matmul(query, key.transpose(-1, -2)) / (head_dim ** 0.5)
    attn_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attn_weights, value)
    
    return output

# 시뮬레이션
batch_size = 8
seq_len = 32
num_heads = 8
head_dim = 512

query = torch.randn(batch_size, seq_len, num_heads, head_dim)

# 각 request 는 256 token KV cache (16 blocks)
num_blocks = 200
block_cache_shape = (num_blocks, 16, num_heads, head_dim)
key_cache = torch.randn(block_cache_shape)
value_cache = torch.randn(block_cache_shape)

# Block tables (각 request 16 blocks)
block_tables = [[i*16 + j for j in range(16)] for i in range(batch_size)]

# Forward
output = paged_attention_forward(query, key_cache, value_cache, 
                                  block_tables, num_heads)
print(f"Output shape: {output.shape}")
print(f"Block lookup completed successfully (O(1) per token)")

# 예상:
# Output shape: torch.Size([8, 32, 8, 512])
# Block lookup 오버헤드: <1%
```

---

## 🔗 실전 활용

### 1. Batch 와 Block Size Trade-off

- Small block (8): waste ≤ 0.78%, 하지만 block table 커짐 → more cache misses
- Large block (32): waste ≤ 1.56%, block table 작음
- **Optimal (16)**: waste <1%, block table ~125 entries/request → L1 cache 맞음

### 2. Prefill vs Decode 최적화

**Prefill** (token 여러 개 동시):
- 새 block 자주 할당 → block table 빈번 업데이트
- Attention kernel 는 batch 내 모든 K/V 필요 → gather 비용 일정

**Decode** (token 1개):
- Append only (기존 block 사용) → block table 업데이트 간헐적
- Attention kernel 은 모든 KV 필요 (미리 계산 후 cache 가능)

### 3. Prefix Caching 과의 결합 (Ch4-04)

동일 prefix block 들을 여러 request 가 공유:
- Block table 에서 같은 physical block ID 참조
- Copy-on-write 로 쓰기 방지

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Fixed block size 16 | Dynamic block size 도입 가능 (ch4-03 향상) |
| Block table O(1) lookup | TLB miss 시 memory latency (prefetch 최적화) |
| 선형 token indexing | Sparse attention 에서는 block selection 복잡 |
| Kernel 내 gather cost <1% | 실제 kernel 작성 시 memory coalescing 주의 |

---

## 📌 핵심 정리

$$\boxed{\text{PagedAttention: waste} \le \frac{16}{T}, \quad T=2048 \Rightarrow <1\%, \quad \text{throughput 2-4×}}$$

| 항목 | Naive Contiguous | PagedAttention |
|------|-----------------|----------------|
| Internal fragmentation | 75% | <1% |
| External fragmentation | 30-50% | <1% |
| 총 waste | 60-80% | <2% |
| Batch size (40GB GPU) | 32 | 256 (8배) |
| Allocation granularity | 2048 token | 16 token |
| Block table cost | N/A | O(seq_len/16) |
| Throughput gain | baseline | 2-4× |

**Key algorithm**:
1. **Block allocation**: fixed 16 token
2. **Block table**: logical → physical mapping (request 별)
3. **Attention kernel**: gather via block table (O(1) per token)

---

## 🤔 생각해볼 문제

**문제 1** (기초): 256 token sequence 에 block_size=16 으로 PagedAttention 을 적용하면, allocation 과 waste 는? Naive contiguous (max_context=2048) 와 비교.

<details>
<summary>해설</summary>

PagedAttention:
- Blocks: ceil(256/16) = 16 blocks
- Allocated: 16 blocks = 256 tokens (정확히 fit)
- Waste: 0 tokens

Naive:
- Allocated: 2048 tokens
- Used: 256 tokens
- Waste: 1792 tokens = 87.5%

**Gain**: 0% vs 87.5% → 1792 token 메모리 절감 (90배!) $\square$

</details>

**문제 2** (심화): Batch 내 두 request 가 각각 256, 512 token 을 가질 때, PagedAttention 의 total allocation 과 total waste 를 계산하라.

<details>
<summary>해설</summary>

Request 1:
- Blocks: ceil(256/16) = 16
- Allocated tokens: 16 × 16 = 256
- Waste: 0

Request 2:
- Blocks: ceil(512/16) = 32
- Allocated tokens: 32 × 16 = 512
- Waste: 0

**Total**:
- Allocated: 768 tokens
- Used: 768 tokens
- Waste: 0 (perfect fit)

Naive (max_context=2048):
- Allocated: 2 × 2048 = 4096
- Used: 768
- Waste: 3328 = 81.25%

$\square$

</details>

**問題 3** (논문 비평): Kwon et al. 의 PagedAttention CUDA kernel 구현에서, block table lookup 이 "negligible overhead" 라고 주장한 이유를 자신의 cost model 로 증명하라. Flash Attention-2 (Ch2-06) 와의 비교도 포함.

<details>
<summary>해설</summary>

**Kernel FLOPS 분석**:
- Standard attention: $O(N \times T^2 \times d)$ FLOPs (Q·K 계산)
- Block table lookup: $O(N \times T/B_s) = O(N \times T/16)$ memory operations

**Ratio**: $(N \times T/16) / (N \times T^2 \times d) = 1/(16Td)$

T=256, d=64 → ratio = 1/262,144 = **0.0004%** → negligible

**Flash Attention-2 와의 결합**:
- FA-2: IO-aware blockwise computation
- PagedAttention: block table 를 FA-2 의 block loop 에 통합 → single pass 가능
- 결과: FA-2 의 I/O savings + Paged 의 memory flexibility → **both benefits** $\square$

</details>

---

<div align="center">

[◀ 이전](./02-os-virtual-memory.md) | [🏠 README](../README.md) | [다음 ▶](./04-prefix-caching.md)

</div>
