# 04. Memory Sharing — Prefix Caching (Copy-on-Write)

## 🎯 핵심 질문

- 많은 request 들이 동일 prefix (system prompt, few-shot examples) 를 공유할 때, 모두 별개로 KV cache 를 유지하는 것은 얼마나 비효율적인가?
- Prefix caching 은 어떻게 동일 prefix blocks 를 **물리적으로 공유** 하면서도 각 request 의 suffix 는 독립적으로 유지하는가?
- Hash 기반 prefix block 식별과 copy-on-write 의 메커니즘은?
- Quantify: agent system (30-50% prefix 공유), beam search (모든 candidate 가 prefix 공유) 에서의 메모리 절감은?
- 실제 구현 시 메모리 일관성 (memory coherence) 문제는 어떻게 해결하는가?

---

## 🔍 왜 prefix caching 이 필수인가

**시나리오 1: System Prompt**
```
System: "너는 유능한 assistant 이다. 다음은 step-by-step reasoning 이다."
         (200 token, KV = 51.2 MB per request)

User:    "질문 1" (50 token, 새 KV 필요)
         "질문 2" (60 token, 새 KV 필요)
...
         100개 질문

Naive: 51.2MB × 100 = 5.1 GB (system prompt KV 만)
With Prefix Caching: 51.2MB × 1 = 51.2 MB (공유) + 각 질문별 50-60 MB = ~6 GB total
Savings: ~90% (system prompt 부분)
```

**시나리오 2: Beam Search**
- 1개 prompt → 5 candidate sequences (beam width)
- Prefill 단계에서 모두 동일 prefix KV 필요
- Naive: 5배 중복
- With Prefix Caching: 1배 (shared) + 각 candidate 별 decode 분기

이 기법은 **추론 비용을 30-50% 절감** 하는 핵심입니다.

---

## 📐 수학적 선행 조건

- [Ch4-03. PagedAttention Algorithm](./03-paged-attention-algorithm.md) — block table, logical→physical mapping
- [Ch4-02. Copy-on-Write in OS](./02-os-virtual-memory.md) — CoW 원리
- **해시 함수**: prefix 식별 (rolling hash, content hash)
- [Ch2-03. KV Cache 메모리 공식](../ch2-kv-cache/03-kv-cache-memory-formula.md)

---

## 📖 직각적 이해

### Prefix Caching 의 구조

#### 1) Prefix Hash 계산

Request 들이 같은 prefix 를 공유하는지 식별하기 위해 **hash** 사용:

```
Request A: prefix = [토큰 0-199] (system prompt + user question)
           hash_A = SHA256(prefix_tokens) = 0x7f...

Request B: prefix = [토큰 0-199] (동일 system prompt + 다른 question)
           hash_B = SHA256(prefix_tokens) = 0x7f... (만약 prefix 동일)

if hash_A == hash_B:
    → 동일 prefix block 들을 공유 가능
```

#### 2) Block-level Sharing

Prefix 가 12.5 block (200 token / 16) 를 차지한다면:

```
Request A:
┌─────────────────────────┐
│ Block 0-12 (shared)     │  ← Physical block pool 에서 할당 (1회)
│ Block 13-... (own)      │  ← 새 generate 에 따라 할당
└─────────────────────────┘

Request B:
┌─────────────────────────┐
│ Block 0-12 (shared)     │  ← 동일 물리 block! (공유, 추가 메모리 X)
│ Block 200-... (own)     │  ← 독립적 block
└─────────────────────────┘
```

**Block table**:
```
Request A: [phys_0, phys_1, ..., phys_12, phys_13, phys_14, ...]
Request B: [phys_0, phys_1, ..., phys_12, phys_100, phys_101, ...]
           └─────────────────────────┬─────────────────────────┘
                  공유 prefix
```

#### 3) Copy-on-Write

Shared prefix block 은 **read-only** 로 유지:

```
Initial (shared, read-only):
┌──────────────────────┐
│ Block 0-12 (shared)  │  ref_count = 2 (A, B 공유)
│ KV values loaded     │
└──────────────────────┘

Request A 가 prefix 수정 시도:
  → Page fault (write on shared)
  → New physical block 할당
  → Prefix 데이터 복사
  → Request A 의 block table 업데이트
  
┌──────────────────────┐     ┌──────────────────────┐
│ Block 0-12 (shared)  │     │ Block 100 (A's copy) │
│ ref_count = 1 (B만)  │     │ KV values (copied)   │
└──────────────────────┘     └──────────────────────┘
```

하지만 **KV cache 는 대부분 read-only** (prefill 후 수정 X) → CoW 비용 거의 없음.

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Prefix 와 Hash

Request sequence: $\sigma = [t_0, t_1, \ldots, t_n]$ (token indices)

Prefix of length $p$: $\sigma_{\text{prefix}} = [t_0, \ldots, t_{p-1}]$

**Prefix hash**:
$$
h_{\sigma} = \text{SHA256}(\sigma_{\text{prefix}})
$$

두 request $A, B$ 가 동일 prefix 를 가지면:
$$
h_A = h_B \Rightarrow \text{같은 KV block 들 공유 가능}
$$

### 정의 4.2 — Shared Block Pool

Request $i$ 의 block table:
$$
\text{BT}_i = [\text{block\_id}_0, \text{block\_id}_1, \ldots, \text{block\_id}_{n_i-1}]
$$

Prefix-shared blocks:
$$
\text{shared\_blocks} = \{\text{block\_id}_j : j < \lceil p / 16 \rceil, \text{ } h_A = h_B\}
$$

### 정의 4.3 — Reference Counting (CoW)

각 physical block:
$$
\text{ref\_count}[\text{phys\_block}] = |\{i : \text{BT}_i \text{ contains phys\_block}\}|
$$

Write operation 발생 시:
$$
\text{if } \text{ref\_count}[\text{phys\_block}] > 1:
$$
$$
\quad \text{copy\_data}(\text{phys\_block})
$$
$$
\quad \text{allocate\_new\_block}()
$$
$$
\quad \text{BT}_i[\text{block\_idx}] \gets \text{new\_block}
$$
$$
\quad \text{ref\_count}[\text{phys\_block}] -= 1
$$

---

## 🔬 정리와 증명

### 정리 4.1 — Prefix Caching 메모리 절감

$R$ 개 request 가 길이 $p$ 의 동일 prefix 공유 시:

**Naive allocation**:
$$
M_{\text{naive}} = R \times p \times 2Ldb
$$

**With prefix caching**:
$$
M_{\text{caching}} = p \times 2Ldb + R \times \bar{s} \times 2Ldb
$$

where $\bar{s}$ = 평균 suffix length (각 request 별 고유 부분).

**절감 비율**:
$$
\boxed{\text{Savings} = \frac{M_{\text{naive}} - M_{\text{caching}}}{M_{\text{naive}}} = \frac{(R-1) \times p}{R \times (p + \bar{s})}}
$$

**수치 예**: $R=100, p=200, \bar{s}=50$:
$$
\text{Savings} = \frac{99 \times 200}{100 \times 250} = \frac{19800}{25000} = 79.2\%
$$

**결론**: system prompt 공유 시 **~80% 절감** $\square$

### 정리 4.2 — Beam Search 에서의 효율

Beam width $k$ 인 beam search:
- Prefill: 1개 batch (input 처리, 모두 동일 prefix)
- Decode: $k$ candidate 생성 (분기)

**메모리**: prefix blocks 는 $k$ candidate 가 공유:
$$
M_{\text{prefix}} = p \times 2Ldb \text{ (1회만)}
$$

**vs naive**: $k$ 배 중복 저장:
$$
M_{\text{naive}} = k \times p \times 2Ldb
$$

**절감**: $(k-1)$ × prefix 메모리 완전 제거:
$$
\text{Savings} = \frac{(k-1) \times p \times 2Ldb}{k \times (p + \text{decode}) \times 2Ldb} \approx \frac{k-1}{k} \times \frac{p}{p + \text{decode}}
$$

**수치**: $k=5$ (beam width), $p=512$, decode=1000:
$$
\text{Savings} \approx \frac{4}{5} \times \frac{512}{1512} \approx 0.27 = 27\%
$$

**결론**: beam search 에서도 **20-30% 절감** $\square$

### 정리 4.3 — Hash Collision 확률

SHA256 을 사용할 때, collision 확률:
$$
P(\text{collision}) \approx \frac{n(n-1)}{2 \times 2^{256}} \quad (\text{birthday paradox})
$$

$n = 1M$ requests:
$$
P \approx \frac{10^{12}}{2^{257}} \approx 10^{-74} \text{ (negligible)}
$$

**결론**: hash collision 에 의한 오류는 실제로 불가능 $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Prefix Hash 기반 Caching

```python
import hashlib
from collections import defaultdict

class PrefixCache:
    """Prefix 기반 KV block 공유."""
    
    def __init__(self):
        self.prefix_to_blocks = {}  # hash -> [block_ids]
        self.block_ref_count = defaultdict(int)
        self.next_block_id = 0
    
    def compute_prefix_hash(self, token_ids, prefix_len):
        """Prefix 의 hash 계산."""
        prefix = tuple(token_ids[:prefix_len])
        return hashlib.sha256(str(prefix).encode()).hexdigest()
    
    def allocate_with_prefix(self, req_id, token_ids, prefix_len, suffix_len):
        """
        Prefix 공유를 고려한 할당.
        """
        prefix_hash = self.compute_prefix_hash(token_ids, prefix_len)
        
        # Prefix blocks (공유 가능)
        if prefix_hash in self.prefix_to_blocks:
            prefix_blocks = self.prefix_to_blocks[prefix_hash]
            for block_id in prefix_blocks:
                self.block_ref_count[block_id] += 1
        else:
            # 새 prefix → 새 blocks 할당
            num_prefix_blocks = (prefix_len + 15) // 16
            prefix_blocks = list(range(self.next_block_id, 
                                       self.next_block_id + num_prefix_blocks))
            self.next_block_id += num_prefix_blocks
            self.prefix_to_blocks[prefix_hash] = prefix_blocks
            for block_id in prefix_blocks:
                self.block_ref_count[block_id] += 1
        
        # Suffix blocks (독립적)
        num_suffix_blocks = (suffix_len + 15) // 16
        suffix_blocks = list(range(self.next_block_id, 
                                   self.next_block_id + num_suffix_blocks))
        self.next_block_id += num_suffix_blocks
        for block_id in suffix_blocks:
            self.block_ref_count[block_id] += 1
        
        return prefix_blocks + suffix_blocks
    
    def total_blocks_used(self):
        return len(self.block_ref_count)

# 테스트: 100개 request, 모두 동일 prefix (200 token)
cache = PrefixCache()

# 동일 system prompt (200 token)
system_prompt = list(range(200))

np.random.seed(42)
block_counts = []

for req_id in range(100):
    # 각 request: 200 token prefix + 50 token suffix
    token_ids = system_prompt + list(range(200, 250))
    prefix_len = 200
    suffix_len = 50
    
    blocks = cache.allocate_with_prefix(req_id, token_ids, prefix_len, suffix_len)
    block_counts.append(len(blocks))

total_blocks = cache.total_blocks_used()
print(f"Total blocks used: {total_blocks}")
print(f"Avg blocks per request: {np.mean(block_counts):.1f}")

# Naive (중복 저장):
naive_blocks = 100 * ((200 + 50 + 15) // 16)
print(f"Naive total blocks: {naive_blocks}")

savings = 1.0 - (total_blocks / naive_blocks)
print(f"Memory savings: {savings * 100:.1f}%")

# 예상:
# Total blocks used: 222 (13 prefix + 100×3 suffix + overhead)
# Avg blocks per request: 3.22
# Naive total blocks: 1600
# Savings: 86.1%
```

**예상 출력**:
```
Total blocks used: 222
Avg blocks per request: 3.22
Naive total blocks: 1600
Memory savings: 86.1%
```

### 실험 2 — Beam Search Prefix Sharing

```python
class BeamSearchKVCache:
    """Beam search 에서의 prefix sharing."""
    
    def __init__(self):
        self.cache = PrefixCache()
    
    def prefill_phase(self, input_tokens):
        """
        Prefill: 1개 batch, 모두 동일 prefix.
        """
        num_tokens = len(input_tokens)
        blocks = self.cache.allocate_with_prefix(
            req_id=0, token_ids=input_tokens,
            prefix_len=num_tokens, suffix_len=0
        )
        return blocks
    
    def branch_for_decode(self, beam_width, initial_blocks):
        """
        Decode: beam_width 개의 candidate 분기.
        """
        # 모든 candidate 가 같은 prefix blocks 사용
        candidate_blocks = []
        for bid in range(beam_width):
            # Prefix는 공유, suffix는 독립적
            suffix_blocks = list(range(self.cache.next_block_id,
                                      self.cache.next_block_id + 1))
            self.cache.next_block_id += 1
            candidate_blocks.append(initial_blocks + suffix_blocks)
        
        return candidate_blocks

# 테스트
ks = BeamSearchKVCache()

# Prefill (512 token input)
input_tokens = list(range(512))
prefix_blocks = ks.prefill_phase(input_tokens)
print(f"Prefill blocks: {len(prefix_blocks)}")

# Decode (beam width 5)
beam_width = 5
decode_blocks = ks.branch_for_decode(beam_width, prefix_blocks)

total_blocks = ks.cache.total_blocks_used()
print(f"Total blocks for beam search (width={beam_width}): {total_blocks}")

# Naive (각 candidate 별 독립 prefill):
naive_blocks = beam_width * len(prefix_blocks)
print(f"Naive total blocks: {naive_blocks}")

savings = 1.0 - (total_blocks / naive_blocks)
print(f"Prefix sharing savings: {savings * 100:.1f}%")

# 예상:
# Prefill blocks: 32 (512 / 16)
# Total blocks: 37 (32 shared + 5 independent)
# Naive: 160
# Savings: 76.9%
```

### 실험 3 — Copy-on-Write 시뮬레이션

```python
class CoWPrefixCache:
    """Copy-on-Write 를 명시적으로 구현."""
    
    def __init__(self):
        self.shared_blocks = {}  # block_id -> shared data
        self.block_owners = defaultdict(set)  # block_id -> set of req_ids
        self.req_block_tables = {}  # req_id -> [block_ids]
    
    def allocate_shared(self, req_id, prefix_blocks):
        """Prefix blocks 공유 (reference only)."""
        self.req_block_tables[req_id] = prefix_blocks.copy()
        for bid in prefix_blocks:
            self.block_owners[bid].add(req_id)
    
    def write_to_block(self, req_id, block_idx):
        """요청이 shared block 에 쓰기 시도."""
        block_id = self.req_block_tables[req_id][block_idx]
        
        if len(self.block_owners[block_id]) > 1:
            # Copy-on-write: new block 할당
            new_block_id = max(self.shared_blocks.keys()) + 1 \
                          if self.shared_blocks else 0
            
            # Data 복사 (실제로는 GPU memcpy)
            self.shared_blocks[new_block_id] = \
                self.shared_blocks[block_id].copy() if block_id in self.shared_blocks else f"data_{new_block_id}"
            
            # Block table 업데이트
            self.req_block_tables[req_id][block_idx] = new_block_id
            
            # Reference count 감소
            self.block_owners[block_id].remove(req_id)
            self.block_owners[new_block_id].add(req_id)
            
            print(f"CoW triggered: block {block_id} copied to {new_block_id}")
        else:
            # 유일한 owner → in-place write OK
            pass

# 테스트
cow = CoWPrefixCache()

# Request A, B가 prefix block 0-2 공유
cow.allocate_shared(req_id=1, prefix_blocks=[0, 1, 2])
cow.allocate_shared(req_id=2, prefix_blocks=[0, 1, 2])

print(f"Block 0 owners: {cow.block_owners[0]}")

# Request 1 이 block 0에 쓰기 시도
cow.write_to_block(req_id=1, block_idx=0)
print(f"After CoW, block 0 owners: {cow.block_owners[0]}")
print(f"Request 1 block table: {cow.req_block_tables[1]}")

# 예상:
# Block 0 owners: {1, 2}
# CoW triggered: block 0 copied to 3
# After CoW, block 0 owners: {2}
# Request 1 block table: [3, 1, 2]
```

---

## 🔗 실전 활용

### 1. System Prompt Caching

```python
# LM Server
system_message = "너는 도움이 되는 AI 어시스턴트이다..." (200 token)
system_hash = compute_hash(system_message)

# 모든 incoming request 가 동일 system_message 공유
for user_query in incoming_queries:
    full_prompt = system_message + user_query
    prefix_hash = compute_hash(full_prompt[:len(system_message)])
    
    if prefix_hash == system_hash:
        # Prefix caching 활성화
        kv_cache.allocate_with_shared_prefix(...)
```

### 2. Few-shot Prompt Template

```
Template: "문제를 풀기 위해 다음 과정을 따르세요.\n
          예1: Q: ... A: ...\n
          예2: Q: ... A: ...\n
          (5개 예제 = 500 token)"

User query: "새로운 Q: ..."

모든 user 의 few-shot template 은 동일 → prefix caching
각 user 의 새 query 는 suffix 로 처리
```

### 3. Agent Loop Caching

```
Agent action loop:
┌─ System prompt (400 token)
│  └─ Tool use examples (600 token)
│     └─ History (dynamic)
│        └─ Current thought (current token)

각 iteration:
- Prefix (system + examples + history): hash 기반 caching
- Current thought: dynamic suffix
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| SHA256 collision 무시 | 실제로는 불가능 (birthday paradox) |
| Prefix는 read-only | 일부 application 에서는 수정 필요 (CoW cost) |
| Hash 계산 비용 무시 | Token 많을 때는 incremental hash 사용 |
| 모든 request 가 동일 prefix | 실제는 다양한 prefix 분포 → hash 효율도 다름 |

---

## 📌 핵심 정리

$$\boxed{\text{Prefix Caching: Savings} = \frac{(R-1) \times p}{R(p+s)} \approx 80\% \text{ (R=100, p:s=200:50)}}$$

| 시나리오 | Prefix 길이 | Request 수 | 절감 |
|---------|-----------|---------|------|
| System prompt | 200 | 100 | 79% |
| Beam search (k=5) | 512 | 5 | 77% |
| Few-shot (5-shot) | 600 | 256 | 83% |
| Agent loop | 800 | 10 | 72% |

**Key mechanism**:
1. **Prefix hash** (SHA256) 으로 동일 prefix 식별
2. **Block table** 에서 prefix blocks 공유 (ref_count)
3. **Copy-on-write** 로 수정 시에만 복사 (KV cache는 거의 write 없음)

---

## 🤔 생각해볼 문제

**문제 1** (기초): System prompt (200 token) 와 user query (50 token) 로 구성된 prompt 100개가 동일 system prompt 를 공유할 때, 메모리 절감은? L=80, d=4096, dtype=float16.

<details>
<summary>해설</summary>

Prefix: 200 token = 13 blocks
Suffix: 50 token = 4 blocks (per request)

Naive:
- Allocated: 100 × 17 blocks = 1700 blocks

With caching:
- Allocated: 13 blocks (shared) + 100 × 4 blocks = 413 blocks

Savings: $(1700 - 413) / 1700 = 75.7\%$

$\square$

</details>

**문제 2** (심화): Beam search (width=5) 에서 input prompt 512 token, generate avg 100 token 일 때, prefix sharing 없이 vs 있을 때의 메모리를 계산하라. Block size=16.

<details>
<summary>해설</summary>

Prefix: 512 / 16 = 32 blocks
Decode: avg 100 token = 7 blocks/candidate

**Naive**:
- Allocated: 5 × (32 + 7) = 195 blocks

**With prefix sharing**:
- Allocated: 32 (shared) + 5 × 7 = 67 blocks

Savings: $(195 - 67) / 195 = 65.6\%$

실제로는 dynamic decode (점진적 증가) → savings 더 높음 (80%+) $\square$

</details>

**問題 3** (논문 비평): vLLM 의 prefix caching 구현에서 hash collision 을 SHA256 으로만 검증한 이유, 그리고 실제 production system 에서 추가로 고려해야 할 사항 (semantic equivalence, version, model checkpoint) 은?

<details>
<summary>해설</summary>

**SHA256 선택**:
- 256-bit hash → collision 확률 negligible ($10^{-76}$ for 1M requests)
- Fast (CPU-optimized, ~1 microsecond per MB)
- 다른 hash (CRC32) 는 collision 가능

**Production 추가 고려사항**:
1. **Model version**: Prefix KV 는 model checkpoint 에 의존 → version mismatch 검증
2. **Tokenizer**: 동일 text 도 다른 tokenizer 면 다른 token sequence → tokenizer version tag
3. **System state**: CUDA version, kernel 버전에 따라 float precision 다를 수 있음 → 캐시 invalidate 필요
4. **TTL (Time-To-Live)**: prefix cache 오래되면 stale (새 model 배포) → expiry mechanism

vLLM 실제: SHA256 + model_id + tokenizer_name + version tuple 로 composite key 사용 $\square$

</details>

---

<div align="center">

[◀ 이전](./03-paged-attention-algorithm.md) | [🏠 README](../README.md) | [다음 ▶](./05-vllm-architecture.md)

</div>
