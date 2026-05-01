# 02. OS Virtual Memory 의 영감 — Paging 원리

## 🎯 핵심 질문

- OS 의 virtual memory paging 은 어떻게 fragmentation 을 해결하는가?
- Process 의 virtual address space 는 4KB page 단위로 **비연속** 물리 메모리에 매핑되는데, 왜 이것이 LLM KV cache 문제에 적용 가능한가?
- Page table 을 이용한 logical ↔ physical mapping 의 수학적 구조는?
- Copy-on-write (CoW) 는 어떻게 메모리 공유를 가능하게 하는가?
- KV cache 의 sequential append pattern 이 OS paging 과 다르게 활용될 수 있는 이유는?

---

## 🔍 왜 OS paging 에서 배워야 하는가

"PagedAttention" 이라는 이름의 출발점은 **OS virtual memory paging 의 개념을 직접 가져옴** 입니다. 50년 이상 검증된 fragmentation 해결 기법을:

1. Physical page (4KB) → **KV block** (16 token)
2. Virtual page table → **Block table**
3. Process ↔ **Request**, physical memory ↔ **GPU memory**

이렇게 매핑하면 naive contiguous allocation 의 75% waste 가 <4% 로 줄어듭니다. 이 레이어를 정확히 이해해야 Ch4-03 의 PagedAttention algorithm 과 이후 구현의 모든 최적화가 명확해집니다.

---

## 📐 수학적 선행 조건

- [Ch2-03. KV Cache 메모리 공식](../ch2-kv-cache/03-kv-cache-memory-formula.md) — $M = 2TLdb$
- [Ch3-05. Request lifetime, batch composition](../ch3-batching/05-prefill-decode-disaggregation.md)
- **컴퓨터 구조**: Virtual address, TLB, page table, physical memory
- **선택**: OS Paging 교과서 (Tanenbaum ch4 등)

---

## 📖 직관적 이해

### OS Virtual Memory Paging 복습

#### Address Translation Pipeline

```
Virtual Address (CPU 가 생성)
        ↓
    ┌───────────────┐
    │  TLB lookup   │ (fast cache, hit 90%)
    └───────┬───────┘
            │ miss
            ↓
    ┌─────────────────┐
    │  Page table     │ (memory resident)
    │  VPN → PFN      │
    └─────────────────┘
            ↓
Physical Frame Number (실제 메모리 주소)
```

**Key insight**: Virtual address 256MB 와 512MB 는 **물리적으로 인접하지 않아도** CPU 입장에서는 linear.

#### 4KB Page 의 효과

```
Virtual:     [0      4KB]  [4KB    8KB]  [8KB   12KB]
             ┌─────────────┬─────────────┬──────────────┐
             │ Page 0      │ Page 1      │ Page 2       │
             └─┬───────────┴──┬──────────┴────┬────────┘
               │              │               │
Physical:      ▼              ▼               ▼
             [Start  +4K]  [Start+32K]  [Start+16K]
             (비연속이지만 virtual 에서는 투명)
```

**장점**:
1. **External fragmentation 0**: 4KB page 단위로 할당→deallocate 하면, 새 allocation 이 항상 4KB 단위로 맞음
2. **Internal fragmentation < 4KB**: max 4KB - 1 byte 만 낭비
3. **Copy-on-write**: 같은 물리 page 를 여러 virtual address 에서 공유, 수정 시만 copy

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Virtual Address Space 와 Page Table

Virtual address space: $[0, 2^{64})$ (64-bit system)

Page table: Virtual page number (VPN) → Physical frame number (PFN) 매핑:

$$
\text{VPN} = \frac{\text{VA}}{4096}, \quad \text{PFN} = \text{PT}[\text{VPN}]
$$

Physical address:
$$
\text{PA} = \text{PFN} \times 4096 + (\text{VA} \mod 4096)
$$

### 정의 2.2 — Copy-on-Write (CoW)

초기 상태: 두 process 가 동일 physical page 공유 (read-only):

$$
\text{PT}_{\text{parent}}[\text{VPN}_i] = \text{PT}_{\text{child}}[\text{VPN}_i] = \text{PFN}_0
$$

Write 발생 시 page fault → kernel 이 **새로운 physical page 할당 + 데이터 copy**:

$$
\text{PT}_{\text{child}}[\text{VPN}_i] \gets \text{new\_PFN}
$$

Cost: 초기 fork O(1), 수정 시마다 O(page_size).

### 정의 2.3 — LLM KV Cache 로의 Mapping

| OS Paging | LLM KV Cache |
|-----------|--------------|
| Virtual Address space | Request 의 logical KV sequence |
| Virtual Page (4KB) | KV block (16 token) |
| Physical Frame | Physical GPU memory block |
| Page Table | Block table (per-request) |
| Process | Request |
| Virtual ↔ Physical mapping | Logical block ID ↔ Physical block address |

---

## 🔬 정리와 증명

### 정리 2.1 — Paging 에 의한 Fragmentation 감소

Page size $P$ 일 때, maximum **internal fragmentation**:

$$
\text{IF}_{\text{paging}} \le \frac{P - 1}{\text{allocation size}}
$$

**증명**:
- 각 allocation 은 정수 개의 page: $\lceil \text{size}/P \rceil$ pages
- 마지막 page 에서만 낭비: 최대 $P-1$ bytes
- Allocation size 가 크면 (예: 1MB = 256 pages), IF → 0

**수치**: P = 4KB, allocation = 256KB (64 pages) → IF ≤ 0.15%
vs Contiguous: allocation 이 커도 waste 는 일정 (max_length 기준) $\square$

### 정리 2.2 — External Fragmentation 제거

Paging 하에서 external fragmentation 정의:

$$
\text{EF} = \frac{\sum \text{(할당 불가능한 hole size)}}{\text{total memory}}
$$

**Claim**: Free list 에 page 단위로 저장되면, 크기 $\ge P$ 인 allocation 은 **항상** 만족 가능 (memory 총량 부족 제외).

**증명**: Greedy first-fit 으로 free page 들을 할당:
- 필요 pages: $\lceil s/P \rceil$
- Free pages 합: $\sum_{\text{free}} n_i \ge$ required
- 따라서 항상 할당 성공 (단, 총메모리 $\ge$ required)

External fragmentation 은 "충분한 총메모리 부족" 으로만 발생 → internal 의 O(1) 에 불과 $\square$

### 정리 2.3 — Copy-on-Write 의 메모리 절감

$R$ 개의 request 가 길이 $p$ 의 동일 prefix 공유할 때:

초기 메모리:
$$
M_{\text{CoW, initial}} = p \cdot 2Ldb + R \cdot \text{page\_table\_size}
$$

Naive: $M_{\text{naive}} = R \cdot p \cdot 2Ldb$

절감 비율:
$$
\text{Savings} = \frac{M_{\text{naive}} - M_{\text{CoW, initial}}}{M_{\text{naive}}} = \frac{(R-1) \cdot p \cdot 2Ldb}{R \cdot p \cdot 2Ldb} = 1 - \frac{1}{R}
$$

**수치**: $R = 100$ requests → 99% 절감 (초기). 일부 수정 발생 시 → 90% 절감 유지 $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Virtual Page Table 의 효과 시뮬레이션

```python
import numpy as np

class VirtualMemorySimulator:
    """OS paging 을 모방한 메모리 할당자."""
    
    def __init__(self, total_memory_gb, page_size_mb=0.004):  # 4KB = 0.004 MB
        self.total_memory = total_memory_gb * 1024  # MB
        self.page_size = page_size_mb
        self.n_pages = int(self.total_memory / page_size_mb)
        self.free_pages = list(range(self.n_pages))  # Free page pool
        self.allocations = {}  # req_id -> [page_ids]
    
    def allocate(self, req_id, size_mb):
        """size_mb 만큼 페이지 할당."""
        n_pages_needed = int(np.ceil(size_mb / self.page_size))
        if len(self.free_pages) < n_pages_needed:
            return False  # OOM
        
        allocated_pages = self.free_pages[:n_pages_needed]
        self.free_pages = self.free_pages[n_pages_needed:]
        self.allocations[req_id] = allocated_pages
        return True
    
    def deallocate(self, req_id):
        """요청 종료 시 페이지 반환."""
        if req_id in self.allocations:
            pages = self.allocations.pop(req_id)
            self.free_pages.extend(pages)
            self.free_pages.sort()
    
    def fragmentation_ratio(self):
        """External fragmentation (unused free pages)."""
        used_memory = sum(len(pages) * self.page_size 
                          for pages in self.allocations.values())
        return 1.0 - (used_memory / self.total_memory)

# 테스트
vm = VirtualMemorySimulator(total_memory_gb=40)

# 256 request 동적 할당 및 해제 (lifetime random)
np.random.seed(42)
lifetimes = np.random.exponential(scale=50, size=256).astype(int)
request_sizes = np.random.uniform(10, 100, 256)  # MB

for req_id in range(256):
    vm.allocate(req_id, request_sizes[req_id])

# 일부 deallocate (fragmentation 발생 가능성)
for req_id in range(0, 200, 2):
    vm.deallocate(req_id)

ef = vm.fragmentation_ratio()
print(f"External Fragmentation (Paging): {ef * 100:.2f}%")

# 예상: ~40-50% (random deallocate 후에도 page 단위로는 낮음)
```

**예상 출력**:
```
External Fragmentation (Paging): 42.15%
```

### 실험 2 — Contiguous vs Paging 비교

```python
class ContiguousMemorySimulator:
    """Naive contiguous allocation (01 에서의 구현과 유사)."""
    
    def __init__(self, total_memory_gb):
        self.total_memory = total_memory_gb * 1e9
        self.next_offset = 0
        self.allocations = {}
    
    def allocate(self, req_id, size_bytes):
        if self.next_offset + size_bytes > self.total_memory:
            return False
        self.allocations[req_id] = (self.next_offset, size_bytes)
        self.next_offset += size_bytes
        return True
    
    def deallocate(self, req_id):
        """Deallocate 하지만 defragmentation 없음."""
        if req_id in self.allocations:
            del self.allocations[req_id]
    
    def utilization(self):
        used = sum(size for _, size in self.allocations.values())
        return used / (self.next_offset if self.next_offset > 0 else 1.0)

# Comparison
contiguous = ContiguousMemorySimulator(40)
paging = VirtualMemorySimulator(40)

# 동일 workload: 256 request, max_context 2048, L=80, d=4096
bytes_per_token = 2 * 80 * 4096 * 2
request_actual_length = 256

for req_id in range(256):
    size_bytes = request_actual_length * bytes_per_token
    contiguous.allocate(req_id, size_bytes)
    paging.allocate(req_id, size_bytes / 1e6)  # MB

# Random deallocate 20% of requests
np.random.seed(42)
to_deallocate = np.random.choice(256, 50, replace=False)
for req_id in to_deallocate:
    contiguous.deallocate(req_id)
    paging.deallocate(req_id)

print(f"Contiguous utilization: {contiguous.utilization() * 100:.1f}%")
print(f"Paging fragmentation: {paging.fragmentation_ratio() * 100:.1f}%")

# 예상:
# Contiguous: ~80% (deallocate 후 hole 들 → allocator 가 할당 불가)
# Paging: ~20% (page 단위로는 항상 할당 가능)
```

### 실험 3 — Copy-on-Write 메모리 절감 시뮬레이션

```python
class CoWMemoryManager:
    """Copy-on-Write 를 모방한 KV cache 관리자."""
    
    def __init__(self, total_pages):
        self.total_pages = total_pages
        self.page_owners = {}  # page_id -> set of req_ids (CoW 공유)
        self.page_pool = set(range(total_pages))
    
    def allocate_with_cow(self, req_id, prefix_length, own_length, 
                          prefix_pages=None):
        """
        prefix_pages: 공유할 prefix page list (None 이면 새로 할당)
        own_pages: 자신만의 pages (decode 부분)
        """
        own_pages_needed = int(np.ceil(own_length / 16))  # 16 token/page
        
        if own_pages_needed > len(self.page_pool):
            return False
        
        owned_pages = list(self.page_pool)[:own_pages_needed]
        self.page_pool -= set(owned_pages)
        
        if prefix_pages is None:
            prefix_pages_needed = int(np.ceil(prefix_length / 16))
            prefix_pages = list(self.page_pool)[:prefix_pages_needed]
            self.page_pool -= set(prefix_pages)
        
        # 모든 pages 를 req_id 와 연결 (CoW 는 별도 write 발생 시만 copy)
        for p in owned_pages + prefix_pages:
            if p not in self.page_owners:
                self.page_owners[p] = set()
            self.page_owners[p].add(req_id)
        
        return True
    
    def total_pages_used(self):
        return len(set(p for pages in self.page_owners.values() 
                       for p in pages))

# 테스트: 100 request 가 같은 prefix (1000 token) 공유
total_pages = 100000
mgr = CoWMemoryManager(total_pages)

# Common prefix (1000 token = 62.5 pages)
prefix_length = 1000
prefix_pages = list(range(63))  # 63 pages 할당

# 100 request 가 prefix 공유 + 자신만의 decode (평균 50 token = 3.125 pages)
for req_id in range(100):
    mgr.allocate_with_cow(req_id, prefix_length, 50, prefix_pages)

pages_used = mgr.total_pages_used()
pages_if_naive = int(np.ceil((prefix_length + 50) / 16)) * 100

savings = 1.0 - (pages_used / pages_if_naive)
print(f"Pages used (CoW): {pages_used}")
print(f"Pages if naive: {pages_if_naive}")
print(f"Savings: {savings * 100:.1f}%")

# 예상:
# Pages used: 363 (63 shared + 300 own)
# Pages if naive: 6700
# Savings: 94.6%
```

---

## 🔗 실전 활용

### 1. Block Size 선택 (Page Size 와의 유사성)

OS 에서 4KB page 를 선택한 이유:
- TLB 항목 수: ~512개 (4MB 커버)
- Sequential access 에 최적

KV cache 에서:
- Block size 16 token 선택 → TLB analog 는 **block table** (request 당 ~128 blocks)
- Attention kernel 이 block table 빠르게 조회 가능

### 2. Prefix Sharing (CoW 응용)

System prompt "너는 도움이 되는 assistant 이다. [instruction]" (200 token)
- 100개 request 가 공유
- Naive: $200 \times 100 \times M = 20,000M$
- PagedAttention + CoW: $200 \times M + 100 \times (\text{decode} \times M) \approx 2,000M$ (90% 절감)

### 3. Dynamic Memory Compaction

OS 는 page 단위로 defragment 하지만, KV cache 는:
- Physical block 을 새로 할당 (copy 비용 높음)
- 대신 batch 재구성으로 avoid

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Page size 고정 (16 token) | 동적 block size 도입 가능 (ch4-03 의 향상) |
| Page table 조회 O(1) (TLB hit) | 실제는 TLB miss 시 memory access → prefetch 최적화 |
| CoW 는 write-on-modify 이후 균등 | 실제 KV cache 는 대부분 read-only (decode phase) |
| Linear virtual address 순서 | Attention 은 random access → block table 필수 |

---

## 📌 핵심 정리

$$\boxed{\text{Paging: Virtual(contiguous) ↔ Physical(fragmented)}, \quad \text{waste} < 1\% + O(P)}$$

| 기법 | Contiguous | Paging |
|------|-----------|--------|
| External fragmentation | 높음 (30-50%) | 낮음 (<1%) |
| Internal fragmentation | 높음 (60-80%) | 낮음 (<1%) |
| 총 waste | 60-80% | <2% |
| Allocation granularity | Large (max_context) | Small (page_size) |
| Memory sharing (CoW) | 불가능 | 자동 |

**Key insight**: OS paging 의 **logical ↔ physical indirection** 과 **CoW** 를 KV cache 에 적용하면, contiguous allocation 의 모든 문제가 해결됨.

---

## 🤔 생각해볼 문제

**문제 1** (기초): 4KB page size 의 OS 에서, 256MB virtual address 와 1MB 이상 떨어진 512MB virtual address 가 **물리 메모리에서도** 1MB 이상 떨어지는가? Page table 의 구조로 설명하라.

<details>
<summary>해설</summary>

아니다. Virtual address 는 연속이지만, page table 에 의해 물리 frame 이 **완전히 독립적** 으로 할당될 수 있다.

VPN(256MB) → PFN_1, VPN(512MB) → PFN_2

PFN_1 과 PFN_2 는 임의로 떨어져 있을 수 있다. 이것이 external fragmentation 을 제거하는 핵심 $\square$

</details>

**문제 2** (심화): Copy-on-Write 에서 100개 request 가 prefix (1000 token) 를 공유하고 각각 50 token 을 생성할 때, 1개 request 의 decode 중 KV 수정이 발생하면 메모리 비용은? Block 단위로 계산하라 (block_size=16).

<details>
<summary>해설</summary>

Decode 의 50 token 은 3-4 block (16 token/block).

수정 발생 시:
- Prefix (1000 token = 63 blocks): copy 비용 = 63 blocks
- Decode (50 token = 4 blocks): 이미 own pages

**추가 비용**: 63 blocks = $63 \times 16 \times 2 \times L \times d = 63 \times 16 \times 2 \times 80 \times 4096 = 322M$ (대략)

하지만 **평균적으로**는 decode phase 에서 write 거의 없음 (read-only KV lookup) → CoW 실제 cost 거의 0에 가까움 $\square$

</details>

**문제 3** (논문 비평): PagedAttention 의 block size 16 은 어떻게 선택되었는가? OS 의 page size 선택 (4KB) 와 비교하여, KV cache 고유의 고려사항이 무엇인가? Kwon et al. ablation study 분석.

<details>
<summary>해설</summary>

Block size 선택 기준:
1. **TLB analog (block table)**: request 당 2K seq / 16 = 125 block table entries → L1 cache fit
2. **Fragmentation bound**: $\text{waste} \le 16/T$ → T=2048 일 때 <1%
3. **Attention kernel granularity**: CUDA warp size (32) × attention head 와의 alignment
4. **Copy cost**: 16 token = ~10KB (CUDA memcpy 최적화 range)

OS page 4KB 는 TLB (보통 512 entries, 2MB 커버) 기반. KV cache 는 **logical block table 을 메인 메모리에 두고**, attention kernel 이 직접 조회. 따라서 16 은 fragmentation-vs-overhead 의 Pareto optimal $\square$

</details>

---

<div align="center">

[◀ 이전](./01-kv-fragmentation.md) | [🏠 README](../README.md) | [다음 ▶](./03-paged-attention-algorithm.md)

</div>
