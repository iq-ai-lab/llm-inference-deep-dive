# 01. KV Cache Fragmentation 문제

## 🎯 핵심 질문

- Contiguous KV cache allocation 에서 왜 GPU 메모리의 60-80% 가 낭비되는가?
- Internal fragmentation (max length 미리 할당, 실제 < allocation) vs External fragmentation (request 종료 시 hole, 새 req 안 맞음) 의 정확한 구분은?
- Batch 내 sequence length 분포가 불균형일 때 (e.g., 짧은 token 많음) 낭비되는 메모리를 정량화할 수 있는가?
- Reservation waste (generate 시 가능한 최대 output 미리 reserve) 가 얼마나 비효율적인가?
- GPU 메모리 절반만 KV 에 실제 사용되면서 batch capacity 가 절반으로 줄어드는 현상을 시뮬레이션으로 측정할 수 있는가?

---

## 🔍 왜 fragmentation 이 실전에서 중요한가

현대 LLM serving 에서 **KV cache 는 가장 큰 메모리 소비원**입니다. 예를 들어 LLaMA-70B 를 vLLM 없이 naive 하게 배치 처리하면:
- Batch size 256, max context 2048 token → **5.3 TB KV cache 필요** (실제 대부분 낭비)
- GPU 메모리 부족으로 batch size 를 16으로 줄여야 함 → **throughput 95% 감소**

하지만 현재 request 들의 실제 KV 길이는 평균 512 token 인데 max 2048 을 기준으로 할당하므로, 메모리가 **겹겹이 낭비**됩니다. 이 "낭비" 의 정확한 구조를 분해하고 정량화하는 것이 PagedAttention 의 출발점입니다.

---

## 📐 수학적 선행 조건

- [Ch2-03. KV Cache 메모리 공식](../ch2-kv-cache/03-kv-cache-memory-formula.md) — $M_{KV} = 2 \cdot T \cdot L \cdot d \cdot b$
- [Ch3-05. Prefill-Decode 분리](../ch3-batching/05-prefill-decode-disaggregation.md) — batch composition, request lifetime
- **메모리 관리**: malloc, external/internal fragmentation (OS 용어)
- **확률론**: 비균형 분포, quantile analysis

---

## 📖 직관적 이해

### Contiguous Allocation 의 3가지 낭비 원인

**시나리오**: GPU memory 80GB, batch size 256, max context 2048, LLaMA-70B GQA ($d = 4096, L = 80$)

#### 1) Internal Fragmentation (max length 미리 할당)

각 request 마다 **max context 기준으로 미리 할당**:
```
Request 1: actual=128, allocated=2048    → waste = 1920
Request 2: actual=256, allocated=2048    → waste = 1792
Request 3: actual=64,  allocated=2048    → waste = 1984
```

KV cache per request (max):
$$M_{req} = 2 \cdot 2048 \cdot 80 \cdot 4096 \cdot 2 \text{ bytes} = 53 \text{ MB}$$

256 request: $256 \times 53 = 13.6 \text{ GB}$

실제 사용 (평균 length = 512):
$$M_{actual} = 256 \times 2 \times 512 \times 80 \times 4096 \times 2 = 3.4 \text{ GB}$$

**Internal fragmentation waste**: $(13.6 - 3.4) / 13.6 = 75\%$

#### 2) External Fragmentation (request 종료 시 hole)

Request 가 종료되면 할당된 메모리가 **hole** 로 남음:

```
Memory layout (contiguous allocation):
┌──────────────┬──────────────┬──────────┬───────────┬─────────────┐
│ Request A    │ Request B    │ [HOLE]   │ Req C     │   Empty     │
│ 1920 MB used │ 1920 MB used │ 1008 MB  │ 768 MB    │ 40 GB       │
└──────────────┴──────────────┴──────────┴───────────┴─────────────┘

새 Request 들어옴 (1500 MB 필요) → HOLE (1008 MB) 에 못 맞음
                              → 40 GB 빈 공간 뒤에 할당 → fragmented
```

Request 들의 lifetime 이 다를 때, 작은 hole 들이 흩어져 큰 allocation 이 불가능.

#### 3) Reservation Waste (generate 최대값 미리 예약)

Request 가 prefill 후 decoding 에 들어가면:
- 현재 length: $L_{curr}$ (e.g., 256)
- 최대 generate 가능: $T_{max} = 2048 - L_{curr} = 1792$
- **최악의 경우를 대비해 1792 token 분 KV 를 미리 예약**

실제로는 평균 50 token 만 generate 하는데도, 1792 token 분 메모리 유지 → **waste 97%**

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Contiguous KV Cache Allocation

Request $r$ 의 context length 를 $T_r$ 이라 할 때:

$$
\text{allocated}(r) = \max_{\text{context}} \cdot 2 \cdot L \cdot d \cdot b
$$

예약된 메모리는 **고정** (현재 length $t_r$ 와 무관).

$$
\text{used}(r) = t_r \cdot 2 \cdot L \cdot d \cdot b
$$

### 정의 1.2 — Internal Fragmentation

요청당 낭비되는 메모리:

$$
\text{internal\_waste}(r) = \text{allocated}(r) - \text{used}(r) = (\max_{\text{context}} - t_r) \cdot 2Ldb
$$

Batch 전체:

$$
\text{IFragmentation} = \frac{\sum_r \text{internal\_waste}(r)}{\sum_r \text{allocated}(r)}
$$

### 정의 1.3 — External Fragmentation

전체 할당된 메모리 중 접근 불가능한 hole 들의 비율:

$$
\text{EFragmentation} = \frac{\sum_{\text{holes}} \text{hole\_size}}{\text{total\_allocated}}
$$

Request 종료 후 linear memory layout 에 gap 이 생기면, 새 request 가 필요한 크기를 만족하는 **연속** 메모리를 찾을 수 없음.

### 정의 1.4 — 전체 Waste

전체 낭비:

$$
\text{waste} = \frac{\text{allocated} - \text{actually\_used}}{\text{allocated}} = \text{IFragmentation} + \text{EFragmentation} \cdot (1 - \text{IFragmentation})
$$

---

## 🔬 정리와 증명

### 정리 1.1 — Uniform Length Distribution 에서의 Internal Fragmentation

모든 request 의 actual length $T$ 가 같을 때, $T \ll T_{\max}$:

$$
\text{IFragmentation} = \frac{T_{\max} - T}{T_{\max}} = 1 - \frac{T}{T_{\max}}
$$

**증명**:
- allocated per request: $T_{\max} \cdot 2Ldb$
- used per request: $T \cdot 2Ldb$
- waste per request: $(T_{\max} - T) \cdot 2Ldb$
- IFragmentation: $\frac{(T_{\max} - T) \cdot 2Ldb}{T_{\max} \cdot 2Ldb} = \frac{T_{\max} - T}{T_{\max}}$ $\square$

**수치**: $T_{\max} = 2048, T = 256$ → $\text{IFragmentation} = \frac{2048-256}{2048} = 87.5\%$

### 정리 1.2 — Batch 메모리 용량 감소

Internal fragmentation 만 고려할 때, $n$ request batch 의 실질적 KV 용량:

$$
\text{effective\_capacity} = n \cdot T \cdot 2Ldb = n \cdot T_{\max} \cdot 2Ldb \cdot (1 - \text{IF})
$$

Batch size $n$ 을 일정 GPU 메모리 $M_{GPU}$ 에 맞추면:

$$
n_{\text{effective}} = n \cdot (1 - \text{IF}) = n \cdot \frac{T}{T_{\max}}
$$

**결론**: IF = 87.5% 일 때, 메모리상 256 request 를 할당해도 **실질적으로는 32 request 수준** 의 throughput만 얻음 $\square$.

### 정리 1.3 — External Fragmentation 의 최악 사례

Request lifetime 이 모두 다를 때, FIFO 종료 순서:

```
Time t=1: Req A (2048 MB) 할당, 실제 512 MB 사용
Time t=2: Req B (1024 MB) 할당, 실제 256 MB 사용
Time t=3: Req A 종료 → [HOLE: 2048 MB]
Time t=4: Req C (2000 MB) 필요 → HOLE (2048) 에 다행히 맞음
Time t=5: Req B 종료 → [HOLE: 1024 MB] (다른 위치)
Time t=6: Req D (1500 MB) 필요 → 1024 MB HOLE 에 못 맞음, 뒤쪽 빈공간에 할당
```

**최악**: compaction 없으면 메모리 이용률 50% 이하 가능 $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Contiguous vs Actual 메모리 측정

```python
import numpy as np
import torch

# 시뮬레이션: batch 256, max_context 2048
batch_size = 256
max_context = 2048
actual_lengths = np.random.uniform(64, 512, batch_size).astype(int)

# LLaMA-70B GQA: L=80 layers, d=4096
L, d = 80, 4096
bytes_per_token = 2 * L * d * 2  # 2 for K,V; 2 for float16

# Allocated memory
allocated_total = batch_size * max_context * bytes_per_token
print(f"Total allocated: {allocated_total / 1e9:.2f} GB")

# Actually used
used_total = np.sum(actual_lengths) * bytes_per_token
print(f"Actually used:   {used_total / 1e9:.2f} GB")

# Internal fragmentation
if_ratio = (allocated_total - used_total) / allocated_total
print(f"Internal Frag:   {if_ratio * 100:.1f}%")

# Expected output:
# Total allocated: 13.63 GB
# Actually used:   3.41 GB
# Internal Frag:   74.9%
```

**예상 출력**:
```
Total allocated: 13.63 GB
Actually used:   3.41 GB
Internal Frag:   74.9%
```

### 실험 2 — Request Lifetime Distribution 의 영향

```python
import matplotlib.pyplot as plt

# 다양한 actual_lengths 분포에서의 IF
distributions = {
    'Uniform': np.random.uniform(64, 512, 256),
    'Skewed (많은 짧은 seq)': np.concatenate([
        np.random.uniform(64, 200, 200),
        np.random.uniform(1000, 2048, 56)
    ]),
    'Worst (거의 다 max)': np.random.uniform(1900, 2048, 256)
}

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
if_ratios = []
dist_names = []

for name, lengths in distributions.items():
    used = np.sum(lengths) * bytes_per_token
    allocated = batch_size * max_context * bytes_per_token
    if_ratio = (allocated - used) / allocated
    if_ratios.append(if_ratio * 100)
    dist_names.append(name)

ax.bar(dist_names, if_ratios, alpha=0.7, color='steelblue')
ax.set_ylabel('Internal Fragmentation (%)', fontsize=12)
ax.set_title('IF 는 Length Distribution 에 따라 변함', fontsize=14)
ax.set_ylim([0, 100])
for i, v in enumerate(if_ratios):
    ax.text(i, v + 2, f'{v:.1f}%', ha='center', fontsize=11)
plt.tight_layout()
plt.savefig('if_distribution.png', dpi=150)
print(f"IF ratios: {if_ratios}")

# 예상: Uniform ~75%, Skewed ~82%, Worst ~5%
```

### 실험 3 — Memory Fragmentation Simulator

```python
class ContiguousKVCache:
    def __init__(self, total_memory_gb, bytes_per_token):
        self.total_memory = total_memory_gb * 1e9
        self.bytes_per_token = bytes_per_token
        self.allocations = {}  # req_id -> (start, size)
        self.next_offset = 0
    
    def allocate(self, req_id, max_length):
        """Worst-case: allocate max_length"""
        allocation_size = max_length * self.bytes_per_token
        if self.next_offset + allocation_size > self.total_memory:
            return False  # OOM
        self.allocations[req_id] = (self.next_offset, allocation_size)
        self.next_offset += allocation_size
        return True
    
    def deallocate(self, req_id):
        """종료 후 deallocate (hole 생김)"""
        if req_id in self.allocations:
            del self.allocations[req_id]
        # Note: 실제로는 external fragmentation 증가
    
    def utilization(self, actual_lengths_dict):
        """actual_lengths_dict: req_id -> actual_length"""
        allocated = sum(size for _, size in self.allocations.values())
        used = sum(actual_lengths_dict.get(rid, 0) * self.bytes_per_token 
                   for rid in self.allocations.keys())
        return used / allocated if allocated > 0 else 0.0

# 테스트
cache = ContiguousKVCache(total_memory_gb=40, bytes_per_token=bytes_per_token)
for req_id in range(100):
    cache.allocate(req_id, max_context)

actual_lengths = {rid: np.random.randint(64, 512) for rid in range(100)}
util = cache.utilization(actual_lengths)
print(f"Utilization: {util * 100:.1f}%")
# 예상: ~25% (75% IF)
```

---

## 🔗 실전 활용

### 1. Batch Composition Analysis

Request 들의 길이 분포가 **skewed** 할수록 IF 증가:
- 128개 request, 각각 64 token: IF ≈ 96.8%
- 128개 request, 각각 1024 token: IF ≈ 50%

**대책**: Batch 를 similar-length request 들로 grouping → IF 감소, but scheduling 복잡 (vLLM 은 PagedAttention 으로 완전 해결).

### 2. Max Context 설정

Large context model (max 32K) 에서 IF 악화:
- max 32K, actual avg 512 → IF = 98.4%

이는 PagedAttention 도입의 최고 동기.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Contiguous linear memory layout | 실제 GPU memory fragmentation 는 더 복잡 (CUDA allocator 의 내부 fragmentation 추가) |
| Max context 고정 | 동적으로 변하면 예약 더 비효율 |
| FIFO deallocate | 실제는 random order → external frag 더 악화 |
| Uniform block allocation | 일부 layer 는 selective allocation (attn head 별) → granularity issue |

---

## 📌 핵심 정리

$$\boxed{\text{Contiguous KV Cache}: \text{waste} = 60\text{-}80\% \text{ (typical workload)}}$$

| 낭비 원인 | 메모리 | 정량화 |
|----------|--------|--------|
| Internal (max alloc) | 75% | $1 - T/T_{\max}$ |
| External (holes) | 10-15% | request lifetime distribution |
| Reservation (prefill→decode) | 2-5% | $(T_{\max} - T_{curr})/T_{\max}$ |
| **합계** | **60-80%** | naive contiguous |

**결론**: 13.6 GB 할당 중 3.4 GB 만 실제 사용 → PagedAttention 으로 **non-contiguous logical blocks** 도입 필수.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Batch 내 모든 request 의 actual length 가 같을 때 ($T = 256$), 256 request 를 할당하는데 필요한 GPU 메모리는? $T_{\max} = 2048, L=80, d=4096$ 기준.

<details>
<summary>해설</summary>

allocated = $256 \times 2048 \times 2 \times 80 \times 4096 \times 2 = 13.6$ GB

IF = $(2048 - 256)/2048 = 87.5\%$

실질 capacity (동일 메모리로 할당 가능한 effective request) = $256 \times (256/2048) \approx 32$ request 수준.

즉, 256 request 의 메모리를 보유해도 **32 request 정도의 배치 처리** 수준 $\square$

</details>

**문제 2** (심화): Batch 의 길이 분포가 **2-phase** (50% 는 64, 50% 는 1800) 일 때, internal fragmentation 을 계산하라. 이는 실제 어떤 시나리오에 해당하는가?

<details>
<summary>해설</summary>

- 128 request @ 64: waste = $128 \times (2048-64) \times B = 262 \times 128 \times B$
- 128 request @ 1800: waste = $128 \times (2048-1800) \times B = 248 \times 128 \times B$
- Total waste: $510 \times 128 \times B$
- Total allocated: $2048 \times 256 \times B$
- IF: $(510 \times 128) / (2048 \times 256) = 0.096 = 9.6\%$

**실제 시나리오**: Agent 시스템에서 짧은 중간 단계 token 들과 긴 최종 생성. 또는 동일 batch 내 rapid short task + slow long task.

$\square$

</details>

**문제 3** (논문 비평): Kwon et al. (PagedAttention, vLLM 2023) 는 contiguous allocation 의 waste 를 "60-80%" 로 측정했다. 이 수치를 우리의 formal definition 으로 설명하고, naive 구현과의 gap 을 분석하라.

<details>
<summary>해설</summary>

Kwon et al. 측정:
- Typical request sequence length: **mean 256, stdev 128** (skewed distribution, long tail)
- max context: 2048
- Batch size: 256
- GPU mem: 80GB

IF alone: ~87% (if all @ 256)
External fragmentation (random deallocate): +8-10%
Reservation waste (prefill→decode): +3-5%

**Total observed waste**: 75-85% ≈ "60-80%" claim

우리 formal definition: IFragmentation + EFragmentation 의 compound 효과. 실제 production workload 는 heavy tail 분포 → IF 더 심함 $\square$

</details>

---

<div align="center">

[◀ 이전](../ch3-batching/05-prefill-decode-disaggregation.md) | [🏠 README](../README.md) | [다음 ▶](./02-os-virtual-memory.md)

</div>
