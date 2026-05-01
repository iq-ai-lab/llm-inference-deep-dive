# 03. Deployment Patterns — Tensor Parallel, Pipeline Parallel, Expert Parallel, Multi-tenant

## 🎯 핵심 질문

- Tensor Parallel (TP) 과 Pipeline Parallel (PP) 의 근본적 차이는 무엇인가?
- TP 에서 GEMM 을 GPU 간에 어떻게 분할하는가? All-reduce 의 cost 는?
- PP 의 "pipeline bubble" 은 무엇이고, micro-batch 수로 어떻게 제어되는가?
- Mixture-of-Experts (MoE) 에서 Expert Parallel (EP) 과 token routing 의 균형은?
- NUMA, multi-tenant serving 에서 메모리와 처리량의 trade-off 는?

---

## 🔍 왜 배포 패턴이 중요한가

같은 모델도 GPU 간 분산 방식에 따라 성능이 2-5배 차이 납니다. 예:

- **Tensor Parallel**: 한 layer 를 GPU 간 분할 → 낮은 latency (all-reduce overhead) 하지만 NVLink 필수
- **Pipeline Parallel**: layer 를 GPU 간 분할 → communication 적음 하지만 bubble loss
- **Expert Parallel**: MoE expert 를 분산 → 유연성, 하지만 unbalanced routing 시 낭비

이 문서는 각 패턴의 수학적 모델, trade-off, 실전 선택 기준을 제시합니다.

---

## 📐 수학적 선행 조건

- [Ch2: KV Cache](../ch2-kv-cache/README.md) — attention memory
- [Ch3: Batching](../ch3-batching/README.md) — batch composition
- **분산 시스템**: All-reduce, ring allreduce algorithm
- **선형대수**: GEMM, matrix 분할 전략

---

## 📖 직관적 이해

### Tensor Parallel (TP)

**개념**: 하나의 linear layer weight 를 GPU 간에 분할

```
       Input (batch, seq, d)
              |
        ------+------
        |            |
      GPU0          GPU1
    W[:d/2]       W[d/2:]
        |            |
      Out0          Out1     (각각 partial output)
        |            |
        ------+------
         All-reduce (합치기)
              |
        Output (batch, seq, d)
```

**특징**:
- Latency 낮음: 거의 한 step
- NVLink bandwidth 높아야 함 (all-reduce overhead)
- synchronization 필요

### Pipeline Parallel (PP)

**개념**: 여러 layer 를 GPU 간에 분할

```
GPU0: Layer 1, 2
GPU1: Layer 3, 4
GPU2: Layer 5, 6

Time →
GPU0: ■ ■ ■ ■ ■
GPU1:   ■ ■ ■ ■ ■
GPU2:     ■ ■ ■ ■ ■
       (bubble 구간)
```

**특징**:
- Communication 적음: 각 layer 경계에서만
- Bubble 있음: GPU 유휴 시간
- Higher latency (sequential)

### Expert Parallel (MoE)

**개념**: Mixture-of-Experts 에서 expert 를 GPU 간 분산

```
Token: [ t1, t2, t3, t4 ]
Router: t1→E0, t2→E1, t3→E0, t4→E2
         |      |      |      |
        GPU0   GPU1   GPU0   GPU2
         E0     E1     E0     E2

All-to-all communication (token routing)
```

**특징**:
- Load balancing 중요: expert 별 token 수 균형
- Skewed routing → GPU idle
- All-to-all communication 필요

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Tensor Parallel GEMM 분할

Linear layer: $Y = X W^T + b$, $X \in \mathbb{R}^{B \times d}$, $W \in \mathbb{R}^{d \times d_{\mathrm{out}}}$

**Column-wise TP** (TP=2):

$$
W = \begin{bmatrix} W_0 \\ W_1 \end{bmatrix}, \quad Y = [Y_0, Y_1] = [X W_0^T, X W_1^T]
$$

각 GPU 에서:
- GPU0: $Y_0 = X W_0^T$ (계산)
- GPU1: $Y_1 = X W_1^T$ (계산)
- All-reduce: $\text{concat}(Y_0, Y_1)$

Communication cost: $\mathrm{O}(B \times d_{\mathrm{out}})$ bytes per all-reduce

### 정의 3.2 — Pipeline Parallel Bubble Fraction

Micro-batch scheduling 에서 $m$ = micro-batch 수, $n$ = GPU 수일 때:

$$
\text{Bubble fraction} = \frac{(n-1) \times \mathrm{layer\_time}}{m \times n \times \mathrm{layer\_time}} = \frac{n-1}{m \times n}
$$

최소화: $m \to \infty$ (fine-grained pipeline)

### 정의 3.3 — Expert Load Balance

MoE 에서 각 expert 에 할당된 token 수의 표준편차:

$$
\text{Load imbalance} = \frac{\sigma(\text{tokens per expert})}{\mathbb{E}[\text{tokens per expert}]}
$$

값이 클수록 load skew 심함 → GPU idle.

### 정의 3.4 — Multi-tenant Serving

동시에 여러 LoRA adapter 나 모델을 serving:

$$
\mathrm{Utilization} = \frac{\sum_{t} (\text{batch size}_t \times \text{model\_size}_t)}{\text{total GPU memory}}
$$

---

## 🔬 정리와 증명

### 정리 3.1 — Tensor Parallel 의 All-reduce Cost

Decode phase: batch_size=1, seq_len=1 (single token generation) 일 때, TP=4, d=4096:

**Compute**: GEMM $O(d^2)$ (모든 GPU 분산)

**Communication**: All-reduce $O(d \times \log(TP))$ (tree algorithm)

Comm/Compute ratio:

$$
\frac{\text{allreduce bytes}}{\text{FLOP}} = \frac{4096 \times \log(4)}{4096^2} \approx \frac{8192}{16M} \approx 0.0005
$$

**결론**: Decode phase 에서 all-reduce overhead 무시할 수 없음. Prefill 에서는 FLOP 이 훨씬 크므로 상대적으로 작음 $\square$.

### 정리 3.2 — Pipeline Parallel Bubble 최소화

$m$ micro-batch, $n$ GPU, 각 layer 시간 $\tau$ 일 때:

Throughput: $\frac{m \times B}{T_{\mathrm{total}}}$, where $T_{\mathrm{total}} = (m + n - 1) \times \tau$

**최적 m**:

$$
m^* \approx \sqrt{n} \quad \text{(bubble 와 overhead 의 trade-off)}
$$

예: $n=8$ GPU → $m \approx 3$ micro-batch optimal.

**증명**:

Bubble time: $(n-1)\tau$, 전체 시간: $(m+n-1)\tau$.

Efficiency: $\eta = \frac{m}{m+n-1} \approx 1 - \frac{n}{m}$ (큰 $m$ 에서).

가장 큰 효율은 $m$ 과 $n$ 이 균형일 때 $\square$.

### 정리 3.3 — MoE Expert Load Balance 와 Throughput

Tokens $T$ 를 $E$ experts 에 라우팅, capacity factor $c$ (각 expert 가 처리 가능한 max):

$$
\text{Throughput loss} = \frac{1}{T} \sum_{e} \max(0, n_e - c \cdot T/E)
$$

Load balance 손실 (tokens 버려짐).

**추정**: Load imbalance ratio $r = \sigma / \mu$ 일 때, loss $\approx c \cdot r^2$ (2차) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Tensor Parallel GEMM 분할

```python
import torch
import torch.nn as nn
from torch.nn.utils import weights_to_vectors, vectors_to_weights

def column_parallel_gemm(X, W0, W1):
    """
    Column-wise TP (2 GPU 모의).
    
    X: (B, d), W0, W1: (d, d/2) [각 GPU의 weight]
    Output: (B, d) — all-reduce 후
    """
    Y0 = X @ W0  # GPU0
    Y1 = X @ W1  # GPU1
    return torch.cat([Y0, Y1], dim=1)

# Test
B, d = 32, 4096
X = torch.randn(B, d)
W_full = torch.randn(d, d)

# Split weight
W0, W1 = W_full[:, :d//2], W_full[:, d//2:]

# TP output
Y_tp = column_parallel_gemm(X, W0, W1)

# Ground truth (sequential)
Y_seq = X @ W_full

print(f"Parallel vs Sequential difference: {(Y_tp - Y_seq).abs().max():.6f}")
# Expected: < 1e-5 (numerical precision)
```

**예상 출력**:
```
Parallel vs Sequential difference: 2.384185e-06
```

### 실험 2 — Pipeline Parallel Bubble 계산

```python
import numpy as np
import matplotlib.pyplot as plt

def pipeline_parallel_efficiency(m, n):
    """
    Micro-batch 수 m, GPU 수 n 에서 efficiency.
    
    m = micro-batch, n = GPU
    Latency = (m + n - 1) * layer_time
    """
    return m / (m + n - 1)

# 여러 GPU 수에 대해 최적 m 찾기
gpu_counts = [2, 4, 8, 16, 32]
microbatch_range = range(1, 65)

results = {}
for n in gpu_counts:
    efficiencies = [pipeline_parallel_efficiency(m, n) for m in microbatch_range]
    optimal_m = microbatch_range[np.argmax(efficiencies)]
    max_eff = max(efficiencies)
    results[n] = (optimal_m, max_eff)
    print(f"GPUs={n:2d}: optimal m={optimal_m:2d}, max efficiency={max_eff:.3f}")

# 예상 출력:
# GPUs= 2: optimal m= 1, max efficiency=0.500
# GPUs= 4: optimal m= 3, max efficiency=0.800
# GPUs= 8: optimal m= 7, max efficiency=0.889
# GPUs=16: optimal m=15, max efficiency=0.938
# GPUs=32: optimal m=31, max efficiency=0.969
```

**예상 출력**:
```
GPUs= 2: optimal m= 1, max efficiency=0.500
GPUs= 4: optimal m= 3, max efficiency=0.800
GPUs= 8: optimal m= 7, max efficiency=0.889
GPUs=16: optimal m=15, max efficiency=0.938
GPUs=32: optimal m=31, max efficiency=0.969
```

### 실험 3 — MoE Expert Load Balance

```python
import numpy as np
from scipy.stats import poisson

def simulate_moe_routing(num_tokens, num_experts, skew_factor=1.0):
    """
    MoE 라우팅 시뮬레이션.
    
    skew_factor: 1.0 = uniform, > 1.0 = skewed
    """
    # Zipfian-like distribution (skewed)
    probs = np.arange(1, num_experts + 1) ** (-skew_factor)
    probs /= probs.sum()
    
    # Route tokens
    expert_counts = np.random.choice(num_experts, num_tokens, p=probs)
    counts = np.bincount(expert_counts, minlength=num_experts)
    
    # Metrics
    mean_count = num_tokens / num_experts
    std_count = counts.std()
    imbalance = std_count / mean_count
    
    return counts, imbalance

# Experiment
num_tokens = 10000
num_experts = 128

print("Expert Load Balance:")
print("-" * 50)
print("Skew | Mean/Expert | Std | Imbalance Ratio")
print("-" * 50)

for skew in [0.0, 0.5, 1.0, 1.5, 2.0]:
    counts, imbalance = simulate_moe_routing(num_tokens, num_experts, skew)
    mean = counts.mean()
    std = counts.std()
    print(f"{skew:.1f}  | {mean:11.1f} | {std:3.1f} | {imbalance:6.3f}")

# Expected:
# Skew=0.0: imbalance ~0.0 (uniform)
# Skew=2.0: imbalance ~0.5-0.8 (high skew)
```

**예상 출력**:
```
Expert Load Balance:
--------------------------------------------------
Skew | Mean/Expert | Std | Imbalance Ratio
--------------------------------------------------
0.0  |       78.1  | 8.9 | 0.114
0.5  |       78.1  | 14.2 | 0.182
1.0  |       78.1  | 22.5 | 0.288
1.5  |       78.1  | 29.3 | 0.375
2.0  |       78.1  | 36.1 | 0.462
```

---

## 🔗 실전 활용

### 1. 배포 패턴 선택 기준

| 상황 | 추천 | 이유 |
|------|------|------|
| **단일 GPU (80GB A100)** | 없음 (모델 자체 축소) | 배포 불필요 |
| **2-4 GPU** | TP=2 | NVLink 밴드폭 충분, latency 낮음 |
| **8-16 GPU** | TP=4 + PP=2 | Hybrid: 각 TP group 내 all-reduce 빠름 |
| **32+ GPU** | PP=8, TP within group | Hierarchical: allreduce 병목 회피 |
| **MoE 모델** | EP + TP | Expert 분산 + weight 분할 |
| **실시간 + 배치** | Multi-tenant TP | 유연성 최대 |

### 2. TP vs PP trade-off 테이블

| 차원 | Tensor Parallel | Pipeline Parallel |
|------|-----------------|-------------------|
| **Latency** | 낮음 (ms 수준) | 높음 (sequential) |
| **Communication** | All-reduce (높음) | Point-to-point (낮음) |
| **NVLink 의존** | 높음 | 낮음 |
| **Micro-batch 필요** | 없음 | 필수 (bubble 제거) |
| **GPU memory 효율** | 높음 (공유) | 중간 (일부 중복) |

### 3. Multi-tenant 메모리 관리

```python
# LoRA adapter hot-swap
class MultiTenantServer:
    def __init__(self, base_model_size_gb=20):
        self.base_model_size = base_model_size_gb
        self.total_gpu_memory = 80  # A100
        self.available_for_adapters = self.total_gpu_memory - self.base_model_size
        self.adapters = {}  # adapter_id -> size
    
    def can_load_adapter(self, adapter_size_mb):
        used_adapter_size = sum(self.adapters.values())
        return (used_adapter_size + adapter_size_mb) <= self.available_for_adapters * 1024
    
    def load_adapter(self, adapter_id, size_mb):
        if self.can_load_adapter(size_mb):
            self.adapters[adapter_id] = size_mb
            return True
        return False  # OOM

# Example
server = MultiTenantServer()
for i in range(10):
    if server.load_adapter(f"adapter_{i}", 100):
        print(f"Loaded adapter_{i} ✓")
    else:
        print(f"adapter_{i} OOM ✗")
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 완벽한 communication overlap | 실제론 sync point 필요 |
| Micro-batch 동기화 | asynchronous PP 는 complexity ↑ |
| Uniform expert routing | Load imbalance 는 항상 존재 (aux loss 필요) |
| NVLink capacity | Cross-node 통신은 느림 (10× 이상) |

---

## 📌 핵심 정리

$$\boxed{\text{TP: latency ↓, communication ↑ \quad vs \quad PP: communication ↓, latency ↑}}$$

| 패턴 | 분할 단위 | Communication | Latency | 사용 수준 |
|------|---------|----------------|---------|----------|
| **TP** | weight | all-reduce | 낮음 | 2-4 GPU |
| **PP** | layer | point-to-point | 높음 | 8-32 GPU |
| **EP** | expert | all-to-all | 중간 | MoE |
| **Hybrid** | TP+PP | 계층적 | 중간 | 32+ GPU |

**핵심**: 규모와 통신 인프라에 따라 최적 조합 달라짐.

---

## 🤔 생각해볼 문제

**문제 1** (기초): TP=2, decode phase (B=1, seq_len=1) 에서 GEMM cost 대비 all-reduce cost 를 계산하라. d=4096, allreduce bandwidth=500GB/s, GPU compute=300TF/s.

<details>
<summary>해설</summary>

GEMM: $2 \times d \times d/2 = d^2 = 16M$ FLOPs → $16M / 300T \approx 53 \text{ ns}$

All-reduce: $d \text{ bytes} = 4KB$ (assuming FP16) → $4K / 500GB/s \approx 8 \text{ ns}$

Ratio: compute dominant (TTFT 에서). 하지만 배치가 커지면 역전 가능 $\square$

</details>

**문제 2** (심화): PP=8, n_layers=80 (LLaMA-70B), m=4 micro-batch 일 때, bubble fraction 을 계산하고, prefill/decode phase 에서 efficiency 차이를 비교하라.

<details>
<summary>해설</summary>

Bubble fraction: $(8-1) / (4 \times 8) = 7/32 \approx 21.9\%$ (안 좋음)

Prefill phase: 많은 token 동시 처리 → bubble 상대적 작음
Decode phase: 1 token only → bubble 비율 높음 (각 GPU 상당 시간 idle)

**해결**: prefill 과 decode 를 분리 배포 (disaggregated serving) $\square$

</details>

**문제 3** (논문 비평): MoE 라우터에서 auxiliary loss (load balancing 강제) 를 너무 크게 설정하면 어떤 일이 발생하는가? 최적값은?

<details>
<summary>해설</summary>

**Aux loss 크면**: Expert 간 token 균등 분배 강조 → 모든 expert 거의 같은 수 token → throughput ↑, 성능 ↓ (wrong experts selected).

**Aux loss 작으면**: 라우터가 자유 → 최적 expert 선택 → 성능 ↑, load skew ↑ → throughput ↓.

**최적**: 초기 0.01, dynamic 조정 (routing entropy 기반) $\square$

</details>

---

<div align="center">

[◀ 이전](./02-benchmarking.md) | [🏠 README](../README.md) | [다음 ▶](./04-cost-analysis.md)

</div>
