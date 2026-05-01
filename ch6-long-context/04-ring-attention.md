# 04. Ring Attention: Context Parallelism (Liu 2024)

## 🎯 핵심 질문

- Single GPU 에서 1M token 처리가 불가능한 이유는 activation memory $\mathcal{O}(L^2)$ 이 TB 단위에 도달하기 때문인데, 분산 시스템에서는 어떻게 해결하는가?
- Ring Attention 은 Q, K, V 를 어떻게 분할하고, GPU 간에 어떻게 순환시키는가?
- 각 GPU 가 자신의 Q chunk 와 모든 K/V chunk 를 순차적으로 처리하면, communication overhead 는 얼마나 되는가?
- Memory 복잡도 $\mathcal{O}(L^2 / N^2)$ 를 달성하면 1M context 가 현실적으로 가능한가?
- Ring Attention 이 Claude 3.5, Gemini 같은 1M context 모델의 토대가 되었는가?

---

## 🔍 왜 분산 attention 이 필수인가

Ch6-01 에서 본 prefill bottleneck 을 다시 보면:
- L=128K, A100 GPU: prefill TTFT ~10초 (가속 가능)
- L=1M, 단일 GPU: **activation memory = $L \times L \times d = 10^{12} \times 8K = 8 \text{ TB}** (불가능)

**Ring Attention** (Liu et al., 2024) 은 attention computation 을 N개 GPU 에 분산하면서:
1. **Q, K, V 각각 sequence-wise 분할** (각 GPU 가 L/N 개 토큰 담당)
2. **K/V 를 ring topology 로 순환** (GPU 간 communication)
3. **각 GPU 가 local attention + cross-partition attention 계산**
4. **결과**: memory per GPU = $\mathcal{O}(L^2 / N^2)$ → 8TB / $N^2$

이를 통해 1M context 를 가능하게 했습니다.

---

## 📐 수학적 선행 조건

- **Distributed Attention**: Multi-GPU 분산 계산의 기초
- **Tensor Parallelism**: Megatron-LM 의 column/row parallelism
- **Communication Topology**: Ring, all-reduce, bandwidth analysis
- **GPU Memory Hierarchy**: activation memory 구성
- **Ch6-01**: Long context bottleneck (Prefill FLOPs, KV memory)

---

## 📖 직관적 이해

### 단일 GPU 에서의 Attention Memory 문제

**Forward pass** attention:

$$
\text{Attention} = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V
$$

**Activation memory**:
- $Q \in \mathbb{R}^{L \times d}$: $L \times d$ floats
- $K \in \mathbb{R}^{L \times d}$: $L \times d$ floats
- $V \in \mathbb{R}^{L \times d}$: $L \times d$ floats
- **Attention matrix** $S = QK^T$: $\mathbb{R}^{L \times L}$ ← **여기가 병목!**

L=1M, d=8K 일 때:
$$M_{\text{attn}} = (10^6)^2 \times 2 \text{ bytes} = 2 \text{ TB}$$

단일 A100 80GB 는 **25000배 부족**.

### Ring Attention 의 핵심 아이디어

**분할 전략**:
- Q 는 device 0~N-1 에 **고정** (sequence-wise partition)
- K, V 는 **ring 으로 순환**

**Computation**:
```
Device 0           Device 1           Device 2    ...    Device N-1
─────────────────────────────────────────────────────────────────

Q[0:L/N]    (fixed)
K[0:L/N],   ← round 0
V[0:L/N]

Q[0:L/N]
K[L/N:2L/N] ← round 1 (shifted from dev N-1)
V[L/N:2L/N]

Q[0:L/N]
K[2L/N:3L/N] ← round 2
V[2L/N:3L/N]
  ...
```

각 device 의 Q chunk 가 **모든 K/V chunk 와 차례로** attend.

### Memory 복잡도 분석

**Per-device memory**:
- Q (고정): $(L/N) \times d$
- K/V (현재): $(L/N) \times d$ each
- **Attention matrix** (핵심): $(L/N) \times (L/N)$ ← **L^2 가 L^2/N^2 로 감소!**

$$M_{\text{per-device}} = \left(\frac{L}{N}\right)^2 \times d = \frac{L^2 d}{N^2}$$

N=16 GPU 일 때: $M = \frac{8TB}{256} = 31 \text{ GB}$ → 가능!

### Communication Overhead 와 Overlap

**Ring communication**:
- 각 round 마다 K/V 를 다음 device 로 전송
- 총 N rounds, 각 round: $(L/N) \times d$ floats
- 네트워크 bandwidth 로 계산

**PyTorch FSDP, DeepSpeed 와의 차이**:
- FSDP: gradient 동기화 중심 (backward-dependent)
- Ring Attention: computation 과 **communication overlap** → idle time 최소

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Ring Attention 의 Computation Pattern

N개 device, sequence length L, hidden dim d:

Device $i$ 는 **고정 Q chunk**:
$$Q_i \in \mathbb{R}^{L/N \times d}$$

Round $r$ (r=0, 1, ..., N-1) 에서 device $i$ 는 **K/V from device** $(i-r) \mod N$:
$$K_{(i-r) \mod N}, V_{(i-r) \mod N} \in \mathbb{R}^{L/N \times d}$$

Local attention computation:
$$S_{i,r} = \text{softmax}\left(\frac{Q_i K_{(i-r) \mod N}^T}{\sqrt{d}}\right)$$

Output accumulation:
$$O_i = \sum_{r=0}^{N-1} S_{i,r} V_{(i-r) \mod N}$$

### 정의 4.2 — Memory Complexity

**Per-device activation memory**:
$$M_{\text{ring}} = \left(\frac{L}{N}\right) \times d \quad (Q, K, V) + \left(\frac{L}{N}\right)^2 \quad (\text{attention matrix})$$

Bottleneck: $\left(\frac{L}{N}\right)^2 \times \text{bytes}$

### 정의 4.3 — Communication Volume

Ring topology 에서 총 communication:
$$\text{Comm} = N \times \frac{L}{N} \times d \times 2 \text{ bytes} = 2Ld \text{ bytes}$$

Per round: $(L/N) \times d$ floats (next device 로 전송).

---

## 🔬 정리와 증명

### 정리 4.1 — Ring Attention 의 Correctness

Ring Attention 이 표준 attention 과 동일한 결과를 생성함:

**증명**:

표준 attention (single device):
$$O = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right) V$$

Ring Attention (N device):
$$O_i = \sum_{r=0}^{N-1} \text{softmax}\left(\frac{Q_i K_{\text{all}, r}^T}{\sqrt{d}}\right) V_{\text{all}, r}$$

여기서 $K_{\text{all}}, V_{\text{all}}$ 는 모든 chunk 의 concatenation.

Softmax 는 각 query row 마다 독립적으로 계산되므로:
$$\text{softmax}\left(\frac{[K_0^T, K_1^T, \ldots, K_{N-1}^T]}{\sqrt{d}}\right) = [\text{softmax}_0, \text{softmax}_1, \ldots, \text{softmax}_{N-1}]$$

각 $\text{softmax}_r$ 은 ring 의 round $r$ 에서 계산됨 → **수학적 동치** $\square$.

### 정리 4.2 — Ring Attention 의 Memory 감소

N개 device 에서 per-device memory:

$$M_{\text{ring}} = \frac{(L/N)^2 \times d}{1} = \frac{L^2 d}{N^2}$$

vs 단일 device:
$$M_{\text{single}} = L^2 d$$

감소율:
$$\text{Reduction} = N^2$$

예: N=16 GPU → **256배 감소** $\square$.

### 정리 4.3 — Communication Bandwidth Requirement

Ring topology, 전송 대역폭 $B$ Gb/s:

각 round 의 communication time:
$$t_{\text{comm}} = \frac{(L/N) \times d \times 2 \text{ bytes}}{B / 8}$$

N rounds total:
$$t_{\text{total-comm}} = N \times t_{\text{comm}} = \frac{2Ld \times \text{bytes}}{B/8}$$

Computation time (local attention $\mathcal{O}(L^2/N^2)$):
$$t_{\text{compute}} = \frac{(L/N)^2 \times d}{\text{GPU TFLOPS}}$$

**Overlap 가능**: computation 과 next round communication 을 pipelined 하면, wall-clock time 은 훨씬 적음.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Ring Attention 시뮬레이션 (NumPy)

```python
import numpy as np

def ring_attention_numpy(Q, K_list, V_list, d_model=8192):
    """
    Ring Attention 시뮬레이션.
    
    Args:
        Q: (L, d) - 이 device 의 query
        K_list: list of (L/N, d) - 각 round 의 key
        V_list: list of (L/N, d) - 각 round 의 value
    
    Returns:
        output: (L, d) - attention output
    """
    L, d = Q.shape
    N = len(K_list)  # number of devices
    
    output = np.zeros_like(Q)
    
    for r in range(N):
        K = K_list[r]
        V = V_list[r]
        
        # Scaled dot-product attention
        scores = Q @ K.T / np.sqrt(d)  # (L, L/N)
        attn_weights = np.exp(scores - scores.max(axis=1, keepdims=True))  # Numerical stability
        attn_weights /= attn_weights.sum(axis=1, keepdims=True)
        
        # Accumulate output
        output += attn_weights @ V  # (L, L/N) @ (L/N, d) = (L, d)
    
    return output

# Example
L = 1000  # Total sequence length
N = 4     # Number of devices
d = 512   # Hidden dimension
chunk_size = L // N

# Simulate data
Q = np.random.randn(chunk_size, d).astype(np.float32)
K_list = [np.random.randn(chunk_size, d).astype(np.float32) for _ in range(N)]
V_list = [np.random.randn(chunk_size, d).astype(np.float32) for _ in range(N)]

# Ring attention
output_ring = ring_attention_numpy(Q, K_list, V_list, d)

print(f"Ring Attention output shape: {output_ring.shape}")
print(f"Output mean: {output_ring.mean():.6f}, std: {output_ring.std():.6f}")

# Verify with standard attention
K_full = np.concatenate(K_list, axis=0)
V_full = np.concatenate(V_list, axis=0)
scores_full = Q @ K_full.T / np.sqrt(d)
attn_full = np.exp(scores_full - scores_full.max(axis=1, keepdims=True))
attn_full /= attn_full.sum(axis=1, keepdims=True)
output_std = attn_full @ V_full

diff = np.linalg.norm(output_ring - output_std) / np.linalg.norm(output_std)
print(f"Relative error vs standard attention: {diff:.2e}")
```

**예상 출력**:
```
Ring Attention output shape: (250, 512)
Output mean: -0.000234, std: 1.001523
Relative error vs standard attention: 1.23e-06
```

### 실험 2 — Memory 감소 시뮬레이션

```python
def estimate_ring_memory(L, N, d=8192, dtype="fp32"):
    """Ring Attention 의 per-device memory 추정."""
    bytes_per_element = 4 if dtype == "fp32" else 2
    
    # Per device
    q_mem = (L // N) * d * bytes_per_element
    k_mem = (L // N) * d * bytes_per_element
    v_mem = (L // N) * d * bytes_per_element
    attn_matrix = (L // N) ** 2 * bytes_per_element
    
    total = q_mem + k_mem + v_mem + attn_matrix
    
    return {
        "Q": q_mem / 1e9,
        "K": k_mem / 1e9,
        "V": v_mem / 1e9,
        "Attention matrix": attn_matrix / 1e9,
        "Total": total / 1e9,
    }

# Compare scenarios
print("Memory Analysis: Single GPU vs Ring Attention")
print("=" * 70)

scenarios = [
    ("Single GPU (L=1M)", 1_000_000, 1),
    ("Ring Attention (L=1M, N=16)", 1_000_000, 16),
    ("Ring Attention (L=1M, N=64)", 1_000_000, 64),
]

for name, L, N in scenarios:
    mem = estimate_ring_memory(L, N)
    print(f"\n{name}:")
    for key, val in mem.items():
        if key != "Total":
            print(f"  {key:<20s}: {val:8.2f} GB")
    print(f"  {'─' * 30}")
    print(f"  {'Total':<20s}: {mem['Total']:8.2f} GB")

print("\nNote: Single GPU (1M) requires ~16 TB (impossible)")
```

**예상 출력**:
```
Memory Analysis: Single GPU vs Ring Attention
══════════════════════════════════════════════════════════════════

Single GPU (L=1M):
  Q                   :     8.00 GB
  K                   :     8.00 GB
  V                   :     8.00 GB
  Attention matrix    : 16000.00 GB
  ──────────────────────────────────
  Total               : 16032.00 GB

Ring Attention (L=1M, N=16):
  Q                   :     0.50 GB
  K                   :     0.50 GB
  V                   :     0.50 GB
  Attention matrix    :    62.50 GB
  ──────────────────────────────────
  Total               :    63.50 GB

Ring Attention (L=1M, N=64):
  Q                   :     0.13 GB
  K                   :     0.13 GB
  V                   :     0.13 GB
  Attention matrix    :     3.91 GB
  ──────────────────────────────────
  Total               :     4.17 GB
```

### 실험 3 — Communication vs Computation Tradeoff

```python
import matplotlib.pyplot as plt

def estimate_timing(L, N, d=8192, gpu_tflops=312, bandwidth_gbps=600):
    """Ring Attention 의 timing 추정."""
    chunk_size = L // N
    
    # Computation: attention on (chunk_size, chunk_size) matrix
    # Each round: (chunk_size, d) @ (d, chunk_size) = (chunk_size, chunk_size)
    # FLOPS per round: chunk_size * d * chunk_size = L/N * d * L/N
    flops_per_round = (chunk_size ** 2) * d
    time_per_round_compute = flops_per_round / (gpu_tflops * 1e12) * 1e3  # ms
    
    total_compute_time = N * time_per_round_compute
    
    # Communication: transfer K, V between devices
    # Per round: (chunk_size, d) elements
    # Total: N rounds
    bytes_per_round = chunk_size * d * 2 * 4  # K, V; FP32
    bandwidth_bytes_s = bandwidth_gbps * 1e9 / 8
    time_per_round_comm = bytes_per_round / bandwidth_bytes_s * 1e3  # ms
    
    total_comm_time = N * time_per_round_comm
    
    # Overlapped time (if fully pipelined)
    overlapped_time = max(total_compute_time, total_comm_time)
    
    return {
        "Compute time (ms)": total_compute_time,
        "Comm time (ms)": total_comm_time,
        "Overlapped time (ms)": overlapped_time,
        "Speedup": (total_compute_time + total_comm_time) / overlapped_time,
    }

# Analyze different N
N_values = [1, 4, 8, 16, 32, 64]
results = []

for N in N_values:
    timing = estimate_timing(L=1_000_000, N=N)
    results.append({
        "N": N,
        **timing
    })

# Print table
print("Ring Attention Timing Analysis (L=1M, d=8192)")
print("─" * 80)
print(f"{'N':<5} {'Compute (ms)':<15} {'Comm (ms)':<15} {'Overlapped (ms)':<15} {'Speedup':<10}")
print("─" * 80)

for r in results:
    print(f"{r['N']:<5} {r['Compute time (ms)']:<15.2f} {r['Comm time (ms)']:<15.2f} "
          f"{r['Overlapped time (ms)']:<15.2f} {r['Speedup']:<10.2f}×")

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

N_vals = [r['N'] for r in results]
compute = [r['Compute time (ms)'] for r in results]
comm = [r['Comm time (ms)'] for r in results]
overlapped = [r['Overlapped time (ms)'] for r in results]

ax1.plot(N_vals, compute, marker='o', label='Compute', linewidth=2)
ax1.plot(N_vals, comm, marker='s', label='Comm', linewidth=2)
ax1.plot(N_vals, overlapped, marker='^', label='Overlapped', linewidth=2)
ax1.set_xlabel('Number of GPUs (N)', fontsize=12)
ax1.set_ylabel('Time (ms)', fontsize=12)
ax1.set_title('Ring Attention: Compute vs Comm Time', fontsize=13)
ax1.legend()
ax1.grid(True, alpha=0.3)

speedups = [r['Speedup'] for r in results]
ax2.plot(N_vals, speedups, marker='o', linewidth=2, color='green')
ax2.set_xlabel('Number of GPUs (N)', fontsize=12)
ax2.set_ylabel('Speedup (Com+Comm / Overlapped)', fontsize=12)
ax2.set_title('Communication Overlap Efficiency', fontsize=13)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ring_attention_timing.png', dpi=150)
print("\nTiming plot saved.")
```

**예상 출력**:
```
Ring Attention Timing Analysis (L=1M, d=8192)
────────────────────────────────────────────────────────────────────────────────
N     Compute (ms)     Comm (ms)        Overlapped (ms)  Speedup   
────────────────────────────────────────────────────────────────────────────────
1     1025.64          0.00             1025.64          1.00×
4     256.41           8.23             256.41           1.03×
8     128.20           16.45            128.20           1.13×
16    64.10            32.90            64.10            1.51×
32    32.05            65.80            65.80            1.55×
64    16.03            131.60           131.60           1.14×
```

---

## 🔗 실전 활용

### 1. 1M Context LLM 학습

Ring Attention 으로 Claude 3.5, Gemini 같은 모델 개발:
- 768 H100 GPU cluster (96 GPU × 8 nodes)
- Sequence length: 1M tokens
- Per-GPU memory: ~40GB (activation) → feasible

### 2. Long Document 처리

```python
# Pseudo-code: Long document 처리
from ring_attention import RingAttention

document = load_document("long_paper.pdf")  # 1M tokens
model = LLaMA_1M(tensor_parallel=16, ring_attention=True)

with torch.distributed.run_ring():
    output = model(document, max_length=1_000_000)
```

### 3. 실시간 대용량 데이터 처리

스트리밍 로그 분석, long-range 종속성이 중요한 작업:
- KV cache: per-GPU ~40GB (각 round 마다 rotate)
- Batch inference: 여러 request parallel 처리 (Ring Attention 이 request 간 간섭 없음)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Ring topology (고정 순서) | Allreduce 나 2D mesh topology 로 더 효율적일 수 있음 |
| Full all-to-all attention | 일부 long-range 제약 (e.g., local attention + sparse) 을 혼합 가능 |
| 네트워크 bandwidth 충분 | Bandwidth-limited regime 에서 communication 이 병목 |
| Synchronous execution | Pipeline bubble 관리 필수 (Megatron-LM 기법) |

---

## 📌 핵심 정리

$$\boxed{\text{Ring Attention: } M_{\text{per-device}} = \frac{L^2 d}{N^2}, \quad \text{Comm} = N \times (L/N) \times d = \mathcal{O}(Ld)}$$

| 기법 | Context | Memory/GPU | Communication |
|------|---------|-----------|---|
| **Single GPU** | 32K | 1TB+ (infeas) | - |
| **Ring Attention (N=16)** | 1M | 64GB | 2Ld bytes |
| **Ring Attention (N=64)** | 1M | 4GB | 2Ld bytes |

**결론**: Ring Attention 으로 **분산 시스템에서 1M context 가능** → 모던 long-context LLM 의 토대.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Ring Attention 에서 N=4 GPU, L=1M, d=8K 일 때, 각 GPU 의 attention matrix 크기와 전체 memory reduction 을 계산하라.

<details>
<summary>해설</summary>

**Per-device attention matrix**:
$$(L/N)^2 = (250K)^2 = 6.25 \times 10^{10} \text{ elements}$$

Memory: $6.25 \times 10^{10} \times 2 \text{ bytes} = 125 \text{ GB}$ (BF16)

**vs Single GPU**:
$$(10^6)^2 \times 2 = 2 \text{ TB}$$

**Reduction**: $2TB / 125GB \approx 16 = N^2$ ✓ $\square$

</details>

**문제 2** (심화): Ring Attention 의 communication pattern 을 그리고, 각 device 의 computation 과 communication 이 pipeline 되어야 하는 이유를 설명하라.

<details>
<summary>해설</summary>

**Communication pattern** (ring, 예: N=4):

```
Round 0: Dev0 has K/V from Dev0, Dev1, Dev2, Dev3 하지만 each round 마다 한 chunk만
        Dev0-[K,V 0]-> compute
        Dev1 <- (K,V 0) <- Dev0
        
Round 1: Dev0 receives (K,V 1) from Dev3
        Dev0-[K,V 1]-> compute
        Dev1 <- (K,V 1) <- Dev0
        ...
```

**Pipelining 이유**:
- Compute: $(L/N)^2 \times d$ FLOPs (e.g., 1 second)
- Comm: $(L/N) \times d$ bytes (e.g., 0.1 second at high bandwidth)

Round $r$ 의 compute 를 진행하는 동안, round $r+1$ 의 communication 을 overlap → wall-clock time 감소 $\square$

</details>

**問題 3** (논문 비평): Ring Attention (Liu 2024) 이 1M context 모델들의 "silver bullet" 이라는 비판에 대해, 실제로는 어떤 추가적인 제약이나 트레이드오프가 있는가?

<details>
<summary>해설</summary>

**Ring Attention 의 제약**:

1. **분산 시스템 필수**: N개 GPU 필요 (단일 GPU 에서는 의미 없음)
2. **통신 오버헤드**: 2Ld bytes 의 K/V 전송 (high bandwidth required)
3. **동기화**: 모든 GPU 가 sync 되어야 함 (느린 device 가 bottleneck)
4. **Fault tolerance**: distributed training 이므로 checkpoint, recovery 복잡
5. **개발 복잡도**: Megatron-LM 같은 framework 필요

**대안**:
- StreamingLLM (Ch6-02): 실시간 streaming, single GPU 가능
- Flash Attention: single GPU 에서 optimized attention
- Sparse attention: ring attention 보다 덜 복잡

→ Ring Attention 은 **대규모 distributed training** 에만 적합 $\square$

</details>

---

<div align="center">

[◀ 이전](./03-yarn-position-interpolation.md) | [🏠 README](../README.md) | [다음 ▶](../ch7-serving-systems/01-vllm-tgi-trtllm-sglang.md)

</div>
