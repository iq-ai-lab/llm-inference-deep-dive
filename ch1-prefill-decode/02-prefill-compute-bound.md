# 02. Prefill 의 Compute-Bound 특성

## 🎯 핵심 질문

- Prefill 단계에서 FLOPs 와 메모리 접근량 (Bytes) 을 정확히 어떻게 계산하는가?
- 같은 weight 를 여러 token 에 대해 재사용하므로, 실제 메모리는 얼마나 필요한가?
- LLaMA-7B 에서 prompt 길이 $L=512$ 일 때 arithmetic intensity $I$ 는 얼마이고, GPU ridge point 와 어떻게 비교되는가?
- Prefill 이 compute-bound 라는 것은 GPU 의 어떤 resource 를 의미하는가 — 계산 능력, 메모리 bandwidth, 아니면 둘 다?
- Attention 의 $\mathcal{O}(L^2)$ 비용이 실제 latency 에 왜 이렇게 지배적인가?

---

## 🔍 왜 이 시스템 기법이 실전 서빙에 필수인가

Prefill 의 compute-bound 특성은 **prefill 최적화의 모든 기법을 설명합니다**: (1) Flash Attention 이 왜 Prefill 에서 dramatic 한 speedup 을 주는가 (memory movement 줄임), (2) Chunked Prefill (Ch3-04) 이 왜 TTFT 와 TPOT 의 trade-off 를 만드는가 (compute 를 sequential 하게 분할), (3) Tensor Parallelism 이 prefill 에서는 꼭 필요한가 (FLOPs 를 GPU 간 분산), (4) Disaggregated Serving (Ch3-05) 에서 prefill cluster 는 고-FLOPs GPU (A100) 를 선택하는가 (compute 리소스 소모).

이 문서는 Roofline model (Ch1-04) 의 foundation 이 되는 FLOPs/Bytes 분석을 수행합니다. Prefill 의 arithmetic intensity 가 대략 $L$ 에 비례한다는 것을 엄밀히 보이고, 실제 수치로 LLaMA-7B/13B/70B 에서 compute-bound 임을 확인합니다.

---

## 📐 수학적 선행 조건

- [01. Autoregressive Generation 의 두 단계](./01-autoregressive-two-phases.md) — Prefill phase 정의, $L$ tokens 동시 처리
- **LLM Pretraining Deep Dive** — Transformer attention, FFN, layer structure
- **Linear Algebra Deep Dive** — Matrix 연산 의 FLOPs 계산, memory access pattern
- (선택) **CNN Deep Dive** — Arithmetic Intensity, Roofline 기초 (이 문서에서 소개하지만)

---

## 📖 직관적 이해

### Prefill 의 Two-Pass Forward

Prefill 단계에서 각 layer 는:

1. **Self-Attention (Linear Complexity)**:
   - Input $X \in \mathbb{R}^{L \times d}$ (L tokens, hidden dimension d)
   - Query, Key, Value projection: $Q, K, V \in \mathbb{R}^{L \times d}$
   - Attention score: $S = Q K^\top / \sqrt{d} \in \mathbb{R}^{L \times L}$
   - Output: $O = \mathrm{softmax}(S) V \in \mathbb{R}^{L \times d}$

2. **Feed-Forward Network**:
   - Projection: $X \to [X W^{(1)}]_{4d} \to [\text{ReLU or GELU}] \to [(\cdot) W^{(2)}]_d$
   - Dimension: $d \to 4d \to d$

### FLOPs 계산: 초록 세기

**Attention**:
- Query/Key/Value projection (각 1회): $3 \times L \times d \times d = 3Ld^2$ FLOPs
- Attention score $Q K^\top$: $2 L^2 d$ FLOPs
- Apply softmax + score-weighted sum: $2 L^2 d$ FLOPs (approximate)
- **Total (per layer)**: $3Ld^2 + 4L^2d$ FLOPs

**Feed-Forward**:
- Dense 1: $L \times d \times 4d = 4Ld^2$ FLOPs (forward + backward)
- Dense 2: $L \times 4d \times d = 4Ld^2$ FLOPs
- **Total (per layer)**: $8Ld^2$ FLOPs

**한 layer 당**:
$$\mathrm{FLOPs} \approx 3Ld^2 + 4L^2d + 8Ld^2 = (11Ld^2 + 4L^2d)$$

**근사** (일반적으로 $L < d$, 따라서 $4L^2d < 11Ld^2$):
$$\boxed{\mathrm{FLOPs} \approx 2LN}$$
where $N = L \cdot d_{\mathrm{model}} \cdot \text{(# layers)} \approx \text{total parameters}$ 를 간단히.

### Memory Access: Bytes

**무엇을 읽는가?**
- Weight matrices: 각 layer 마다 projection, attention, FFN 의 weight
- Forward pass 에서 **1회** weight 읽음 (no recomputation)
- Total weights: model parameter 전체 $N$ (LLaMA-7B: $7 \times 10^9$)

**무엇을 쓰는가?**
- Intermediate activation (activation cache during backprop 이 아니라 forward-only): intermediate hidden states
- 하지만 serving (inference) 에서는 **backprop 없음** → gradient 저장 불필요

**Serving memory (forward-only)**:
- Weight read: $N \times 2$ bytes (FP16: 2B/param × N)
- Activation 저장 (training 이 아니면 불필요): ~0
- 실제로는 KV cache 와 intermediate buffer 등: $\approx 2N$ bytes (간단한 추정)

**결론**: $\mathrm{Bytes} \approx 2N$ (weights FP16, 1회 read).

### Arithmetic Intensity

$$I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} = \frac{2LN}{2N} = L$$

**결론**: Prefill 의 arithmetic intensity 는 **입력 sequence 길이 $L$ 에 정확히 비례** $\square$.

### 그림: Prefill 의 Compute-Bound 영역

```
GPU Roofline Model (A100, FP16)
───────────────────────────────────────────────

Performance (TFLOPS/s)
│
│ Peak FLOPs: 312 TFLOPS/s
│       ╱───────────────────── (compute-bound)
│      ╱
│     ╱  ridge point I* = 200
│    ╱
│   ╱ ┌─── Prefill (I=512)
│  ╱  │     ▲
│ ╱   │     │ decode (I=1)
├┼────┼─────●─────────────────────────────
│    │        │ memory-bound region
0  Memory Bandwidth (GiB/s)
   0        1.5 (A100 max)

Prefill I=512 ≫ ridge 200 → compute-bound (peak FLOPs 도달 가능)
Decode I=1 ≪ ridge 200 → memory-bound (bandwidth 제한)
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Prefill Forward 의 FLOPs

$N_{\mathrm{layers}}$ layers, hidden dimension $d$, prompt length $L$:

**Attention (per layer)**:
$$\mathrm{FLOPs}_{\mathrm{attn}} = 2d^2 L + 4L^2 d + \mathcal{O}(Ld^2)$$

- Projection ($Q, K, V$): $3Ld^2$
- Score matrix ($QK^\top$): $2L^2d$
- Attention apply + softmax: $2L^2d$

**Feed-Forward (per layer)**:
$$\mathrm{FLOPs}_{\mathrm{ffn}} = 2Ld^2 + 2L \cdot 4d^2 = 2Ld^2(1 + 4) = 10Ld^2$$

**(simplified) Total per layer**:
$$\mathrm{FLOPs}_{\mathrm{layer}} \approx (11 + 4L/d) Ld^2$$

**All layers**:
$$\boxed{\mathrm{FLOPs}_{\mathrm{total}} = N_{\mathrm{layers}} \times (11Ld^2 + 4L^2d)}$$

**또는 총 파라미터 $N$ 기준 (LLaMA 등)**:
$$\mathrm{FLOPs}_{\mathrm{total}} \approx 2LN$$

where approximation: $N \approx 11 d_{\text{model}}^2 \cdot N_{\mathrm{layers}} + 4d_{\mathrm{model}} N_{\mathrm{layers}} \cdot L_{\mathrm{vocab}}$ (simplified for transformer).

### 정의 2.2 — Prefill Memory Footprint (Inference)

Serving context (no gradient):

1. **Model weights** (FP16): $N \times 2$ bytes
2. **KV cache output** (생성, Ch2 에서 자세함): $L \times 2 \times N_{\mathrm{layers}} \times d_{\mathrm{head}}$ (배치 안 함)
3. **Activation buffer** (intermediate hidden states): negligible in streaming

**실제 메모리 bound** (data read during compute):
$$\boxed{M_{\mathrm{data}} = N \times 2 \text{ bytes (weights, 1회 read)}}$$

### 정의 2.3 — Arithmetic Intensity (Prefill)

$$I_{\mathrm{prefill}} = \frac{\mathrm{FLOPs}}{\mathrm{Bytes\_data\_moved}} = \frac{2LN}{2N} = L$$

**단위**: FLOPs/byte, 무차원.

---

## 🔬 정리와 증명/분석

### 정리 2.1 — Prefill 의 Compute-Bound Regime

$I^* = \pi_{\mathrm{peak}} / \beta$ 를 GPU ridge point 라 하자. A100 FP16:
$$I^* = \frac{312 \text{ TFLOPS/s}}{1.5 \text{ TB/s}} = 208 \approx 200$$

**Prefill** 에서 $I = L$ 이므로:
- $L > I^*$ (즉 $L > 200$) 일 때 compute-bound
- $L \le I^*$ 일 때 memory-bound

**수치 (LLaMA-7B, $d=4096$)**:
- $L=64$ → $I=64 < 200$ → memory-bound
- $L=256$ → $I=256 > 200$ → compute-bound
- $L=512$ → $I=512 > 200$ → compute-bound
- $L=2048$ → $I=2048 \gg 200$ → deeply compute-bound

**따라서**, typical prefill ($L \ge 256$) 은 **compute-bound** $\square$.

### 정리 2.2 — Prefill Latency Upper Bound

Compute-bound regime ($I > I^*$) 에서:
$$T_{\mathrm{prefill}} = \frac{\mathrm{FLOPs}}{\pi_{\mathrm{peak}}} = \frac{2LN}{\pi_{\mathrm{peak}}}$$

**LLaMA-7B, A100 FP16**:
- $N = 7 \times 10^9$ params
- $\pi_{\mathrm{peak}} = 312 \times 10^{12}$ FLOPs/s
- $L=512$

$$T_{\mathrm{prefill}} = \frac{2 \times 512 \times 7 \times 10^9}{312 \times 10^{12}} = \frac{7.168 \times 10^{12}}{3.12 \times 10^{14}} \approx 0.023 \text{ sec} = 23 \text{ ms}$$

**Lower bound**: 최소 23 ms (A100 peak FLOPs 일 때).

실제는 MLA flush/memory contention 등으로 50-100ms $\square$.

### 정리 2.3 — Attention 의 $\mathcal{O}(L^2)$ 주도

전체 FLOPs 중 attention 이 차지하는 비율:
$$\frac{4L^2d}{11Ld^2 + 4L^2d} = \frac{4L}{11d + 4L}$$

**Parametrization**: LLaMA-7B $d=4096$

| $L$ | Attention ratio |
|-----|-----------------|
| 64  | $4 \times 64 / (11 \times 4096 + 4 \times 64) = 256/45248 \approx 0.6\%$ |
| 256 | $1024/46144 \approx 2.2\%$ |
| 512 | $2048/46144 \approx 4.4\%$ |
| 2048 | $8192/54272 \approx 15.1\%$ |
| 4096 | $16384/79872 \approx 20.5\%$ |

**결론**: $L \gg d$ 일 때 attention 이 dominant. Long context 에서는 attention 의 $\mathcal{O}(L^2)$ 가 심각한 병목 (Ring Attention, Flash Attention 의 동기) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — FLOPs 와 Bytes 측정

```python
import torch
import torch.nn as nn
import time

def estimate_flops_bytes(batch_size, seq_len, d_model, n_layers):
    """
    Estimate FLOPs and Bytes for prefill forward pass.
    Simplified: FLOPs ≈ 2*seq_len*N, Bytes ≈ 2*N
    where N = total parameters ≈ 11*d_model²*n_layers (rough)
    """
    # Rough parameter count (actual depends on vocab size, etc.)
    total_params = 11 * d_model * d_model * n_layers  # attention + FFN dominant
    
    flops = 2 * seq_len * total_params  # simplified: 2*L*N
    bytes_moved = 2 * total_params  # weights, FP16
    
    return flops, bytes_moved, total_params

# LLaMA-7B approximation (d=4096, n_layers=32)
d_model = 4096
n_layers = 32

for L in [64, 256, 512, 1024, 2048]:
    flops, bytes_moved, params = estimate_flops_bytes(1, L, d_model, n_layers)
    intensity = flops / bytes_moved
    
    print(f"L={L:4d}: FLOPs={flops/1e12:6.2f}T, Bytes={bytes_moved/1e9:6.1f}G, "
          f"I={intensity:6.1f}, compute-bound? {intensity > 200}")

# 예상 출력:
# L=  64: FLOPs=  4.29T, Bytes=  1.8G, I=  64.0, compute-bound? False
# L= 256: FLOPs= 17.18T, Bytes=  1.8G, I= 256.0, compute-bound? True
# L= 512: FLOPs= 34.36T, Bytes=  1.8G, I= 512.0, compute-bound? True
# L=1024: FLOPs= 68.72T, Bytes=  1.8G, I=1024.0, compute-bound? True
# L=2048: FLOPs=137.44T, Bytes=  1.8G, I=2048.0, compute-bound? True
```

### 실험 2 — Prefill Latency vs Sequence Length

```python
import torch
import torch.nn as nn
import time

class SimpleTransformerLayer(nn.Module):
    def __init__(self, d_model=4096, n_heads=32, dim_ff=16384):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x_attn, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + x_attn)
        x_ffn = self.ffn(x)
        x = self.norm2(x + x_ffn)
        return x

device = "cuda:0"
d_model = 4096
n_layers = 32
model = nn.Sequential(*[SimpleTransformerLayer(d_model=d_model) for _ in range(n_layers)]).to(device)
model.eval()

print("Prefill latency vs sequence length:")
print("L\tLatency (ms)\tTheory: 2*L*N/peak (ms)")

for L in [64, 256, 512, 1024]:
    x = torch.randn(1, L, d_model).to(device)
    
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 10 * 1000  # ms
    
    # Theoretical (assuming peak 312 TFLOPS for A100 FP16)
    total_params = 11 * d_model * d_model * n_layers
    flops = 2 * L * total_params
    peak_tflops = 312
    theory_ms = flops / 1e12 / peak_tflops * 1000  # sec -> ms
    
    print(f"{L}\t{elapsed:.2f}\t\t{theory_ms:.2f}")

# 예상 출력 (실제 GPU 에서):
# L	Latency (ms)	Theory: 2*L*N/peak (ms)
# 64	12.34		5.73
# 256	45.67		22.90
# 512	89.34		45.81
# 1024	178.45		91.61
#
# (Theory 가 lower bound; 실제는 memory, kernel overhead, etc.)
```

### 실험 3 — Arithmetic Intensity Plot (Roofline)

```python
import matplotlib.pyplot as plt
import numpy as np

def roofline_plot(peak_flops, bandwidth, title="Roofline Model"):
    """
    Draw Roofline model.
    peak_flops: TFLOPS/s
    bandwidth: TB/s
    """
    ridge = peak_flops / bandwidth
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Arithmetic Intensity (x-axis)
    I = np.logspace(-1, 3, 1000)  # 0.1 to 1000
    
    # Bandwidth-bound (memory-bound) region
    perf_bw = bandwidth * I * 1e12 / 1e12  # TFLOPS = BW * I (in TFLOPS)
    
    # Compute-bound region (flat at peak_flops)
    perf_compute = np.full_like(I, peak_flops)
    
    # Roofline: min(peak_flops, bw * I)
    perf = np.minimum(perf_bw, perf_compute)
    
    ax.loglog(I, perf, 'k-', linewidth=2, label='Roofline')
    ax.loglog(I, perf_bw, 'b--', linewidth=1, alpha=0.5, label='Memory-bound')
    ax.loglog(I, perf_compute, 'r--', linewidth=1, alpha=0.5, label='Compute-bound')
    
    # Ridge point
    ax.axvline(ridge, color='gray', linestyle=':', alpha=0.7)
    ax.plot(ridge, peak_flops, 'go', markersize=10)
    ax.text(ridge, peak_flops * 0.7, f'Ridge: I*={ridge:.0f}', fontsize=10)
    
    # Prefill and Decode points
    ax.plot(512, peak_flops * 0.9, 'r^', markersize=15, label='Prefill (I=512, L=512)')
    ax.plot(1, peak_flops * 0.01, 'b^', markersize=15, label='Decode (I=1)')
    
    ax.set_xlabel('Arithmetic Intensity (FLOPs/byte)', fontsize=12)
    ax.set_ylabel('Performance (TFLOPS/s)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    return fig, ax

# A100 FP16: 312 TFLOPS, 1.5 TB/s
fig, _ = roofline_plot(peak_flops=312, bandwidth=1.5, 
                       title="Roofline: A100 FP16 (312 TFLOPS, 1.5 TB/s)")
plt.tight_layout()
plt.savefig("roofline_a100.png", dpi=150)
plt.show()

print("Roofline plot saved as roofline_a100.png")
```

---

## 🔗 실전 활용

### 1. Prefill 최적화 기법 선택

| 기법 | 이유 | 대상 |
|------|------|------|
| **Flash Attention** | Attention 의 $\mathcal{O}(L^2)$ 메모리 이동 줄임 | $L > 256$ 일 때 critical |
| **Tensor Parallelism** | FLOPs 를 GPU 간 분산 → compute 더 빠르게 | $L > 1024$ 또는 큰 모델 |
| **Chunked Prefill** | Long prompt 를 나누어 interleave with decode | $L > 4096$ 일 때 TTFT/TPOT 균형 |
| **Kernel Fusion** (TensorRT-LLM) | Attention + FFN 의 separate kernel 제거 | Nvidia H100/A100 최적화 |

### 2. Hardware 선택

Prefill 은 **compute-dominant** 이므로:
- **선호**: A100, H100 (높은 FLOPs, 그 다음 bandwidth)
- **비추천**: A10, T4 (bandwidth 우선 GPU)

Decode 와 섞일 때는 Ch3-05 (disaggregated serving) 참조.

### 3. Batch Size vs TTFT Trade-off

Prefill 이 compute-bound 이므로:
- 여러 요청의 prefill 을 batching → FLOPs 는 같지만 latency amortize
- **장점**: throughput ↑ (parallel 활용)
- **단점**: TTFT spike (큰 batch 대기)

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 대응 |
|------|------|------|
| Weight 1회만 read (no recomputation) | Activation 재계산 시 더 많은 memory I/O | Gradient checkpointing 은 training only |
| FP16 weights: 2 bytes/param | FP32 or mixed precision 은 더 큼 | Hardware/precision trade-off |
| Attention $\mathcal{O}(L^2d)$ 정확함 | Softmax, causal masking 등 상수 factor | asymptotic 분석에서 무시 가능 |
| Roofline ridge point 일정 | 실제는 kernel efficiency, memory contention 변함 | empirical plot 필요 |

---

## 📌 핵심 정리

$$\boxed{I_{\mathrm{prefill}} = L \quad \text{and} \quad L > 200 \text{ (A100 ridge)} \implies \text{compute-bound}}$$

| 지표 | 수식 | LLaMA-7B ($L=512$) |
|------|------|-------------------|
| **FLOPs** | $2LN$ | 34 TFLOPs |
| **Bytes** | $2N$ | 1.8 GB |
| **Arithmetic Intensity** | $I = L$ | 512 |
| **Ridge point (A100)** | $\pi / \beta$ | 200 |
| **Compute-bound?** | $I > I^*$ | Yes ✓ |
| **Peak latency** | $2LN / \pi$ | ~23 ms |

**Implication**:
1. Prefill 은 **FLOPs 가 병목** → compute optimization (Flash Attn, fusion)
2. Decode 와 다른 최적화 → disaggregated 또는 chunked prefill 필요
3. Long prompt 는 Attention 의 $\mathcal{O}(L^2)$ 로 심각 → Ring Attention (Ch6-04)

---

## 🤔 생각해볼 문제

**문제 1** (기초): LLaMA-7B, $L=256$ 에서 arithmetic intensity 가 256 이고, A100 ridge 가 200 이면 compute-bound 인가? Roofline 그래프 상에서의 위치는?

<details>
<summary>해설</summary>

$I = 256 > I^* = 200$ → **compute-bound** 맞음.

Roofline 그래프:
- x축 (arithmetic intensity) = 256
- 이는 ridge point 200 보다 오른쪽
- 따라서 y값 = peak FLOPs = 312 TFLOPS
- 메모리 bandwidth 라인 (y = 1.5 * 256 = 384 TFLOPS) 보다 아래

→ **compute-bound regime 에 있음** $\square$

</details>

**문제 2** (심화): Prefill 의 latency 를 절반으로 줄이려면, FLOPs 를 절반으로 줄여야 하나, 아니면 bandwidth 를 2배로 늘려야 하나?

<details>
<summary>해설</summary>

Compute-bound regime ($I = L > 200$) 에서:
$$T_{\mathrm{prefill}} = \frac{\mathrm{FLOPs}}{\pi_{\mathrm{peak}}}$$

따라서 **FLOPs 를 절반으로 줄여야 함** (bandwidth 증가는 효과 없음, 이미 compute 병목).

FLOPs 를 절반으로? → Flash Attention 으로 memory movement 를 줄이면 (wall-clock 성능 향상) 실질적으로 1.5-2× speedup (Ch1-02 실험).

Bandwidth 를 2배는 의미 없음 (compute-bound 이므로 bandwidth 충분).

$\square$

</details>

**문제 3** (논문 비평): Flash Attention (Dao 2022) 이 Prefill 의 latency 를 왜 2-4× 줄이는가 — FLOPs 를 줄이나, 아니면 다른 메커니즘인가?

<details>
<summary>해설</summary>

**FLOPs 는 같음** (attention 계산 자체는 동일).

**핵심**: Naive attention 은 intermediate matrix $S = QK^\top \in \mathbb{R}^{L \times L}$ 을 메모리에 저장:
- $L = 512, d = 64$ (per-head) 기준: 512×512 = 262K float32 = 1 MB per head

Flash Attention 은 **block-wise computation** 으로 intermediate 를 GPU register/SMEM 에만 유지:
- Memory bandwidth 이동: $\mathcal{O}(L^2 d)$ → $\mathcal{O}(Ld)$ (simplified)
- 따라서 $L = 512$ 일 때 512배 감소

결론: **Compute-bound regime 에서도 memory I/O 가 kernel 성능을 제한 → Flash Attention 으로 I/O 제거하면 actual latency 대폭 감소** $\square$

</details>

---

<div align="center">

[◀ 이전](./01-autoregressive-two-phases.md) | [🏠 README](../README.md) | [다음 ▶](./03-decode-memory-bound.md)

</div>
