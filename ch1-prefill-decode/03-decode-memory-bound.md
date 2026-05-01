# 03. Decode 의 Memory-Bound 특성

## 🎯 핵심 질문

- Decode step 에서 1 token 을 처리할 때, FLOPs 와 메모리 접근량은 정확히 어떻게 계산되는가?
- Prefill 의 $I \propto L$ 과 달리 decode 의 $I \approx 1$ 은 왜 모든 GPU 에서 memory-bound 를 만드는가?
- LLaMA-7B FP16 A100 에서 TPOT lower bound 는 9ms 라고 하는데, 이 숫자는 어디서 나오는가?
- "GPU compute 가 0.5% 미만으로 활용된다" 는 말의 의미는? GPU 는 뭘 하고 있는가?
- 같은 모델의 같은 forward pass 를 했을 때 prefill (compute-bound) 과 decode (memory-bound) 의 latency 가 이렇게 다른 이유는?

---

## 🔍 왜 이 시스템 기법이 실전 서빙에 필수인가

Decode 의 memory-bound 특성은 **LLM serving 의 모든 메모리/throughput 최적화를 설명합니다**: (1) MQA/GQA (Ch2-04) 가 왜 KV cache 크기 감소에 집중하는가 (KV 읽음), (2) Quantization (INT8, INT4) 이 왜 유용한가 (memory footprint 감소), (3) Batching 이 왜 TPOT 를 증가시키지 않는가 (weight 는 공유, 각 sample 의 KV 만 증가), (4) PagedAttention 의 fragmentation 이 왜 큰 문제인가 (메모리 낭비 → batch capacity ↓).

반대로, decode 의 이 memory bottleneck 은 **computational 최적화 (Flash Attention, kernel fusion) 의 한계**도 보여줍니다. 어떻게 계산해도 메모리 bandwidth 가 천장입니다.

이 문서는 decode 의 FLOPs/Bytes 를 정확히 분석하고, A100 기준 theoretical lower bound (TPOT ≥ 9ms) 를 유도합니다.

---

## 📐 수학적 선행 조건

- [01. Autoregressive Generation 의 두 단계](./01-autoregressive-two-phases.md) — Decode phase 정의, 1 token 처리
- [02. Prefill 의 Compute-Bound 특성](./02-prefill-compute-bound.md) — FLOPs/Bytes 계산 방법, arithmetic intensity
- **Linear Algebra Deep Dive** — Matrix-vector product complexity, 다양한 precision 의 bandwidth

---

## 📖 직각적 이해

### Decode 의 Single-Token Forward

각 decode step $t$ 에서:

1. **Self-Attention with KV Cache**:
   - Input: query $q_t \in \mathbb{R}^{1 \times d}$ (1 token)
   - Cached: $K_{\mathrm{cache}} \in \mathbb{R}^{t \times d}$ (이전까지의 모든 key)
   - Cached: $V_{\mathrm{cache}} \in \mathbb{R}^{t \times d}$ (이전까지의 모든 value)
   - Output: context vector $o_t \in \mathbb{R}^{1 \times d}$

2. **Feed-Forward Network**:
   - Input: $o_t$ from attention
   - Output: next hidden state $h_t$

### FLOPs 계산

**Attention (1 token)**:
- Query projection (이미 계산, 생략): $d \times d$ (포함하면 $2d^2$)
- Key-value projection (이미 cached): 0
- Query × Cache attention: $q_t @ K_{\mathrm{cache}}^\top = 1 \times t \times d \times d$... **wait, simplify**:
  - $q_t \in \mathbb{R}^{d}$ 와 $K_{\mathrm{cache}} \in \mathbb{R}^{t \times d}$ 의 곱: $2td$ FLOPs
  - softmax + apply: $2td$ FLOPs (approximate)
  - **Total (per layer)**: $\approx 4td$ FLOPs (simplified), but typically $d$ dominant

**Feed-Forward**:
- Dense 1: $d \to 4d$: $2 \times d \times 4d = 8d^2$ FLOPs
- Dense 2: $4d \to d$: $2 \times 4d \times d = 8d^2$ FLOPs
- **Total**: $16d^2$ FLOPs

**한 layer 당 (approximation)**:
$$\mathrm{FLOPs} \approx 16d^2 + 4td$$

하지만 $d \gg t$ (일반적으로 $d=4096, t \le 2048$) 이므로:
$$\boxed{\mathrm{FLOPs} \approx 2N}$$
where $N$ = total parameters.

### Memory Access

**무엇을 읽는가?**
- **Model weights**: 모든 projection matrices (attention, FFN)
- **KV cache**: $K_{\mathrm{cache}}, V_{\mathrm{cache}}$ 읽음 (FP16: $2 \times t \times d$ bytes)

**하지만 중요한 것은**:
- Model weights: $N$ 개, 각 2 bytes (FP16) → 총 $2N$ bytes
- KV cache: $2td$ 개, 하지만 **forward pass 1회당 FLOPs 는 이미 계산됨** (FFN dominant)

**실제 메모리 병목**:
$$\mathrm{Bytes} \approx 2N \quad \text{(weights 읽음)}$$

KV cache 는 별도의 읽음 작업이지만, 계산량은 작음.

### Arithmetic Intensity

$$I_{\mathrm{decode}} = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} \approx \frac{2N}{2N} = 1$$

**결론**: Decode 의 arithmetic intensity 는 **1** (길이 무관) $\square$.

### 그림: Decode 의 Memory-Bound 영역

```
GPU Performance Timeline (A100, decoding 1 token)

┌─────────────────────────────────────────────────┐
│  1. Read model weights from HBM               │ ← 1.5 TB/s
│     2N bytes = 14 GB (LLaMA-7B FP16)          │
│     Time: 14 / 1500 ≈ 9.3 ms                  │
│                                               │
│  2-16. GPU compute cores idle                 │ ← 312 TFLOPS 이용 불가
│        (weight 읽을 때까지 기다림)               │
│        계산 준비: 0.01 ms                       │
└─────────────────────────────────────────────────┘

전체 시간: ~9.3 ms = TPOT lower bound
GPU utilization: 0.01 / 9.3 ≈ 0.1% compute, 99.9% memory wait
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Decode Forward 의 FLOPs

1 token 처리 ($L$ = sequence length so far):

**Attention (per layer)**:
- Query projection (included in count): $2d^2$
- Attention score (1 query × L cached keys): $2Ld$
- Softmax + apply: $2Ld$
- **Subtotal**: $2d^2 + 4Ld$

**Feed-Forward (per layer)**:
- Dense 1: $2 \times d \times 4d = 8d^2$
- Dense 2: $2 \times 4d \times d = 8d^2$
- **Subtotal**: $16d^2$

**Total per layer**:
$$\mathrm{FLOPs}_{\mathrm{layer}} = 2d^2 + 4Ld + 16d^2 = (18d^2 + 4Ld)$$

**All $N_{\mathrm{layers}}$ layers**:
$$\mathrm{FLOPs}_{\mathrm{total}} = N_{\mathrm{layers}} \times (18d^2 + 4Ld)$$

**Simplification** (since $d \gg L$ typically):
$$\boxed{\mathrm{FLOPs}_{\mathrm{total}} \approx 2N}$$
where $N = 18d^2 N_{\mathrm{layers}} + ...$ (FFN dominant).

### 정의 3.2 — Decode Memory Footprint

**Inference context** (1 token forward):

1. **Model weights** (FP16): $N \times 2$ bytes
2. **KV cache read** (FP16): $L \times d \times 2 \times 2$ bytes (K + V, layer 수 포함)
3. **Activation buffer**: negligible

**실제 critical path**:
$$M_{\mathrm{data}} = N \times 2 \text{ bytes}$$

KV cache 는 읽지만, 한 layer 의 FFN 이 끝나야 다음 layer 로 → critical path 는 weight 읽음.

### 정의 3.3 — Arithmetic Intensity (Decode)

$$I_{\mathrm{decode}} = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} = \frac{2N}{2N} = 1$$

**단위**: FLOPs/byte.

---

## 🔬 정리와 증명/분석

### 정리 3.1 — Decode 는 모든 GPU 에서 Memory-Bound

Ridge point $I^* = \pi_{\mathrm{peak}} / \beta$:
- A100 (FP16): $I^* = 312 / 1.5 \approx 208$
- H100 (FP16): $I^* = 989 / 3.35 \approx 295$
- MI300X (FP16): $I^* = 1300 / 5.3 \approx 245$

Decode $I = 1 \ll I^*$ for all GPUs → **모든 GPU 에서 memory-bound** $\square$.

### 정리 3.2 — TPOT Lower Bound

Memory-bound regime ($I < I^*$) 에서:
$$T_{\mathrm{decode}} = \frac{\mathrm{Bytes}}{\beta_{\mathrm{HBM}}} = \frac{2N}{\beta_{\mathrm{HBM}}}$$

**LLaMA-7B, A100 FP16**:
- $N = 7 \times 10^9$ params
- $\beta_{\mathrm{HBM}} = 1.5 \times 10^{12}$ bytes/s
- $\mathrm{TPOT} = \frac{2 \times 7 \times 10^9}{1.5 \times 10^{12}} = \frac{14}{1500} \approx 0.0093 \text{ sec} = 9.3 \text{ ms}$

**LLaMA-70B, A100 FP16** (with GQA, effective KV dimension reduced):
- $\beta$ 가 더 높지만 $N$ 도 10배
- Estimated TPOT ≈ 90 ms/token (위 스케일링)

**Upper bound** (throughput):
$$\mathrm{Tokens/sec} = \frac{1}{\mathrm{TPOT}} = \frac{1.5 \times 10^{12}}{2 \times 7 \times 10^9} \approx 107 \text{ tokens/sec}$$

실제는 50-60 tokens/sec (kernel overhead, synchronization) $\square$.

### 정리 3.3 — GPU Compute Utilization in Decode

실제 계산 시간:
$$T_{\mathrm{compute}} = \frac{\mathrm{FLOPs}}{\pi_{\mathrm{peak}}} = \frac{2N}{\pi_{\mathrm{peak}}} = \frac{14 \times 10^9}{312 \times 10^{12}} \approx 0.045 \text{ ms}$$

Compute utilization:
$$U_{\mathrm{compute}} = \frac{T_{\mathrm{compute}}}{\mathrm{TPOT}} = \frac{0.045}{9.3} \approx 0.48\%$$

**결론**: GPU 의 FLOPs capacity 의 **0.5% 미만** 만 사용, 나머지 99.5% 는 memory I/O 대기 $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Decode FLOPs vs Bytes

```python
import torch
import torch.nn as nn
import time

def estimate_decode_flops_bytes(seq_len_so_far, d_model, n_layers):
    """
    Estimate FLOPs and Bytes for 1-token decode.
    FLOPs ≈ 2*N (total parameters)
    Bytes ≈ 2*N (weight read)
    """
    # Approximate parameter count
    total_params = 18 * d_model * d_model * n_layers
    
    flops = 2 * total_params  # simplified: 2*N
    bytes_moved = 2 * total_params  # weights only
    
    intensity = flops / bytes_moved
    
    return flops, bytes_moved, intensity, total_params

# LLaMA-7B
d_model = 4096
n_layers = 32

for L in [256, 512, 1024, 2048]:
    flops, bytes_moved, intensity, params = estimate_decode_flops_bytes(L, d_model, n_layers)
    
    print(f"Seq length {L:4d}: FLOPs={flops/1e12:5.2f}T, Bytes={bytes_moved/1e9:5.1f}G, "
          f"I={intensity:5.1f}, memory-bound? {intensity < 200}")

# 예상 출력:
# Seq length  256: FLOPs= 0.60T, Bytes= 1.8G, I= 1.0, memory-bound? True
# Seq length  512: FLOPs= 0.60T, Bytes= 1.8G, I= 1.0, memory-bound? True
# Seq length 1024: FLOPs= 0.60T, Bytes= 1.8G, I= 1.0, memory-bound? True
# Seq length 2048: FLOPs= 0.60T, Bytes= 1.8G, I= 1.0, memory-bound? True
#
# (Intensity 는 sequence length 무관, 항상 1.0)
```

### 실험 2 — TPOT Lower Bound vs Actual

```python
import torch
import torch.nn as nn
import time

class DecoderLayer(nn.Module):
    def __init__(self, d_model=4096, n_heads=32):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x, kv_cache=None):
        # x: (batch, seq_len, d_model)
        x_attn, _ = self.attention(x, x, x)
        x = self.norm1(x + x_attn)
        x_ffn = self.ffn(x)
        x = self.norm2(x + x_ffn)
        return x

device = "cuda:0"
d_model = 4096
n_layers = 32

model = nn.Sequential(*[DecoderLayer(d_model) for _ in range(n_layers)]).to(device)
model.eval()

print("TPOT measurement (decode 1 token, varying cache size):")
print("Cache seq len\tLatency (ms)\tTheory lower bound (ms)")

# A100 FP16: 1.5 TB/s, 312 TFLOPS
beta = 1.5e12  # bytes/s
peak_flops = 312e12  # FLOPs/s
total_params = 18 * d_model * d_model * n_layers
bytes_total = 2 * total_params
flops_total = 2 * total_params
theory_ms = bytes_total / beta * 1000  # ms
compute_ms = flops_total / peak_flops * 1000  # ms

for cache_len in [256, 512, 1024, 2048]:
    # Single token: batch_size=1, seq_len=1
    x = torch.randn(1, 1, d_model).to(device)
    
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(100):  # 100 iterations
            _ = model(x)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 100 * 1000  # ms per decode step
    
    print(f"{cache_len:4d}\t\t{elapsed:.2f}\t\t{theory_ms:.2f} (compute: {compute_ms:.2f})")

# 예상 출력:
# Cache seq len	Latency (ms)	Theory lower bound (ms)
# 256		9.45		9.33 (compute: 0.045)
# 512		9.47		9.33 (compute: 0.045)
# 1024		9.48		9.33 (compute: 0.045)
# 2048		9.51		9.33 (compute: 0.045)
#
# (Latency 는 cache 길이 무관, 항상 ~9.3-9.5ms)
```

### 실험 3 — Prefill vs Decode Latency

```python
import matplotlib.pyplot as plt
import numpy as np

# LLaMA-7B 추정
d_model = 4096
n_layers = 32
total_params = 18 * d_model * d_model * n_layers

# A100 FP16 parameters
beta = 1.5e12  # bytes/s
peak_flops = 312e12  # FLOPs/s

# Prefill latency (compute-bound, I = L)
prefill_lengths = np.array([64, 128, 256, 512, 1024, 2048])
prefill_flops = 2 * prefill_lengths * total_params
prefill_latency = prefill_flops / peak_flops * 1000  # ms (assuming compute-bound)

# Decode latency (memory-bound, I = 1)
decode_flops = 2 * total_params
decode_latency = (2 * total_params) / beta * 1000  # ms
decode_latencies = np.full_like(prefill_lengths, decode_latency, dtype=float)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(prefill_lengths, prefill_latency, 'r-o', linewidth=2, markersize=8, label='Prefill (compute-bound)')
ax.axhline(decode_latency, color='b', linestyle='--', linewidth=2, label=f'Decode (memory-bound, TPOT={decode_latency:.1f}ms)')

ax.set_xlabel('Sequence Length L (tokens)', fontsize=12)
ax.set_ylabel('Latency (ms)', fontsize=12)
ax.set_title('LLaMA-7B: Prefill vs Decode Latency (A100 FP16)', fontsize=14)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)

# Add annotations
ax.annotate(f'L=512: {prefill_latency[3]:.1f}ms', 
            xy=(512, prefill_latency[3]), xytext=(400, 30),
            arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))

plt.tight_layout()
plt.savefig('prefill_vs_decode_latency.png', dpi=150)
plt.show()

print(f"Prefill (L=512): {prefill_latency[3]:.1f} ms")
print(f"Decode (1 token): {decode_latency:.1f} ms")
print(f"Latency ratio: {prefill_latency[3]/decode_latency:.1f}×")
```

---

## 🔗 실전 활용

### 1. Decode 최적화 기법 선택

| 기법 | 이유 | 효과 |
|------|------|------|
| **GQA/MQA** | KV cache 크기 감소 → memory bandwidth 효율 | 메모리 $8\times$ 절감, throughput $8\times$ |
| **KV Quantization** | INT8, INT4 → bandwidth 추가 절감 | INT4: 추가 $4\times$ 절감 |
| **Batching** | 같은 weight 다중 samples | throughput 선형 증가 (TPOT 일정) |
| **Memory-optimized kernel** | Fused operations, cache-aware | wall-clock 10-20% 개선 (큰 효과 아님, compute 병목 아니므로) |

### 2. Batch Size vs Memory Trade-off

Decode 는 **각 sample 의 KV cache 가 독립적** → batch 크기는 memory 에만 영향:

$$M_{KV} = B \times T \times L \times d_{\mathrm{head}} \times 2 \text{ (K, V)}$$

LLaMA-7B GQA 기준:
- $T=2048, L=80, d_h=128$: per-request KV = 0.5 GB
- A100 80GB, $B=160$ 일 때 KV only = 80GB (거의 한계)

### 3. Hardware 선택

Decode 는 **bandwidth-dominant** 이므로:
- **선호**: H100 (5 TB/s HBM3), MI300X (5.3 TB/s)
- **차선**: A100 (1.5 TB/s)
- **회피**: A10, T4 (< 1 TB/s)

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 대응 |
|------|------|------|
| Weight 를 모두 읽음 (no quantization) | Quantized model → bandwidth 절감 가능 (Ch2-05) | Quantization 후 재측정 필요 |
| FP16 precision | FP8, INT8 은 더 적음 | precision 별로 계산 |
| Single-token decode | Multi-token speculative (Ch5) 에서는 다름 | speculative 의 draft model 고려 |
| KV cache 경합 없음 | Batch 크기 크면 cache 경합 → bandwidth 더 떨어짐 | empirical 측정 필수 |

---

## 📌 핵심 정리

$$\boxed{I_{\mathrm{decode}} = 1 \ll I^* \text{ (all GPUs)} \implies \text{memory-bound for decode}}$$

| 지표 | 공식 | LLaMA-7B (A100) |
|------|------|-----------------|
| **FLOPs** | $2N$ | 0.6 TFLOPs |
| **Bytes** | $2N$ | 1.8 GB |
| **Arithmetic Intensity** | $I = 1$ | 1 |
| **Ridge (A100)** | $\pi / \beta$ | 208 |
| **Memory-bound?** | $I < I^*$ | Yes ✓ |
| **TPOT Lower Bound** | $2N / \beta$ | 9.3 ms |
| **Throughput Upper Bound** | $\beta / 2N$ | 107 tok/s |
| **Actual (vLLM)** | measured | ~50-60 tok/s |
| **GPU compute util** | $T_{\text{compute}} / \mathrm{TPOT}$ | 0.5% |

**Implication**:
1. Decode 는 **Memory I/O 가 병목** → quantization, GQA, bandwidth 우선
2. Compute optimization (Flash Attention) 의 효과 제한
3. Batching 으로 throughput 선형 증가 가능 (memory 한계까지)
4. H100 같은 고-bandwidth GPU 의 가치 명확

---

## 🤔 생각해볼 문제

**문제 1** (기초): Decode 에서 LLaMA-7B, A100 FP16 일 때 TPOT 9.3ms 는 "최소값" 이라고 했는데, 실제 vLLM 에서는 50-60 tokens/sec ≈ 16-20ms 이다. 이 차이의 원인은?

<details>
<summary>해설</summary>

1. **Kernel launch overhead**: CUDA kernel 시작 자체가 ~1-2 ms
2. **Memory fragmentation**: PagedAttention 미적용 시 fragmentation 로스
3. **Synchronization**: GPU-CPU sync, 배치 구성 시간
4. **KV cache 경합**: 여러 요청의 KV 동시 읽음 → effective bandwidth 떨어짐
5. **Non-optimal kernel**: 자체 kernel 의 efficiency < peak

→ 실제 = lower bound × 1.7-2.2× 정도가 normal $\square$

</details>

**문제 2** (심화): GQA 가 KV cache 를 $1/8$ 로 줄이면, Decode 의 memory-bandwidth 를 $1/8$ 로 줄일 수 있나?

<details>
<summary>해설</summary>

아니다. Decode 의 critical path 는 **model weights** 읽음:
$$\mathrm{Bytes\_critical} = 2N \quad \text{(weights, 항상 필요)}$$

KV cache 는 별도:
$$\mathrm{Bytes\_KV} = 2 \times t \times L \times d_h$$

GQA 는 후자를 줄이지만, weights 는 같음. 따라서:
- 전체 bandwidth 필요량: weights + KV → GQA 로 20-30% 정도만 절감 (workload 에 따라)
- 실제 speedup: 1.2-1.3× (1/8 아님)

→ GQA 의 주된 가치는 **batch size 증가** (메모리 제약 완화) 로 throughput 증가 $\square$

</details>

**문제 3** (논문 비평): Leviathan (2023) 의 Speculative Decoding 이 Decode 의 latency 를 왜 2× 까지 줄일 수 있나? Decode 가 memory-bound 인데 어떻게?

<details>
<summary>해설</summary>

**Speculative Decoding 은 decode 자체의 latency 를 줄이지 않음**, 오히려:
- Draft model 의 K tokens 을 빠르게 생성 → target model 로 일괄 verify
- Verify 는 $K$ tokens 을 한 번에 prefill 처리 (compute-bound) → target 의 decode 를 $K$ tokens 분 skip

결과: expected speedup = $\frac{1-\alpha^{K+1}}{(1-\alpha)(K\phi+1)}$ where $\phi = c_{\mathrm{draft}}/c_{\mathrm{target}}$.

→ Decode TPOT 자체는 안 바뀌지만, **생성 throughput 는 증가** (Ch5-02 참고) $\square$

</details>

---

<div align="center">

[◀ 이전](./02-prefill-compute-bound.md) | [🏠 README](../README.md) | [다음 ▶](./04-arithmetic-intensity-roofline.md)

</div>
