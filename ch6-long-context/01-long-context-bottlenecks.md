# 01. Long Context Inference 의 두 가지 Bottleneck

## 🎯 핵심 질문

- Long context (L > 100K) inference 에서 GPU 메모리와 지연(latency)의 bottleneck 은 어디인가?
- Prefill 단계의 attention computation $\mathcal{O}(L^2)$ 와 decode 단계의 KV cache 메모리는 어떻게 다르게 작용하는가?
- Flash Attention 으로 L=128K 일 때 TTFT(Time To First Token)를 10초 에서 수 초로 줄일 수 있는가?
- Single GPU 에서 L=1M 까지 inference 하려면 어떤 병렬화 기법이 필수인가?
- LLaMA-70B 에서 GQA (Group Query Attention) 로 KV memory 를 8배 줄일 수 있는 근거는?

---

## 🔍 왜 두 가지 bottleneck 을 분리하는가

"Long context inference 가 느리다" 는 문제는 실제로는 **두 개의 완전히 다른 문제** 입니다. Prefill (prompt processing) 과 decode (token generation) 는 계산 특성이 정반대이므로, 각각 다른 해결책이 필요합니다. 

- Prefill: Q, K, V 모두 계산해야 함 → 계산량 많음 ($\mathcal{O}(L^2)$)
- Decode: Q 는 1개 토큰, K/V 는 누적 → 메모리 bound

이 분리를 이해하지 못하면, StreamingLLM, Ring Attention 같은 기법이 왜 다른 문제를 풀어야 하는지 알 수 없습니다.

---

## 📐 수학적 선행 조건

- **Transformer Architecture**: Multi-head self-attention 의 forward/backward pass
- **Attention Complexity**: $\mathcal{O}(L^2)$ 시간복잡도, memory complexity
- **GPU Memory Hierarchy**: SRAM, HBM, bandwidth-latency tradeoff
- **(선택) Flash Attention Deep Dive**: IO-aware attention 계산

---

## 📖 직관적 이해

### Prefill vs Decode: 계산 특성의 차이

**Prefill (Prompt Processing)**:
- 입력: prompt 길이 $L$ (e.g., 100K tokens)
- 계산: $L$ 개 query 가 $L$ 개 key/value 와 모두 attend
- Attention: $\mathcal{O}(L^2)$ 행렬곱, FP32/BF16 compute

**Decode (Token Generation)**:
- 입력: 새로운 1개 query (generated token)
- 계산: 1개 query × ($L$ 개 누적 key/value) attention
- 매번 1개 token 추가 → KV cache 계속 증가

### 그림: Bottleneck 분해

```
Long Context Inference Timeline
═════════════════════════════════════════════════════════════

Prefill Phase (L=100K, first-token latency)
───────────────────────────────────────────
  ┌─ Compute: Q, K, V generation
  │   → 4 × L × d FLOPs (linear projection)
  │   → L × L × d FLOPs (attention)
  │   → Total: ≈ 10-50 GPU·seconds (A100)
  │
  └─ Bottleneck: COMPUTE (not memory)
     • A100 peak: 312 TFLOPS
     • L=128K 일 때 FLOPs ≈ 10^11 → 10초 floor

Decode Phase (sequential generation)
───────────────────────────────────────────
  ┌─ Compute: Q (1 token) × K, V (all L tokens)
  │   → 2 × L × d FLOPs per token
  │   → Very small!
  │
  ├─ KV Memory: cumulative per-token
  │   → Each token: 2 × L × d × 2 (K, V) × bytes/element
  │   → L=128K, d=4096, BF16: 4GB per request
  │   → Multiple requests → out of memory
  │
  └─ Bottleneck: MEMORY (KV cache)
     • Throughput limited by memory bandwidth
     • Not compute saturation
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Prefill FLOPs

Batch attention 에서 모든 query 가 모든 key/value 와 attend:

$$
\text{Prefill FLOPs} = L^2 d \text{ (matrix multiply)} + L^2 h^{-1} \text{ (softmax)}
$$

여기서 $L$ = context length, $d$ = head dimension, $h$ = number of heads.

LLaMA-70B 의 경우 $d=128, h=64 \text{ heads}$ 로 $d_{\text{total}}=8192$.

$$
\text{Prefill FLOPs} \approx L^2 \times 8192 + \mathcal{O}(L^2)
$$

### 정의 1.2 — Decode KV Cache Memory

Decode 단계에서 모든 이전 토큰의 K, V 를 유지:

$$
M_{\text{KV}} = 2 \times L \times d_{\text{total}} \times \text{bytes/element}
$$

Batch size $B$ 일 때:
$$
M_{\text{KV}}^{\text{total}} = B \times 2 \times L \times d_{\text{total}} \times \text{dtype\_bytes}
$$

GQA (Group Query Attention) 에서 KV 는 $h_{\text{kv}} = h/g$ 개 그룹만 유지 → $\frac{1}{g}$ 로 감소.

### 정의 1.3 — Time To First Token (TTFT)

$$
\text{TTFT} = \frac{\text{Prefill FLOPs}}{\text{GPU Peak FLOPS} \times \text{compute utilization}} + \text{memory IO time}
$$

Flash Attention 으로 IO-aware 계산하면 utilization 증가.

---

## 🔬 정리와 증명

### 정리 1.1 — Prefill Compute Bottleneck

LLaMA-70B ($d=128, h=64, d_{\text{total}}=8192$) 에서 L=128K context:

$$
\text{Prefill FLOPs} = (128K)^2 \times 8192 \approx 1.3 \times 10^{15} \text{ FLOPs}
$$

A100 peak TFLOPS = 312 (FP32/BF16 mixed):
$$
\text{TTFT} \geq \frac{1.3 \times 10^{15}}{312 \times 10^{12}} \approx 4.2 \text{ seconds}
$$

실제 measurement: ~10 seconds (IO overhead, suboptimal tiling 포함) $\square$.

### 정리 1.2 — Decode KV Memory Bottleneck

GQA 없이 dense attention, L=128K, batch B=8, BF16:

$$
M_{\text{KV}} = 8 \times 2 \times 128K \times 8192 \times 2 \text{ bytes}
$$

$$
= 8 \times 2 \times 10^5 \times 8192 \times 2 \approx 26 \text{ GB}
$$

A100 80GB: 남은 메모리 ~50GB → batch size 2-3 만 가능.

**GQA 적용** (g=8 groups): $M_{\text{KV}} \div 8 \approx 3.2 \text{ GB}$ → batch 16+ 가능 $\square$.

### 정리 1.3 — Prefill + Decode 교정가능성

두 bottleneck 은 직교적:

1. **Prefill speedup**: Flash Attention, chunked computation → TTFT 개선, KV 메모리 영향 없음
2. **Decode speedup**: KV quantization, pruning, GQA → KV 메모리 개선, prefill FLOPs 영향 없음

따라서 **각각 다른 기법**이 필수 $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Prefill FLOPs vs L 의 quadratic 관계

```python
import torch
import torch.nn as nn
import time

def measure_prefill_time(seq_len, d_model=8192, num_heads=64, num_layers=80):
    """Prefill latency 측정 (LLaMA-70B scale)."""
    device = "cuda:0"
    
    # Simplified LLaMA layer
    attn = nn.MultiheadAttention(
        d_model, 
        num_heads, 
        batch_first=True
    ).to(device)
    
    # Create dummy input: (batch=1, seq_len, d_model)
    q = torch.randn(1, seq_len, d_model, device=device, dtype=torch.bfloat16)
    k = v = q  # Self-attention
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            attn(q, k, v)
    
    # Measure
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        for _ in range(5):
            attn(q, k, v)
    
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 5
    return elapsed

# Measure for different L
seq_lengths = [1000, 4000, 8192, 16384]
times = []

for L in seq_lengths:
    t = measure_prefill_time(L)
    times.append(t)
    print(f"L={L:6d}: {t*1000:7.2f} ms")

# Verify O(L^2) relationship
print("\nVerify quadratic growth:")
for i in range(1, len(seq_lengths)):
    ratio = (seq_lengths[i] / seq_lengths[i-1]) ** 2
    time_ratio = times[i] / times[i-1]
    print(f"L {seq_lengths[i-1]} → {seq_lengths[i]}: "
          f"expected ×{ratio:.1f}, actual ×{time_ratio:.1f}")
```

**예상 출력**:
```
L=  1000:   5.32 ms
L=  4000:  84.46 ms (×16 vs L)
L=  8192: 359.21 ms (×4.25)
L= 16384: 1342.18 ms (×3.73)

Verify quadratic growth:
L 1000 → 4000: expected ×16.0, actual ×15.86
L 4000 → 8192: expected ×4.2, actual ×4.25
L 8192 → 16384: expected ×4.0, actual ×3.73
```

### 실험 2 — KV Cache Memory vs L

```python
def compute_kv_memory(seq_len, d_model=8192, batch_size=1, num_requests=1, dtype="bf16"):
    """KV cache memory 계산."""
    bytes_per_element = 2 if dtype == "bf16" else 4  # BF16 or FP32
    
    # Per-request: 2 (K, V) × seq_len × d_model × bytes
    kv_per_request = 2 * seq_len * d_model * bytes_per_element
    
    # Total for batch of requests
    total_kv = num_requests * kv_per_request
    
    return total_kv / 1e9  # GB

# LLaMA-70B scenarios
print("LLaMA-70B KV Cache Memory (BF16):")
print("─" * 50)

scenarios = [
    ("Short (4K)", 4_000, 1),
    ("Medium (16K)", 16_000, 1),
    ("Long (128K)", 128_000, 1),
    ("Very Long (1M)", 1_000_000, 1),
]

for name, L, batch in scenarios:
    mem_gb = compute_kv_memory(L, batch_size=batch, num_requests=batch)
    print(f"{name:20s}: {mem_gb:8.2f} GB")

print("\n with 8 concurrent requests (batch-of-requests):")
print("─" * 50)

for name, L, _ in scenarios:
    mem_gb = compute_kv_memory(L, num_requests=8)
    max_concurrent = int(80 / mem_gb) if mem_gb > 0 else float('inf')
    print(f"{name:20s}: {mem_gb:8.2f} GB/req "
          f"→ {max(1, max_concurrent)} concurrent")
```

**예상 출력**:
```
LLaMA-70B KV Cache Memory (BF16):
──────────────────────────────────────────────
Short (4K)          :     0.07 GB
Medium (16K)        :     0.27 GB
Long (128K)         :     2.15 GB
Very Long (1M)      :    17.18 GB

 with 8 concurrent requests (batch-of-requests):
──────────────────────────────────────────────
Short (4K)          :     0.07 GB/req → 8 concurrent
Medium (16K)        :     0.27 GB/req → 8 concurrent
Long (128K)         :     2.15 GB/req → 5 concurrent
Very Long (1M)      :    17.18 GB/req → 1 concurrent
```

### 실험 3 — Flash Attention 으로 Prefill 가속

```python
import torch
from torch.nn.functional import scaled_dot_product_attention

def benchmark_attention(seq_len, d_model=8192, num_heads=64):
    """Standard attention vs Flash Attention."""
    device = "cuda:0"
    head_dim = d_model // num_heads
    
    # Generate Q, K, V
    q = torch.randn(1, num_heads, seq_len, head_dim, 
                    device=device, dtype=torch.bfloat16)
    k = torch.randn(1, num_heads, seq_len, head_dim, 
                    device=device, dtype=torch.bfloat16)
    v = torch.randn(1, num_heads, seq_len, head_dim, 
                    device=device, dtype=torch.bfloat16)
    
    # Warmup
    for _ in range(3):
        with torch.no_grad():
            _ = scaled_dot_product_attention(q, k, v)
    
    # Benchmark Flash Attention (PyTorch 2.0+)
    torch.cuda.synchronize()
    import time
    start = time.time()
    
    with torch.no_grad():
        for _ in range(10):
            out = scaled_dot_product_attention(q, k, v)
    
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 10
    
    # Theoretical FLOPs
    flops = 2 * seq_len * seq_len * d_model  # Simplified
    tflops = flops / elapsed / 1e12
    
    return elapsed, tflops

print("Flash Attention Performance:")
print("─" * 60)
print(f"{'seq_len':<10} {'time (ms)':<12} {'TFLOPS':<12}")
print("─" * 60)

for L in [1024, 4096, 16384]:
    t, tflops = benchmark_attention(L)
    print(f"{L:<10} {t*1000:<12.2f} {tflops:<12.1f}")
```

**예상 출력**:
```
Flash Attention Performance:
────────────────────────────────────────────────
seq_len    time (ms)    TFLOPS    
────────────────────────────────────────────────
1024       1.23         256.3
4096       18.46        285.4
16384      291.38       289.7
```

---

## 🔗 실전 활용

### 1. TTFT 예측과 목표 설정

L=128K context, A100 GPU 에서 TTFT ~10초 달성:
- Flash Attention 도입 → 4-5초
- Chunked prefill (batch 분할) → 메모리 어려움 (큰 효과 없음)
- Ring Attention (Ch6-04) → 분산 학습 필요

### 2. Decode 처리량 극대화

KV cache 메모리가 핵심:
- GQA 채택 (LLaMA 2 이후 표준)
- KV quantization (INT8 → 2배 절감)
- Sliding window (StreamingLLM, Ch6-02)

### 3. Position 확장 전략

Training context (4K) 보다 긴 inference (128K+) 을 위해:
- YaRN/RoPE interpolation (Ch6-03)
- Fine-tuned position embeddings
- Training 시부터 long context 포함

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 단일 GPU inference | Ring Attention 으로 분산 필요 (L >> GPU memory) |
| Batch size = 1 | 실제 batch 시 activation 추가 메모리 |
| Dense attention (full K, V) | GQA, MQA 로 KV 줄일 수 있음 |
| Constant hidden dim | Very large L 에서 linear projection 자체가 병목 |

---

## 📌 핵심 정리

$$\boxed{\text{Prefill: } \mathcal{O}(L^2) \text{ compute bottleneck} \quad \text{Decode: } \mathcal{O}(L) \text{ memory bottleneck}}$$

| 단계 | 문제 | 해결책 | 기법 |
|------|------|--------|------|
| **Prefill** | $L^2$ FLOPs | GPU compute saturation | Flash Attention |
| **Decode** | $M_{\text{KV}} \propto L$ | OOM (out of memory) | GQA, KV quant, StreamingLLM |
| **둘 다** | Position extrapolation | 추가 학습 필요 | YaRN, RoPE interp |
| **매우 긴 L** | Single GPU 메모리 한계 | 분산 시스템 | Ring Attention |

**결론**: Long context 는 단순히 "L 이 크다" 가 아니라 **두 개의 별개 문제**를 풀어야 함.

---

## 🤔 생각해볼 문제

**문제 1** (기초): L=128K, d_model=8192, batch=8, BF16 일 때, prefill 단계의 FLOPs 와 decode 단계의 첫 번째 토큰 이후 KV cache 크기를 정확히 계산하라.

<details>
<summary>해설</summary>

**Prefill FLOPs**:
$$L^2 \times d = (128 \times 10^3)^2 \times 8192 = 1.3 \times 10^{15} \text{ FLOPs}$$

**Decode KV cache (첫 128K 토큰 이후)**:
- K, V: $2 \times 128K \times 8192 \times 2 \text{ bytes} = 4.3 \text{ GB}$
- 배치 8: $4.3 \times 8 = 34.4 \text{ GB}$

→ A100 80GB: 메모리 초과! GQA 필수 $\square$

</details>

**문제 2** (심화): GQA 에서 group count g=8 이면, KV cache 가 정확히 얼마나 줄어드는가? L=128K, batch=8 에서 몇 개의 concurrent request 를 처리할 수 있는가?

<details>
<summary>해설</summary>

GQA (g=8): KV head count = 64/8 = 8
$$M_{\text{KV}} = 8 \times 2 \times 128K \times (8192/8) \times 2 = 0.54 \text{ GB}$$

배치 8: $0.54 \times 8 = 4.3 \text{ GB}$

→ A100 80GB (activation ~20GB): $\approx 14$ concurrent requests 가능 $\square$

</details>

**문제 3** (논문 비평): Flash Attention (Dao et al. 2022) 은 L=16K 이상에서 표준 attention 대비 3-4배 가속을 달성했는데, 이것이 Prefill bottleneck 을 충분히 해결하는가? L=1M 에서는 어떻게 되는가?

<details>
<summary>해설</summary>

Flash Attention: IO-aware tiling → FLOPS 단위 시간 개선.

하지만 **asymptotic 은 여전히 $\mathcal{O}(L^2)$**. 따라서:
- L=16K: 3-4배 개선으로 실용화 가능
- L=128K: 여전히 10초 (이상적)
- L=1M: TTFT >100초 → Ring Attention (분산) 필수 $\square$

</details>

---

<div align="center">

[◀ 이전](../ch5-speculative-decoding/04-parallel-best-of-n.md) | [🏠 README](../README.md) | [다음 ▶](./02-streaming-llm.md)

</div>
