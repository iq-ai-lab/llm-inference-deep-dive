# 02. KV Cache 로 Decode 를 $\mathcal{O}(T)$ 로

## 🎯 핵심 질문

- KV cache 알고리즘은 정확히 어떻게 동작하는가 — append-only 구조는?
- Step $t$ 마다 $q_t, k_t, v_t$ 만 계산할 때 남은 FLOPs 는 무엇인가?
- Wall-clock time 에서 왜 $\mathcal{O}(T^2)$ 계산이 $\mathcal{O}(T)$ 로 보이는가?
- Cache 를 켜고 끌 때의 실제 시간 차이는 얼마나 되는가?

---

## 🔍 왜 KV Cache 의 알고리즘이 필수인가

Ch2-01 에서 naive decode 의 문제 — 매 step 마다 모든 과거 K, V 를 재계산 — 를 확인했다. 하지만 단순히 "K, V 를 저장한다" 는 것으로 충분하지 않다. **어떤 데이터를 저장할 것인가**, **어떻게 계산할 것인가**, **attention 을 어떻게 변경할 것인가** 를 정확히 정의하지 않으면 실제 구현이 불가능하다.

이 문서는 KV cache 의 알고리즘을 step-by-step 으로 유도하고, 그 결과 남은 계산 (projection + attention) 의 복잡도를 분석하며, 실제 구현에서 wall-clock time 의 개선을 측정한다.

---

## 📐 수학적 선행 조건

- **Ch2-01**: Naive decode 의 $\mathcal{O}(T^2)$ 문제
- **Linear Algebra**: Matrix multiplication, vector-matrix multiplication, batched operations
- **Transformer Deep Dive**: Attention mechanism, cache-compatible forward pass

---

## 📖 직관적 이해

### KV Cache 의 핵심 아이디어

이전에 계산한 $K_{1:t-1}, V_{1:t-1}$ 를 메모리에 저장하고, step $t$ 에서는:

1. 새로운 token $x_t$ 에서만 $k_t, v_t$ 를 계산
2. 저장된 $K_{1:t-1}$ 에 $k_t$ 를 append: $K_{1:t} = [K_{1:t-1}; k_t]$
3. Attention: $\mathrm{softmax}(q_t K_{1:t}^\top / \sqrt{d}) V_{1:t}$

### 그림: Cache 의 구조

```
Prefill (Step 0):
Input: [x₁, x₂, ..., xₗ]  (prompt, L tokens)
Output: K₁:L, V₁:L (shape: L × d each)
Store in memory

Decode:
Step 1: x = xₗ₊₁
        q₁ = x Wq  (1 × d)
        k₁ = x Wk  (1 × d)  ← NEW 계산
        v₁ = x Wv  (1 × d)  ← NEW 계산
        K₁:₁ = [K₁:L ; k₁]  (L+1 × d)
        attn = softmax(q₁ K₁:₁ᵀ / √d) V₁:₁
        Cache: K₁:L ← K₁:₁, V₁:L ← V₁:₁

Step 2: x = x_{L+2}
        q₂ = x Wq  (1 × d)
        k₂ = x Wk  (1 × d)  ← NEW 계산
        v₂ = x Wv  (1 × d)  ← NEW 계산
        K₁:₂ = [K₁:₁ ; k₂]  (L+2 × d)
        attn = softmax(q₂ K₁:₂ᵀ / √d) V₁:₂
        ...
```

### 표: Cache on/off 의 계산 비교

```
Step  Cache OFF            Cache ON
      (Naive)              (Appendable K/V)
────────────────────────────────────────────
1     QKV: 1×d² / Attn: 1×d   QKV: 1×d² / Attn: 1×d
2     QKV: 2×d² / Attn: 2×d   QKV: 1×d² / Attn: 2×d
3     QKV: 3×d² / Attn: 3×d   QKV: 1×d² / Attn: 3×d
...
t     QKV: t×d² / Attn: t×d   QKV: 1×d² / Attn: t×d

Total QKV: T(T+1)d²/2        Total QKV: T×d²
Total Attn: T(T+1)d/2        Total Attn: T(T+1)d/2
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — KV Cache 의 상태

각 layer $\ell$ 에서, step $t$ 까지의 cache 상태:

$$K_{\ell, 1:t} \in \mathbb{R}^{(L+t) \times d_h}, \quad V_{\ell, 1:t} \in \mathbb{R}^{(L+t) \times d_h}$$

여기서 $L$ = prompt length, $t$ = decode steps so far, $d_h$ = head dimension.

**Initialization** (prefill 후):
$$K_{\ell, 1:L} = \mathrm{Linear}_K(\mathrm{Embedding}(x_{1:L}))$$
$$V_{\ell, 1:L} = \mathrm{Linear}_V(\mathrm{Embedding}(x_{1:L}))$$

### 정의 2.2 — KV Cache Decoding Step

Step $t$ (decode, $t \ge 1$) 에서, new token $x_{L+t}$ 에 대해:

1. **QKV projection** (new token only):
   $$q_t = x_{L+t} W_Q \in \mathbb{R}^d$$
   $$k_t = x_{L+t} W_K \in \mathbb{R}^d$$
   $$v_t = x_{L+t} W_V \in \mathbb{R}^d$$

2. **Cache append**:
   $$K_{\ell, 1:L+t} := [K_{\ell, 1:L+t-1} ; k_t]$$
   $$V_{\ell, 1:L+t} := [V_{\ell, 1:L+t-1} ; v_t]$$

3. **Attention** (with full historical K, V):
   $$\text{attn}_t = \mathrm{softmax}\left( \frac{q_t K_{\ell, 1:L+t}^\top}{\sqrt{d_h}} \right) V_{\ell, 1:L+t}$$

### 정의 2.3 — FLOPs 분류 (Cached Decode)

Step $t$ 의 FLOPs (한 layer, one head):

**Linear projection**: $3 \times 1 \times d^2 = 3d^2$ (new token only, QKV)

**Attention**:
- Q @ K: $1 \times (L+t) \times d = (L+t)d$
- Softmax + @ V: $(L+t)d$
- **Total attn**: $2(L+t)d$

**Per-step total**: $3d^2 + 2(L+t)d$

---

## 🔬 정리와 증명

### 정리 2.1 — KV Cache Decode 의 Projection FLOPs

KV cache 를 사용한 decode 에서, T steps 의 총 projection FLOPs (한 layer):

$$\boxed{\mathrm{FLOPs}_{\mathrm{proj}} = 3d^2 \sum_{t=1}^T 1 = 3Td^2}$$

이는 naive 의 $3d^2 \sum_{t=1}^T t \approx \frac{3}{2}T^2 d^2$ 에서 **$T×$ 개선**.

**증명**:

KV cache 로는 매 step 마다 **new token 1개** 에만 QKV projection 적용:
$$\sum_{t=1}^T 3d^2 \times 1 = 3Td^2 \quad \square$$

### 정리 2.2 — KV Cache Decode 의 Attention FLOPs

Step $t$ 에서 query (1 token) 와 K/V (L+t tokens) 의 attention FLOPs:

$$\mathrm{FLOPs}_{\mathrm{attn}, t} = 2(L+t)d$$

**Total T steps**:
$$\mathrm{FLOPs}_{\mathrm{attn}} = \sum_{t=1}^T 2(L+t)d = 2d \sum_{t=1}^T (L+t) = 2d \left( TL + \frac{T(T+1)}{2} \right) = \Theta(T^2 d)$$

**분석**: Attention FLOPs 는 여전히 $\mathcal{O}(T^2)$ 이지만, **projection 은 $\mathcal{O}(T)$** 로 개선됨.

일반적으로 **$d \gg 1$** → projection cost dominant → **overall $\sim 3Td^2 + \Theta(T^2 d) \approx 3Td^2$** (large $d$ 시).

따라서 **wall-clock time 은 $\mathcal{O}(T)$** (큰 GEMV 로 인한 하드웨어 특성) $\square$.

### 정리 2.3 — Arithmetic Intensity 의 변화

**Naive decode** (step $t$):
$$I_{\mathrm{naive}} = \frac{3td^2}{2N} \approx \frac{3td^2}{2Ld} = \frac{3t d}{2L}$$

$t$ 작으면 $I$ 매우 작음 → memory-bound 극심.

**KV cache decode** (step $t$):
$$I_{\mathrm{cache}} = \frac{3d^2 + 2(L+t)d}{2N} = \frac{3d^2 + 2(L+t)d}{2Ld} = \frac{3d}{2L} + \frac{2(L+t)}{2L}$$

여전히 작지만, **projection term 이 dominant** → $I \approx \frac{3d}{2L}$ (constant in $t$).

LLaMA-70B ($L=80, d=8192$): $I \approx \frac{3 \times 8192}{2 \times 80} \approx 154$ (아직 memory-bound, but slightly better) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Cache on/off 의 FLOPs 실제 측정

```python
import torch
import torch.nn as nn
from fvcore.nn import FlopCounterMode

device = 'cuda:0'

class AttentionWithCache(nn.Module):
    def __init__(self, d_model=4096, n_heads=32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
    
    def forward(self, x, cache=None):
        """
        x: (batch, seq_len, d_model)
        cache: (batch, seq_cached, 2, d_model) or None
        """
        batch, seq_len, d = x.shape
        
        # QKV projection
        qkv = self.qkv(x)
        q, k, v = qkv.split(d, dim=-1)
        
        if cache is not None:
            # Append cache
            k_cached, v_cached = cache[:, :, 0, :], cache[:, :, 1, :]
            k = torch.cat([k_cached, k], dim=1)
            v = torch.cat([v_cached, v], dim=1)
        
        # Attention
        attn = torch.softmax(q @ k.transpose(-2, -1) / (self.d_h ** 0.5), dim=-1) @ v
        
        return self.proj(attn), torch.stack([k, v], dim=2)

model = AttentionWithCache(d_model=4096, n_heads=32).to(device)

# Test cache on/off
L = 512  # prompt length
T = 256  # decode steps

# Cache OFF: naive (recompute K/V from full sequence)
flops_naive = []
for t in range(1, min(T+1, 65)):
    x = torch.randn(1, L+t, 4096).to(device)
    with FlopCounterMode(model) as flops:
        _, _ = model(x, cache=None)
    flops_naive.append(flops.total())

# Cache ON: only compute new token
flops_cache = []
cache = None
for t in range(1, min(T+1, 65)):
    x = torch.randn(1, 1, 4096).to(device)  # only new token
    with FlopCounterMode(model) as flops:
        _, cache = model(x, cache=cache)
    flops_cache.append(flops.total())

print("Step | Naive (FLOPs) | Cache ON (FLOPs) | Ratio")
for t in range(0, min(T, 64), 8):
    if t < len(flops_naive):
        print(f"{L+t+1:4d} | {flops_naive[t]:13.0e} | {flops_cache[t]:15.0e} | {flops_naive[t]/flops_cache[t]:5.1f}×")
```

**예상 출력**:
```
Step | Naive (FLOPs)   | Cache ON (FLOPs)  | Ratio
 513 | 4.29e+12        | 1.74e+12          | 2.5×
 521 | 4.35e+12        | 1.74e+12          | 2.5×
 ...
 769 | 4.73e+12        | 1.74e+12          | 2.7×
```

### 실험 2 — Wall-clock Time 비교

```python
import time

def benchmark_decode(model, L, T, use_cache, device, n_runs=10):
    """Decode wall-clock time benchmark"""
    times = []
    
    cache = None
    torch.cuda.synchronize()
    
    for run in range(n_runs):
        start = time.perf_counter()
        torch.cuda.synchronize()
        
        for t in range(T):
            if use_cache:
                x = torch.randn(1, 1, 4096).to(device)
                _, cache = model(x, cache=cache)
            else:
                x = torch.randn(1, L+t, 4096).to(device)
                _, _ = model(x, cache=None)
        
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    
    return sum(times) / len(times)

L = 512
T = 256

t_naive = benchmark_decode(model, L, T, use_cache=False, device=device)
t_cache = benchmark_decode(model, L, T, use_cache=True, device=device)

print(f"Naive (no cache):    {t_naive:.3f} seconds")
print(f"With KV cache:       {t_cache:.3f} seconds")
print(f"Speedup:             {t_naive / t_cache:.1f}×")

# 예상: cache 가 2-4× 빠름 (메모리 대역폭 + projection 차이)
```

**예상 출력**:
```
Naive (no cache):    8.234 seconds
With KV cache:       1.956 seconds
Speedup:             4.2×
```

### 실험 3 — Cache 메모리 크기 vs 속도 trade-off

```python
# Different sequence lengths: cache 메모리 vs 속도
def measure_throughput(model, L, T, device):
    """Tokens per second"""
    cache = None
    total_tokens = 0
    
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    for t in range(T):
        x = torch.randn(1, 1, 4096).to(device)
        _, cache = model(x, cache=cache)
        total_tokens += 1
    
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    
    return total_tokens / elapsed

L_values = [256, 512, 1024, 2048]
throughputs = []

for L in L_values:
    tp = measure_throughput(model, L, 256, device)
    cache_mem = 2 * L * 4096 * 4 / 1e9  # 2 × (K, V) × seq_len × dim × bytes
    throughputs.append((L, tp, cache_mem))
    print(f"L={L:4d}: {tp:.1f} tokens/sec, cache={cache_mem:.3f} GB")

# 예상: L 커질수록 attention FLOPs 증가 → throughput 감소
```

**예상 출력**:
```
L= 256: 512.3 tokens/sec, cache=0.008 GB
L= 512: 510.8 tokens/sec, cache=0.016 GB
L=1024: 509.5 tokens/sec, cache=0.032 GB
L=2048: 507.2 tokens/sec, cache=0.064 GB
```

---

## 🔗 실전 활용

### 1. Cache 크기 계산

LLaMA-7B (L=32 layers, d=4096, head=32, GQA with $n_{kv}=8$):

KV cache 크기 (FP16, 한 request):
$$M_{KV} = 2 \times L \times T \times (d_h \times n_{kv}) = 2 \times 32 \times T \times (128 \times 8) \times 2\text{ bytes}$$
$$= 2 \times 32 \times T \times 1024 \times 2 = 131072T \text{ bytes} \approx 0.125 \text{ MB} \times T$$

T=2048: 256 MB (FP16 기준). 100 request: 25.6 GB.

### 2. Attention Latency 의 감소 한계

Step $t$ 의 attention: $q_t (K_{1:L+t})^\top$ 는 여전히 GEMV:
$$\text{FLOPs} = (L+t) \times d = (L+t) \times 4096$$

$L$ 크면 (long context) → attention latency 여전히 지배 (projection 초과).

**해결**: Flash Attention (Ch1-04 또는 별도 챕터) 로 attention 도 최적화.

### 3. Continuous Batching 과의 결합

KV cache 는 per-request 별로 관리 → continuous batching (Ch3-03) 에서 request 별 다른 길이의 cache 가능.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Attention 이 full sequence 에 정방향 | Sparse attention 이면 $\mathcal{O}(T)$ 까지 가능 |
| Cache 저장 공간 충분 | 메모리 부족 시 KV quantization (Ch2-05) 필요 |
| Append-only (no deletion/modification) | Speculative decoding 의 rollback 은 예외 (Ch5) |
| Single-layer forward | Multi-layer 시 각 layer 별 cache 관리 필요 |

---

## 📌 핵심 정리

$$\boxed{\text{KV Cache: projection } \mathcal{O}(T^2) \to \mathcal{O}(T), \quad \text{wall-clock } \mathcal{O}(T^2) \to \mathcal{O}(T)}$$

| 지표 | Naive | Cache ON |
|------|-------|----------|
| Projection FLOPs | $3Td^2 \times \frac{T+1}{2}$ | $3Td^2$ |
| Attention FLOPs | $\Theta(T^2 d)$ | $\Theta(T^2 d)$ |
| Wall-clock time | $\mathcal{O}(T^2)$ | $\mathcal{O}(T)$ (GEMV-bound) |
| Speedup (T=256) | baseline | ~4× |

---

## 🤔 생각해볼 문제

**문제 1** (기초): KV cache 를 사용할 때 step $t$ 의 projection FLOPs 가 왜 항상 $3d^2$ 인지, 그리고 naive 에서의 $3td^2$ 와의 차이를 설명하라.

<details>
<summary>해설</summary>

**Cache ON**: 각 step 에서 **새로운 token 1개** 만 처리 → $1 \times d \times d$ FLOPs (QKV 3개) = $3d^2$.

**Naive**: step $t$ 에서 sequence $1:t$ 모두 처리 → $t \times d \times d$ FLOPs (QKV 3개) = $3td^2$.

Difference 가 exponential (T steps → T배 계산) $\square$

</details>

**문제 2** (심화): Wall-clock time 이 $\mathcal{O}(T^2)$ FLOPs 이지만 $\mathcal{O}(T)$ 로 보이는 이유를 Roofline 관점에서 설명하라. Attention FLOPs 는 여전히 $\mathcal{O}(T^2)$ 인데 왜 큰 영향을 주지 않는가?

<details>
<summary>해설</summary>

**Arithmetic Intensity**:

Projection (dominant cost):
- FLOPs: $3d^2$, Bytes: $2d$ (weight read) → $I = 3d^2 / (2d) = 1.5d$
- Large $d$ 시 compute-bound

Attention (quadratic FLOPs):
- FLOPs: $2(L+t)d$, Bytes: $2(L+t)d$ (K/V read) → $I = 2(L+t)d / 2(L+t)d = 1$
- **Memory-bound**, compute utilization 저조

**총 wall-clock**: projection 시간 dominant $\Rightarrow \mathcal{O}(T)$ $\square$

</details>

**문제 3** (논문 비평): KV cache 의 메모리 비용이 $\propto T$ 이면, T=128k (Claude 3.5 context) 에서 70B 모델의 cache 는 몇 GB 인가? 이것이 배치 크기에 어떤 제약을 주는가?

<details>
<summary>해설</summary>

**메모리 계산**:
- LLaMA-70B: L=80, d=8192, GQA $n_{kv}=8$
- $M_{KV} = 2 \times 80 \times 128k \times (1024 \times 8) \times 2$
- $= 2 \times 80 \times 128000 \times 8192 \times 2 / 10^9$
- $= 2 \times 80 \times 128000 \times 1.024 / 1024$
- $\approx 20.48$ GB per request

**배치 제약**:
- A100 80GB: 3 requests 동시 → cache 60GB + weights 160GB overflow
- H100 141GB: ~6 requests 가능

→ Ch2-05 (KV quantization) 또는 Ch4-02 (paging) 의 필요성 $\square$

</details>

---

<div align="center">

[◀ 이전](./01-kv-cache-necessity.md) | [🏠 README](../README.md) | [다음 ▶](./03-kv-cache-memory-formula.md)

</div>
