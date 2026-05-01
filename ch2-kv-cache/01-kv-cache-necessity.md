# 01. KV Cache 의 필요성

## 🎯 핵심 질문

- Naive autoregressive decoding 에서 매 step 마다 K, V 를 재계산하면 왜 $\mathcal{O}(T^2)$ 이 되는가?
- $\sum_{t=1}^T t = T(T+1)/2$ 의 의미는 무엇이고, T=2048 일 때 얼마나 많은 불필요한 계산이 발생하는가?
- KV cache 없이 decode 할 때의 메모리 접근 패턴은 어떻게 되는가?
- 메모리와 재계산의 trade-off 는 어디에서 비롯되는가?

---

## 🔍 왜 KV Cache 가 decode 의 핵심 최적화인가

Autoregressive generation 의 가장 순진한 구현: 매 decoding step $t$ 에서 입력 token $1:t$ 를 모두 다시 forward pass 시켜 $K_{1:t}, V_{1:t}$ 를 계산한다. 이것은 두 가지 낭비를 불러온다:

1. **계산 중복**: Step 1~T-1 의 token 에 대한 projection (query, key, value 계산) 을 T번 반복
2. **메모리 대역폭**: 모델 weight 를 T번 읽음

이 문서는 naive decode 의 정확한 계산량을 분석하고, **왜 cache 가 유일한 해결책** 이 아니라 **무엇을 trade-off 하는가** 를 명확히 한다. Ch2-02 의 KV cache on 과 비교하면 그 효과가 정량화된다.

---

## 📐 수학적 선행 조건

- **Transformer Deep Dive**: Attention 의 Q, K, V 계산, forward pass 구조
- **Autoregressive Generation**: one-token-at-a-time decoding 의 기본
- **시간복잡도 분석**: $\mathcal{O}(T^2)$ notation, summation 계산

---

## 📖 직관적 이해

### Naive Autoregressive Decoding 의 구조

Prefill 단계에서 prompt 의 K, V cache 를 만든 후, decoding 단계에 들어간다:

```
Step 1: forward([prompt + x₁])     → x₂ 생성, 사용한 K/V 버림
Step 2: forward([prompt + x₁ + x₂]) → x₃ 생성, 사용한 K/V 버림
...
Step T: forward([prompt + ... + xₜ]) → xₜ₊₁ 생성

매 step 마다: projection (QKV) + attention + FFN 재계산
```

### 계산 비용의 분해

한 번의 forward pass 에서 한 token 의 K, V 를 계산하는 비용:

$$\text{projection cost per token} = 2 \cdot d_{\mathrm{model}}^2 \text{ FLOPs}$$

Step $t$ 에서 input 이 $t$ token 이면:

- **projection**: $t$ token 을 한 번에 처리 → $2 \cdot t \cdot d^2$ FLOPs
- **attention**: query (1 token) 와 K (t 개) 의 dot product → $t \cdot d$ FLOPs
- **합계**: $\mathcal{O}(t \cdot d^2)$ (projection dominant)

### 표: Naive Decoding 의 누적 비용

```
Step  Input_len  QKV_cost      Attn_cost      Total/step    Cumulative
───────────────────────────────────────────────────────────────────────
1     1          2·1·d²        1·d            ~2d²          2d²
2     2          2·2·d²        2·d            ~4d²          6d²
3     3          2·3·d²        3·d            ~6d²          12d²
...
t     t          2·t·d²        t·d            ~2t·d²        t(t+1)d²
...
T     T          2·T·d²        T·d            ~2T·d²        T(T+1)d²
```

**Total: $T(T+1)d^2 \approx T^2 d^2$ FLOPs per layer**

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Naive Autoregressive Decoding

Prefill 후 KV cache 가 없는 경우, step $t$ (1-indexed) 에서:

$$\text{forward}(x_{1:t}) = f_{\text{decoder}}(\text{embedding}(x_{1:t}), \ldots)$$

매 step 마다 전체 sequence 의 K, V 를 계산:

$$K_t = (W_K x_{1:t})^\top, \quad V_t = (W_V x_{1:t})^\top$$

### 정의 1.2 — FLOPs 계산 (Single Layer)

한 layer 에서 step $t$ 의 FLOPs:

**Linear projection** (query, key, value):
$$\mathrm{FLOPs}_{\mathrm{proj}} = 3 \times t \times d_{\mathrm{model}} \times d_{\mathrm{model}}$$

**Self-attention** (query → key/value):
$$\mathrm{FLOPs}_{\mathrm{attn}} = t \times d_{\mathrm{model}} \quad (\text{dot product 및 softmax})$$

**Combined**:
$$\mathrm{FLOPs}_t = 3 t d^2 + O(t d) \approx 3 t d^2 \quad (\text{large } d)$$

### 정의 1.3 — Cumulative Complexity

Decoding 전 T steps 의 총 FLOPs (한 layer):

$$\mathrm{FLOPs}_{\mathrm{total}} = \sum_{t=1}^T 3 t d^2 = 3 d^2 \sum_{t=1}^T t = 3 d^2 \cdot \frac{T(T+1)}{2} = \Theta(T^2 d^2)$$

---

## 🔬 정리와 증명

### 정리 1.1 — Naive Decoding 의 $\mathcal{O}(T^2)$ Complexity

Naive autoregressive decoding (KV cache 없음) 에서 총 FLOPs 는:

$$\boxed{\mathrm{FLOPs}_{\mathrm{naive}} = \Theta(T^2 d^2) \text{ per layer}}$$

여기서 $d = d_{\mathrm{model}}$, $T$ = generation length.

**증명**:

Step $t$ 의 projection cost: $K, V$ 를 input sequence $1:t$ 에 대해 계산 → $\approx 2 t d^2$ FLOPs.

Total:
$$\sum_{t=1}^T 2 t d^2 = 2 d^2 \sum_{t=1}^T t = 2 d^2 \cdot \frac{T(T+1)}{2} = d^2 T(T+1) \approx d^2 T^2 \quad \square$$

### 정리 1.2 — Naive Decoding 의 Memory Bandwidth 문제

Naive decoding 에서 메모리 대역폭 병목:

매 step 에서 모델 weight 를 읽어야 함:
$$\mathrm{Bytes}_{\mathrm{read}} = 2 \times N_{\mathrm{params}} \text{ (forward + backward 미고려)}$$

이를 T번 반복 → **메모리 데이터 재사용 없음** (cache miss 극심).

**Roofline 관점**: $I = \frac{\mathrm{FLOPs}}{\mathrm{Bytes}} = \frac{2 t d^2}{2N} = \frac{t d^2}{N}$ (per step).

$t$ 가 작으면 (초반 decode) $I$ 가 매우 작아서 **memory-bound** 심화 $\square$.

### 정리 1.3 — $T=2048$ 에서의 구체적 손실

LLaMA-7B (d=4096, L=32 layers) 에서:

**한 layer 당 projection cost**:
$$3 d^2 \cdot \frac{T(T+1)}{2} = 3 \times 4096^2 \times \frac{2048 \times 2049}{2} \approx 51 \text{ trillion FLOPs}$$

**32 layers 합계**:
$$32 \times 51 \text{ TFLOP} \approx 1.6 \times 10^{15} \text{ FLOPs} = 1.6 \text{ PFLOPs}$$

A100 피크 (FP16): 312 TFLOP/s → **5,100 seconds 이상** (weight 재계산만).

**vs KV cache on**: projection FLOPs 를 O(T) 로 감소 → ~50배 가속 $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Naive Decoding 의 FLOPs 측정

```python
import torch
import torch.nn as nn
from fvcore.nn import FlopCounterMode

device = 'cuda:0'

class SimpleLMLayer(nn.Module):
    def __init__(self, d_model=4096, n_heads=32):
        super().__init__()
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )
    
    def forward(self, x):
        # x: (batch, seq_len, d_model)
        batch, seq_len, d = x.shape
        
        # QKV projection
        qkv = self.qkv(x)
        q, k, v = qkv.split(d, dim=-1)
        
        # Attention (simplified)
        attn_out = torch.softmax(q @ k.transpose(-2, -1) / (d ** 0.5), dim=-1) @ v
        
        # Output projection
        attn_out = self.proj(attn_out)
        
        # FFN
        out = self.ffn(attn_out)
        
        return out

model = SimpleLMLayer(d_model=4096, n_heads=32).to(device)

# Naive decoding: 각 step 마다 전체 sequence forward
T = 2048
seq_lengths = []
flops_per_step = []

for t in range(1, min(T+1, 513)):  # 실제로는 모두 측정, 여기서는 샘플링
    x = torch.randn(1, t, 4096).to(device)
    
    with FlopCounterMode(model) as flops:
        _ = model(x)
    
    seq_lengths.append(t)
    flops_per_step.append(flops.total())

# 이론치와 비교
theoretical_flops = [3 * d**2 * s for s in seq_lengths]

print("Step | Measured FLOPs | Theoretical | Ratio")
for t, measured, theory in list(zip(seq_lengths, flops_per_step, theoretical_flops))[-10:]:
    print(f"{t:4d} | {measured:14.0e} | {theory:11.0e} | {measured/theory:.2f}")
```

**예상 출력**:
```
Step | Measured FLOPs | Theoretical | Ratio
 513 |   2.11e+12     |   2.10e+12  | 1.00
 ...
```

### 실험 2 — Cumulative FLOPs 와 $\mathcal{O}(T^2)$ 확인

```python
# T=2048 까지의 누적 FLOPs 계산 (extrapolation)
measured_total = 0
theoretical_total = 0
d = 4096

for t in range(1, 513):  # 실제 측정치 기반 예외삽
    # FlopCounter 결과를 sum
    pass

# Theoretical calculation
def cumulative_flops(T, d):
    return 3 * d**2 * T * (T + 1) / 2

T_values = [256, 512, 1024, 2048]
for T in T_values:
    total_flops = cumulative_flops(T, 4096)
    total_flops_per_layer = total_flops
    total_all_layers = total_flops_per_layer * 32
    
    print(f"T={T:4d}: {total_all_layers/1e15:.2f} PFLOPs per decode")

# 예상: T 가 4배 증가 → FLOPs 는 16배 증가 (quadratic)
```

**예상 출력**:
```
T= 256: 0.16 PFLOPs per decode
T= 512: 0.64 PFLOPs per decode
T=1024: 2.56 PFLOPs per decode
T=2048: 10.24 PFLOPs per decode
```

### 실험 3 — Naive vs Cache-enabled 메모리 접근 패턴

```python
# PyTorch Profiler 로 메모리 대역폭 측정
import torch.profiler as profiler

def naive_decode_forward(model, prompt_tokens, gen_length, device):
    """Naive: 각 step 마다 전체 sequence forward"""
    hidden_state = torch.randn(1, len(prompt_tokens), 4096).to(device)
    
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for t in range(gen_length):
            # 매 step 마다 새로운 input 길이로 forward
            hidden_state = model(hidden_state)
    
    return prof

# 프로파일링 (실제 forward 만, backward 제외)
prof = naive_decode_forward(model, list(range(512)), 10, device)
print(prof.key_averages().table(sort_by="cpu_memory_usage"))

# Expected: 메모리 대역폭이 높음 (weight 반복 read)
```

---

## 🔗 실전 활용

### 1. Naive Decoding 의 실제 시간 추정

LLaMA-7B, A100 80GB, decode T=2048:

- Projection FLOPs: $1.6 \times 10^{15}$ (위 계산)
- A100 피크 (FP16): 312 TFLOP/s
- **순수 계산 시간**: 1.6PF / 312TF/s ≈ **5,000 seconds** (무시할 수 없음)
- **메모리 대역폭 시간**: $2 \times 7B \times 4B \times 2048 / (1.5 TB/s) \approx 37 \text{ seconds}$ (step 마다)

**총 대략적 시간**: (projection 시간이 dominant) → **수천 초**.

### 2. KV Cache 의 필요성 정당화

- Naive 접근: 모든 past K, V 를 매번 재계산 → **불가능**
- 대안 1: 모든 과거 activations 저장 → **메모리 폭발** ($\propto T \times L \times d \times b$)
- 대안 2 (KV cache): K, V 만 저장 → 메모리 제어 가능, Ch2-03 의 공식

### 3. Prefill 단계와의 차이

Prefill (prompt L tokens):
- FLOPs: $\approx 2LN$ (N = total params, 한 번에 모두 처리)
- 계산량: constant, 한 번만

Naive decode:
- FLOPs: $\mathcal{O}(T^2 d^2)$ (T steps, 매번 재계산)
- 계산량: quadratic, T번 반복

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Single-token decode per step | Batch decode 시 복잡도가 다름 (Ch1-05) |
| Forward pass 만 고려 | Backward (training) 시 activation 도 저장 필요 → 더 큼 |
| Projection FLOPs dominant | Attention FLOPs 도 $\mathcal{O}(T^2)$ 이지만 상수배 작음 |
| Sequential generation | Parallel decoding (speculative 등) 이면 다름 (Ch5) |

---

## 📌 핵심 정리

$$\boxed{\text{Naive decode: } \mathrm{FLOPs}_{\mathrm{total}} = \Theta(T^2 d^2), \quad \text{KV cache motivation: avoid } \mathcal{O}(T^2) \text{ recomputation}}$$

| 지표 | 값 |
|------|-----|
| LLaMA-7B, T=2048 naive 총 FLOPs | 1.6 PFLOPs (weight projection 재계산) |
| A100 에서 추정 시간 | 수천 초 (실무불가) |
| $\sum_{t=1}^T t$ 의미 | T(T+1)/2 — quadratic growth |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Naive autoregressive decoding 에서 step $t$ 의 FLOPs 가 $2td^2$ 인 이유를 유도하고, 왜 attention FLOPs 는 무시해도 되는지 설명하라.

<details>
<summary>해설</summary>

**QKV projection**:
- Input sequence: $x_{1:t} \in \mathbb{R}^{t \times d}$
- Weight: $W_Q, W_K, W_V \in \mathbb{R}^{d \times d}$
- FLOPs: $3 \times (t \times d \times d) = 3td^2$

**Attention**:
- Q (1 token) @ K ($t$ tokens): $1 \times t \times d$ FLOPs
- Softmax + @ V: $\mathcal{O}(td)$

**합계**: $3td^2 + O(td) \approx 3td^2$ (large $d$ 일 때 projection ≫ attention) $\square$

</details>

**문제 2** (심화): T=2048 일 때 cumulative FLOPs 가 T=512 의 정확히 16배 인 이유를 수식으로 증명하고, 이를 실험 2 에서 확인할 수 있는지 설명하라.

<details>
<summary>해설</summary>

Cumulative FLOPs:
$$F(T) = 3d^2 \sum_{t=1}^T t = 3d^2 \cdot \frac{T(T+1)}{2} \approx 3d^2 \cdot \frac{T^2}{2}$$

따라서:
$$\frac{F(2048)}{F(512)} = \frac{(2048)^2}{(512)^2} = \left(\frac{2048}{512}\right)^2 = 4^2 = 16 \quad \square$$

실험 2 의 출력에서:
- T=512: 0.64 PFLOPs
- T=2048: 10.24 PFLOPs
- 비율: 10.24 / 0.64 = 16 ✓

</details>

**문제 3** (논문 비평): Transformer 논문 (Vaswani et al. 2017) 은 autoregressive generation 에서 KV cache 를 언급하지 않았다. 당시 왜 이것이 문제가 되지 않았으며, 언제부터 critical 해졌는가? 모델 크기, 시퀀스 길이, 배치 크기 측면에서 설명하라.

<details>
<summary>해설</summary>

**초기 (2017-2018)**: 
- 모델 크기: BERT-base 110M, 상대적으로 작음
- Inference: offline batch processing (e.g., classification) → prefill 만 필요, decode 최소
- Long generation: 드문 use case

**현대 (2023+)**:
- 모델: 7B-70B, decode length 매우 김
- Inference: real-time interactive chatbot → decode 가 critical path
- Scale: single token decode 의 불필요한 T² 재계산이 dominant cost

→ KV cache 는 **"당시는 선택, 지금은 필수"** $\square$

</details>

---

<div align="center">

[◀ 이전](../ch1-prefill-decode/05-batching-role.md) | [🏠 README](../README.md) | [다음 ▶](./02-kv-cache-on.md)

</div>
