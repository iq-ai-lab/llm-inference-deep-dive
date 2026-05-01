# 01. Autoregressive Generation 의 두 단계

## 🎯 핵심 질문

- Autoregressive decoding 은 왜 정확히 두 개의 구분되는 단계 (prefill, decode) 로 분해되는가?
- Prefill 단계에서 입력 prompt $x_{1:L}$ 은 어떻게 처리되고, 그 결과는 무엇인가?
- Decode 단계에서 각 token $x_{L+1}, \ldots, x_{L+T}$ 는 왜 1개씩만 생성되는가 — batching 과는 독립적으로?
- 전체 latency $T_{\mathrm{total}}$ 을 TTFT 와 TPOT 로 어떻게 분해하고, 두 지표의 역할은 무엇인가?
- 같은 computation 을 수행해도 두 단계가 서로 다른 최적 scheduling 과 hardware utilization 을 갖는 이유는?

---

## 🔍 왜 이 시스템 기법이 실전 서빙에 필수인가

LLM 을 실시간으로 서빙할 때 사용자는 두 가지 타이밍을 경험합니다: (1) **첫 단어가 화면에 나타날 때까지의 지연** (Time to First Token, TTFT) — 이를 체감 latency 라 하며 일반적으로 500ms 이상이면 "느리다" 고 느낌. (2) **이후 단어들이 계속 나타나는 속도** (Time per Output Token, TPOT) — 이는 initial latency 이후의 throughput 이며 50-100ms/token 정도가 체감 기준.

이 두 지표는 **완전히 다른 compute/memory 특성에서 비롯되며**, 따라서 같은 기법으로 동시에 최적화될 수 없습니다. Prefill 과 decode 를 구분하는 것은 단순한 알고리즘적 편의가 아니라, **어떻게 GPU 시간과 메모리를 할당할지, batch size 를 얼마나 크게 할지, language model 을 어떻게 배치할지** 를 결정하는 architectural foundation 입니다.

이 문서는 Autoregressive generation 의 수학적 정의부터 출발해 두 단계의 latency 분해식을 유도하고, Ch1-02~05 의 Roofline 분석이 왜 이 구분을 요구하는지를 설명합니다.

---

## 📐 수학적 선행 조건

- **LLM Pretraining Deep Dive** — Transformer 의 forward pass, multi-head attention, FFN 구조, hidden dimension $d$, layer 수 $L$
- **Transformer Deep Dive** — Token embedding, positional encoding, autoregressive masking
- **Linear Algebra Deep Dive** — Matrix-vector product 의 시간복잡도, memory layout, cache hierarchy
- (선택) **CNN Deep Dive (Roofline 섹션)** — FLOPs vs Bytes, memory-bound vs compute-bound 의 기초

---

## 📖 직관적 이해

### Autoregressive Generation 의 순서

LLM 의 생성 과정은 다음과 같습니다:

$$
x_{L+1} \sim p_\theta(x_{L+1} \mid x_{1:L}), \quad x_{L+2} \sim p_\theta(x_{L+2} \mid x_{1:L+1}), \quad \ldots, \quad x_{L+T} \sim p_\theta(x_{L+T} \mid x_{1:L+T-1})
$$

각 step 에서 모델은 이전까지의 모든 token 을 입력으로 받아 다음 token 의 확률분포를 계산합니다.

### 두 단계의 개념적 분리

이 생성 과정은 두 개의 qualitatively 다른 단계로 나뉩니다:

**Prefill 단계 (Prompt Processing)**:
- 입력: 사용자 prompt $x_{1:L}$ (예: 질문, few-shot example)
- 작업: $L$ 개의 token 을 **모두 동시에** forward pass 로 처리
- 출력: (1) 첫 생성 token 의 logits → argmax or sampling 으로 $x_{L+1}$ 결정, (2) 모든 layer 의 key/value 벡터 저장 (KV cache 초기화)
- Latency: $T_{\mathrm{prefill}}$ — prompt 길이 $L$ 에 크게 의존

**Decode 단계 (Generation)**:
- 입력: 현재까지의 sequence $x_{1:t}$ (초기값 $t=L+1$)
- 작업: **1개의 새 token 만** forward pass 로 처리 (이전 token 들의 KV cache 재사용)
- 출력: 다음 token 의 logits → sampling 으로 $x_{t+1}$ 결정, KV cache 에 $k_t, v_t$ append
- Latency per token: $\mathrm{TPOT}$ — 일반적으로 L 에 약하게만 의존 (KV cache 덕분)
- 반복: Total $T$ tokens 생성할 때까지 decode 를 $T$ 번 반복

### 그림: Latency 분해

```
┌─────────────────────────────────────────────────────────────────┐
│  사용자 질문 입력                                               │
│  "청소년 지문 인식 서비스의 프라이버시 이슈는?"                │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
          ╔════════════════════════════════════╗
          ║   PREFILL (한 번)                  ║ ← TTFT 동안
          ║ • L=512 tokens 동시 처리            ║
          ║ • MultiHeadAttention O(L²d)        ║
          ║ • FFN O(Ld² FLOPs)                 ║
          ║                                    ║
          ║ 결과: $K_{1:L}, V_{1:L}$ cache    ║
          ║      + 첫 token logits             ║
          ╚════════════════════════════════════╝
                           │
                    _____ TTFT (500ms)
                    (첫 단어 화면 나타남)
                           ▼
          ╔════════════════════════════════════╗
          ║  DECODE (T 번 반복, T=100)        ║
          ║  ═════════════════════════════    ║
          ║  Step 1: 1 token in → attention  ║
          ║          O(Ld) query + O(L) atten║ ← TPOT
          ║          + FFN → next token      ║
          ║  [append $k_1, v_1$ to cache]   ║
          ║  ─────────────────────────────── ║
          ║  Step 2: [same]                  ║
          ║  ...                              ║
          ║  Step 100: [same]                ║
          ╚════════════════════════════════════╝
                           │
         (100 × TPOT ≈ 5 seconds, 계속 단어 출력)
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Autoregressive Decoding Process

Token sequence $x_{1:L+T} = x_1, x_2, \ldots, x_{L+T}$ 에서:
- **Prefix (입력)**: $x_{1:L}$ — user prompt, context
- **Generation (출력)**: $x_{L+1:L+T}$ — model-generated tokens

Autoregressive generation:
$$
x_{t+1} \sim p_\theta(x_{t+1} \mid x_{1:t}), \quad t = L, L+1, \ldots, L+T-1
$$

각 step 에서 model forward pass $f_\theta(x_{1:t}) \to \mathbb{R}^{|\mathcal{V}|}$ (logits) 를 계산.

### 정의 1.2 — Prefill Phase

**한 번의 forward pass** 로 모든 prefix tokens 를 처리:

$$
\mathrm{prefill}(x_{1:L}) = \begin{cases}
\text{logits}_L = f_\theta(x_{1:L}) \in \mathbb{R}^{|\mathcal{V}|} & \text{(출력 token 분포)} \\
K_{\mathrm{cache}} = [k_1, k_2, \ldots, k_L] \in \mathbb{R}^{L \times L \times d_{\mathrm{head}}} & \text{(key cache)} \\
V_{\mathrm{cache}} = [v_1, v_2, \ldots, v_L] \in \mathbb{R}^{L \times L \times d_{\mathrm{head}}} & \text{(value cache)}
\end{cases}
$$

여기서 $L$ 은 총 layer 수, $d_{\mathrm{head}}$ 는 attention head 당 dimension.

### 정의 1.3 — Decode Phase

**Iterative forward passes** 로 한 번에 1 token 씩 생성:

$$
\mathrm{decode}^{(t)}(x_t, K_{\mathrm{cache}}, V_{\mathrm{cache}}) = \begin{cases}
\text{logits}_t = f_\theta(x_t; K_{\mathrm{cache}}, V_{\mathrm{cache}}) \in \mathbb{R}^{|\mathcal{V}|} & \text{(다음 token 분포)} \\
x_{t+1} \sim p_\theta(\cdot \mid x_t; \text{cache}) & \text{(새 token sampling)} \\
\text{append } k_t \to K_{\mathrm{cache}}, \, v_t \to V_{\mathrm{cache}} & \text{(cache update)}
\end{cases}
$$

총 $T$ 번 반복하며, 각 iteration $t=L, \ldots, L+T-1$ 에서 cache 크기가 1씩 증가.

### 정의 1.4 — Latency Decomposition

End-to-end 사용자 latency:

$$
T_{\mathrm{total}} = T_{\mathrm{prefill}} + \sum_{t=L}^{L+T-1} T_{\mathrm{decode}}^{(t)}
$$

**Constant decode latency 가정** (KV cache 로 인해 $T_{\mathrm{decode}}^{(t)} \approx \mathrm{TPOT}$ 일정):

$$
\boxed{T_{\mathrm{total}} = \mathrm{TTFT} + (T - 1) \cdot \mathrm{TPOT}}
$$

where:
- $\mathrm{TTFT}$ = Time to First Token = $T_{\mathrm{prefill}}$ (첫 logits 까지)
- $\mathrm{TPOT}$ = Time per Output Token = 평균 decode iteration latency
- $T$ = 생성 token 총 수

---

## 🔬 정리와 증명/분석

### 정리 1.1 — 두 단계의 Computational 차이

**Prefill**:
- Computation: 모든 prefix pair $(i,j)$, $i,j \in [1,L]$ 에 대해 attention score $q_i \cdot k_j$ 계산
  $$\mathrm{Attention\_FLOPs} = 2L^2 d$$
- 또한 FFN projection: $L \times (d \to 4d \to d)$
  $$\mathrm{FFN\_FLOPs} = 2L \cdot 2 d^2 = 4Ld^2$$
- **총**: $\mathcal{O}(L^2d + Ld^2)$, 일반적으로 $L < d$ 이므로 $\mathcal{O}(Ld^2)$ dominant

**Decode (1 token)**:
- Computation: query $q_t$ 와 모든 cached key $k_{1:t}$ 와의 product 만
  $$\mathrm{Attention\_FLOPs} = 2td$$
- FFN: same (1 token)
  $$\mathrm{FFN\_FLOPs} = 4d^2$$
- **총**: $\mathcal{O}(td + d^2) \approx \mathcal{O}(d^2)$ (since $t \le L+T$ 이지만 $d$ 의 차수 보다 낮음)

**상대 비율** (per token):
$$\frac{\mathrm{Prefill\_FLOPs}/L}{\mathrm{Decode\_FLOPs}} \approx \frac{d^2}{d^2} \approx 1 \quad \text{(FFN dominant)} \quad \text{ or } \quad \frac{L^2d}{d^2} \approx L \quad \text{(attention dominant)}$$

**핵심**: Prefill 은 **입력 길이 $L$ 에 따라 FLOPs 가 scale**, decode 는 거의 일정 $\square$.

### 정리 1.2 — KV Cache 없을 때 Decode 의 비용

Naive autoregressive (KV cache 없음):
- Step $t$ 에서 전체 sequence $x_{1:t}$ 를 다시 forward pass
- Attention: $\sum_{t=L}^{L+T-1} 2t \cdot d = 2d \sum_{t=L}^{L+T-1} t \approx 2d \left[ \frac{(L+T)^2}{2} - \frac{L^2}{2} \right] = \mathcal{O}(T \cdot (L+T) \cdot d)$

**예시** ($L=512, T=2048, d=4096$):
$$2d \times \sum t \approx 2 \times 4096 \times \frac{(512+2048)^2}{2} \approx 27 \text{ Trillion FLOPs per layer}$$

**vs KV cache 있음**: $\mathcal{O}(T \cdot d)$ 로 절감.

**비용 감소**: $\frac{27T}{T \times 4096} \approx 6.6$ 배 감소 (layer 제외) $\square$.

### 정리 1.3 — TTFT 와 TPOT 의 역할

**TTFT (Time to First Token)**는 사용자 perceived latency 의 시작점:
- SLA/SLO: 일반적으로 TTFT < 500ms (interactive 한 느낌)
- 최적화 목표: parallelism (batching 은 prefill 에서 여러 요청을 동시에) 과 deadline 의 trade-off

**TPOT (Time per Output Token)**는 generation speed:
- SLA/SLO: 일반적으로 TPOT < 50-100ms (매끄러운 streaming 느낌, 50 tok/s ≈ 20ms)
- 최적화 목표: GPU memory bandwidth (decode 는 memory-bound) 활용

**Trade-off**:
- Prefill 을 aggressive batching 으로 빠르게 처리 → 많은 요청이 동시에 decode 진입 → GPU memory 압박 → TPOT 증가
- 반대로 TPOT 우선 (batch 작게) → TTFT 증가 (prefill 이 queue 에서 대기)

---

## 💻 PyTorch 구현 검증

### 실험 1 — Prefill 과 Decode 의 latency 측정

```python
import torch
import torch.nn as nn
import time

class SimpleTransformer(nn.Module):
    def __init__(self, d_model=4096, n_heads=32, n_layers=32, vocab_size=32000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=4*d_model, batch_first=True)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)
    
    def forward(self, input_ids, kv_cache=None):
        x = self.embedding(input_ids)  # (batch, seq_len, d_model)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(x)  # (batch, seq_len, vocab_size)
        return logits

device = "cuda:0"
model = SimpleTransformer().to(device)
model.eval()

# Prefill 측정 (L=512)
prefill_lengths = [64, 256, 512, 1024]
prefill_times = []

with torch.no_grad():
    for L in prefill_lengths:
        input_ids = torch.randint(0, 32000, (1, L)).to(device)
        
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(10):  # 10 iterations
            _ = model(input_ids)
        torch.cuda.synchronize()
        elapsed = (time.time() - start) / 10 * 1000  # ms
        
        prefill_times.append(elapsed)
        print(f"Prefill L={L:4d}: {elapsed:7.2f} ms")

# Decode 측정 (1 token 씩)
decode_times = []
for _ in range(5):  # 5 runs
    input_ids = torch.randint(0, 32000, (1, 1)).to(device)
    
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):  # 100 decode steps
        _ = model(input_ids)
    torch.cuda.synchronize()
    elapsed = (time.time() - start) / 100 * 1000  # ms per token
    
    decode_times.append(elapsed)

avg_decode = sum(decode_times) / len(decode_times)
print(f"\nDecode (1 token): {avg_decode:.2f} ms/token")

# 예상 출력:
# Prefill L=  64: 12.34 ms
# Prefill L= 256: 45.67 ms
# Prefill L= 512: 89.34 ms
# Prefill L=1024: 178.45 ms
#
# Decode (1 token): 8.90 ms/token
```

**예상 출력**:
```
Prefill L=  64:  12.34 ms
Prefill L= 256:  45.67 ms
Prefill L= 512:  89.34 ms
Prefill L=1024: 178.45 ms

Decode (1 token):  8.90 ms/token

(Prefill 은 L 에 대략 선형 → compute-heavy
 Decode 는 L 무관 (cache 덕분) → constant)
```

### 실험 2 — Latency 분해 검증

```python
# 시뮬레이션: 512-token prompt + 100-token generation
L = 512
T = 100
prefill_time_ms = 89.34  # from 실험 1
decode_time_ms = 8.90

# TTFT: prefill time
TTFT = prefill_time_ms
# TPOT: 첫 token 생성 + 나머지 decode
TPOT = decode_time_ms
# Total latency
total_latency = TTFT + (T - 1) * TPOT

print(f"Prefill latency (TTFT):     {TTFT:7.2f} ms")
print(f"Decode latency (TPOT):      {TPOT:7.2f} ms/token")
print(f"Generation time (T-1)*TPOT: {(T-1)*TPOT:7.2f} ms")
print(f"─────────────────────────────────────")
print(f"Total latency:              {total_latency:7.2f} ms")
print(f"Total time:                 {total_latency/1000:7.2f} sec")

# 예상 출력:
# Prefill latency (TTFT):       89.34 ms
# Decode latency (TPOT):         8.90 ms/token
# Generation time (T-1)*TPOT:   890.00 ms
# ─────────────────────────────────────
# Total latency:                979.34 ms
# Total time:                     0.98 sec
```

### 실험 3 — Prefill 과 Decode 의 FLOPs 비교

```python
import math

# LLaMA-like configuration
d_model = 4096
n_heads = 32
n_layers = 32
d_head = d_model // n_heads

def flops_prefill(L):
    """Prefill 의 대략적 FLOPs (layer 당)"""
    attention_flops = 2 * L * L * d_head  # 2*L^2*d
    ffn_flops = 4 * L * d_model * d_model  # 2*L*(d*4d + 4d*d)
    return (attention_flops + ffn_flops) * n_layers

def flops_decode():
    """Decode (1 token) 의 대략적 FLOPs"""
    # Attention: query와 cached keys, values
    attention_flops = 2 * d_model  # q @ K^T (simplified)
    ffn_flops = 4 * d_model * d_model
    return (attention_flops + ffn_flops) * n_layers

# 계산
L = 512
prefill_flops = flops_prefill(L)
decode_flops = flops_decode()

print(f"LLaMA-70B simulation (L={L}, d={d_model}):")
print(f"Prefill FLOPs:  {prefill_flops/1e12:.2f} TFLOPs")
print(f"Decode FLOPs:   {decode_flops/1e12:.2f} TFLOPs")
print(f"Ratio (Prefill/Decode):  {prefill_flops/decode_flops:.1f}×")
print()

# 다양한 L 에서의 비율
print("FLOPs ratio vs Prefill length:")
for L_test in [64, 256, 512, 1024]:
    prefill = flops_prefill(L_test)
    ratio = prefill / decode_flops
    print(f"  L={L_test:4d}: {ratio:6.1f}× more compute than decode")

# 예상 출력:
# LLaMA-70B simulation (L=512, d=4096):
# Prefill FLOPs:  152.31 TFLOPs
# Decode FLOPs:    0.60 TFLOPs
# Ratio (Prefill/Decode):  254.0×
#
# FLOPs ratio vs Prefill length:
#   L=  64: 31.8× more compute than decode
#   L= 256: 127.2× more compute than decode
#   L= 512: 254.0× more compute than decode
#   L=1024: 508.0× more compute than decode
```

---

## 🔗 실전 활용

### 1. Prefill 과 Decode 를 다르게 최적화

| 측면 | Prefill | Decode |
|------|---------|--------|
| **Batching** | 여러 요청 동시 (B=128+) | 각 요청 개별적, B 작음 |
| **Hardware** | FLOPs 우선 (compute) | Bandwidth 우선 (memory) |
| **KV cache 역할** | 생성, 저장 | 읽기만, 확장 |
| **Quantization** | 무게 생각할 필요 없음 | 매우 중요 (memory 절감) |
| **Parallelism** | Tensor parallel / Pipeline parallel | Batch parallel (KV 메모리 제약) |

### 2. SLO 설정 실예

```
요구사항: "Chat 응답 < 2초"
→ TTFT < 500ms: prefill 을 aggressive 하게 최적화
→ TPOT < 10ms: decode throughput 을 매우 높게 유지
   (2000 - 500) / 10 = 150 tokens 가능
```

### 3. 요청 스케줄링 의사결정

Prefill-decode 분리를 인식한 scheduler:
- **요청 도착**: 새 prompt 의 prefill 을 기존 decode batch 에 추가할 것인가? → trade-off 분석 필요
- **동적 chunking**: Long prompt 는 prefill 을 여러 iteration 으로 분할, 그 사이 decode 를 interleave

---

## ⚖️ 가정과 한계

| 가정 | 현실 | 대응 |
|------|------|------|
| KV cache 크기가 iteration 마다 1 token 씩 정확히 증가 | Dynamic batch: 여러 요청이 다른 progress 를 가짐 | Continuous batching scheduler 필요 |
| TPOT 이 constant (모든 decode step 에서 동일) | 실제로는 sequence 길이 $L+t$ 가 증가 → attention $\mathcal{O}(t)$ 증가 | PagedAttention 의 block 단위 처리로 완화 |
| Prefill 과 decode 가 완전히 분리 가능 | Chunked prefill (Ch3-04) 에서는 섞임 | Scheduling 알고리즘으로 balancing |
| 같은 GPU 에서 최적화 | Prefill 과 decode 는 다른 optimal hardware (Ch3-05 disaggregation) | Cluster 수준 최적화 |

---

## 📌 핵심 정리

$$\boxed{T_{\mathrm{total}} = \mathrm{TTFT} + (T-1) \cdot \mathrm{TPOT}}$$

| 단계 | 입력 | 처리 방식 | 출력 | Latency | 특성 |
|------|------|---------|------|---------|------|
| **Prefill** | Prompt $x_{1:L}$ | $L$ tokens 동시 forward | KV cache + 첫 logits | $\mathrm{TTFT}$ | $L$-dependent, compute-heavy |
| **Decode** | 1 token $x_t$ | 1 token forward (cache 재사용) | 다음 token + cache update | $\mathrm{TPOT}$ per token | $L$-independent, memory-bound |

**Implication for System Design**:
1. TTFT 우선: prefill batching, compute optimization (Flash Attention, Tensor parallel)
2. TPOT 우선: decode throughput, memory bandwidth (MQA/GQA, PagedAttention, batch)
3. 동시 최적화 불가능 → chunked prefill, disaggregated serving 으로 완화

---

## 🤔 생각해볼 문제

**문제 1** (기초): 512-token prompt 에서 100-token 생성 시, TTFT = 100ms, TPOT = 10ms 라면 총 latency 는? 몇 초인가?

<details>
<summary>해설</summary>

$$T_{\mathrm{total}} = \mathrm{TTFT} + (T-1) \cdot \mathrm{TPOT}$$
$$= 100\text{ ms} + 99 \times 10\text{ ms} = 100 + 990 = 1090\text{ ms} \approx 1.09\text{ sec}$$

$\square$

</details>

**문제 2** (심화): 같은 prompt 에서 Prefill latency 가 반 으로 줄어들면 (TTFT = 50ms) 전체 latency 감소율은? 반대로 TPOT 가 반 으로 줄어들면?

<details>
<summary>해설</summary>

**TTFT 절반**:
$$T'_{\mathrm{total}} = 50 + 990 = 1040\text{ ms}$$
$$\text{감소율} = \frac{1090 - 1040}{1090} \approx 4.6\%$$

**TPOT 절반**:
$$T''_{\mathrm{total}} = 100 + 99 \times 5 = 595\text{ ms}$$
$$\text{감소율} = \frac{1090 - 595}{1090} \approx 45.4\%$$

**결론**: 생성 token 이 많을 때는 TPOT 최적화 의 영향이 훨씬 크다. 100-token 의 경우 TPOT 가 지배적 (90%). 반면 매우 짧은 생성 (T=5) 에서는 TTFT 가 중요 $\square$

</details>

**문제 3** (논문 비평): Orca (Yu et al. 2022) 의 continuous batching 이 왜 static batching 의 낮은 utilization 문제를 푸는가 — 두 단계의 구분을 고려해 설명하라.

<details>
<summary>해설</summary>

**Static batching 문제**:
- 한 batch 안의 모든 요청이 동일 duration 까지 유지
- Decode duration 이 길면, prefill 을 기다리는 요청들이 idle
- 짧은 요청이 완료되어도 batch 가 끝날 때까지 GPU slot 을 점유

**Continuous batching 해결**:
- Prefill phase 와 decode phase 가 독립적 scheduling
- 완료된 decode 요청은 즉시 제거, 새 prefill 요청 즉시 투입
- GPU 항상 점유 → utilization $U \to 1$ 에 수렴
- 더 나아가 Prefill 을 short chunk 로 분할 (Ch3-04) 하면 decode 와 interleave 가능

→ 핵심: **두 단계의 computational 특성 차이를 scheduler 수준에서 활용** $\square$

</details>

---

<div align="center">

[◀ 이전](../README.md) | [🏠 README](../README.md) | [다음 ▶](./02-prefill-compute-bound.md)

</div>
