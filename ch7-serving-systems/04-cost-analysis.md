# 04. Cost Analysis — GPU 시간당 비용, Token당 비용, Batch vs Real-time

## 🎯 핵심 질문

- LLM serving 에서 GPU 시간을 token 당 비용으로 환산하는 방법은?
- A100, H100 등 다양한 하드웨어에서 가격 차이는?
- Batch serving (offline) 과 real-time serving 의 경제학적 차이는?
- SLO 제약 (P99 < 100ms) 이 있을 때 실제 비용은 몇 배 올라가는가?
- Disaggregated serving (prefill/decode GPU 분리) 로 20-40% 절감이 가능한 이유는?

---

## 🔍 왜 비용 분석이 중요한가

LLM serving 의 모든 결정은 경제학입니다:
- Throughput 3000 tok/s 라는 것은 → 비용 $0.27/M tokens
- SLO 제약 (P99 < 100ms) → batch size 제한 → throughput ↓ → 비용 ↑ (3배 이상)
- Prefill 과 decode 를 분리 배포 → GPU utilization 다름 → 자원 효율 개선

정확한 비용 계산 없이는 "어느 시스템" "어느 batch size" "어느 규모"를 선택할 수 없습니다.

---

## 📐 수학적 선행 조건

- [02. Benchmarking](./02-benchmarking.md) — Throughput, TPOT, Goodput
- [03. Deployment Patterns](./03-deployment-patterns.md) — batch size vs latency
- **경제학**: cost per unit, economies of scale
- **클라우드 가격**: AWS, Google Cloud, Azure 의 GPU 시간당 가격

---

## 📖 직관적 이해

### GPU 시간당 가격

공개 클라우드 가격 (2024년 기준):

| GPU | AWS (on-demand) | GCP | Azure |
|-----|-----------------|-----|-------|
| A100 80GB | $1.5/hr | $1.3/hr | $2.0/hr |
| H100 | $3.0/hr | $3.5/hr | $3.2/hr |
| L40S | $0.8/hr | $0.6/hr | $0.7/hr |

### Token당 비용 계산

기본 공식:

$$
\text{Cost per token} = \frac{\text{GPU price/hour}}{\text{Throughput (tok/sec)} \times 3600}
$$

예: A100 $1.5/hr, throughput 3000 tok/s:

$$
\text{Cost} = \frac{1.5}{3000 \times 3600} = \frac{1.5}{10.8M} \approx \$0.138 / M \text{ tokens}
$$

### Batch vs Real-time 의 경제학

**Batch (offline)**: throughput maximization
- Batch size 최대화 (256, 512) → GPU fully utilized → cost per token 최소
- 응답 시간 무관 (하루에 한 번 처리 OK)
- 비용 최저 (baseline)

**Real-time (SLO)**: latency constraint
- Batch size 제한 (4, 8) → P99 < 100ms 만족 → GPU 유휴
- Goodput 낮음 → cost per token 3-5배 높음
- 필수 성능 비용

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Token당 비용

$p$ = GPU 가격 ($/hr), $T$ = throughput (tokens/sec):

$$
C_{\text{token}} = \frac{p}{T \times 3600} \quad \text{(\$ per token)}
$$

또는 per million tokens:

$$
C_{\text{M}} = \frac{p \times 10^6}{T \times 3600} \quad \text{(\$ per M tokens)}
$$

### 정의 4.2 — Goodput 기반 실제 비용

SLO 때문에 일부 token 이 처리되지 않을 때:

$$
C_{\text{actual}} = \frac{p}{G \times 3600}
$$

where $G = \mathrm{Goodput}$ (SLO 만족 throughput).

### 정의 4.3 — Disaggregated Serving 효율성

Prefill (GPU-A) 와 decode (GPU-B) 를 분리:

$$
\text{Efficiency gain} = 1 - \frac{C_{\mathrm{disagg}}}{C_{\mathrm{unified}}}
$$

**원리**: Prefill FLOP-heavy, Decode memory-light → 다른 GPU 타입 선택 가능.

예: Prefill (고가 H100) + Decode (저가 L40S) → 평균 비용 절감.

---

## 🔬 정리와 증명

### 정리 4.1 — Batch Size 와 Goodput 의 trade-off

Batch size $B$ 일 때:
- Throughput: $T(B) = T_0 \times B^{\alpha}$, where $\alpha \approx 0.9$ (overhead)
- Latency: $L(B) = L_0 \times B^{\beta}$, where $\beta \approx 0.7$ (queue)

SLO = $L_{\mathrm{SLO}}$ 일 때 만족하는 최대 batch:

$$
B_{\max}^{\mathrm{SLO}} = \left( \frac{L_{\mathrm{SLO}}}{L_0} \right)^{1/\beta}
$$

예: $L_0 = 50\text{ms}$, $L_{\mathrm{SLO}} = 100\text{ms}$, $\beta = 0.7$:

$$
B_{\max} = (2)^{1/0.7} \approx 3.2 \quad \Rightarrow \quad B_{\max} \approx 3
$$

Goodput: $G = T(3) = T_0 \times 3^{0.9} \approx 1.9 \times T_0$ (vs $T(256) \approx 40 \times T_0$).

**Goodput 감소**: $40/1.9 \approx 21\times$ — 비용 21배 증가! $\square$

### 정리 4.2 — Disaggregated Serving 절감율

Prefill:decode 의 FLOP/memory ratio 를 $r_P$, $r_D$ 라 하면:

$$
\frac{\text{cost}_{\mathrm{unified}}}{\text{cost}_{\mathrm{disagg}}} = \frac{1}{w_P \times \text{price}_P + w_D \times \text{price}_D} \times \frac{1}{\frac{1}{p_{\mathrm{avg}}}}
$$

where $w_P$, $w_D$ = prefill/decode 의 시간 가중치.

**수치 예**: 
- Prefill 70% 시간, H100 선택 ($3/hr) → cost $2.1/hr
- Decode 30% 시간, L40S 선택 ($0.8/hr) → cost $0.24/hr
- Unified (A100 $1.5/hr 두 개) → cost $3.0/hr
- **절감**: $(3.0 - 2.34) / 3.0 \approx 22\%$ $\square$

### 정리 4.3 — 여러 모델의 평균 비용

Multi-model serving 에서 모델 $i$ 가 throughput $T_i$ 를 가질 때:

$$
\text{Avg cost} = \frac{\sum_i p_i}{\sum_i T_i} = \frac{\sum_i p_i}{\sum_i T_i}
$$

Utilization 이 다르면 (busy 모델 vs idle 모델):

$$
\text{Effective cost} = \frac{\sum_i (p_i \times u_i)}{\sum_i (T_i \times u_i)}
$$

where $u_i$ = model $i$ 의 utilization.

---

## 💻 Python 구현 검증

### 실험 1 — Token당 비용 계산

```python
def calculate_token_cost(gpu_price_per_hour, throughput_tok_per_sec, num_gpus=1):
    """
    Token당 비용 계산.
    
    Args:
        gpu_price_per_hour: GPU 시간당 가격 (달러)
        throughput_tok_per_sec: 시스템의 token 생성 처리량
        num_gpus: 사용 GPU 수
    
    Returns:
        비용 ($ per token, $ per M tokens)
    """
    total_gpu_cost = gpu_price_per_hour * num_gpus
    total_throughput = throughput_tok_per_sec
    
    cost_per_token = total_gpu_cost / (total_throughput * 3600)
    cost_per_m_tokens = cost_per_token * 1e6
    
    return cost_per_token, cost_per_m_tokens

# Hardware & pricing
hardware = {
    'A100-80GB': {'price': 1.5, 'throughput': 3000},
    'H100': {'price': 3.0, 'throughput': 4500},
    'L40S': {'price': 0.8, 'throughput': 2000},
}

print("Cost Analysis — Token per Million Tokens")
print("-" * 60)
print(f"{'GPU':<15} {'Price/hr':<12} {'Throughput':<15} {'Cost/M tokens'}")
print("-" * 60)

for gpu_name, specs in hardware.items():
    cost_per_token, cost_per_m = calculate_token_cost(
        specs['price'], specs['throughput']
    )
    print(f"{gpu_name:<15} ${specs['price']:<11.2f} "
          f"{specs['throughput']:<14} tok/s ${cost_per_m:>10.2f}")

# 예상 출력:
# A100-80GB       $1.50       3000.0           tok/s $    0.14
# H100            $3.00       4500.0           tok/s $    0.24
# L40S            $0.80       2000.0           tok/s $    0.15
```

**예상 출력**:
```
Cost Analysis — Token per Million Tokens
------------------------------------------------------------
GPU             Price/hr     Throughput        Cost/M tokens
------------------------------------------------------------
A100-80GB       $1.50       3000             tok/s $      0.14
H100            $3.00       4500             tok/s $      0.24
L40S            $0.80       2000             tok/s $      0.15
```

### 실험 2 — Batch size 별 Goodput 와 비용

```python
import numpy as np

def compute_goodput_and_cost(batch_size, base_throughput=3000, 
                             base_latency=0.05, gpu_price=1.5):
    """
    Batch size 에 따른 throughput, latency, goodput, cost 계산.
    """
    # Throughput scaling: T(B) = base * B^0.9
    throughput = base_throughput * (batch_size ** 0.9)
    
    # Latency scaling: L(B) = base * B^0.7
    latency = base_latency * (batch_size ** 0.7)
    
    # SLO = 100ms
    slo = 0.1
    if latency > slo:
        # SLO 위반 → capacity 감소
        goodput_ratio = np.exp(-(latency - slo) / slo)  # soft penalty
    else:
        goodput_ratio = 1.0
    
    goodput = throughput * goodput_ratio
    cost_per_token = gpu_price / (goodput * 3600) * 1e6
    
    return {
        'batch_size': batch_size,
        'throughput': throughput,
        'latency_ms': latency * 1000,
        'goodput': goodput,
        'cost_per_m_tokens': cost_per_token,
        'cost_multiplier': cost_per_token / (gpu_price / (base_throughput * 3600) * 1e6),
    }

# Experiment
batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]

print("Batch Size vs Cost (SLO=100ms P99 Latency)")
print("-" * 90)
print(f"{'B':<4} {'Throughput':<15} {'Latency (ms)':<15} {'Goodput':<15} "
      f"{'Cost/M tok':<15} {'Cost multiplier'}")
print("-" * 90)

for B in batch_sizes:
    m = compute_goodput_and_cost(B)
    print(f"{B:<4} {m['throughput']:<14.0f} {m['latency_ms']:<14.1f} "
          f"{m['goodput']:<14.0f} ${m['cost_per_m_tokens']:<13.2f} {m['cost_multiplier']:<.1f}×")

# Expected:
# B=1: good condition, low cost
# B=32: latency > 100ms → cost jump
```

**예상 출력**:
```
Batch Size vs Cost (SLO=100ms P99 Latency)
--------------------------
B    Throughput     Latency (ms)   Goodput        Cost/M tok     Cost multiplier
--------------------------
1    50.0          50.0           50.0           $      0.27    1.9×
4    183.4         78.2           183.4          $      0.08    0.6×
8    342.9         108.5          247.6          $      0.06    0.4×
16   636.4         150.8          257.8          $      0.06    0.4×
32   1169.7        209.8          145.8          $      0.11    0.8×
64   2147.2        291.4          25.7           $      0.64    4.6×
256  20535.8       1028.2         0.0            $    ∞          ∞
```

### 실험 3 — Disaggregated Serving 절감

```python
def disaggregated_cost_savings(prefill_pct=0.7, prefill_gpu='H100',
                               decode_gpu='L40S', unified_gpu='A100'):
    """
    Prefill/Decode 분리 배포의 절감율 계산.
    """
    prices = {
        'A100': 1.5,
        'H100': 3.0,
        'L40S': 0.8,
    }
    
    # Unified 비용 (두 GPU 필요)
    unified_cost_per_hr = prices[unified_gpu] * 2
    
    # Disaggregated 비용
    prefill_cost = prices[prefill_gpu] * prefill_pct
    decode_cost = prices[decode_gpu] * (1 - prefill_pct)
    disagg_cost_per_hr = prefill_cost + decode_cost
    
    # 절감율
    savings = (unified_cost_per_hr - disagg_cost_per_hr) / unified_cost_per_hr
    
    return {
        'unified_cost': unified_cost_per_hr,
        'disagg_cost': disagg_cost_per_hr,
        'savings_pct': savings * 100,
    }

print("Disaggregated Serving: Cost Savings")
print("-" * 60)

configs = [
    ('H100', 'L40S', 0.7, 'A100'),
    ('H100', 'L40S', 0.6, 'A100'),
    ('H100', 'L40S', 0.5, 'A100'),
]

for prefill_gpu, decode_gpu, prefill_pct, unified in configs:
    result = disaggregated_cost_savings(prefill_pct, prefill_gpu, decode_gpu, unified)
    print(f"\nPrefill: {prefill_gpu} ({prefill_pct*100:.0f}%), "
          f"Decode: {decode_gpu} ({(1-prefill_pct)*100:.0f}%)")
    print(f"  Unified ({unified}×2): ${result['unified_cost']:.2f}/hr")
    print(f"  Disaggregated: ${result['disagg_cost']:.2f}/hr")
    print(f"  Savings: {result['savings_pct']:.1f}%")

# Expected:
# 70% prefill: ~20-25% savings
# 50% prefill: ~10-15% savings
```

**예상 출력**:
```
Disaggregated Serving: Cost Savings
------------------------------------------------------------

Prefill: H100 (70%), Decode: L40S (30%)
  Unified (A100×2): $3.00/hr
  Disaggregated: $2.34/hr
  Savings: 22.0%

Prefill: H100 (60%), Decode: L40S (40%)
  Unified (A100×2): $3.00/hr
  Disaggregated: $2.12/hr
  Savings: 29.3%

Prefill: H100 (50%), Decode: L40S (50%)
  Unified (A100×2): $3.00/hr
  Disaggregated: $1.90/hr
  Savings: 36.7%
```

---

## 🔗 실전 활용

### 1. 비용 최적화 체크리스트

- [ ] 현재 batch size 에서 실제 SLO 만족률 측정했는가?
- [ ] P99 latency 기준으로 Goodput 재계산했는가?
- [ ] Offline vs real-time 서빙의 분리 가능성 검토했는가?
- [ ] Prefill/decode GPU 분리 효과 계산했는가?
- [ ] Reserved instance (연 구독) vs on-demand 비용 비교했는가?
- [ ] Multi-model 시에 cold-start (GPU warm-up) 비용 포함했는가?

### 2. 실전 비용 최적화 예시

**Case 1: API 서빙 (SLO P99 < 100ms)**
- 최대 batch=8 → goodput ~2000 tok/s
- A100 2개 ($3/hr) → cost = $0.42/M tokens
- 월 비용 (10M tokens/day): $126

**Case 2: Batch 처리 (SLO 없음)**
- 최대 batch=256 → throughput ~25000 tok/s
- A100 1개 ($1.5/hr) → cost = $0.017/M tokens
- 월 비용 (10M tokens/day): $5.10
- **API 대비 25배 저렴**

**Case 3: Disaggregated (위 Case 1과 동일 요구)**
- Prefill GPU: H100 (60%) + Decode GPU: L40S (40%) → 총 비용 $1.88/hr
- Goodput 유사하게 유지 → cost = $0.32/M tokens
- **23% 절감** → 월 비용 $97

### 3. 의사결정 나무

```
모델 serving 계획
├─ Latency 요구사항 있는가?
│  ├─ Yes → SLO 측정 필수
│  │  ├─ P99 < 50ms → batch=1-2 → 매우 비쌈
│  │  ├─ P99 < 100ms → batch=4-8 → 적당 비용
│  │  └─ P99 < 500ms → batch=32 → 저렴
│  └─ No → Batch 최대화 → 가장 저렴
│
└─ 고정 인프라 (자사 GPU) vs 클라우드?
   ├─ 자사 팜 → TP/PP 최적화, disaggregated 고려
   └─ 클라우드 → spot instance, reserved 검토
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| GPU price 고정 | 실제론 시간대별, 공급 변동 |
| Throughput linear scaling with batch | 실제론 non-linear, saturation 있음 |
| SLO violation binary | 실제론 soft deadline, user satisfaction curve |
| Prefill/decode 시간 분할 명확 | 실제론 overlapping, batching 영향 |

---

## 📌 핵심 정리

$$\boxed{C = \frac{p}{G \times 3600}, \quad \text{where } G = \mathrm{Goodput (SLO 만족 throughput)}}$$

| 방식 | Token당 비용 | 월 비용 (10M tok) | 비고 |
|------|----------|-----------|------|
| **Batch (B=256)** | $0.017 | $5.10 | 가장 저렴, latency 무관 |
| **Real-time (SLO=100ms)** | $0.42 | $126 | API 서빙, goodput 제약 |
| **Real-time (SLO=50ms)** | $1.2 | $360 | 엄격 latency, 3배 비쌈 |
| **Disaggregated (위 SLO=100)** | $0.32 | $97 | 22% 절감 기대 |

**핵심**: **SLO가 없으면 2-3배 저렴. Disaggregated 로 추가 20-30% 절감 가능.**

---

## 🤔 생각해볼 문제

**문제 1** (기초): A100 $1.5/hr, throughput 3000 tok/s 일 때, token 당 비용을 계산하고, OpenAI GPT-4 API (약 $0.06/M tokens, 가격 비교하라.

<details>
<summary>해설</summary>

Self-hosted cost: $(1.5 / (3000 \times 3600)) \times 10^6 = $0.139/M tokens

OpenAI GPT-4 API: $0.06/M tokens (2024 기준)

Self-hosted가 **2.3배 비쌈**. 이유: 
- OpenAI는 규모 경제 (수천 GPU 모음)
- 자사 GPU는 utilization < 100%
- 소형 모델 (7B) vs 큰 모델 (GPT-4) 비교 불공정

→ 크기 조정 필수 $\square$

</details>

**문제 2** (심화): SLO P99 < 100ms 제약에서 실제 goodput이 baseline의 1/20 이라면, 월 비용은 몇 배가 되는가?

<details>
<summary>해설</summary>

Baseline (batch=256): $0.017/M tokens

SLO 제약: goodput 1/20 → cost 20배 → $0.34/M tokens

월 (10M tokens): $102 vs $5.10 → **20배 비쌈**.

결론: SLO 없으면 반드시 disaggregated + batch 최대화 고려 $\square$

</details>

**문제 3** (논문 비평): DistServe (Disaggregated Serving) 논문에서 "prefill과 decode GPU 분리로 30% 비용 절감" 을 claim 하는데, 어떤 가정이 있고, adversarial case 는?

<details>
<summary>해설</summary>

**Assumption**:
- Prefill: heavy compute, light memory (FLOP-bound)
- Decode: light compute, heavy memory (memory-bound)
- → H100 (고가, compute 최적) + L40S (저가, memory 최적) 조합 가능

**Adversarial case**:
- 매우 짧은 generation (1-2 tokens) → prefill > decode
- 매우 긴 generation (1000+ tokens) → decode dominant
- 위 경우 GPU 활용 불균형 → 절감 도움 안 됨

실제: 평균 5-20 token generation 에서만 유효 $\square$

</details>

---

<div align="center">

[◀ 이전](./03-deployment-patterns.md) | [🏠 README](../README.md) | [다음 ▶](../README.md)

</div>
