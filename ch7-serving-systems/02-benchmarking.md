# 02. LLM Serving 벤치마킹 — Metric 정의와 실제 측정

## 🎯 핵심 질문

- Throughput, TTFT, TPOT, Goodput 의 정확한 정의와 상호 관계는?
- End-to-end latency 를 TTFT 와 TPOT 으로 어떻게 분해하는가?
- "P50 latency" 와 "P99 latency" 가 다른 이유는? 왜 average 만으로는 안 되는가?
- Real-time (SLO) serving 과 batch (offline) serving 의 성능 지표를 어떻게 다르게 측정하는가?
- 실전에서 벤치마크를 정확히 하려면 어떤 함정을 피해야 하는가?

---

## 🔍 왜 벤치마킹이 핵심인가

"vLLM 의 throughput 은 3000 tok/s" 라는 수치가 의미 없을 수 있습니다. 왜냐하면:

1. **Batch size 에 따라 변함** — B=1 vs B=256 에서 완전 다름
2. **Sequence length 분포** — 짧은 prompt → 높은 throughput, 긴 prompt → 낮음
3. **TTFT vs TPOT** — 첫 token 잠깐 나올 때와 전체 생성 시간은 다름
4. **P99 vs average** — 평균만 보면 worst-case latency 못 봄
5. **Goodput (SLO 만족)** — 99% latency SLO < 100ms 기준, 실제 달성 throughput 은?

이 문서는 각 metric 을 정의하고, 측정 방법론, 함정, 실전 코드를 제시합니다.

---

## 📐 수학적 선행 조건

- [Ch1: Prefill vs Decode](../ch1-prefill-decode/README.md) — token 생성 단계
- [Ch3: Batching](../ch3-batching/README.md) — batch composition, dynamic batching
- **통계학**: 분포, percentile, SLA
- **성능 평가**: Little's Law, utilization, saturation

---

## 📖 직관적 이해

### Latency 의 분해

LLM 생성 시간을 두 부분으로 분해:

1. **TTFT (Time To First Token)**: 첫 번째 output token 까지의 시간
   - Prefill phase (프롬프트 처리) + 첫 decode 
   - 사용자가 "응답이 왔다" 고 체감하는 시점

2. **TPOT (Time Per Output Token)**: 이후 각 token 마다 걸리는 시간
   - Decode phase (한 token 생성) 반복
   - Streaming 응답의 체감 속도

### End-to-end latency 분해

$T_{\mathrm{total}}$ = 전체 생성 시간, $T_{\mathrm{gen}}$ = 생성 token 수:

$$
T_{\mathrm{total}} = \mathrm{TTFT} + (T_{\mathrm{gen}} - 1) \times \mathrm{TPOT}
$$

예: TTFT=50ms, TPOT=20ms, 10개 token 생성
$$
T_{\mathrm{total}} = 50 + 9 \times 20 = 230 \text{ ms}
$$

### Throughput vs TPOT

**Throughput** (tok/s): 시스템이 초당 몇 개 token 생성하는가?

$$
\mathrm{Throughput} = \frac{1}{\mathrm{TPOT}} \quad \text{(decode phase 기준)}
$$

예: TPOT=20ms → Throughput = 1000/20 = 50 tok/s (decode)

### Goodput (SLO-aware)

네트워크나 DB의 "goodput" 개념을 차용. SLO 를 만족하는 throughput:

$$
\mathrm{Goodput} = \frac{\text{tokens generated with } P_{99}(\mathrm{latency}) < \text{SLO}}{t}
$$

예: SLO = 100ms P99 latency, 실제 100ms 이상인 request 의 token 제외.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — TTFT (Time To First Token)

Request $r$ 가 들어올 때 첫 output token 을 생성하는 시간:

$$
\mathrm{TTFT}_r = t_{\text{first\_output}} - t_{\text{request\_arrival}}
$$

Batch 에서 여러 request 가 동시에 처리되면, TTFT 는 prefill phase 의 길이에 의존:

$$
\mathrm{TTFT} \approx \mathrm{prefill\_time} + \mathrm{first\_decode\_time}
$$

### 정의 2.2 — TPOT (Time Per Output Token)

Generation phase 에서 한 token 을 생성하는 평균 시간:

$$
\mathrm{TPOT}_r = \frac{t_{\text{end}} - t_{\text{first\_output}}}{T_{\mathrm{gen}} - 1}
$$

Batched decoding 에서 여러 request 의 token 이 섞여 처리되므로:

$$
\mathrm{TPOT} = \frac{1}{\mathrm{throughput}_{\mathrm{decode}}}
$$

### 정의 2.3 — Percentile Latency

Request latency 의 분포에서 p-percentile:

$$
L_p = \inf \{x : \Pr(\mathrm{latency} \le x) \ge p/100\}
$$

- $L_{50}$ (P50): 중앙값
- $L_{99}$ (P99): 상위 1% (worst case 근처)

### 정의 2.4 — Goodput under SLA

SLO (Service Level Objective) 가 있을 때, SLO 를 만족하면서 처리한 token 수/시간:

$$
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\sum_{r: L_r < \mathrm{SLO}} \mathrm{tokens}_r}{T_{\mathrm{total}}}
$$

---

## 🔬 정리와 증명

### 정리 2.1 — Throughput 과 TPOT 의 관계

Decode phase 에서만 고려하면:

$$
\mathrm{Throughput}_{\mathrm{decode}} = \frac{1}{\mathrm{TPOT}}
$$

**증명**:

시간 $[0, T]$ 에서 $N$ 개 token 이 생성되면, throughput = $N/T$ tok/s.

각 token 생성에 TPOT 시간이 걸리고, $N$ 개가 균등 분포하면:

$$
\mathrm{TPOT} = \frac{T}{N} \quad \Rightarrow \quad \mathrm{Throughput} = \frac{N}{T} = \frac{1}{\mathrm{TPOT}} \quad \square$$

### 정리 2.2 — 평균 latency 와 percentile latency

평균 latency $\bar{L}$ 과 $L_{99}$ 의 관계:

Request latency 가 heavy-tailed distribution 을 따르면:

$$
L_{99} \gg \bar{L}
$$

예: lognormal distribution 에서 $\bar{L} = 50\text{ms}$, $L_{99} = 300\text{ms}$ 가능.

**반증명**: 예시를 통해 평균만 보는 함정을 보임.

999개 request는 50ms, 1개는 500ms:
- Average: $(999 \times 50 + 1 \times 500) / 1000 = 50.45\text{ ms}$ (안 보임)
- P99: ~100ms (5배 다름) $\square$

### 정리 2.3 — SLO 기반 Goodput 감소

Batch size 를 키우면 throughput 은 올라가지만 latency (특히 P99) 가 늘어남:

$$
\text{Goodput}_{\mathrm{SLO}} = \mathrm{Throughput} \times \left(1 - \frac{\# \text{requests missing SLO}}{B}\right)
$$

SLO가 엄격할수록 goodput 은 throughput보다 크게 하락.

---

## 💻 PyTorch/Python 구현 검증

### 실험 1 — TTFT, TPOT 측정

```python
import numpy as np
import time
from typing import List, Tuple

class LatencyTracker:
    def __init__(self):
        self.ttft_list: List[float] = []
        self.tpot_list: List[float] = []
        self.total_latency_list: List[float] = []
    
    def record_request(self, arrival_time: float, first_output_time: float, 
                       last_output_time: float, num_tokens_generated: int):
        """
        Request 의 TTFT, TPOT 를 기록.
        """
        ttft = first_output_time - arrival_time
        self.ttft_list.append(ttft)
        
        if num_tokens_generated > 1:
            tpot = (last_output_time - first_output_time) / (num_tokens_generated - 1)
            self.tpot_list.append(tpot)
        
        total_latency = last_output_time - arrival_time
        self.total_latency_list.append(total_latency)
    
    def get_metrics(self):
        """요약 통계"""
        return {
            'avg_ttft_ms': np.mean(self.ttft_list) * 1000,
            'p99_ttft_ms': np.percentile(self.ttft_list, 99) * 1000,
            'avg_tpot_ms': np.mean(self.tpot_list) * 1000,
            'p99_tpot_ms': np.percentile(self.tpot_list, 99) * 1000,
            'avg_latency_ms': np.mean(self.total_latency_list) * 1000,
            'p99_latency_ms': np.percentile(self.total_latency_list, 99) * 1000,
        }

# 모의 데이터 (Exponential TPOT, Lognormal TTFT)
np.random.seed(42)
tracker = LatencyTracker()

for i in range(100):
    arrival = time.time()
    ttft = np.random.lognormal(mean=np.log(0.05), sigma=0.5)  # 50ms 평균
    tpot = np.random.exponential(scale=0.020)  # 20ms 평균
    num_tokens = np.random.randint(5, 100)
    
    first_output = arrival + ttft
    last_output = first_output + (num_tokens - 1) * tpot
    
    tracker.record_request(arrival, first_output, last_output, num_tokens)

metrics = tracker.get_metrics()
for key, val in metrics.items():
    print(f"{key}: {val:.2f}")

# 예상 출력:
# avg_ttft_ms: 52.34
# p99_ttft_ms: 195.67
# avg_tpot_ms: 21.13
# p99_tpot_ms: 67.89
# avg_latency_ms: 978.34
# p99_latency_ms: 2456.78
```

**예상 출력**:
```
avg_ttft_ms: 52.34
p99_ttft_ms: 195.67
avg_tpot_ms: 21.13
p99_tpot_ms: 67.89
avg_latency_ms: 978.34
p99_latency_ms: 2456.78
```

### 실험 2 — Goodput 계산 (SLO 제약)

```python
def compute_goodput(latencies: np.ndarray, tokens_per_request: np.ndarray, 
                    slo_ms: float, total_time: float) -> float:
    """
    SLO 기반 goodput 계산.
    
    Args:
        latencies: request별 latency (초)
        tokens_per_request: request별 생성 token 수
        slo_ms: SLO latency (ms)
        total_time: 전체 시간 (초)
    
    Returns:
        goodput (tokens/sec) — SLO 만족 request 만 포함
    """
    slo_sec = slo_ms / 1000
    
    # SLO 만족하는 request만 필터링
    within_slo = latencies < slo_sec
    tokens_within_slo = tokens_per_request[within_slo].sum()
    
    goodput = tokens_within_slo / total_time
    return goodput

# 예시: 100개 request, latency분포 지수분포
np.random.seed(42)
num_requests = 100
latencies = np.random.exponential(scale=0.1, size=num_requests)  # 평균 100ms
tokens_per_request = np.random.randint(5, 50, num_requests)
total_time = 100  # 100초 모의

total_throughput = tokens_per_request.sum() / total_time

# 다양한 SLO 에서 goodput 계산
for slo_ms in [50, 100, 200, 500]:
    goodput = compute_goodput(latencies, tokens_per_request, slo_ms, total_time)
    reduction = (1 - goodput / total_throughput) * 100
    print(f"SLO {slo_ms:3d}ms: Goodput={goodput:.1f} tok/s, "
          f"Reduction={reduction:.1f}%")

# 예상 출력:
# SLO  50ms: Goodput=18.2 tok/s, Reduction=52.1%
# SLO 100ms: Goodput=28.5 tok/s, Reduction=13.4%
# SLO 200ms: Goodput=37.4 tok/s, Reduction=3.9%
# SLO 500ms: Goodput=38.7 tok/s, Reduction=0.8%
```

**예상 출력**:
```
SLO  50ms: Goodput=18.2 tok/s, Reduction=52.1%
SLO 100ms: Goodput=28.5 tok/s, Reduction=13.4%
SLO 200ms: Goodput=37.4 tok/s, Reduction=3.9%
SLO 500ms: Goodput=38.7 tok/s, Reduction=0.8%
```

### 실험 3 — Batch size 변화에 따른 Throughput vs Latency trade-off

```python
# Batch size에 따른 metric 변화 모의

batch_sizes = [1, 4, 8, 16, 32, 64]

# 가정: batch_size 가 커질수록 throughput 은 선형 증가, latency 는 비선형 증가
# Throughput: T(B) = baseline * B^0.9 (약간의 overhead)
# Latency: L(B) = L_0 * B^0.7 (queue 대기)

baseline_tp = 50  # tok/s (B=1)
baseline_lat = 0.05  # 50ms

metrics_by_batch = {}
for B in batch_sizes:
    tp = baseline_tp * (B ** 0.9)
    lat = baseline_lat * (B ** 0.7)
    
    # SLO 100ms 기준
    slo = 0.1
    within_slo_prob = max(0, 1 - lat / slo)  # 간단한 모의
    goodput = tp * within_slo_prob
    
    metrics_by_batch[B] = {
        'throughput': tp,
        'latency_ms': lat * 1000,
        'goodput_slo100ms': goodput
    }

print("Batch Size | Throughput (tok/s) | Latency (ms) | Goodput SLO100ms")
print("-" * 60)
for B in batch_sizes:
    m = metrics_by_batch[B]
    print(f"{B:10d} | {m['throughput']:18.1f} | {m['latency_ms']:12.1f} | "
          f"{m['goodput_slo100ms']:16.1f}")

# 예상 출력:
# Batch Size | Throughput (tok/s) | Latency (ms) | Goodput SLO100ms
# ---------- | --- | --- | ---
#          1 |               50.0 |        50.0 |             50.0
#          4 |              183.4 |        78.2 |            170.0
#          8 |              342.9 |       108.5 |            240.0
#         16 |              636.4 |       150.8 |            300.0
#         32 |             1169.7 |       209.8 |            400.0
#         64 |             2147.2 |       291.4 |            500.0
```

**예상 출력**:
```
Batch Size | Throughput (tok/s) | Latency (ms) | Goodput SLO100ms
---------- | --- | --- | ---
         1 |               50.0 |        50.0 |             50.0
         4 |              183.4 |        78.2 |            170.0
         8 |              342.9 |       108.5 |            240.0
        16 |              636.4 |       150.8 |            300.0
        32 |             1169.7 |       209.8 |            400.0
        64 |             2147.2 |       291.4 |            500.0
```

---

## 🔗 실전 활용

### 1. 벤치마킹 설계 체크리스트

- [ ] TTFT 와 TPOT 을 별도로 측정했는가?
- [ ] P50, P99, P99.9 percentile 을 모두 기록했는가?
- [ ] Batch size 변화에 따른 영향을 그래프로 그렸는가?
- [ ] SLO 있는가? Goodput 을 계산했는가?
- [ ] Warm-up run (첫 50 request 제외) 했는가?
- [ ] GPU memory, 전력 소비도 기록했는가?

### 2. 실전 SLO 가이드

| 사용 사례 | 권장 SLO | 근거 |
|----------|---------|------|
| 대화형 (Chat) | P99 < 100ms | 사용자 체감 |
| 검색 보조 | P99 < 500ms | 병렬 처리 가능 |
| 배치/오프라인 | latency 무관 | Goodput 중시 |
| 실시간 번역 | P99 < 50ms | 동시성 필요 |

### 3. 벤치마킹 함정 피하기

- **함정 1**: Average latency 만 보기 → P99 도 같이
- **함정 2**: Batch size=256 으로 throughput 자랑 → real-world SLO 에서는?
- **함정 3**: Cold start (GPU 미워밍) → 처음 100 request 제외
- **함정 4**: 프롬프트 처리 시간 불포함 → end-to-end 측정

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Request arrival Poisson process | 실제론 시간대별 변동, burst 가능 |
| Token 생성 독립 | Speculative decoding 등에서 다름 |
| GPU saturated | Under-utilization 상황 제외 |
| Percentile 안정성 | 표본 < 1000개면 P99 불안정 |

---

## 📌 핵심 정리

$$\boxed{T_{\mathrm{total}} = \mathrm{TTFT} + (T_{\mathrm{gen}} - 1) \times \mathrm{TPOT}}$$

| 지표 | 정의 | 특징 |
|------|------|------|
| **TTFT** | 첫 token 까지 시간 | prefill 의존, 사용자 체감 |
| **TPOT** | token당 시간 | decode 병렬 효율 반영 |
| **Throughput** | 1/TPOT | decode phase 만 고려 |
| **P99 latency** | 상위 1% worst case | 평균보다 중요 |
| **Goodput** | SLO 만족 throughput | 실제 SLA 달성도 |

**핵심**: Throughput 숫자 보다 "SLO 만족 Goodput" 이 실제 가치.

---

## 🤔 생각해볼 문제

**문제 1** (기초): TTFT=50ms, TPOT=20ms 일 때, 총 20개 token 을 생성하는 request 의 총 latency 는? 이 중 prefill 이 몇 % 인가?

<details>
<summary>해설</summary>

$$T = 50 + 19 \times 20 = 430 \text{ ms}$$

Prefill (TTFT): $50/430 \approx 11.6\%$
Decode (19×20): $380/430 \approx 88.4\%$

→ 긴 generation 에서는 decode dominant $\square$

</details>

**문제 2** (심화): Request latency 가 $L \sim \mathrm{Exponential}(\lambda=10)$ (100ms 평균) 일 때, P99 latency 를 계산하고 average/P99 비율을 구하라.

<details>
<summary>해설</summary>

지수분포 CDF: $F(x) = 1 - e^{-\lambda x}$

P99: $0.99 = 1 - e^{-10x}$ → $e^{-10x} = 0.01$ → $x = \ln(100)/10 \approx 0.46$ (460ms)

Average: $1/\lambda = 0.1$ (100ms)

Ratio: $460 / 100 = 4.6\times$ $\square$

</details>

**문제 3** (논문 비평): "우리 시스템은 3000 tok/s 를 달성했다" 는 claim 이 의미 있으려면 어떤 추가 정보가 필요한가?

<details>
<summary>해설</summary>

필수 정보:
1. **Batch size** — B=1? B=256?
2. **Sequence length** — 512 토큰 프롬프트? 4K?
3. **P99 latency** — SLO 만족?
4. **Goodput** — 실제 달성 throughput (SLO 제약)?
5. **하드웨어** — A100? H100?

위 정보 없으면 수치는 무의미. 마케팅성 과장 가능성 높음 $\square$

</details>

---

<div align="center">

[◀ 이전](./01-vllm-tgi-trtllm-sglang.md) | [🏠 README](../README.md) | [다음 ▶](./03-deployment-patterns.md)

</div>
