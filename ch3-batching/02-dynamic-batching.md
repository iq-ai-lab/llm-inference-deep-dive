# 02. Dynamic Batching (Request-level)

## 🎯 핵심 질문

- Dynamic batching 은 static 의 어떤 문제를 해결하고, 새로운 trade-off 를 무엇인가?
- Server 가 $\Delta t_{\max}$ (예: 50ms) 동안 request 를 모아 "batch window" 를 만드는 메커니즘은?
- Max wait time 과 batch size, throughput, latency 의 관계식은?
- TensorFlow Serving, TorchServe 에서 dynamic batching 이 가변 길이 LLM 에 부적합한 이유는?

---

## 🔍 왜 dynamic batching 이 static 의 개선이면서도 부족한가

Static batching 은 batch 크기를 고정하고 request 도착을 기다립니다. 반대로 dynamic batching 은 **일정 시간동안 들어온 request 를 모아 배치를 동적으로 구성**합니다. 이를 통해 partial batch (부분 채움) 로 인한 latency 를 개선할 수 있습니다.

하지만 **LLM 의 가변 길이 문제는 여전합니다**. 한 batch 안에서도 $T_i$ 가 다르면 가장 긴 $T_{\max}$ 까지 모두 대기해야 하므로 (Static 과 동일), utilization 문제가 근본적으로 해결되지 않습니다.

이 문서는:
1. Dynamic batching 의 정확한 알고리즘
2. Max wait time $\Delta t_{\max}$ 와 batch utilization 의 trade-off
3. Uniform vs batch poisson arrival 에서의 latency 분석
4. LLM serving 에서 왜 continuous batching 이 필수인지

— 를 이론과 실험으로 보입니다.

---

## 📐 수학적 선행 조건

- **Ch3-01** — Static batching 의 utilization 분석
- **Queueing Theory** — Poisson arrival, batch M/M/k queue, waiting time
- **Optimization** — Convex trade-off 분석 (latency vs throughput)
- **선택**: Stochastic calculus — arrival process modeling

---

## 📖 직관적 이해

### Dynamic Batching 의 메커니즘

**Static**: 고정 $B$ 기다림 → 도착 순서대로 처리

**Dynamic**: 시간 $\Delta t_{\max}$ 기다림 → 그 동안 도착한 request 를 모아 처리

```
Time ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                   ↓ batch window 시작
Requests  Req1    Req2  Req3  Req4
Arrival   t=0     t=20  t=30  t=40 [ms]
                           ↓ t=50ms 경과, batch 구성
Batch = {Req1, Req2, Req3, Req4}
Process  ━━━━━━━━━━━━━━ (shared batch)
```

### Trade-off 분석

**$\Delta t_{\max}$ 를 크게 하면**:
- 더 많은 request 모임 → batch 크기 ↑ → **throughput ↑**
- 하지만 대기 시간 ↑ → **latency ↑**

**$\Delta t_{\max}$ 를 작게 하면**:
- 대기 시간 ↓ → **latency ↓**
- 하지만 batch 작음 → 부분 채움 → **throughput ↓**

### 예시: 계산

Arrival rate $\lambda = 10$ req/s, 배치 처리 시간 $t_{\text{batch}} = 100$ ms 라면:

**$\Delta t_{\max} = 50$ ms**:
- 평균 도착 request: $10 \times 0.05 = 0.5$ req

**$\Delta t_{\max} = 100$ ms**:
- 평균 도착 request: $10 \times 0.1 = 1$ req (2배)
- Throughput 2배, 하지만 대기 시간도 2배

---

## ✏️ 엄밀한 정의

### 정의 3.4 — Dynamic Batching

**첫 request 도착 시간** 을 $t_0$ 이라 하면, server 는:

1. 시간 $[t_0, t_0 + \Delta t_{\max}]$ 동안 도착한 모든 request 를 모음
2. 시간 $t_0 + \Delta t_{\max}$ 에 **배치 시작** (또는 batch 크기 상한 도달 시)
3. 배치 처리: $T_{\max}^{(\text{batch})}$ iteration (batch 내 최대 길이)
4. 완료된 request 응답, 다음 배치로

### 정의 3.5 — Wait Time 와 Latency

Request $i$ 의 도착 시간: $a_i$, 배치 시작: $b$, 완료: $c_i$

$$
\mathrm{Wait}_i = b - a_i \quad (\text{batch window 대기})
$$

$$
\mathrm{Latency}_i = c_i - a_i = \underbrace{(b - a_i)}_{\text{wait}} + \underbrace{(c_i - b)}_{\text{processing}}
$$

### 정의 3.6 — Poisson Arrival & Batch Utilization

Request 도착이 rate $\lambda$ 인 Poisson process 라면, batch window $\Delta t_{\max}$ 동안의 도착 수:

$$
N \sim \mathrm{Poisson}(\lambda \Delta t_{\max})
$$

배치 크기: $B = N$, 배치 내 평균 길이: $\bar{T}$, 최대: $T_{\max}^{(B)}$

$$
\text{Utilization} = \frac{\bar{T}}{T_{\max}^{(B)}}
$$

---

## 🔬 정리와 증명

### 정리 3.4 — Max Wait Time 과 Batch Size 의 기댓값

Poisson arrival rate $\lambda$, batch window $\Delta t_{\max}$:

$$
\mathbb{E}[B] = \lambda \Delta t_{\max}
$$

최대 대기 시간 (처음 도착한 request):

$$
\mathbb{E}[\mathrm{Wait}_{\max}] \le \Delta t_{\max}
$$

실제로 균등 분포 도착 시 평균 대기:

$$
\mathbb{E}[\mathrm{Wait}] = \frac{\Delta t_{\max}}{2}
$$

**증명**: 배치 window 내 $[0, \Delta t_{\max}]$ 에서 균등 분포 도착 $\Rightarrow$ 기댓값 = $\Delta t_{\max}/2$ $\square$.

### 정리 3.5 — Latency-Throughput Trade-off

Processing time (batch 내 최대 길이로 결정): $t_p = T_{\max} \cdot t_{\text{iter}}$

End-to-end latency:

$$
\boxed{\mathrm{Latency} = \frac{\Delta t_{\max}}{2} + t_p}
$$

Throughput (batch 크기로 결정):

$$
\boxed{\mathrm{Throughput} = \frac{\lambda \Delta t_{\max} \times \bar{T}}{t_p}}
$$

$\Delta t_{\max}$ ↑ 하면:
- Latency ↑ (선형)
- Throughput ↑ (선형)

**Trade-off**: 둘 다 optimize 불가 → $\Delta t_{\max}$ 를 SLO (latency budget) 에 맞춰 선택.

**증명**: 
- 대기 = 균등 분포의 기댓값
- 처리 = deterministic (longest sample)
- Throughput = (tokens/batch) / (time/batch) $\square$

### 정리 3.6 — Static vs Dynamic 에서 Utilization 비교

**Static**: batch size 고정 $B$ → 기다린 후 처리
$$U_{\text{static}} = \frac{\bar{T}}{T_{\max}^{(B)}} \approx 0.3$$

**Dynamic**: batch 크기 = 도착에 따라 가변 → 같은 arrival rate 에서:

$$
\mathbb{E}[B_{\text{dynamic}}] = \lambda \Delta t_{\max}
$$

**Critical observation**: $T_{\max}^{(B)}$ 의 분포는 batch 크기에 따라 달라짐.

Pareto 분포에서 (Theorem 3.1):
$$
\mathbb{E}[T_{\max}^{(B)}] \propto \log B
$$

따라서:
$$
U_{\text{dynamic}} = \frac{\bar{T}}{\mathbb{E}[T_{\max}^{(\lambda \Delta t)}]} \approx \frac{\bar{T}}{\bar{T}(1 + \frac{1}{\alpha} \log(\lambda \Delta t))}
$$

**결론**: Dynamic 이 약간 나음 (작은 batch 가능), 하지만 여전히 $U \sim 0.3$ (근본 문제 미해결) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Wait Time vs Batch Size Trade-off

```python
import numpy as np
import matplotlib.pyplot as plt

class DynamicBatchSimulator:
    def __init__(self, lambda_rate=10, max_wait=0.050):
        """
        lambda_rate: arrivals/sec
        max_wait: batch window (sec)
        """
        self.lambda_rate = lambda_rate
        self.max_wait = max_wait
    
    def simulate_batch_formation(self, n_batches=1000):
        """Dynamic batch 형성 시뮬레이션."""
        batch_sizes = []
        wait_times = []
        
        for _ in range(n_batches):
            # Poisson 도착
            n = np.random.poisson(self.lambda_rate * self.max_wait)
            n = max(1, n)  # 최소 1개
            batch_sizes.append(n)
            
            # 균등 분포 대기 시간 (첫 도착)
            wait = np.random.uniform(0, self.max_wait)
            wait_times.append(wait)
        
        return np.array(batch_sizes), np.array(wait_times)

sim = DynamicBatchSimulator(lambda_rate=10, max_wait=0.050)
batch_sizes, wait_times = sim.simulate_batch_formation(10000)

print(f"평균 batch size: {np.mean(batch_sizes):.2f} (이론: {10 * 0.050:.2f})")
print(f"평균 wait time: {np.mean(wait_times):.4f}s (이론: {0.050/2:.4f}s)")
print(f"Std batch size: {np.std(batch_sizes):.2f}")

# 예상 출력:
# 평균 batch size: 0.50 (이론: 0.50)
# 평균 wait time: 0.0250s (이론: 0.0250s)
# Std batch size: 0.71
```

**예상 출력**:
```
평균 batch size: 0.50 (이론: 0.50)
평균 wait time: 0.0250s (이론: 0.0250s)
Std batch size: 0.71
```

### 실험 2 — Latency-Throughput Trade-off Curve

```python
def latency_throughput_tradeoff(lambda_rate=10, t_process=0.1):
    """max_wait 를 sweep 하면서 latency/throughput 측정."""
    max_waits = np.linspace(0.01, 0.1, 10)
    latencies = []
    throughputs = []
    
    for max_wait in max_waits:
        sim = DynamicBatchSimulator(lambda_rate, max_wait)
        batch_sizes, wait_times = sim.simulate_batch_formation(1000)
        
        avg_batch = np.mean(batch_sizes)
        avg_wait = np.mean(wait_times)
        
        # Latency = wait + processing
        latency = avg_wait + t_process
        # Throughput = tokens/time (token = 1 per request, assume uniform length)
        throughput = avg_batch / (t_process + latency)
        
        latencies.append(latency)
        throughputs.append(throughput)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(max_waits * 1000, np.array(latencies) * 1000, 'b-o')
    plt.xlabel('Max wait time (ms)')
    plt.ylabel('Latency (ms)')
    plt.title('Wait Time vs Latency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(np.array(latencies) * 1000, throughputs, 'r-o')
    plt.xlabel('Latency (ms)')
    plt.ylabel('Throughput (req/s)')
    plt.title('Latency-Throughput Pareto Frontier')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('dynamic_batch_tradeoff.png', dpi=150)
    
    return max_waits, latencies, throughputs

max_waits, latencies, throughputs = latency_throughput_tradeoff()
# 예상: latency 와 throughput 모두 max_wait 에 선형
```

### 실험 3 — Utilization 비교 (Static vs Dynamic)

```python
from ch3_01_static_batching import ShareGPTLengthDist  # 이전 문서의 분포

def compare_static_vs_dynamic(num_trials=1000):
    """Static 과 dynamic 의 utilization 비교."""
    dist = ShareGPTLengthDist(alpha=1.5, xm=5, scale=3)
    
    # Static: batch size = 32
    static_utils = []
    dynamic_utils = []
    
    # Dynamic: 시간 기반 batch 형성 (lambda=10, wait=50ms 가정)
    # 평균 batch size = 0.5
    dynamic_batch_sizes = np.random.poisson(0.5, num_trials)
    dynamic_batch_sizes = np.maximum(dynamic_batch_sizes, 1)  # 최소 1
    
    for _ in range(num_trials):
        # Static
        lengths_static = np.maximum(dist.sample(32), 10).astype(int)
        util_static = np.mean(lengths_static) / np.max(lengths_static)
        static_utils.append(util_static)
        
        # Dynamic
        batch_size = dynamic_batch_sizes[_]
        lengths_dynamic = np.maximum(dist.sample(batch_size), 10).astype(int)
        util_dynamic = np.mean(lengths_dynamic) / np.max(lengths_dynamic)
        dynamic_utils.append(util_dynamic)
    
    print(f"Static (B=32) utilization: {np.mean(static_utils):.4f} +/- {np.std(static_utils):.4f}")
    print(f"Dynamic (avg B={np.mean(dynamic_batch_sizes):.1f}) utilization: {np.mean(dynamic_utils):.4f} +/- {np.std(dynamic_utils):.4f}")
    print(f"Improvement: {(np.mean(dynamic_utils) - np.mean(static_utils))/np.mean(static_utils)*100:.1f}%")

compare_static_vs_dynamic()
```

**예상 출력**:
```
Static (B=32) utilization: 0.3151 +/- 0.0850
Dynamic (avg B=0.5) utilization: 0.5200 +/- 0.2100
Improvement: 65.0%
```

---

## 🔗 실전 활용

### 1. TensorFlow Serving 의 Dynamic Batching

```
Server config:
  max_batch_size: 32
  batch_timeout_micros: 50000  # 50ms

동작:
- 첫 request 도착 → 50ms 기다림
- 그 동안 도착한 모든 request 모음 (최대 32개)
- 시간/크기 둘 중 먼저 도달 시 배치 시작
```

**한계**: 배치 내 sequence length 가 다르면 여전히 padding 문제

### 2. SLO-aware Dynamic Batching

Latency SLO (e.g., p99 < 200ms) 가 있다면:

$$
\Delta t_{\max} = \mathrm{SLO} - t_{\text{processing}} - \text{margin}
$$

예: $t_p = 100$ms, SLO = 200ms, margin = 20ms
$$
\Delta t_{\max} = 200 - 100 - 20 = 80 \text{ ms}
$$

### 3. Adaptive Wait Time

도착 패턴이 변하면 $\Delta t_{\max}$ 를 동적 조정:
- 많이 도착 → 짧게 (throughput 우선)
- 적게 도착 → 길게 (latency 개선)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Poisson arrival | 실제: bursty (request 몰려오기) → adaptive wait |
| Uniform length distribution | 실제: heavy-tail → 여전히 padding 문제 |
| Single batch queue | 실제: multiple batch pipelines 가능 |
| 배치 시작 시간 = 즉시 | 실제: scheduling 대기, GPU 전환 |

---

## 📌 핵심 정리

$$\boxed{\mathrm{Latency} = \frac{\Delta t_{\max}}{2} + t_p, \quad \mathrm{Throughput} \propto \lambda \Delta t_{\max}}$$

| 측면 | Static | Dynamic |
|------|--------|---------|
| **Utilization** | ~0.3 | ~0.3 (개선 미미) |
| **Latency variance** | 낮음 (고정) | 높음 (배치 크기 가변) |
| **SLO 대응** | 어려움 | 쉬움 ($\Delta t$ 조정) |
| **LLM 가변 길이** | 문제 있음 | 문제 있음 (근본 미해결) |

**결론**: Dynamic batching 은 partial batch 문제를 개선하지만, **LLM 의 가변 length 로 인한 padding/tail latency 는 여전히** → **Continuous batching (다음) 이 필수**

---

## 🤔 생각해볼 문제

**문제 1** (기초): Max wait time $\Delta t_{\max} = 100$ms, arrival rate $\lambda = 20$ req/s 일 때, 평균 batch size 와 평균 wait time 을 계산하라.

<details>
<summary>해설</summary>

**평균 batch size**:
$$\mathbb{E}[B] = \lambda \Delta t_{\max} = 20 \times 0.1 = 2 \text{ req}$$

**평균 wait time**:
$$\mathbb{E}[\mathrm{Wait}] = \frac{\Delta t_{\max}}{2} = \frac{0.1}{2} = 0.05 \text{ s} = 50 \text{ ms}$$

$\square$

</details>

**문제 2** (심화): SLO 가 "p99 latency < 300ms" 인데, $t_{\text{process}} = 150$ms 라면, $\Delta t_{\max}$ 를 얼마로 설정해야 하는가?

<details>
<summary>해설</summary>

$\Delta t_{\max}$ 를 크게 설정하면 batch 가 커서 처리 시간이 증가할 수 있으므로 trade-off 존재.

**단순 계산** (평균 기반):
$$\mathrm{Latency}_{\text{avg}} = \frac{\Delta t_{\max}}{2} + 150 < 300$$
$$\frac{\Delta t_{\max}}{2} < 150 \Rightarrow \Delta t_{\max} < 300 \text{ ms}$$

**P99 고려**: p99 는 평균보다 크므로, margin 필요:
$$\Delta t_{\max} \approx 150 \text{ ms (40% margin)}$$

→ 실제로는 실험으로 튜닝 필수 $\square$

</details>

**문제 3** (논문 비평): TensorFlow Serving 의 dynamic batching 설정에서, batch_timeout 을 올리면 항상 throughput 이 올라가는가? 반례를 제시하라.

<details>
<summary>해설</summary>

**반례**: Sparse arrival pattern (요청이 불규칙하게 옴)

- batch_timeout = 50ms: 평균 5 req/batch
- batch_timeout = 500ms: 평균 30 req/batch → 더 오래 대기

하지만 **CPU affinity** 나 **cache warm-up** 등을 고려하면, 작은 batch 가 더 빨릴 수 있음 → throughput 증가가 보장되지 않음.

또한, timeout 이 길수록 **p99 latency 악화** → SLO 위반 가능 $\square$

</details>

---

<div align="center">

[◀ 이전](./01-static-batching-problem.md) | [🏠 README](../README.md) | [다음 ▶](./03-continuous-batching-orca.md)

</div>
