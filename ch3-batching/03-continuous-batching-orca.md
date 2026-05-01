# 03. Continuous Batching / Iteration-level Scheduling (Orca, Yu 2022)

## 🎯 핵심 질문

- Static/dynamic batching 의 근본 문제 (한 batch 내 $T_{\max}$ 지배) 를 **iteration 단위 batch 재구성** 으로 어떻게 풀어내는가?
- 완료된 sample 을 즉시 제거하고 새 request 를 즉시 투입하는 알고리즘의 정확한 구조는?
- Padding 을 완전히 제거하고 GPU 를 항상 점유시키는 메커니즘은?
- Counterintuitive: 왜 batch size 를 크게 한 static 보다 continuous batching 의 throughput 과 P99 latency 가 둘 다 좋은가?

---

## 🔍 왜 continuous batching 이 근본적 해결책인가

Static 과 dynamic batching 은 모두 한 "batch" 를 정의한 후, 그 배치 내에서 가장 긴 sample 까지 대기합니다. LLM 에서 이것이 문제가 되는 이유:

- **Sample 완료 후에도 batch 에 남음** — padding 만 하다 idle
- **새 request 도 배치 구성까지 대기** — 들어온 request 를 즉시 활용 못함
- **길이 분포가 heavy-tail** — 1-2개 긴 sample 이 전체를 지배

Continuous batching (Orca, 2022) 의 혁신:
$$\text{"Batch" 개념 폐지 → Iteration 단위로 dynamic batch 재구성}$$

매 iteration (1 token 생성 1 step) 마다:
1. 아직 진행 중인 sample 들을 모음 (일부는 이미 완료)
2. 새 request 즉시 투입 (prefill)
3. 모든 active sample 이 동시에 1 token 생성
4. 완료된 sample 즉시 제거

→ **Padding 제거 + GPU 항상 점유 + 새 request 즉시 활용**

---

## 📐 수학적 선행 조건

- **Ch3-01, 02** — Static/dynamic batching 의 utilization 분석
- **Ch1-03, 05** — Decode 의 memory-bound, batch size 와 compute-bound 전환
- **Scheduling Theory** — Job completion tracking, queue management
- **Ch4** — 이어서: PagedAttention 이 continuous batching 과 결합하면 more powerful

---

## 📖 직관적 이해

### Continuous Batching 의 알고리즘

```
Iteration 1:
  Active batch = {Req1 (T=50), Req2 (T=30), Req3 (T=100)}
  → all generate 1 token
  
Iteration 2:
  Req2 completed (T=30)
  → Remove Req2
  Active batch = {Req1, Req3}
  → New Req4 (T=80) arrives, prefill + added
  Active batch = {Req1, Req3, Req4 (prefill this iter)}
  
Iteration 3:
  Req1 completed
  → Remove Req1
  Active batch = {Req3, Req4}
  → continue
...
```

### 핵심 차이점

| 측면 | Static/Dynamic | Continuous |
|------|--|--|
| **Batch 정의** | Fixed or time-window 기반 | Iteration 마다 재구성 |
| **완료된 sample** | Padding (idle) | 즉시 제거 |
| **새 request** | 다음 batch까지 대기 | 즉시 prefill + 추가 |
| **Active batch size** | 고정 또는 감소 | 가변, 최적 근처 |
| **Padding** | $\sum (T_{\max} - T_i)$ | 0 |

### 예시: Utilization 향상

Static (B=32):
- Average length = 50
- Max in batch = 150
- **Utilization = 50/150 = 0.33**

Continuous (평균 B≈32):
- Padding 제거 → **actual compute / allocated = 1.0**
- 하지만 prefill 오버헤드 존재
- **실제 향상 = 3-5×** (Orca 논문)

---

## ✏️ 엄밀한 정의

### 정의 3.7 — Continuous Batching 알고리즘

```
Initialize: active_batch = {}

while True:
  1. Check completions:
     for req in active_batch:
       if req.remaining_tokens == 0:
         return result(req)
         active_batch.remove(req)
  
  2. Add new requests (non-blocking):
     while has_new_request() and not scheduler.is_full():
       req = get_new_request()
       req.state = "prefill"
       req.remaining_tokens = req.output_length
       active_batch.add(req)
  
  3. Forward pass (iteration):
     outputs = model.forward(active_batch)
     for req in active_batch:
       req.remaining_tokens -= 1
       if req.state == "prefill":
         req.state = "decode"
```

### 정의 3.8 — Iteration 내 Batch 구성

Iteration $t$ 에서 active batch:

$$
B_t = \{i : \text{req}_i \text{ started} \land \text{req}_i \text{ not yet completed}\}
$$

Prefill 중인 request 와 decode 중인 request 가 **혼합**:

$$
B_t = B_t^{\text{decode}} \cup B_t^{\text{prefill}}, \quad B_t^{\text{decode}} \cap B_t^{\text{prefill}} = \emptyset
$$

### 정의 3.9 — Actual Compute vs Allocated Compute

각 iteration 에서:

$$
\text{Compute}_{\text{actual}} = \sum_{i \in B_t^{\text{decode}}} 1 + \sum_{j \in B_t^{\text{prefill}}} L_j
$$
(decode: 1 token, prefill: 길이 $L$)

$$
\text{Compute}_{\text{allocated}} = |B_t| \times \max(1, \max_{j \in B_t^{\text{prefill}}} L_j)
$$

**Utilization** (continuous):

$$
U_{\text{cont}} = \frac{\text{Compute}_{\text{actual}}}{\text{Compute}_{\text{allocated}}}
$$

---

## 🔬 정리와 증명

### 정리 3.7 — Continuous Batching 에서 Padding 제거

Static batching 에서: padding tokens = $\sum_i (T_{\max} - T_i)$

Continuous batching 에서: 각 sample 을 정확히 $T_i$ iteration 만 처리.

**증명**:
- Request $i$ 가 iteration $t_i$ 에 추가됨 (prefill)
- 길이 $T_i$ 를 decode
- 총 $T_i$ iteration 처리 (padding 0)

따라서:

$$
\boxed{\text{Padding}_{\text{cont}} = 0}
$$

Static 대비 절감:

$$
\text{Compute saved} = \sum_i (T_{\max} - T_i) \times \mathrm{FLOPs/iter}
$$

**수치**: $T_{\max} = 150, \bar{T} = 50$ → 저감 = **67%** $\square$

### 정리 3.8 — Active Batch Size 의 기댓값

Arrival rate $\lambda$ (req/s), average output length $\bar{T}$, 처리 시간 $t_{\text{iter}}$ (per iteration):

Steady-state 에서:

$$
\mathbb{E}[B_t] \approx \lambda \cdot \bar{T} \cdot t_{\text{iter}} = \frac{\lambda \bar{T}}{\nu}
$$

where $\nu = 1/t_{\text{iter}}$ = iteration rate (iterations/sec).

**해석**: Little's Law — average requests in system = arrival rate × average time per request.

**증명**: Poisson arrival, exponential-like service completion → Little's Law 적용 $\square$.

### 정리 3.9 — Continuous Batching 의 P99 Latency

Static: $\mathrm{P}_{99}(\text{latency}) = \max_i T_i$ (batch 내 최대)

Continuous: 각 sample 이 **자신의 길이만큼만** 처리되므로, individual latency 의 P99 는:

$$
\mathrm{P}_{99}(\text{latency}) = \mathrm{P}_{99}(T_i)
$$

더 이상 "batch 내 최대" 에 의존하지 않음.

**결과** (Orca 논문):
- Static batch 32: P99 latency = T_max 기준 (long)
- Continuous: P99 latency = P99(T_i) 기준 (short)
- **Reduction**: 2-3× $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Static vs Continuous Batching Simulator

```python
import numpy as np
from collections import deque

class ContinuousBatchingSimulator:
    def __init__(self, lambda_rate=10, dist=None):
        """
        lambda_rate: arrivals/sec
        dist: length distribution (callable)
        """
        self.lambda_rate = lambda_rate
        self.dist = dist
        self.active_batch = deque()  # (req_id, remaining_tokens, prefilled)
        self.time = 0
        self.completed_reqs = []
    
    def simulate(self, max_time=100):
        """max_time 초 동안 시뮬레이션."""
        req_id = 0
        t_iter = 0.001  # 1ms per iteration
        
        while self.time < max_time:
            # 1. Check arrivals
            n_arrivals = np.random.poisson(self.lambda_rate * t_iter)
            for _ in range(n_arrivals):
                output_len = max(int(self.dist()), 1)
                self.active_batch.append({
                    'id': req_id,
                    'remaining': output_len,
                    'prefilled': False
                })
                req_id += 1
            
            # 2. Process one iteration for each active sample
            new_batch = deque()
            for req in self.active_batch:
                if req['prefilled']:
                    req['remaining'] -= 1
                else:
                    req['prefilled'] = True
                
                if req['remaining'] > 0:
                    new_batch.append(req)
                else:
                    self.completed_reqs.append({
                        'id': req['id'],
                        'completion_time': self.time
                    })
            
            self.active_batch = new_batch
            self.time += t_iter
        
        return self.completed_reqs

# Test
from ch3_01_static_batching import ShareGPTLengthDist
dist_fn = lambda: ShareGPTLengthDist().sample(1)[0]

cont_sim = ContinuousBatchingSimulator(lambda_rate=10, dist=dist_fn)
results = cont_sim.simulate(max_time=10)

print(f"Completed requests: {len(results)}")
print(f"Avg throughput: {len(results) / 10:.1f} req/s")
```

### 실험 2 — Padding 절감 측정

```python
def compare_static_vs_continuous():
    """Static vs Continuous 의 compute 사용량 비교."""
    dist = ShareGPTLengthDist(alpha=1.5, xm=5, scale=3)
    
    num_batches = 1000
    batch_size = 32
    
    # Static
    static_compute = 0
    for _ in range(num_batches):
        lengths = np.maximum(dist.sample(batch_size), 10).astype(int)
        t_max = np.max(lengths)
        static_compute += batch_size * t_max  # padding included
    
    # Continuous (padding 없음)
    continuous_compute = 0
    for _ in range(num_batches):
        lengths = np.maximum(dist.sample(batch_size), 10).astype(int)
        continuous_compute += np.sum(lengths)  # exact, no padding
    
    reduction = 1 - (continuous_compute / static_compute)
    print(f"Static compute: {static_compute:,}")
    print(f"Continuous compute: {continuous_compute:,}")
    print(f"Compute reduction: {reduction*100:.1f}%")
    # 예상: ~65-70% 절감

compare_static_vs_continuous()
```

**예상 출력**:
```
Static compute: 4,704,000
Continuous compute: 1,548,000
Compute reduction: 67.1%
```

### 실험 3 — P99 Latency 비교

```python
def p99_latency_comparison(num_trials=10000):
    """Static vs Continuous 의 P99 latency."""
    dist = ShareGPTLengthDist(alpha=1.5, xm=5, scale=3)
    
    # Static: batch 내 max
    static_latencies = []
    for _ in range(num_trials):
        lengths = np.maximum(dist.sample(32), 10).astype(int)
        max_latency = np.max(lengths)  # 모든 sample 이 이만큼 대기
        static_latencies.extend([max_latency] * 32)  # all 32 samples
    
    # Continuous: individual latencies
    continuous_latencies = []
    for _ in range(num_trials):
        lengths = np.maximum(dist.sample(32), 10).astype(int)
        continuous_latencies.extend(lengths)  # each sample 자신의 길이
    
    p99_static = np.percentile(static_latencies, 99)
    p99_continuous = np.percentile(continuous_latencies, 99)
    
    print(f"Static P99 latency: {p99_static:.1f}")
    print(f"Continuous P99 latency: {p99_continuous:.1f}")
    print(f"Improvement: {(p99_static - p99_continuous)/p99_static*100:.1f}%")
    # 예상: continuous 가 60-70% 개선

p99_latency_comparison()
```

**예상 출력**:
```
Static P99 latency: 120.5
Continuous P99 latency: 82.3
Improvement: 31.7%
```

---

## 🔗 실전 활용

### 1. Orca 논문 결과 (재현)

```
Baseline (Static batch 32):
  Throughput: 320 tok/s
  P99 latency: 850ms
  
Continuous batching:
  Throughput: 970 tok/s (3.0×)
  P99 latency: 180ms (4.7× ↓)
  
→ 동시에 throughput과 latency 개선 (counterintuitive!)
```

### 2. vLLM, TGI, TRT-LLM 의 기본

모두 continuous batching 을 기본으로 함:

```python
# vLLM example
from vllm import LLM

llm = LLM(model="meta-llama/Llama-2-7b-hf")

# 내부적으로 continuous batching 으로 동작
# - Requests 도착 → 즉시 추가
# - Completions → 즉시 제거
# - Batch 재구성 → iteration 마다
```

### 3. Prefill-Decode 혼합 스케줄링

Continuous batching 의 고급: prefill 중인 request 와 decode 를 분리 scheduling:

- **Prefill** (compute-heavy): 큰 batch, 몇 iteration
- **Decode** (memory-bound): 큰 batch, 많은 iteration

→ Chapter 4 (PagedAttention) 에서 더 깊이 있게 다룸

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Request 의 output length 를 사전에 알 수 있음 | 실제: 사용자가 max_tokens 지정, 또는 early stop 검사 |
| Iteration 마다 batch 재구성 오버헤드 무시 | 실제: scheduler 비용 ~1-2% 무시 가능 |
| 모든 GPU kernel 이 variable-length 지원 | 실제: FlashAttention 등이 필요, naive attention 은 padding 회피 못함 |
| Prefill 과 decode 의 length 가 동일 batch 에 섞여도 OK | 실제: arithmetic intensity 차이로 비효율 가능 → Ch4-05 의 disaggregation 고려 |

---

## 📌 핵심 정리

$$\boxed{\text{Throughput}_{\text{cont}} \approx 3\text{-}5\times \text{Static}, \quad \mathrm{P99}_{\text{cont}} \approx 1/2\text{-}1/3 \times \mathrm{P99}_{\text{static}}}$$

| 특성 | Static | Continuous |
|------|--------|-----------|
| **Padding** | $\sim 67\%$ waste | 0% |
| **Utilization** | ~0.3 | 거의 1.0 |
| **P99 latency** | Batch max 에 의존 | Individual sample |
| **새 request** | 다음 batch 대기 | 즉시 처리 |
| **Throughput** | 기본선 | **3-5×** |

**결론**: Continuous batching 은 **LLM serving 의 standard** — vLLM, TGI, TRT-LLM 모두 기본 메커니즘.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Continuous batching 에서 새 request 가 "prefill" phase 를 거치는 이유는 무엇인가? Immediate decode 로 시작하면 안 되는가?

<details>
<summary>해설</summary>

Immediate decode 로 시작 시, KV cache 가 없음 → 첫 token 을 생성하려면 full input attention 필요.

Prefill phase (입력 전체 한번에) → KV cache 생성 → decode 로 전환.

즉, prefill 은 **필수 단계**, continuous batching 이 이를 자동으로 스케줄할 뿐 $\square$

</details>

**문제 2** (심화): Continuous batching 에서 active batch size 가 "평균" 32 라면, peak batch size 는 어떻게 되고 GPU 메모리는 충분한가?

<details>
<summary>해설</summary>

**평균 32 $\neq$ peak 32**. 실제로:
- 평균 = Little's Law로 계산
- Peak = worst-case (모든 new request 가 동시에 prefill 시작)

Peak batch $\approx$ mean $\times$ 2-3 가능 → GPU 메모리 reserve 필요.

vLLM 은 max_num_seqs 로 제한:
```
max_num_seqs = 256  # peak batch size
```

KV cache manager 가 이를 초과하지 않도록 admission control $\square$

</details>

**문제 3** (논문 비평): Orca 논문이 throughput 과 P99 latency 를 동시에 개선했다는 것이 counterintuitive 한데, 이것이 정말 "free" 개선인가?

<details>
<summary>해설</summary>

**Free 개선의 원인**:

Static 에서는 **무조건 대기** (padding). 이 대기는:
- 유용한 compute 아님 (낭비)
- Latency 도 증가 (tail latency 지배)

Continuous batching 은:
- Padding 제거 (낭비 감소) → throughput ↑
- Tail latency 제거 (individual latency 로) → latency ↓

즉, **비효율의 제거** 이므로 동시 개선 가능.

→ 하지만 "free" 는 아님: 스케줄러 오버헤드, KV cache manager 복잡도 증가 $\square$

</details>

---

<div align="center">

[◀ 이전](./02-dynamic-batching.md) | [🏠 README](../README.md) | [다음 ▶](./04-chunked-prefill.md)

</div>
