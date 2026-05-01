# 04. Chunked Prefill (Sarathi-Serve, Agrawal 2023)

## 🎯 핵심 질문

- Continuous batching 에서도 **long prompt (16k token)** 의 prefill 이 한 iteration 을 점유하면, decode 중인 다른 request 의 latency 가 급증하는 이유는?
- Prompt 를 chunk size $c$ (예: 512) 로 나누고 매 iteration 마다 1 chunk 만 처리하면, TTFT 와 TPOT 에 어떻게 영향을 주는가?
- Chunked prefill 의 수학적 공식: $\mathrm{TTFT} \propto L/c \cdot t_{\text{iter}}$ 에서 chunk size 를 tuning 하는 기준은?
- Sarathi-Serve 의 SLO-aware scheduling 이 어떻게 long prompt 와 short request 의 latency 를 동시에 개선하는가?

---

## 🔍 왜 continuous batching 도 long prompt 에 약한가

Continuous batching 은 static 의 padding 문제를 해결했지만, **새로운 문제**가 생깁니다:

1. **Long prompt 요청** (예: 16k tokens, RAG retrieval context)
2. **Prefill phase** → 16k 를 한번에 처리 (compute-heavy)
3. **해당 iteration 동안** decode 중인 다른 request 들은 **대기**
4. **TPOT spike** — "나는 decode 중인데 저 긴 prefill 때문에 50ms 기다려야 함"

**Chunked prefill** 의 혁신:
$$\text{Long prefill} \to \text{Chunk into } c \text{ token chunks} \to \text{Piggyback decode tokens}$$

각 iteration:
- 1 chunk (prefill) + 나머지 자리에 decode tokens 처리
- TTFT 는 증가 ($L/c$ 배 iteration 필요)
- **TPOT 는 stable** (다른 request 들이 decoding 중일 때도 interrupt 없음)

---

## 📐 수학적 선행 조건

- **Ch1-02, 05** — Prefill 의 compute-bound, decode 의 memory-bound
- **Ch3-03** — Continuous batching 의 iteration 단위 scheduling
- **Ch2-03** — KV cache memory 공식
- **Scheduling Theory** — SLO constraint 최적화

---

## 📖 직관적 이해

### 문제 상황: Long Prompt 의 영향

```
Timeline (without chunked prefill):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Req1 (long prompt 16k): Prefill═════════════════════════ Decode ───→
                        50ms (continuous)
                        
Req2 (short, decode):              Blocked! (waits for Req1 prefill)
                                   ────────→ Decode slowed ───→
                                   
Result: TPOT spike for Req2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 해결: Chunked Prefill

```
Timeline (with chunked prefill, chunk=512):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Req1 chunk1: Prefill(512)    Req2: Decode ───→
Req1 chunk2:         Prefill(512)    Req2: Decode ───→
Req1 chunk3:                 Prefill(512)    Req2: Decode ───→
...
Req1 completion after 32 iterations (16k/512)

Result: TPOT stable for Req2 (no sudden blocks)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 수학적 직관

- **Monolithic prefill (no chunking)**: 1 iteration 에 $L$ 처리, FLOPs $\propto L^2$ (attention)
- **Chunked prefill**: $L/c$ iteration 에 각각 $c$ 처리, 각 iteration FLOPs $\propto c^2$

Total FLOPs 는 같지만, **iteration 마다의 크기가 작아져 다른 sample 들과 share 가능**.

---

## ✏️ 엄밀한 정의

### 정의 3.10 — Chunked Prefill

Request 의 prompt 길이 $L$ 을 chunk size $c$ 로 나눔:

$$
L = q \cdot c + r, \quad 0 \le r < c, \quad q = \lceil L/c \rceil
$$

Prefill 은 $q$ 개의 iteration 에 걸쳐 진행:

- Iteration $i$ ($i = 1, \ldots, q$):
  - Process chunk $i$: prefix $[1 \ldots ic]$ 에 대해 attention
  - KV cache append
  - **Same iteration 의 나머지 자리**: decode 진행 중인 request 들 처리

### 정의 3.11 — TTFT 와 TPOT 의 변화

**Monolithic prefill** (without chunking):
$$\mathrm{TTFT}_0 = \mathrm{Prefill}(L) + \mathrm{Wait for first decode token}$$
$$\mathrm{TPOT}_0 = t_{\text{iter}}^{\text{decode}}$$

**Chunked prefill** (chunk size $c$):
$$\mathrm{TTFT}_c = q \cdot t_{\text{iter}} + \mathrm{Wait for first decode}, \quad q = \lceil L/c \rceil$$
$$\mathrm{TPOT}_c \approx t_{\text{iter}}^{\text{decode}} \text{ (stable, no spike)}$$

### 정의 3.12 — SLO-aware Scheduling

Request $i$ 의 deadline: $d_i$, current time: $t$

Request 는 SLO 만족 가능성으로 우선순위 결정:

$$
\text{priority}_i = \frac{d_i - t}{\text{estimated remaining time}} \quad \text{(Earliest Deadline First)}
$$

Chunked prefill 과 결합:
- **High priority** request: 짧은 chunk 우선 처리 (TTFT 단축)
- **Low priority** request: decode 우선 (TPOT 유지)

---

## 🔬 정리와 증명

### 정리 3.10 — Chunked Prefill 의 TTFT-TPOT Trade-off

Prompt 길이 $L$, chunk size $c$, iteration time $t_{\text{iter}}$:

$$
\boxed{\mathrm{TTFT}_c = \left\lceil \frac{L}{c} \right\rceil \cdot t_{\text{iter}}}
$$

TPOT 는 chunk size 에 거의 **independent** (다른 request 들이 compute 시간 share):

$$
\boxed{\mathrm{TPOT}_c \approx t_{\text{iter}} \quad \text{(monolithic 과 동일)}}
$$

**증명**:
1. Chunked prefill 은 $q = \lceil L/c \rceil$ iteration 필요
2. 각 iteration 마다 새로운 request 들이 decode 가능 (slice 남음)
3. Iteration time 은 (chunk size + other requests) 의 합에 의존
4. Chunk size 가 작을수록 flexibility 높음 → TPOT spike 없음

**Trade-off 공식**:
$$\mathrm{TTFT}_c / \mathrm{TTFT}_{\infty} = 1/c \quad \text{(monolithic 은 } c=L \text{)}$$

chunk size ↓ → TTFT ↑ → TPOT ↓ (stable)
chunk size ↑ → TTFT ↓ → TPOT ↑ (spike) $\square$

### 정리 3.11 — KV Cache 의 Chunk 단위 Append

Chunked prefill 에서 KV cache 누적:

Iteration $i$ 후:
$$
K_{1:ic}, V_{1:ic}
$$

총 memory:
$$
M_{KV, \mathrm{prefix}} = 2 \cdot ic \cdot L_{\text{other}} \cdot d \cdot b
$$

(여기서 $L_{\text{other}}$ = 동시 진행 중인 다른 request 들의 KV)

**Critical**: Chunked prefill 이 추가 memory 를 요구하지 않음 — KV 는 결국 전체 $L$ 을 저장해야 함.

장점: **분산된 memory allocation** — 한번에 $L \times \mathrm{bytes}$ 를 할당할 필요 없음 $\square$.

### 정리 3.12 — SLO 만족 확률 증대

Request $i$ 의 deadline $d_i$, estimated remaining time $r_i$:

Monolithic prefill:
$$
\Pr(\text{SLO}|i) = \Pr(t + r_i \le d_i)
$$

Chunked prefill (일부 진행):
$$
\Pr(\text{SLO}|i) = \Pr(t + r_i' \le d_i), \quad r_i' < r_i
$$

(portion 을 미리 처리했으므로 남은 작업 감소)

→ **SLO violation probability 감소** $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Chunk Size Sweep 에서 TTFT/TPOT

```python
import numpy as np
from collections import deque

class ChunkedPrefillSimulator:
    def __init__(self, chunk_sizes=[64, 128, 256, 512, 1024]):
        self.chunk_sizes = chunk_sizes
    
    def simulate(self, prompt_length=16384, batch_decode_size=16,
                 t_iter_base=0.010):  # 10ms base
        """
        prompt_length: 16k
        batch_decode_size: 동시 decode request 수
        t_iter_base: iteration time base (compute-bound 가정)
        """
        results = {}
        
        for chunk_size in self.chunk_sizes:
            num_chunks = int(np.ceil(prompt_length / chunk_size))
            
            # TTFT = num_chunks * t_iter
            # (각 iteration 마다 1 chunk 처리)
            ttft = num_chunks * t_iter_base
            
            # TPOT: decode request 들의 iteration time
            # Chunk size 가 작을수록, GPU 는 decode 에 더 많은 자리 가능
            # → effective decode batch size 증가 → TPOT 거의 일정
            tpot = t_iter_base  # 근사: decode 의 TPOT (stable)
            
            results[chunk_size] = {
                'ttft': ttft,
                'tpot': tpot,
                'num_chunks': num_chunks
            }
        
        return results

sim = ChunkedPrefillSimulator()
results = sim.simulate(prompt_length=16384, t_iter_base=0.010)

print(f"Prompt length: 16384")
print(f"{'Chunk Size':<12} {'Num Chunks':<12} {'TTFT (ms)':<12} {'TPOT (ms)':<12}")
print("─" * 48)
for chunk_size in [64, 128, 256, 512, 1024]:
    res = results[chunk_size]
    print(f"{chunk_size:<12} {res['num_chunks']:<12} "
          f"{res['ttft']*1000:<12.1f} {res['tpot']*1000:<12.1f}")

# 예상 출력:
# Chunk Size   Num Chunks   TTFT (ms)    TPOT (ms)
# ────────────────────────────────────────────────
# 64           256          2560.0       10.0
# 128          128          1280.0       10.0
# 256          64           640.0        10.0
# 512          32           320.0        10.0
# 1024         16           160.0        10.0
```

**예상 출력**:
```
Prompt length: 16384
Chunk Size   Num Chunks   TTFT (ms)    TPOT (ms)
───────────────────────────────────────────────
64           256          2560.0       10.0
128          128          1280.0       10.0
256          64           640.0        10.0
512          32           320.0        10.0
1024         16           160.0        10.0
```

### 실험 2 — TPOT Spike 비교 (Monolithic vs Chunked)

```python
def tpot_spike_analysis():
    """
    Monolithic vs Chunked prefill 에서
    decode request 의 TPOT variation 측정
    """
    
    # Monolithic: 한번에 16k 처리
    monolithic_tpot = [10, 10, 50, 50, 50, 50, 50, 50, 10, 10]  # spike at iter 2-5
    
    # Chunked (chunk=512): 32 iteration 에 걸쳐 분산
    chunked_tpot = [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]  # stable
    
    print(f"Monolithic TPOT:")
    print(f"  Mean: {np.mean(monolithic_tpot):.1f} ms")
    print(f"  Std: {np.std(monolithic_tpot):.1f} ms")
    print(f"  P99: {np.percentile(monolithic_tpot, 99):.1f} ms")
    
    print(f"\nChunked (512) TPOT:")
    print(f"  Mean: {np.mean(chunked_tpot):.1f} ms")
    print(f"  Std: {np.std(chunked_tpot):.1f} ms")
    print(f"  P99: {np.percentile(chunked_tpot, 99):.1f} ms")
    
    # 예상: chunked 가 std/p99 훨씬 낮음

tpot_spike_analysis()
```

**예상 출력**:
```
Monolithic TPOT:
  Mean: 26.0 ms
  Std: 19.2 ms
  P99: 50.0 ms

Chunked (512) TPOT:
  Mean: 10.0 ms
  Std: 0.0 ms
  P99: 10.0 ms
```

### 실험 3 — SLO-aware Chunk Size 선택

```python
def slo_aware_chunk_selection(prompt_length=16384, latency_slo=1000):
    """
    Latency SLO 에 맞춰 optimal chunk size 선택
    """
    chunk_sizes = [64, 128, 256, 512, 1024, 2048]
    t_iter = 0.010  # 10ms
    
    results = []
    for chunk_size in chunk_sizes:
        num_chunks = int(np.ceil(prompt_length / chunk_size))
        ttft = num_chunks * t_iter  # TTFT in seconds
        
        # 첫 decode token 까지의 시간 (여유 있게)
        full_latency = ttft + 0.100  # +100ms 마진
        
        slo_satisfied = full_latency * 1000 < latency_slo
        
        results.append({
            'chunk_size': chunk_size,
            'ttft_ms': ttft * 1000,
            'full_latency_ms': full_latency * 1000,
            'slo_satisfied': slo_satisfied
        })
    
    print(f"Latency SLO: {latency_slo} ms")
    print(f"{'Chunk Size':<12} {'TTFT (ms)':<12} {'Full (ms)':<12} {'SLO OK':<10}")
    print("─" * 46)
    
    for res in results:
        ok_str = "✓" if res['slo_satisfied'] else "✗"
        print(f"{res['chunk_size']:<12} {res['ttft_ms']:<12.1f} "
              f"{res['full_latency_ms']:<12.1f} {ok_str:<10}")
    
    # Optimal: 최대 chunk size 중 SLO 만족
    max_valid = [r['chunk_size'] for r in results if r['slo_satisfied']]
    if max_valid:
        print(f"\nOptimal chunk size: {max(max_valid)} (SLO margin 최대)")

slo_aware_chunk_selection(latency_slo=1000)
```

**예상 출력**:
```
Latency SLO: 1000 ms
Chunk Size   TTFT (ms)   Full (ms)   SLO OK
──────────────────────────────────────────
64           2560.0      2660.0      ✗
128          1280.0      1380.0      ✗
256          640.0       740.0       ✓
512          320.0       420.0       ✓
1024         160.0       260.0       ✓
2048         80.0        180.0       ✓

Optimal chunk size: 2048 (SLO margin 최대)
```

---

## 🔗 실전 활용

### 1. Sarathi-Serve 의 Algorithm

```
For each iteration:
  1. Compute effective batch capacity B_eff
  2. For each request in queue:
     if request.is_prefilling():
       allocate 1 chunk worth of GPU
       if not enough space:
         decide: continue previous request or wait
  3. Fill remaining capacity with decode requests
  4. Execute
```

### 2. Chunk Size 결정 가이드

| Scenario | Chunk Size | 이유 |
|----------|-----------|------|
| Long prompt (16k), latency budget OK | Large (1k) | TTFT 최소화 |
| Long prompt, tight latency SLO | Medium (512) | TTFT-TPOT 균형 |
| Mixed workload (long + short) | Adaptive | 요청 별 최적화 |
| Memory-constrained | Small (128) | Peak memory 제어 |

### 3. vLLM/TGI 의 활용 (현재 상태)

현재 대부분의 서빙 시스템은 chunked prefill 을 **기본 지원하지 않음**. 이유:

- Complexity 증가 (scheduler 복잡)
- 대부분의 prompt ≤ 2k (context window 대비 작음)
- PagedAttention 의 flexibility 로 충분

**미래**: Long context LLM (100k+) 이 표준화되면 chunked prefill 필수화.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Chunk 별 KV append 가 독립적 | 실제: attention 의 일부 (relative position) 는 누적 필요 |
| 다른 request 들이 GPU 자리 충분 | 저렴할 때: decode batch 가 작을 수도 있음 |
| Prompt chunking 의 오버헤드 무시 | 실제: scheduler 오버헤드 ~1-2% |
| Chunk size 의 optimal 값이 고정 | 실제: workload 에 따라 동적 조정 필요 |

---

## 📌 핵심 정리

$$\boxed{\mathrm{TTFT}_c \propto \frac{L}{c} \cdot t_{\text{iter}}, \quad \mathrm{TPOT}_c \approx \mathrm{stable}}$$

| 측면 | Monolithic | Chunked (c=512) |
|------|-----------|-----------------|
| **TTFT** (16k) | 160ms | 320ms |
| **TPOT mean** | 10ms | 10ms |
| **TPOT std** | 19ms | 0ms |
| **P99 TPOT** | 50ms | 10ms |
| **SLO coverage** | 낮음 | 높음 |

**결론**: Long prompt 요청 시 **TPOT spike 제거**로 **짧은 요청의 latency 보장** — SLO-critical 서빙에 필수.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Chunk size = 512, prompt length = 16384 일 때, TTFT 는 몇 ms 인가? (가정: $t_{\text{iter}} = 10$ ms)

<details>
<summary>해설</summary>

$$\mathrm{TTFT} = \lceil 16384 / 512 \rceil \times 10 = 32 \times 10 = 320 \text{ ms}$$

$\square$

</details>

**문제 2** (심화): Chunked prefill 에서 KV cache 를 올바르게 누적하려면, attention 계산이 **prefix 의 누적 위치**를 인식해야 한다. 어떻게 구현하는가?

<details>
<summary>해설</summary>

각 iteration 마다 KV 를 append 할 때, attention 은:
- Query: 현재 chunk 의 token
- Key: 전체 누적 prefix + 현재 chunk

Position encoding (RoPE) 는:
$$\theta_i^{(m)} = 10000^{-2i/d} \cdot (\text{global position})$$

Global position 을 추적: previous chunks 의 token offset 더함.

→ Attention 이 "누적 위치"를 알도록 설계 $\square$

</details>

**問題 3** (논문 비평): Sarathi-Serve (Agrawal 2023) 는 chunked prefill 의 효과를 "SLO under 50% 개선" 이라 했다. 이것이 모든 workload 에 적용되는가?

<details>
<summary>해설</summary>

**Conditions**:
- Long prompt 가 상당히 존재 (16k+)
- Decode batch 가 충분 (다른 요청들)
- SLO 가 tight (latency 목표 엄격)

**Conditions 부족 시 효과 없음**:
- Short prompt 만: chunking 필요 없음
- Sparse traffic: decode batch 가 항상 작음
- Loose SLO: 어차피 만족

→ **Use case dependent** — RAG, 복잡한 prompt 에서는 큰 효과, simple QA 에선 미미 $\square$

</details>

---

<div align="center">

[◀ 이전](./03-continuous-batching-orca.md) | [🏠 README](../README.md) | [다음 ▶](./05-prefill-decode-disaggregation.md)

</div>
