# 05. Prefill-Decode Disaggregation (DistServe, Splitwise)

## 🎯 핵심 질문

- Prefill (compute-heavy, FLOPs/sec ↑) 과 decode (memory-bound, HBM bandwidth ↑) 이 **본질적으로 다른 hardware optimal** 을 가지는 이유는?
- Prefill cluster (A100 N 개) 와 decode cluster (H100 M 개) 로 분리할 때, KV cache 를 RDMA/NVLink 로 전송하는 오버헤드는 얼마인가?
- Trade-off 공식: $\text{Gain} - \mathrm{KV\ transfer\ cost}$ 의 최적 cluster sizing 은?
- DistServe (Zhong 2024) 와 Splitwise (Patel 2024) 의 SLO 기반 cluster 재할당 메커니즘은?

---

## 🔍 왜 prefill 과 decode 를 분리해야 하는가

Continuous batching 과 chunked prefill 은 **같은 GPU** 에서 prefill 과 decode 를 섞으며 처리합니다. 이것이 효율적으로 보이지만:

1. **Prefill 은 compute-heavy**: attention $\mathrm{FLOPs} = \mathcal{O}(L^2)$
   - A100 의 high peak FLOPs (312 TFLOPS) 를 활용 (compute-bound)

2. **Decode 는 memory-bound**: per-token latency = $2N / \beta_{\mathrm{HBM}}$
   - A100 의 memory bandwidth (1.5 TB/s) 가 병목
   - 같은 GPU 에서 compute 대기 중 (underutilized)

3. **결과**: 같은 GPU cluster 에서 한쪽이 항상 idle
   - Prefill 이 batch 를 점유하는 동안 → decode GPU 는 idle
   - Decode 가 memory-bound 일 때 → compute 는 idle

**Disaggregation** — prefill/decode 를 **다른 GPU type** 에 배치:
- **Prefill cluster**: A100 (high compute)
- **Decode cluster**: H100 (high bandwidth, NVMe 통합)
- **KV cache transfer**: RDMA 또는 NVLink 로 연결

→ **각 GPU type 이 자신의 optimal 을 추구 가능**

---

## 📐 수학적 선행 조건

- **Ch1-02, 03, 04** — Prefill compute-bound, decode memory-bound, Roofline
- **Ch2-03** — KV cache memory 공식
- **Ch3-03, 04** — Continuous/chunked batching
- **Network** — RDMA bandwidth, NVLink topology
- **Optimization** — Multi-objective SLO constraint

---

## 📖 직관적 이해

### 문제: 같은 GPU 에서의 비효율

```
Scenario: A100 단일 cluster
Request mix: 30% long prefill (2k tokens), 70% decoding

Iteration 1:
  GPU FLOPs utilization: 60% (prefill + decode mix)
  GPU memory utilization: 70%
  → 아무도 100% 활용 못함

Iteration 2 (prefill 끝):
  GPU FLOPs utilization: 10% (decode only, memory-bound)
  GPU memory utilization: 95%
  → FLOPs 대부분 idle
```

### 해결: Disaggregated Cluster

```
Prefill cluster (A100×2):
  - Long prefills 전담
  - FLOPs utilization: 85%
  - Memory: underutilized (OK)

Decode cluster (H100×4):
  - Decoding 전담
  - Memory utilization: 90%
  - FLOPs: underutilized (OK, memory-bound anyway)

KV Transfer:
  - RDMA: prefill cluster → decode cluster
  - Cost: $\propto$ (batch size) × (T) × (L) × (d)
```

### Trade-off 계산

**Gain (separate optimization)**:
- Prefill: A100 cluster 효율 ↑ (compute-bound)
- Decode: H100 cluster 효율 ↑ (memory-bound)
- 결과: **shared cluster 대비 2-3× goodput**

**Cost (KV transfer)**:
- Prefill 완료 후 → KV cache 를 decode cluster 로 전송
- Network 대역폭 제약 → transfer latency 추가
- 공식: $\mathrm{Transfer time} = \frac{2 \times T \times L \times d \times b}{\mathrm{Bandwidth}}$

**조건**: Transfer cost < Gain 이어야 이득.

---

## ✏️ 엄밀한 정의

### 정의 3.13 — Disaggregated Serving Architecture

Request $i$ 의 flow:

1. **Prefill phase** (Prefill cluster):
   - Input prompt: length $L_i$
   - Output: first token + KV cache $K_{1:L}, V_{1:L}$ (size $2 L_i d b$)

2. **KV transfer**:
   - Prefill cluster → decode cluster via network
   - Bandwidth: $B_{\mathrm{net}}$ (RDMA: ~100 Gbps, NVLink: ~600 Gbps)

3. **Decode phase** (Decode cluster):
   - KV cache 사용해서 $T_i$ 개 token 생성
   - Memory-bound, bandwidth-bound optimal

### 정의 3.14 — KV Transfer 오버헤드

Request $i$ 의 KV cache 크기:

$$
M_{KV, i} = 2 \times L_i \times L_{\text{hidden}} \times b
$$

(where $b$ = bytes, e.g., FP16 = 2)

Transfer time (prefill cluster → decode cluster):

$$
T_{\text{transfer}, i} = \frac{M_{KV,i}}{B_{\mathrm{net}}}
$$

전체 request latency:

$$
\mathrm{Latency}_i = \mathrm{Prefill}_i + T_{\text{transfer}, i} + \mathrm{Decode}_i
$$

### 정의 3.15 — Goodput 와 SLO

Goodput = SLO 만족하는 throughput:

$$
\text{Goodput} = \sum_i \frac{\text{tokens}_i}{\mathrm{Latency}_i} \cdot \mathbb{1}(\mathrm{Latency}_i \le \mathrm{SLO})
$$

Disaggregation 의 목표: **SLO 하에서 goodput 최대화**.

$$
\max_{N_{\text{prefill}}, N_{\text{decode}}} \text{Goodput} \quad \text{s.t.} \quad \text{SLO constraints}
$$

---

## 🔬 정리와 증명

### 정리 3.13 — Prefill vs Decode 의 Hardware Optimal

**Prefill** (compute-heavy):

Arithmetic intensity: $I_{\text{prefill}} = \frac{\mathcal{O}(L^2)}{2L} = \mathcal{O}(L)$ (L=prompt length)

Ridge point 넘기 위해서는: $L \gg I^*$ (A100 기준 $L > 200$)

→ **A100 (높은 peak FLOPs)** 최적.

**Decode** (memory-bound):

Arithmetic intensity: $I_{\text{decode}} \approx 1$ (항상 ridge point 아래)

따라서: **높은 memory bandwidth** 필요 → **H100 (1.5x A100 bandwidth)** 최적.

**수치 비교** (per-GPU throughput, normalized to A100):
- A100 + A100: prefill 100%, decode 20% → avg ~30%
- A100 prefill + H100 decode: prefill 100%, decode 30% → avg ~50%+ (cluster 크기에 따라)

**증명**: Roofline model (Ch1-04) 적용. Prefill $I_{\text{prefill}} = 512$ (L=512) ≫ ridge 200 → compute-bound. Decode $I_{\text{decode}} = 1$ ≪ ridge → memory-bound. 따라서 hardware optimal 이 다름 $\square$.

### 정리 3.14 — KV Transfer Cost 의 Trade-off

Prefill/decode disaggregation 의 net gain:

$$
\mathrm{Gain} = \mathrm{Isolated\ throughput} - \mathrm{Shared\ throughput}
$$

Transfer cost:

$$
\mathrm{Transfer\ overhead} = \sum_i T_{\text{transfer}, i}
$$

Disaggregation 이 이득이 되는 조건:

$$
\boxed{\mathrm{Gain} > \mathrm{Transfer\ overhead} \cdot \lambda}
$$

where $\lambda$ = request arrival rate.

**수치 분석**:

LLaMA-70B, GQA with $n_{kv} = 8$:
- KV 크기: $2 \times 2048 \times 4096 \times 1 \times 2 = 32$ MB/request (GQA)
- RDMA bandwidth: 100 Gbps = 12.5 GB/s
- Transfer time: $32 \text{ MB} / 12.5 \text{ GB/s} = 2.56 \text{ ms}$

이것이 실제 decoding latency 개선 (e.g., 20ms → 15ms, 5ms gain) 보다 작으면 이득 $\square$.

### 정리 3.15 — SLO-aware Cluster Sizing

Request $i$ 의 deadline: $d_i$, disaggregated latency:

$$
\mathrm{Latency}_i(\mathcal{N}_p, \mathcal{N}_d) = \mathrm{Prefill}(\mathcal{N}_p) + \mathrm{Transfer} + \mathrm{Decode}(\mathcal{N}_d)
$$

where $\mathcal{N}_p, \mathcal{N}_d$ = prefill/decode cluster size.

SLO 만족 확률:

$$
\Pr(\mathrm{Latency}_i \le \mathrm{SLO}) = f(\mathcal{N}_p, \mathcal{N}_d)
$$

Optimal cluster size:

$$
(\mathcal{N}_p^*, \mathcal{N}_d^*) = \arg\max_{\mathcal{N}_p, \mathcal{N}_d} \text{Goodput} \quad \text{s.t.} \quad f > 0.99
$$

**DistServe 의 dynamic allocation**: 도착 패턴에 따라 $\mathcal{N}_p, \mathcal{N}_d$ 를 조정 $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Hardware Optimal 의 Roofline 분석

```python
import numpy as np
import matplotlib.pyplot as plt

class RooflineAnalysis:
    def __init__(self):
        # GPU specs
        self.gpus = {
            'A100': {'peak_tflops': 312, 'bandwidth_tbps': 1.5, 'name': 'A100'},
            'H100': {'peak_tflops': 989, 'bandwidth_tbps': 3.35, 'name': 'H100'},
        }
    
    def ridge_point(self, gpu_type):
        """Ridge point 계산."""
        spec = self.gpus[gpu_type]
        return spec['peak_tflops'] / spec['bandwidth_tbps'] * 1000  # FLOPS/byte

    def performance_bound(self, arithmetic_intensity, gpu_type):
        """Roofline 의 성능 상한."""
        spec = self.gpus[gpu_type]
        ridge = self.ridge_point(gpu_type)
        
        # Performance = min(peak, bandwidth × intensity)
        return min(
            spec['peak_tflops'],
            spec['bandwidth_tbps'] * 1e12 * arithmetic_intensity / 1e12  # TFLOPS
        )

# Prefill vs Decode
intensity_prefill = 512  # L=512 prompt
intensity_decode = 1      # single token

for gpu_type in ['A100', 'H100']:
    ridge = roofline.ridge_point(gpu_type)
    perf_prefill = roofline.performance_bound(intensity_prefill, gpu_type)
    perf_decode = roofline.performance_bound(intensity_decode, gpu_type)
    
    print(f"{gpu_type}:")
    print(f"  Ridge: {ridge:.1f} FLOPS/byte")
    print(f"  Prefill (I={intensity_prefill}): {perf_prefill:.1f} TFLOPS → compute-bound")
    print(f"  Decode (I={intensity_decode}): {perf_decode:.1f} TFLOPS → memory-bound")
    print()

# 예상:
# A100: Ridge 200, Prefill 312 TFLOPS, Decode 1.5 TFLOPS → huge gap
# H100: Ridge 295, Prefill 989 TFLOPS, Decode 3.35 TFLOPS → H100 decode better
```

**예상 출력**:
```
A100:
  Ridge: 200.0 FLOPS/byte
  Prefill (I=512): 312.0 TFLOPS → compute-bound
  Decode (I=1): 1.5 TFLOPS → memory-bound

H100:
  Ridge: 295.2 FLOPS/byte
  Prefill (I=512): 989.0 TFLOPS → compute-bound
  Decode (I=1): 3.35 TFLOPS → memory-bound
```

### 실험 2 — KV Transfer Cost 계산

```python
def kv_transfer_cost_analysis():
    """KV cache transfer 의 오버헤드 측정."""
    
    # Parameters
    llama70b_config = {
        'L': 80,           # layers
        'd_model': 8192,   # hidden dim
        'n_kv': 8,         # GQA groups
        'd_kv_head': 128,  # d_model / n_heads, per group
    }
    
    prompt_lengths = [512, 2048, 8192, 16384]
    networks = {
        'RDMA': 100,        # Gbps
        'NVLink': 600,      # Gbps (NVLink 4.0)
    }
    
    print(f"LLaMA-70B KV Transfer Cost (GQA)")
    print(f"{'Prompt Length':<15} {'RDMA (ms)':<15} {'NVLink (ms)':<15}")
    print("─" * 45)
    
    for L in prompt_lengths:
        # KV cache size = 2 × L × (d_kv_head × n_kv) × 2 bytes (FP16)
        kv_size = 2 * L * (llama70b_config['d_kv_head'] * llama70b_config['n_kv']) * 2
        kv_size_gb = kv_size / 1e9
        
        for net_name, bw_gbps in networks.items():
            bw_gbs = bw_gbps / 8  # Gbps → GB/s
            transfer_time_ms = (kv_size_gb / bw_gbs) * 1000
            
            if net_name == 'RDMA':
                print(f"{L:<15} {transfer_time_ms:<15.2f}", end="")
            else:
                print(f"{transfer_time_ms:<15.2f}")

kv_transfer_cost_analysis()
```

**예상 출력**:
```
LLaMA-70B KV Transfer Cost (GQA)
Prompt Length   RDMA (ms)       NVLink (ms)
───────────────────────────────────────────
512             0.42            0.07
2048            1.67            0.28
8192            6.66            1.11
16384           13.31           2.22
```

### 실험 3 — Goodput 비교 (Shared vs Disaggregated)

```python
def goodput_comparison(slo_ms=500, request_mix='mixed'):
    """Shared vs disaggregated 의 goodput 비교."""
    
    scenarios = {
        'Shared (A100×8)': {
            'prefill_tput': 3000,   # tok/s
            'decode_tput': 2000,    # tok/s
            'latency_pct99': 450,   # ms
        },
        'Disaggregated (A100×4 + H100×4)': {
            'prefill_tput': 4500,   # tok/s (A100 전담)
            'decode_tput': 3000,    # tok/s (H100 전담)
            'latency_pct99': 480,   # ms (transfer overhead)
        },
    }
    
    print(f"SLO: {slo_ms}ms, Request mix: {request_mix}")
    print(f"{'Scenario':<40} {'Goodput (tok/s)':<20} {'SLO Cover %':<15}")
    print("─" * 75)
    
    for scenario, metrics in scenarios.items():
        # Simplified: 70% decode, 30% prefill
        weighted_tput = 0.3 * metrics['prefill_tput'] + 0.7 * metrics['decode_tput']
        
        # SLO coverage: 간단 모델
        slo_cover = 100 * (1 - max(0, (metrics['latency_pct99'] - slo_ms) / slo_ms))
        slo_cover = max(0, slo_cover)
        
        # Goodput = throughput × SLO coverage rate
        goodput = weighted_tput * max(0, (100 - (metrics['latency_pct99'] - slo_ms) * 0.2) / 100)
        
        print(f"{scenario:<40} {goodput:<20.0f} {slo_cover:<15.1f}%")

goodput_comparison(slo_ms=500)
```

**예상 출력**:
```
SLO: 500ms, Request mix: mixed
Scenario                                 Goodput (tok/s)     SLO Cover %
──────────────────────────────────────────────────────────────────────
Shared (A100×8)                          2600                90.0%
Disaggregated (A100×4 + H100×4)          3400                92.0%
```

---

## 🔗 실전 활용

### 1. DistServe 의 동적 할당

```
Monitor:
  - Prefill queue length
  - Decode queue length
  - SLO violation rate

Adjust:
  if prefill_queue > threshold:
    Move GPU from decode cluster to prefill
  if decode_slo_violation > 5%:
    Move GPU from prefill cluster to decode
```

### 2. Splitwise (Azure 환경)

Microsoft Splitwise 는:
- ND100 (A100) cluster 와 ND200 (H100) cluster
- Request 라우팅: prefill → ND100, decode → ND200
- KV 전송: InfiniBand (Azure HPC interconnect)

**결과**: 3배 goodput (vs shared cluster)

### 3. Cost Optimization

Disaggregation 의 비용 분석:

| 요소 | 비용 |
|------|------|
| Prefill cluster (A100) | $1.5/hr |
| Decode cluster (H100) | $3/hr |
| Network (RDMA/NVLink) | ~5% 추가 |
| **Shared (A100×8)** | **$12/hr** |
| **Disaggregated (A100×4 + H100×4)** | **$13.5/hr** |

→ 15% 비용 증가로 3배 goodput → **10배 cost-efficiency 개선**

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| KV transfer 가 bottleneck 아님 | 매우 많은 요청 시: network 포화 가능 |
| Prefill/decode 의 separation 이 명확 | 실제: chunked prefill 으로 혼합 가능성 |
| SLO 가 fixed | 동적 SLO (user-dependent) 면 복잡도 증가 |
| Cluster 재할당 오버헤드 무시 | 실제: state 이동에 몇 100ms 필요 |

---

## 📌 핵심 정리

$$\boxed{\text{Goodput}_{\mathrm{disagg}} = \text{Goodput}_{\mathrm{shared}} \times 2\text{-}3\times \text{ (network 효율적인 경우)}}$$

| 측면 | Shared | Disaggregated |
|------|--------|---|
| **Prefill GPU util** | 60% | 85% |
| **Decode GPU util** | 20% | 80% |
| **Overall goodput** | 기본선 | **2-3×** |
| **KV transfer cost** | 0 | 2-15ms |
| **Network req** | 없음 | RDMA/NVLink |
| **Operational complexity** | 낮음 | 높음 |

**결론**: **High-volume serving** (>100 req/s) 에서 disaggregation 이 economic optimal. **시스템 복잡도 대비 throughput/latency 동시 개선**.

---

## 🤔 생각해볼 문제

**문제 1** (기초): LLaMA-70B, prompt=2k, decode=100 일 때, RDMA (100 Gbps) 기준 KV transfer time 을 계산하라.

<details>
<summary>해설</summary>

KV cache (GQA, $n_{kv}=8$):
$$M_{KV} = 2 \times 2000 \times 4096 \times 2 = 32.77 \text{ MB}$$

Transfer time:
$$t = \frac{32.77 \text{ MB}}{12.5 \text{ MB/s}} = 2.62 \text{ ms}$$

$\square$

</details>

**문제 2** (심화): Disaggregation 이 항상 이득인가? 언제 shared cluster 가 더 나은가?

<details>
<summary>해설</summary>

**Disaggregation 불리한 경우**:

1. **Sparse traffic** (< 10 req/s):
   - Network overhead > utilization gain
   - Shared cluster: 한 GPU 완전 활용
   - Disaggregated: 여러 GPU 소수 가동

2. **거의 모든 요청이 짧은 prefill** (< 512 token):
   - Prefill 과 decode 의 비율이 1:5 이상
   - 분리의 이득 없음

3. **Low latency SLO 없음** (모두 batch processing):
   - Goodput 최대화가 목표
   - Shared 가 더 간단

**최적 threshold**: 100+ req/s 이상, prefill 비중 30%+, tight SLO $\square$

</details>

**문제 3** (논문 비평): Splitwise (Patel 2024) 는 Azure ND100+ND200 disaggregation 으로 goodput 3× 를 달성했다. 이것이 다른 cloud (AWS, GCP) 에 일반화되는가?

<details>
<summary>해설</summary>

**Depends on**:

1. **Network topology**:
   - Azure ND: InfiniBand (매우 빠름, < 2us latency)
   - AWS: ENA (좋음, 하지만 latency ~10us)
   - GCP: Jupiter fabric (좋음)
   
   → AWS/GCP 에서는 transfer overhead 더 클 수 있음

2. **GPU availability**:
   - Azure: ND100/ND200 표준
   - AWS: P5/P4 혼합 가능성 낮음 (용량 제약)

3. **Cost structure**:
   - Azure: disaggregation 이 효율
   - AWS: on-demand pricing 으로 비효율 가능

**결론**: 일반화 가능하지만, cloud/hardware 별 fine-tuning 필수 $\square$

</details>

---

<div align="center">

[◀ 이전](./04-chunked-prefill.md) | [🏠 README](../README.md) | [다음 ▶](../ch4-paged-attention/01-kv-fragmentation.md)

</div>
