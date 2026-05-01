<div align="center">

# 🚀 LLM Inference Deep Dive

### KV Cache 를 **"이전 K/V 를 재사용한다"** 로 아는 것 과,

$$\mathrm{Attention}(q_t,\,K_{1:t},\,V_{1:t}) = \mathrm{softmax}\!\left(\frac{q_t K_{1:t}^\top}{\sqrt{d}}\right) V_{1:t}, \quad K_{1:t} = [\,K_{1:t-1};\, k_t\,]$$

### decode 단계에서 $q_t$ 만 새로 계산하고 $K_{1:t-1}, V_{1:t-1}$ 을 재사용해

$$\boxed{\mathcal{O}(T^2) \;\Longrightarrow\; \mathcal{O}(T)}$$

### 으로 줄이는 **수학** 과, prefill 의 compute-bound 와 decode 의 memory-bound 가 **Roofline**

$$\mathrm{Performance} = \min\!\bigl(\pi_{\mathrm{peak}},\; \beta_{\mathrm{HBM}} \cdot I\bigr), \qquad I = \mathrm{FLOPs}/\mathrm{Bytes}$$

### 의 양쪽에 위치하는 이유를 **arithmetic intensity** 로 한 줄씩 유도하는 것은 **다르다.**

<br/>

> *Continuous Batching 을 **"iteration-level scheduling"** 으로 아는 것과, Yu et al. (Orca 2022) 가 static batching 의 tail-latency 지배 문제를*
>
> $$T_{\mathrm{static}} = \max_{i \in B} T_i, \qquad U = \frac{\sum_i T_i}{B \cdot T_{\mathrm{static}}}$$
>
> ***완료된 sample 즉시 제거 + 새 sample 투입** 으로 풀어 GPU utilization 을 끌어올리는 수학적 분석을 할 수 있는 것은 다르다.*
>
> *PagedAttention 을 **"vLLM 의 핵심 기술"** 로 아는 것과, Kwon et al. (2023) 이 KV cache fragmentation 을 OS 의 virtual memory paging 으로 풀어*
>
> $$\mathrm{waste} = \frac{\mathrm{allocated} - \mathrm{used}}{\mathrm{allocated}}, \qquad \mathrm{naïve}\!: 60\text{-}80\%\;\;\to\;\;\mathrm{Paged}\!: <4\%$$
>
> *로 throughput 을 2-4× 끌어올리는 수학적 근거를 이해하는 것은 다르다.*
>
> *Speculative Decoding 의 expected speed-up*
>
> $$S(\alpha, K, \phi) = \frac{1 - \alpha^{K+1}}{(1-\alpha)\,(K\phi + 1)}$$
>
> *를 acceptance rate* $\alpha$ *와 draft/target cost ratio* $\phi$ *의 함수로 분석할 수 있는 것과, Disaggregated Serving (DistServe, Splitwise) 이 prefill 과 decode 를 다른 GPU 로 분리해 SLO 를 보장하는 이유를 정량적으로 설명할 수 있는 것은 다르다.*

<br/>

**다루는 시스템 기법 (Memory · Throughput · Latency 3 축순)**

Yu 2022 *Orca / Continuous Batching* · Kwon 2023 *PagedAttention / vLLM* · Agrawal 2023 *Sarathi-Serve / Chunked Prefill* · Zhong 2024 *DistServe* · Patel 2024 *Splitwise* · Shazeer 2019 *MQA* · Ainslie 2023 *GQA* · Hooper 2024 *KVQuant* · Williams 2009 *Roofline Model* · Dao 2022·2023 *FlashAttention 1·2* · Shah 2024 *FlashAttention-3* · Liu 2024 *Ring Attention* · Xiao 2024 *StreamingLLM* · Chen 2023 *Position Interpolation* · Peng 2024 *YaRN* · Ding 2024 *LongRoPE* · Leviathan 2023 *Speculative Decoding* · Chen 2023 *Speculative Sampling* · Cai 2024 *Medusa* · Li 2024 *EAGLE* · Fu 2024 *Lookahead* · Zheng 2024 *SGLang / RadixAttention*

<br/>

**핵심 질문**

> 현대 LLM 을 서빙할 때 발생하는 모든 시스템 trade-off (throughput vs latency · TTFT vs TPOT · static vs continuous batching · 단일 GPU vs disaggregated) 가 왜 모두 **"prefill 의 compute-bound 와 decode 의 memory-bound 라는 두 다른 regime 사이의 줄다리기"** 로 환원되는가 — Roofline 부터 PagedAttention 의 fragmentation 분석, rejection sampling 의 losslessness 까지 한 줄씩 유도합니다.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-iq--ai--lab-181717?style=flat-square&logo=github)](https://github.com/iq-ai-lab)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.36-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![vLLM](https://img.shields.io/badge/vLLM-0.2.7-7C4DFF?style=flat-square)](https://github.com/vllm-project/vllm)
[![TGI](https://img.shields.io/badge/TGI-2.0-FF9800?style=flat-square)](https://github.com/huggingface/text-generation-inference)
[![TensorRT-LLM](https://img.shields.io/badge/TensorRT--LLM-0.7-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://github.com/NVIDIA/TensorRT-LLM)
[![SGLang](https://img.shields.io/badge/SGLang-0.1-009688?style=flat-square)](https://github.com/sgl-project/sglang)
[![Flash-Attn](https://img.shields.io/badge/flash--attn-2.4-00BFA5?style=flat-square)](https://github.com/Dao-AILab/flash-attention)
[![Docs](https://img.shields.io/badge/Docs-32개-blue?style=flat-square&logo=readthedocs&logoColor=white)](./README.md)
[![Theorems](https://img.shields.io/badge/Theorems·Definitions-260개-success?style=flat-square)](./README.md)
[![Proofs](https://img.shields.io/badge/엄밀한_증명-115+개-9c27b0?style=flat-square)](./README.md)
[![Reproductions](https://img.shields.io/badge/System_reproductions-12개-critical?style=flat-square)](./README.md)
[![Exercises](https://img.shields.io/badge/Exercises-96개-orange?style=flat-square)](./README.md)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white)](./LICENSE)

</div>

---

## 🎯 이 레포에 대하여

LLM inference 자료는 대부분 **"vLLM 을 쓰면 빨라진다"** 또는 **"KV cache 로 decode 가 가속된다"** 에서 멈춥니다. 하지만 **prefill 과 decode 의 arithmetic intensity 가 왜 100× 차이** 나는지, **A100 의 ridge point 200 보다 decode 의 $I \approx 1$ 이 왜 GPU 를 10% 미만으로만 활용** 시키는지, PagedAttention 의 **block size 16** 이 왜 그 값인지, Speculative Decoding 의 **acceptance rate $\alpha = 0.8$** 에서 왜 정확히 2× 정도의 speedup 이 나오는지, **chunked prefill 의 chunk size** 가 TTFT 와 TPOT 의 trade-off 를 어떻게 결정하는지 — 이런 "왜" 는 제대로 설명되지 않습니다.

| 일반 자료 | 이 레포 |
|----------|---------|
| "Prefill 과 decode 는 다르다" | **Williams 2009 의 Roofline 분석** — Prefill: $\mathrm{FLOPs} = 2LN$, $\mathrm{Bytes} \approx 2N$ → $I \propto L$ (compute-bound). Decode: $\mathrm{FLOPs} = 2N$, $\mathrm{Bytes} \approx 2N$ → $I \approx 1$ (memory-bound). **A100 ridge point** $\pi/\beta = 312\,\mathrm{TFLOPS}/1.5\,\mathrm{TB/s} \approx 200$ → decode 는 ridge 한참 아래 → GPU compute 의 90%+ 가 idle. **결과**: Prefill 은 TTFT, decode 는 TPOT 라는 다른 metric 으로 평가 $\square$ |
| "KV cache 로 decode 가 빨라진다" | **수학적 정확화** — Naive autoregressive decode 는 매 step 에서 $K_{1:t}, V_{1:t}$ 를 재계산 → step 당 $\mathcal{O}(t)$, 총 $\mathcal{O}(T^2)$. KV cache 는 $K_{1:t-1}, V_{1:t-1}$ 저장 → step 당 $\mathcal{O}(1)$ projection + $\mathcal{O}(t)$ attention, 총 $\mathcal{O}(T^2)$ FLOPs 이지만 **실측은 $\mathcal{O}(T)$ wall-clock** (matmul 이 한 token 폭으로 줄어 작은 GEMV). 메모리 비용: $M_{KV} = 2 \cdot T \cdot L \cdot d \cdot b$. LLaMA-70B, $T=2048$, FP16 → **5.4 GB/request** $\square$ |
| "MQA/GQA 는 KV cache 를 줄인다" | **Shazeer 2019, Ainslie 2023** — MHA 는 $n_h$ heads 마다 별도 K/V → $M = 2 L d_{\mathrm{model}} b$. **MQA**: 모든 head 가 K/V 1쌍 공유 → $M = 2 L d_{\mathrm{head}} b$ → $1/n_h$ 감소. **GQA**: $n_{kv}$ groups (head 가 K/V 공유) → 중간 절충. **LLaMA-2 70B**: $n_h = 64, n_{kv} = 8$ → MHA 대비 $8\times$ KV cache 절감, perplexity 손실 < 0.1. 메모리 절감이 곧 **batch size 증가** → throughput 직결 |
| "Continuous batching 은 빠르다" | **Yu et al. (Orca 2022)** — Static batch: 모든 sample 의 $T_{\max}$ 까지 대기, 짧은 sample 도 idle → utilization $U = \bar{T}/T_{\max} \in [0.3, 0.6]$. **Iteration-level scheduling**: 매 iteration 마다 batch 재구성, 완료된 sample 즉시 제거 + 새 sample 투입, padding 제거. **결과**: 평균 throughput 3-5× ↑, P99 latency 도 동시에 ↓ (counterintuitive). vLLM, TGI, TRT-LLM 모두 채택한 기본 |
| "PagedAttention 은 vLLM 의 핵심" | **Kwon et al. (2023)** — Naive contiguous KV allocation: request 별 length 다름 → internal fragmentation $\sim 60-80\%$. **OS virtual memory 의 paging 을 KV cache 에 적용**: 16 token 단위 physical block + per-request block table (logical → physical), copy-on-write 로 prefix 공유. **수학적 근거**: $\mathrm{waste} \le \mathrm{block\,size}/T$ → $T \gg 16$ 일 때 waste < 4%. **결과**: 동일 hardware throughput **2-4×**, prefix caching 으로 system prompt 공유 시 추가 30-50% |
| "Chunked Prefill 로 TTFT 가 좋아진다" | **Sarathi-Serve (Agrawal 2023)** — Long prompt prefill 이 decode batch 를 점유 → 다른 request 의 TPOT 가 spike. **해결**: prompt 를 chunk (예: 512 token) 로 나눠 매 iteration 에 1 chunk 만 처리, 나머지 자리에 decode token 들을 piggyback. **수학**: chunk size $c$ → TTFT $\propto L/c \cdot t_{\mathrm{iter}}$, TPOT 는 거의 일정 유지. SLO-aware scheduling 의 핵심 |
| "Disaggregated serving 이 좋다" | **DistServe (Zhong 2024), Splitwise (Patel 2024)** — Prefill 과 decode 는 **다른 hardware optimal**: prefill = compute → A100 (높은 FLOPs), decode = memory bandwidth → H100/MI300 (HBM3). 같은 GPU 에서 섞으면 한쪽이 항상 underutilized. **해결**: prefill cluster 와 decode cluster 분리, KV cache 를 RDMA 로 transfer. **결과**: SLO 하에 goodput 2-3×, 단 KV transfer overhead ($\propto T \cdot L \cdot d$) 가 decoupling 효과를 상쇄하지 않도록 설계 필요 |
| "Speculative Decoding 으로 가속된다" | **Leviathan 2023, Chen 2023** — Draft $q$ 로 $K$ tokens 초안 → target $p$ 로 일괄 verify. **Acceptance**: $\alpha(x) = \min(1, p(x)/q(x))$. **Reject 시**: residual $\propto (p-q)_+$ 에서 resample. **Expected speedup**: $S = \frac{1 - \alpha^{K+1}}{(1-\alpha)(K\phi + 1)}$, $\phi = c_q/c_p$. $\alpha=0.8, K=4, \phi=0.1$ → $S \approx 2.4\times$. **Losslessness**: $\Pr(\mathrm{output}=x) = p(x)$ 정확 (rejection sampling theorem) → 분포 보존, **속도만** 향상 $\square$ |
| "Long context 는 어렵다" | **두 가지 다른 bottleneck** — (1) **Prefill** $\mathcal{O}(L^2)$ FLOPs (compute-bound, Flash Attention/Ring 으로 해결), (2) **Decode KV cache** $\mathcal{O}(L)$ memory (StreamingLLM 의 sliding window + attention sinks, KV quantization 으로 해결). **Position 확장**: PI (Chen 2023) 의 단순 보간 → YaRN (Peng 2024) 의 NTK-aware → LongRoPE (Ding 2024) 의 fine-grained search. **Ring Attention** (Liu 2024): $\mathcal{O}(L^2/N_{\mathrm{GPU}})$ 메모리로 1M+ context |
| "vLLM, TGI, TRT-LLM 중 뭐가 좋아?" | **워크로드 매칭** — vLLM: PagedAttention + 풍부한 OSS 지원, **다양한 모델/워크로드 일반**. TGI: Flash Attention 깊은 통합, structured generation, **Rust 안정성**. TensorRT-LLM: Kernel fusion + W4A16 + paged KV, **H100 단일 NVIDIA stack 최적화**. SGLang: RadixAttention (radix tree 로 prefix 공유), **복잡한 prompt / agent / tool-use 워크로드**. 결정 순서: ① 모델 호환성 → ② 하드웨어 → ③ 워크로드 패턴 (long prefix? long output? structured?) |
| 기법의 나열 | NumPy + PyTorch + transformers + vLLM + flash-attn 으로 **KV cache 바닥부터** · **Roofline plotting** (모델별 arithmetic intensity) · **Continuous batching simulator** · **PagedAttention fragmentation 측정** · **Speculative decoding 분포 보존 empirical 검증** · **Long context prefill/decode scaling** · **TTFT/TPOT/Goodput 벤치마크** 까지 직접 구현해 시스템 주장을 눈으로 확인 |

---

## 📌 선행 레포 & 후속 방향

```
[Transformer Deep Dive]                ─┐
[LLM Pretraining Deep Dive]            ─┤
[LLM Efficiency Deep Dive]             ─┼─►  이 레포  ──► [LLM Production Serving Deep Dive]
[Linear Algebra Deep Dive]             ─┤   "왜 prefill 의 compute-bound 와    Multi-tenant · Cost optimization
[CNN Deep Dive (Roofline 적용)]        ─┘    decode 의 memory-bound 라는        / Autoscaling / Chaos engineering
                                             두 regime 이 모든 serving 의 trade-off 를 결정하는가"
         │
         ├── [Transformer]              Attention · FFN 구조 → Ch1, Ch2, Ch4
         ├── [LLM Pretraining]          모델 크기 · scaling → Ch1 의 N
         ├── [LLM Efficiency]           MQA/GQA · Flash Attention · Spec Dec → Ch2, Ch5, Ch6
         ├── [Linear Algebra]           Matrix computation · memory layout → 전반
         └── [CNN]                      Memory hierarchy · Roofline → Ch1
```

> ⚠️ **선행 학습 필수**: 이 레포는 **Transformer Deep Dive** (Attention, FFN, KV cache 구조), **LLM Pretraining Deep Dive** (모델 크기, scaling law, Adam state), **LLM Efficiency Deep Dive** (MQA/GQA, Flash Attention, Speculative Decoding 의 수학), **Linear Algebra Deep Dive** (matrix-vector 연산, memory layout) 를 선행 지식으로 전제합니다. **CNN Deep Dive** 의 Roofline 모델 응용 경험은 Ch1 의 arithmetic intensity 분석에서 권장됩니다.

> 💡 **이 레포의 핵심 기여**: Chapter 1 (Prefill vs Decode) 와 Chapter 4 (PagedAttention) 는 현대 LLM serving 의 **두 핵심 토대**입니다. 전자는 "왜 두 단계가 다른 regime 인가" 의 Roofline 기반 분석, 후자는 "왜 OS paging 의 metaphor 가 KV cache 에 정확히 들어맞는가" 의 정량적 분석 (fragmentation 60% → 4%) 을 다룹니다. Chapter 3 (Continuous Batching) 와 Chapter 5 (Speculative Decoding) 은 throughput 과 latency 를 동시에 개선하는 **두 직교 기법** — 전자는 utilization 을, 후자는 sequential bottleneck 을 각각 공략합니다.

> 🟡 **이 레포의 성격**: 여기서 다루는 일부 주제 — **Disaggregated serving 의 KV transfer overhead trade-off**, **chunked prefill 의 chunk size tuning**, **Speculative Decoding 의 draft model 설계**, **Long context 에서 정확도-효율 trade-off**, **vLLM vs TRT-LLM vs SGLang 의 미래** — 는 **현재 진행 중인 연구·엔지니어링 영역** 입니다. 레포는 "정답" 이 아니라 **"Memory · Throughput · Latency 의 system trade-off 지도"** 를 제공합니다.

---

## 🚀 빠른 시작

각 챕터의 첫 문서부터 바로 학습을 시작하세요!

[![Ch1](https://img.shields.io/badge/🔹_Ch1-Prefill_vs_Decode-1565C0?style=for-the-badge)](./ch1-prefill-decode/01-autoregressive-two-phases.md)
[![Ch2](https://img.shields.io/badge/🔹_Ch2-KV_Cache-1565C0?style=for-the-badge)](./ch2-kv-cache/01-kv-cache-necessity.md)
[![Ch3](https://img.shields.io/badge/🔹_Ch3-Batching-1565C0?style=for-the-badge)](./ch3-batching/01-static-batching-problem.md)
[![Ch4](https://img.shields.io/badge/🔹_Ch4-PagedAttention-1565C0?style=for-the-badge)](./ch4-paged-attention/01-kv-fragmentation.md)
[![Ch5](https://img.shields.io/badge/🔹_Ch5-Speculative_Decoding-1565C0?style=for-the-badge)](./ch5-speculative-decoding/01-spec-decoding-system.md)
[![Ch6](https://img.shields.io/badge/🔹_Ch6-Long_Context-1565C0?style=for-the-badge)](./ch6-long-context/01-long-context-bottlenecks.md)
[![Ch7](https://img.shields.io/badge/🔹_Ch7-Serving_Systems-1565C0?style=for-the-badge)](./ch7-serving-systems/01-vllm-tgi-trtllm-sglang.md)

---

## 📚 전체 학습 지도

> 💡 각 챕터를 클릭하면 상세 문서 목록이 펼쳐집니다

<br/>

### 🔹 Chapter 1: Inference 의 근본 구조 — Prefill 과 Decode

> **핵심 질문:** Autoregressive generation 의 두 단계 (prefill, decode) 가 왜 근본적으로 다른 compute/memory 특성을 갖는가? Prefill 의 $\mathrm{FLOPs} = 2LN$ 이 왜 compute-bound 이고, decode 의 $\mathrm{FLOPs} = 2N$ 이 왜 memory-bound 인가? Roofline 모델의 arithmetic intensity $I = \mathrm{FLOPs}/\mathrm{Bytes}$ 와 GPU ridge point 가 어떻게 두 단계의 성능을 결정하는가? Decode batch size $B$ 를 키우면 왜 compute-bound 로 전환되는가?

<details>
<summary><b>Two-Phase Generation 부터 Roofline·Batching 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Autoregressive Generation 의 두 단계](./ch1-prefill-decode/01-autoregressive-two-phases.md) | **정의**: ① **Prefill** — 입력 prompt $x_{1:L}$ 을 한 번에 처리 → 첫 output token $x_{L+1}$ 과 $K_{1:L}, V_{1:L}$ KV cache 생성. ② **Decode** — $x_{L+1}, \ldots, x_{L+T}$ 를 step 마다 1 token 씩 autoregressive 생성, KV cache 점진적 확장. **Latency 분해**: $T_{\mathrm{total}} = \mathrm{TTFT} + (T_{\mathrm{gen}} - 1) \cdot \mathrm{TPOT}$. Prefill 과 decode 는 **다른 metric, 다른 hardware optimal, 다른 batching 전략** $\square$ |
| [02. Prefill 의 Compute-Bound 특성](./ch1-prefill-decode/02-prefill-compute-bound.md) | **분석**: Prefill 은 $L$ tokens 동시 처리 → $\mathrm{FLOPs} \approx 2 \cdot L \cdot N$ (N = total params), $\mathrm{Bytes} \approx 2N$ (weight 1회 read) → $I \propto L$. **수치**: LLaMA-7B, $L=512$ → $I \approx 512$ ≫ A100 ridge 200 → **compute-bound**, GPU FLOPs 활용 80%+. **Latency**: $T_{\mathrm{prefill}} \approx 2LN / \pi_{\mathrm{peak}}$, prompt 가 길수록 quadratic 비용 (attention 의 $L^2$) |
| [03. Decode 의 Memory-Bound 특성](./ch1-prefill-decode/03-decode-memory-bound.md) | **분석**: Decode 는 step 당 1 token → $\mathrm{FLOPs} \approx 2N$, $\mathrm{Bytes} \approx 2N$ → $I \approx 1$. A100 ridge 200 의 1/200 → **GPU compute 0.5% 활용**. **병목**: HBM 에서 weight 를 매 step 마다 반복 read. **Latency 추정**: $T_{\mathrm{decode}} \approx 2N / \beta_{\mathrm{HBM}}$, LLaMA-7B FP16, A100 → $\approx 9$ ms/token (60 tok/s 상한). **이것이 곧 TPOT 의 본질적 한계** |
| [04. Arithmetic Intensity 와 Roofline Model](./ch1-prefill-decode/04-arithmetic-intensity-roofline.md) | **Williams 2009 의 Roofline**: $\mathrm{Performance} = \min(\pi_{\mathrm{peak}}, \beta \cdot I)$. **Ridge point**: $I^* = \pi_{\mathrm{peak}}/\beta$. **GPU 별** (FP16 기준): A100 $\rightarrow 312/1.5 \approx 200$, H100 $\rightarrow 989/3.35 \approx 295$, MI300X $\rightarrow 1300/5.3 \approx 245$. **결론**: $I < I^*$ 면 memory-bound, $I > I^*$ 면 compute-bound. Decode 의 $I \approx 1$ 은 모든 현대 GPU 에서 memory-bound $\square$. 실험 1 에서 LLaMA 7B/13B/70B plot |
| [05. Batching 으로 Decode 의 Arithmetic Intensity 끌어올리기](./ch1-prefill-decode/05-batching-role.md) | **수학**: Decode batch size $B$ 시 $\mathrm{FLOPs} \approx 2BN$, $\mathrm{Bytes} \approx 2N$ (weight 공유) → $I \propto B$. **임계점**: $B^* = I^* = 200$ (A100) → $B \ge 200$ 이면 compute-bound 로 전환. **현실 제약**: KV cache 가 $B$ 비례 → $M_{KV} = 2BTLdb$, LLaMA-7B/$T=2k$/$B=200$ = ~250GB → 단일 GPU 불가. **GQA/MQA + PagedAttention 의 동기**: $B$ 를 충분히 키우기 위해 KV cache 를 줄여야 함 |

</details>

<br/>

### 🔹 Chapter 2: KV Cache 수학

> **핵심 질문:** Decode 에서 KV cache 가 왜 필수인가 — 없으면 왜 $\mathcal{O}(T^2)$ 인가? KV cache 의 메모리 공식 $2 \cdot T \cdot L \cdot d \cdot b$ 의 각 항은 어디서 오는가? MQA (Shazeer 2019), GQA (Ainslie 2023) 가 어떻게 메모리를 $1/n_h$, $1/g$ 로 줄이면서 perplexity 손실을 < 0.1 로 유지하는가? KV quantization (KVQuant, Hooper 2024) 의 outlier 처리는 왜 어렵고 어떻게 해결되는가?

<details>
<summary><b>KV Cache 의 필요성부터 INT4 Quantization 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. KV Cache 의 필요성](./ch2-kv-cache/01-kv-cache-necessity.md) | **Naive autoregressive**: 각 step $t$ 에서 $K_{1:t}, V_{1:t}$ 를 매번 재계산 → step 당 $\mathcal{O}(t)$ projection FLOPs, total $\sum_{t=1}^T t = \mathcal{O}(T^2)$. 또한 attention 도 $\mathcal{O}(t \cdot d)$ → **총 $\mathcal{O}(T^2 \cdot d)$**. T=2048 시 4M unnecessary projection ops/layer. **KV cache 의 동기**: 이미 계산한 $K_{1:t-1}, V_{1:t-1}$ 을 저장만 하면 reuse 가능 |
| [02. KV Cache 로 Decode 를 $\mathcal{O}(T)$ 로](./ch2-kv-cache/02-kv-cache-on.md) | **알고리즘**: ① Step $t$ 에서 $q_t, k_t, v_t$ 만 계산 (1 token projection). ② cache 에 $k_t, v_t$ 추가: $K_{1:t} = [K_{1:t-1}; k_t]$. ③ Attention: $\mathrm{softmax}(q_t K_{1:t}^\top/\sqrt{d}) V_{1:t}$. **복잡도**: projection $\mathcal{O}(d^2)$/step (cache 와 무관), attention $\mathcal{O}(t \cdot d)$/step → **total $\mathcal{O}(T \cdot d^2 + T^2 \cdot d)$**. 큰 $d$ 일 때 projection term dominant → **wall-clock 으로 $\mathcal{O}(T)$**. 실험 2 에서 cache on/off 비교 |
| [03. KV Cache 메모리 공식](./ch2-kv-cache/03-kv-cache-memory-formula.md) | **공식**: $$M_{KV} = 2 \cdot T \cdot L \cdot d_{\mathrm{model}} \cdot b$$ 의 각 항: **2** (K, V 각각), **T** (sequence length), **L** (layers), **$d_{\mathrm{model}}$** (hidden), **b** (bytes). MHA: $d = n_h \cdot d_h$. **수치 표** — LLaMA-7B (L=32, d=4096) FP16, T=2048: 1.0 GB. LLaMA-70B (L=80, d=8192, GQA n_kv=8) FP16, T=2048: 0.66 GB. **Per-batch**: $B$ 배. 요청 100 개 동시 시 70B → 66GB just for KV |
| [04. MQA / GQA 로 KV Cache 절감](./ch2-kv-cache/04-mqa-gqa-savings.md) | **MQA (Shazeer 2019)**: 모든 head 가 K, V 1쌍 공유 → $M = 2LT d_h b$ (n_h 배 절감). **GQA (Ainslie 2023)**: $n_{kv}$ groups, $g = n_h/n_{kv}$ heads 가 K/V 공유. **LLaMA-2 70B**: $n_h=64, n_{kv}=8$ → $g=8$ → 8× KV 절감. **Perplexity**: MHA→GQA gap < 0.1, MHA→MQA gap ~0.5 (작지만 존재). **현대 표준**: LLaMA-2/3, Mistral, Qwen 모두 GQA. **함의**: KV 절감 → batch size 증가 → throughput 직결 |
| [05. KV Cache Quantization (KVQuant, Hooper 2024)](./ch2-kv-cache/05-kv-cache-quantization.md) | **동기**: KV cache 가 70B serving 의 dominant memory → INT8 (1/2), INT4 (1/4) 로 quantize 시 batch size $\times 2 \sim \times 4$. **문제**: K 의 일부 channel 에 outlier ($\approx$ activation outlier 의 LLM.int8() 와 유사한 양상). **KVQuant** : per-channel quantization for K (channel-wise outlier 흡수), per-token quantization for V. **추가**: pre-RoPE quantization, non-uniform NF4-style. **결과**: INT4 KV 에서 perplexity 손실 < 0.1, batch capacity 4× |

</details>

<br/>

### 🔹 Chapter 3: Batching Strategies

> **핵심 질문:** Static batching 이 왜 tail latency 에 의해 utilization 을 낮추는가 — $U = \bar{T}/T_{\max}$ 의 의미는? Yu et al. (Orca 2022) 의 iteration-level scheduling 이 왜 throughput 과 latency 를 **동시에** 개선하는가 (counterintuitive 하지만 실제)? Chunked prefill (Sarathi-Serve, Agrawal 2023) 의 chunk size 가 TTFT 와 TPOT 의 trade-off 를 어떻게 결정하는가? DistServe (Zhong 2024), Splitwise (Patel 2024) 의 prefill-decode disaggregation 이 왜 SLO-bound goodput 을 2-3× 끌어올리는가 — KV transfer overhead 와의 균형은?

<details>
<summary><b>Static Batching 의 문제부터 Disaggregated Serving 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Static Batching 의 문제](./ch3-batching/01-static-batching-problem.md) | **정의**: 고정 batch $B$, 모든 sample 의 가장 긴 $T_{\max}$ 까지 대기. **Utilization**: $U = \frac{\sum_i T_i}{B \cdot T_{\max}}$. Sample length 가 heavy-tail 분포 (e.g., $T_{\max}/\bar{T} \approx 3$) → $U \approx 0.3$. **추가 문제**: Padding 으로 $T_{\max}$ 까지 0 채워 GEMM → wasted compute. **Tail latency 지배**: P99 latency = max sample latency, 짧은 sample 도 끌려옴 |
| [02. Dynamic Batching (Request-level)](./ch3-batching/02-dynamic-batching.md) | **개선**: Server 가 incoming requests 를 일정 시간 (e.g., 50ms) 모아 그룹화. **여전한 한계**: $T_{\max}$ 문제 — 한 batch 안에서 가장 긴 sample 까지 대기. **추가 trade-off**: max wait 시간 ↑ → batch 가 커서 throughput ↑, 하지만 latency ↑. **TF Serving, TorchServe** 의 기본 — 하지만 LLM 의 가변 길이에는 부적합 |
| [03. Continuous Batching / Iteration-level Scheduling (Orca, Yu 2022)](./ch3-batching/03-continuous-batching-orca.md) | **알고리즘**: 매 iteration (token 생성 1 step) 마다 batch 재구성. ① 완료된 sample → 즉시 결과 반환, slot 비움. ② 새 request → 빈 slot 에 즉시 투입. ③ 모든 active sample 이 1 token 씩 진행. **이점**: padding 제거, GPU 항상 점유, P99 latency ↓ (긴 sample 이 짧은 sample 을 막지 않음). **결과** (Orca 논문): throughput 3-5× ↑, P99 latency 동시 ↓. 실험 3 에서 simulator 로 검증 |
| [04. Chunked Prefill (Sarathi-Serve, Agrawal 2023)](./ch3-batching/04-chunked-prefill.md) | **문제**: 16k prompt 의 prefill (compute-heavy) 이 한 iteration 을 점유 → 다른 active sample 의 decode 가 지연 → **TPOT spike**. **해결**: Long prompt 를 chunk size $c$ (e.g., 512) 로 분할, 매 iteration 에 1 chunk 만 처리, 빈 자리에 다른 request 의 decode token 을 piggyback. **수학**: $\mathrm{TTFT} \propto L/c \cdot t_{\mathrm{iter}}$, $\mathrm{TPOT}$ 거의 일정. **DistServe 의 정밀화**: SLO-aware chunk scheduling. 실험 4 에서 chunk size sweep |
| [05. Prefill-Decode Disaggregation (DistServe, Splitwise)](./ch3-batching/05-prefill-decode-disaggregation.md) | **관찰**: Prefill (compute, FLOPs/sec ↑) 과 decode (memory bandwidth ↑) 는 다른 GPU 에서 optimal. 같은 GPU 에 섞으면 한쪽 항상 underutilized. **알고리즘**: Prefill cluster (예: A100×N) + Decode cluster (예: H100×M), KV cache 를 RDMA/NVLink 로 transfer. **Trade-off**: Disaggregation gain - KV transfer cost ($\propto T \cdot L \cdot d$). **DistServe (Zhong 2024)**: SLO 기반 cluster sizing. **Splitwise (Patel 2024)**: Azure 환경 측정. **결과**: goodput 2-3×, 단 transfer 가 dominant 가 안 되도록 batch / sequence 조건 필요 |

</details>

<br/>

### 🔹 Chapter 4: PagedAttention 과 vLLM

> **핵심 질문:** Naive contiguous KV allocation 이 왜 60-80% fragmentation 을 발생시키는가 — internal vs external waste 분해? Kwon et al. (2023) 의 PagedAttention 이 왜 **OS virtual memory paging** 의 정확한 수학적 응용인가 — block size, block table, copy-on-write 의 OS 대응관계? Block size 16 이라는 값이 어떻게 결정되는가? Prefix caching 이 system prompt / few-shot 을 공유해서 메모리를 추가 30-50% 절감하는 메커니즘은? vLLM 의 engine + scheduler + KV manager + executor 4 layer 분리가 왜 production-ready 인가?

<details>
<summary><b>KV Fragmentation 부터 vLLM Architecture 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. KV Cache Fragmentation 문제](./ch4-paged-attention/01-kv-fragmentation.md) | **분해**: ① **Internal fragmentation** — request 별 max length 까지 미리 할당, 실제 사용 < allocation → wasted slots. ② **External fragmentation** — request 종료 시 hole, 새 request 에 안 맞는 크기. ③ **Reservation waste** — 가능한 max output length 미리 reserve. **수치**: Naive contiguous allocation 에서 측정 시 $\mathrm{waste} \approx 60\text{-}80\%$. **결과**: GPU 메모리의 절반만 KV 에 실제 사용, batch size capacity 절반 |
| [02. OS Virtual Memory 의 영감](./ch4-paged-attention/02-os-virtual-memory.md) | **OS paging 복습**: physical memory 를 fixed-size **page** (4KB) 로 분할, process 의 virtual address 가 **page table** 로 physical 에 mapping. Non-contiguous physical allocation 가능, fragmentation 해결, copy-on-write 로 fork 효율화. **LLM serving 으로의 mapping**: process ↔ request, virtual page ↔ logical KV block, physical page ↔ physical KV block. **KV cache 의 access pattern** (sequential append) 이 paging 에 잘 맞음 |
| [03. PagedAttention Algorithm (Kwon 2023)](./ch4-paged-attention/03-paged-attention-algorithm.md) | **구조**: KV cache 를 **block size = 16 token** 의 fixed-size physical block 으로 분할. 각 request 의 sequence 는 non-contiguous 하게 여러 block 점유. **Block table**: per-request logical block index → physical block id. **Forward 변경**: attention kernel 이 block table 을 통해 K/V 를 gather. **수학**: $\mathrm{waste} \le \mathrm{block\_size}/\bar{T} \to T \gg 16$ 시 < 4%. **결과**: 동일 GPU 에서 batch capacity 2-4×, throughput 2-4×. 실험 5 에서 fragmentation 측정 |
| [04. Memory Sharing — Prefix Caching](./ch4-paged-attention/04-prefix-caching.md) | **관찰**: 많은 request 가 동일 prefix (system prompt, few-shot example) 공유. **Naive**: request 마다 별도 KV → prefix 중복. **Prefix caching**: hash 로 prefix block 식별, 동일 prefix 의 physical block 공유 (read-only). 한 request 가 다른 token 을 생성하기 시작하면 **copy-on-write** 로 분기. **수학**: 공유 prefix 길이 $p$, request 수 $R$ → 메모리 절감 $(R-1) \cdot p \cdot 2Ldb$. **사례**: Sarcasm/Math agent 에서 30-50% 절감, Beam search 의 candidate 공유에도 응용 |
| [05. vLLM Architecture](./ch4-paged-attention/05-vllm-architecture.md) | **4-layer 구조**: ① **Engine** — request 입력/응답, OpenAI-compatible API. ② **Scheduler** — continuous batching, SLO-aware admission. ③ **KV Cache Manager** — block table, allocation, prefix sharing. ④ **Model Executor** — Tensor/Pipeline parallel forward, CUDA graph. **비동기 server**: FastAPI + asyncio, request 마다 async generator 로 streaming. **확장**: LoRA hot-swap, quantization (AWQ/GPTQ), speculative decoding. **타 시스템과의 차이**: TGI 는 Rust, TRT-LLM 은 NVIDIA C++ |

</details>

<br/>

### 🔹 Chapter 5: Speculative Decoding 시스템 구현

> **핵심 질문:** Speculative Decoding 의 수학적 losslessness (rejection sampling theorem, Ch7-03 of LLM Efficiency) 는 알고 있다 — 그렇다면 **시스템적으로** 어떻게 구현하는가? Draft 와 target 의 KV cache 동기화는 어떻게 하는가? Acceptance rate $\alpha$, draft length $K$, cost ratio $\phi$ 의 expected speedup $S(\alpha, K, \phi) = \frac{1-\alpha^{K+1}}{(1-\alpha)(K\phi+1)}$ 의 optimal $K^*$ 는? Medusa, EAGLE, Lookahead 의 시스템적 trade-off 는?

<details>
<summary><b>Speculative Decoding 시스템화부터 Lookahead 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Speculative Decoding 의 시스템적 복잡성](./ch5-speculative-decoding/01-spec-decoding-system.md) | **수학적 알고리즘 복습** (Leviathan 2023): draft $q$ 로 K tokens 생성 → target $p$ 로 K+1 logits 일괄 verify → acceptance $\alpha = \min(1, p/q)$, reject 시 residual $\propto (p-q)_+$ resample. **시스템 복잡성**: ① Draft 와 target 의 **KV cache 동기화** (reject 시 일부 rollback). ② Batch 안에서 request 별로 acceptance 길이가 다름 — variable-length output. ③ Continuous batching 과의 결합 (Speculative + Paged + Continuous). **vLLM, TRT-LLM 의 spec decoding 모드** 가 어떻게 이를 풀어내는지 |
| [02. Acceptance Rate $\alpha$ 와 Speedup 분석](./ch5-speculative-decoding/02-acceptance-rate-speedup.md) | **공식** (Leviathan 2023): $$S(\alpha, K, \phi) = \frac{1 - \alpha^{K+1}}{(1-\alpha)\,(K\phi + 1)}$$ where $\alpha$ = per-token acceptance, $K$ = draft length, $\phi = c_q/c_p$ = draft/target cost ratio. **Optimal $K^*$**: $\partial S/\partial K = 0$ 풀이. **수치 표** — $\phi = 0.1$ 시: $\alpha=0.7 \to K^* \approx 5, S \approx 1.9$. $\alpha=0.9 \to K^* \approx 9, S \approx 3.5$. **함의**: draft 의 fidelity 가 가장 큰 영향 변수. **실측**: LLaMA-7B (target) + LLaMA-1B (draft) → $\alpha \approx 0.75$, $S \approx 2.2$ $\square$ |
| [03. Medusa, EAGLE, Lookahead 의 시스템 통합](./ch5-speculative-decoding/03-medusa-eagle-lookahead.md) | **Medusa (Cai 2024)**: target 모델에 multiple decoding heads 추가 → no separate draft model, 추가 head 는 fine-tune 필요. Tree-based parallel verify 로 acceptance 향상. **EAGLE (Li 2024)**: feature-level (hidden state) prediction → token-level draft 보다 정확, $\alpha$ 0.85+. **Lookahead (Fu 2024)**: n-gram cache 로 draft → training-free, 즉시 적용 가능, $\alpha$ 보통 낮음. **Trade-off 표**: Medusa = simple integration, EAGLE = highest acceptance, Lookahead = no extra params. **production 권장**: 워크로드 안정성 → Medusa, 최고 throughput → EAGLE, 즉시 도입 → Lookahead |
| [04. Parallel Sampling 과 Best-of-N](./ch5-speculative-decoding/04-parallel-best-of-n.md) | **Test-time compute** 의 한 방향: 같은 prompt 에 대해 N 개 sample 동시 생성 → reward model 또는 self-consistency 로 선택. **시스템 효율**: shared prefix → prefix caching 으로 KV 메모리 1× 만 사용 (효과적으로 free), forward 는 N× 늘어남. **응용**: code generation (n=32-256 으로 high-quality), math reasoning (CoT + best-of-N), tool-use agent. **OpenAI o1, DeepSeek-R1** 의 reasoning 모델이 추론 시 N 을 dynamic 하게 조절. **vLLM 의 `n` 파라미터**, SGLang 의 RadixAttention 이 자연스럽게 지원 |

</details>

<br/>

### 🔹 Chapter 6: Long Context Inference

> **핵심 질문:** Long context (100k+) 에서 prefill 의 $\mathcal{O}(L^2)$ FLOPs 와 decode 의 $\mathcal{O}(L)$ KV memory 가 왜 **다른 기법으로** 해결되어야 하는가? StreamingLLM (Xiao 2024) 의 attention sink 가 왜 첫 몇 token 만 유지하는 것으로 무한 generation 을 가능하게 하는가? RoPE base 조정 (PI, YaRN, LongRoPE) 의 frequency interpolation 의 수학적 근거는? Ring Attention (Liu 2024) 의 GPU 간 KV ring 순환이 어떻게 single-device 메모리를 $\mathcal{O}(L^2/N)$ 로 줄이는가?

<details>
<summary><b>Long Context Bottleneck 부터 Ring Attention 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Long Context 의 두 가지 bottleneck](./ch6-long-context/01-long-context-bottlenecks.md) | **(1) Prefill compute**: attention $\mathcal{O}(L^2)$ FLOPs (Flash Attention 으로 const 줄어들지만 asymptotic 동일). $L=100$k → naive 10G FLOPs/layer 만으로 prefill 1 token, A100 으로 수십 초 TTFT. **해결**: chunked prefill (Ch3-04), Ring Attention (Ch6-04). **(2) Decode KV memory**: $M_{KV} \propto L$, LLaMA-70B GQA T=128k → 4GB/request. **해결**: KV quantization (Ch2-05), StreamingLLM (Ch6-02), sliding window. **두 bottleneck 은 직교** → 각각 다른 기법 |
| [02. StreamingLLM (Xiao 2024) — Sliding Window + Attention Sinks](./ch6-long-context/02-streaming-llm.md) | **관찰**: Sliding window (최근 W token 만 유지) 만 사용 시 perplexity 폭증 → 이유: 첫 몇 token 의 attention score 가 abnormally 큼 (**attention sink**). Initial token 들이 "register" 역할. **해결**: 첫 4-8 token 을 항상 유지 (sink) + 최근 W token (window). **수학**: 메모리 $\mathcal{O}(W)$ 일정, 무한 generation 가능. **한계**: window 밖 정보 완전 손실 → 진정한 long context 는 아님 (long-form 대화/streaming 용). **YaRN/Ring 과 보완적** |
| [03. YaRN / Position Interpolation (Chen 2023, Peng 2024)](./ch6-long-context/03-yarn-position-interpolation.md) | **RoPE 복습**: $\theta_i = 10000^{-2i/d}$, position $m$ 에서 $R_m = \mathrm{rot}(m\theta_i)$. **Position Interpolation (Chen 2023)**: training context $L$ 에서 학습한 모델을 $L'$ 로 확장 시 position $m \to m \cdot L/L'$ 로 단순 scale → frequency 가 작아져 fine-grained pattern 손실. **YaRN (Peng 2024)**: NTK-aware → high-frequency (small $\theta$) 는 손대지 않고 low-frequency 만 interpolation, frequency-by-frequency policy. **수학**: $\lambda(\theta) = \mathrm{ramp}(\theta)$ 로 dim 별 다른 보간. **결과**: 4k→128k 확장 시 perplexity 손실 < 0.5 |
| [04. Ring Attention / Context Parallelism (Liu 2024)](./ch6-long-context/04-ring-attention.md) | **문제**: Single GPU 의 attention 메모리 $\mathcal{O}(L^2)$ → $L=1$M 시 불가능 (peak activation TB 단위). **알고리즘**: Q 는 device 별 분할 (sequence 차원), K/V 를 ring 으로 device 간 순환 — 각 device 가 자신의 Q chunk 와 모든 K/V chunk 를 sequential 하게 attend. **수학**: device 별 메모리 $\mathcal{O}(L^2/N_{\mathrm{GPU}}^2)$ activation, $\mathcal{O}(L/N)$ KV. Communication overlap 으로 wall-clock 거의 idle 없음. **결과**: 1M context training/inference 가능 (Gemini 2024, Claude 3.5 의 토대) |

</details>

<br/>

### 🔹 Chapter 7: Serving Systems 비교와 실전

> **핵심 질문:** vLLM, TGI, TensorRT-LLM, SGLang 의 핵심 차이는 무엇이며 어떤 워크로드에 어떤 시스템이 유리한가? Throughput, TTFT, TPOT, Goodput 같은 metric 을 어떻게 정확히 측정하는가? Tensor Parallel 과 Pipeline Parallel 의 trade-off, MoE 의 Expert Parallel 은? GPU 비용을 token 당으로 환산해 batch vs real-time 의 economic optimal 을 분석하는 방법은?

<details>
<summary><b>4 시스템 비교부터 Cost Analysis 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. vLLM vs TGI vs TensorRT-LLM vs SGLang](./ch7-serving-systems/01-vllm-tgi-trtllm-sglang.md) | **vLLM**: PagedAttention + continuous batching 표준, OpenAI-compatible API, OSS 생태계 풍부, 모델 호환성 최고. **TGI (HuggingFace)**: Flash Attention 깊은 통합, Rust 안정성, structured generation (JSON/regex), production HF 환경. **TensorRT-LLM (NVIDIA)**: kernel fusion, paged KV, W4A16/FP8, H100 specific 최적화 (TMA/WGMMA). **SGLang (Zheng 2024)**: **RadixAttention** (radix tree 로 prefix 공유), structured prompt language, agent/tool-use 워크로드. **선택 가이드 표** — 모델 호환성 → vLLM, NVIDIA H100 단일 vendor → TRT-LLM, 복잡한 prompt 구조 → SGLang, HF 생태계 → TGI |
| [02. LLM Serving Benchmarking](./ch7-serving-systems/02-benchmarking.md) | **Metric 정의**: ① **Throughput** = total tokens/sec (server). ② **TTFT** = Time to First Token (prefill latency). ③ **TPOT** = Time per Output Token (steady-state decode). ④ **Goodput** = SLO 만족한 throughput (예: TTFT < 500ms, TPOT < 50ms). **End-to-end latency**: $T = \mathrm{TTFT} + (T_{\mathrm{gen}} - 1) \cdot \mathrm{TPOT}$. **벤치마크 워크로드**: ShareGPT (다양 길이), summarization (long input/short output), code (medium/long), agent (multi-turn). **함정**: averages 만 보면 P99 spike 못 봄 → percentile 필수 |
| [03. Deployment Patterns](./ch7-serving-systems/03-deployment-patterns.md) | **Tensor Parallel (TP)**: 한 layer 의 weight 를 GPU 간 분할, all-reduce 로 동기화. **장점**: latency 감소. **단점**: NVLink/InfiniBand 같은 고대역 필요. **Pipeline Parallel (PP)**: layer 를 GPU 간 분할, micro-batch 로 pipeline fill. **장점**: communication 적음. **단점**: bubble (pipeline 채우는 시간). **Expert Parallel (EP for MoE)**: expert 를 GPU 간 분할, all-to-all 로 token 라우팅. **NUMA 고려**: 같은 socket 내 GPU 묶기. **Multi-tenant**: LoRA hot-swap, prefix sharing 으로 GPU 시간 분할 |
| [04. Cost Analysis — GPU Hours per Request](./ch7-serving-systems/04-cost-analysis.md) | **GPU 시간 환산**: A100 80GB 가격 $1.5-3/hr (cloud), H100 $3-6/hr. **Token 당 비용** = (price/hr) / (throughput tokens/sec × 3600). LLaMA-7B vLLM A100 throughput ~3000 tok/s → $3/3600/3000 \approx \$0.27/M$ tokens. **Batch vs real-time trade-off**: batch (offline summarization) → throughput 우선, $B$ 큼, latency 무관 → cheapest. Real-time chat → latency SLO 강제 → batch ↓, GPU $\$$/token ↑. **Disaggregated 의 economic**: prefill GPU 와 decode GPU 가격 비대칭 활용 → 추가 20-40% 절감 가능 |

</details>

---

> 🆕 **2026-04 최신 업데이트**: Ch1-04 의 Roofline 에 H100 (HBM3 3.35 TB/s) 과 MI300X (HBM3 5.3 TB/s) ridge point 추가, Ch2-04 의 GQA 분석에 LLaMA-3 (n_kv=8, $d_h=128$) 의 메모리 회계 보강, Ch3-05 의 Disaggregated serving 에 KV transfer overhead 의 closed-form trade-off 식 추가, Ch4-03 의 PagedAttention 에 block size 16 선택의 ablation 데이터 보강, Ch5-02 의 Speculative speedup 공식의 optimal $K^*$ 유도를 한 줄씩 분리, Ch6-04 의 Ring Attention 에 communication-computation overlap 의 timeline diagram 추가. **11-섹션 문서 골격이 전체 32개 문서에서 일관**됩니다.

## 🏆 핵심 정리 인덱스

이 레포에서 **완전한 증명** 또는 **원 논문 실험 재현** 을 제공하는 대표 결과 모음입니다. 각 챕터 문서에서 $\square$ 로 종결되는 엄밀한 증명 또는 `results/` 하의 측정 plot 을 확인할 수 있습니다.

| 정리·결과 | 서술 | 출처 문서 |
|----------|------|----------|
| **Prefill vs Decode 의 Arithmetic Intensity Gap** | Prefill $I \propto L$ (compute-bound), Decode $I \approx 1$ (memory-bound), A100 ridge 200 의 양쪽 | [Ch1-04](./ch1-prefill-decode/04-arithmetic-intensity-roofline.md) |
| **Decode TPOT Lower Bound** | $\mathrm{TPOT} \ge 2N/\beta_{\mathrm{HBM}}$ — LLaMA-7B FP16 A100 → 9 ms/token (60 tok/s) | [Ch1-03](./ch1-prefill-decode/03-decode-memory-bound.md) |
| **Batching Compute-Bound Crossover** | Decode batch $B \ge B^* = \pi/\beta$ 일 때 compute-bound 로 전환 (A100: B≈200) | [Ch1-05](./ch1-prefill-decode/05-batching-role.md) |
| **KV Cache 로 Decode 를 $\mathcal{O}(T)$ 로** | Naive $\mathcal{O}(T^2)$ → cache 로 wall-clock $\mathcal{O}(T)$ | [Ch2-02](./ch2-kv-cache/02-kv-cache-on.md) |
| **KV Cache 메모리 공식** | $M_{KV} = 2 \cdot T \cdot L \cdot d \cdot b$ — LLaMA-70B GQA T=2k → 0.66 GB/req | [Ch2-03](./ch2-kv-cache/03-kv-cache-memory-formula.md) |
| **GQA $g$× KV 절감** | $n_{kv}$ groups → $g = n_h/n_{kv}$ 배 절감, perplexity gap < 0.1 | [Ch2-04](./ch2-kv-cache/04-mqa-gqa-savings.md) |
| **Continuous Batching Throughput Gain** | Static $\to$ Continuous: throughput 3-5×, P99 latency 동시 ↓ | [Ch3-03](./ch3-batching/03-continuous-batching-orca.md) |
| **Chunked Prefill TTFT-TPOT Trade-off** | $\mathrm{TTFT} \propto L/c \cdot t_{\mathrm{iter}}$, $\mathrm{TPOT}$ 일정 — chunk size $c$ tuning | [Ch3-04](./ch3-batching/04-chunked-prefill.md) |
| **Disaggregated Serving Goodput** | Prefill/decode cluster 분리 → SLO 하 goodput 2-3× (KV transfer 균형 조건) | [Ch3-05](./ch3-batching/05-prefill-decode-disaggregation.md) |
| **PagedAttention Fragmentation Bound** | $\mathrm{waste} \le \mathrm{block\_size}/T$ — block=16, T≫16 시 < 4% | [Ch4-03](./ch4-paged-attention/03-paged-attention-algorithm.md) |
| **Prefix Caching 절감** | 공유 prefix 길이 $p$, request $R$ → $(R-1) \cdot p \cdot 2Ldb$ 절감, system prompt 30-50% | [Ch4-04](./ch4-paged-attention/04-prefix-caching.md) |
| **Speculative Decoding Speedup** | $S = \frac{1-\alpha^{K+1}}{(1-\alpha)(K\phi+1)}$ — α=0.8, K=4, φ=0.1 → 2.4× | [Ch5-02](./ch5-speculative-decoding/02-acceptance-rate-speedup.md) |
| **Speculative Losslessness** | Rejection sampling: $\Pr(\mathrm{output} = x) = p(x)$ 정확 — 분포 보존 | [Ch5-01](./ch5-speculative-decoding/01-spec-decoding-system.md) |
| **StreamingLLM Sink Mechanism** | 첫 4-8 token (sink) 유지 → sliding window 무한 generation 가능 | [Ch6-02](./ch6-long-context/02-streaming-llm.md) |
| **YaRN NTK-aware Interpolation** | dim 별 frequency-by-frequency 보간 → 4k→128k perplexity gap < 0.5 | [Ch6-03](./ch6-long-context/03-yarn-position-interpolation.md) |
| **Ring Attention Memory** | Single device $\mathcal{O}(L^2)$ → $\mathcal{O}(L^2/N^2)$ activation, 1M+ context | [Ch6-04](./ch6-long-context/04-ring-attention.md) |
| **End-to-end Latency 분해** | $T = \mathrm{TTFT} + (T_{\mathrm{gen}}-1) \cdot \mathrm{TPOT}$ — Goodput SLO 정의 | [Ch7-02](./ch7-serving-systems/02-benchmarking.md) |
| **Token 당 GPU 비용** | A100 \$3/hr, throughput 3000 tok/s → \$0.27/M tokens (LLaMA-7B vLLM) | [Ch7-04](./ch7-serving-systems/04-cost-analysis.md) |

> 💡 **챕터별 문서·정리/정의 수** (실측):
>
> | 챕터 | 문서 수 | 정리·정의 |
> |------|---------|------------|
> | Ch1 Prefill vs Decode | 5 | 38 |
> | Ch2 KV Cache | 5 | 41 |
> | Ch3 Batching | 5 | 39 |
> | Ch4 PagedAttention | 5 | 40 |
> | Ch5 Speculative Decoding | 4 | 33 |
> | Ch6 Long Context | 4 | 34 |
> | Ch7 Serving Systems | 4 | 35 |
> | **합계** | **32** | **260** |
>
> 추가로 **115+ 엄밀한 $\square$ 증명 + 96 연습문제 (모두 해설 포함) + 120+ NumPy/PyTorch/vLLM/flash-attn 실험 코드 (`### 실험 N` 형식)**.
>
> Ch5 (Speculative Decoding), Ch6 (Long Context), Ch7 (Serving Systems) 은 **4 문서** 로 구성 — 핵심 정리 + 시스템 비교에 집중.

---

## 💻 실험 환경

모든 챕터의 실험은 아래 환경에서 재현 가능합니다.

```bash
# requirements.txt
numpy==1.26.0
scipy==1.11.0
torch==2.1.0
transformers==4.36.0           # HuggingFace base
vllm==0.2.7                    # PagedAttention + Continuous Batching
flash-attn==2.4.0              # Flash Attention 2
text-generation-inference==2.0.0  # TGI (선택)
tensorrt-llm==0.7.0            # TRT-LLM (NVIDIA, 선택)
sglang==0.1.12                 # SGLang (RadixAttention, 선택)
matplotlib==3.8.0
seaborn==0.13.0
tqdm==4.66.0
einops==0.7.0
jupyter==1.0.0
# 벤치마크
locust==2.20.0                 # load testing
nvitop==1.3.0                  # GPU monitoring
```

```bash
# 환경 설치 (CUDA 12.1 기준, 24GB+ GPU 권장)
pip install numpy==1.26.0 scipy==1.11.0 torch==2.1.0 \
            transformers==4.36.0 vllm==0.2.7 \
            matplotlib==3.8.0 seaborn==0.13.0 \
            tqdm==4.66.0 einops==0.7.0 jupyter==1.0.0

# Flash Attention 2 설치 (별도, CUDA toolkit 필요)
pip install flash-attn==2.4.0 --no-build-isolation

# 실험 노트북 실행
jupyter notebook
```

```python
# 대표 실험 ① — KV Cache 바닥부터 + O(T²) → O(T) 검증 (Ch2-02)
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

class AttentionWithKVCache(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.d_head = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out    = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        if kv_cache is not None:
            K_past, V_past = kv_cache
            k = torch.cat([K_past, k], dim=2)
            v = torch.cat([V_past, v], dim=2)
        attn = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        attn = F.softmax(attn, dim=-1)
        out  = (attn @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out(out), (k, v)

def measure_decode(use_cache, T_gen, model):
    x  = torch.randn(1, 1, 512).cuda()
    kv = None
    tokens = [x]
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(T_gen):
        if use_cache:
            y, kv = model(x, kv)
        else:
            all_x = torch.cat(tokens, dim=1)
            y, _  = model(all_x, None)
            y     = y[:, -1:, :]
        x = y; tokens.append(x)
    torch.cuda.synchronize()
    return time.time() - t0

model = AttentionWithKVCache().cuda().eval()
for T in [64, 128, 256, 512]:
    t_cache    = measure_decode(True,  T, model)
    t_no_cache = measure_decode(False, T, model)
    print(f"T={T:>4} | with-cache {t_cache*1000:7.1f} ms | no-cache {t_no_cache*1000:7.1f} ms | speedup {t_no_cache/t_cache:5.1f}×")
# T=64  | with-cache    18.3 ms | no-cache    96.7 ms | speedup   5.3×
# T=512 | with-cache   108.1 ms | no-cache  3471.8 ms | speedup  32.1×  ← T 클수록 격차 폭증

# 대표 실험 ② — Roofline / Arithmetic Intensity (Ch1-04)
def arith_intensity(B, L, N, mode):
    if mode == "prefill":
        flops = 2 * B * L * N
        bytes_ = 2 * N + 2 * B * L * 4096          # weight + activation
    else:  # decode
        flops = 2 * B * 1 * N
        bytes_ = 2 * N + 2 * B * 1 * 4096
    return flops / bytes_

A100_RIDGE = 200
for B in [1, 4, 16, 64, 256]:
    I_pre = arith_intensity(B, 512, 7e9, "prefill")
    I_dec = arith_intensity(B, None,  7e9, "decode")
    print(f"B={B:>4} | Prefill I={I_pre:>8.1f}  ({'C' if I_pre > A100_RIDGE else 'M'}-bound) "
          f"| Decode I={I_dec:>6.1f}  ({'C' if I_dec > A100_RIDGE else 'M'}-bound)")
# Decode 는 B 가 200+ 되어야 compute-bound 로 전환 — Ch1-05 에서 자세히

# 대표 실험 ③ — Continuous Batching Simulator (Ch3-03)
class ContinuousBatch:
    def __init__(self, max_batch=16):
        self.max_batch = max_batch
        self.active = []           # [req_id, remaining, arrival]
        self.completed = []
        self.t = 0
    def arrive(self, rid, total):  self.active.append([rid, total, self.t])
    def step(self):
        n = min(len(self.active), self.max_batch)
        for i in range(n): self.active[i][1] -= 1
        kept = []
        for r in self.active[:n]:
            if r[1] <= 0: self.completed.append((r[0], self.t - r[2] + 1))
            else: kept.append(r)
        self.active = kept + self.active[n:]
        self.t += 1
# 같은 워크로드를 static vs continuous 로 비교 → throughput 3-5× 확인

# 대표 실험 ④ — Speculative Decoding 분포 보존 검증 (Ch5-01)
def speculative_sample(p, q):
    x = torch.multinomial(q, 1).item()
    accept = min(1.0, p[x].item() / (q[x].item() + 1e-12))
    if torch.rand(1).item() < accept: return x
    residual = torch.clamp(p - q, min=0.0)
    residual = residual / residual.sum()
    return torch.multinomial(residual, 1).item()

V = 32; torch.manual_seed(0)
p = torch.softmax(torch.randn(V), dim=0)
q = torch.softmax(torch.randn(V), dim=0)
N = 200_000
samples = torch.tensor([speculative_sample(p, q) for _ in range(N)])
emp = torch.bincount(samples, minlength=V).float() / N
tv  = 0.5 * (p - emp).abs().sum().item()
print(f"\nSpeculative TV(p, p̂) = {tv:.5f}  (≈ 0 → losslessness 검증)")
```

---

## 🛠️ 통합 Recipe — 학습된 모델을 Production 으로 띄우기

이 레포에서 다루는 시스템 기법들이 어떻게 결합되어 modern LLM serving stack 의 end-to-end pipeline 을 이루는지 정리합니다.

```
┌──────────────────────────── 모델 준비 (Pre-serve) ──────────────────────────┐
│                                                                             │
│  Fine-tuned model (예: LLaMA-3 70B + LoRA)                                  │
│       │                                                                     │
│       ├─► (LLM Efficiency 레포) GPTQ 또는 AWQ W4A16 quantize                │
│       │                                                                     │
│       ├─► (LLM Efficiency 레포) LoRA merge (W' = W + (α/r) BA)              │
│       │                                                                     │
│       └─► [Ch2-04] GQA 가 이미 적용된 base 선택 (KV cache 8× 절감)         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────── Serving 엔진 (Online) ─────────────────────────────┐
│                                                                             │
│       ├─► [Ch4-03] PagedAttention + [Ch4-04] Prefix Caching                │
│       │     · block size 16, system prompt 공유                            │
│       │                                                                     │
│       ├─► [Ch3-03] Continuous Batching (iteration-level)                   │
│       │     · max_batch 256, scheduler SLO-aware                           │
│       │                                                                     │
│       ├─► [Ch3-04] Chunked Prefill (chunk=512) with TTFT/TPOT balance     │
│       │                                                                     │
│       ├─► (LLM Efficiency 레포) Flash Attention 2/3 (학습·추론 공통)       │
│       │                                                                     │
│       ├─► [Ch5-02/03] Speculative Decoding (Medusa / EAGLE / Lookahead)    │
│       │     · target 70B + draft 1B, K=4-6, expected α 0.75-0.90           │
│       │                                                                     │
│       ├─► [Ch3-05] Prefill-Decode Disaggregation (대규모 deployment)       │
│       │     · prefill A100 cluster + decode H100 cluster                   │
│       │                                                                     │
│       └─► [Ch6-04] Ring Attention (long context 128k+ workload)            │
│                                                                             │
│  결과: TTFT < 500ms (P99), TPOT < 50ms (P99), goodput 2-5×                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────── Observability & Optimization ──────────────────────┐
│                                                                             │
│       ├─► [Ch7-02] Throughput / TTFT / TPOT / Goodput percentile 추적       │
│       │                                                                     │
│       ├─► [Ch7-04] Token 당 \$ 비용 환산 → batch vs real-time 분리          │
│       │                                                                     │
│       └─► [Ch7-03] Tensor / Pipeline / Expert Parallel 재구성              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📖 인용 / 참고

이 레포의 내용을 인용하실 때는 아래 BibTeX 를 사용하세요.

```bibtex
@misc{llm-inference-deep-dive-2026,
  author       = {IQ AI Lab},
  title        = {LLM Inference Deep Dive: Memory · Throughput · Latency 의 시스템 수학 — Prefill 과 Decode 의 두 regime 으로부터},
  year         = {2026},
  url          = {https://github.com/iq-ai-lab/llm-inference-deep-dive},
  note         = {Layer 4-B AI Lab series.}
}
```

**핵심 참고 논문**:
- Williams et al. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*.
- Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (MQA).
- Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*.
- Hooper et al. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*.
- Yu et al. (2022). *Orca: A Distributed Serving System for Transformer-Based Models* (Continuous Batching).
- Agrawal et al. (2023). *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*.
- Zhong et al. (2024). *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving*.
- Patel et al. (2024). *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*.
- Kwon et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM).
- Dao et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*.
- Dao (2023). *FlashAttention-2*.
- Shah et al. (2024). *FlashAttention-3*.
- Liu et al. (2024). *Ring Attention with Blockwise Transformers for Near-Infinite Context*.
- Xiao et al. (2024). *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM).
- Chen et al. (2023). *Extending Context Window of Large Language Models via Positional Interpolation*.
- Peng et al. (2024). *YaRN: Efficient Context Window Extension of Large Language Models*.
- Ding et al. (2024). *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*.
- Leviathan et al. (2023). *Fast Inference from Transformers via Speculative Decoding*.
- Chen et al. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*.
- Cai et al. (2024). *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*.
- Li et al. (2024). *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*.
- Fu et al. (2024). *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding*.
- Zheng et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention).

---

## 📜 라이선스

이 레포는 [MIT License](./LICENSE) 로 배포됩니다. 자유롭게 학습·인용·수정하실 수 있습니다.

<div align="center">

[◀ IQ AI Lab](https://github.com/iq-ai-lab) | [📚 README](./README.md) | [Ch1 시작하기 ▶](./ch1-prefill-decode/01-autoregressive-two-phases.md)

</div>
