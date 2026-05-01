# 05. Batching 으로 Decode 의 Arithmetic Intensity 끌어올리기

## 🎯 핵심 질문

- Decode 에서 batch size $B$ 를 키우면, arithmetic intensity 가 어떻게 변하는가 — FLOPs 와 Bytes 의 각각 변화는?
- Arithmetic intensity $I = B$ 가 되어 ridge point $I^*$ 를 지나면, decode 의 compute 활용이 무조건 향상되는가?
- 임계점 $B^* = I^*$ (A100: ~200) 을 넘으려면 메모리는 얼마나 필요한가 — LLaMA-7B, $T=2k$ 기준?
- KV cache 메모리 제약이 왜 큰 batch 를 불가능하게 하는가?
- GQA, MQA, PagedAttention, quantization 은 왜 batch size 제약을 완화하는가 — 수학적으로 정량화하라.

---

## 🔍 왜 이 시스템 기법이 실전 서빙에 필수인가

Decode 는 memory-bound 이므로, prefill 처럼 latency 를 절대값으로 줄이기 어렵습니다. 대신 **batch size 로 arithmetic intensity 를 높여서 peak compute 에 가까워지게 하는 것** 이 핵심 최적화입니다.

하지만 batch size 증가는 **KV cache 메모리 폭발** 을 야기합니다:
$$M_{KV} = 2 \times B \times T \times L \times d$$

이는 (1) GQA/MQA 로 $d$ 를 줄이고, (2) quantization 으로 bytes-per-value 를 줄이고, (3) PagedAttention 으로 fragmentation 을 제거하는 이유를 설명합니다.

**결론**: Ch2 (KV Cache), Ch4 (PagedAttention), Ch5 (Speculative Decoding) 의 전 범위는 모두 이 문서의 **"batch size 를 최대한 늘려야 한다"** 라는 요구에서 비롯됩니다.

---

## 📐 수학적 선행 조건

- [03. Decode 의 Memory-Bound 특성](./03-decode-memory-bound.md) — Decode FLOPs/Bytes, I ≈ 1
- [04. Arithmetic Intensity 와 Roofline Model](./04-arithmetic-intensity-roofline.md) — Ridge point, compute vs memory-bound
- **LLM Pretraining Deep Dive** — 모델 크기, KV cache 메모리 공식

---

## 📖 직관적 이해

### Batch Size 의 효과

**Without batching** (1 sample):
- FLOPs (per token): $2N$ (weight matmul)
- Bytes (per token): $2N$ (weight read)
- $I = 1$ → memory-bound

**With batching** ($B$ samples, 각각 1 token):
- FLOPs (total): $2BN$ (각 sample 의 forward 합산)
- Bytes (total): $2N$ (weight **공유**, 1회만 read)
- $I = B$ → **batch size 에 비례**

### 핵심 아이디어

이미지 처리에서 배치가 throughput 을 올리는 것처럼, LLM decode 도:
- 같은 weight 를 여러 sample 에 재사용 → 같은 메모리 I/O 로 FLOPs 증가
- 따라서 arithmetic intensity $I$ 증가 → Roofline 에서 더 오른쪽으로

### 그림: Batch Size 의 Roofline 효과

```
Performance (TFLOPS/s)
│
│ 312 ┌──────────────────── Peak compute
│     │╱╱ ridge point I*=200
│    ╱╱╱
│   ╱╱╱
│  ╱╱╱  Decode:
│ ╱╱╱   B=1:   I=1   → 1.5 TFLOPS (0.5%)
│╱╱╱    B=50:  I=50  → 75 TFLOPS
├────╱─────────────────── ← B=200: I=200 → 300 TFLOPS (96%)
│   ╱    B=400: I=400 → 312 TFLOPS (peak) ✓ compute-bound!
│  ╱
│ ╱ Memory-bound region │ Compute-bound region
└─┴────────────────────────────
  0      50    200  400       Arithmetic Intensity
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Decode Batch Size 와 Arithmetic Intensity

$B$ samples 의 동시 decode, 각 1 token:

**FLOPs**:
- 각 sample 마다 forward pass: $2N$ FLOPs
- 총: $2BN$ FLOPs

**Bytes**:
- Model weights: $2N$ bytes (모든 samples 에서 공유, **1회만 read**)
- KV cache: $B \times 2 \times t \times L \times d$ bytes (sample 마다 다름, 하지만 **critical path 는 weights**)

**Arithmetic intensity**:
$$I_{\mathrm{decode}}^{(B)} = \frac{2BN}{2N} = B$$

### 정의 5.2 — KV Cache Memory Requirement

Prompt length $L$ (so far), context length $T$ (max), batch size $B$, model configuration $(L_{\mathrm{layers}}, d_{\mathrm{model}}, d_{\mathrm{head}})$:

**MHA (Multi-Head Attention)**:
$$M_{KV}^{\mathrm{MHA}} = B \times T \times L_{\mathrm{layers}} \times d_{\mathrm{model}} \times 2 \text{ bytes (K, V)}$$

**GQA (Group Query Attention)** with $n_{kv}$ groups:
$$M_{KV}^{\mathrm{GQA}} = B \times T \times L_{\mathrm{layers}} \times d_{\mathrm{head}} \times n_{kv} \times 2$$

**MQA (Multi-Query Attention)**:
$$M_{KV}^{\mathrm{MQA}} = B \times T \times L_{\mathrm{layers}} \times d_{\mathrm{head}} \times 2$$

### 정의 5.3 — Compute-Bound Crossover Point

Decode 가 compute-bound 로 전환되려면 $I \ge I^*$:
$$B^* = I^* = \frac{\pi_{\mathrm{peak}}}{\beta_{\mathrm{HBM}}}$$

A100 FP16: $B^* \approx 208$.

---

## 🔬 정리와 증명/분석

### 정리 5.1 — Batch Size 로 Ridge 도달 불가능 (메모리 제약)

**조건**: $B^* = 200$, 최소한 $B^*$ 만큼 batch size 필요.

**LLaMA-7B, $T=2048, L=80$ (GQA 기준)**:
$$M_{KV}^{\mathrm{GQA}} = B \times 2048 \times 80 \times 128 \times 8 \times 2 \text{ bytes} = 4.295 \times 10^8 \times B \text{ bytes}$$

B=200 일 때:
$$M_{KV} = 4.295 \times 10^8 \times 200 = 85.9 \text{ GB}$$

**A100 80GB 는 불가능** (85.9 > 80) $\square$.

### 정리 5.2 — GQA 의 Batch Capacity 개선

MHA vs GQA (with $n_{kv}=8$):
$$\frac{M_{KV}^{\mathrm{MHA}}}{M_{KV}^{\mathrm{GQA}}} = \frac{d_{\mathrm{model}}}{d_{\mathrm{head}} \times n_{kv}} = \frac{4096}{128 \times 8} = 4$$

→ **GQA 는 같은 메모리로 4배 더 큰 batch 가능** (또는 같은 batch 로 4배 KV 절감).

**결과**: A100 80GB 에서
- MHA: $B_{\max} \approx 20$
- GQA: $B_{\max} \approx 80$ ($4\times$ 향상)

---

### 정리 5.3 — Batching 이 throughput 을 선형으로 증가시킨다 (TPOT 일정)

**Memory-bound regime** ($B < B^*$):
$$\mathrm{TPOT} = \frac{2N}{\beta_{\mathrm{HBM}}}$$

Weight 읽음은 batch 와 무관 → TPOT 일정.

**Throughput**:
$$\mathrm{Tokens/sec} = \frac{B}{\mathrm{TPOT}} = B \times \frac{\beta_{\mathrm{HBM}}}{2N}$$

→ **throughput $\propto B$** (선형) $\square$.

### 정리 5.4 — Compute-bound 임계점 도달 후 (B > B*)

$B \ge B^* = 208$:
$$I = B \ge I^* \implies \mathrm{Performance} = \pi_{\mathrm{peak}} \text{ (capped)}$$

**따라서 TPOT**:
$$\mathrm{TPOT} = \frac{2BN}{\pi_{\mathrm{peak}}} = \frac{2N}{\pi_{\mathrm{peak}}/B}$$

더 이상 batch 를 늘려도 **wall-clock 시간 (TPOT) 는 감소하지 않음** (compute 로 capped).

하지만 **throughput (tokens/sec)** 은:
$$\mathrm{Throughput} = \frac{B}{\mathrm{TPOT}} = B \times \frac{\pi_{\mathrm{peak}}}{2BN} = \frac{\pi_{\mathrm{peak}}}{2N} \text{ (constant)}$$

**결론**: Compute-bound 에서는 batch 증가의 이점이 없음. 대신 prefill 을 더 빠르게 처리하는 게 나음 (Ch3-05, disaggregated serving) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Batch Size 와 Arithmetic Intensity

```python
import numpy as np

# LLaMA-7B
N = 7e9
A100_peak = 312e12  # FLOPs/s
A100_bandwidth = 1.5e12  # bytes/s
A100_ridge = A100_peak / A100_bandwidth  # = 208

print("Decode: Arithmetic Intensity vs Batch Size (A100)")
print("─" * 70)
print(f"{'Batch Size':<15} {'I = B':<15} {'Compute-bound?':<20} {'Perf (TFLOPS)':<20}")
print("─" * 70)

for B in [1, 10, 50, 100, 200, 300, 400]:
    intensity = B
    is_compute_bound = intensity >= A100_ridge
    perf = min(A100_peak, A100_bandwidth * intensity) / 1e12
    
    status = "Yes" if is_compute_bound else "No"
    print(f"{B:<15} {intensity:<15.0f} {status:<20} {perf:<20.1f}")

print("─" * 70)
```

### 실험 2 — KV Cache Memory vs Batch Size

```python
import matplotlib.pyplot as plt

# LLaMA-7B/13B/70B KV cache sizing
configs = {
    '7B': {'L': 32, 'd': 4096, 'n_kv': 32},
    '13B': {'L': 40, 'd': 5120, 'n_kv': 40},
    '70B': {'L': 80, 'd': 8192, 'n_kv': 8},  # GQA
}

T = 2048  # context length
d_head = 128

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, (model_name, config) in enumerate(configs.items()):
    ax = axes[idx]
    
    B_range = np.arange(1, 201)
    
    # KV cache per sample
    kv_per_sample = config['L'] * T * d_head * config['n_kv'] * 2 / 1e9  # GB
    
    # Total KV cache
    kv_total = B_range * kv_per_sample
    
    ax.plot(B_range, kv_total, 'b-', linewidth=2, label='KV Cache')
    ax.axhline(80, color='r', linestyle='--', linewidth=2, label='A100 80GB limit')
    
    # Find max batch
    B_max = 80 / kv_per_sample
    ax.axvline(B_max, color='gray', linestyle=':', alpha=0.7)
    ax.text(B_max, 10, f'$B_{{max}} = {B_max:.0f}$', rotation=90, fontsize=10)
    
    ax.set_xlabel('Batch Size $B$', fontsize=11)
    ax.set_ylabel('KV Cache Memory (GB)', fontsize=11)
    ax.set_title(f'LLaMA-{model_name} (T=2048)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_xlim([0, 200])
    ax.set_ylim([0, 200])

plt.tight_layout()
plt.savefig('kv_cache_vs_batch_size.png', dpi=150)
plt.show()

print("KV cache vs batch size plot saved.")
```

### 실험 3 — Throughput vs TPOT 의 Trade-off

```python
import matplotlib.pyplot as plt
import numpy as np

# A100, LLaMA-7B
N = 7e9
beta = 1.5e12
peak = 312e12
ridge = peak / beta  # = 208

B_range = np.array([1, 10, 50, 100, 150, 200, 250, 300])

# TPOT (constant in memory-bound, then capped by compute)
TPOT = np.zeros_like(B_range, dtype=float)
for i, B in enumerate(B_range):
    perf = min(peak, beta * B)
    flops = 2 * B * N
    TPOT[i] = flops / perf

# Throughput (tokens/sec per sample, then theoretical max)
throughput = B_range / TPOT

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# TPOT plot
ax1.plot(B_range, TPOT * 1000, 'b-o', linewidth=2, markersize=8)
ax1.axvline(ridge, color='r', linestyle='--', alpha=0.5, label=f'Ridge point B*={ridge:.0f}')
ax1.set_xlabel('Batch Size $B$', fontsize=12)
ax1.set_ylabel('TPOT (ms)', fontsize=12)
ax1.set_title('TPOT vs Batch Size (LLaMA-7B A100)', fontsize=13)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)

# Throughput (per-sample basis, misleading for compute-bound)
# Better: total throughput
total_throughput = B_range / (TPOT)
ax2.plot(B_range, total_throughput, 'g-o', linewidth=2, markersize=8, label='Total throughput (tokens/sec)')
ax2.axvline(ridge, color='r', linestyle='--', alpha=0.5, label=f'Ridge point B*={ridge:.0f}')
ax2.set_xlabel('Batch Size $B$', fontsize=12)
ax2.set_ylabel('Throughput (tokens/sec)', fontsize=12)
ax2.set_title('Throughput vs Batch Size', fontsize=13)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=10)

plt.tight_layout()
plt.savefig('throughput_vs_batch.png', dpi=150)
plt.show()

print("Throughput analysis:")
for B, tpot, tp in zip(B_range, TPOT, total_throughput):
    print(f"B={B:3.0f}: TPOT={tpot*1000:6.2f} ms, Throughput={tp:7.1f} tok/s")
```

---

## 🔗 실전 활용

### 1. GQA/MQA 의 배치 개선 정량화

| 설정 | Batch 제약 | Arithmetic Intensity | Performance |
|------|-----------|----------------------|-------------|
| MHA | $B \le 20$ | 20 | 30 TFLOPS |
| GQA ($n_{kv}=8$) | $B \le 80$ | 80 | 120 TFLOPS |
| MQA | $B \le 160$ | 160 | 240 TFLOPS |

→ **MQA 사용 시 8배 더 많은 배치 가능, 8배 더 높은 throughput** (memory 한계까지).

### 2. Quantization 의 KV Cache 개선

| Precision | Bytes/elem | KV Cache Size | $B_{\max}$ | Perf Gain |
|-----------|-----------|---------------|-----------|----------|
| FP16 | 2 | $2 \times B \times T \times L \times d$ | 20 | 30 TFLOPS |
| INT8 | 1 | $1 \times B \times T \times L \times d$ | 40 | 60 TFLOPS |
| INT4 | 0.5 | $0.5 \times B \times T \times L \times d$ | 80 | 120 TFLOPS |

→ **INT4 는 FP16 대비 4배 배치, 4배 throughput** (정확도 손실 < 0.1 perplexity).

### 3. Serving 최적화 전략

```
Step 1: Baseline (MHA, FP16)
  → B_max = 20, perf = 30 TFLOPS

Step 2: GQA 추가
  → B_max = 80 (+4×), perf = 120 TFLOPS

Step 3: PagedAttention 추가 (fragmentation 제거)
  → B_max = 100 (+1.25×), perf = 150 TFLOPS

Step 4: INT8 quantization
  → B_max = 200 (+2×), perf = 300 TFLOPS (ridge point!)

Step 5: Disaggregated serving (decode only optimization)
  → H100 (higher bandwidth), perf = 500+ TFLOPS possible
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 대응 |
|------|------|------|
| Weight 를 정확히 1회만 read | 실제로는 cache locality, L3 캐시 등으로 다양함 | empirical benchmark |
| KV cache 가 모두 HBM 에 할당 | 큰 배치에서는 HBM → DRAM spill | quantization 필수 |
| Ridge point 도달 후 gain 없음 | 실제로는 compute-bound 도 kernel efficiency 로 향상 가능 | fine-tuned kernel (vLLM CUDA) |
| Batch 내 모든 sample 동일 length | 실제로는 dynamic batching 에서 다름 (Ch3-03) | variable-length attention (FlashAttention) |

---

## 📌 핵심 정리

$$\boxed{I_{\mathrm{decode}}^{(B)} = B, \quad B^* = I^* = \frac{\pi_{\mathrm{peak}}}{\beta} \text{ (ridge point)}}$$

| 최적화 | Effect | 배치 증가 | 처리량 증가 |
|--------|--------|---------|----------|
| **GQA (8 groups)** | KV: $d → d/8$ | $8×$ | $8×$ |
| **PagedAttention** | Fragmentation 60%→4% | $1.5×$ | $1.5×$ |
| **INT8 quantization** | KV: 2B → 1B | $2×$ | $2×$ |
| **INT4 quantization** | KV: 2B → 0.5B | $4×$ | $4×$ |
| **Combined (GQA+INT8)** | $8× × 2×$ | $16×$ | $16×$ (until ridge) |

**Implication**:
1. **Memory-bound decode** 는 배치로 성능 개선 가능
2. **GQA + quantization** 으로 A100 80GB 에서도 B=200+ 가능
3. B > B* 이후는 compute 최적화 또는 다른 GPU 로의 전환 필요
4. Ch2-05 (KVQuant), Ch4 (PagedAttention) 은 모두 **배치 증가** 라는 목표에서 비롯됨

---

## 🤔 생각해볼 문제

**문제 1** (기초): A100 에서 LLaMA-7B 를 FP16 MHA 로 decode 할 때, batch size 를 1 에서 20 으로 늘리면 TPOT 는 어떻게 변하나? (TPOT 는 9.3ms 에서 변하나?)

<details>
<summary>해설</summary>

Memory-bound regime ($B=1$ 과 $B=20$ 모두 < ridge 200):
$$\mathrm{TPOT} = \frac{2N}{\beta}$$

Weight 읽음은 batch 무관 → **TPOT 는 일정** (둘 다 9.3ms).

**하지만 throughput (tokens/sec)** 은:
- B=1: 1/9.3 ms = 107 tok/s
- B=20: 20/9.3 ms = 2140 tok/s (+20×)

→ **TPOT 는 일정, throughput 은 선형 증가** $\square$

</details>

**문제 2** (심화): GQA ($n_{kv}=8$) 을 사용해 KV cache 를 1/8 로 줄인 후, batch size 를 8배 (20→160) 로 늘리면, arithmetic intensity 는 얼마가 되고, compute-bound 에 도달하나?

<details>
<summary>해설</summary>

$$I = B = 160 < I^* = 208 \text{ (A100)}$$

→ **아직 memory-bound**, compute-bound 아님.

하지만 성능 개선은:
$$\mathrm{Perf} = \beta \times I = 1.5 \times 160 = 240 \text{ TFLOPS}$$

(baseline $\beta \times 1 = 1.5$ TFLOPS 에서 160배 향상!)

→ **GQA 와 batching 으로 한계에 거의 도달, 추가 최적화 필요** $\square$

</details>

**문제 3** (논문 비평): vLLM 의 continuous batching (Ch3-03) 이 decode 의 throughput 을 3-5× 끌어올린다고 했는데, 이게 가능한가? B 를 1→5× 증가시킨다는 뜻인가, 아니면 다른 메커니즘인가?

<details>
<summary>해설</summary>

**Continuous batching 의 throughput gain 은 두 가지**:

1. **Batching 자체**: B ↑ → decode throughput ↑ (이 문서의 내용)
2. **Padding 제거 + dynamic scheduling**: Static batching 에서는 짧은 sample 도 $T_{\max}$ 까지 대기 → idle. Continuous 에서는 완료된 sample 즉시 제거, 새 sample 투입 → GPU utilization ↑

결과:
- Batching alone: $\times 2-3$ (typical $B$ increase)
- Padding 제거: $\times 1.5-2$ (shorter avg sequence)
- **Combined**: $\times 3-5$

→ **single batch size 증가 뿐 아니라, scheduling 최적화도 critical** (Ch3-03 참고) $\square$

</details>

---

<div align="center">

[◀ 이전](./04-arithmetic-intensity-roofline.md) | [🏠 README](../README.md) | [다음 ▶](../ch2-kv-cache/01-kv-cache-necessity.md)

</div>
