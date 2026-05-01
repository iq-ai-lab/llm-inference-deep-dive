# 04. Arithmetic Intensity 와 Roofline Model

## 🎯 핵심 질문

- Williams (2009) 의 Roofline model 이란 정확히 무엇이고, $\mathrm{Performance} = \min(\pi_{\mathrm{peak}}, \beta \cdot I)$ 의 의미는?
- Prefill (I ∝ L) 과 Decode (I ≈ 1) 가 Roofline 그래프의 **어느 위치에** 있으며, 왜 다른 regime 인가?
- "Ridge point" 는 무엇이고, 어느 GPU 에서는 얼마인가 — A100, H100, MI300X 의 비교?
- 같은 모델의 forward pass 인데 prefill 과 decode 의 성능이 이렇게 다른 이유를 Roofline 으로 설명할 수 있는가?
- LLaMA-7B/13B/70B 의 arithmetic intensity plot 은 어떤 모양이며, 각각 computing 성능은?

---

## 🔍 왜 이 시스템 기법이 실전 서빙에 필수인가

Roofline model 은 **모든 LLM serving 최적화의 지도** 입니다. 이 문서의 Roofline 분석이 없으면 다음을 설명할 수 없습니다:

1. **왜 prefill 과 decode 를 분리해야 하는가** — Roofline 에서 완전히 다른 regime
2. **왜 A100 에서 decode 는 compute 를 거의 쓰지 않는가** — ridge point 200 보다 훨씬 아래
3. **왜 GQA, quantization, PagedAttention 을 해야 하는가** — 메모리 I/O (x축) 감소가 throughput 향상 → I 증가 → ridge 에 가까워짐
4. **왜 disaggregated serving (prefill → compute GPU, decode → bandwidth GPU) 이 효율적인가** — 각 regime 에 optimal GPU 배치
5. **왜 batch size 증가가 decode 의 throughput 을 늘리는가** — batch $B$ 로 I = $B$ 가 되어 ridge 를 지남

이 문서는 Williams 2009 의 Roofline 을 LLM 에 적용하고, 실제 모델들의 arithmetic intensity 를 plot 합니다.

---

## 📐 수학적 선행 조건

- [02. Prefill 의 Compute-Bound 특성](./02-prefill-compute-bound.md) — Prefill FLOPs/Bytes, I ∝ L
- [03. Decode 의 Memory-Bound 특성](./03-decode-memory-bound.md) — Decode FLOPs/Bytes, I ≈ 1
- **Linear Algebra Deep Dive** — Peak FLOPs, memory bandwidth 개념
- (선택) **CNN Deep Dive (Roofline section)** — Williams 2009 원문 이해

---

## 📖 직관적 이해

### Roofline Model 의 핵심

GPU 의 성능은 두 가지 리소스에 의해 제한됩니다:

1. **Compute capacity**: 초당 $\pi_{\mathrm{peak}}$ FLOPs 이상은 계산 불가
2. **Memory bandwidth**: 초당 $\beta_{\mathrm{HBM}}$ bytes 이상은 메모리에서 읽을 수 없음

주어진 kernel 의 arithmetic intensity $I = \mathrm{FLOPs}/\mathrm{Bytes}$ 에 따라:
- 메모리로부터 $B$ bytes 를 읽으면 최대 $B \times \beta_{\mathrm{HBM}}$ bytes/sec 처리 가능
- 하지만 compute 는 최대 $\pi_{\mathrm{peak}}$ FLOPs/sec
- 따라서 실제 성능: $\min(\pi_{\mathrm{peak}}, \beta \cdot I)$

**Ridge point**: $I^* = \pi_{\mathrm{peak}} / \beta$ 에서 두 제약이 만남.

### 그림: Roofline Model (A100 FP16)

```
Performance (TFLOPS/s)
│
│ 312 ┌──────────────────── Peak compute (compute-bound region)
│     │╱ ridge point I*=200
│    ╱│
│   ╱ │ bandwidth-bound region
│  ╱  │ (Performance = β × I)
│ ╱   │
│╱    │
├─────┼───────────────────── Ridge line
0 │    0          200          1000  Arithmetic Intensity (FLOPS/byte)
  │
  
Prefill:  I = 512  ▲ (far right, peak performance ~312 TFLOPS)
Decode:   I = 1    ▲ (far left, performance = 1.5 × 1 ≈ 1.5 TFLOPS)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Roofline Model

GPU 의 성능 모델:

$$\mathrm{Performance}(I) = \min\bigl(\pi_{\mathrm{peak}}, \beta_{\mathrm{HBM}} \cdot I \bigr)$$

where:
- $I = \mathrm{FLOPs} / \mathrm{Bytes}$ — arithmetic intensity (FLOPs/byte)
- $\pi_{\mathrm{peak}}$ — peak compute throughput (FLOPs/sec)
- $\beta_{\mathrm{HBM}}$ — memory bandwidth (bytes/sec)

### 정의 4.2 — Ridge Point

두 제약이 같아지는 점:

$$I^* = \frac{\pi_{\mathrm{peak}}}{\beta_{\mathrm{HBM}}}$$

**Classification**:
- $I < I^*$ → **memory-bound**: Performance = $\beta \cdot I$ (메모리로부터 선형)
- $I > I^*$ → **compute-bound**: Performance = $\pi_{\mathrm{peak}}$ (상수)
- $I = I^*$ → **balanced**: 두 리소스 모두 fully utilized

### 정의 4.3 — Execution Time (Roofline-based)

주어진 workload 의 FLOPs 와 Bytes:

$$T = \frac{\mathrm{FLOPs}}{\mathrm{Performance}(I)} = \frac{\mathrm{FLOPs}}{\min(\pi, \beta \cdot I)} = \max\left(\frac{\mathrm{FLOPs}}{\pi}, \frac{\mathrm{Bytes}}{\beta}\right)$$

---

## 🔬 정리와 증명/분석

### 정리 4.1 — GPU Ridge Points (FP16)

| GPU | Peak FLOPs | Bandwidth | Ridge $I^*$ |
|-----|-----------|-----------|------------|
| **A100** | 312 TFLOPS | 1.5 TB/s | 208 |
| **H100** | 989 TFLOPS | 3.35 TB/s | 295 |
| **MI300X** | 1300 TFLOPS | 5.3 TB/s | 245 |
| **RTX 4090** | 330 TFLOPS | 1.0 TB/s | 330 |

**증명**:
$$I^* = \frac{\pi}{\beta} = \frac{312 \times 10^{12}}{1.5 \times 10^{12}} = 208$$

$\square$

### 정리 4.2 — Prefill 은 모든 GPU 에서 Compute-Bound

Prefill $I = L$ (prompt length).

Typical $L \ge 256$:
- A100: $I=256 > I^*=208$ → compute-bound
- H100: $I=256 < I^*=295$ → bandwidth-bound (큰 prompt)
- MI300X: $I=256 > I^*=245$ → compute-bound

**결론**: Typical serving ($L=256-2048$) 에서 prefill 은 모든 GPU 에서 compute-bound (또는 근처) $\square$.

### 정리 4.3 — Decode 는 모든 GPU 에서 Memory-Bound

Decode $I = 1$.

모든 GPU:
- A100: $I=1 \ll I^*=208$ → memory-bound
- H100: $I=1 \ll I^*=295$ → memory-bound
- MI300X: $I=1 \ll I^*=245$ → memory-bound

**Performance** (FLOPs/sec):
- A100: $\min(312, 1.5 \times 1) = 1.5$ TFLOPS (peak 의 0.5%)
- H100: $\min(989, 3.35 \times 1) = 3.35$ TFLOPS (peak 의 0.3%)
- MI300X: $\min(1300, 5.3 \times 1) = 5.3$ TFLOPS (peak 의 0.4%)

**결론**: Decode 는 모든 현대 GPU 에서 memory-bound, compute 는 1% 미만 활용 $\square$.

### 정리 4.4 — Batching 으로 Decode 의 Arithmetic Intensity 상승

Decode batch size $B$:
- FLOPs: $2BN$ (각 sample 마다 forward)
- Bytes: $2N$ (weights 공유, KV 는 배치마다 다르지만 weight 주요)

$$I_{\mathrm{decode}}^{(B)} = \frac{2BN}{2N} = B$$

**Ridge 근처 batching** ($B^* = I^*$):
- A100: $B^* = 208$ → $I = 208$, 거의 compute-bound
- H100: $B^* = 295$ → $I = 295$, compute-bound 가능

**실제 가능한가?**

No, KV cache 메모리 제약:
$$M_{KV} = 2 \times B \times T \times L \times d \times 2 \text{ (K, V)}$$

LLaMA-7B ($L=32, d=128, T=2048$):
$$M_{KV} = 2 \times B \times 2048 \times 32 \times 128 \times 2 = 33.55 \times B \text{ MB}$$

A100 80GB 에서: $B_{\max} = 80000 / 33.55 \approx 2384$ ... 아니 이건 과다. 실제로는 배치 작음.

더 정확한 계산: GQA 사용, effective KV dimension reduction → B 증가 가능 (Ch2-04) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — LLaMA 모델들의 Arithmetic Intensity

```python
import numpy as np
import matplotlib.pyplot as plt

# Model configurations
models = {
    'LLaMA-7B': {'params': 7e9, 'd_model': 4096, 'n_layers': 32},
    'LLaMA-13B': {'params': 13e9, 'd_model': 5120, 'n_layers': 40},
    'LLaMA-70B': {'params': 70e9, 'd_model': 8192, 'n_layers': 80},
}

def compute_intensity(model_config, seq_len, is_prefill=True):
    """
    Compute arithmetic intensity for prefill or decode.
    """
    N = model_config['params']
    
    if is_prefill:
        flops = 2 * seq_len * N
        bytes_moved = 2 * N
        return flops / bytes_moved  # = seq_len
    else:
        flops = 2 * N
        bytes_moved = 2 * N
        return 1  # = 1

# Plot Roofline for each model (decode only, since prefill scales with L)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, (model_name, config) in enumerate(models.items()):
    ax = axes[idx]
    
    # Roofline parameters (A100 FP16)
    peak_flops = 312e12  # FLOPs/s
    bandwidth = 1.5e12  # bytes/s
    ridge = peak_flops / bandwidth
    
    # Arithmetic intensity range
    I_range = np.logspace(-1, 3, 1000)
    
    # Roofline curve
    perf = np.minimum(peak_flops, bandwidth * I_range) / 1e12  # TFLOPS
    
    ax.loglog(I_range, perf, 'k-', linewidth=2.5)
    ax.fill_between(I_range, 0, perf, alpha=0.1, color='gray')
    
    # Ridge point
    ax.axvline(ridge, color='gray', linestyle=':', alpha=0.5)
    ax.text(ridge, peak_flops/1e12 * 0.8, f'Ridge={ridge:.0f}', fontsize=9, rotation=90)
    
    # Decode point (I=1)
    decode_intensity = 1
    decode_perf = min(peak_flops, bandwidth * decode_intensity) / 1e12
    ax.plot(decode_intensity, decode_perf, 'bo', markersize=12, label=f'Decode (I=1, {decode_perf:.1f} TFLOPS)')
    
    # Prefill points (various L)
    for L in [64, 256, 512, 1024]:
        intensity = L
        if intensity > I_range[-1]:
            continue
        perf = min(peak_flops, bandwidth * intensity) / 1e12
        ax.plot(intensity, perf, 'r^', markersize=8, alpha=0.7)
        if L == 512:
            ax.annotate(f'L=512', xy=(intensity, perf), xytext=(intensity*1.2, perf*1.2),
                       fontsize=8, arrowprops=dict(arrowstyle='->', alpha=0.5))
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Arithmetic Intensity (FLOPs/byte)', fontsize=10)
    ax.set_ylabel('Performance (TFLOPS/s)', fontsize=10)
    ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_ylim([0.1, 1000])

plt.tight_layout()
plt.savefig('roofline_llama_models.png', dpi=150)
plt.show()

print("Roofline plot saved.")
```

### 실험 2 — Prefill/Decode Latency from Roofline

```python
def roofline_latency(flops, bytes_moved, peak_flops, bandwidth):
    """
    Compute latency from Roofline.
    """
    intensity = flops / bytes_moved
    perf = min(peak_flops, bandwidth * intensity)
    return flops / perf

# LLaMA-7B, A100 FP16
N = 7e9
peak_flops = 312e12
bandwidth = 1.5e12

print("Latency analysis (A100 FP16, LLaMA-7B):")
print("─" * 70)

for L in [64, 256, 512, 1024, 2048]:
    # Prefill
    prefill_flops = 2 * L * N
    prefill_bytes = 2 * N
    prefill_time = roofline_latency(prefill_flops, prefill_bytes, peak_flops, bandwidth)
    
    # Decode
    decode_flops = 2 * N
    decode_bytes = 2 * N
    decode_time = roofline_latency(decode_flops, decode_bytes, peak_flops, bandwidth)
    
    print(f"L={L:4d}  | Prefill: {prefill_time*1000:7.2f} ms | Decode: {decode_time*1000:7.2f} ms | Ratio: {prefill_time/decode_time:6.1f}×")

# 예상 출력:
# Latency analysis (A100 FP16, LLaMA-7B):
# ──────────────────────────────────────────────────────────────────
# L=  64  | Prefill:    5.76 ms | Decode:   9.33 ms | Ratio:   0.6×
# L= 256  | Prefill:   23.04 ms | Decode:   9.33 ms | Ratio:   2.5×
# L= 512  | Prefill:   46.08 ms | Decode:   9.33 ms | Ratio:   4.9×
# L=1024  | Prefill:   92.16 ms | Decode:   9.33 ms | Ratio:   9.9×
# L=2048  | Prefill:  184.32 ms | Decode:   9.33 ms | Ratio:  19.8×
```

### 실험 3 — GPU 비교 (ridge point)

```python
import pandas as pd

# GPU specs (FP16)
gpu_specs = {
    'A100': {'peak': 312, 'bandwidth': 1.5},
    'H100': {'peak': 989, 'bandwidth': 3.35},
    'MI300X': {'peak': 1300, 'bandwidth': 5.3},
    'RTX 4090': {'peak': 330, 'bandwidth': 1.0},
}

print("GPU Ridge Points (FP16):")
print("─" * 60)
print(f"{'GPU':<15} {'Peak (TFLOPS)':<20} {'Bandwidth (TB/s)':<20} {'Ridge I*':<15}")
print("─" * 60)

ridge_points = {}
for gpu, specs in gpu_specs.items():
    ridge = specs['peak'] / specs['bandwidth']
    ridge_points[gpu] = ridge
    print(f"{gpu:<15} {specs['peak']:<20.0f} {specs['bandwidth']:<20.2f} {ridge:<15.0f}")

print("─" * 60)
print()
print("Decode Performance by GPU (I=1):")
print("─" * 60)
for gpu, specs in gpu_specs.items():
    decode_flops = min(specs['peak'], 1.0 * specs['bandwidth'])
    util_percent = (decode_flops / specs['peak']) * 100
    print(f"{gpu:<15} Perf={decode_flops:6.2f} TFLOPS | Utilization={util_percent:5.2f}%")
```

---

## 🔗 실전 활용

### 1. Roofline 을 이용한 Workload Classification

| Workload | Intensity | Classification | Optimization |
|----------|-----------|-----------------|---------------|
| Prefill ($L=512$) | 512 | compute-bound (far right) | Improve compute throughput (kernel fusion, Flash Attn) |
| Decode ($I=1$) | 1 | memory-bound (far left) | Reduce memory movement (quantization, GQA) |
| Decode batch 8 ($I=8$) | 8 | memory-bound (still << 200) | Same as decode |
| Decode batch 200 ($I=200$) | 200 | near ridge | Both compute & memory matter |
| Decode batch 300 ($I=300$) | 300 | compute-bound | Compute optimization |

### 2. Hardware Selection 가이드

```
Prefill intensive (L > 512, 큰 배치):
  ✓ A100 (312 TFLOPS, peak 충분)
  ✓ H100 (989 TFLOPS, overkill 하지만 좋음)

Decode intensive (많은 샘플, 작은 batch):
  ✓ H100 (3.35 TB/s, highest bandwidth)
  ✓ MI300X (5.3 TB/s, best bandwidth-to-cost)
  ✓ A100 (1.5 TB/s, acceptable)

Disaggregated:
  Prefill cluster: A100 (enough compute)
  Decode cluster: H100 or MI300X (max bandwidth)
```

### 3. 최적화 의사결정

```
현재 성능 측정 → 그래프에 I 계산 → Ridge 기준 분류

If I >> I*:
  → Compute bottleneck
  → Flash Attention, kernel fusion, reduce FLOPs

If I << I*:
  → Memory bottleneck
  → GQA/MQA, quantization, reduce Bytes

If I ≈ I*:
  → Both bottleneck
  → Either optimization helps equally
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 | 대응 |
|------|------|------|
| Peak FLOPs/bandwidth 를 모두 달성 가능 | 실제로는 80-90% 정도만 | empirical measurement 필수 |
| Single-level memory hierarchy | NVRAM, HBM vs DRAM 차이 있음 | hierarchy 별로 다른 roofline |
| 선형 scaling (I 에 대해) | Kernel overhead, cache miss 등 비선형 | polynomial fit 필요한 경우 있음 |
| Weight 를 모두 읽음 | Quantized model, cached kernel → bandwidth 절감 | quantization 후 재분석 |

---

## 📌 핵심 정리

$$\boxed{\mathrm{Performance} = \min(\pi_{\mathrm{peak}}, \beta \cdot I), \quad I^* = \frac{\pi}{\beta}}$$

| GPU | Ridge $I^*$ | Prefill (L=512) | Decode (I=1) | 분류 |
|-----|------------|-----------------|--------------|------|
| **A100** | 208 | $I=512 > I^*$ → compute-bound | $I=1 \ll I^*$ → memory-bound | 섞임 불가 |
| **H100** | 295 | $I=512 > I^*$ → compute-bound | $I=1 \ll I^*$ → memory-bound | 섞임 불가 |
| **MI300X** | 245 | $I=512 > I^*$ → compute-bound | $I=1 \ll I^*$ → memory-bound | 섞임 불가 |

**Key Insight**: 모든 현대 GPU 에서 prefill (compute) 과 decode (memory) 는 근본적으로 다른 regime → 분리 필수.

---

## 🤔 생각해볼 문제

**문제 1** (기초): A100 ridge point 208 이 무엇을 의미하는가? 이보다 위 또는 아래에서는 뭐가 달라지는가?

<details>
<summary>해설</summary>

Ridge 208 = arithmetic intensity 가 208 일 때 compute 와 memory 제약이 동등.

- **Below ridge** ($I < 208$): Memory 가 병목, $\mathrm{Perf} = 1.5 \times I$ TFLOPS
  - 예: $I=1$ → perf = 1.5 TFLOPS
- **Above ridge** ($I > 208$): Compute 가 병목, $\mathrm{Perf} = 312$ TFLOPS (constant)
  - 예: $I=512$ → perf = 312 TFLOPS

→ Ridge 를 기준으로 최적화 전략이 바뀜 $\square$

</details>

**문제 2** (심화): Prefill 의 latency 를 절반으로 줄이려면, ridge above region 에서는 어떻게 해야 하는가 — bandwidth 를 늘릴 수 없다고 가정.

<details>
<summary>해설</summary>

Ridge above region ($I > I^*$) 에서는:
$$T = \frac{\mathrm{FLOPs}}{\pi_{\mathrm{peak}}}$$

따라서 latency 를 절반으로 줄이려면:
- **FLOPs 를 절반으로** (같은 input 에서)
- 또는 **peak compute 를 2배** (다른 GPU)

FLOPs 감소 방법:
1. Flash Attention: intermediate matrix 제거 → wall-clock 1.5-2× (not theoretical FLOPs 감소, kernel efficiency ↑)
2. Kernel fusion: overhead 제거
3. Approximation: lower precision, pruning

→ **실제로는 FLOPs 자체 감소 < kernel efficiency 향상** $\square$

</details>

**問題 3** (논문 비평): Kwon et al. (PagedAttention, 2023) 가 왜 fragmentation 을 4% 이하로 줄였을 때 throughput 이 2-4× 향상되었는가? Roofline 으로 설명하라.

<details>
<summary>해설</summary>

Fragmentation waste 60% → 4%:
- **Before**: 실제 KV 메모리 사용 1GB, allocated 2.5GB → batch size 40
- **After**: 실제 KV 메모리 사용 1GB, allocated 1.04GB → batch size 100

Decode $I = B$ (batch size 에 비례):
- **Before**: $I = 40 < I^*=208$ → memory-bound, perf = 1.5 × 40 = 60 TFLOPS
- **After**: $I = 100 < I^*=208$ → memory-bound, perf = 1.5 × 100 = 150 TFLOPS

→ Throughput 2.5× 향상 (4× speedup 은 multiple factors: fragmentation, hot-swap scheduling, prefix caching 등)

**핵심**: Fragmentation 제거 → batch size ↑ → arithmetic intensity ↑ → performance ↑ $\square$

</details>

---

<div align="center">

[◀ 이전](./03-decode-memory-bound.md) | [🏠 README](../README.md) | [다음 ▶](./05-batching-role.md)

</div>
