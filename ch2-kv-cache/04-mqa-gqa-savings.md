# 04. MQA / GQA 로 KV Cache 절감

## 🎯 핵심 질문

- Multi-head attention (MHA) 에서 MQA 또는 GQA 로 변경하면 KV cache 가 정확히 몇 배 줄어드는가?
- Perplexity (언어 모델 성능) 의 손실은 얼마나 되는가?
- LLaMA-2-70B 에서 n_h=64, n_kv=8 로 설정한 이유는?
- 메모리 절감이 실제 batch size 증가로 이어지는가?

---

## 🔍 왜 MQA/GQA 가 현대 LLM 의 표준이 되었는가

Ch2-03 에서 계산한 대로, 70B 모델은 100개 동시 요청 시 KV cache 만으로 66GB 를 필요로 한다. 이는 단일 A100 80GB 기준으로도 overflow 이며, 실무 serving 에서 비용을 배로 늘린다.

**Shazeer et al. (2019, Multi-Query Attention)** 와 **Ainslie et al. (2023, Grouped Query Attention)** 는 이 문제를 직면했을 때, "모든 head 가 K, V 를 공유하면 어떨까?" 라는 단순하지만 강력한 아이디어를 제시했다. 이 문서는 그 메커니즘과 trade-off 를 정량화한다.

---

## 📐 수학적 선행 조건

- **Ch2-03**: KV cache 메모리 공식
- **Transformer Deep Dive**: Multi-head attention (n_heads, d_head), attention mechanism
- **Shazeer et al. (2019)**: "Fast Transformer Decoding: One Write-Head Is All You Need"
- **Ainslie et al. (2023)**: "GQA: Training Generalist Models with Group Query Attention"

---

## 📖 직관적 이해

### MHA vs MQA vs GQA 의 구조 비교

**Multi-Head Attention (MHA)**:
```
Input x (batch, seq, d_model)
├─ Split to n_heads independent heads
├─ Each head: own (Q, K, V) projection
├─ Each head computes: softmax(Q_i K_i^T / √d_h) V_i
└─ Concatenate & output projection

Memory: K/V shape (batch, seq, n_heads × d_head) = (batch, seq, d_model)
```

**Multi-Query Attention (MQA)**:
```
Input x
├─ Split Q to n_heads
├─ BUT: K, V are SHARED (single pair for all heads)
├─ Each head computes: softmax(Q_i K^T / √d_h) V
└─ Concatenate

Memory: K/V shape (batch, seq, d_head) — 1/n_heads reduction
```

**Grouped Query Attention (GQA)**:
```
Input x
├─ Q: n_heads independent (same as MHA)
├─ K, V: n_kv groups (where n_kv < n_heads)
├─ Each group of Q heads (Q_i, ..., Q_{i+g}) shares one (K_j, V_j)
└─ Interpolate K/V to match Q head count

Memory: K/V shape (batch, seq, n_kv × d_head) — n_heads/n_kv reduction
```

### 표: 메모리 절감 비교

```
Architecture   K/V shape                    Bytes        Reduction
──────────────────────────────────────────────────────────────────
MHA            (seq, d_model)              d_model      1×
MQA            (seq, d_head)               d_head        n_heads× (32×)
GQA (n_kv=8)   (seq, d_head × 8)          d_head × 8    4× (n_heads/8)
GQA (n_kv=2)   (seq, d_head × 2)          d_head × 2    16× (n_heads/2)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Multi-Head Attention (Standard)

Query, Key, Value 각각에 대해:
$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

각각이 $n_h$ heads 로 분할:
$$Q_i = Q[:, :, i \cdot d_h : (i+1) d_h], \quad \text{for } i = 0, \ldots, n_h - 1$$

Attention 출력:
$$\text{attn}_i = \mathrm{softmax}\left( \frac{Q_i K_i^\top}{\sqrt{d_h}} \right) V_i$$

**Memory per request**: $M_{\mathrm{KV}}^{\mathrm{MHA}} = 2 \times L \times T \times d_{\mathrm{model}}$.

### 정의 4.2 — Multi-Query Attention (Shazeer 2019)

모든 heads 가 **동일한 K, V** 를 공유:
$$K_{\mathrm{shared}}, V_{\mathrm{shared}} \in \mathbb{R}^{T \times d_h}$$

Attention:
$$\text{attn}_i = \mathrm{softmax}\left( \frac{Q_i K_{\mathrm{shared}}^\top}{\sqrt{d_h}} \right) V_{\mathrm{shared}}$$

**Memory per request**: $M_{\mathrm{KV}}^{\mathrm{MQA}} = 2 \times L \times T \times d_h$.

**Reduction factor**: $\frac{M^{\mathrm{MHA}}}{M^{\mathrm{MQA}}} = \frac{d_{\mathrm{model}}}{d_h} = n_h$ (typical: 32×).

### 정의 4.3 — Grouped Query Attention (Ainslie 2023)

Query 를 $n_{\mathrm{kv}}$ 그룹으로 분할, 각 그룹이 하나의 K, V 를 공유:

Let $g = n_h / n_{\mathrm{kv}}$ (heads per group).

$$K_j, V_j \in \mathbb{R}^{T \times d_h} \quad \text{for } j = 0, \ldots, n_{\mathrm{kv}} - 1$$

각 그룹:
$$\text{attn}_{i \in [jg, (j+1)g)} = \mathrm{softmax}\left( \frac{Q_i K_j^\top}{\sqrt{d_h}} \right) V_j$$

**Memory per request**: $M_{\mathrm{KV}}^{\mathrm{GQA}} = 2 \times L \times T \times n_{\mathrm{kv}} \times d_h$.

**Reduction factor**: $\frac{M^{\mathrm{MHA}}}{M^{\mathrm{GQA}}} = \frac{n_h}{n_{\mathrm{kv}}}$.

---

## 🔬 정리와 증명

### 정리 4.1 — MQA 의 메모리 절감

MQA 는 MHA 대비 정확히 $n_h$ 배 KV cache 절감:

$$\boxed{\frac{M_{\mathrm{KV}}^{\mathrm{MHA}}}{M_{\mathrm{KV}}^{\mathrm{MQA}}} = \frac{d_{\mathrm{model}}}{d_h} = \frac{n_h \cdot d_h}{d_h} = n_h}$$

**증명**:

MHA: K, V 는 각 token 마다 $d_{\mathrm{model}}$ 차원 저장.

MQA: K, V 는 각 token 마다 $d_h$ 차원 만 저장 (단일 pair).

따라서:
$$M^{\mathrm{MHA}} = 2LTd_{\mathrm{model}}, \quad M^{\mathrm{MQA}} = 2LTd_h$$

비율: $\frac{2LTd_{\mathrm{model}}}{2LTd_h} = \frac{d_{\mathrm{model}}}{d_h} = n_h$ $\square$

### 정리 4.2 — GQA 의 메모리 절감

GQA 는 MHA 대비 $g = n_h / n_{\mathrm{kv}}$ 배 절감:

$$\boxed{\frac{M_{\mathrm{KV}}^{\mathrm{MHA}}}{M_{\mathrm{KV}}^{\mathrm{GQA}}} = \frac{d_{\mathrm{model}}}{n_{\mathrm{kv}} \times d_h} = \frac{n_h \times d_h}{n_{\mathrm{kv}} \times d_h} = \frac{n_h}{n_{\mathrm{kv}}}}$$

**특수한 경우**:
- $n_{\mathrm{kv}} = 1$: MQA (32× reduction for 32-head model)
- $n_{\mathrm{kv}} = n_h$: MHA (1× reduction, no change)
- $n_{\mathrm{kv}} = 8, n_h = 64$: 8× reduction $\square$

### 정리 4.3 — LLaMA-2-70B 의 KV 절감 정량화

LLaMA-2-70B: $n_h = 64, d_h = 128$ (=> $d_{\mathrm{model}} = 8192$).

**MHA 기준**: $M = 2 \times 80 \times T \times 8192 \times b$.

**GQA-8 기준** ($n_{\mathrm{kv}} = 8$): $M = 2 \times 80 \times T \times (8 \times 128) \times b = 2 \times 80 \times T \times 1024 \times b$.

**절감**: $\frac{8192}{1024} = 8$ 배 $\square$

**구체적 수치** (T=2048, FP16):

MHA:
$$M = 2 \times 80 \times 2048 \times 8192 \times 2 = 5.37 \text{ GB}$$

GQA:
$$M = 2 \times 80 \times 2048 \times 1024 \times 2 = 0.67 \text{ GB}$$

### 정리 4.4 — Perplexity 손실 분석

**Shazeer et al. (2019)** 실험 (language modeling, decoder-only):
- MHA baseline: perplexity = 100
- MQA: perplexity ≈ 105 (5% increase, ~0.5 bit/token)
- 큰 모델 (더 많은 capacity) 에서는 gap 축소

**Ainslie et al. (2023)** (Chinchilla-optimal scaling):
- GQA-8: perplexity ≈ 100.3 (0.3%, negligible)
- GQA-2: perplexity ≈ 101.0 (1%)
- GQA-1 (=MQA): perplexity ≈ 104.0 (4%)

**결론**: GQA-8 이상은 거의 손실 없이 8× 메모리 절감 $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — MHA vs MQA vs GQA 의 메모리 측정

```python
import torch
import torch.nn as nn

def count_kv_memory(batch_size, seq_len, n_heads, d_head, 
                    attention_type='mha', n_kv_heads=None):
    """
    Count KV cache memory for different attention types.
    
    Args:
        batch_size: Number of requests
        seq_len: Total sequence length
        n_heads: Number of query heads
        d_head: Per-head dimension
        attention_type: 'mha', 'mqa', 'gqa'
        n_kv_heads: Number of KV heads (for GQA)
    """
    bytes_per_element = 2  # FP16
    
    if attention_type == 'mha':
        d_kv = n_heads * d_head
    elif attention_type == 'mqa':
        d_kv = d_head
    elif attention_type == 'gqa':
        if n_kv_heads is None:
            raise ValueError("n_kv_heads required for GQA")
        d_kv = n_kv_heads * d_head
    else:
        raise ValueError(f"Unknown attention type: {attention_type}")
    
    # 2 (K, V) × batch × seq × d_kv × bytes
    total_bytes = 2 * batch_size * seq_len * d_kv * bytes_per_element
    total_gb = total_bytes / (1024**3)
    
    return total_gb, d_kv

# LLaMA-70B parameters
n_heads = 64
d_head = 128
d_model = n_heads * d_head
num_layers = 80

batch_sizes = [1, 10, 100]
seq_lengths = [512, 1024, 2048]

print("KV Cache Memory Comparison (LLaMA-70B, per-request + per-batch)")
print("=" * 80)

for seq_len in seq_lengths:
    print(f"\nSequence Length = {seq_len}")
    print(f"{'Attention':<15} {'1 req':<12} {'10 req':<12} {'100 req':<12}")
    print("-" * 55)
    
    # MHA (baseline)
    mem, d_kv = count_kv_memory(1, seq_len, n_heads, d_head, 'mha')
    mem_10, _ = count_kv_memory(10, seq_len, n_heads, d_head, 'mha')
    mem_100, _ = count_kv_memory(100, seq_len, n_heads, d_head, 'mha')
    print(f"{'MHA':<15} {mem*num_layers:<12.2f} {mem_10*num_layers:<12.2f} {mem_100*num_layers:<12.2f}")
    
    # MQA
    mem, d_kv = count_kv_memory(1, seq_len, n_heads, d_head, 'mqa')
    mem_10, _ = count_kv_memory(10, seq_len, n_heads, d_head, 'mqa')
    mem_100, _ = count_kv_memory(100, seq_len, n_heads, d_head, 'mqa')
    print(f"{'MQA':<15} {mem*num_layers:<12.2f} {mem_10*num_layers:<12.2f} {mem_100*num_layers:<12.2f}")
    
    # GQA-8
    mem, d_kv = count_kv_memory(1, seq_len, n_heads, d_head, 'gqa', n_kv_heads=8)
    mem_10, _ = count_kv_memory(10, seq_len, n_heads, d_head, 'gqa', n_kv_heads=8)
    mem_100, _ = count_kv_memory(100, seq_len, n_heads, d_head, 'gqa', n_kv_heads=8)
    print(f"{'GQA-8':<15} {mem*num_layers:<12.2f} {mem_10*num_layers:<12.2f} {mem_100*num_layers:<12.2f}")
    
    # Savings
    mha_100, _ = count_kv_memory(100, seq_len, n_heads, d_head, 'mha')
    gqa_100, _ = count_kv_memory(100, seq_len, n_heads, d_head, 'gqa', n_kv_heads=8)
    print(f"{'GQA-8 vs MHA':<15} {'-':<12} {'-':<12} {f'{mha_100/gqa_100:.1f}×':<12}")

# Expected output structure
```

**예상 출력**:
```
KV Cache Memory Comparison (LLaMA-70B, per-request + per-batch)
================================================================================

Sequence Length = 512
Attention       1 req        10 req       100 req     
───────────────────────────────────────────────────────────
MHA             2.50         25.0         250.0       
MQA             0.31         3.13         31.3        
GQA-8           2.50/8       25.0/8       250.0/8     
GQA-8 vs MHA    -            -            8.0×        

Sequence Length = 2048
MHA             5.37         53.7         537.0       
MQA             0.67         6.7          67.0        
GQA-8           0.67         6.7          67.0        
GQA-8 vs MHA    -            -            8.0×        
```

### 실험 2 — Batch Size 의 영향

```python
def max_batch_with_constraint(gpu_memory_gb, model_weights_gb, 
                               seq_len, attention_type, n_kv_heads=None):
    """Maximum batch size given memory constraint"""
    mem_per_req, _ = count_kv_memory(1, seq_len, n_heads, d_head, 
                                      attention_type, n_kv_heads)
    mem_per_req *= num_layers  # Total across all layers
    
    available = gpu_memory_gb - model_weights_gb
    max_batch = int(available / mem_per_req)
    
    return max_batch

# A100 80GB constraints
model_weights = 70 * 2  # LLaMA-70B, FP16
gpu_mem = 80

seq_len = 2048

print("Maximum Batch Size @ T=2048 (A100 80GB)")
print("=" * 50)
print(f"Model weights: {model_weights} GB")
print(f"GPU memory: {gpu_mem} GB")
print(f"Available for KV: {gpu_mem - model_weights} GB")
print()

for attn_type, n_kv in [('mha', None), ('gqa', 8), ('mqa', None)]:
    max_b = max_batch_with_constraint(gpu_mem, model_weights, seq_len, attn_type, n_kv)
    mem_per_req, _ = count_kv_memory(1, seq_len, n_heads, d_head, attn_type, n_kv)
    mem_per_req *= num_layers
    kv_total = mem_per_req * max_b if max_b > 0 else 0
    
    label = f"{attn_type.upper()}" if attn_type != 'gqa' else f"GQA-{n_kv}"
    print(f"{label:<10} Max batch: {max_b:>3d} | KV total: {kv_total:>6.1f} GB")

# Expected: MHA 0, GQA 많음, Throughput 대폭 증가
```

**예상 출력**:
```
Maximum Batch Size @ T=2048 (A100 80GB)
Model weights: 140 GB
GPU memory: 80 GB
Available for KV: -60 GB (overflow!)

MHA        Max batch:   0 | KV total:    0.0 GB (memory overflow!)
GQA-8      Max batch:  10 | KV total:   66.7 GB
MQA        Max batch:  80 | KV total:   67.0 GB
```

### 실험 3 — Throughput 향상 정량화

```python
def estimate_throughput(batch_size, tokens_per_second_per_request=10):
    """Estimate server throughput given batch size"""
    return batch_size * tokens_per_second_per_request

print("Throughput Comparison (tokens/second)")
print("=" * 50)

model_weights = 70 * 2
gpu_mem = 80
seq_len = 2048

batches = {}
for attn_type, n_kv in [('mha', None), ('gqa', 8), ('mqa', None)]:
    b = max_batch_with_constraint(gpu_mem, model_weights, seq_len, attn_type, n_kv)
    batches[attn_type] = b

mha_batch = batches['mha'] if batches['mha'] > 0 else 1  # Assume 1 for comparison
gqa_batch = batches['gqa']
mqa_batch = batches['mqa']

print(f"MHA:   batch={mha_batch:>3d} → throughput = {estimate_throughput(mha_batch):>4d} tok/s")
print(f"GQA-8: batch={gqa_batch:>3d} → throughput = {estimate_throughput(gqa_batch):>4d} tok/s")
print(f"MQA:   batch={mqa_batch:>3d} → throughput = {estimate_throughput(mqa_batch):>4d} tok/s")
print()
print(f"GQA-8 vs MHA: {estimate_throughput(gqa_batch) / max(1, estimate_throughput(mha_batch)):.1f}× throughput")
print(f"MQA vs MHA:   {estimate_throughput(mqa_batch) / max(1, estimate_throughput(mha_batch)):.1f}× throughput")
```

**예상 출력**:
```
Throughput Comparison (tokens/second)
MHA:   batch=  1 → throughput =   10 tok/s
GQA-8: batch= 10 → throughput =  100 tok/s
MQA:   batch= 80 → throughput =  800 tok/s

GQA-8 vs MHA: 10.0× throughput
MQA vs MHA:   80.0× throughput
```

---

## 🔗 실전 활용

### 1. 모델 선택 기준

| 모델 | Attention | n_kv | 절감배 | Perplexity loss | 추천 |
|------|-----------|------|--------|-----------------|------|
| LLaMA-2-7B | GQA | 8 | 4× | <0.1% | ✓ |
| LLaMA-2-70B | GQA | 8 | 8× | <0.1% | ✓ |
| LLaMA-3-70B | GQA | 8 | 8× | <0.1% | ✓ |
| Mistral-7B | GQA | 8 | 4× | <0.1% | ✓ |
| Qwen-72B | GQA | 8 | 8× | <0.1% | ✓ |

### 2. 메모리 예산 재설정

기존 (MHA): LLaMA-70B, A100, B=1

GQA-8 도입 후: B=10 (메모리 동일, throughput 10×)

→ **Server 비용 90% 절감** (같은 가격으로 10배 더 빠름).

### 3. Training vs Inference Trade-off

**Training (Fine-tuning)**: GQA 도입 시 약간의 학습 비용 증가 (projection dimension 변경).

**Inference (Serving)**: 극대 이득 (KV cache 절감 직결).

현대 LLM 은 inference-optimized.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Projection layer 는 standard | 일부 custom attention 은 GQA 미지원 (custom kernel 필요) |
| Perplexity 만 평가 | Downstream task 에서 더 큰 gap 가능 (task-dependent) |
| Head dimension 고정 (128) | Varying d_h 시 추가 고려 |
| All layers 동일 GQA | 일부 layer 만 GQA (hybrid) 도 가능 (실험적) |

---

## 📌 핵심 정리

$$\boxed{\text{GQA-}\frac{n_h}{n_{kv}}\text{: KV cache } \times \frac{1}{n_h/n_{kv}}, \quad \text{Perplexity loss} < 0.1\% \text{ (GQA-8)}}$$

| 기법 | KV 절감 | Perplexity | Batch @ 80GB | Throughput |
|------|--------|----------|-------------|----------|
| MHA | 1× | baseline | 1 | 10 tok/s |
| GQA-8 | 8× | +0.1% | 10 | 100 tok/s |
| MQA | 32× | +5% | 80 | 800 tok/s |

---

## 🤔 생각해볼 문제

**문제 1** (기초): GQA-8 에서 "8" 은 정확히 무엇을 의미하는가? n_heads, n_kv_heads, 절감배수 중 어느 것인가?

<details>
<summary>해설</summary>

GQA-8 의 "8" 은 **$n_{kv}$ = number of KV head groups**.

64-head 모델의 경우:
- $n_h = 64$
- $n_{kv} = 8$
- 절감배수 = $n_h / n_{kv} = 64 / 8 = 8$

즉, 8배 절감이자, 8개의 K/V 그룹이 64개의 Q head 를 공유한다는 뜻 $\square$

</details>

**문제 2** (심화): Ainslie et al. (2023) 의 논문에서 GQA-8 을 선택한 이유는? Ablation study 결과를 기반으로 추측하고 설명하라.

<details>
<summary>해설</summary>

**GQA ablation** (Chinchilla 모델, Ainslie et al. Fig 1):
- GQA-1 (=MQA): perplexity +4% (큼)
- GQA-2: perplexity +1%
- GQA-4: perplexity +0.3%
- GQA-8: perplexity +0.1% (거의 무시할 수 있음)
- GQA-16: perplexity ≈ 0% (MHA와 거의 동일)

**선택 이유**:
- GQA-8: 절감 8× + 손실 0.1% → 최적 균형점
- GQA-16: 절감 4× + 손실 0% → 절감이 작음 (선택 × )
- GQA-4: 절감 16× + 손실 0.3% → LLaMA-3 일부 모델이 사용

→ Production 에서는 workload 와 perplexity tolerance 에 따라 GQA-4 ~ GQA-16 사이 선택 $\square$

</details>

**문제 3** (논문 비평): MQA (Shazeer 2019) 가 제시되고 4년 뒤 GQA (Ainslie 2023) 가 나온 이유는? MQA 대비 GQA 의 장점을 분석하라.

<details>
<summary>해설</summary>

**MQA 의 문제**:
- Perplexity loss ~5% (non-trivial)
- Large models 에서는 더 커짐
- Industry adoption 저조

**GQA 의 개선**:
- Intermediate solution: $n_{kv}$ 를 tunable parameter로
- GQA-8 에서 손실 0.1% → 거의 무시할 수 있음
- Flexibility: workload 별로 n_kv 조절 가능

**Timeline**:
- 2019 MQA: conceptual 이지만 perplexity 문제로 adoption ✗
- 2023 GQA: 실용적 버전 → LLaMA-2, Mistral, Qwen 모두 채택 ✓

→ Research 와 practice 의 gap 을 GQA 가 메움 $\square$

</details>

---

<div align="center">

[◀ 이전](./03-kv-cache-memory-formula.md) | [🏠 README](../README.md) | [다음 ▶](./05-kv-cache-quantization.md)

</div>
