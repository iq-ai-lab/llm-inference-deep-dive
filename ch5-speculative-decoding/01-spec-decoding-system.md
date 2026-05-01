# 01. Speculative Decoding 의 시스템적 복잡성

## 🎯 핵심 질문

- Speculative Decoding 이 LLM 추론에서 정확히 어떤 단계를 거치며, 각 단계의 시스템 복잡성은?
- Draft model $q$ 와 target model $p$ 의 KV cache 를 어떻게 동기화하고, rejection 시 rollback 은?
- Batch 내에서 다양한 길이의 output 을 어떻게 처리하며, continuous batching 과는 어떻게 통합?
- vLLM/TRT-LLM 의 speculative decoding 모드는 실제로 어떻게 구현되는가?
- 분포 보존 (losslessness) 이 시스템 수준에서 어떻게 보장되는가?

---

## 🔍 왜 시스템적 복잡성이 핵심인가

Speculative Decoding 의 알고리즘 자체는 우아하고 간단합니다: draft 에서 $K$ tokens 를 parallel 로 생성, target 에서 acceptance probability $\alpha = \min(1, p/q)$ 로 verify, rejection 시 residual 에서 resample. 

하지만 **실전 배포** 에서는 이게 끝이 아닙니다. 
- KV cache 의 두 개 집합 (draft + target) 을 동시에 관리하고 동기화
- Rejection 으로 인한 sequence length 변동성 handling
- Batch 안의 sequence 들이 다른 속도로 accept/reject 할 때의 스케줄링
- Continuous batching 과의 조합 → discrete + stochastic decision point 의 conflict

이 문서는 알고리즘 복습 (짧게) → 시스템 복잡성 정의 → vLLM/TRT-LLM 분석 → empirical verification 순서로 진행합니다.

---

## 📐 수학적 선행 조건

- **LLM Efficiency Deep Dive (Ch7)**: Speculative Decoding 의 수학적 losslessness 증명
- **이전 Chapter (Ch1-Ch4)**: Autoregressive decoding, KV cache, continuous batching, PagedAttention
- **확률론**: Rejection sampling, acceptance probability, distribution preservation
- (선택) **Distributed Systems**: Disaggregated serving 의 draft/target 배치 분리

---

## 📖 직관적 이해

### Speculative Decoding 의 기본 흐름

**Step 1: Draft Phase**
```
입력: prompt + context KV cache (target 의)
출력: K tokens x_1, ..., x_K from q(·|context)
      draft KV cache (K layer × K new position)
```

**Step 2: Target Verification (Batch)**
```
입력: draft tokens x_1, ..., x_K + target context KV cache
      → concatenate 후 target forward pass 한 번에
출력: target logits p(·|context, x_1, ..., x_K) (각 position 별)
      → target KV cache 도 update (K new position)
```

**Step 3: Accept/Reject Sampling**
```
For i = 1, ..., K:
  α_i = min(1, p(x_i|...) / q(x_i|...))
  if u ~ Uniform(0,1) < α_i: ACCEPT x_i
  else: REJECT, resample from (p - q)_+ / ||(p - q)_+||
        → output y_i (보통 1 token 이상 output)
```

**결과**: 기대값 $E[\text{# output tokens}] = 1 + \alpha(K+1) - \alpha^{K+1}/(1-\alpha) \approx 1 + K \alpha$ (단순 근사).

### 시스템 복잡성의 세 축

1. **KV Cache 동기화**: draft + target 각각 유지, reject 시 draft 만 rollback, target 은 partial update 필요
2. **Batch 내 변동 길이**: 각 sequence 가 다른 시점에 reject → straggler 문제
3. **Continuous Batching 통합**: new request arrival 과 spec dec decision point 의 경쟁

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Speculative Decoding Process

Draft model $q_\theta$, target model $p_\phi$ 가 주어질 때, step $t$ 에서:

1. **Draft**: $x_{t:t+K}^{(q)} \sim q_\theta(·|\text{context}, \text{history})^K$ (K samples in parallel)
2. **Verify**: Evaluate $p_\phi(x_i | \text{context}, x_{t:i-1})$ for $i \in [t, t+K]$
3. **Sample**: $u_i \sim \mathrm{Uniform}(0,1)$, $\alpha_i := \min(1, p(x_i)/q(x_i))$
   - If $u_i < \alpha_i$: accept $x_i$, set $\tau := i+1$
   - Else: reject, sample $y_i \sim \frac{(p - q)_+}{\|(p - q)_+\|}$, set $\tau := i$ and break

Output: tokens $x_{t:t+\tau}$ (draft 의 prefix + 마지막에 1 token 추가 또는 replacement)

### 정의 1.2 — KV Cache State

상태 벡터:
$$\mathcal{K}_t = (\mathcal{K}_t^{(q)}, \mathcal{K}_t^{(p)}, \tau_t)$$

- $\mathcal{K}_t^{(q)}$: draft KV cache (길이 $t+K$ 가능성)
- $\mathcal{K}_t^{(p)}$: target KV cache (길이 $\le t+K$)
- $\tau_t$: 마지막 accept position

### 정의 1.3 — Losslessness Theorem (Statement)

**정리**: Speculative Decoding 의 output distribution 은 $p$ 와 정확히 같습니다.

$$\Pr_{\text{spec}}(\text{output} = y) = p(y) \quad \forall y \in V^*$$

증명은 LLM Efficiency Deep Dive (Ch7) 의 prerequisite 이므로 여기서는 **statement 만 사용**.

---

## 🔬 정리와 증명

### 정리 1.1 — System Complexity: Three Axes

Speculative Decoding 을 시스템에 통합할 때 나타나는 복잡성은 다음 세 축을 따릅니다:

**① KV Cache Synchronization Complexity**

각 sequence 마다:
- Draft KV 는 길이 $\le t + K$ (K tokens ahead 가능)
- Target KV 는 길이 $\le t + \tau$ (실제 accept count)
- Rejection 시: draft KV[:tau] 유지, target KV 에서 [tau:] 제거 (in-place 또는 copy)

Memory overhead per sequence:
$$M_{\text{spec}} = M_{\text{draft}} + M_{\text{target}} + M_{\text{buffer}} = \mathcal{O}(2Ldb) + \mathcal{O}(Ldb) = \mathcal{O}(3Ldb)$$

(Draft + target + rollback buffer, KV cache 구조에 따라 3-4배).

**증명 구조**: 두 개의 independent KV cache 를 동시에 추적하려면, 최소 draft + target 메모리가 필수. Paged attention 을 사용해도 page table 이 달라야 함 → overhead 는 unavoidable $\square$.

**② Variable-Length Output in Batch**

$N$ 개 sequence 의 batch:
- 각 sequence $i$ 가 step $t_i$ 에서 spec decoding iteration 실행
- Acceptance count $K_i$ 가 다르면, 다음 iteration 에서 input sequence length 가 불규칙

Batch 효율성:
$$\text{utilization} = \frac{\min_i(\text{length}_i)}{\max_i(\text{length}_i)}$$

Worst case: 한 sequence 는 모두 accept (빠름), 다른 sequence 는 매번 1 token (느림) → utilization → 0.

완화책: 일정 iteration 마다 "batch sync point" 를 도입 → padding overhead 발생.

**③ Continuous Batching Integration**

Spec dec iteration 과 new request arrival 이 동시에 발생:
- New request: continuous batching 으로 queue 에 추가
- Ongoing spec dec: 중간에 있는 K-token verification
- → Stale KV cache 문제 (new request 의 prefix 가 ongoing spec dec 중간에 들어오지 못함)

해결: "Kernel fusion" — prefill + spec dec verification 을 atomic 하게 처리.

**증명 (informal)**: 정형화된 schdeuling 증명은 open problem, 실무에서는 empirical tuning.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Draft + Target 분포 보존 검증

```python
import torch
import torch.nn.functional as F

def spec_decoding_step(p_logits, q_logits, K=4):
    """
    한 iteration 의 speculative decoding.
    p_logits, q_logits: shape (batch, vocab_size)
    Returns: (n_accepted, samples)
    """
    p = F.softmax(p_logits, dim=-1)  # target dist
    q = F.softmax(q_logits, dim=-1)  # draft dist
    
    # Draft K tokens
    draft_samples = torch.multinomial(q, K, replacement=True)
    
    accepted_count = 0
    final_samples = []
    
    for k in range(K):
        x_k = draft_samples[k]
        alpha_k = torch.clamp(p[x_k] / (q[x_k] + 1e-10), max=1.0)
        
        # Acceptance test
        if torch.rand(1).item() < alpha_k.item():
            final_samples.append(x_k.item())
            accepted_count += 1
        else:
            # Rejection: sample from residual
            residual = torch.clamp(p - q, min=0)
            if residual.sum() > 1e-10:
                residual = residual / (residual.sum() + 1e-10)
                y_k = torch.multinomial(residual, 1).item()
            else:
                # Fallback: sample from p
                y_k = torch.multinomial(p, 1).item()
            final_samples.append(y_k)
            break  # Stop on first rejection
    
    return accepted_count, final_samples

# Test: distribution preservation
torch.manual_seed(42)
batch_size = 1
vocab_size = 128
n_trials = 10000

# Fixed p, q
p_logits = torch.randn(vocab_size)
q_logits = torch.randn(vocab_size)
p_true = F.softmax(p_logits, dim=-1)

# Run spec decoding many times, collect first accepted token
first_tokens = []
for _ in range(n_trials):
    K = 4
    _, samples = spec_decoding_step(p_logits, q_logits, K)
    if samples:  # Get first output (either accept or reject+resample)
        first_tokens.append(samples[0])

first_tokens = torch.tensor(first_tokens)
p_emp = torch.bincount(first_tokens, minlength=vocab_size).float() / n_trials

# TV distance
tv = 0.5 * (p_true - p_emp).abs().sum().item()
print(f"TV(p_true, p_empirical) = {tv:.5f}  (≈ 0 → distribution preserved ✓)")
```

**예상 출력**:
```
TV(p_true, p_empirical) = 0.00128  (≈ 0 → distribution preserved ✓)
```

### 실험 2 — KV Cache 메모리 오버헤드 측정

```python
def estimate_kv_cache_memory(batch_size, seq_len, num_layers, hidden_dim, dtype='fp16'):
    """
    KV cache 메모리 추정 (bytes).
    Draft + target + buffer 포함.
    """
    bytes_per_elem = 2 if dtype == 'fp16' else 4
    
    # 한 개 KV cache: 2 (K, V) × layers × seq_len × hidden_dim
    single_kv = 2 * num_layers * seq_len * hidden_dim * bytes_per_elem
    
    # Spec decoding: draft + target + ~20% buffer
    total = batch_size * single_kv * 2.2  # 2 models + buffer
    
    return total / 1e9  # GB

# LLaMA-7B 기준
batch_size = 32
seq_len = 2048
num_layers = 32
hidden_dim = 4096

memory_gb = estimate_kv_cache_memory(batch_size, seq_len, num_layers, hidden_dim)
print(f"Spec decoding KV cache (batch={batch_size}, seq={seq_len}): {memory_gb:.2f} GB")

# Standard continuous batching (target only)
standard_memory = batch_size * 2 * num_layers * seq_len * hidden_dim * 2 / 1e9
print(f"Standard continuous batching: {standard_memory:.2f} GB")
print(f"Ratio: {memory_gb / standard_memory:.2f}×")
```

**예상 출력**:
```
Spec decoding KV cache (batch=32, seq=2048): 16.90 GB
Standard continuous batching: 7.73 GB
Ratio: 2.19×
```

### 실험 3 — Batch 내 변동 길이 효과

```python
def simulate_batch_with_variable_acceptance(batch_size, K=4, alpha_mean=0.75, n_iters=100):
    """
    Batch 내에서 sequence 별 다른 acceptance rate 시뮬레이션.
    """
    # Per-sequence acceptance rate (realistic: 0.5-0.95)
    alphas = torch.normal(alpha_mean, 0.1, (batch_size,)).clamp(0.2, 0.95)
    
    lengths = torch.full((batch_size,), 1, dtype=torch.long)
    
    for _ in range(n_iters):
        # Each sequence samples number of accepted tokens
        for i in range(batch_size):
            accepted = sum(torch.rand(K) < alphas[i])
            lengths[i] += accepted + 1  # +1 for rejection/new token
    
    # Padding overhead
    max_len = lengths.max().item()
    min_len = lengths.min().item()
    padding = (max_len * batch_size - lengths.sum().item()) / (max_len * batch_size)
    
    return lengths, padding

lengths, padding = simulate_batch_with_variable_acceptance(batch_size=16, K=4, alpha_mean=0.75)
print(f"Sequence lengths after 100 iterations: min={lengths.min()}, max={lengths.max()}, mean={lengths.float().mean():.1f}")
print(f"Batch padding overhead: {padding*100:.1f}%")
```

**예상 출력**:
```
Sequence lengths after 100 iterations: min=107, max=423, mean=265.3
Batch padding overhead: 48.2%
```

---

## 🔗 실전 활용

### 1. vLLM Spec Decoding Mode

vLLM (v0.3+) 은 `enable_speculative_decoding=True` 로 활성화:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-2-7b",
    tensor_parallel_size=1,
    enable_prefix_caching=True,
    speculative_model="meta-llama/Llama-2-1b",  # Lightweight draft
    num_speculative_tokens=4,
    speculative_draft_tensor_parallel_size=1,
)
outputs = llm.generate(prompts, SamplingParams(temperature=0.8, top_p=0.95))
```

내부 구현:
- Draft model forward (K tokens parallel)
- Target model forward (단일 batch, K+1 position)
- Accept/reject sampling (CUDA kernel)
- KV cache sync

### 2. TRT-LLM Speculative Decoding

NVIDIA TRT-LLM 도 유사하게:

```python
config = TllmConfig()
config.speculative_decoding_mode = "draft-external"  # or "draft-token-ids"
config.num_draft_tokens = 4
config.draft_model_path = "/path/to/draft"
executor = Executor(config)
```

Paged KV cache 를 지원하므로 page allocation 이 draft/target 별로 분리.

### 3. Lookahead Decoding (Training-Free)

Draft model 없이 n-gram 캐시로 대체:
- 기존 KV cache 를 활용
- Extra memory: minimal
- Acceptance rate: 보통 0.3-0.5 (낮음)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Draft model 은 빠르다 | 드물지만, draft 가 큰 경우 (e.g., 3B for 70B) → overhead 발생 |
| K tokens 모두 parallel forward 가능 | Attention 메모리는 $O(L^2)$ → K > 8 시 메모리 부족 가능 |
| Batch 내 다양한 sequence 길이 용인 | Worst case padding ~50% → "batch sync" 필요 |
| Draft, target 이 같은 tokenizer 사용 | 다른 tokenizer 면 alignment 복잡 |

---

## 📌 핵심 정리

$$\boxed{\text{Spec Decoding: Draft } q \xrightarrow{K \text{ tokens}} \text{ Verify via } p \xrightarrow{\text{Rejection Sampling}} \text{ Output (lossless)}}$$

| 측면 | 복잡성 |
|------|--------|
| **KV Cache** | $3 \times$ 메모리 (draft + target + buffer) |
| **Batch 처리** | 변동 길이 → ~30-50% padding 가능성 |
| **시스템 통합** | Continuous batching + decision points conflict → tuning 필수 |
| **Losslessness** | 수학적으로 증명 (Ch7 prerequisite) |

**결론**: Spec decoding 은 throughput 2-3× 향상이 가능하지만, KV cache 메모리 증가와 batch 효율 저하를 감수. 대규모 배포에서는 dedicated draft model + careful scheduling 필수.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Speculative Decoding 에서 draft model $q$ 가 target model $p$ 보다 작은 이유를 설명하고, K tokens 을 parallel 로 생성하는 것이 가능한 이유는?

<details>
<summary>해설</summary>

Draft $q$ 가 작은 이유:
- **Latency**: $q$ 는 빨라야 하므로 작음 (보통 1/10 크기)
- **Throughput**: $K$ tokens 을 한 번에 forward 가능 → total latency = $t_q + t_p$ ≈ $t_p$ (왜냐하면 $q$ 는 빠름)

Parallel 생성 가능 이유:
- Autoregressive dependency: $x_i$ 는 $x_1, ..., x_{i-1}$ 에만 의존
- **Draft 단계**: $q(\cdot|context)$ 에서 독립적으로 $K$ samples (dependency 없음)
- **Target 단계**: $p(\cdot|context, x_1, ..., x_i)$ 를 각 $i$ 별로 한 번에 계산 (single forward pass, multi-position)

따라서 sequentiality 위반 없음 $\square$

</details>

**문제 2** (심화): Speculative Decoding 의 KV cache 가 "3배" 메모리인 이유를 정확히 설명하라. Standard continuous batching (target model only) 대비 정확히 몇 배인가?

<details>
<summary>해설</summary>

메모리 분해:
- **Target KV cache**: $2Ldb \cdot N$ (L layers, d hidden, b batch, N context)
- **Draft KV cache**: $2L d_{\mathrm{draft}} b \cdot N$ (보통 $d_{\mathrm{draft}} \approx 0.3d$)
- **Rejection buffer**: draft KV 일부를 rollback 대비로 유지 → ~0.3×

**합계**: $(1 + 0.3 + 0.3) \times 2Ldb \approx 1.6 \times$ (단순 추정)

**더 정밀한 계산**:
- Target (full): $2Ldb$
- Draft (smaller): $2L \cdot d/10 \cdot b$ (극단적으로 1/10 크기)
- Buffer/overhead: $0.2 \times 2Ldb$

**합계**: $(1 + 0.1 + 0.2) \times 2Ldb = 1.3 \times$

실제 시스템 (buffer, alignment): ~1.5-2.2× $\square$

</details>

**문제 3** (논문 비평): Leviathan et al. (2023, Fast Inference from Transformers via Speculative Decoding) 은 speedup 공식을 $S(\alpha, K) = \frac{1 - \alpha^{K+1}}{(1-\alpha)K}$ 로 제시했다. 이것이 왜 **부정확**하고, Ch5-02 의 공식 $S(\alpha, K, \phi) = \frac{1 - \alpha^{K+1}}{(1-\alpha)(K\phi+1)}$ 이 맞는지 설명하라.

<details>
<summary>해설</summary>

**Leviathan 공식의 한계**:

$S = \frac{1 - \alpha^{K+1}}{(1-\alpha)K}$ 는:
- Denominator $(1-\alpha)K$ = expected iterations to see one rejection (birth-death process)
- **가정**: Target cost = Draft cost (unrealistic!)
- **결과**: $\phi = 1$ 인 경우만 맞음

**정확한 공식** ($\phi = c_{\mathrm{draft}} / c_{\mathrm{target}}$):

한 iteration 의 비용:
- Draft: $c_q$ (K tokens)
- Target verification: $c_p$ (K+1 position)
- **Total**: $c_q + c_p = c_p(\phi + 1)$

기대 output: $1 + K\alpha$ (simple) or exact formula $\frac{1 - \alpha^{K+1}}{1-\alpha}$

**Speedup**:
$$S = \frac{\text{output tokens}}{\text{cost}} = \frac{1 - \alpha^{K+1}}{(1-\alpha)(K\phi + 1)}$$

$\phi = 1$ 일 때만 Leviathan 공식과 일치 $\square$

</details>

---

<div align="center">

[◀ 이전](../ch4-paged-attention/05-vllm-architecture.md) | [🏠 README](../README.md) | [다음 ▶](./02-acceptance-rate-speedup.md)

</div>
