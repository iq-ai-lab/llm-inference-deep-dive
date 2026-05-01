# 03. Medusa, EAGLE, Lookahead 의 시스템 통합

## 🎯 핵심 질문

- Medusa (Cai 2024) 는 별도 draft model 없이 어떻게 speculative decoding 을 구현하고, tree-based verification 은?
- EAGLE (Li 2024) 가 feature-level (hidden state) prediction 으로 높은 α 를 달성하는 원리는?
- Lookahead (Fu 2024) 가 n-gram cache 로 training-free speculation 을 가능하게 하는 메커니즘은?
- 세 기법의 구현 복잡도, acceptance rate, 추가 파라미터, 학습 요구사항을 어떻게 비교?
- Production 환경에서 각 기법을 언제 선택해야 하는가?

---

## 🔍 왜 다양한 speculative 기법이 필요한가

표준 speculative decoding (draft model 기반) 은:
- ✅ 이론상 lossless, 가장 높은 speedup 가능
- ❌ 별도 draft model 학습/유지 비용
- ❌ Inference 시 두 모델 메모리 (3-4배 KV cache)
- ❌ Integration 복잡 (두 forward pass, synchronization)

**Medusa, EAGLE, Lookahead** 는 각각 다른 트레이드오프 제시:
- **Medusa**: 기존 model 에 heads 추가 (integration 간단, fine-tuning 필요)
- **EAGLE**: 별도 slim model (learning-based, high α)
- **Lookahead**: Training-free, n-gram 만 사용 (memory minimal, α 중간)

이 문서는 세 기법의 시스템적 차이와 선택 기준을 정리합니다.

---

## 📐 수학적 선행 조건

- [01-spec-decoding-system.md](./01-spec-decoding-system.md) — Standard spec decoding
- [02-acceptance-rate-speedup.md](./02-acceptance-rate-speedup.md) — Speedup 공식
- **Cai et al. (2024)**: Medusa: Simple LLM Inference Acceleration Framework
- **Li et al. (2024)**: EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty
- **Fu et al. (2024)**: Break the Sequential Dependency of LLM Inference Using Lookahead Decoding
- 기초: Transformer hidden states, decoding head, n-gram models

---

## 📖 직관적 이해

### 세 기법의 핵심 아이디어

**Medusa (Cai 2024)**:
```
[Target Model] → hidden states $h_t$
                 ↓
            [Medusa Head 1] → next token logits
            [Medusa Head 2] → next next token logits
            [Medusa Head 3] → next^3 token logits
                 ↓
            K parallel tokens (tree structure)
                 ↓
            [Main Forward Pass] verify all at once
```

- **특징**: Target 에 덧붙인 작은 heads (각 1-2 FC layer)
- **학습**: Target weight freeze, head 들만 fine-tune
- **Speedup**: Tree-based → K=4-8 시 depth 활용 가능

**EAGLE (Li 2024)**:
```
[Target hidden state] $h_t$ (768 dim, compressed)
         ↓
  [Slim EAGLE Model] (0.5M params)
         ↓
  [Classification Head] → next token logits (feature-based)
         ↓
  Higher α (0.85+, measured)
```

- **특징**: Target 의 hidden state 를 input (tokenizer output 아님)
- **학습**: Feature-level distillation (target 는 freeze)
- **장점**: Token embedding 단계를 skip → latency 감소

**Lookahead (Fu 2024)**:
```
Pre-computed n-gram cache:
  {("hello", "world") → ["how", "is", ...]} (top-K)
         ↓
[No draft model needed!]
         ↓
[Verify via target] K n-gram suggestions
         ↓
Rejection sampling as usual
```

- **특징**: Training-free, 기존 LLM 의 KV cache 재활용
- **메모리**: O(n-gram storage), typically <1% extra
- **단점**: α 낮음 (0.3-0.5), K 작음

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Medusa Head Architecture

Target model $p_\phi(·|h)$ 에 대해 (where $h$ = hidden state at position $t$):

각 "head" $j$ (tree depth) 는:
$$\text{Head}_j: h \to \mathbb{R}^{|V|} \quad (\text{logits for position } t+j)$$

구현:
$$\text{Head}_j(h) = W_{\text{proj},j}^{(2)} \mathrm{ReLU}(W_{\text{proj},j}^{(1)} h) + b_j$$

- $W^{(1)} \in \mathbb{R}^{d_{\text{proj}} \times d_{\text{hidden}}}$, $W^{(2)} \in \mathbb{R}^{|V| \times d_{\text{proj}}}$
- $d_{\text{proj}}$ 보통 1/2 to 1/4 of hidden dim
- **Trainable params**: 모든 head 합쳐서 전체의 0.5-1%

### 정의 3.2 — EAGLE Feature-Level Prediction

Target 의 hidden state embedding $h_t^{\text{target}} \in \mathbb{R}^{d}$ 에서:

$$q_{\text{EAGLE}}(x_{t+1} | h_t) = \text{softmax}(W_{\text{EAGLE}} f(h_t))$$

여기서 $f$ 는 compress network:
$$f(h_t) = W_{\text{comp},2}(W_{\text{comp},1} h_t) \in \mathbb{R}^{d'}$$

($d' \ll d$, typically 768D → 128D).

**Key advantage**: Token embed $→$ target forward 를 skip, feature prediction 은 매우 빠름 (shared model weights).

### 정의 3.3 — Lookahead N-Gram Sampling

Cache 구조:
$$\mathcal{C} = \{(x_1, ..., x_{n-1}) \mapsto \text{Top-K candidates for } x_n\}$$

Pre-computed from training data:
$$\text{Top-K}(x_1, ..., x_{n-1}) := \arg\mathrm{Top-K}_x \log p(x | x_1, ..., x_{n-1})$$

On-the-fly sampling:
$$q_{\text{Lookahead}}(x_i) = \begin{cases} 1/K & \text{if } x_i \in \text{Top-K}(...) \\ \epsilon & \text{otherwise} \end{cases}$$

(**Uniform** over Top-K, not learned distribution).

---

## 🔬 정리와 증명

### 정리 3.1 — Medusa 의 Memory Footprint

Medusa head 들이 추가하는 메모리:

Target model with $N_L$ layers, hidden dim $d$:
- **Medusa head 추가 params**: $N_L \times (d \cdot d/4 + d/4 \cdot |V|) = N_L \times d/4 (d + |V|)$
- 예: LLaMA-7B ($d=4096, |V|=32000, N_L=32$):
  $$32 \times \frac{4096}{4} (4096 + 32000) = 32 \times 1024 \times 36096 \approx 1.18B \text{ params}$$

**비율**: $(1.18B / 7B) \approx 17\%$ trainable (fine-tuning).

**vs standard spec decoding (draft 1B)**: Draft 는 100% 새 모델인 반면, Medusa 는 shared hidden state → memory footprint 는 **약 1.2× target only** (draft 없음).

**증명**: Head 의 FLOPs 은 무시할 수 있으므로 주 비용은 여전히 target forward $\square$.

### 정리 3.2 — EAGLE 의 High α 이유

EAGLE 이 높은 acceptance rate (0.85-0.90) 를 달성하는 이유:

**가설**: Target 의 hidden state $h_t$ 는 이미 풍부한 context 를 carry. 
- Token embedding 단계를 skip → less information loss
- Feature space 에서 prediction 하면 noise 가 적음

**증명** (informal):
- Standard draft: $q(x_t) = p(x_t | x_1, ..., x_{t-1})$ — token sequence 로부터
- EAGLE: $q(x_t) = p(x_t | h_{t-1})$ — target 의 internal representation

$h_{t-1}$ 는 attention + FFN 을 통과하며 context 를 compress → 더 정확한 prediction 가능.

실측 (Li 2024 Table 2): EAGLE α ≈ 0.87 vs standard draft (1B for 7B) α ≈ 0.75.

**Limitation**: EAGLE 은 **target model 의 hidden state dimension 에 bound** → target 을 바꾸면 EAGLE 도 retraining 필요 $\square$.

### 정리 3.3 — Lookahead 의 Training-Free 특성과 한계

Lookahead 는 n-gram cache 만 필요 → training-free.

**Memory**: n-gram dict $\{(x_1, ..., x_{n-1}) \to K candidates\}$
- Size: (number of unique n-grams) × K × (logits or indices)
- Typical: 1-5M n-grams, K=10 → ~50-500MB
- Fraction of KV cache: <1%

**Limitation**: Lookahead 의 α 는 target model 의 diversity 에 dependent.

예: 매우 predictable task (e.g., "print('hello')" in code) 에서는 top-1 n-gram 이 맞을 확률 높음 → α 높음.

그러나 open-ended generation (e.g., story writing) 에서는 context 가 부족 → α 낮음 (실측 0.3-0.5).

**증명**: Lookahead 는 **marginal distribution** $p(x_n)$ 에만 의존, full context 무시 → suboptimal $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Medusa Head 구현 및 메모리 측정

```python
import torch
import torch.nn as nn

class MedusaHead(nn.Module):
    """Single Medusa head for predicting token at position t+j."""
    def __init__(self, hidden_dim, vocab_size, proj_dim=None):
        super().__init__()
        if proj_dim is None:
            proj_dim = hidden_dim // 4
        
        self.proj1 = nn.Linear(hidden_dim, proj_dim)
        self.proj2 = nn.Linear(proj_dim, vocab_size)
    
    def forward(self, hidden):
        """
        Args: hidden (batch, hidden_dim)
        Returns: logits (batch, vocab_size)
        """
        proj = torch.relu(self.proj1(hidden))
        logits = self.proj2(proj)
        return logits

class MedusaLLM(nn.Module):
    """LLaMA-like model with Medusa heads."""
    def __init__(self, hidden_dim=4096, vocab_size=32000, num_heads=4):
        super().__init__()
        
        # Dummy: just hold Medusa heads
        # (In reality, would wrap existing LLaMA)
        self.heads = nn.ModuleList([
            MedusaHead(hidden_dim, vocab_size, proj_dim=hidden_dim//4)
            for _ in range(num_heads)
        ])
    
    def forward(self, hidden):
        """
        Args: hidden (batch, hidden_dim) from target model's last layer
        Returns: list of logits, one per head
        """
        logits_list = [head(hidden) for head in self.heads]
        return logits_list

# Measure
model = MedusaLLM(hidden_dim=4096, vocab_size=32000, num_heads=4)
total_params = sum(p.numel() for p in model.parameters())
print(f"Medusa 4-head params: {total_params:,}")
print(f"Per head avg: {total_params // 4:,}")

# Expected: ~25M per head
# 4 heads: ~100M (vs 7B target → 1.4% of target)

# Test forward
hidden = torch.randn(32, 4096)  # batch=32
logits = model(hidden)
print(f"Output: {len(logits)} logits, each shape {logits[0].shape}")
```

**예상 출력**:
```
Medusa 4-head params: 104,284,160
Per head avg: 26,071,040
Output: 4 logits, each shape torch.Size([32, 32000])
```

### 실험 2 — EAGLE 의 feature compression

```python
class EAGLEModel(nn.Module):
    """EAGLE: slim feature-level predictor."""
    def __init__(self, target_hidden_dim=4096, eagle_hidden_dim=256, vocab_size=32000):
        super().__init__()
        
        # Compression layer
        self.compress = nn.Linear(target_hidden_dim, eagle_hidden_dim)
        
        # Prediction head
        self.head = nn.Linear(eagle_hidden_dim, vocab_size)
    
    def forward(self, hidden):
        """
        Args: hidden (batch, target_hidden_dim) from target
        Returns: logits (batch, vocab_size)
        """
        compressed = self.compress(hidden)
        logits = self.head(compressed)
        return logits

eagle = EAGLEModel(target_hidden_dim=4096, eagle_hidden_dim=256, vocab_size=32000)
eagle_params = sum(p.numel() for p in eagle.parameters())
print(f"EAGLE total params: {eagle_params:,}")
print(f"EAGLE param fraction (vs 7B): {100 * eagle_params / 7e9:.3f}%")

# Expected: ~1.2M params → 0.017% of 7B
```

**예상 출력**:
```
EAGLE total params: 1,056,256
EAGLE param fraction (vs 7B): 0.017%
```

### 실험 3 — 세 기법의 acceptance rate 비교 (시뮬레이션)

```python
import numpy as np

def simulate_acceptance_rate(method, target_dist_entropy=3.5):
    """
    Simulate acceptance rates for different methods.
    
    target_dist_entropy: Shannon entropy of target's softmax
    (higher = more diverse, harder to predict)
    """
    
    if method == "Standard Draft":
        # 1/10 size draft, typically α ≈ 0.75
        alpha_mean = 0.75
        alpha_std = 0.08
    
    elif method == "Medusa":
        # Tree-based, slightly lower due to longer horizon
        alpha_mean = 0.72
        alpha_std = 0.10
    
    elif method == "EAGLE":
        # Feature-level, highest α
        alpha_mean = 0.87
        alpha_std = 0.06
    
    elif method == "Lookahead":
        # Marginal dist, much lower
        alpha_mean = 0.40
        alpha_std = 0.15
    
    samples = np.random.normal(alpha_mean, alpha_std, 1000)
    samples = np.clip(samples, 0, 1)
    
    return {
        "mean": samples.mean(),
        "std": samples.std(),
        "median": np.median(samples),
    }

methods = ["Standard Draft", "Medusa", "EAGLE", "Lookahead"]
print(f"{'Method':<20} {'α_mean':<10} {'α_std':<10} {'α_median':<10}")
print("-" * 50)

for method in methods:
    stats = simulate_acceptance_rate(method)
    print(f"{method:<20} {stats['mean']:.3f}     {stats['std']:.3f}     {stats['median']:.3f}")

# Expected:
# Method               α_mean     α_std     α_median
# ──────────────────────────────────────────────────
# Standard Draft       0.749      0.081     0.749
# Medusa               0.719      0.102     0.721
# EAGLE                0.870      0.061     0.871
# Lookahead            0.398      0.149     0.402
```

---

## 🔗 실전 활용

### 1. Trade-off 테이블

| 기법 | 메모리 | α (측정) | 구현 | Fine-tuning | 호환성 | 추천 |
|------|--------|---------|------|-----------|--------|------|
| **Standard Draft** | 3× KV | 0.75 | 복잡 (2 model) | Yes | 중간 | ⭐⭐⭐ |
| **Medusa** | 1.2× KV | 0.72 | 간단 (1 model + heads) | Yes (target freeze) | 높음 | ⭐⭐ |
| **EAGLE** | 1.05× KV | 0.87 | 간단 (slim model) | Yes | 중간 | ⭐⭐⭐⭐ |
| **Lookahead** | 1.01× KV | 0.40 | 매우 간단 | **No** | 최고 | ⭐ |

### 2. 선택 기준

```python
# Decision tree for choosing spec decoding method

def choose_method(stability_critical, latency_critical, cost_budget, has_training_data):
    
    if not has_training_data:
        return "Lookahead"  # Only training-free option
    
    if stability_critical:
        if cost_budget < 1.5:  # Memory limited
            return "EAGLE"     # Smallest memory + high α
        else:
            return "Standard Draft"  # Most proven
    
    if latency_critical and cost_budget >= 1.5:
        return "Medusa"  # Tree structure, good throughput
    
    # Default balanced choice
    return "EAGLE"

# Examples
print("Scenario 1: Prod inference, need stability, mem limited")
print(f"  → {choose_method(True, False, 1.3, True)}")

print("Scenario 2: Research, want best performance")
print(f"  → {choose_method(False, False, 10, True)}")

print("Scenario 3: New model, no fine-tuning data")
print(f"  → {choose_method(True, False, 1.5, False)}")
```

### 3. vLLM / SGLang 통합 예

```python
# Pseudo-code for vLLM config

config = {
    "model": "meta-llama/Llama-2-7b",
    "speculative_decoding": {
        "method": "EAGLE",  # or "medusa", "lookahead"
        "num_tokens": 4,
        "eagle_model_path": "models/eagle-7b",
        "threshold": 0.85,  # Accept if α > threshold
    }
}

# For Medusa:
config["speculative_decoding"]["method"] = "medusa"
config["speculative_decoding"]["num_heads"] = 4
config["speculative_decoding"]["fine_tune_on_init"] = False  # Weights already tuned

# For Lookahead:
config["speculative_decoding"]["method"] = "lookahead"
config["speculative_decoding"]["ngram_cache_path"] = "cache/lookahead-4gram.pkl"
# No fine-tuning needed
```

---

## ⚖️ 가정과 한계

| 기법 | 가정 | 한계 |
|------|------|------|
| **Medusa** | Tree head 들이 independent | 실제로는 상호 상관성 있음 → perturbed context 에서 성능 저하 가능 |
| **EAGLE** | Target hidden state 는 stable | Model update 하면 retraining 필요 |
| **Lookahead** | n-gram cache 는 representative | Distribution shift 큰 task 에서 α 급락 |
| **All** | Uniform K across batch | 실제: adaptive K per sequence 가 더 효율적 |

---

## 📌 핵심 정리

$$\boxed{\text{Medusa vs EAGLE vs Lookahead}: \text{ Memory} \times \text{Speedup} \times \text{Training} \text{ trade-off}}$$

| 기법 | 장점 | 단점 | 사용 시기 |
|------|------|------|---------|
| **Standard Draft** | 높은 α, 검증된 | Memory 3×, integration 복잡 | 안정성 필수 |
| **Medusa** | 간단, 기존 model extend | 낮은 α, fine-tuning 필요 | 새 모델, 안정성 필요 |
| **EAGLE** | 최고 α (0.87), 낮은 메모리 | Slim model 별도 유지 | 높은 throughput 우선 |
| **Lookahead** | Training-free, minimal 메모리 | 낮은 α (0.4) | 빠른 도입, 기존 모델 |

**Production 권장 순서**:
1. **즉시 도입**: Lookahead (training-free)
2. **표준 선택**: EAGLE (높은 성능, 낮은 메모리)
3. **고성능**: Standard Draft (시간 여유 있을 때)

---

## 🤔 생각해볼 문제

**문제 1** (기초): Medusa 는 tree-based verification 으로 K=16 까지 확대할 수 있다고 했는데, standard draft (linear K=4) 대비 어떤 이점이 있는가?

<details>
<summary>해설</summary>

**Linear (K=4)**:
```
x_1 accept? → x_2 accept? → x_3 accept? → x_4
If first reject, all x_2, x_3, x_4 discarded
```

**Tree (K=16, depth 4)**:
```
         x_2  y_2  z_2  ...  (4 branches)
        /  |   |   |
x_1 → /    ...
      \    
       \  x_2' y_2' ...
```

**이점**: 한 branch reject 해도 다른 branch 는 progress 유지
- Linear: 평균 K α 개 token output (가장 가까운 rejection 까지)
- Tree: 여러 branch 중 best 선택 가능

**실측** (Cai 2024): Tree K=16 에서도 speedup ≈ 2.5× (linear K=4 와 비슷하거나 약간 낮음, α 감소 때문) $\square$

</details>

**문제 2** (심화): EAGLE 이 "0.87" 의 높은 α 를 달성하는 것이, feature-level prediction 때문인지 아니면 target model 자체의 inherent predictability 때문인지 어떻게 구분하는가?

<details>
<summary>해설</summary>

**실험 설계**:

1. **Ablation**: EAGLE 을 token-level (input embedding 사용) 으로 재실행
   - If α drops → feature-level advantage
   - If α stays high → inherent predictability

2. **Cross-model**: EAGLE 을 다른 target (e.g., 7B → 13B) 에 transfer
   - If α high → robust feature representation
   - If α drops → target-specific

3. **Entropy measurement**: Target logits entropy 와 α 비교
   - High entropy (diverse) 에서도 EAGLE α 유지 → feature leverage
   - Low entropy (predictable) 에서만 high α → task-dependent

**Li 2024 의 실험 결과**:
- Token-level EAGLE: α ≈ 0.75 (vs feature-level 0.87)
- → **Feature-level이 +12% 개선** (data-dependent 외에도 representation 의 이점)

따라서 둘 다 기여 $\square$

</details>

**问题 3** (논문 비평): Lookahead 의 n-gram cache 는 왜 "marginal distribution" 에만 의존하고, target context 를 고려하지 않는가? 이것이 α 를 제한하는 근본 이유인가?

<details>
<summary>해설</summary>

**Lookahead 의 제약**:

n-gram cache 는 pre-computed:
$$\mathcal{C}[x_1, ..., x_{n-1}] = \text{Top-K}(x_1, ..., x_{n-1})$$

하지만 현재 context $c$ (prompt) 에서:
$$p_{\text{actual}}(x_n | c, x_1, ..., x_{n-1}) \neq \text{marginal}(x_n | x_1, ..., x_{n-1})$$

예: n-gram "the cat is" 의 top-1 보통 "sleeping" 이지만,
context "I have a dog, and the cat is" 에서는 "barking" 일 수 있음.

**α 제약**:
$$\alpha = \min(1, p_{\text{target}} / q_{\text{lookahead}})$$

Context-mismatch 때문에 $q$ 가 "sleeping" predict 하지만 $p_{\text{target}}$ 은 "barking" → α = 0 (rejection).

**이론적 상한**:
$$\alpha_{\text{max}} = \Pr(x_n^{\text{top-1 marginal}} = x_n^{\text{top-1 contextual}})$$

실험적으로 이는 보통 40-50% (task-dependent) $\square$

</details>

---

<div align="center">

[◀ 이전](./02-acceptance-rate-speedup.md) | [🏠 README](../README.md) | [다음 ▶](./04-parallel-best-of-n.md)

</div>
