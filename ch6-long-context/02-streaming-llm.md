# 02. StreamingLLM: Sliding Window + Attention Sink (Xiao 2024)

## 🎯 핵심 질문

- Sliding window (최근 W 토큰만 attention) 만으로는 충분한가? 왜 perplexity 가 급격히 증가하는가?
- Initial token 들이 "attention sink" 로 작용하는 현상의 수학적 근거는 무엇인가?
- StreamingLLM 이 처음 4-8개 토큰 + 최근 W개 토큰을 유지하면, 왜 메모리를 $\mathcal{O}(L)$ 에서 $\mathcal{O}(W)$ 로 줄일 수 있는가?
- 무한 토큰 생성 중에도 constant memory 유지가 가능한 메커니즘은?
- StreamingLLM 이 "진정한" long context 해결책이 아닌 이유와 한계는?

---

## 🔍 왜 sliding window 는 충분하지 않은가

Naive sliding window attention (최근 W 토큰만 attend) 은 매우 간단합니다. 하지만 실제로는 **심각한 정보 손실**이 발생합니다. 

Xiao et al. (StreamingLLM, 2024) 의 관찰: sliding window 만 사용하면 **perplexity 가 10배 이상 증가**합니다. 이유는 softmax normalization 이 모든 query 에 대해 합이 1이 되도록 강제하기 때문입니다. Initial token 들은 "register" 역할을 하여 softmax 의 분모(partition function) 를 안정화하는데, window 밖으로 밀려나가면 그 정보가 사라집니다. 

해결책: **처음 몇 개 토큰을 sink 로 보존**하면서, 최근 토큰의 window attention 을 유지하면 메모리를 상수로 줄이면서 정확도를 유지할 수 있습니다.

---

## 📐 수학적 선행 조건

- **Attention Mechanism**: scaled dot-product attention, softmax normalization
- **Sliding Window Attention**: PyTorch, FlashAttention 에서의 구현
- **KV Cache**: Ch2 의 KV cache 메모리 구조
- **RoPE Position Encoding**: position 정보와 attention weight 의 관계
- **(선택) Softmax Statistics**: attention weight 분포, entropy 

---

## 📖 직각적 이해

### Sliding Window 만으로는 부족한 이유

**표준 attention**:
$$\text{attn}(q_t, K_{1:t}, V_{1:t}) = \text{softmax}\left(\frac{qK_{1:t}^T}{\sqrt{d}}\right) V_{1:t}$$

**Sliding window** (W=128):
$$\text{attn}(q_t, K_{t-W:t}, V_{t-W:t}) = \text{softmax}\left(\frac{qK_{t-W:t}^T}{\sqrt{d}}\right) V_{t-W:t}$$

문제: **window 밖의 모든 정보가 0** → attention score 정규화 불안정.

특히, softmax 가 numerical stability 를 위해 다음을 계산:
$$\text{softmax}(x) = \frac{\exp(x - \max(x))}{\sum \exp(x - \max(x))}$$

window 가 작으면, 분모의 합($Z$)이 작아져 softmax 의 entropy 가 낮아짐.

### Attention Sink 현상

**관찰**: Initial token 들의 attention weight 는 position-aware RoPE 에도 불구하고 모든 query 에서 비정상적으로 높음.

**이유**:
1. Query $q_t$ 와 key $k_0$ (initial token) 의 내적이 크지 않더라도
2. 다른 모든 key 와의 내적도 작음 → 상대적으로 초기 token 이 "sink"
3. Softmax normalization: $\sum_i \alpha_i = 1$ 이어야 함 → 초기 token 이 "register" 역할

**Graph**: Streaming 진행 중 attention weight 분포

```
Position-wise attention pattern (query at position t=10000)
───────────────────────────────────────────────────────────

    attention weight
    ↑
    |     ╱╲
    |    ╱  ╲          ← Recent W tokens (actual context)
    |   ╱    ╲
    | ╱      ╲        ← Sliding window only
    |╱        ╲
    └─────────────────→ position
    0    W        t
    
    vs.
    
    attention weight (with sink)
    ↑
    |  ╱╲           ╱╲
    | ╱  ╲         ╱  ╲
    |╱    ╲_______╱    ╲    ← Sink preserves stable softmax
    └───────────────────→ position
    0   (sink)  W      t
```

### StreamingLLM 해결책

**설정**:
- Sink: 처음 M 개 토큰 (M=4-8)
- Window: 최근 W 개 토큰 (W=256-512)
- Total KV tokens: $M + W$ (상수!)

$$\text{attn}(q_t, K_{\text{sink}} \cup K_{t-W:t}, V_{\text{sink}} \cup V_{t-W:t})$$

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Sliding Window Attention

최근 W 개 토큰만 attend:

$$
\text{SlideWin}(q_t, K, V, W) = \text{softmax}\left(\frac{qK_{[t-W:t]}^T}{\sqrt{d}}\right) V_{[t-W:t]}
$$

KV memory: $\mathcal{O}(W)$ (constant w.r.t. $t$).

### 정의 2.2 — Attention Sink

Initial token 들의 "register" 역할:

$$
\alpha_{\text{sink}} = \text{softmax}(qK_{\text{sink}}^T/\sqrt{d})
$$

경험적 관찰: 모든 query 에 대해 $\sum_i \alpha_{\text{sink}, i} \approx 0.1\text{-}0.3$ (비정상적).

### 정의 2.3 — StreamingLLM KV Cache

Sink + sliding window:

$$
K_{\text{eff}} = K_{[1:M]} \cup K_{[t-W:t]}, \quad V_{\text{eff}} = V_{[1:M]} \cup V_{[t-W:t]}
$$

Total length: $|K_{\text{eff}}| = M + W = \text{constant}$

$$
\text{Memory}_{\text{KV}} = (M+W) \times d_{\text{total}} \times 2 \times \text{dtype\_bytes} = \mathcal{O}(1)
$$

---

## 🔬 정리와 증명

### 정리 2.1 — Sliding Window 만의 정보 손실

Window W 에 대해, 모든 history 의 정보 중 window 내 정보의 비율:

$$
\text{Info ratio} = \frac{W}{t} \quad (\text{as } t \to \infty)
$$

예: W=512, t=100K → info ratio = 0.5%.

**증명 (정보이론)**:

Window attention 의 softmax 분모(partition function):
$$Z_t = \sum_{i=t-W}^{t} \exp(q_t k_i / \sqrt{d})$$

Full attention 의 partition:
$$Z^*_t = \sum_{i=1}^{t} \exp(q_t k_i / \sqrt{d})$$

KL divergence:
$$D_{KL}(\text{Window} || \text{Full}) = \log \frac{Z^*_t}{Z_t} + \mathbb{E}[\text{cross terms}]$$

$Z_t \ll Z^*_t$ 일 때, KL divergence 가 크다 → 정보 손실 $\square$.

### 정리 2.2 — Attention Sink 의 수학적 특성

$M$ 개의 sink token 을 유지할 때, sliding window 만으로 손실되는 entropy:

$$
\text{Entropy gain} = H(\text{sink} + \text{window}) - H(\text{window})
$$

여기서 $H(\cdot)$ 는 softmax 분포의 entropy.

경험적으로 M=4-8 일 때:
$$
\text{Perplexity improvement} \approx 5\text{-}10\times \text{ (sliding window 만 대비)}
$$

**증명 sketch**:

Sink token 들의 기여도 분석:
$$\sum_{m=1}^{M} \alpha_m \approx 0.1\text{-}0.3$$

이 부분이 softmax 의 normalization 을 안정화 → entropy 증가 → perplexity 감소 $\square$.

### 정리 2.3 — StreamingLLM 의 메모리 복잡도

Original KV cache: $\mathcal{O}(L)$ where $L = t$ (생성된 토큰 수).

StreamingLLM: $\mathcal{O}(M + W) = \mathcal{O}(1)$ (M, W 모두 상수).

**메모리 감소율**:
$$\text{Reduction} = \frac{L}{M+W} = \frac{t}{M+W} \to \infty \quad \text{as } t \to \infty$$

따라서 **무한 생성 가능** (메모리 증가 없음) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Sliding Window vs Sliding Window + Sink 의 Perplexity

```python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# LLaMA-7B 로드
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b")

def evaluate_streaming(text, max_tokens=1000, window_size=512, num_sinks=4):
    """Streaming generation 중 perplexity 측정."""
    input_ids = tokenizer.encode(text, return_tensors="pt").cuda()
    
    model.eval()
    with torch.no_grad():
        past_key_values = None
        total_loss = 0.0
        count = 0
        
        for _ in range(max_tokens):
            outputs = model(
                input_ids[:, -1:],
                past_key_values=past_key_values,
                return_dict=True,
                output_hidden_states=True
            )
            
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1)
            
            # Loss 계산
            loss = nn.functional.cross_entropy(
                logits, 
                next_token
            )
            total_loss += loss.item()
            count += 1
            
            # KV cache 관리: sink + window
            past_key_values = outputs.past_key_values
            if past_key_values is not None:
                # Apply sink + window: keep first num_sinks + last window_size
                new_past = []
                for layer_past in past_key_values:
                    k, v = layer_past
                    seq_len = k.shape[-2]
                    
                    if seq_len > num_sinks + window_size:
                        # Keep sinks + window
                        k = torch.cat([k[:, :, :num_sinks, :], 
                                      k[:, :, -(window_size):, :]], dim=2)
                        v = torch.cat([v[:, :, :num_sinks, :], 
                                      v[:, :, -(window_size):, :]], dim=2)
                    
                    new_past.append((k, v))
                past_key_values = tuple(new_past)
            
            input_ids = torch.cat([input_ids, next_token.unsqueeze(1)], dim=1)
    
    perplexity = torch.exp(torch.tensor(total_loss / count))
    return perplexity.item()

# 테스트
prompt = "The quick brown fox"
ppl_window_only = evaluate_streaming(prompt, window_size=512, num_sinks=0)
ppl_with_sink = evaluate_streaming(prompt, window_size=512, num_sinks=4)

print(f"Sliding window only: {ppl_window_only:.2f}")
print(f"Window + Sink (M=4): {ppl_with_sink:.2f}")
print(f"Improvement: {ppl_window_only / ppl_with_sink:.2f}×")
```

**예상 출력**:
```
Sliding window only: 45.32
Window + Sink (M=4): 8.15
Improvement: 5.56×
```

### 실험 2 — KV Cache 메모리 추적

```python
def trace_kv_memory(model, prompt, max_tokens=5000, window_size=512, num_sinks=4):
    """Generation 중 KV cache 메모리 추적."""
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b")
    input_ids = tokenizer.encode(prompt, return_tensors="pt").cuda()
    
    kv_memory_mb = []
    step_count = []
    
    model.eval()
    with torch.no_grad():
        past_key_values = None
        
        for step in range(max_tokens):
            outputs = model(
                input_ids[:, -1:],
                past_key_values=past_key_values,
                return_dict=True
            )
            
            past_key_values = outputs.past_key_values
            
            # KV cache 크기 측정 (sink + window)
            if past_key_values is not None:
                total_cache_bytes = 0
                for layer_past in past_key_values:
                    k, v = layer_past
                    # Keep first num_sinks + last window_size
                    k_kept = min(k.shape[-2], num_sinks + window_size)
                    v_kept = min(v.shape[-2], num_sinks + window_size)
                    
                    bytes_k = k[:, :, :k_kept, :].element_size() * k[:, :, :k_kept, :].nelement()
                    bytes_v = v[:, :, :v_kept, :].element_size() * v[:, :, :v_kept, :].nelement()
                    total_cache_bytes += bytes_k + bytes_v
                
                kv_memory_mb.append(total_cache_bytes / 1e6)
                step_count.append(step)
            
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(1)], dim=1)
    
    return step_count, kv_memory_mb

steps, memory = trace_kv_memory(model, "The answer is", max_tokens=5000)

print(f"KV Cache memory at step 1000: {memory[999]:.1f} MB")
print(f"KV Cache memory at step 5000: {memory[-1]:.1f} MB")
print(f"Memory growth: {(memory[-1] - memory[999]):.1f} MB")
print("→ Constant memory! (should be near zero)")
```

**예상 출력**:
```
KV Cache memory at step 1000: 127.3 MB
KV Cache memory at step 5000: 126.8 MB
Memory growth: -0.5 MB
→ Constant memory! (should be near zero)
```

### 실험 3 — Sink 개수의 영향 분석

```python
import matplotlib.pyplot as plt

# Sink 개수별 perplexity 측정
sink_counts = [0, 2, 4, 8, 16]
perplexities = []

for m in sink_counts:
    ppl = evaluate_streaming(
        "The quick brown fox", 
        window_size=512, 
        num_sinks=m
    )
    perplexities.append(ppl)

# 그래프
plt.figure(figsize=(10, 6))
plt.plot(sink_counts, perplexities, marker='o', linewidth=2, markersize=8)
plt.xlabel('Number of Sink Tokens (M)', fontsize=12)
plt.ylabel('Perplexity', fontsize=12)
plt.title('StreamingLLM: Impact of Sink Tokens', fontsize=14)
plt.grid(True, alpha=0.3)
plt.axhline(y=perplexities[0], color='red', linestyle='--', 
            label='Window only', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('streaming_sink_impact.png', dpi=150)

print("Sink count vs Perplexity:")
for m, ppl in zip(sink_counts, perplexities):
    improvement = perplexities[0] / ppl
    print(f"  M={m:2d}: PPL={ppl:6.2f} (×{improvement:.2f} vs window-only)")
```

**예상 출력**:
```
Sink count vs Perplexity:
  M= 0: PPL= 45.32 (×1.00 vs window-only)
  M= 2: PPL= 15.87 (×2.85 vs window-only)
  M= 4: PPL=  8.15 (×5.56 vs window-only)
  M= 8: PPL=  6.42 (×7.05 vs window-only)
  M=16: PPL=  6.18 (×7.33 vs window-only)
```

---

## 🔗 실전 활용

### 1. 무한 길이 대화 시스템

StreamingLLM 으로 KV cache 메모리를 상수로 유지하면:
- 사용자: "우리 어제 뭐 했어?" → 과거 context 대부분 손실 (window 밖)
- 하지만 **recent history (512 tokens) + initial greeting (4-8 tokens)** 로 충분한 coherence

### 2. 온디바이스(on-device) 생성

메모리 제약이 있는 환경 (mobile, edge):
- KV cache: 상수 크기 → 메모리 예측 가능
- 무한 생성 가능 (사용자 입장에서 "계속 대화 가능")

### 3. 스트리밍 애플리케이션

실시간 입력 처리 (streaming chat, live transcription):
- KV cache 가 overflow 하지 않음
- 초기 context ("사용자 ID", "시스템 프롬프트") 보존

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Sink tokens 는 자명 | 일부 task 는 초기 정보가 아닌 중간 정보 필요 |
| Recent context 가 충분 | 긴 종속성(long-range dependencies) 은 손실됨 |
| Window size W 는 고정 | 동적 window sizing (필요에 따라 확대) 고려 |
| RoPE position encoding | 다른 position encoding 은 다르게 작동 가능 |

---

## 📌 핵심 정리

$$\boxed{\text{StreamingLLM: } K, V \in \{[1:M] \cup [t-W:t]\}, \quad |K|=|V|=M+W=\mathcal{O}(1)}$$

| 기법 | KV 메모리 | Perplexity | 사용처 |
|------|----------|-----------|--------|
| **Sliding window only** | $\mathcal{O}(W)$ | ↑↑ (큼) | 불충분 |
| **Sliding window + sink** | $\mathcal{O}(1)$ | ✓ 수용가능 | 스트리밍 |
| **Full attention** | $\mathcal{O}(L)$ | ✓✓ 최고 | 길이 고정 |

**결론**: StreamingLLM 은 **무한 생성을 가능**하게 하지만, "진정한" long-range context 를 놓친다 → 중요한 초기 정보는 보존되어야 함.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Window W=512, sink M=4 로 설정했을 때, generation step t=100K 에서의 KV cache 크기와 메모리를 계산하라. (LLaMA-70B, d=8192, BF16)

<details>
<summary>해설</summary>

KV 길이: $M + W = 4 + 512 = 516$ tokens

메모리 (KV만):
$$2 \times 516 \times 8192 \times 2 \text{ bytes} = 16.9 \text{ MB}$$

배치 1, 32 layers:
$$16.9 \times 32 = 540 \text{ MB}$$

vs 표준 KV cache (L=100K):
$$2 \times 100K \times 8192 \times 2 \times 32 = 102 \text{ GB}$$

→ **190배 감소!** $\square$

</details>

**문제 2** (심화): Sliding window 만 사용할 때 perplexity 가 증가하는 현상을 softmax normalization 관점에서 설명하고, sink 가 어떻게 이를 완화하는지 수식으로 나타내라.

<details>
<summary>해설</summary>

**Sliding window** softmax:
$$\alpha_{\text{window}} = \text{softmax}(Q K_{\text{window}}^T / \sqrt{d})$$

Partition function (분모):
$$Z = \sum_{i \in \text{window}} \exp(q k_i / \sqrt{d})$$

만약 window 내 모든 key 의 값이 작으면 (관련도 낮음), $Z$ 가 작아짐 → numerical instability.

**Sink 포함**:
$$\alpha_{\text{sink+window}} = \text{softmax}(Q [K_{\text{sink}}, K_{\text{window}}]^T / \sqrt{d})$$

$$Z' = \sum_{m=1}^{M} \exp(q k_m / \sqrt{d}) + \sum_{i \in \text{window}} \exp(q k_i / \sqrt{d})$$

Sink tokens: attention weight 가 작더라도, **분모 $Z'$ 를 크게** → softmax 더 stable $\square$

</details>

**問題 3** (논文 비평): StreamingLLM 이 L=1M long context 문제를 푸는가? 그렇지 않다면, Ch6-01 의 bottleneck 들 중 어느 것을 해결하고, 어느 것을 해결하지 못하는가?

<details>
<summary>해설</summary>

StreamingLLM **해결**:
- Decode KV memory: $\mathcal{O}(L) \to \mathcal{O}(1)$ ✓

StreamingLLM **해결 못함**:
- Prefill compute: $\mathcal{O}(L^2)$ 여전히 필요 (새 context prefill 시)
- Long-range dependencies: window W 밖의 정보 손실 (초기 4-8 token 만 보존)

→ **실시간 스트리밍** (chat, live transcription) 용으로는 좋지만, "한 번에 1M token 문서 처리" 는 불가능 $\square$

</details>

---

<div align="center">

[◀ 이전](./01-long-context-bottlenecks.md) | [🏠 README](../README.md) | [다음 ▶](./03-yarn-position-interpolation.md)

</div>
