# 05. vLLM Architecture — Serving System 의 통합

## 🎯 핵심 질문

- vLLM 이 PagedAttention, continuous batching, prefix caching 을 **하나의 시스템** 으로 어떻게 통합했는가?
- Engine, Scheduler, KV Cache Manager, Model Executor 의 4-layer architecture 의 책임 분리는?
- Async I/O (FastAPI + asyncio) 와 long-polling generator 를 통한 streaming response 는?
- Tensor Parallel (TP), Pipeline Parallel (PP), LoRA hot-swap, speculative decoding 같은 확장은 architecture 의 어디에 끼워지는가?
- vLLM vs TGI (Rust), TensorRT-LLM (C++) 의 핵심 설계 차이는?

---

## 🔍 왜 vLLM 이 실전 표준이 되었는가

2023년 vLLM (Kwon et al.) 출시 이전, LLM serving 은 **disjointed**:
- GPU utilization 낮음 (static batching)
- Batch size 제한 (fragmentation)
- System design 복잡 (여러 시스템이 각기 다른 방식)

vLLM 은 이 모든 문제를 **integrated system** 으로:
1. **PagedAttention** (메모리 효율)
2. **Continuous batching** (throughput)
3. **Prefix caching** (비용 절감)
4. **Async serving** (latency + throughput 동시)

결과: **OpenAI API 호환**, 프로덕션 ready, GitHub 20K+ stars → 산업 표준 becoming.

---

## 📐 수학적 선행 조건

- [Ch4-03. PagedAttention Algorithm](./03-paged-attention-algorithm.md) — block allocation, block table
- [Ch3-03. Continuous Batching (Orca)](../ch3-batching/03-continuous-batching-orca.md) — iteration-level scheduling
- [Ch4-04. Prefix Caching](./04-prefix-caching.md) — memory sharing
- **Distributed systems**: async I/O, thread pool, scheduler
- **CUDA**: streams, kernels, memory management

---

## 📖 직각적 이해

### 4-Layer Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 1: Engine (Request I/O, OpenAI API)                   │
│  • FastAPI server                                           │
│  • Request queue, response generator                        │
│  • Async/await for non-blocking                             │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│ Layer 2: Scheduler (Continuous Batching, SLO Admission)     │
│  • Iteration-level batch composition                        │
│  • Request add/remove (TTFT vs TPOT trade-off)              │
│  • Chunked prefill for TTFT SLO                             │
│  • Preemption: low-priority request 버림 (optional)         │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│ Layer 3: KV Cache Manager (PagedAttention, Prefix Caching)  │
│  • Block allocation (16-token fixed size)                   │
│  • Block table management (per-request)                     │
│  • Reference counting (CoW for prefix)                      │
│  • Free block pool (fragmentation-free)                     │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│ Layer 4: Model Executor (Forward, TP/PP, CUDA graph)        │
│  • Transformer forward pass                                 │
│  • Block table 을 CUDA kernel 로 전달                       │
│  • TP/PP distributed compute                                │
│  • CUDA graph capture (kernel launch overhead 제거)         │
└─────────────────────────────────────────────────────────────┘
```

#### 1) Engine: Request I/O 와 OpenAI API

```python
# FastAPI server
@app.post("/v1/completions")
async def generate(request: CompletionRequest):
    # request 를 scheduler 에 등록
    request_id = scheduler.add_request(
        prompt=request.prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature
    )
    
    # Generator-based streaming response
    async def response_generator():
        while True:
            # scheduler 에서 현재 request 의 생성 token 받기
            output = scheduler.get_output(request_id)
            if output.finished:
                break
            yield output.token
    
    return StreamingResponse(response_generator(), ...)
```

#### 2) Scheduler: Continuous Batching

```
Time t:
┌────────────────────┐
│ Active batch       │  (request A, B, C 를 합침)
│ A: prefill         │  (input 처리)
│ B: decode, step 5  │
│ C: decode, step 2  │
└────────────────────┘
         ↓
     Forward pass (1회)
         ↓
    Output tokens
         ↓
Time t+1:
┌────────────────────┐
│ New batch          │  (A 종료, D 새로 들어옴)
│ B: decode, step 6  │
│ C: decode, step 3  │
│ D: prefill         │
└────────────────────┘
```

**Algorithm** (iteration-level):
```
for iteration in range(max_iterations):
    batch = scheduler.get_next_batch()
    
    # Prefill requests 와 decode requests 혼합
    prefill_tokens = [req for req in batch if req.stage == "prefill"]
    decode_tokens = [req for req in batch if req.stage == "decode"]
    
    # Attention: prefill 은 query 길어짐, decode 는 query 1개
    output = model_executor.forward(batch)
    
    # Output processing
    for req_id, token in output.items():
        scheduler.update_request(req_id, token)
    
    # Request remove/add
    scheduler.remove_finished_requests()
    scheduler.add_new_requests()
```

#### 3) KV Cache Manager: Block Allocation

```python
class KVCacheManager:
    def __init__(self, num_gpu_blocks, block_size=16):
        self.free_blocks = set(range(num_gpu_blocks))
        self.block_tables = {}  # req_id -> [phys_block_ids]
        self.prefix_cache = {}  # prefix_hash -> [phys_block_ids]
    
    def allocate_blocks(self, req_id, seq_len, prefix_hash=None):
        """Allocate blocks (with prefix caching)."""
        num_blocks = (seq_len + self.block_size - 1) // self.block_size
        
        if prefix_hash and prefix_hash in self.prefix_cache:
            # Prefix 공유
            prefix_blocks = self.prefix_cache[prefix_hash]
            self.block_tables[req_id] = prefix_blocks.copy()
        else:
            # 새 blocks 할당
            allocated = list(self.free_blocks)[:num_blocks]
            self.free_blocks -= set(allocated)
            self.block_tables[req_id] = allocated
            
            if prefix_hash:
                self.prefix_cache[prefix_hash] = allocated
    
    def free_blocks(self, req_id):
        """Request 종료 후 blocks 해제."""
        blocks = self.block_tables[req_id]
        self.free_blocks.update(blocks)
```

#### 4) Model Executor: Forward + CUDA Graph

```python
class ModelExecutor:
    def __init__(self, model, block_size=16):
        self.model = model
        self.block_size = block_size
        # CUDA graph capture
        self.cuda_graph = None
    
    def forward(self, batch, kv_cache_manager):
        """
        Batch forward with block table lookup in attention kernel.
        """
        # Block tables 추출
        block_tables = [kv_cache_manager.block_tables[req_id] 
                       for req_id in batch.request_ids]
        
        # Forward pass
        output = self.model.forward(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            block_tables=block_tables,  # PagedAttention kernel 에 전달
            block_size=self.block_size
        )
        
        return output
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Request 의 Lifecycle

```
State machine:
                    ┌──────────────┐
                    │ WAITING      │ (queue 대기)
                    └──────┬───────┘
                           │ scheduler select
                           ▼
                    ┌──────────────┐
                    │ PREFILL      │ (input processing)
                    └──────┬───────┘
                           │ prefill 완료
                           ▼
                    ┌──────────────┐
                    │ DECODING     │ (token generation)
                    └──────┬───────┘
                           │ max_tokens 도달 or EOS
                           ▼
                    ┌──────────────┐
                    │ FINISHED     │ (완료, KV 해제)
                    └──────────────┘
```

### 정의 5.2 — Batch 의 Composition

Iteration $i$ 의 active batch:

$$
B_i = \{\text{req}_j : \text{state}_j \in \{\text{PREFILL}, \text{DECODING}\}\}
$$

Disaggregated:
$$
B_i^{\text{prefill}} = \{\text{req}_j : \text{stage}_j = \text{PREFILL}\}
$$
$$
B_i^{\text{decode}} = \{\text{req}_j : \text{stage}_j = \text{DECODING}\}
$$

### 정의 5.3 — OpenAI API Compatibility

Request:
```json
{
  "model": "meta-llama/Llama-2-70b-hf",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "max_tokens": 512,
  "temperature": 0.7
}
```

Response (streaming):
```json
{
  "id": "req-1234",
  "object": "text_completion.chunk",
  "created": 1234567890,
  "model": "meta-llama/Llama-2-70b-hf",
  "choices": [
    {
      "index": 0,
      "delta": {"content": "token"},
      "finish_reason": null
    }
  ]
}
```

---

## 🔬 정리와 증명

### 정리 5.1 — vLLM 의 End-to-End Throughput

3-stage (prefill, decode, memory management) pipeline:

$$
T_{\text{prefill}} = \frac{|B_i^{\text{prefill}}| \cdot L_{\text{prefill}}}{\text{FLOPS}_{\text{GPU}}}
$$

$$
T_{\text{decode}} = \frac{|B_i^{\text{decode}}|}{\text{FLOPS}_{\text{GPU}}}
$$

$$
T_{\text{iteration}} = \max(T_{\text{prefill}}, T_{\text{decode}}) + T_{\text{overlap}}
$$

여기서 $T_{\text{overlap}}$ 은 prefill 과 decode 의 overlap (pipelining).

**결론**: Continuous batching 으로 iteration 마다 batch 재구성 → throughput:

$$
\text{Throughput} = \frac{n_{\text{effective}}}{T_{\text{iteration}}} \quad (\text{tokens/sec})
$$

**수치**: naive static 대비 **3-5× 증가** $\square$

### 정리 5.2 — Memory Overhead (Scheduler + Manager)

Scheduler state:
$$
M_{\text{scheduler}} = O(n \times d_{\text{state}}) \quad (n = \text{max active requests})
$$

KV Cache Manager (block table):
$$
M_{\text{block\_table}} = O(n \times \frac{L_{\text{max}}}{16}) \quad (L_{\text{max}} = 2048)
$$

**예**: max 256 requests, max 2048 context:
$$
M_{\text{manager}} = 256 \times \frac{2048}{16} \times 4 \text{ bytes} = 256 \times 128 \times 4 = 131 \text{ KB}
$$

vs KV cache itself (13.6 GB) → **overhead negligible** $\square$

### 정리 5.3 — CUDA Graph 의 성능 이득

CUDA kernel launch overhead: ~1-5 microseconds

vLLM 의 iteration per second: ~10 (0.1s per iteration)

**Without graph**: $10 \times 5\mu s = 50\mu s$ overhead/sec = 0.05% waste

**With graph** (single graph launch): ~1% latency reduction on p50

→ Large batch 에서는 무시할 수 있지만, small batch (latency-sensitive) 에서 중요 $\square$

---

## 💻 PyTorch 구현 검증

### 실험 1 — Async Request Handling (Engine Layer)

```python
import asyncio
from typing import AsyncGenerator

class vLLMEngine:
    def __init__(self, model_id, max_requests=256):
        self.scheduler = Scheduler()
        self.kv_cache_mgr = KVCacheManager(...)
        self.model_executor = ModelExecutor(...)
        self.request_queue = asyncio.Queue()
    
    async def generate(self, prompt: str, max_tokens: int) \
        -> AsyncGenerator[str, None]:
        """
        Async generator for streaming responses.
        """
        request_id = await self.scheduler.add_request(
            prompt=prompt,
            max_tokens=max_tokens
        )
        
        # Polling for output
        while True:
            output = self.scheduler.get_output(request_id)
            
            if output.new_token:
                yield output.new_token
            
            if output.finished:
                break
            
            # Non-blocking sleep (other requests can proceed)
            await asyncio.sleep(0.001)

# FastAPI integration
@app.post("/v1/completions")
async def completions(request: CompletionRequest):
    engine = vLLMEngine()
    
    async def response_generator():
        async for token in engine.generate(request.prompt, 
                                          request.max_tokens):
            yield f"data: {json.dumps({'token': token})}\n"
    
    return StreamingResponse(response_generator(), 
                            media_type="text/event-stream")
```

### 실험 2 — Continuous Batching Scheduler

```python
class Scheduler:
    def __init__(self, max_batch_size=256):
        self.requests = {}  # req_id -> RequestState
        self.max_batch_size = max_batch_size
    
    def get_next_batch(self):
        """Iteration-level batch 구성."""
        batch = []
        
        # 1. DECODING 상태 요청 우선 추가 (빨리 끝내기)
        decode_reqs = [r for r in self.requests.values() 
                      if r.stage == "DECODING"]
        batch.extend(decode_reqs[:self.max_batch_size])
        
        # 2. 남은 자리에 PREFILL 요청 추가
        remaining_slots = self.max_batch_size - len(batch)
        prefill_reqs = [r for r in self.requests.values() 
                       if r.stage == "PREFILL"]
        batch.extend(prefill_reqs[:remaining_slots])
        
        return batch
    
    def execute_iteration(self, model_executor, kv_cache_mgr):
        """한 iteration 실행."""
        batch = self.get_next_batch()
        
        if not batch:
            return
        
        # Forward pass
        output = model_executor.forward(batch, kv_cache_mgr)
        
        # Update requests
        for req_id, token in output.items():
            self.requests[req_id].output_tokens.append(token)
            
            # Stage 전환
            if self.requests[req_id].output_tokens >= \
               self.requests[req_id].max_tokens:
                self.requests[req_id].stage = "FINISHED"
            else:
                self.requests[req_id].stage = "DECODING"
        
        # Remove finished
        self.requests = {k: v for k, v in self.requests.items() 
                        if v.stage != "FINISHED"}

# 테스트
scheduler = Scheduler(max_batch_size=256)

# 100 requests 추가
for i in range(100):
    scheduler.add_request(f"prompt_{i}", max_tokens=100)

# 여러 iteration 실행
for iter_id in range(10):
    batch = scheduler.get_next_batch()
    print(f"Iteration {iter_id}: batch_size={len(batch)}")
    # 예상: 첫 iteration 100, 두 번째 iteration 점차 감소
```

### 실험 3 — KV Cache Manager 의 Block Allocation

```python
class KVCacheManager:
    def __init__(self, num_gpu_blocks=1000, block_size=16):
        self.free_blocks = set(range(num_gpu_blocks))
        self.block_tables = {}
        self.prefix_cache = {}
        self.reference_count = defaultdict(int)
    
    def allocate_for_request(self, req_id, prompt_tokens, prefix_hash=None):
        """
        Request 의 KV 할당 (prefix caching 포함).
        """
        num_blocks_needed = (len(prompt_tokens) + self.block_size - 1) \
                           // self.block_size
        
        # Prefix caching check
        if prefix_hash and prefix_hash in self.prefix_cache:
            prefix_blocks = self.prefix_cache[prefix_hash]
            self.block_tables[req_id] = prefix_blocks.copy()
            
            # Reference count 증가
            for block_id in prefix_blocks:
                self.reference_count[block_id] += 1
        else:
            # New allocation
            if len(self.free_blocks) < num_blocks_needed:
                return False  # OOM
            
            allocated_blocks = list(self.free_blocks)[:num_blocks_needed]
            self.free_blocks -= set(allocated_blocks)
            self.block_tables[req_id] = allocated_blocks
            
            for block_id in allocated_blocks:
                self.reference_count[block_id] += 1
            
            # Cache for future prefix hits
            if prefix_hash:
                self.prefix_cache[prefix_hash] = allocated_blocks
        
        return True
    
    def free_blocks_for_request(self, req_id):
        """Request 종료 시 blocks 해제."""
        blocks = self.block_tables.get(req_id, [])
        for block_id in blocks:
            self.reference_count[block_id] -= 1
            if self.reference_count[block_id] == 0:
                self.free_blocks.add(block_id)
        
        del self.block_tables[req_id]

# 테스트
kv_mgr = KVCacheManager(num_gpu_blocks=1000)

# Request 1: system prompt (200 token, hash="sys1")
kv_mgr.allocate_for_request(1, [0]*200, prefix_hash="sys1")

# Request 2: 동일 system prompt + 다른 query
kv_mgr.allocate_for_request(2, [0]*200, prefix_hash="sys1")

# Verify sharing
blocks_1 = kv_mgr.block_tables[1]
blocks_2 = kv_mgr.block_tables[2]
shared = set(blocks_1) & set(blocks_2)

print(f"Request 1 blocks: {len(blocks_1)}")
print(f"Request 2 blocks: {len(blocks_2)}")
print(f"Shared blocks: {len(shared)}")
print(f"Total blocks used: {len(kv_mgr.block_tables[1]) + len(kv_mgr.block_tables[2]) - len(shared)}")

# 예상:
# Request 1 blocks: 13 (200/16)
# Request 2 blocks: 13
# Shared blocks: 13 (모두 공유!)
# Total blocks used: 13
```

---

## 🔗 실전 활용

### 1. LoRA Hot-swap Extension

```python
class vLLMWithLoRA(vLLMEngine):
    def __init__(self, base_model, lora_models):
        super().__init__(base_model)
        self.lora_cache = {}  # lora_name -> weights
    
    def generate_with_lora(self, prompt, lora_name, max_tokens):
        """
        LoRA adapter 동적 로드 후 생성.
        """
        if lora_name not in self.lora_cache:
            # Load LoRA
            self.lora_cache[lora_name] = load_lora(lora_name)
        
        # Inject LoRA into model
        self.model_executor.inject_lora(self.lora_cache[lora_name])
        
        # Generate with LoRA
        output = self.generate(prompt, max_tokens)
        
        # Remove LoRA
        self.model_executor.remove_lora()
        
        return output
```

### 2. Speculative Decoding Integration

```python
class vLLMWithSpeculation(vLLMEngine):
    def __init__(self, main_model, draft_model):
        super().__init__(main_model)
        self.draft_model = draft_model
    
    def generate_with_speculation(self, prompt, max_tokens):
        """
        Speculative decoding: draft 로 K=4 token 제안 → verify.
        """
        while len(self.output) < max_tokens:
            # Draft
            draft_tokens = self.draft_model.generate(prompt, K=4)
            
            # Verify (main model with draft tokens appended)
            verified = self.model_executor.verify(
                prompt, draft_tokens, main_model=self.model
            )
            
            # Accept/reject
            for token in verified:
                self.output.append(token)
```

### 3. Comparison with Other Systems

| 항목 | vLLM (Python) | TGI (Rust) | TRT-LLM (C++) |
|------|--------------|-----------|--------------|
| 개발 시간 | 빠름 | 중간 | 느림 |
| Extensibility | 높음 (LoRA, spec decoding) | 중간 | 낮음 (NVIDIA SDK) |
| Throughput | 높음 (continuous batching) | 매우 높음 (Rust, flash) | 매우 높음 (TensorRT) |
| Latency | 중간 | 낮음 | 낮음 |
| Deployment | Docker | Docker | NVIDIA cluster |
| Community | 매우 큼 | 중간 | 기업 지향 |

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Async I/O 는 병목 아님 | 실제로는 network latency > compute time (cloud 환경) |
| Continuous batching 은 FIFO | Priority queue, preemption 으로 SLO 관리 |
| KV cache manager 의 fragmentation 0 | 극단적 workload (매우 긴 sequence) 에서 여전히 issue |
| CUDA graph 오버헤드 무시 | Dynamic control flow (temperature sampling) 하에서는 못씀 |

---

## 📌 핵심 정리

$$\boxed{\text{vLLM: 4-layer integrated serving system}}$$

| Layer | 책임 | 핵심 기술 |
|-------|------|---------|
| **Engine** | Request I/O, OpenAI API | AsyncIO, FastAPI |
| **Scheduler** | Continuous batching, SLO | Iteration-level composition |
| **KV Manager** | PagedAttention, prefix caching | Block table, ref counting |
| **Executor** | Forward, TP/PP, CUDA graph | Model implementation |

**System composition**:
```
Request → Engine → Scheduler → KV Manager → Executor → Output
           (async)   (batch)    (allocation)  (forward)
```

---

## 🤔 생각해볼 문제

**문제 1** (기초): 256 request batch 에서, prefill (300 token) 5개, decode (step 20) 251개일 때, continuous batching 이 어떻게 throughput 을 높이는지 설명하라.

<details>
<summary>해설</summary>

**Static batching**:
- Iteration: max(5×300, 251×1) = 1500 tokens/iteration (prefill 주도)
- 25 iteration 필요 (모든 prefill 완료)
- Total: 25 × (prefill time)

**Continuous batching**:
- Iteration 1: 5 prefill + 251 decode = 300×5 + 1×251 = 1751 tokens
- Iteration 2: 0 prefill + 251 decode (prefill 다 끝남) = 251 tokens
- ...
- Total: 1751 + 251×24 = 1751 + 6024 = ~7775 tokens (3배 이상)

→ Continuous batching 이 idle 제거, batch composition 유연 $\square$

</details>

**问題 2** (심화): vLLM 이 prefill 과 decode 를 "같은 batch" 에 혼합할 때, attention kernel 의 관점에서 어떤 도전이 발생하고, PagedAttention 이 어떻게 해결하는지 설명하라.

<details>
<summary>해설</summary>

**도전**:
- Prefill: query length = input length (예: 300)
- Decode: query length = 1

→ 같은 batch 에서 다른 길이의 query attention 계산 필요 → kernel 작성 복잡

**PagedAttention 해결**:
1. Block table 추상화: logical block indices 로 K/V gather
2. Kernel 은 block table 만 알면 됨 (query 길이와 무관)
3. Prefill, decode 모두 동일 kernel 에서 처리 가능

→ "Mixed query length" 는 block table 추상화로 완전히 숨겨짐 $\square$

</details>

**問題 3** (논문 비평): vLLM 의 continuous batching 이 항상 throughput 을 높이는가? 반례 (latency-sensitive workload) 를 제시하고, trade-off 를 분석하라.

<details>
<summary>해설</summary>

**Continuous batching 의 latency 악영향**:

Example: 2개 request
- Req A: 100 token input, 10 token output (total 110)
- Req B: 10 token input, 10 token output (total 20)

Static batching (batch size 1, sequential):
- A: TTFT + 9 × TPOT = ~100ms (TPOT=10ms)
- B: TTFT + 9 × TPOT = ~100ms
- **Total**: 200ms

Continuous batching (batch size 2):
- Iter 1: prefill A (100) + prefill B (10) = 110 tokens
- Iter 2-10: decode A + decode B
- **But**: B 는 iter 1 완료 후 바로 끝나는데도 iter 10 까지 대기
- **Latency for B**: 10 × TPOT ≈ 100ms (vs 10ms if solo)

**Trade-off**:
- Throughput: continuous >> static
- **Latency of small request**: continuous << static

→ vLLM 은 **throughput 최적화**, latency SLO 는 chunked prefill + priority scheduling 으로 해결 $\square$

</details>

---

<div align="center">

[◀ 이전](./04-prefix-caching.md) | [🏠 README](../README.md) | [다음 ▶](../ch5-speculative-decoding/01-spec-decoding-system.md)

</div>
