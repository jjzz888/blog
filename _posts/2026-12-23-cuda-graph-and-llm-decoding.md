---
layout: post
title: "CUDA Graph and LLM Decoding"
date: 2026-12-23 12:00:00 +0800
categories: [cuda, gpu, llm]
---

At small batch sizes, an LLM decode step is **bound by CPU launch overhead** rather than by GPU compute. CUDA graphs remove that overhead, which is why every serious inference engine (vLLM, SGLang, TensorRT-LLM, and gpt-fast with `torch.compile`) uses them for decoding.

## Table of contents

- [1. CUDA Graph Basics](#1-cuda-graph-basics)
- [2. Why decoding is launch-bound](#2-why-decoding-is-launch-bound)
- [3. Where these kernels live in vLLM](#3-where-these-kernels-live-in-vllm)
- [4. What gets captured](#4-what-gets-captured)
- [5. The static-buffer problem](#5-the-static-buffer-problem)
- [6. Batch-size buckets and padding](#6-batch-size-buckets-and-padding)
- [7. Tensor parallelism](#7-tensor-parallelism)
- [8. Piecewise graphs for mixed prefill and decode](#8-piecewise-graphs-for-mixed-prefill-and-decode)
- [9. Speculative decoding](#9-speculative-decoding)
- [10. Where the capture code lives in vLLM](#10-where-the-capture-code-lives-in-vllm)
- [11. Rules of thumb](#11-rules-of-thumb)
- [12. Impact and limitations](#12-impact-and-limitations)
- [References](#references)

## 1. CUDA Graph Basics

### 1.1 What is a CUDA Graph

A **CUDA Graph** lets you **record a sequence of GPU work once as a DAG, then launch the whole thing repeatedly with a single call**. The work can be kernel launches, memcpys, memsets and host callbacks, along with the dependencies between them.

### 1.2 The problem it solves

Every kernel launch costs CPU time. The driver has to validate arguments, build a command and push it to the GPU, which typically takes **on the order of microseconds per launch**, depending on the CPU, the driver and the framework. When a kernel runs for milliseconds, that cost doesn't matter. When you have many small kernels, it adds up:

- The GPU sits idle between kernels while it waits for the CPU.
- CPU launch overhead, not GPU compute, ends up setting how fast you can go.

LLM decoding is the classic case: each token runs hundreds of tiny kernels at small batch sizes. Others are small-batch inference, iterative solvers and RL simulation loops.

### 1.3 How it works

There are three stages:

1. **Define** the graph, in one of two ways:
    - **Stream capture** (most common): wrap existing stream code in `cudaStreamBeginCapture` / `cudaStreamEndCapture`. The work is recorded, not run.
    - **Explicit API**: build the nodes and edges by hand with `cudaGraphAdd*Node`.
2. **Instantiate** with `cudaGraphInstantiate` to get a `cudaGraphExec_t`. This step is expensive: the driver validates everything and pre-builds the launch work.
3. **Launch** with `cudaGraphLaunch(exec, stream)`. One cheap call submits the whole DAG, as many times as you want.

```cpp
// Record N kernel launches into a graph instead of running them.
cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
for (int i = 0; i < N; ++i) kernel<<<g, b, 0, s>>>(...);
cudaStreamEndCapture(s, &graph);

// Instantiate once (expensive)...
cudaGraphInstantiate(&exec, graph, 0);

// ...then replay cheaply, many times.
for (int step = 0; step < steps; ++step) cudaGraphLaunch(exec, s);
```

### 1.4 Key constraints

- **The topology is frozen.** Pointers, launch configurations and kernel arguments are baked in at capture time. Inputs and outputs have to live at fixed addresses, so you copy new data into static buffers before each launch.
- **Changes need an update.** For small changes, use `cudaGraphExecUpdate` or the per-node `cudaGraphExec*NodeSetParams` instead of re-instantiating. If the shape changes, for example a different batch size, you need a different graph. That's why frameworks capture one graph per batch-size bucket.
- **Capture is restrictive.** You can't do host syncs (`cudaDeviceSynchronize`, a sync `cudaMemcpy`) during capture. Data-dependent control flow on the CPU gets "frozen" to whatever path was taken. Newer CUDA versions add **conditional nodes** (if/while) for control flow on the device side.

### 1.5 In practice

- **PyTorch:** `torch.cuda.CUDAGraph` / `torch.cuda.graph(...)`, and `torch.compile(mode="reduce-overhead")` uses graphs automatically.
- **vLLM, SGLang and TensorRT-LLM** capture decode steps as graphs per batch size.

## 2. Why decoding is launch-bound

A decode step processes **one new token per sequence**. For each transformer layer that step runs roughly:

- RMSNorm → QKV GEMM → RoPE → KV-cache write → attention → O-proj GEMM → residual add
- RMSNorm → gate/up GEMM → SiLU·mul → down GEMM → residual add
- plus an all-reduce or two under tensor parallelism

That comes to about 10–20 kernels per layer. A 32–80 layer model therefore issues **hundreds to over a thousand launches per token**.

With batch size 1–32, each GEMM is a skinny matrix-vector-ish operation, and most of the other kernels are smaller still. On a fast GPU, the CPU side can be the slower one: Python, PyTorch dispatch and the driver launch together can take longer than the kernel itself. The GPU then finishes each kernel and **sits idle waiting for the next one**:

```
Eager:   CPU |launch|launch|launch|launch|...
         GPU    |k|   |k|   |k|   |k|        ← gaps = idle time

Graph:   CPU |graphLaunch|
         GPU  |k|k|k|k|k|k|k|k|k|...         ← back-to-back
```

Prefill is different. It processes hundreds or thousands of tokens per sequence, so its kernels are large, compute-bound and long enough to hide launch cost. **Graphs matter for decoding, not prefill.**

## 3. Where these kernels live in vLLM

The per-layer kernels above, traced through the vLLM source at commit [`cbe948fe0c`](https://github.com/vllm-project/vllm/tree/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9), with Llama as the reference model. Unless noted otherwise, vLLM paths in this note are relative to `vllm/` at that commit, and `csrc/` is at the root of the repository. The trace follows the default NVIDIA path: unquantized weights, FlashAttention backend.

### 3.1 Layer entry points

All the kernels hang off `model_executor/models/llama.py`:

| Function | What it does |
|---|---|
| `LlamaDecoderLayer.forward` | input norm → `self_attn` → post-attn norm → `mlp` |
| `LlamaAttention.forward` | `qkv_proj` → `rotary_emb` → `attn` → `o_proj` |
| `LlamaMLP.forward` | `gate_up_proj` → `act_fn` → `down_proj` |

### 3.2 Kernel by kernel

| Kernel | Python layer → function | Launches |
|---|---|---|
| **RMSNorm + residual add** | `model_executor/layers/layernorm.py` → `RMSNorm.forward_cuda` → `forward_native` → `ir.ops.fused_add_rms_norm` → `kernels/vllm_c.py` → `fused_add_rms_norm` | `torch.ops._C.fused_add_rms_norm`, source in `csrc/layernorm_kernels.cu` |
| **QKV GEMM** | `model_executor/layers/linear.py` → `QKVParallelLinear`, which inherits `ColumnParallelLinear.forward` → `UnquantizedLinearMethod.apply` → `model_executor/layers/utils.py` → `cuda_unquantized_gemm` | `F.linear` (cuBLAS), or `torch.ops.vllm.cuda_skinny_unquantized_gemm` for skinny shapes |
| **RoPE** | `model_executor/layers/rotary_embedding/base.py` → `RotaryEmbedding.forward_cuda`. Llama 3 uses the `Llama3RotaryEmbedding` subclass, which only changes the cos/sin cache | `torch.ops._C.rotary_embedding` (in-place on q, k), source in `csrc/pos_encoding_kernels.cu`. Uses FlashInfer's RoPE if enabled |
| **KV-cache write** | `model_executor/layers/attention/attention.py` → `Attention.forward` → `unified_kv_cache_update` → `v1/attention/backends/flash_attn.py` → `FlashAttentionImpl.do_kv_cache_update` | `reshape_and_cache_flash`, source in `csrc/cache_kernels.cu` |
| **Attention** | `attention.py` → `unified_attention_with_output` → `flash_attn.py` → `FlashAttentionImpl.forward` | `FA4DenseAttentionKernel`, which calls `flash_attn_varlen_func` from `vllm.vllm_flash_attn` |
| **O-proj GEMM** | `linear.py` → `RowParallelLinear.forward` → same `apply` → `cuda_unquantized_gemm` path as QKV | cuBLAS |
| **Gate/up GEMM** | `linear.py` → `MergedColumnParallelLinear`, which inherits `ColumnParallelLinear.forward` | cuBLAS |
| **SiLU·mul** | `model_executor/layers/activation.py` → `SiluAndMul.forward_cuda`, called through `maybe_fused_act_quant` in `layers/fusion/fused_act_quant.py` | `torch.ops._C.silu_and_mul`, source in `csrc/activation_kernels.cu` |
| **Down GEMM** | `linear.py` → `RowParallelLinear.forward` | cuBLAS |
| **TP all-reduce** | `RowParallelLinear.forward` → `distributed/communication_op.py` → `tensor_model_parallel_all_reduce` → `distributed/device_communicators/cuda_communicator.py` → `all_reduce` | Picks the first backend that applies: NCCL symmetric memory, quick AR, FlashInfer AR, then **custom all-reduce** (`csrc/custom_all_reduce.cu`), with PyNCCL as the fallback |

### 3.3 Things that differ from the simple picture

- **There's no separate residual-add kernel.** The add is fused into `fused_add_rms_norm`, which the second norm call in each layer uses (the `residual` argument).
- **Attention runs as two ops, not one.** `unified_kv_cache_update` and `unified_attention_with_output` are registered as custom ops, so `torch.compile` treats them as opaque. These are the split points that piecewise CUDA graphs cut at (see [8. Piecewise graphs for mixed prefill and decode](#8-piecewise-graphs-for-mixed-prefill-and-decode)).
- **What actually launches can differ.** `torch.compile` fusion passes can merge some of these, for example all-reduce + RMSNorm, or RMSNorm + quant. Other attention backends (FlashInfer, Triton, which may be the default on Blackwell) replace the two FlashAttention rows. Quantized models swap `UnquantizedLinearMethod.apply` for the quant method's own `apply`.

## 4. What gets captured

### 4.1 Inside and outside the graph

The engine captures **one full forward pass of the model for a decode step**: embedding → all layers → final norm. The output is the final hidden states. A single `cudaGraphLaunch` then replaces the whole Python forward.

Things usually left **outside** the graph:

- **Scheduling:** picking which requests run, allocating KV blocks. This is CPU logic.
- **LM head (logits),** in vLLM. After the graph runs, `sample` in `v1/worker/gpu/model_runner.py` picks the hidden states it needs and computes their logits eagerly. Other engines may capture the LM head too, in which case the graph's output is the logits.
- **Sampling,** often. Top-p/top-k, penalties and per-request parameters vary a lot. vLLM runs its sampler eagerly after the graph. Some engines capture it too.
- **Detokenization and stop checks.**

### 4.2 Capture method

vLLM defines graphs by **stream capture**, never with the explicit node API (`cudaGraphAdd*Node`). Every place it captures a graph uses PyTorch's `torch.cuda.graph(...)` context manager. That includes:

- **Full graphs:** `CudaGraphManager.capture` in [`vllm/v1/worker/gpu/cudagraph_utils.py`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/cudagraph_utils.py#L456)
- **Piecewise graphs:** `CUDAGraphWrapper.__call__` in [`vllm/compilation/cuda_graph.py`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/compilation/cuda_graph.py#L234)

See [10. Where the capture code lives in vLLM](#10-where-the-capture-code-lives-in-vllm) for the full call path.

`torch.cuda.graph` is a thin wrapper around CUDA stream capture:

| `torch.cuda.graph` step | CUDA runtime call |
|---|---|
| enter the `with` block → `capture_begin` | `cudaStreamBeginCapture` |
| the model forward runs inside the block | kernels are recorded into the graph, not executed |
| exit the block → `capture_end` | `cudaStreamEndCapture` |

Stream capture is the only practical choice here. The forward pass is hundreds of kernels coming from cuBLAS, FlashAttention, NCCL and vLLM's own ops. Stream capture records all of them without vLLM needing to know what each library launches.

vLLM doesn't pass `capture_error_mode`, so it gets PyTorch's default, **`"global"`** (`cudaStreamCaptureModeGlobal`). In this mode, a potentially unsafe CUDA call made from any thread during capture, such as a sync `cudaMemcpy`, makes the capture fail instead of being silently left out of the graph.

### 4.3 Instantiation

vLLM never calls instantiate explicitly. It happens inside PyTorch, controlled by the `keep_graph` flag of `torch.cuda.CUDAGraph`:

- **`keep_graph=False` (the default):** `capture_end()` calls `instantiate()`, which runs `cudaGraphInstantiate`, then destroys the `cudaGraph_t` template. Only the executable `cudaGraphExec_t` is kept.
- **`keep_graph=True`:** the template is kept for inspection or editing. Instantiation happens on an explicit `instantiate()` call, or automatically on the first `replay()`.

vLLM creates every graph as a plain `torch.cuda.CUDAGraph()`, so it gets the default. Define and instantiate both happen in one iteration of the capture loop, for one batch size. Launch happens later, on every decode step. Mapped onto the three stages from [1.3 How it works](#13-how-it-works):

```python
# Startup: CudaGraphManager.capture (v1/worker/gpu/cudagraph_utils.py)
graph = torch.cuda.CUDAGraph()
with (
    capture_pool(self.pool, self.vllm_config) as pool,
    torch.cuda.graph(graph, pool, stream=self._capture_stream(desc)),
):                                                 # 1. define (stream capture)
    forward_fn(CUDAGraphMode.NONE)
    ...
# block exits: cudaStreamEndCapture + cudaGraphInstantiate   # 2. instantiate
self.graphs[desc] = graph                          # cached per batch descriptor

# Each decode step: CudaGraphManager.run_fullgraph
self.graphs[desc].replay()                         # 3. launch (cudaGraphLaunch)
```

The graph is never replayed under the name `graph`. It is stored in a dict and replayed by lookup. The replay calls in the production code are:

| Path | File → function | Call |
|---|---|---|
| FULL graphs | `v1/worker/gpu/cudagraph_utils.py` → `CudaGraphManager.run_fullgraph` | `self.graphs[desc].replay()` |
| PIECEWISE graphs | `compilation/cuda_graph.py` → `CUDAGraphWrapper.__call__` | `entry.cudagraph.replay()` |
| Breakable graphs | `compilation/breakable_cudagraph.py` | `cap.replay()` / `entry.capture.replay()` |

The expensive instantiate cost is therefore paid at server startup, once per batch-size bucket. It's part of the capture time under "Startup time" in [6. Batch-size buckets and padding](#6-batch-size-buckets-and-padding). The decode path only ever calls `replay()`, which is `cudaGraphLaunch`.

Checked against [PyTorch 2.16](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/cuda/graphs.py) and the vLLM commit from [3. Where these kernels live in vLLM](#3-where-these-kernels-live-in-vllm).

### 4.4 The private memory pool

The forward pass allocates intermediate and output tensors, and the captured kernels have their raw addresses baked in. If PyTorch handed one of those addresses to an unrelated tensor later, the next `replay()` would overwrite it. So everything allocated during capture comes from a **private pool** that stays reserved while the graph is alive, even after the Python tensors are freed. See [PyTorch's graph memory management docs](https://docs.pytorch.org/docs/stable/notes/cuda.html#graph-memory-management).

**Where it is.** The pool is in the GPU's **global memory**, next to the weights and the KV cache. It is a set of segments that PyTorch's caching allocator sets aside, with the bookkeeping kept on the CPU. "Private" is an allocator rule, not a hardware feature. It has nothing to do with CUDA **shared memory**, the small on-chip scratchpad inside each SM.

**What's in it.** The pool holds whatever the forward pass allocates during capture: the intermediate activations and any output tensors created inside the captured block.

**What's not in it.** The weights, the KV cache and the static input buffers ([5. The static-buffer problem](#5-the-static-buffer-problem)) are allocated before capture, so they stay in ordinary memory. The graph only stores their addresses, so the engine has to keep those tensors alive itself.

**Sharing one pool between graphs.** Passing the same `pool` to several captures lets them reuse each other's memory. This is safe only if:
- the graphs never run at the same time;
- each graph's output is consumed or copied out before another graph in the pool is replayed, because the next replay may overwrite it.

Decoding fits both rules, since each step replays one graph at a time. For the second rule, vLLM copies each FULL graph's output into a persistent buffer (`self.hidden_states`, written by `store_capture_output` in `cudagraph_utils.py`). vLLM keeps one global pool (`get_global_graph_pool` in `platforms/interface.py`), and both `CudaGraphManager` and `CUDAGraphWrapper` capture into it by default. [6. Batch-size buckets and padding](#6-batch-size-buckets-and-padding) covers the largest-first capture order that makes sharing work well.

## 5. The static-buffer problem

A graph bakes in **every pointer** it was captured with. Each step, though, has new token IDs, positions and KV locations. The solution is to allocate **persistent input buffers** once and capture the graph reading from them. Before each replay, the engine writes the new step's data into those buffers.

**How this differs from the private pool.** Both this section and [4.4 The private memory pool](#44-the-private-memory-pool) follow from baked-in addresses, but they cover different memory and different risks:
- **The private pool keeps others out.** It covers the intermediates created *during* capture. The risk is that something else reuses their memory and the next replay overwrites it. PyTorch handles this automatically by reserving the memory while the graph is alive.
- **Static buffers get new data in.** They cover the inputs allocated *before* capture. The risk is that new data lands at a different address and the replay reads old data. The engine handles this itself by allocating once and writing in place before each replay.

The output touches both. The forward pass produces its hidden states in the private pool, where replaying another graph that shares the pool could overwrite them. vLLM therefore copies them into a persistent buffer outside the pool, and that copy is captured as part of the graph. The weights and KV cache also need fixed addresses, but the engine doesn't refill them before each step: the weights don't change, and the graph itself writes the new K/V entries.

The code below is from vLLM, abridged: `...` marks omitted code, and the comments are mine.

**Allocated once at startup.** [`InputBuffers`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/input_batch.py#L23) in `v1/worker/gpu/input_batch.py` holds the per-token and per-request inputs:

```python
class InputBuffers:
    def __init__(self, max_num_reqs: int, max_num_tokens: int, device: torch.device):
        ...
        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        ...
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
```

[`BlockTables`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/block_table.py#L85) in `v1/worker/gpu/block_table.py` holds the KV-cache indices, and `ModelCudaGraphManager` in `cudagraph_utils.py` holds the output:

| Static buffer | Contents each step | Written by |
|---|---|---|
| `input_buffers.input_ids` | the last sampled token per sequence | `combine_sampled_and_draft_tokens` |
| `input_buffers.positions` | the current position, used for RoPE | `prepare_pos_seq_lens` |
| `input_buffers.seq_lens` | context length, used by attention | `prepare_pos_seq_lens` |
| `input_buffers.query_start_loc` | where each request's tokens start in the batch | `async_tensor_h2d` |
| `block_tables.input_block_tables` | the paged-KV block list per sequence | `gather_block_tables` |
| `block_tables.slot_mappings` | where in the KV cache this token's K/V gets written | `compute_slot_mappings` |
| `cudagraph_manager.hidden_states` | output, read after replay to compute logits | the graph itself (`store_capture_output`) |

**Each decode step** fills the buffers, replays, then reads the output. These lines come from `prepare_inputs`, `prepare_attn`, `execute_model` and `sample` in [`v1/worker/gpu/model_runner.py`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/model_runner.py#L1442):

```python
# prepare_inputs: write this step's data into the buffers the graph was captured with
query_start_loc = self.input_buffers.query_start_loc
async_tensor_h2d(query_start_loc_np, out=query_start_loc)
...
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    self.req_states.num_computed_tokens.gpu,
    self.input_buffers.positions,           # written in place
    self.input_buffers.seq_lens,            # written in place
)
...
logits_indices = combine_sampled_and_draft_tokens(
    self.input_buffers.input_ids,           # written in place
    idx_mapping,
    self.req_states.last_sampled_tokens,
    ...
)

# prepare_attn: fill the persistent block tables and slot mappings
block_tables = self.block_tables.gather_block_tables(...)
slot_mappings = self.block_tables.compute_slot_mappings(...)

# execute_model: no inputs are passed, the graph already knows the addresses
model_output = self.cudagraph_manager.run_fullgraph(batch_desc)

# sample: LM head, eager, outside the graph
sample_hidden_states = hidden_states[input_batch.logits_indices]
logits = self.model_state.compute_sample_logits(sample_hidden_states)
```

`run_fullgraph` calls `self.graphs[desc].replay()` and returns `self.hidden_states[: desc.num_tokens]`, a slice of the persistent output buffer. In an engine that captures the LM head ([4.1 Inside and outside the graph](#41-inside-and-outside-the-graph)), the output buffer would hold logits instead.

**Where the buffers live.** Their data is in the GPU's **global memory**, allocated in PyTorch's ordinary memory, not in the graph's private pool ([4.4 The private memory pool](#44-the-private-memory-pool)). `InputBuffers` is an ordinary Python object on the CPU. Each attribute is a GPU tensor: a small Python object holding the GPU address, shape and dtype, with the values themselves on the GPU. The address is therefore stored in two places:

1. **In the Python tensor on the CPU.** The functions above use this one to find where to write.
2. **Inside the graph.** The raw address was baked into each kernel's arguments at capture. `replay()` uses this copy and never looks at the Python tensor again.

Updating works only while both point to the same GPU memory, so every write has to be **in place**. That's why the functions above take the buffer as an argument, and why `async_tensor_h2d` has an `out` parameter that ends in `out.copy_(t, non_blocking=True)`. Without `out`, it returns a new tensor at a new address. Assigning that to `self.input_buffers.query_start_loc` would only change the CPU-side pointer, and the graph would keep reading the old address. Nothing raises an error: `replay()` just runs on stale data.

**Where the new values come from.** Most of them are already on the GPU. The last sampled tokens and the number of computed tokens are kept there, so `input_ids`, `positions` and `seq_lens` are filled by small GPU kernels with no trip through the CPU. New block IDs do come from the scheduler on the CPU. `apply_staged_writes` sends only the changes to a per-request table on the GPU, then `gather_block_tables` copies the rows for this batch into `input_block_tables`.

The **KV cache** fits this model naturally. With paged attention it is one big tensor allocated at startup, so its address never changes. Only the *indices* into it (block tables and slot mapping) change, and those live in static buffers.

This is also why the attention kernel must be **graph-friendly**. It has to take all variable data (sequence lengths, block tables) as device tensors, and it cannot make host-side decisions based on them. FlashInfer, for example, splits its work into a `plan()` step that runs on the CPU outside the graph and writes metadata into fixed buffers, and a `run()` step that is captured.

## 6. Batch-size buckets and padding

A graph's shapes are fixed, but the number of running requests changes every step. Engines handle this in two ways:

1. **Capture several graphs at startup**, one per batch size in a bucket list. vLLM's default is roughly `[1, 2, 4, 8, 16, 24, 32, …]`, ending at `max_num_seqs` or 512, whichever is smaller. Data-center Blackwell GPUs get a different, wider default.
2. **At runtime, pad up** to the nearest captured size. With 13 live requests, the engine replays the bs=16 graph, and the 3 padding slots compute garbage that is ignored.

The tradeoffs:

- **Padding waste:** continuous batching doesn't remove this. It avoids padding short sequences and holding slots for finished ones, but the live request count still rarely matches a captured size. The cost is small: each padding slot is one dummy token per step, and at small batch sizes the GPU is underutilized anyway.
- **Above the largest bucket,** the engine falls back to eager mode. This is fine because large batches are compute-bound, so launch overhead matters less. The relevant knobs are vLLM's `max_decode_cudagraph_capture_requests` and SGLang's `--cuda-graph-max-bs-decode`.
- **Startup time:** capturing dozens of graphs makes the server noticeably slower to start. The cost grows with the number of graphs and the size of the model.
- **Memory:** every graph needs its own intermediate activations. Engines therefore capture **largest-first** and make all graphs **share one memory pool**, so the smaller graphs reuse the largest one's allocations. `torch.cuda.graph(..., pool=...)` exposes this. See [4.4 The private memory pool](#44-the-private-memory-pool).

**Where this lives in vLLM:**

| Point | File → function |
|---|---|
| Default bucket list | `config/vllm.py` → `VllmConfig._set_cudagraph_sizes`, then `_split_cudagraph_capture_sizes`, which resolves separate prefill (token) and decode (request) sizes |
| Largest-first order | `v1/worker/gpu/cudagraph_utils.py` → `CudaGraphManager._init_candidates`, which sorts the sizes to capture by `num_tokens`, descending |
| Padding the inputs | `v1/worker/gpu/model_runner.py` → `GPUModelRunner.prepare_inputs`, which slices the static buffers to `num_tokens_after_padding` and `num_reqs_padded` |
| Shared memory pool | `platforms/interface.py` → `get_global_graph_pool`, which creates one pool handle and returns it to every caller |

The capture loop is in [10.2 The capture loop](#102-the-capture-loop), and picking a bucket at runtime is in [10.4 Choosing and replaying a graph at runtime](#104-choosing-and-replaying-a-graph-at-runtime).

## 7. Tensor parallelism

An **all-reduce** is a communication step between GPUs. Each GPU starts with its own tensor of the same shape, the tensors are combined element by element (usually summed), and **every GPU ends up with the full result**:

```
GPU 0: [1, 2]   ─┐                  ┌─► GPU 0: [11, 22]
                 ├─ all-reduce sum ─┤
GPU 1: [10, 20] ─┘                  └─► GPU 1: [11, 22]
```

Tensor parallelism splits each layer's weight matrices across GPUs, so each GPU computes only part of the answer. In the common layout, every layer needs two all-reduces:

1. **After attention:** the output projection (`o_proj`) is split so that each GPU produces a partial sum of the output, and the all-reduce adds them up.
2. **After the MLP:** the same happens with the down projection (`down_proj`).

After each one, every GPU holds the same complete hidden states and can continue.

In vLLM's Llama layer (`model_executor/models/llama.py`), they fall here:

```
input_layernorm             full hidden states on every GPU
qkv_proj   (column)         each GPU computes its own heads
rotary_emb, attn            each GPU works on its own heads
o_proj     (row)            each GPU has a partial sum  → ALL-REDUCE 1
post_attention_layernorm    full hidden states again
gate_up_proj (column)       each GPU computes its own MLP features
act_fn (SiLU·mul)           elementwise, on its own features
down_proj  (row)            each GPU has a partial sum  → ALL-REDUCE 2
```

The pattern is **split by columns, work locally, split by rows, then all-reduce**, a layout popularized by [Megatron-LM](https://arxiv.org/abs/1909.08053). The all-reduces sit at these two points for four reasons:

- **Nothing earlier needs communication.** A column-parallel layer gives each GPU a complete set of some output features. Attention heads are independent and SiLU·mul is elementwise, so each GPU can keep working on its own share. The row-parallel layer that follows takes that split output directly as its input.
- **It can't be put off any longer.** After `o_proj` or `down_proj`, each GPU holds only one term of the sum $Y = X_1A_1 + X_2A_2 + \dots + X_pA_p$. The next step is RMSNorm, which is nonlinear, so normalizing each term and adding afterwards gives a different answer. The next column-parallel layer also needs the complete vector.
- **The alternatives cost more.** Gathering after every split layer would take four collectives per layer instead of two. Communicating before `down_proj` would move a larger tensor (in Llama 3 8B, the MLP's inner size is 14,336 and the hidden size is 4,096). Gathering before `o_proj` would still take one collective, but every GPU would have to run the whole `o_proj` instead of its share.
- **The two can't be merged into one,** because the MLP's input depends on the finished attention output.

These all-reduces can live inside the graph because:

- [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html), NVIDIA's library for communication between GPUs, [supports stream capture](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html).
- vLLM's and SGLang's **custom all-reduce** kernels (which use P2P / NVLink) use **pre-registered IPC buffers** at fixed addresses, which is exactly what graphs need. Buffers allocated during capture get registered after it finishes.

Capturing all-reduce is a big win, because the all-reduce launches are themselves part of the overhead problem. An 80-layer model does about 160 of them per decode step, and each carries only about one hidden vector per sequence, so launch overhead is a large share of the cost. They also sit in the middle of every layer. If they couldn't be captured, the graph would have to be split at each one, losing most of the benefit.

**How all-gather differs.** An **all-gather** joins the pieces end to end instead of adding them:

```
GPU 0: [1, 2]   ─┐               ┌─► GPU 0: [1, 2, 10, 20]
                 ├─ all-gather  ─┤
GPU 1: [10, 20] ─┘               └─► GPU 1: [1, 2, 10, 20]
```

How the weights are split decides which one is needed. A row-parallel layer gives each GPU an incomplete value for every output feature, so the pieces must be added. A column-parallel layer gives each GPU complete values for some of the features, so they only need joining.

An all-gather can be captured just like an all-reduce. It becomes part of the graph if it runs inside the captured forward pass. For plain Llama decoding with a full graph, none does:

- **Inside a layer, it's skipped.** `qkv_proj` and `gate_up_proj` are created with `gather_output=False`, because the next steps work on the split output directly.
- **After the LM head, it's outside the graph.** Each GPU has logits for only part of the vocabulary, and `_gather_logits` in `model_executor/layers/logits_processor.py` joins them. The LM head runs eagerly after the graph (see [4.1 Inside and outside the graph](#41-inside-and-outside-the-graph)), so this does too.

Other models do have all-gathers in the forward pass:

- **Layers with `gather_output=True`:** in `model_executor/models/zamba2.py`, the first adapter projection gathers its output, because the column-parallel projection after it needs the complete vector.
- **Sequence parallelism:** some models, such as DeepSeek V4, can also split the tokens across GPUs between matrix multiplies. This replaces an all-reduce with a reduce-scatter, followed later by an all-gather. The helpers are in `models/common/ops/sequence_parallel.py`.

**Where this lives in vLLM**, following one all-reduce from the layer down:

| Step | File → function |
|---|---|
| `o_proj` and `down_proj` are created as `RowParallelLinear` | `model_executor/models/llama.py` → `LlamaAttention.__init__`, `LlamaMLP.__init__` |
| The layer multiplies, then all-reduces its partial sum | `model_executor/layers/linear.py` → `RowParallelLinear.forward`, which calls `tensor_model_parallel_all_reduce` |
| A backend is chosen (custom kernels, NCCL, and others) | `distributed/device_communicators/cuda_communicator.py` → `CudaCommunicator.all_reduce` |
| The custom all-reduce runs | `distributed/device_communicators/custom_all_reduce.py` → `CustomAllreduce.custom_all_reduce`. While a graph is being captured, it uses the input buffer directly. In eager mode, it first copies the input into a pre-registered buffer |
| Buffers are registered after capture | same file → `CustomAllreduce.capture`, a context manager that calls `register_graph_buffers` on exit. `graph_capture` in `distributed/parallel_state.py` enters it around the whole capture loop |

## 8. Piecewise graphs for mixed prefill and decode

**Chunked prefill** batches prefill chunks together with decode tokens in a single forward pass. That makes total token counts and attention patterns irregular, which breaks full-graph capture. vLLM's answer is **piecewise CUDA graphs**:

- The model graph is split **at the attention operations**. `torch.compile` usually does this. For some model architectures, vLLM uses breakable graphs by default instead (see [10.3 Piecewise capture inside the compiled model](#103-piecewise-capture-inside-the-compiled-model)).
- The pieces between attention calls (norms, GEMMs, activations, all-reduce) depend only on the **number of tokens**, not on how those tokens are split across requests. Those pieces are captured as graphs per token-count bucket.
- **Attention runs eagerly** between graph pieces, so it can handle any mix of prefill and decode.

This keeps most of the launch savings while allowing arbitrary batching. vLLM's usual default is `FULL_AND_PIECEWISE` mode, which uses full-graph capture for pure-decode batches (attention included, when the backend supports it) and piecewise graphs for mixed batches.

**Where this lives in vLLM:**

| Point | File → function |
|---|---|
| Which ops to split at | `config/compilation.py` → `CompilationConfig._attention_ops`, copied into `splitting_ops` by `set_splitting_ops_for_v1` |
| Doing the split | `compilation/backends.py` → `split_graph`, which puts those ops in their own pieces |
| Full graphs for decode, piecewise for mixed batches | `config/compilation.py` → `CUDAGraphMode.decode_mode` and `mixed_mode` |
| Telling the two batch types apart | `v1/worker/gpu/model_runner.py` → `GPUModelRunner.execute_model`, which gets the uniform token count from `gather_batch_req_state` and passes it to dispatch |

Capturing each piece is covered in [10.3 Piecewise capture inside the compiled model](#103-piecewise-capture-inside-the-compiled-model), and dispatch in [10.4 Choosing and replaying a graph at runtime](#104-choosing-and-replaying-a-graph-at-runtime).

## 9. Speculative decoding

Speculative decoding fits graphs very well, because the draft model's step is **even smaller** and therefore even more launch-bound:

- **Draft steps:** a small draft model, or EAGLE/MTP heads, runs k tiny forwards per step. Engines capture these. In vLLM, the draft prefill produces the first draft token, and the other k−1 steps either replay one graph per step or run as a single graph that covers all of them.
- **Verification:** the target model processes `bs × (k+1)` tokens. That is a fixed shape for a given bs and k, so it is also capturable.

When all the draft steps are in a single graph, the number of steps is frozen into it, like any other control flow (see [1.4 Key constraints](#14-key-constraints)). If vLLM is set to vary k with the batch size, it captures a separate graph for each k.

**Where this lives in vLLM:**

| Point | File → function |
|---|---|
| Draft capture starts | `v1/worker/gpu/model_runner.py` → `GPUModelRunner.capture_model`, which calls `self.speculator.capture()` after capturing the target model's graphs |
| Draft graphs (EAGLE, MTP, small draft models) | `v1/worker/gpu/spec_decode/autoregressive/speculator.py` → `AutoRegressiveSpeculator.capture`, which captures prefill and decode graphs separately |
| One replay per draft step | same file → `_multi_step_decode` |
| One graph for all the remaining draft steps | same file → `_fused_multi_step_decode`, replayed by `_run_fused_multi_step_decode` |
| A separate graph for each k | `v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py` → `SpeculatorCudaGraphManager.capture` and `specialize_spec_tokens` |
| Verification size, k+1 tokens per request | `config/vllm.py` → `VllmConfig.uniform_decode_query_len`, which returns `1 + num_speculative_tokens` |

## 10. Where the capture code lives in vLLM

The capture code is split between two places. The model runner's graph manager captures **full graphs** directly. A `torch.compile` wrapper captures **piecewise graphs**, one per piece. The model runner code is in `v1/worker/gpu/`.

### 10.1 What triggers capture at startup

| Step | File → function |
|---|---|
| Worker warmup | `v1/worker/gpu_worker.py` → `_compile_or_warm_up_model`, which calls `self.model_runner.capture_model()` |
| Runner entry | `v1/worker/gpu/model_runner.py` → `GPUModelRunner.capture_model`. It freezes the GC, then calls `self.cudagraph_manager.capture(...)` for the decoder, and also captures the speculator and encoder graphs when those are present |
| Build per-size inputs | `v1/worker/gpu/cudagraph_utils.py` → `ModelCudaGraphManager.capture`, which builds a `forward_fn` for each batch descriptor, and `prepare_inputs_to_capture`, which fills the static buffers with dummy data |

### 10.2 The capture loop

`v1/worker/gpu/cudagraph_utils.py` → **`CudaGraphManager.capture`** is the core. For each mode, **PIECEWISE first, then FULL**, and for each batch-size descriptor it:

1. runs a warmup forward eagerly (`forward_fn(CUDAGraphMode.NONE)`)
2. captures:
    - **FULL:** `torch.cuda.graph(graph, pool, stream=...)` around the entire forward, stored in `self.graphs[desc]`.
    - **PIECEWISE:** calls `forward_fn(CUDAGraphMode.PIECEWISE)`. The pieces capture themselves inside the model, as shown in the next subsection.

PIECEWISE goes first so the FULL graphs fit inside the memory pool the widest piecewise graph already allocated. That's the shared memory pool from [6. Batch-size buckets and padding](#6-batch-size-buckets-and-padding).

### 10.3 Piecewise capture inside the compiled model

| Piece | File → function |
|---|---|
| The wrapper that captures and replays | `compilation/cuda_graph.py` → **`CUDAGraphWrapper.__call__`**. On the first call for a batch size it captures with `torch.cuda.graph(...)`. On later calls it checks that input addresses haven't changed, then calls `entry.cudagraph.replay()` |
| Where each piece gets wrapped (default, Dynamo splitting) | `compilation/backends.py` → `wrap_with_cudagraph_if_needed` wraps each split submodule (the parts between attention ops) in `CUDAGraphWrapper(runtime_mode=PIECEWISE)` |
| Where each piece gets wrapped (Inductor graph partition) | `compilation/decorators.py` → `maybe_use_cudagraph_partition_wrapper` |
| Platform hook | `platforms/cuda.py` → `get_static_graph_wrapper_cls` returns `"vllm.compilation.cuda_graph.CUDAGraphWrapper"` |
| Alternative: breakable graphs | `compilation/breakable_cudagraph.py`. One capture covers the whole forward, ending capture at each attention or KV-cache op, running that op eagerly, then resuming. Used when `CudaGraphManager.use_breakable_cg` is set |

See [8. Piecewise graphs for mixed prefill and decode](#8-piecewise-graphs-for-mixed-prefill-and-decode) for why the split points are the attention ops.

### 10.4 Choosing and replaying a graph at runtime

| Step | File → function |
|---|---|
| Pick a graph for this batch | `CudaGraphManager.dispatch`: the smallest captured descriptor that covers `num_tokens`, which is the padding-to-bucket step. Returns an eager (`NONE`) descriptor if nothing fits. Called from `v1/worker/gpu/attn_utils.py` and `dp_utils.py` |
| Replay | `GPUModelRunner.execute_model`: **FULL** → `cudagraph_manager.run_fullgraph(desc)`, which calls `self.graphs[desc].replay()`. **PIECEWISE** → `run_pw_graph`, which calls the compiled model under `set_forward_context(cudagraph_runtime_mode=PIECEWISE)`, and each `CUDAGraphWrapper` replays its own piece |

### 10.5 Configuration

- `config/compilation.py` → `CUDAGraphMode`: `NONE`, `PIECEWISE`, `FULL`, `FULL_DECODE_ONLY` (FULL for decode, NONE otherwise), `FULL_AND_PIECEWISE` (FULL for decode, PIECEWISE otherwise).
- The buckets are also set on `CompilationConfig`, in the same file: `decode_cudagraph_capture_request_sizes` (request counts for decode graphs) and `prefill_cudagraph_capture_token_sizes` (token counts for prefill and mixed batches).

## 11. Rules of thumb

### 11.1 When a graph helps

- **Compare each kernel's GPU time with its launch cost.** Kernels shorter than a launch gain a lot from a graph. Kernels much longer than a launch gain almost nothing, because the CPU already stays ahead. At small batch sizes, estimate a GEMM's time as weight bytes ÷ memory bandwidth, since reading the weights dominates.
- **Replay is cheap, not free.** Its cost still grows with the number of kernels in the graph, and every kernel has a minimum GPU time. Fusing small kernels therefore helps even after capture.

### 11.2 Capture and correctness

- **Always warm up before capture.** The first call of an operation may do one-time work such as autotuning, JIT compilation or lazy initialization. Inside a capture, that work can make forbidden calls and break the capture, or be recorded and run again on every replay.
- **Most mistakes are silent.** Stale inputs, frozen branches and old output tensors all give wrong results with no error. Compare the graph's output with eager output before trusting it.

### 11.3 Graph lifetime

A graph has a lifetime, and whatever it captured has to be managed with it.

- **Destroy graphs before the resources they captured.** At shutdown, release the graphs first (`CUDAGraph.reset()`, or drop the last reference), then destroy the communicators. NCCL's teardown [waits until every graph that captured the communicator is gone](https://github.com/NVIDIA/nccl/blob/v2.28.9-1/src/init.cc#L2231), so the wrong order hangs forever. RCCL, AMD's version of NCCL, behaves the same way: vLLM's [`shutdown`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/model_runner.py#L2451) clears its graphs explicitly on AMD GPUs for this reason.
- **If a captured buffer has to move, drop the graph and capture again.** The graph still holds the old address. vLLM's [`release_graphs`](https://github.com/vllm-project/vllm/blob/cbe948fe0c7f3db65b9f5bc9ec50754c706d0cd9/vllm/v1/worker/gpu/cudagraph_utils.py#L433) does this when a workspace is reallocated.
- **A hang at shutdown may be a lifetime bug, not a communication bug.** The error can come from a watchdog and blame a stuck collective. Check first for graphs that were never released.

## 12. Impact and limitations

**Impact.** At batch size 1 to small batches, graphs can give **noticeably higher decode throughput and lower per-token latency** than eager PyTorch. How much depends on the model, the GPU and the CPU, so measure it on your own setup. [gpt-fast](https://github.com/meta-pytorch/gpt-fast)'s well-known speedups come largely from `torch.compile(mode="reduce-overhead")`, which is CUDA graphs under the hood. The gain shrinks as batch size grows and GEMMs start to dominate.

**Limitations and gotchas:**

- **No host syncs in the forward pass.** No `.item()`, no data-dependent Python branching, no dynamic allocation. Any of these breaks capture, or silently freezes one code path.
- **Debugging is harder.** Errors surface at replay time, and profiles show one opaque launch. Engines offer an "enforce eager" flag (vLLM: `--enforce-eager`) for debugging.
- **LoRA, multi-modal inputs and MoE.** Variable adapters or expert routing must be expressed through device-side indices in static buffers, not through Python control flow. For MoE, that means routing computed on the GPU, plus grouped GEMM kernels that read expert offsets from device memory.

## References

- [CUDA Programming Guide – CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- [CUDA Runtime API – Graph Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html)
- [NCCL – Using NCCL with CUDA Graphs](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)
- [PyTorch – CUDA semantics (CUDA Graphs)](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [PyTorch – `torch.cuda.graph`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html)
- [vLLM – CUDA Graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/)
- [SGLang – Server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)
- [FlashInfer – Attention API](https://docs.flashinfer.ai/api/attention.html)
