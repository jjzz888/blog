---
layout: post
title: "CUDA Series: Concurrency"
date: 2026-12-13 00:00:00 +0800
categories: [cuda, gpu, notes]
---

## Table of contents

- [1. What a stream is](#1-what-a-stream-is)
- [2. Pinned memory](#2-pinned-memory)
- [3. Pipelining copies and kernels](#3-pipelining-copies-and-kernels)
- [4. The default stream: legacy vs per-thread](#4-the-default-stream-legacy-vs-per-thread)
- [5. Blocking vs non-blocking streams](#5-blocking-vs-non-blocking-streams)
- [6. Stream priorities](#6-stream-priorities)
- [7. Streams on multiple GPUs](#7-streams-on-multiple-gpus)
- [8. Events](#8-events)
- [9. Host functions in a stream](#9-host-functions-in-a-stream)
- [10. Streams and Unified Memory](#10-streams-and-unified-memory)
- [References](#references)
- [Appendix A: CUDA API in this note](#appendix-a-cuda-api-in-this-note)
- [Appendix B: Terminology](#appendix-b-terminology)

## 1. What a stream is

A **stream** is an **in-order queue of GPU work**. You put operations into it, such as kernel launches, memory copies and prefetches, and the GPU runs them **one after another, in the order they were queued**. Operations in **different** streams have no ordering between them, so the GPU may run them at the same time. That is the basis of concurrency in CUDA.

Streams work because GPU calls are **asynchronous**: a kernel launch or an `…Async` call only *enqueues* the work and returns at once, often before the work has started. The CPU keeps going, and the order of the work on the GPU comes from the stream, not from the CPU waiting.

`cudaStream_t` is the **handle** type for a stream: an opaque pointer to a structure inside the CUDA driver. You never look inside it. You only pass it to calls that take a stream.

**Example: three operations run in order in one stream**

```cpp
cudaStream_t stream;                                 // handle variable; refers to no stream yet
cudaStreamCreate(&stream);                           // driver creates a stream and writes its handle here

cudaMemcpyAsync(d_in, h_in, bytes,
                cudaMemcpyHostToDevice, stream);     // 1. copy input to the GPU
kernel<<<grid, block, 0, stream>>>(d_in, d_out);     // 2. starts after 1 (4th launch parameter = stream)
cudaMemcpyAsync(h_out, d_out, bytes,
                cudaMemcpyDeviceToHost, stream);     // 3. starts after 2
cudaStreamSynchronize(stream);                       // CPU waits until 1–3 are done

cudaStreamDestroy(stream);                           // release the stream
```

`cudaStreamCreate(&stream)` doesn't run anything on the GPU. It only sets up the queue. You pass `&stream` because the function fills in your variable, the same way `cudaMallocManaged(&data, …)` fills in `data`.

`cudaMemcpyAsync` puts a copy into the stream named by its last argument and usually returns before any bytes have moved. "Async" means **asynchronous with respect to the CPU**, not out of order: inside its stream the copy still waits for earlier work and holds back later work. That is why the two copies and the kernel launch return almost at once and the CPU only waits at `cudaStreamSynchronize`. Until that sync, don't change `h_in` or read `h_out`, because the copies may not have happened yet. For a real overlap the host buffer must be [pinned](#2-pinned-memory). With pageable memory the driver first copies the data through a staging buffer, and the call can become partly or fully synchronous.

`cudaMemcpy` is the blocking form: "copy now and wait", always in the default stream.

| | `cudaMemcpy` | `cudaMemcpyAsync` |
|---|---|---|
| Stream | Always the default stream | The stream you pass (`0` = default) |
| Returns | Usually after the copy has finished, so the CPU blocks | Usually right after the copy is queued |
| Overlap with kernels or other copies | No | Yes, with pinned host memory and a stream other than the legacy default |
| Host buffer safe to reuse right after the call | Yes | Only after a sync (`cudaStreamSynchronize`, an event, …) |

The exact rules, including the pageable-memory cases, are in [API synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html).

`cudaStreamSynchronize(stream)` blocks the calling CPU thread until all work queued in `stream` **before the call** has finished. Here that is the two copies and the kernel, so after it returns `h_out` holds the result and `h_in` can be reused. It waits for that one stream only. Other streams keep running, and work queued later isn't included. It also reports errors from the stream's earlier async work, such as a kernel that faulted.

`cudaDeviceSynchronize()` is the broad form. It waits for all earlier work on the **current device**, in every stream, including work queued by other host threads.

| | `cudaStreamSynchronize(s)` | `cudaDeviceSynchronize()` |
|---|---|---|
| Waits for | Earlier work in stream `s` | Earlier work in all streams on the current device |
| Other streams | Keep running; the CPU doesn't wait for them | Waited for too |
| Multiple GPUs | One stream, on whichever GPU it belongs to | Current device only; loop with `cudaSetDevice` to cover several |
| Effect on overlap | Small; other streams' pipelines keep going | Large; the CPU can't queue new work until the GPU is idle |

Use `cudaStreamSynchronize` when the CPU needs one stream's results, for example to process a finished chunk while other chunks keep running. Keep `cudaDeviceSynchronize` for "everything must be done" points: the end of the program, timing the whole run on the CPU, or finding which kernel failed while debugging. Inside a pipeline it wipes out the overlap streams give you. For narrower waits, and for making one stream wait for another without blocking the CPU, see [Events](#8-events).

**Do you need your own stream?** Not for ordering. Every program has a **default stream**, used whenever you pass no stream (`kernel<<<grid, block>>>`) or pass `0`. Code that only uses the default stream is correct and runs in order. Streams you create pay off when you want **overlap**, for example running chunk *k*'s kernel while chunk *k+1* copies in on another stream (see [Pipelining copies and kernels](#3-pipelining-copies-and-kernels)). (For async copies to overlap, the host buffer must be [pinned](#2-pinned-memory).)

Being in different streams only *allows* overlap. Whether work really runs at the same time depends on free hardware: enough idle SMs for a second kernel, and a free copy engine for each copy direction.

**Is a stream software or hardware?** Mostly software, backed by hardware. A stream is a queue that the driver keeps for you, so you can create many of them, and creating one runs nothing on the GPU. The driver feeds streams into a fixed number of **hardware work queues** on the GPU (NVIDIA calls this Hyper-Q), and the GPU's front end takes work from them: kernels go to the block scheduler, copies to the copy engines. The number of queues the driver uses is set by the `CUDA_DEVICE_MAX_CONNECTIONS` environment variable, from 1 to 32 with a default of 8 (see [Environment Variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)). With more streams than queues, several streams share one queue, and work in unrelated streams can end up waiting on each other, a **false dependency**.

**Streams vs threads, blocks and warps.** They work at different levels. A stream orders whole **operations**, such as kernels and copies. Threads, blocks and warps are how **one kernel** runs:

| Level | What it is | Who decides it | Runs on |
|---|---|---|---|
| Stream | Ordered queue of operations (kernels, copies, prefetches, events, host functions) | You, from the CPU | Driver, hardware queues, GPU front end |
| Kernel (grid) | One operation in a stream: a grid of blocks | You, with `<<<grid, block, …, stream>>>` | Whole GPU |
| Block | Group of threads that share shared memory and can sync with `__syncthreads()` | You (block size) | One SM, for its whole life |
| Warp | 32 threads that the hardware runs together | Hardware (groups of 32 consecutive threads) | An SM's warp schedulers |
| Thread | One instance of the kernel code | You (the kernel) | A lane in a warp |

How they connect at run time:

1. **The stream decides *when* a kernel may start.** Its blocks become eligible only once all earlier work in its stream has finished. Inside the kernel nothing changes: threads, blocks and warps run the same whichever stream the kernel is in.
2. **The block scheduler hands out blocks** to SMs that have enough free registers, shared memory and thread slots.
3. **Kernels from different streams can share the GPU, even the same SM.** When two kernels run at once, the scheduler hands out blocks from both, and one SM can hold blocks of both if resources allow. Its warp schedulers then switch between warps of both kernels, just as they switch between warps of one kernel. [Stream priority](#6-stream-priorities) acts at step 2, deciding which kernel's waiting blocks get freed SMs first.
4. **Nothing is shared across kernels.** Threads in one kernel can't `__syncthreads()` with threads in another or use the other kernel's shared memory. Streams only order whole operations.

As a CPU comparison, a stream is like a **task queue** and a kernel is one task in it. Blocks, warps and threads are the workers and SIMD lanes that carry out a single task. Several queues let the GPU work on several tasks at once, but how each task is split up is decided by its launch configuration and the hardware, not by the stream.

For the API details, see [Stream Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) in the CUDA Runtime API reference and [CUDA Programming Guide §2.5 Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

## 2. Pinned memory

**Pinned** (or **page-locked**) memory is host memory that the operating system promises never to swap to disk or move to another physical address.

That promise is what the GPU needs for copies. Copies between the CPU and the GPU are done by the GPU's **copy engines** using DMA: they read or write physical memory directly, without the CPU, so the pages must stay in one place for the whole copy.

- **Pageable memory**, from `malloc` or `new`, gives no such promise. The driver first copies your data into a small pinned **staging buffer** of its own and then DMAs from there. That costs an extra CPU-side copy, and it is why a `cudaMemcpyAsync` from pageable memory can become partly or fully synchronous.
- **Pinned memory** lets the copy engine DMA straight from or into your buffer, with no staging copy.

**When you need it:**

1. **Overlap.** For `cudaMemcpyAsync` to really run in the background, alongside kernels in other streams and alongside the CPU, the host buffer must be pinned.
2. **Bandwidth.** Pinned transfers skip the staging copy, so they usually get closer to the PCIe or NVLink peak.
3. **Zero-copy access.** Pinned memory allocated with `cudaHostAllocMapped` can be read by a kernel directly over the bus, with no explicit copy. This is useful for small data or data that is read only once.

**When you don't:** in simple blocking code, plain `cudaMemcpy` from pageable memory is correct, just slower. Managed memory from `cudaMallocManaged` doesn't need it either, because the driver moves those pages itself, by page faults or by `cudaMemPrefetchAsync`.

You get pinned memory by allocating it with `cudaMallocHost` or `cudaHostAlloc` (freed with `cudaFreeHost`), or by pinning a buffer you already have with `cudaHostRegister` (undone with `cudaHostUnregister`). With pinned buffers, a copy in one stream can overlap a kernel in another:

**Example: a copy overlapping a kernel, using a pinned buffer**

```cpp
float *h_a;                                          // host pointer, filled in below
cudaMallocHost(&h_a, bytes);                         // pinned host buffer: the copy engine can DMA from it

cudaStream_t s1, s2;                                 // two stream handles
cudaStreamCreate(&s1);                               // stream for the copy
cudaStreamCreate(&s2);                               // stream for the kernel

cudaMemcpyAsync(d_a, h_a, bytes,
                cudaMemcpyHostToDevice, s1);         // copy engine moves h_a to the GPU...
kernel<<<grid, block, 0, s2>>>(d_b);                 // ...while the SMs run a kernel on other data

while (cudaStreamQuery(s1) == cudaErrorNotReady) {   // non-blocking: is the copy still running?
    doCpuWork();                                     // CPU does other work in the meantime
}                                                    // s1 is idle: the copy has finished
cudaStreamSynchronize(s2);                           // CPU waits for the kernel
cudaStreamDestroy(s1);                               // release both streams
cudaStreamDestroy(s2);
cudaFreeHost(h_a);                                   // free the pinned buffer
```

The two operations must be independent: the kernel works on `d_b`, not on the `d_a` being copied in. If `h_a` came from `malloc`, the copy would go through the staging buffer and would likely not overlap the kernel.

`cudaStreamQuery(s1)` checks a stream without blocking. It returns `cudaSuccess` once all work queued in the stream has finished, and `cudaErrorNotReady` while some is still running. Here the CPU uses it to keep doing its own work until the copy is done, instead of sitting idle in `cudaStreamSynchronize`. It is the stream counterpart of `cudaEventQuery`.

**What keeps running while the copy engine moves `h_a`.** With a pinned buffer:

- **The CPU, yes.** `cudaMemcpyAsync` only queues the copy and returns, and the copy engine moves the bytes by DMA without the CPU. The one rule is that the CPU must not write to `h_a` until the copy has finished, or the GPU may receive half-old, half-new data.
- **Other streams, if the hardware they need is free.** Being in different streams only *allows* work to run at the same time:

| Work in another stream | Runs during the copy? |
|---|---|
| A kernel | Yes. Kernels run on the SMs, and the copy uses a copy engine. That is the overlap in the example. |
| A device-to-host copy | Usually yes. Most GPUs have a separate copy engine for each direction. `cudaDeviceProp::asyncEngineCount` gives the number, and 2 means both directions can run at once. |
| Another host-to-device copy | Not really in parallel. It shares that direction's copy engine and bus with the first copy, so the two run one after the other or split the bandwidth. |
| Work in the legacy default stream | No. It waits for `s1` to finish, and work queued in `s1` after it waits for it in turn (see [The default stream](#4-the-default-stream-legacy-vs-per-thread)). |

Even when everything does run at once, it all shares the GPU's memory bandwidth, so a kernel that reads a lot of memory may run somewhat slower while a copy is in progress.

Pinning has costs:

- **Slow allocation.** Allocating pinned memory is slow and can wait for the whole device (see [Blocking vs non-blocking streams](#5-blocking-vs-non-blocking-streams)). Allocate it once, up front, and reuse it rather than allocating per transfer.
- **Less memory for the OS.** Pinned pages are taken out of the OS's pageable pool, and pinning too much slows down the rest of the system. Pin only the buffers you actually transfer.

For the API details, see [Memory Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html) in the CUDA Runtime API reference.

## 3. Pipelining copies and kernels

The main use of streams is a **pipeline**: split the data into chunks, and give each chunk its own copy in, kernel and copy out. Chunks in different streams have no ordering between them, so the GPU can work on several chunks at once.

Take a vector operation that copies `x` to the GPU, runs a kernel, and copies `y` back. Without streams, each step waits for the one before:

**Timeline: without streams, the steps run one after another**

<div><svg viewBox="0 0 790 180" width="100%" style="max-width:790px" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" role="img" aria-label="Without streams: copy in, kernel and copy out run one after another"><title>Without streams: copy in, kernel and copy out run one after another</title><text x="108" y="29.5" font-size="13" text-anchor="end" fill="currentColor">Copy H→D</text><text x="108" y="71.5" font-size="13" text-anchor="end" fill="currentColor">Kernel</text><text x="108" y="113.5" font-size="13" text-anchor="end" fill="currentColor">Copy D→H</text><rect x="120" y="8" width="320" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="280" y="29.6" font-size="13" text-anchor="middle" fill="#1a1a1a">copy all of x</text><rect x="440" y="50" width="160" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="520" y="71.5" font-size="13" text-anchor="middle" fill="#1a1a1a">kernel</text><rect x="600" y="92" width="160" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="680" y="113.5" font-size="13" text-anchor="middle" fill="#1a1a1a">copy all of y</text><line x1="120" y1="148" x2="780" y2="148" stroke="#888" stroke-width="1"/><text x="780" y="140" font-size="12" text-anchor="end" fill="#888">time →</text><line x1="120" y1="142" x2="120" y2="154" stroke="#888" stroke-width="1"/><text x="120" y="167" font-size="12" text-anchor="start" fill="#888">0</text><line x1="760" y1="142" x2="760" y2="154" stroke="#888" stroke-width="1"/><text x="760" y="167" font-size="12" text-anchor="end" fill="#888">done</text></svg></div>

Split into chunks, with each chunk going to the next stream in turn, the three steps of different chunks overlap. While chunk *k*'s kernel runs, chunk *k+1* is copying in and chunk *k−1* is copying out:

**Timeline: with chunks spread over streams, the steps overlap**

<div><svg viewBox="0 0 790 228" width="100%" style="max-width:790px" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" role="img" aria-label="With chunks in two streams: copies in, kernels and copies out of different chunks overlap"><title>With chunks in two streams: copies in, kernels and copies out of different chunks overlap</title><defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#666" fill-opacity="0.6"/></marker></defs><text x="108" y="22" font-size="12" text-anchor="end" fill="currentColor">Stream:</text><text x="108" y="61.5" font-size="13" text-anchor="end" fill="currentColor">Copy H→D</text><text x="108" y="103.5" font-size="13" text-anchor="end" fill="currentColor">Kernel</text><text x="108" y="145.5" font-size="13" text-anchor="end" fill="currentColor">Copy D→H</text><rect x="120" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="146.7" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x0</text><rect x="173.3" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="186.7" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k0</text><rect x="200" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="213.3" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y0</text><text x="146.7" y="22" font-size="12" text-anchor="middle" fill="currentColor">s0</text><rect x="173.3" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="200" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x1</text><rect x="226.7" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="240" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k1</text><rect x="253.3" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="266.7" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y1</text><text x="200" y="22" font-size="12" text-anchor="middle" fill="currentColor">s1</text><rect x="226.7" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="253.3" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x2</text><rect x="280" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="293.3" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k2</text><rect x="306.7" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="320" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y2</text><text x="253.3" y="22" font-size="12" text-anchor="middle" fill="currentColor">s0</text><rect x="280" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="306.7" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x3</text><rect x="333.3" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="346.7" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k3</text><rect x="360" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="373.3" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y3</text><text x="306.7" y="22" font-size="12" text-anchor="middle" fill="currentColor">s1</text><rect x="333.3" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="360" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x4</text><rect x="386.7" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="400" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k4</text><rect x="413.3" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="426.7" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y4</text><text x="360" y="22" font-size="12" text-anchor="middle" fill="currentColor">s0</text><rect x="386.7" y="40" width="53.3" height="34" rx="3" fill="#8cc63f" stroke="#4d7a1f" stroke-width="1.5"/><text x="413.3" y="61.5" font-size="13" text-anchor="middle" fill="#1a1a1a">x5</text><rect x="440" y="82" width="26.7" height="34" rx="3" fill="#f5a04a" stroke="#b8651a" stroke-width="1.5"/><text x="453.3" y="103.2" font-size="12" text-anchor="middle" fill="#1a1a1a">k5</text><rect x="466.7" y="124" width="26.7" height="34" rx="3" fill="#74bdf7" stroke="#2f6fa8" stroke-width="1.5"/><text x="480" y="145.2" font-size="12" text-anchor="middle" fill="#1a1a1a">y5</text><text x="413.3" y="22" font-size="12" text-anchor="middle" fill="currentColor">s1</text><line x1="146.7" y1="28" x2="223.3" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="200" y1="28" x2="276.7" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="253.3" y1="28" x2="330" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="306.7" y1="28" x2="383.3" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="360" y1="28" x2="436.7" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="413.3" y1="28" x2="490" y2="172" stroke="#666" stroke-opacity="0.45" stroke-width="1.1" marker-end="url(#arr)"/><line x1="120" y1="196" x2="780" y2="196" stroke="#888" stroke-width="1"/><text x="780" y="188" font-size="12" text-anchor="end" fill="#888">time →</text><line x1="120" y1="190" x2="120" y2="202" stroke="#888" stroke-width="1"/><text x="120" y="215" font-size="12" text-anchor="start" fill="#888">0</text><line x1="493.3" y1="190" x2="493.3" y2="202" stroke="#888" stroke-width="1"/><text x="493.3" y="215" font-size="12" text-anchor="middle" fill="#888">done</text><line x1="760" y1="190" x2="760" y2="202" stroke="#888" stroke-width="1"/><text x="760" y="215" font-size="12" text-anchor="end" fill="#888">unstreamed done</text></svg></div>

Each arrow follows one chunk through its stream. Two streams, `s0` and `s1`, are shown for readability, and both timelines use the same time scale.

**Example: a chunked copy-kernel-copy pipeline across streams**

```cpp
const int ns = 4;                                    // number of streams
const int c  = 16;                                   // number of chunks (assume N divides evenly)
size_t chunk = N / c;                                // elements per chunk
size_t chunkBytes = chunk * sizeof(float);           // bytes per chunk

float *h_x, *h_y;                                    // host buffers, filled in below
cudaMallocHost(&h_x, N * sizeof(float));             // pinned, so the async copies can overlap
cudaMallocHost(&h_y, N * sizeof(float));

cudaStream_t stream[ns];                             // the streams the chunks take turns on
for (int s = 0; s < ns; s++)                         // create each stream
    cudaStreamCreate(&stream[s]);

for (int i = 0; i < c; i++) {                        // queue every chunk; nothing waits here
    size_t off = i * chunk;                          // first element of chunk i
    cudaStream_t st = stream[i % ns];                // chunks go to the streams in turn
    cudaMemcpyAsync(d_x + off, h_x + off, chunkBytes,
                    cudaMemcpyHostToDevice, st);     // 1. copy chunk i in
    kernel<<<(chunk + 255) / 256, 256, 0, st>>>(d_x + off, d_y + off, chunk);   // 2. after 1
    cudaMemcpyAsync(h_y + off, d_y + off, chunkBytes,
                    cudaMemcpyDeviceToHost, st);     // 3. after 2
}                                                    // end queue loop

for (int s = 0; s < ns; s++) {                       // wait for every stream
    cudaStreamSynchronize(stream[s]);                // all chunks in stream s are done
    cudaStreamDestroy(stream[s]);                    // release the stream
}                                                    // end wait loop; all of h_y is ready
cudaFreeHost(h_x);                                   // free the pinned buffers
cudaFreeHost(h_y);
```

Within each chunk, the copy in, the kernel and the copy out are ordered because they share a stream. Chunks *i* and *i + ns* share a stream too, so they also run in order, which is harmless. The offsets are in elements, and the copy sizes are in bytes.

**How much faster.** Without streams the total time is the three steps added together. In a pipeline it approaches the **slowest step**, plus a short ramp-up and ramp-down at the ends. If the copy in, the kernel and the copy out each take time *T* on the whole array, the unstreamed version takes 3*T*. With *c* chunks the pipeline takes about *T* + 2*T*/*c*, which is 1.25*T* for *c* = 8. The speedup is largest when the steps take similar times. If the kernel takes much longer than the copies, overlapping only hides the copies.

**What it needs:**

- **Work that splits into independent chunks.** Vector math works because each output element depends only on its own inputs. A kernel that needs the whole array at once, such as a sort, can't be pipelined like this.
- **Pinned host buffers**, so the copies really run in the background (see [Pinned memory](#2-pinned-memory)).
- **A copy engine for each direction**, so a chunk's copy in and another chunk's copy out can run at the same time.
- **No stray default-stream work**, which would put a barrier across all the streams (see [The default stream](#4-the-default-stream-legacy-vs-per-thread)).

**Choosing the numbers.** A few streams, such as 2 to 4, are usually enough to keep the copy engines and the SMs busy at once. More chunks shorten the ramp-up and ramp-down, but each chunk must still be large enough to fill the GPU and to make each call's fixed cost small.

The same pattern fits any stream of independent pieces, such as the frames of a video processing pipeline.

To run CPU code on each chunk's results as soon as they arrive, queue a host function after each chunk's copy out (see [Host functions in a stream](#9-host-functions-in-a-stream)).

## 4. The default stream: legacy vs per-thread

There are two kinds of default stream. Which one you get depends on a compiler option.

### 4.1 Legacy default stream

This is the default behavior. There is **one legacy default stream per GPU, shared by every CPU thread** in the process. Its special rule is **implicit synchronization** with other streams on the same GPU:

- An operation in the legacy default stream **waits for all earlier work in every [blocking](#5-blocking-vs-non-blocking-streams) stream** to finish.
- Work queued in those streams **after** it **waits for the default-stream operation** to finish.

So the legacy default stream acts like a **barrier across the whole GPU**:

**Example: the legacy default stream serializing other streams**

```cpp
cudaStream_t s1, s2;                                 // two streams, both on the current GPU
cudaStreamCreate(&s1);                               // blocking stream
cudaStreamCreate(&s2);                               // blocking stream

kernelA<<<g, b, 0, s1>>>();                          // A and B can run at the same time
kernelB<<<g, b, 0, s2>>>();
kernelC<<<g, b>>>();                                 // legacy default stream: waits for A and B
kernelD<<<g, b, 0, s1>>>();                          // waits for C, even though it's in s1
```

| Stream | How it's chosen | Kernels in it |
|---|---|---|
| `s1` | created with `cudaStreamCreate` | `kernelA`, `kernelD` |
| `s2` | created with `cudaStreamCreate` | `kernelB` |
| legacy default stream | implicit: no stream argument (same as `0`) | `kernelC` |

You might expect `kernelD` to start as soon as `kernelA` finishes, since both are in `s1`. Instead `kernelC`, in the default stream, sits between them and serializes everything. This is a common way intended overlap silently disappears: a library call or a forgotten launch without a stream argument lands in the default stream and adds a barrier.

### 4.2 Per-thread default stream

The alternative is that **each CPU thread gets its own default stream**, which behaves like an ordinary stream, with no GPU-wide barrier. Two threads launching "default stream" work can then overlap.

It's turned on per compilation unit, with `nvcc --default-stream per-thread`, or by defining `CUDA_API_PER_THREAD_DEFAULT_STREAM` before including any CUDA header. Either stream can also be named explicitly with the handles `cudaStreamLegacy` and `cudaStreamPerThread`.

**Legacy is still the default** (`--default-stream legacy`). The per-thread default stream is not a non-blocking stream either: if a program uses both kinds, the per-thread default stream still synchronizes with the legacy one.

| | Legacy default stream | Per-thread default stream |
|---|---|---|
| How many | One per GPU, shared by all CPU threads | One per CPU thread, per GPU |
| How you get it | The default | `--default-stream per-thread` |
| Implicit barrier with blocking streams | Yes | No |
| Explicit handle | `cudaStreamLegacy` | `cudaStreamPerThread` |

## 5. Blocking vs non-blocking streams

Streams you create come in two kinds. The difference is only **whether they take part in the legacy default stream's barrier**:

| | Blocking stream | Non-blocking stream |
|---|---|---|
| Created with | `cudaStreamCreate(&s)` | `cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)` |
| Waits for earlier legacy default-stream work? | Yes | No |
| Makes later legacy default-stream work wait? | Yes | No |
| Ordering with other created streams | None | None |

"Blocking" here is about **streams blocking each other**, not about the CPU. Work in either kind of stream is still asynchronous for the CPU: launches return at once, and the CPU only waits when you synchronize.

Use non-blocking streams (or compile with `--default-stream per-thread`) in multi-stream pipelines, so a stray default-stream call from your code or a library can't serialize everything.

Some API calls can also synchronize implicitly, whatever the stream kind. In practice, `cudaFree` and pinned host allocation can wait for all work on the device. In a pipeline, prefer the stream-ordered allocator (`cudaMallocAsync` / `cudaFreeAsync`) and allocate up front. The docs don't list every such call, so if a pipeline stalls unexpectedly, look for one in a profiler timeline. The default-stream rules are in [Stream synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html).

## 6. Stream priorities

A stream can be given a **priority** when it is created. Priority only matters when **kernels from several streams compete for SMs**. When SMs free up, the block scheduler tries to start blocks of kernels in high-priority streams before blocks of kernels in low-priority streams. Priority is only a hint, and it applies mainly to kernels: copies may ignore it.

Priority does **not preempt**. Blocks that are already running are not stopped to make room, so a high-priority kernel still waits for running blocks to finish. What it gets is the next free SMs, instead of waiting behind every remaining block of a big low-priority kernel. A typical use is a small, latency-sensitive kernel running next to a long background kernel.

**Lower numbers mean higher priority.** The range differs between GPUs, so ask for it rather than hard-coding values:

**Example: an urgent stream and a background stream with different priorities**

```cpp
int leastUrgent, mostUrgent;                         // filled in below
cudaDeviceGetStreamPriorityRange(&leastUrgent, &mostUrgent);   // e.g. 0 and -5: the smaller number is more urgent

cudaStream_t urgent, background;                     // two stream handles
cudaStreamCreateWithPriority(&urgent, cudaStreamNonBlocking, mostUrgent);        // blocks go first
cudaStreamCreateWithPriority(&background, cudaStreamNonBlocking, leastUrgent);   // fills in the rest

longKernel<<<bigGrid, block, 0, background>>>(data);  // occupies the GPU for a long time
smallKernel<<<g, block, 0, urgent>>>(req);            // its blocks get SMs as soon as some free up
```

The two kernels, `smallKernel` in `urgent` and `longKernel` in `background`, are in different streams, and both streams are non-blocking, so neither kernel has to wait for the other or for the default stream. Whether they actually run at the same time depends on how many SMs are free:

- **`bigGrid` leaves SMs free.** `smallKernel`'s blocks start right away on the idle SMs, and the two kernels run side by side.
- **`bigGrid` fills every SM** (the usual case for a big kernel). `smallKernel` cannot start at first. It squeezes in as `longKernel`'s blocks finish, as described below.

**How `smallKernel` squeezes in.** A kernel's grid is not placed on the GPU all at once. The GPU's block scheduler hands blocks to SMs a few at a time, whenever an SM has enough free resources (registers, shared memory, thread and block slots) to hold one more block. A big grid therefore runs in **waves**: the first wave fills the SMs, and the rest of its blocks wait in line.

1. `longKernel` is launched first. Its first wave fills every SM, and its remaining blocks wait.
2. `smallKernel` is launched. Its blocks also wait, because no SM has room.
3. One of `longKernel`'s blocks finishes, and its SM now has room for another block. The scheduler has two kinds of waiting blocks to choose from. It picks `smallKernel`'s, because they are in the higher-priority stream.
4. This repeats as more `longKernel` blocks finish. Every freed slot goes to `smallKernel` until all of its blocks have been placed. Only then do `longKernel`'s remaining blocks get SMs again.

So `smallKernel` starts after roughly one `longKernel` block runs, not after the whole grid. It usually finishes long before `longKernel` does. During that time an SM can hold blocks of both kernels at once, if its resources allow. Without priorities, the blocks waiting in line would usually go roughly in launch order, so most of `longKernel` would run first.

How early it gets in depends on `longKernel`:

- **Short blocks free SMs often**, so `smallKernel` gets in quickly.
- **Long-running blocks delay it**, because nothing is preempted. A kernel whose blocks loop for its whole lifetime (a grid of one block per SM, for example) never frees a slot, so priority cannot help until it ends.
- **The slot must be big enough.** If a `smallKernel` block needs more shared memory or registers than one finished `longKernel` block gave back, it waits until enough blocks on that SM have finished.

A priority outside the range is clamped to the nearest valid value. The CPU-side calls, the stream's ordering and the rules for the default stream are all unchanged. Only the order in which waiting blocks get SMs differs.

For the API details, see [Stream Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) in the CUDA Runtime API reference.

## 7. Streams on multiple GPUs

**Every stream belongs to one GPU: the device that was current when the stream was created.** Each CPU thread has a **current device**, set with `cudaSetDevice(i)`. It determines:

- which GPU a new stream belongs to,
- which GPU a kernel launched without a stream runs on (that GPU's default stream),
- which GPU `cudaDeviceSynchronize()` waits for.

`cudaGetDevice` returns the current device. Because the current device is per thread, threads and GPUs can be paired either way:

- **Several host threads can share one GPU.** Each thread sets the same device and queues work into streams. The GPU sees one context, so work from different threads can run concurrently on it (see "Launching from several CPU threads" at the end of this section).
- **One host thread can manage several GPUs**, switching between them with `cudaSetDevice`, as in the example below.

This only chooses *which GPU* a call targets. It doesn't replace OpenMP, MPI or similar tools (see [Appendix B](#appendix-b-terminology)): creating host threads, running processes across nodes, and moving data between processes are still their job. A common layout is one MPI rank (or OpenMP thread) per GPU, each calling `cudaSetDevice` once at startup. See [Device management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__DEVICE.html) in the Runtime API.

A stream stays tied to its GPU for its whole life, and each GPU has its own default stream. Launching a kernel into a stream that belongs to another GPU fails, so you switch the current device before launching:

**Example: one stream per GPU, each prefetching and processing its own slice**

```cpp
int nGPUs;                                           // number of GPUs, filled in below
cudaGetDeviceCount(&nGPUs);                          // how many GPUs are visible
std::vector<cudaStream_t> streams(nGPUs);            // one stream per GPU

for (int i = 0; i < nGPUs; i++) {                    // setup loop: one stream per GPU
    cudaSetDevice(i);                                // make GPU i current for this thread
    cudaStreamCreate(&streams[i]);                   // this stream belongs to GPU i
}                                                    // end setup loop

float *data;                                         // will point to managed memory
cudaMallocManaged(&data, N * sizeof(float));         // one managed array, usable by every GPU

size_t n = N / nGPUs;                                // elements per GPU (assume N divides evenly)
for (int i = 0; i < nGPUs; i++) {                    // launch loop: queue work on every GPU
    cudaSetDevice(i);                                // launches below go to GPU i
    float *part = data + i * n;                      // GPU i's slice of a managed array
    cudaMemLocation loc = {cudaMemLocationTypeDevice, i};      // destination: GPU i's memory
    cudaMemPrefetchAsync(part, n * sizeof(float), loc, 0, streams[i]);   // move the slice to GPU i
    kernel<<<grid, block, 0, streams[i]>>>(part, n); // runs on GPU i after its prefetch
}                                                    // end launch loop; all GPUs are now busy

for (int i = 0; i < nGPUs; i++) {                    // wait loop: wait for each GPU in turn
    cudaSetDevice(i);                                // switch to GPU i
    cudaStreamSynchronize(streams[i]);               // wait for GPU i's queue
    cudaStreamDestroy(streams[i]);                   // release GPU i's stream
}                                                    // end wait loop; all work is finished
cudaFree(data);                                      // all GPUs are done with it
```

Each GPU's prefetch and kernel are ordered within that GPU's stream, while the GPUs run **in parallel**, because streams on different GPUs have no ordering between them. One CPU thread can drive all the GPUs, since every call returns at once.

**The prefetch.** `data` is a managed array, so its pages can live in CPU memory or on any GPU. `cudaMemPrefetchAsync` moves GPU *i*'s slice into GPU *i*'s memory. The destination comes from `loc`, not from the current device. Queuing it in `streams[i]` does two things:

1. **Ordering.** The kernel is in the same stream, so it starts only after the prefetch has finished. When it runs, its slice is already on its GPU, so it doesn't stall on page faults that pull pages over one by one.
2. **Async.** The call only queues the move and returns, so the loop goes straight on to the next GPU. By the end of the loop every GPU is prefetching its slice and then running its kernel, all at the same time.

Each GPU touches only its own slice, so no page is wanted by two GPUs and pages don't bounce between them.

**The sync loop.** After the launch loop the CPU has queued all the work, but none of it is guaranteed to be finished. When `cudaStreamSynchronize(streams[i])` returns, GPU *i*'s prefetch and kernel are both done, so the stream can be destroyed and the results used. Waiting one GPU at a time doesn't make the GPUs run one after another: they have all been running since the launch loop. While the CPU waits for GPU 0, the others keep working, and their syncs usually return almost at once. The total wait is about as long as the slowest GPU takes. `cudaStreamSynchronize` is enough here because each stream is the only work that needs waiting for, so `cudaDeviceSynchronize` isn't needed.

After the sync, the results are still in the GPUs' memories. If the CPU then reads `data`, the pages move back on demand through page faults, or you can prefetch them back to the CPU first in the same way.

How streams on different GPUs interact:

- **No implicit synchronization across GPUs.** The legacy default stream's barrier only applies within one GPU. GPU 0's default stream never waits for GPU 1's streams.
- **Explicit ordering uses [events](#8-events).** `cudaStreamWaitEvent` works across devices, so GPU 1's stream can wait for a point in GPU 0's stream without blocking the CPU (example below).
- **Events belong to a device too**: the one that was current when the event was created. `cudaEventRecord` fails if the event and the stream belong to different GPUs. Waiting on or checking an event works whatever the current device is: `cudaStreamWaitEvent`, `cudaEventSynchronize` and `cudaEventQuery` all accept an event from another GPU. That is why the example below creates and records the event while GPU 0 is current, and GPU 1's stream can still wait on it.
- **Waiting on the CPU is per device.** `cudaDeviceSynchronize()` waits only for the current GPU. To wait for all of them, loop over the devices.
- **Data between GPUs** goes over NVLink or PCIe peer-to-peer, with `cudaMemcpyPeerAsync`, or with managed memory by prefetching or faulting pages to the GPU that needs them. When each GPU works on its own slice of a managed array, giving each slice `cudaMemAdviseSetPreferredLocation` for its GPU stops pages from bouncing between GPUs.
- **Peer access must be enabled for direct transfers.** `cudaDeviceCanAccessPeer` checks whether two GPUs can reach each other, and `cudaDeviceEnablePeerAccess` turns it on from the current device to the peer (one direction per call). With it on, `cudaMemcpyPeerAsync` goes straight over NVLink or PCIe, and kernels can read and write the peer GPU's memory through its pointers. Without it, the copy still works but is staged through host memory. See [Peer device memory access](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__PEER.html).

**Peer-to-peer copies in code.** A direct copy between peers, with no staging through host memory, is called a **GPUDirect P2P** transfer. Peer access is enabled per direction, from the GPU that will do the accessing:

**Example: enabling peer access and copying directly between two GPUs**

```cpp
int can01, can10;                                    // filled in below: 1 if access is possible
cudaDeviceCanAccessPeer(&can01, 0, 1);               // can GPU 0 access GPU 1's memory?
cudaDeviceCanAccessPeer(&can10, 1, 0);               // can GPU 1 access GPU 0's memory?

if (can01 && can10) {                                // only if the topology allows it
    cudaSetDevice(0);                                // make GPU 0 current
    cudaDeviceEnablePeerAccess(1, 0);                // GPU 0 may access GPU 1 (flags must be 0)
    cudaSetDevice(1);                                // make GPU 1 current
    cudaDeviceEnablePeerAccess(0, 0);                // GPU 1 may access GPU 0
}                                                    // without peer access, copies still work but are staged

cudaSetDevice(0);                                    // queue the copy on GPU 0's stream
cudaMemcpyPeerAsync(d0, 0, d1, 1, bytes, streams[0]);   // copy d1 on GPU 1 into d0 on GPU 0
cudaStreamSynchronize(streams[0]);                   // wait for the copy before changing peer access

cudaDeviceDisablePeerAccess(1);                      // GPU 0 no longer accesses GPU 1 directly
cudaSetDevice(1);                                    // make GPU 1 current
cudaDeviceDisablePeerAccess(0);                      // GPU 1 no longer accesses GPU 0 directly
```

- **Enable once and leave it on.** Peer access normally stays enabled for the whole program. Enabling it again returns `cudaErrorPeerAccessAlreadyEnabled`, and disabling is rarely needed. The docs don't say what happens to copies or kernels still running when access is disabled, so wait for them first, as above.
- **The number of peers is limited.** On systems without NVSwitch, each GPU can have at most eight peer connections, counted across the whole system.

Libraries such as NCCL build on this pattern: one stream per GPU, coordinated by events or by their own kernels.

**Launching from several CPU threads.** Many HPC codes already split their work over processes and threads: MPI between nodes, and OpenMP threads sharing memory within a node. Such a code can use GPUs without being rewritten around a few large kernels. Each OpenMP thread keeps its piece of the work and launches a kernel for it, and streams let those kernels run at the same time on one GPU. The CUDA runtime is thread-safe, so threads can launch into the same streams without locking.

**Example: OpenMP threads launching kernels into shared streams on one GPU**

```cpp
const int ns = 8;                                    // number of streams on the GPU
cudaStream_t stream[ns];                             // shared by all CPU threads
for (int s = 0; s < ns; s++)                         // create them once, before the threads start
    cudaStreamCreateWithFlags(&stream[s], cudaStreamNonBlocking);   // no default-stream barrier

#pragma omp parallel for                             // OpenMP spreads the iterations over CPU threads
for (int i = 0; i < nTasks; i++) {                   // one independent task per iteration
    cudaStream_t st = stream[i % ns];                // tasks go to the streams in turn
    kernel<<<blocksPerTask, 256, 0, st>>>(d_data + i * taskSize, taskSize);   // returns at once
}                                                    // end of the parallel loop: every task is queued

for (int s = 0; s < ns; s++) {                       // wait for every stream
    cudaStreamSynchronize(stream[s]);                // all tasks in stream s are done
    cudaStreamDestroy(stream[s]);                    // release the stream
}                                                    // end wait loop; all of d_data is processed
```

Every thread starts with device 0 as its current device, so with one GPU no `cudaSetDevice` call is needed. Tasks *i* and *i + ns* share a stream but may be launched by different threads, so their order in that stream depends on which thread gets there first. That is harmless only because the tasks are independent. Another option is to compile with `--default-stream per-thread` and launch without a stream argument: each thread then gets its own default stream (see [Per-thread default stream](#42-per-thread-default-stream)).

With several GPUs on the node, the streams are spread over the GPUs, and each thread sets the current device before every launch, because the current device belongs to the thread:

**Example: OpenMP threads launching kernels into streams spread over several GPUs**

```cpp
int nGPUs;                                           // number of GPUs, filled in below
cudaGetDeviceCount(&nGPUs);                          // how many GPUs are visible
const int perGPU = 4;                                // streams per GPU
const int ns = nGPUs * perGPU;                       // total number of streams
std::vector<cudaStream_t> stream(ns);                // stream j belongs to GPU j % nGPUs

for (int j = 0; j < ns; j++) {                       // setup loop: create every stream once
    cudaSetDevice(j % nGPUs);                        // the GPU this stream will belong to
    cudaStreamCreateWithFlags(&stream[j], cudaStreamNonBlocking);
}                                                    // end setup loop

#pragma omp parallel for                             // OpenMP spreads the iterations over CPU threads
for (int i = 0; i < nTasks; i++) {                   // one independent task per iteration
    int j = i % ns;                                  // stream for this task
    int g = j % nGPUs;                               // the GPU that stream belongs to (= i % nGPUs)
    cudaSetDevice(g);                                // this thread's launches now go to GPU g
    float *in = d_data[g] + (i / nGPUs) * taskSize;  // task i's slot in GPU g's own buffer
    kernel<<<blocksPerTask, 256, 0, stream[j]>>>(in, taskSize);   // runs on GPU g
}                                                    // end of the parallel loop: every task is queued

for (int j = 0; j < ns; j++) {                       // wait loop: every stream on every GPU
    cudaSetDevice(j % nGPUs);                        // switch to the stream's GPU
    cudaStreamSynchronize(stream[j]);                // all tasks in stream j are done
    cudaStreamDestroy(stream[j]);                    // release the stream
}                                                    // end wait loop; all GPUs are finished
```

`d_data[g]` stands for a buffer allocated on GPU *g* that holds the tasks that GPU runs. Each task's data must already be on the GPU that runs it, or be managed memory. Creating the streams before the parallel loop matters: creating them inside it would make a new stream on every iteration, leak the old ones, and let threads race on the same array slot.

Whether this is worth it:

- **Each task must have enough work.** A launch costs CPU time and some GPU time to start, so a kernel that finishes in a few microseconds gains little from running alongside others.
- **It is much less work than a rewrite.** Replacing the OpenMP loops with a few large kernels that each fill a whole GPU is usually faster, but it means restructuring the code.
- **It is less efficient than one thread feeding the streams.** Launches from many threads at once can contend with each other inside the runtime, so a single thread that queues all the work into several streams usually keeps the GPU busier.
- **It is less efficient than one kernel that fills the GPU.** Many small concurrent kernels rarely use the SMs as well as one large kernel does.

**How many streams.** Use at least one stream per GPU, so that every GPU has work, and preferably enough streams per GPU for as many concurrent kernels as it takes to fill it. Streams beyond the number of hardware queues share a queue and can pick up false dependencies (see [What a stream is](#1-what-a-stream-is)). The Programming Guide recommends setting `CUDA_DEVICE_MAX_CONNECTIONS` to at least the number of streams in use on each GPU.

## 8. Events

An **event** is a **marker recorded into a stream**. `cudaEventRecord(ev, stream)` places it in the queue, and the event **completes** when the GPU reaches that point, meaning all work queued before it in that stream has finished. Like the rest of the stream work, recording is asynchronous.

Events have three uses.

**1. Dependencies between streams, without blocking the CPU.** `cudaStreamWaitEvent(s, ev)` makes stream `s` wait until `ev` completes. Only that stream waits, and the event may come from another GPU:

**Example: GPU 1's stream waiting for a point in GPU 0's stream**

```cpp
cudaSetDevice(0);                                    // work below goes to GPU 0
cudaEvent_t done;                                    // event handle
cudaEventCreateWithFlags(&done, cudaEventDisableTiming);   // sync-only event: cheaper, can't be timed
producer<<<g, b, 0, streams[0]>>>(buf);              // GPU 0 writes buf
cudaEventRecord(done, streams[0]);                   // mark this point in GPU 0's queue

cudaSetDevice(1);                                    // work below goes to GPU 1
cudaStreamWaitEvent(streams[1], done, 0);            // GPU 1's queue waits for that point
consumer<<<g, b, 0, streams[1]>>>(buf);              // GPU 1 reads buf only after producer is done
```

This is finer-grained than synchronizing on the CPU: the CPU never stops, and other streams aren't affected.

**2. Waiting on the CPU for one point.** `cudaEventSynchronize(ev)` blocks the CPU until `ev` completes, and `cudaEventQuery(ev)` checks without blocking. Use the narrowest wait that is correct:

| Call | The CPU waits for |
|---|---|
| `cudaEventSynchronize(ev)` | work before one event in one stream |
| `cudaStreamSynchronize(s)` | everything queued in one stream |
| `cudaDeviceSynchronize()` | everything on the current GPU |

**3. Timing GPU work.** The GPU timestamps each event when it completes, so the difference between two events is GPU time, without CPU-side launch overhead mixed in:

**Example: timing a kernel with two events**

```cpp
cudaEvent_t start, stop;                             // two event handles
cudaEventCreate(&start);                             // timing enabled by default
cudaEventCreate(&stop);

cudaEventRecord(start, stream);                      // timestamp before the kernel
kernel<<<grid, block, 0, stream>>>(data);            // work being timed
cudaEventRecord(stop, stream);                       // timestamp after the kernel
cudaEventSynchronize(stop);                          // CPU waits until stop has completed

float ms;                                            // elapsed time in milliseconds
cudaEventElapsedTime(&ms, start, stop);              // GPU time between the two events
cudaEventDestroy(start);                             // release both events
cudaEventDestroy(stop);
```

**Why `cudaEventSynchronize` is needed.** The two records and the kernel launch only queue work and return at once. When `cudaEventRecord(stop, stream)` returns, the kernel may still be running or may not have started, and `stop` has no timestamp yet. `cudaEventElapsedTime` needs both events to have completed. If `stop` hasn't, it fails with `cudaErrorNotReady` instead of giving a time. `cudaEventSynchronize(stop)` blocks the CPU until the GPU reaches `stop`. By then the kernel has finished and both timestamps are recorded.

Waiting on `stop` alone is enough: `start` is in the same stream, so it always completes first. `cudaStreamSynchronize(stream)` would also work here, because nothing comes after `stop`. But the event wait stops at that one point, so if more work were queued after `stop`, the CPU could read the timing without waiting for it. If the CPU has other things to do, it can instead call `cudaEventQuery(stop)` now and then, and read the time once that returns `cudaSuccess`.

For the API details, see [Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html) in the CUDA Runtime API reference.

## 9. Host functions in a stream

Every wait so far is done by the CPU thread itself: it blocks in a `…Synchronize` call or keeps checking with a `…Query` call. `cudaLaunchHostFunc` turns this around. It puts a **CPU function** into a stream, the same way a kernel or a copy goes in, and the function runs on its own once the stream reaches that point. These are often called stream **callbacks**.

- **It follows stream order.** The function isn't called until all work queued earlier in the stream has finished.
- **The CUDA driver's own thread runs it**, not your thread. Your thread only queues it and moves on, like an async copy.
- **It holds up the stream while it runs.** Work queued in the stream after the function waits until the function returns, so keep it short.
- **It must not call the CUDA API**, including kernel launches. The driver thread running it is part of CUDA's own machinery, so calling back into CUDA from it can deadlock or fail. If more GPU work has to follow, have the function signal one of your own threads, and let that thread queue the work.

**What it is for.** The main purpose is to **run CPU code at an exact point in a stream, as soon as the GPU gets there**. Freeing the CPU thread is only part of it: the thread is already free after an async launch or copy, and what a host function saves it is having to wait or keep checking for that moment.

Because the function is part of the stream's order, a short CPU step can also sit **between two GPU steps**, for example filling a host buffer just before the copy that sends it to the GPU, without your thread coordinating it.

It is not a way to move heavy CPU work off your thread, since the stream is held up while the function runs. Have it signal a worker thread or push to a queue, and let the worker do the processing. If your thread has nothing else to do in the meantime, `cudaStreamSynchronize` is simpler and works just as well.

Host functions fit the [pipeline](#3-pipelining-copies-and-kernels) well. After each chunk's copy out, a host function can hand that chunk's results to CPU code as soon as they arrive, while later chunks are still on the GPU:

**Example: a host function handing each finished chunk to the CPU**

```cpp
struct Chunk { float *h_y; size_t n; };              // what the CPU needs to know about one chunk

void CUDART_CB onChunkDone(void *p) {                // runs on a driver thread; no CUDA calls in here
    Chunk *c = static_cast<Chunk *>(p);              // the pointer passed to cudaLaunchHostFunc
    cpuQueue.push(*c);                               // hand the chunk to a CPU worker thread
}                                                    // return quickly: the stream waits for this

std::vector<Chunk> info(c);                          // one record per chunk; must outlive the callbacks
for (int i = 0; i < c; i++) {                        // the pipeline's queue loop
    size_t off = i * chunk;                          // first element of chunk i
    cudaStream_t st = stream[i % ns];                // chunks go to the streams in turn
    cudaMemcpyAsync(d_x + off, h_x + off, chunkBytes,
                    cudaMemcpyHostToDevice, st);     // 1. copy chunk i in
    kernel<<<(chunk + 255) / 256, 256, 0, st>>>(d_x + off, d_y + off, chunk);   // 2. after 1
    cudaMemcpyAsync(h_y + off, d_y + off, chunkBytes,
                    cudaMemcpyDeviceToHost, st);     // 3. after 2
    info[i] = {h_y + off, chunk};                    // describe chunk i for its callback
    cudaLaunchHostFunc(st, onChunkDone, &info[i]);   // 4. after 3: chunk i's y is on the host
}                                                    // end queue loop
```

`cpuQueue` stands for a thread-safe queue of your own that a CPU worker thread reads from. The worker can process each chunk's `y` while the GPU carries on. The last argument of `cudaLaunchHostFunc` is only passed along as a pointer (it arrives as `p`), so what it points to (here `info[i]`) must stay alive until the function has run.

Compared with the CPU-side waits:

| Way to react to stream progress                  | Who waits                             | CPU thread blocked?             |
| ------------------------------------------------ | ------------------------------------- | ------------------------------- |
| `cudaStreamSynchronize` / `cudaEventSynchronize` | Your thread                           | Yes, until the point is reached |
| `cudaStreamQuery` / `cudaEventQuery`             | Your thread, checking now and then    | No, but it must keep checking   |
| `cudaLaunchHostFunc`                             | Nobody; the driver calls the function | No                              |

For the API details, see [Execution Control](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html) in the CUDA Runtime API reference and [CUDA Programming Guide §2.5 Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

## 10. Streams and Unified Memory

Prefetches of managed memory are stream operations too. `cudaMemPrefetchAsync` takes a stream, so a prefetch queued before a kernel in the same stream finishes before the kernel starts, and a prefetch in another stream can overlap with a kernel that's running.

With managed memory, the [pipeline](#3-pipelining-copies-and-kernels) follows the same pattern, with `cudaMemPrefetchAsync` in place of `cudaMemcpyAsync`. There is one array instead of separate host and device buffers, and each chunk's pages are moved to the GPU before its kernel and back to the CPU after it:

**Example: the chunked pipeline with managed memory and prefetches**

```cpp
cudaMemLocation gpu = {cudaMemLocationTypeDevice, 0};   // destination: GPU 0's memory
cudaMemLocation cpu = {cudaMemLocationTypeHost, 0};     // destination: CPU memory

for (int i = 0; i < c; i++) {                        // queue every chunk
    size_t off = i * chunk;                          // first element of chunk i
    cudaStream_t st = stream[i % ns];                // chunks go to the streams in turn
    cudaMemPrefetchAsync(x + off, chunkBytes, gpu, 0, st);   // 1. move chunk i's x to the GPU
    kernel<<<(chunk + 255) / 256, 256, 0, st>>>(x + off, y + off, chunk);   // 2. after 1
    cudaMemPrefetchAsync(y + off, chunkBytes, cpu, 0, st);   // 3. after 2: move chunk i's y back
}                                                    // end queue loop
```

Stream order makes sure every migration happens at the right time: the kernel doesn't start until its pages have arrived, and the results don't move back until the kernel is done.

**A prefetch is more than a copy.** Besides moving the data, it has to update the page mappings on the CPU and the GPU, and part of that work can run on the calling CPU thread. So the call may take longer to return than an ordinary async call, and while it runs the thread can't queue the next chunk. Check the timeline in a profiler such as Nsight Systems: gaps between chunks are the sign. The data stays usable throughout, since a prefetch is only a performance hint: kernels and the CPU may touch the pages while they are moving.

How prefetches and page faults behave also depends on the system. On systems with full Unified Memory support, such as Grace Hopper or Linux with HMM enabled, the GPU can also access ordinary `malloc` memory. See the Programming Guide's [Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html) chapter.

## References

1. NVIDIA, *CUDA Programming Guide*, [§2.5 Asynchronous Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html). Streams, events, synchronization, and when work can overlap.
2. NVIDIA, *CUDA Runtime API*, [Stream Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html), [Event Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html) and [Stream synchronization behavior](https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html). Legacy and per-thread default streams, blocking and non-blocking streams, and implicit synchronization.
3. NVIDIA, *CUDA Programming Guide*, [Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html). Managed memory, prefetching and the different levels of Unified Memory support.
4. NVIDIA, *CUDA Programming Guide*, [Multi-GPU systems](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html). Peer access and its limits.

## Appendix A: CUDA API in this note

Every CUDA function, type, flag and constant the note uses, grouped by what it does. For the full details, see the [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/apis.html) reference, whose modules match these groups.

**Streams**

- `cudaStream_t`: Handle type for a stream, an opaque pointer to a stream inside the driver.
- `cudaStreamCreate`: Creates a stream on the current device and writes its handle to your variable.
- `cudaStreamCreateWithFlags`: Same, but takes flags, such as `cudaStreamNonBlocking`.
- `cudaStreamCreateWithPriority`: Same, but also takes a priority. Lower numbers mean higher priority.
- `cudaDeviceGetStreamPriorityRange`: Returns the least urgent and most urgent stream priority values the current GPU supports, in that order. The most urgent is the smaller number.
- `cudaStreamNonBlocking`: Flag for a stream that doesn't wait on, or block, the legacy default stream.
- `cudaStreamDestroy`: Releases a stream. If work is still queued, it finishes first.
- `cudaStreamSynchronize`: Blocks the CPU until all work queued earlier in one stream has finished.
- `cudaStreamQuery`: Checks, without blocking, whether all work queued in one stream has finished.
- `cudaLaunchHostFunc`: Queues a CPU function in a stream. A driver thread calls it once earlier work in the stream has finished.
- `CUDART_CB`: Calling-convention macro required on functions passed to `cudaLaunchHostFunc`.
- `cudaStreamWaitEvent`: Makes a stream wait on the GPU until an event has completed, without blocking the CPU. It also works across GPUs.
- `cudaStreamLegacy`: Handle for the legacy default stream, which waits for all blocking streams on its device.
- `cudaStreamPerThread`: Handle for the per-thread default stream, a regular stream for each host thread.

**Events**

- `cudaEvent_t`: Handle type for an event, a marker placed at a point in a stream.
- `cudaEventCreate`: Creates an event.
- `cudaEventCreateWithFlags`: Creates an event with flags, such as `cudaEventDisableTiming`.
- `cudaEventDisableTiming`: Flag for an event that records no timestamp. It's cheaper when the event is only used for synchronization.
- `cudaEventRecord`: Places the event in a stream. The event completes once all work queued before it has finished.
- `cudaEventSynchronize`: Blocks the CPU until the event has completed.
- `cudaEventQuery`: Checks whether the event has completed, without blocking.
- `cudaEventElapsedTime`: Returns the GPU time in milliseconds between two recorded events.
- `cudaEventDestroy`: Releases an event.

**Devices**

- `cudaGetDeviceCount`: Returns the number of visible GPUs.
- `cudaSetDevice`: Sets the calling thread's current GPU, which new streams, launches and allocations use.
- `cudaGetDevice`: Returns the calling thread's current GPU.
- `cudaGetDeviceProperties`: Fills in a `cudaDeviceProp` for a given GPU.
- `cudaDeviceCanAccessPeer`: Reports whether one GPU can access another's memory directly.
- `cudaDeviceEnablePeerAccess`: Lets the current GPU access a peer GPU's memory directly.
- `cudaDeviceDisablePeerAccess`: Turns off the current GPU's direct access to a peer GPU's memory.
- `cudaDeviceSynchronize`: Blocks the CPU until all work on the current GPU, in every stream, has finished.
- `cudaDeviceProp`: Struct of a GPU's properties, filled in by `cudaGetDeviceProperties`. Its `asyncEngineCount` field is the number of copy engines.

**Memory allocation**

- `cudaMallocManaged`: Allocates Unified Memory that the CPU and every GPU can use. Pages move to where they're used.
- `cudaFree`: Frees device or managed memory. It can wait for the whole device.
- `cudaMallocAsync`: Stream-ordered allocation. The allocation happens in order within a stream, with no device-wide wait.
- `cudaFreeAsync`: Stream-ordered free, the counterpart to `cudaMallocAsync`.
- `cudaMallocHost`: Allocates pinned (page-locked) host memory that copy engines can DMA from directly.
- `cudaHostAlloc`: Same, but takes flags, such as `cudaHostAllocMapped`.
- `cudaHostAllocMapped`: Flag for pinned memory that kernels can also read and write directly over the bus (zero-copy).
- `cudaFreeHost`: Frees pinned host memory from `cudaMallocHost` or `cudaHostAlloc`.
- `cudaHostRegister`: Pins an existing host buffer, for example one from `malloc`.
- `cudaHostUnregister`: Unpins a buffer pinned with `cudaHostRegister`.

**Copies and Unified Memory**

- `cudaMemcpy`: Blocking copy in the default stream.
- `cudaMemcpyAsync`: Copy queued in a stream. It returns right away and overlaps with other work if the host memory is pinned.
- `cudaMemcpyHostToDevice`: Copy direction, from CPU memory to GPU memory.
- `cudaMemcpyDeviceToHost`: Copy direction, from GPU memory to CPU memory.
- `cudaMemcpyPeerAsync`: Async copy from one GPU's memory straight to another's, over NVLink or PCIe peer-to-peer.
- `cudaMemPrefetchAsync`: Moves managed pages to a chosen location (a GPU or the CPU) in a stream, before they're needed.
- `cudaMemLocation`: Struct naming a memory location, a type plus an id. The prefetch uses it as its destination.
- `cudaMemLocationTypeDevice`: `cudaMemLocation` type meaning "a GPU", with the id giving which one.
- `cudaMemLocationTypeHost`: `cudaMemLocation` type meaning "CPU memory".
- `cudaMemAdviseSetPreferredLocation`: Unified Memory hint naming where a range of pages should preferably live, so they don't bounce between devices.

**Return codes**

- `cudaSuccess`: The call succeeded. From a query, it means the stream or event has finished its work.
- `cudaErrorPeerAccessAlreadyEnabled`: Returned by `cudaDeviceEnablePeerAccess` when access to that peer is already on. Harmless.
- `cudaErrorNotReady`: Returned by a query or `cudaEventElapsedTime` when the work isn't finished yet. Not a real failure.

The note also uses the kernel launch syntax `kernel<<<grid, block, sharedMem, stream>>>`. It isn't a function, but its 4th parameter is how a kernel goes into a stream.

## Appendix B: Terminology

General terms the note uses without explaining them where they appear.

**Parallel programming**

- **HPC** (high-performance computing): Large scientific and engineering computations, usually run on clusters or supercomputers.
- **Node**: One machine in a cluster, with its own CPUs, memory and often several GPUs.
- **MPI** (Message Passing Interface): A standard for programs that run as many processes, on one node or many. The processes have separate memory and exchange data by sending messages. Open MPI and MPICH are two implementations.
- **Rank**: The number that identifies one MPI process, and by extension the process itself. Every rank usually runs the same program and uses its number to pick its share of the work.
- **OpenMP**: A standard for running code on several CPU threads within one process, where the threads share memory. In C++ it is mostly used through compiler directives: `#pragma omp parallel for` splits a loop's iterations over the threads.
- **NCCL** (NVIDIA Collective Communications Library): Moves and combines data across many GPUs, within a node or between nodes, for example summing an array over all of them.
- **Thread-safe**: Safe to call from several CPU threads at the same time, without adding your own locks.
- **Context**: The state CUDA keeps for a process on one GPU, such as its memory allocations, streams and loaded kernels. All threads in the process share it when they use the runtime API.

**Hardware**

- **SM** (streaming multiprocessor): The unit of a GPU that runs blocks of threads. A GPU has many of them.
- **SIMD** (single instruction, multiple data): One instruction applied to several data elements at once. Each element's slot is a lane.
- **DMA** (direct memory access): A device reads or writes memory by itself, without the CPU moving the bytes.
- **PCIe**: The standard bus that connects GPUs and other devices to the CPU, and to each other.
- **NVLink**: NVIDIA's direct link between GPUs, and on some systems between CPU and GPU. It has much higher bandwidth than PCIe.
- **NVSwitch**: A switch chip that connects many GPUs over NVLink, so that every GPU can reach every other one directly.
- **Grace Hopper**: An NVIDIA module that joins a Grace CPU and a Hopper GPU over NVLink, so each can access the other's memory coherently.

**Memory and tools**

- **Page fault**: What happens when a processor touches a memory page that isn't mapped for it. With managed memory, the driver handles the fault by moving or mapping the page, and the access then continues.
- **HMM** (Heterogeneous Memory Management): A Linux kernel feature that lets the GPU use ordinary system memory, such as from `malloc`, through the same pointers as the CPU.
- **Nsight Systems**: NVIDIA's profiler for whole applications. It shows CPU activity, kernels, copies and streams on one timeline.
