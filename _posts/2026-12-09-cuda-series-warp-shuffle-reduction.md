---
layout: post
title: "CUDA Series: Warp Shuffle Reduction"
date: 2026-12-09 00:00:00 +0800
categories: [cuda, gpu, notes]
---

## Table of contents

- [The idea in one paragraph](#the-idea-in-one-paragraph)
- [What is a warp](#what-is-a-warp)
- [The code](#the-code)
- [Line by line](#line-by-line)
	- [Setup](#setup)
	- [Stage 1: grid-stride load](#stage-1-grid-stride-load)
	- [Stage 2: reduce inside each warp](#stage-2-reduce-inside-each-warp)
	- [Stage 3: warp 0 reduces the warp sums](#stage-3-warp-0-reduces-the-warp-sums)
- [What `__syncthreads()` does](#what-__syncthreads-does)
- [Setting up `out` on the host](#setting-up-out-on-the-host)
- [Global memory vs constant memory](#global-memory-vs-constant-memory)
- [Rule of thumb: what the GPU can see](#rule-of-thumb-what-the-gpu-can-see)
- [Block size: limits and choice](#block-size-limits-and-choice)
- [Why this is faster than the shared-memory tree](#why-this-is-faster-than-the-shared-memory-tree)
- [Warp shuffle benefits](#warp-shuffle-benefits)
- [Beyond reduction: other shuffle tricks](#beyond-reduction-other-shuffle-tricks)
	- [Broadcast a value to the whole warp](#broadcast-a-value-to-the-whole-warp)
	- [Warp-level prefix sum (scan)](#warp-level-prefix-sum-scan)
	- [Atomic aggregation (warp-aggregated atomics)](#atomic-aggregation-warp-aggregated-atomics)
- [Things to watch](#things-to-watch)
- [References](#references)

## The idea in one paragraph

Sum a large array into one number. Each thread first adds up many elements on its own (grid-stride loop). Then each **warp** (32 threads) combines its 32 partial sums using **warp shuffles**: threads read each other's registers directly, with no shared memory and no `__syncthreads()`. Each warp writes one result to shared memory. Warp 0 then reads those (at most 32) values and does one more shuffle reduction. Thread 0 of each block then adds its block's total to the global result with one `atomicAdd`.

So the work goes: **N elements → one value per thread → one per warp → one per block → one in total.**

## What is a warp

A **warp** is a group of 32 consecutive threads within a block. The hierarchy is **grid → blocks → warps → threads**: you choose the grid and block sizes, and the hardware divides each block into warps.

- **The split follows thread index.** Threads 0–31 of a block form warp 0, threads 32–63 form warp 1, and so on. For 2D or 3D blocks, the index used is the linear one: `x + y*blockDim.x + z*blockDim.x*blockDim.y`.
- **Every warp belongs to exactly one block.** A warp never spans two blocks; each block starts its own warp 0.
- **The last warp can be partial.** A 100-thread block has 4 warps, and the last one has only 4 active lanes. The hardware still schedules it as a full 32-lane warp with 28 lanes switched off, which is why block sizes should be multiples of 32.
- **A warp is a hardware unit, not part of the launch setup.** `<<<blocks, threads>>>` sets the grid and block sizes, never the number of warps. A warp is the group of 32 threads the GPU schedules and runs together, so it matters for performance (shuffles, divergence, coalescing) even though it isn't in the launch syntax.

## The code

```cuda
__global__ void reduce_ws(float *gdata, float *out){
  __shared__ float sdata[32];
  int tid = threadIdx.x;
  int idx = threadIdx.x+blockDim.x*blockIdx.x;
  float val = 0.0f;
  unsigned mask = 0xFFFFFFFFU;
  int lane = threadIdx.x % warpSize;
  int warpID = threadIdx.x / warpSize;
  while (idx < N) {  // grid stride loop to load
    val += gdata[idx];
    idx += gridDim.x*blockDim.x;
  }

  // 1st warp-shuffle reduction
  for (int offset = warpSize/2; offset > 0; offset >>= 1)
    val += __shfl_down_sync(mask, val, offset);
  if (lane == 0) sdata[warpID] = val;
  __syncthreads(); // put warp results in shared mem

  // hereafter, just warp 0
  if (warpID == 0){
    // reload val from shared mem if warp existed
    val = (tid < blockDim.x/warpSize)?sdata[lane]:0;

    // final warp-shuffle reduction
    for (int offset = warpSize/2; offset > 0; offset >>= 1)
      val += __shfl_down_sync(mask, val, offset);

    if (tid == 0) atomicAdd(out, val);
  }
}
```

Source: [[1]](#references)

## Line by line

### Setup

| Line | What it does |
|---|---|
| `__global__ void reduce_ws(float *gdata, float *out)` | A kernel: launched from the CPU, runs on the GPU. `gdata` is the input array in global memory; `out` points to one float that will hold the total. `N` (element count) is a global constant. |
| `__shared__ float sdata[32];` | Shared memory for one partial sum per warp. A block has at most 1024 threads = 32 warps, so 32 slots are always enough. |
| `int tid = threadIdx.x;` | The thread's index **inside its block** (0 … blockDim.x−1). |
| `int idx = threadIdx.x+blockDim.x*blockIdx.x;` | The thread's **global** index across the whole grid: where it starts reading `gdata`. |
| `float val = 0.0f;` | This thread's running sum, kept in a register. |
| `unsigned mask = 0xFFFFFFFFU;` | Bit mask of the lanes taking part in the shuffle. All 32 bits set = all 32 lanes of the warp. Every lane named in the mask must execute the same `__shfl_down_sync`. |
| `int lane = threadIdx.x % warpSize;` | Position inside the warp, 0–31. (`warpSize` is a built-in, 32 on all current NVIDIA GPUs.) |
| `int warpID = threadIdx.x / warpSize;` | Which warp of the block this thread is in: threads 0–31 → warp 0, 32–63 → warp 1, and so on. |

### Stage 1: grid-stride load

| Line | What it does |
|---|---|
| `while (idx < N) {` | Keep going while this thread still has elements to read. |
| `val += gdata[idx];` | Add one element to the private sum. Neighbouring threads read neighbouring addresses, so the loads are **coalesced**. |
| `idx += gridDim.x*blockDim.x;` | Jump ahead by the total number of threads in the grid. This lets a fixed-size grid handle any `N`, and each thread ends up summing about `N / (total threads)` elements. |

After this loop every thread holds one partial sum. No thread is idle and no synchronization is needed yet.

### Stage 2: reduce inside each warp

| Line | What it does |
|---|---|
| `for (int offset = warpSize/2; offset > 0; offset >>= 1)` | Offsets 16, 8, 4, 2, 1: five steps (log₂32). |
| `val += __shfl_down_sync(mask, val, offset);` | Each lane reads `val` from lane `lane + offset` in the same warp, straight from that lane's register, and adds it to its own. After offset 16, lane 0 has lanes 0+16; after 8, lanes 0+8+16+24; … after offset 1, **lane 0 holds the sum of all 32 lanes**. Lanes where `lane + offset ≥ 32` get their own value back, so their `val` becomes meaningless, but only lane 0's result is used. |
| `if (lane == 0) sdata[warpID] = val;` | The first lane of each warp writes the warp's total into shared memory, slot `warpID`. |
| `__syncthreads();` | Barrier for the whole block: wait until every warp has written its slot before warp 0 reads them. This is the **only** block-wide sync in the kernel. |

Example with 256 threads per block: 8 warps, so `sdata[0..7]` now hold 8 warp sums.

### Stage 3: warp 0 reduces the warp sums

| Line                                                    | What it does                                                                                                                                                                     |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `if (warpID == 0){`                                     | From here on only the first warp works. Because the condition is uniform across whole warps, there is no divergence inside a warp, so the full mask is still valid.              |
| `val = (tid < blockDim.x/warpSize)?sdata[lane]:0;`      | `blockDim.x/warpSize` is the number of warps in the block (8 in the example). Lanes 0–7 load the 8 warp sums; lanes 8–31 load 0 so they add nothing. (In warp 0, `tid == lane`.) |
| `for (...) val += __shfl_down_sync(mask, val, offset);` | The same 5-step shuffle again. Lane 0 now holds the **total of the whole block**.                                                                                                |
| `if (tid == 0) atomicAdd(out, val);`                    | Thread 0 **of each block** adds its block's total to the global result. The kernel never combines sums across blocks (shuffles, `sdata` and `__syncthreads()` all work only inside one block), so every block ends with its own partial sum. `atomicAdd` is needed because all those blocks write to `*out` at about the same time. Only one atomic per block, so contention is low. |

## What `__syncthreads()` does

`__syncthreads()` is a **barrier for all threads in one block**. When a thread reaches it, the thread waits until every other thread in the same block has reached it too. Then they all continue.

- **It waits for everyone.** No thread moves past the line until the whole block has arrived.
- **It makes memory writes visible.** Anything a thread wrote to shared or global memory before the barrier can be seen by every other thread in the block after it.
- **Why this kernel needs it.** Lane 0 of each warp writes its warp sum to `sdata[warpID]`, then warp 0 reads `sdata`. Without the barrier, warp 0 could read `sdata[3]` before warp 3 has written it, and add a stale or uninitialized value. The barrier makes sure all the warp sums (8 with 256 threads) are in `sdata` first.
- **It does not sync across blocks.** Each block has its own barrier, and blocks cannot wait for each other inside one kernel. That's why the kernel ends with one `atomicAdd` per block instead of sharing an array across blocks. A grid-wide sync needs a separate kernel launch or cooperative groups.
- **It is not needed inside a warp for shuffles.** `__shfl_down_sync` already syncs the lanes named in its mask, so the shuffle loops have no barrier.
- **Every thread of the block must reach the same `__syncthreads()`.** If it sits inside a branch that only some threads take, e.g. `if (tid < 64) __syncthreads();`, the behaviour is undefined: the kernel may hang or give wrong results. In this kernel the barrier is outside every `if`, so all threads reach it.
- **It costs time.** Every warp stalls until the slowest one arrives. A shared-memory tree with 256 threads needs 8 barriers, while this kernel needs one.

## Setting up `out` on the host

The kernel parameter `out` gets its value from `d_out`, an ordinary CPU local variable that holds a GPU address allocated with `cudaMalloc`:

```cuda
int main() {
    float *d_out;                                  // declare d_out, a pointer variable on the CPU stack; uninitialized until cudaMalloc sets it
    cudaMalloc(&d_out, sizeof(float));             // allocate 1 float in GPU global memory and set d_out to its address
    cudaMemset(d_out, 0, sizeof(float));           // set all 4 bytes of the float d_out points to (in GPU global memory) to 0, i.e. 0.0f; the kernel only adds to it

    reduce_ws<<<blocks, threads>>>(d_in, d_out);   // copy d_out's value (a GPU address) into the kernel parameter `out`

    float result;                                  // CPU variable to receive the answer
    cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost);   // copy sizeof(float) bytes from the address d_out points to (in GPU global memory) to the address &result (where result sits on the CPU stack)
    cudaFree(d_out);
}
```

- **Why `d_out` is on the stack, not only in a register.** The compiler may keep a local variable only in a CPU register, but `cudaMalloc(&d_out, ...)` takes its address, and a register has no memory address. So `d_out` must have a real memory location: its slot in `main()`'s stack frame.
- **`result` is on the CPU stack too, not in a register.** Same reason as `d_out`: `cudaMemcpy(&result, ...)` takes its address, and a register has no address. So `result` needs a slot in `main()`'s stack frame.
- **`cudaMalloc(&d_out, ...)` takes the address of the CPU variable** (`float**`), so it can write the GPU address into it.
	- **Passing `d_out` would not work.** C passes arguments by value, so the function would get a copy of `d_out`'s current (uninitialized) value. It could write the GPU address into that copy, but the copy is thrown away on return, and `main()`'s `d_out` would stay uninitialized.
	- **Passing `&d_out` works.** The function gets the address of `d_out`'s slot on the CPU stack and writes through it. This is **pass by pointer**: C's way of getting pass-by-reference behaviour. The address itself is still passed by value, but a copy of an address points to the same place. C++ has true references (`float *&`), but the CUDA runtime is a C API, so it uses a pointer.
- **The CPU must not dereference `d_out`.** `*d_out = 0` or `printf("%f", *d_out)` on the host would crash or read garbage, because that address is in GPU memory. Use `cudaMemset` and `cudaMemcpy` to touch it.
- **Where `out` is stored.**
	- *At launch:* the runtime packs the argument values (`d_in`, `d_out`) into a parameter buffer and sends it to the GPU with the launch.
	- *While the kernel runs:* that buffer sits in the **kernel parameter space**, which on NVIDIA GPUs is a bank of **constant memory**. It's read-only for the kernel and cached, so having all threads read the same value is cheap.
	- *When a thread uses it:* the value is loaded into a **register** of that thread. The compiler can also use the constant directly as an instruction operand, so you may not even see a separate load.
	- So the full path for the address is: CPU stack (`d_out`) → kernel parameter space in GPU constant memory (`out`) → a register when a thread uses it. The float it points to stays in GPU global memory the whole time.
- **`cudaMemcpy` also waits for the kernel to finish.** A kernel launch returns to the CPU right away, while the GPU is still working. `cudaMemcpy` is on the same (default) stream, so it waits until `reduce_ws` is done before copying. That's why `result` holds the final sum and not a partial one, with no explicit `cudaDeviceSynchronize()` needed.
- **The `d_` prefix** is a common naming convention for device pointers. It reminds you not to dereference them on the CPU.

## Global memory vs constant memory

Both live in the **same physical GPU DRAM**. What differs is the size, who can write them, and how reads are cached and delivered to threads.

| | Global memory | Constant memory |
|---|---|---|
| Physical location | GPU DRAM | Also GPU DRAM: a reserved 64 KB region |
| Size | All of the GPU's memory (16 GB on a T4) | 64 KB in total |
| Kernel can write it? | Yes, read and write | No, read-only inside kernels |
| Who writes it | Kernels, or the CPU via `cudaMemcpy` | Only the CPU, via `cudaMemcpyToSymbol`, plus kernel arguments at launch |
| Cache | L2, and L1 on most GPUs | Its own small **constant cache** in each SM |
| Best access pattern | Each thread of a warp reads a **different, consecutive** address (coalesced) | All threads of a warp read the **same** address (broadcast) |
| Worst access pattern | Scattered addresses: many memory transactions | Different addresses in one warp: reads are serialized, one per distinct address |
| How you declare it | `cudaMalloc`, or `__device__ float x[...]` | `__constant__ float c[...]` |

**How a warp reads each one:**
- **Global memory works like a bus.** When the 32 threads of a warp read 32 consecutive addresses, the hardware fetches them in a few wide transactions, and each thread gets its own value. This suits arrays, where every thread wants a different element.
- **Constant memory works like a loudspeaker.** When all 32 threads read the same address, the constant cache reads it once and **broadcasts** it to the whole warp. If the 32 threads ask for 32 different addresses, it serves them one after another, which is 32 times slower.

**What fits each:**
- **Global memory:** big data that each thread indexes differently (input and output arrays, the reduction total). It's also the only one of the two a kernel can write, so `atomicAdd` must target global memory.
- **Constant memory:** small values every thread reads the same way: kernel arguments, convolution filter weights, physics constants, lookup parameters, anything declared `__constant__`.

**In this kernel:**
- `gdata[idx]`: thread *i* reads element *i*. That's different addresses, so global memory is the right place, with coalesced loads.
- `out` (the pointer value): every thread reads the same 8 bytes. That's the ideal case for constant memory, a single broadcast.
- `*out` (the total): it's written by `atomicAdd`, so it must be in global memory. Constant memory is read-only for kernels.

## Rule of thumb: what the GPU can see

- CPU stack, registers and heap are invisible to the GPU (on ordinary systems; the exception is systems with HMM or ATS, such as Grace Hopper, where the GPU can read ordinary host memory).
- Kernel arguments are copied by value to GPU constant memory at launch.
- Pointer arguments only work if the address they hold is GPU-accessible: `cudaMalloc`, managed memory, or pinned/mapped host memory.

## Block size: limits and choice

- **At most 1024 threads per block** on every current NVIDIA GPU: `blockDim.x * blockDim.y * blockDim.z ≤ 1024`, with per-dimension maxima of 1024 (`x`), 1024 (`y`) and 64 (`z`). Going over makes the launch fail with `cudaErrorInvalidConfiguration`, which shows up only if you call `cudaGetLastError()`. This is why `sdata[32]` is always enough: 1024 / 32 = at most 32 warps.
- **Resources can lower the limit.** The whole block must fit on one SM:
	- *Registers:* at most 64K per block. With 128 registers per thread, only 512 threads fit. `__launch_bounds__` tells the compiler the block size so it keeps register use in check.
	- *Shared memory:* 48 KB per block by default; more with an opt-in (64 KB on a T4, 163 KB on an A100, 227 KB on an H100).
- **Threads per SM is a separate number** (1024 on a T4, 2048 on V100/A100/H100). It doesn't limit block size but sets **occupancy**: how many blocks run on an SM at once. Smaller blocks (128–256) give the scheduler more flexibility.
- **Check on your GPU** with `cudaGetDeviceProperties`: `maxThreadsPerBlock`, `maxThreadsDim`, `regsPerBlock`, `sharedMemPerBlock`, `maxThreadsPerMultiProcessor`.
- **The grid is much larger:** up to 2³¹ − 1 blocks in `x` and 65,535 in `y` and `z`. A large `N` is covered with more blocks or a grid-stride loop, not bigger blocks.
- **Recommended block size: 128–256, always a multiple of 32.** Start with 256: full warps, room for several blocks per SM (good occupancy), and enough threads to hide memory latency. Go bigger (512–1024) only when the block needs to share a lot of work through shared memory; go smaller when each thread uses many registers or a lot of shared memory. Then measure, because the best size depends on the kernel and the GPU.

## Why this is faster than the shared-memory tree

- **Fewer barriers.** A shared-memory tree with 256 threads needs a `__syncthreads()` at each of its 8 steps. This kernel has one.
- **Registers instead of shared memory.** The shuffle moves data between registers inside a warp, so there are no shared-memory loads/stores and no bank conflicts in the reduction steps.
- **No idle half of the block.** In a tree, half the threads stop at every step. Here, the grid-stride loop keeps every thread busy during the expensive part (reading global memory).
- **Little shared memory.** 32 floats per block, whatever the block size.

The kernel is still **memory-bound**: the speed limit is reading `N` floats from DRAM, so the goal is to get close to peak bandwidth, and this design is built to do that.

## Warp shuffle benefits

Shuffles help in three ways:

- **Reduce or eliminate shared memory usage.** A shuffle moves values straight between the registers of a warp's lanes. This kernel still needs `sdata[32]` to pass warp sums between warps, but code that only needs a result per warp, or that combines warp results with atomics, needs no shared memory at all. Less shared memory per block can also let more blocks run on an SM at once.
- **Single instruction vs. 2 or more instructions.** One `__shfl_*_sync` compiles to a single `SHFL` instruction. Swapping a value through shared memory takes at least a store, a load, and usually a barrier in between.
- **Reduce level of explicit synchronization.** The lanes named in the mask are synchronized by the shuffle itself, so the warp-level steps need no `__syncthreads()`. A 256-thread shared-memory tree needs 8 barriers; this kernel needs one, only to pass results between warps.

## Beyond reduction: other shuffle tricks

The same instructions do more than sums. Four shuffle variants exist; this kernel uses only the first:

| Intrinsic | Lane *i* receives `var` from |
|---|---|
| `__shfl_down_sync(mask, var, delta)` | lane *i* + `delta` (own value if out of range) |
| `__shfl_up_sync(mask, var, delta)` | lane *i* − `delta` (own value if out of range) |
| `__shfl_xor_sync(mask, var, laneMask)` | lane *i* XOR `laneMask` (butterfly pattern) |
| `__shfl_sync(mask, var, srcLane)` | lane `srcLane` (the same lane for everyone) |

### Broadcast a value to the whole warp

```cuda
// every lane gets lane 0's copy of x, in one instruction
x = __shfl_sync(0xFFFFFFFF, x, 0);
```

- **Use it when one lane computes or loads something the whole warp needs**, e.g. lane 0 reads a row offset or does an `atomicAdd`, and the other 31 lanes need the answer. No shared memory, no barrier.
- **Related trick: all-lanes reduction.** Swap `__shfl_down_sync` for `__shfl_xor_sync` in the reduction loop, and every lane ends with the full warp sum, not just lane 0. That saves the extra broadcast when all lanes need the total (e.g. to normalize in softmax):

```cuda
for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_xor_sync(0xFFFFFFFF, val, offset);   // all 32 lanes now hold the sum
```

### Warp-level prefix sum (scan)

```cuda
// inclusive scan: lane i ends with val[0] + val[1] + ... + val[i]
for (int offset = 1; offset < 32; offset <<= 1) {
    float n = __shfl_up_sync(0xFFFFFFFF, val, offset);
    if (lane >= offset) val += n;   // lanes below offset have no partner, keep their value
}
```

- **Offsets grow 1, 2, 4, 8, 16:** five steps, like the reduction, but every lane keeps a useful result.
- **Every lane must still call the shuffle.** The `if` only guards the add, not the `__shfl_up_sync`, so the full mask stays valid.
- **Exclusive scan** (sum of lanes 0…*i*−1) is the inclusive result minus the lane's own original value.
- **Used for:** stream compaction, radix sort, histogram offsets, and as the warp step of a block-wide or device-wide scan.

### Atomic aggregation (warp-aggregated atomics)

Problem: many threads each need a unique slot in an output array, e.g. a filter that keeps only some elements. One `atomicAdd(&count, 1)` per thread means many atomics on the same address, which run one after another. Instead, one lane per warp does a single atomic for the whole warp:

```cuda
__device__ int atomicAggInc(int *ctr) {
    unsigned active = __activemask();          // lanes that reached this call
    int leader = __ffs(active) - 1;            // lowest active lane
    int lane   = threadIdx.x % warpSize;
    int res;
    if (lane == leader)
        res = atomicAdd(ctr, __popc(active));  // reserve one slot per active lane, once
    res = __shfl_sync(active, res, leader);    // broadcast the base index from the leader
    return res + __popc(active & ((1u << lane) - 1));   // + number of active lanes below me
}

// usage in a filter kernel
if (x[i] > threshold) out[atomicAggInc(&count)] = x[i];
```

- **`__activemask()`** gives the lanes currently running this code (inside the `if`, only those whose element passed).
- **`__popc`** counts set bits: `__popc(active)` is how many slots the warp needs; `__popc(active & lanes-below-me)` is this lane's rank among them.
- **The shuffle broadcast** is what makes this work: the leader's `atomicAdd` result is shared with the other lanes in one instruction.
- **Effect:** up to 32× fewer atomics on the counter. Recent compilers sometimes do this automatically for simple cases, but writing it out shows the pattern and works when they don't.

## Things to watch

- **`*out` must be zeroed before the launch** (e.g. `cudaMemset`), because the kernel only adds to it.
- **Block size must be a multiple of 32.** With the full mask `0xFFFFFFFF`, every lane of every warp must exist and reach the shuffle. A partial last warp breaks this, and `blockDim.x/warpSize` would also round the partial warp away.
- **Float atomics make the result order-dependent.** Blocks finish in a different order on each run, so the last bits of a float sum can change between runs. Switching to `double` makes the error smaller but still not deterministic. For bit-identical results, use integer (fixed-point) sums or a deterministic two-pass reduction.
- **`idx` is `int` while `N` is `size_t`.** Fine for the course's `N` (8M), but `idx` overflows once `N` approaches 2³¹: even below that, `idx += gridDim.x*blockDim.x` can wrap before the `idx < N` check. Use `size_t` for `idx` with very large arrays.
- **Use the `_sync` shuffles.** The `__shfl_*_sync` forms (with a mask) came in with CUDA 9. The old `__shfl_down` without a mask is deprecated and not available when compiling for Volta (`sm_70`) and newer.

## References

1. NVIDIA / OLCF, *CUDA Training Series*. Lecture videos: [YouTube playlist](https://youtube.com/playlist?list=PL6RdenZrxrw-zNX7uuGppWETdxt_JxdMj). Slides and recordings: [OLCF CUDA Training Series page](https://www.olcf.ornl.gov/cuda-training-series/).
