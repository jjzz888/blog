---
layout: post
title: "Cooperative Groups"
date: 2026-12-17 12:00:00 +0800
categories: [cuda, gpu-programming]
---

## Table of contents

- What is Cooperative Groups
- Generic Parallel Algorithms
- Thread Block Tile
- Static Tile Reduce
- Collectives
- Atomic Aggregation
- References

## What is Cooperative Groups

**Cooperative Groups (CG)** is a CUDA C++ library in the `cooperative_groups` namespace. It lets you **name a set of threads as an object and then synchronize or communicate within that set**.

```cpp
// Group types and the functions that create them.
// reduce and scan live in separate headers (see the Collectives table).
#include <cooperative_groups.h>

// Short alias: write cg::this_thread_block() instead of
// cooperative_groups::this_thread_block().
namespace cg = cooperative_groups;
```

### The core idea

Every group, whatever its size, has the same basic interface:

| Method | Meaning |
|---|---|
| `g.num_threads()` | number of threads in the group |
| `g.thread_rank()` | this thread's index in the group, 0 to size − 1 |
| `g.sync()` | barrier for exactly the threads in this group |

Because the interface is shared, you can write **generic algorithms** like `reduce(thread_group g, …)`, and the same code works for a warp, a block or the whole grid. See Generic Parallel Algorithms.

### The group types

| Level | Group | Typical size | Typical use | How to get it: built-in accessor | How to get it: partition an existing group |
|---|---|---|---|---|---|
| active threads in a warp | `coalesced_group` | 1–32 threads (whichever are active) | atomic aggregation | none | `coalesced_threads()` takes the active threads of the current warp; `labeled_partition(...)` and `binary_partition(...)` split a tile or coalesced group by a runtime value |
| sub-warp or warp | `thread_block_tile<N>` | N threads, a power of two: 1–32, or 64–512 with the templated `tiled_partition<N>`; usually 32 (one warp) | `shfl`, `ballot`, `match_*` (tiles of at most 32 only), shuffle-based reduce | none | `tiled_partition<N>(parent)`, where `parent` is a block or a larger tile, e.g. `tiled_partition<4>(tile32)` with `tile32` a 32-thread tile made earlier |
| block | `thread_block` | up to 1024 threads; usually 128–256 | per-block reduce | `this_thread_block()` | none |
| cluster (Hopper and newer) | `cluster_group` | 2–8 blocks (up to 16 with opt-in), so a few hundred to a few thousand threads | `cluster.sync()`, distributed shared memory | `this_cluster()` (needs a cluster launch) | none |
| grid | `grid_group` | every block in the launch; with `grid.sync()`, at most SMs × resident blocks per SM (e.g. 132 SMs × 2 blocks × 1024 threads ≈ 270K threads on an H100) | persistent kernels, `grid.sync()` | `this_grid()` (needs `cudaLaunchCooperativeKernel`) | none |

### What it gives you, in short

- **Explicit, safe synchronization** at any level, with no assumptions about implicit warp synchrony.
- **Fast warp-level operations** on `thread_block_tile`, done in registers with no shared memory.
- **Built-in collectives:** `cg::reduce`, `cg::inclusive_scan`/`exclusive_scan`, `cg::memcpy_async`, `cg::invoke_one`. See Collectives.
- **Cooperation across blocks** through clusters and grid sync.
- **Composable code:** a function's signature, such as `foo(thread_block_tile<32> warp)`, shows which threads have to call it together.

It's the standard, supported way to express thread cooperation in raw CUDA. See the [Cooperative Groups chapter of the CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html).

## Generic Parallel Algorithms

Because every group has the same `thread_rank()`, `num_threads()` and `sync()`, you can write **one function that works for any group size**. The caller chooses whether it runs across a block or a warp by the group it passes in.

The code below is a teaching example: it shows the idea of generic group code, but it's not how a reduction is written today. For that, see Modern version.

```cpp
// Generic tree reduction over any thread_group.
// x: scratch space (usually shared memory), one slot per thread in g.
// val: this thread's input value; it becomes a partial sum as the loop runs.
__device__ int reduce(const cg::thread_group& g, int *x, int val) {
    // This thread's index in the group: 0 .. size - 1.
    int lane = g.thread_rank();

    // Each round halves the number of active threads: log2(size) rounds in total.
    for (int i = g.num_threads() / 2; i > 0; i /= 2) {
        // Publish my partial sum, then wait until everyone has written theirs,
        // so the read below sees the other thread's value.
        x[lane] = val;
        g.sync();

        // The lower half adds in the value from the matching upper-half thread.
        if (lane < i) val += x[lane + i];

        // Wait until everyone has read, so nobody overwrites x[lane] in the next
        // round while a slower thread is still reading it.
        g.sync();
    }
    // Only lane 0 holds the full total; the other lanes hold partial sums.
    return val;
}
```

**Where the data lives:**

- **`val`, `lane` and `i` are in registers.** They're by-value parameters and locals, so each thread has its own copy and the compiler keeps them in registers.
- **`x` the pointer is in a register too, but the memory it points to is the caller's choice.** Nothing in `reduce` makes it shared memory. The intended use is a `__shared__` array, e.g. `__shared__ int scratch[256];` passed as `x`. A `cudaMalloc`'d pointer would also give the right answer, since `g.sync()` makes global-memory writes visible within the group as well, but every round would go through L1/L2 instead of on-chip shared memory, so it would be slower.
- **So every round, partial sums go register → shared memory → register.** The shuffle version in Modern version skips the shared-memory step: values move straight from one lane's register to another's.

**What `thread_group` is:** the **generic group type**, one type that can hold a group of any size, where the size is only known at runtime. It's not a row of its own in The group types table. A `thread_group` variable holds one of the groups from the table, and which row it is depends on what's assigned to it:

| Call site | Row in the table |
|---|---|
| `thread_group g = this_thread_block();` | block (`thread_block`) |
| `thread_group g = tiled_partition(block, 32);` | sub-warp or warp: a 32-thread tile, but with its size set at runtime, so it isn't a `thread_block_tile<32>` |
| `thread_group g = coalesced_threads();` | active threads in a warp (`coalesced_group`) |

Assigning one of these to a `thread_group` loses its specific type, and only the shared methods (`num_threads()`, `thread_rank()`, `sync()`) remain. That's why the teaching code can't call `shfl`: even when `g` is actually a warp, the compiler doesn't know that from the type. The cluster and grid rows have their own types (`cluster_group`, `grid_group`), and people don't normally pass those around as `thread_group`.

The two ways to call it:

```cpp
// Per-block: all threads in the block take part (e.g. 256).
cg::thread_group block = cg::this_thread_block();
reduce(block, ptr, myVal);

// Per-warp: the 32 threads of this thread's warp take part.
cg::thread_group warp = cg::tiled_partition(cg::this_thread_block(), 32);
reduce(warp, ptr, myVal);
```

### Walkthrough

8 threads, every `val = 1`:

| `i` | Active lanes (`lane < i`) | What they do | `val` per lane after |
|---|---|---|---|
| 4 | 0–3 | `val += x[lane + 4]` | `2 2 2 2 1 1 1 1` |
| 2 | 0–1 | `val += x[lane + 2]` | `4 4 2 2 1 1 1 1` |
| 1 | 0 | `val += x[1]` | `8 4 2 2 1 1 1 1` |

Only **lane 0** ends up with the full total (8). Every thread returns something, but only lane 0's result should be used.

### Caveats

1. **Per-warp scratch space must not overlap.** `x[lane]` uses lanes 0–31 in every warp, so if all warps pass the same `ptr` they overwrite each other's data. Give each warp its own slice, e.g. `ptr + warp_id * 32`.
2. **`g.num_threads()` must be a power of two**, or the halving skips elements.
3. **Every thread in the group must call `reduce`.** `g.sync()` is a barrier, so calling it from inside a branch that only some threads take will hang or give undefined behavior.
4. **It's slower than the alternatives.** Each round costs two barriers and a shared-memory store from every thread. As a block reduction it's slightly slower than a classic shared-memory tree, and for a warp it's much slower than shuffles. See Modern version.

### Modern version

Shuffles need a **compile-time tile size**, so the modern code takes a `thread_block_tile<N>` (from `tiled_partition<N>`) instead of a runtime-sized `thread_group`, which has no `shfl`.

| Educational version                                            | Modern equivalent                                                                                      |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| per-warp reduction through shared memory `x[]` with `g.sync()` | `cg::reduce` or a `shfl_down` loop on a `thread_block_tile<32>`: values stay in registers              |
| `tiled_partition(block, 32)` → `thread_group`                  | `tiled_partition<32>(block)` → `thread_block_tile<32>`, which has `shfl`, `ballot` and the collectives |
| per-block tree with 2 barriers per round                       | reduce inside each warp, then one `block.sync()` to combine the warp sums, or `cub::BlockReduce`       |
| only lane 0 gets the result                                    | `cg::reduce` gives every lane the result                                                               |

**Hand-written shuffle loop**, the same shape as the teaching version:

```cpp
// Works for any tile size N (a power of two, at most 32).
// No scratch pointer: values move between the lanes' registers.
template <unsigned N>
__device__ int reduce(const cg::thread_block_tile<N>& g, int val) {
    // Offsets N/2, N/4, ..., 1. Each lane adds the value from lane (rank + i).
    // The shuffle synchronizes the tile itself, so there's no g.sync().
    for (int i = g.num_threads() / 2; i > 0; i /= 2)
        val += g.shfl_down(val, i);
    // Only lane 0 holds the full total. With g.shfl_xor(val, i) instead,
    // every lane ends with it.
    return val;
}

// Call site (per-warp)
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
int sum = reduce(warp, myVal);
```

**Where the data lives.** Everything stays in registers. `val` and `i` are each thread's own locals, and `g` is a small handle whose tile size `N` is a compile-time constant, so it costs at most a register or two. The function never touches shared or global memory. Normally a thread can't read another thread's registers, so the exchange goes through the SM's shuffle hardware, which copies a value from one lane's register into another's in a single instruction. Compared with the teaching version, the path per round goes from register → shared memory → register to just register → register.

**What `g.shfl_down(val, i)` does.** Every lane in the tile calls it together. Lane *r* gets back the `val` held by lane *r* + *i*, and if *r* + *i* is past the end of the tile, it gets its own `val` back. That's why the upper lanes' results become meaningless, while lane 0 always reads from a real partner. With an 8-lane tile and `i = 4`, lanes 0–3 receive the values of lanes 4–7 and add them in, so after rounds `i = 4, 2, 1`, lane 0 holds the sum of all 8. The tile supplies the participating-lane mask itself, and the call compiles to one `SHFL` instruction that also synchronizes those lanes, which is why the loop needs no `g.sync()`. See [warp shuffle functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions).

**Built-in collective**, which is what you'd actually write:

```cpp
#include <cooperative_groups/reduce.h>

auto warp = cg::tiled_partition<32>(cg::this_thread_block());

// Every lane gets the total. For int on Ampere and newer GPUs this compiles to
// a single redux.sync instruction instead of a loop.
int sum = cg::reduce(warp, myVal, cg::plus<int>());
```

**Per block.** Shuffles stop at the warp boundary, so a block reduction combines the per-warp sums through a small shared array, with **one** block-wide barrier. See Combining them for a block reduction.

## Thread Block Tile

A **thread block tile** is a fixed-size group of consecutive threads cut out of a thread block. It's the compile-time version of `tiled_partition`.

```cpp
// <32> is the number of threads per tile. The size is part of the type,
// so the compiler knows it.
cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cg::this_thread_block());
cg::thread_block_tile<4>  tile4  = cg::tiled_partition<4>(cg::this_thread_block());
```

### Row-major order

Threads are ordered by their linear rank in the block (`threadIdx.x` first, then `y`, then `z`) and cut into consecutive chunks:

- `tiled_partition<32>`: threads 0–31 are tile 0, threads 32–63 are tile 1, and so on. **Each tile is exactly one hardware warp.**
- `tiled_partition<4>`: threads 0–3, 4–7, … each form a tile, so one warp holds 8 tiles of 4 threads.

### Dynamic vs. templated

| | `tiled_partition(g, 32)` | `tiled_partition<32>(g)` |
|---|---|---|
| Returns | `thread_group` | `thread_block_tile<32>` |
| Size known | at runtime | at compile time |
| `sync`, `size`, `thread_rank` | yes | yes |
| Warp ops (`shfl`, `ballot`, …) | no | **yes** |

### Why the warp operations only exist here

`shfl_*`, `any`, `all`, `ballot` and `match_*` are **warp-level hardware instructions**. They exchange data or votes between threads of the same warp through registers, without shared memory. That only works if the group is guaranteed to fit inside one warp (size ≤ 32) and the compiler knows the size. A compile-time tile size meets both conditions, and it lets the compiler build the lane masks and the shuffle width as constants, so the operations are fast.

For tiles smaller than 32, the operations stay inside the tile. For example, `tile4.shfl_down(v, 1)` only reads from the 4 lanes of its own tile, and `tile4.ballot(p)` returns a 4-bit mask.

### The tile operations

Every thread in the tile must call these together. All of them move data or votes **between registers inside one warp, in one hardware instruction**, with no shared memory and no `sync()`. The examples use a 4-thread tile: `auto t = cg::tiled_partition<4>(block);`.

**Shuffles: read another thread's register.** Each thread passes in its own value and gets back the value of some other thread in the tile. Input `v = [10, 20, 30, 40]` for ranks 0–3:

| Call | Each thread reads from | Result | Typical use |
|---|---|---|---|
| `t.shfl(v, 2)` | rank 2 | `[30, 30, 30, 30]` | **broadcast** one thread's value to the whole tile |
| `t.shfl_down(v, 1)` | rank + 1 | `[20, 30, 40, 40]` | **reduction**, with the total ending up in rank 0 |
| `t.shfl_up(v, 1)` | rank − 1 | `[10, 10, 20, 30]` | **prefix sum (scan)** |
| `t.shfl_xor(v, 1)` | rank XOR 1 | `[20, 10, 40, 30]` | **butterfly all-reduce**: every thread gets the total |

When the source rank falls outside the tile (past the top for `shfl_down`, below 0 for `shfl_up`), the thread **keeps its own value**. That's why the last entry stays 40 and the first stays 10.

```cpp
// All-reduce with shfl_xor: every lane ends with the sum.
// Round i = 2 swaps with the partner 2 ranks away, then i = 1 with the neighbor.
for (int i = t.num_threads() / 2; i > 0; i /= 2)
    v += t.shfl_xor(v, i);
// v == 100 on all 4 threads
```

The `shfl_down` version, where only lane 0 ends with the total, is in Modern version.

**Votes: combine a true/false value from every thread.** Input `p = [1, 0, 1, 1]`:

| Call | Result | Meaning |
|---|---|---|
| `t.any(p)` | true | at least one thread has `p` true |
| `t.all(p)` | false | not every thread has `p` true |
| `t.ballot(p)` | `0b1101` = 13 | bitmask where bit *i* is rank *i*'s `p` |

Every thread gets the same result. Common uses:

- `any` / `all`: exit a loop early once no thread, or every thread, is done.
- `ballot`: count matching threads with `__popc(mask)`, or find your write position in stream compaction with `__popc(mask & ((1u << rank) - 1))`, the number of passing threads below you.

**Match: find threads holding the same value** (Volta, sm_70, and newer). Input `key = [5, 7, 5, 9]`:

| Call | Result per thread |
|---|---|
| `t.match_any(key)` | rank 0: `0b0101`, rank 1: `0b0010`, rank 2: `0b0101`, rank 3: `0b1000` |
| `t.match_all(key, pred)` | `0` on all threads, `pred = false` (the keys aren't all equal) |

- **`match_any`** returns a mask of the threads whose key equals yours. Its main use is **combining atomics** when threads target different addresses: threads hitting the same histogram bin pick one leader, which does a single `fetch_add(count)` for the group. This extends Atomic Aggregation beyond a single counter.
- **`match_all`** checks whether every thread holds the same value. If so, it returns the full mask and sets `pred = true`; otherwise it returns 0 and sets `pred = false`.

See [thread_block_tile](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#cg-api-thread-block-tile), and the [shuffle](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-shuffle-functions), [vote](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-vote-functions) and [match](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-match-functions) function references.

## Static Tile Reduce

The reduction from Generic Parallel Algorithms, rewritten for a `thread_block_tile<size>`. The tile size is a template parameter, so it's known at compile time, and the tile has `shfl_down`. Values move between registers instead of going through shared memory.

```cpp
// Per-tile reduction for a tile of `size` threads (a power of two, at most 32).
// Because size is a template parameter, g has shfl_down.
template <unsigned size>
__device__ int tile_reduce(const cg::thread_block_tile<size>& g, int val) {
    // Offsets size/2, ..., 1: log2(size) rounds. Each lane adds the val held by
    // lane (rank + i). The shuffle synchronizes the tile itself, so there's no g.sync().
    for (int i = g.num_threads() / 2; i > 0; i /= 2)
        val += g.shfl_down(val, i);
    // Only rank 0 of each tile holds the tile's total.
    return val;
}

// Call site: tiles of 16 threads, so each warp holds 2 independent tiles.
auto g = cg::tiled_partition<16>(cg::this_thread_block());
int sum = tile_reduce(g, myVal);
```

With 16-thread tiles the loop runs `log2(16) = 4` rounds, `i = 8, 4, 2, 1`. Each warp holds two tiles, so lanes 0 and 16 of each warp end up with their own tile's total.

### Shared memory vs. shuffle

Both versions do the same tree reduction: halve the stride each round and add in the partner's value. The difference is **how a thread reads its partner's value**.

| | Shared-memory version (Generic Parallel Algorithms) | Shuffle version (above) |
|---|---|---|
| Data path | register → shared memory → register | register → register, directly |
| Work per round | store, `sync()`, load, add, `sync()` | one `shfl_down` plus an add |
| Synchronization | explicit barriers, two per round | none needed: the threads exchanging values sit in one warp and the shuffle synchronizes them |
| Scratch memory | one `int` slot per thread in the group | none |
| Group size | any size, up to a whole block (1024) | at most 32 (has to fit in one warp) |
| Group type | plain `thread_group`, size known at runtime | `thread_block_tile<N>`, size known at compile time |
| Pitfalls | races if you forget a `sync()`, bank conflicts, warps overwriting each other's scratch slots | none of those. The main limit is the warp-size cap |

**Why the shuffle version is faster:**

1. **Fewer instructions.** Each round is one shuffle and one add, instead of a store, a barrier, a load and a second barrier.
2. **No barriers.** `g.sync()` on a whole block makes every warp wait for the slowest one. A shuffle only involves the threads in one warp.
3. **No shared memory used.** That leaves more shared memory for other data and can let more blocks run on each SM, which raises occupancy.
4. **No bank conflicts and no scratch-space indexing mistakes**, because there's no array to index.

### Combining them for a block reduction

A shuffle can't reach across warps, so a full-block reduction usually uses both: shuffles inside each warp, then a small shared array to combine the per-warp sums, with **one** block-wide barrier.

```cpp
// Sums one int per thread across the whole block.
// block: the calling thread's block, passed by reference.
// val: this thread's input value. Returns the block total on the threads of warp 0.
__device__ int block_reduce(const cg::thread_block& block, int val) {
    // Scratch space for the per-warp sums, in shared memory: one copy per block,
    // visible to all its threads. 32 slots, because a block has at most
    // 1024 / 32 = 32 warps.
    __shared__ int warp_sums[32];

    // Split the block into tiles of 32 consecutive threads and get the tile this
    // thread belongs to: its warp. The size is a compile-time constant, so the
    // tile supports shuffles and cg::reduce.
    auto warp = cg::tiled_partition<32>(block);

    // 1. Every lane passes in its val and gets back the sum of all 32 values in
    //    its warp. Done with shuffles, register to register.
    val = cg::reduce(warp, val, cg::plus<int>());

    // 2. One thread per warp, lane 0, stores the warp's sum.
    //    meta_group_rank() is the warp's index in the block (0, 1, 2, ...),
    //    so each warp writes its own slot.
    if (warp.thread_rank() == 0)
        warp_sums[warp.meta_group_rank()] = val;

    // Wait until every warp has written its slot before anyone reads them.
    // This is the only block-wide barrier.
    block.sync();

    // 3. meta_group_size() is the number of warps in the block.
    int n_warps = warp.meta_group_size();

    // Threads 0 .. n_warps - 1 (all in warp 0) load one warp sum each.
    // Every other thread uses 0, so unwritten slots never get added in.
    val = (block.thread_rank() < n_warps) ? warp_sums[block.thread_rank()] : 0;

    // Warp 0 adds up the warp sums with one more shuffle reduction.
    // The other warps skip this and keep val = 0.
    if (warp.meta_group_rank() == 0)
        val = cg::reduce(warp, val, cg::plus<int>());

    // The block total is valid on every lane of warp 0. Other warps return 0.
    return val;
}
```

**Where the data lives:**

- **`val`, `n_warps` are in registers.** Each thread has its own copy.
- **`block` and `warp` are small handles, also in registers.** `block` is passed by reference, but its methods read built-in values like `threadIdx`. `warp`'s size is a compile-time constant, so it only has to store its rank information.
- **`warp_sums` is in shared memory.** There's one 32-int array (128 bytes) per block, shared by all of the block's threads. It's the only place data crosses from one warp to another.
- **So the data path is:** registers → shuffle inside each warp → one shared-memory write per warp → one shared-memory read by warp 0 → shuffle inside warp 0. Shared memory carries only one value per warp, not one per thread.

**Step by step:**

1. **Reduce inside each warp.** `cg::reduce(warp, …)` sums the 32 values in each warp with shuffles. All warps do this at the same time, independently, and every lane ends up with its warp's sum.
2. **Publish one value per warp.** Lane 0 of each warp writes the warp's sum to `warp_sums[warp index]`. `block.sync()` then makes every thread wait until all warps have written, so the reads in step 3 see complete data.
3. **Gather the warp sums into warp 0.** Thread *k*, for *k* < number of warps, loads `warp_sums[k]`. All those threads sit in warp 0, because the number of warps is at most 32. The rest load 0, so the slots no warp wrote to are never read.
4. **Reduce once more, in warp 0.** Warp 0 runs `cg::reduce` on the loaded values, and every lane of warp 0 gets the block total. The other warps skip it and return 0, so the caller should use the result from warp 0 only, usually from `block.thread_rank() == 0`.

**Walkthrough:** a block of 128 threads (4 warps), where each thread's `val` is its own rank, 0 to 127. The expected total is 0 + 1 + … + 127 = **8128**.

| Step | Warp 0 (threads 0–31) | Warp 1 (32–63) | Warp 2 (64–95) | Warp 3 (96–127) |
|---|---|---|---|---|
| input `val` | 0 … 31 | 32 … 63 | 64 … 95 | 96 … 127 |
| 1. after warp `reduce` | 496 on every lane | 1520 | 2544 | 3568 |
| 2. lane 0 writes | `warp_sums[0] = 496` | `warp_sums[1] = 1520` | `warp_sums[2] = 2544` | `warp_sums[3] = 3568` |
| `block.sync()` | `warp_sums = [496, 1520, 2544, 3568, ?, …, ?]` | | | |
| 3. load (`n_warps = 4`) | threads 0–3: 496, 1520, 2544, 3568; threads 4–31: 0 | 0 | 0 | 0 |
| 4. warp 0 `reduce` | **8128** on every lane | 0 (skipped) | 0 (skipped) | 0 (skipped) |

Slots 4–31 hold whatever was in shared memory before (`?`), but nobody reads them because only threads 0–3 load from the array.

**Things to know:**

- **The block size must be a multiple of 32.** `tiled_partition<32>` requires the parent's size to divide evenly into tiles.
- **Calling it twice in a row needs a barrier in between.** In a second call, a fast warp could write `warp_sums` while warp 0 is still reading the first call's values. Put a `block.sync()` between the calls.

Shared memory now holds only **one value per warp**, at most 32 slots, instead of one per thread. It's only used to pass results between warps, and there's a single barrier instead of two per round. This is roughly what `cub::BlockReduce` does internally.

**Rule of thumb:** use shuffles within a warp, and use shared memory only to move data between warps.

## Collectives

A **collective** is an operation that **every thread in a group calls together** and that produces a combined result, like a sum across all threads.

| Collective | Header | What it does | Example (4-thread tile, values `[1,2,3,4]`) |
|---|---|---|---|
| `cg::reduce(g, val, op)` | `<cooperative_groups/reduce.h>` | combines every thread's value with `op`; **every** thread gets the result | `cg::plus<int>()` → `10` on all threads |
| `cg::inclusive_scan(g, val, op)` | `<cooperative_groups/scan.h>` | running total, including your own value | `[1, 3, 6, 10]` |
| `cg::exclusive_scan(g, val, op)` | `<cooperative_groups/scan.h>` | running total of the threads before you | `[0, 1, 3, 6]` |
| `cg::memcpy_async(g, dst, src, bytes)` + `cg::wait(g)` | `<cooperative_groups/memcpy_async.h>` | the group copies a chunk from global to shared memory together, asynchronously | the group stages a tile into shared memory |
| `cg::invoke_one(g, fn)` / `invoke_one_broadcast(g, fn)` | `<cooperative_groups.h>` | one thread runs `fn`; the broadcast version shares its return value with the whole group | the leader's `fetch_add` in Atomic Aggregation |

`op` can be `cg::plus`, `cg::less` (min), `cg::greater` (max), `cg::bit_and`, `cg::bit_or`, `cg::bit_xor`, or your own lambda.

### Example

```cpp
// this_thread_block(): all threads in this block.
// tiled_partition<32>: split it into tiles of 32 consecutive threads and return
// the tile this thread belongs to, i.e. its warp. auto = thread_block_tile<32>;
// the size is a compile-time constant, so warp-level operations are available.
auto warp = cg::tiled_partition<32>(cg::this_thread_block());

// Every thread passes in its own val; cg::plus says to add.
// Every thread gets back the sum of all 32 values.
// Replaces a hand-written shfl_down reduction loop.
int sum = cg::reduce(warp, val, cg::plus<int>());

// Every thread passes in count (items it wants to write) and gets back the sum of
// the counts from lower-ranked threads, excluding its own:
// counts [2, 0, 3, 1] -> offsets [0, 2, 2, 5].
// That is where each thread starts writing in a shared output buffer, so outputs
// don't overlap. Replaces a hand-written shfl_up prefix sum.
int offset = cg::exclusive_scan(warp, count, cg::plus<int>());
```

### Things to know

- **Scope:** `reduce` and the scans work on `thread_block_tile<N>` (including the 64–512 tiles) and `coalesced_group`, not directly on a `thread_block`. For a block-wide sum, reduce each warp, then combine the per-warp results through shared memory.
- **Speed:** they compile to the same shuffles you'd write by hand. On Ampere and newer GPUs, `reduce` on integers can use a single hardware warp-reduce instruction (`redux.sync`), which is faster than a loop.
- **Everyone must call:** like `sync()`, all threads in the group have to reach the call, or the result is undefined.

See [group collectives in the programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#collective-operations).

## Atomic Aggregation

A warp-aggregated atomic gives each calling thread a **unique slot index** from a shared counter. Instead of every thread doing its own atomic, the active threads in a warp **combine their increments into a single atomic**.

```cpp
#include <cuda/atomic>

// GPU-side function, inlined into the caller.
// p points to the shared counter; returns this thread's slot index.
inline __device__ int atomicAggInc(int *p) {
    // The threads of this warp that are active right now, ranked 0, 1, 2, ...
    // in lane order. g.num_threads() is how many there are.
    cg::coalesced_group g = cg::coalesced_threads();

    // One leader runs the lambda ([&] captures p and g by reference).
    // It reserves g.num_threads() slots with a single fetch_add, which returns the
    // old counter value: the start of the reserved range. (int) converts
    // g.num_threads() (unsigned 64-bit) to the counter's type.
    // The result is broadcast, so every thread in g gets the same base.
    int base = cg::invoke_one_broadcast(g, [&] {
        cuda::atomic_ref<int, cuda::thread_scope_device> counter(*p);
        return counter.fetch_add((int)g.num_threads(), cuda::memory_order_relaxed);
    });

    // Each thread adds its rank: slots base, base + 1, ..., base + size - 1.
    return base + g.thread_rank();
}
```

[`cuda::atomic_ref`](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic_ref.html) makes operations on an ordinary `int` atomic. `counter.fetch_add(n)` adds `n` to the counter and returns the **old** value, as **one indivisible operation**. A plain `*p += 1` is a separate load, add and store, so when two threads update the same address they can both load 100 and both store 101, losing one update. `fetch_add` carries out the whole read-modify-write as a single unit, so that can't happen. Because each thread gets a different "before" value back, the return value works as a **unique ticket**, which is how `atomicAggInc` hands out slots. The cost is contention: atomics on different addresses run in parallel, but atomics on the **same** address are applied one at a time, and warp aggregation exists to cut down how many of those there are.

The two choices in the code are both the cheapest that still work for a ticket counter:

- **`thread_scope_device`**: only threads on this GPU touch the counter. The default, `thread_scope_system`, also makes the atomic coherent with the CPU and other GPUs, which can cost more.
- **`memory_order_relaxed`**: only the counter update itself has to be atomic, and no other memory accesses need to be ordered around it. The default is sequentially consistent, which adds fences. If other threads were going to read data written before the increment, you'd need acquire/release ordering instead.

### The typical use: filtering (stream compaction)

```cpp
// Each thread checks its own element. Only the threads whose element passes
// enter the block, so the warp diverges here.
if (in[i] > threshold) {
    // The passing threads get distinct output positions from the global counter,
    // with one atomic per warp. coalesced_threads() inside picks up exactly them.
    int idx = atomicAggInc(&count);

    // Each passing thread writes to its own slot. The output is densely packed,
    // though not in the original order across warps.
    out[idx] = in[i];
}
```

Done naively with a `fetch_add(1)` per thread, every passing thread issues an atomic to the **same address**, so the hardware has to process them one after another. Warp aggregation replaces up to 32 of those with one.

### Step by step

1. **`coalesced_threads()`** forms a group of the threads that are **currently active**, the ones that passed the `if`. Ranks are given out in lane order: if lanes 3, 7, 12, 20 and 31 are active, they get ranks 0 to 4.
2. **`invoke_one_broadcast`** picks one **leader** thread to run the lambda. The leader reserves `g.num_threads()` slots with a single `fetch_add`, which returns the counter's value from before the add: the start of the reserved range. That value is then **broadcast** to every thread in the group.
3. **`base + g.thread_rank()`**: each thread adds its own rank to get its slot.

The whole function body written out by hand, with an explicit leader and shuffle. The `if` and `g.shfl(prev, 0)` together do what `invoke_one_broadcast` does, and `g.thread_rank() + …` is step 3. One difference: here the leader is always rank 0, while `invoke_one_broadcast` lets the implementation pick any thread. The result is the same either way.

```cpp
// Per-thread variable; only the leader gives it a meaningful value.
int prev;

// Rank 0 is the leader: it reserves g.num_threads() slots and stores the old counter
// value (the start of the range). The other threads skip this; their prev stays
// uninitialized, which is fine because nothing reads it.
if (g.thread_rank() == 0) {
    cuda::atomic_ref<int, cuda::thread_scope_device> counter(*p);
    prev = counter.fetch_add((int)g.num_threads(), cuda::memory_order_relaxed);
}

// g.shfl(prev, 0): every thread reads prev from rank 0, broadcasting the base.
// It's outside the if because the whole group has to call it together.
// Adding thread_rank() gives each thread its own slot.
prev = g.thread_rank() + g.shfl(prev, 0);
```

### Walkthrough

Say the counter is at **100** and 5 threads in a warp are active:

| Step | Result |
|---|---|
| leader (rank 0) does `fetch_add(5)` | returns 100, counter becomes 105 |
| broadcast to the group | every active thread gets 100 |
| `+ thread_rank()` | the threads get slots **100, 101, 102, 103, 104** |

That's one atomic instead of five, and in the worst case one instead of 32. The output is the same as five separate atomics, except for the order in which slots are assigned.

### Why it's called "opportunistic"

You don't know ahead of time which threads, or how many, will reach this code. `coalesced_threads()` just takes **whichever threads happen to be together right now**. With full convergence that's up to 32 threads, and with heavy divergence it can be as few as one. Either way the result is correct, only the savings change.

### Caveats

1. **Every thread in the group must pass the same `p`.** The leader increments only its own `p`. If threads target different counters (such as different histogram bins), first group them by address with `match_any` or `labeled_partition`.
2. **Slot order is not deterministic across warps.** Within a warp, slots follow lane order. Across warps, it depends on which atomic lands first. That's fine for compaction where order doesn't matter, but not if you need a stable order. For that, use a prefix-sum-based compaction, such as `cub::DeviceSelect`.
3. **The compiler often does this for you.** For a plain per-thread increment of a single counter, nvcc can generate warp-aggregated code automatically. Writing it by hand still helps when the pattern is less obvious to the compiler.

See [invoke_one and invoke_one_broadcast](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#invoke-one).

## References

- [CUDA Programming Guide: Cooperative Groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html)
- [CUDA Programming Guide: Cooperative Groups API reference](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/device-callable-apis.html#cg-api-common-header)
- [CUDA Programming Guide: Warp functions (shuffle, vote, match, reduce)](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-functions)
- [CUDA Programming Guide: Atomic functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomic-functions)
- [libcu++: `cuda::atomic_ref`](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/synchronization_primitives/atomic_ref.html)
- [CUDA Core Compute Libraries (CCCL) documentation, including CUB (`BlockReduce`, `DeviceSelect`)](https://nvidia.github.io/cccl/)
