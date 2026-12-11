---
layout: post
title: "CUDA Series: Unified Memory"
date: 2026-12-11 00:00:00 +0800
categories: [cuda, gpu, notes]
---

## Table of contents

- [Unified Memory vs managed memory](#unified-memory-vs-managed-memory)
- [Unified Memory as a virtual memory system](#unified-memory-as-a-virtual-memory-system)
- [What a managed pointer points to](#what-a-managed-pointer-points-to)
- [On-demand faulting](#on-demand-faulting)
- [Prefetching](#prefetching)
- [Memory advice hints](#memory-advice-hints)
- [System-wide atomics](#system-wide-atomics)
- [Where Unified Memory is a good fit](#where-unified-memory-is-a-good-fit)
- [Where explicit memory is still preferred](#where-explicit-memory-is-still-preferred)
- [Appendix: Virtual memory terms](#appendix-virtual-memory-terms)
- [Appendix: Hardware terms](#appendix-hardware-terms)
- [Appendix: Driver and software terms](#appendix-driver-and-software-terms)
- [References](#references)

## Unified Memory vs managed memory

People often use the two terms interchangeably, but strictly they are two levels of the same thing:

- **Unified Memory (UM)** is the **programming model**: a single pointer that both the CPU (central processing unit) and the GPU (graphics processing unit) can dereference, with the system keeping the data coherent by moving or mapping pages as needed. You no longer write `cudaMemcpy` between a host copy and a device copy.
- **Managed memory** is the **allocation type** that implements that model in CUDA (originally short for Compute Unified Device Architecture). You get it from `cudaMallocManaged()` or a `__managed__` variable. The driver "manages" where its pages live, migrating them on demand to whichever processor touches them.

So managed memory is how you get Unified Memory. Today the term "Unified Memory" covers a bit more, because on some systems ordinary `malloc` memory also qualifies: on Linux through [HMM](#hmm-heterogeneous-memory-management) (Heterogeneous Memory Management), and on [Grace Hopper / Grace Blackwell](#grace-hopper--grace-blackwell) through [ATS](#ats-address-translation-services) (Address Translation Services).

## Unified Memory as a virtual memory system

Strictly speaking, **virtual memory is the mechanism** (address translation, page tables, page faults; see [Appendix: Virtual memory terms](#appendix-virtual-memory-terms)) and **Unified Memory is the programming model** built on top of it (one pointer, usable everywhere, kept coherent). Under the hood, on Pascal+ Linux, Unified Memory is implemented as a **virtual memory system that spans the CPU and the GPU**. It has all the classic ingredients:

| Virtual memory feature | In Unified Memory |
|---|---|
| Programs use **virtual addresses**, not physical ones | The `data` pointer is a virtual address in a shared CPU/GPU address space |
| **Page tables** translate virtual to physical addresses | Both the CPU and the GPU have page tables (or share one, with ATS) |
| **Demand paging**: pages are brought in only when touched | A GPU page fault triggers migration of the missing page |
| Physical memory is allocated **lazily** | Pages are created on first touch, not at `cudaMallocManaged` |
| **Oversubscription**: you can allocate more than the fast memory holds | You can allocate 64 GB on a 16 GB GPU |
| **[Eviction](#eviction)** when memory is full | The driver evicts least-recently-used GPU pages to CPU RAM (random-access memory, the system's main memory) |

The analogy to classic operating system (OS) virtual memory (VM) is direct:

```
Classic OS VM:      RAM        = fast memory,  disk    = backing store
Unified Memory:     GPU memory = fast memory,  CPU RAM = backing store
```

GPU memory behaves like a cache for a larger address space that lives in system RAM.

### How it varies by platform and generation

- **Kepler/Maxwell (pre-Pascal) and Windows today.** There are shared virtual addresses through [UVA](#uva-unified-virtual-addressing) (Unified Virtual Addressing), but **no demand paging** on the GPU: managed data is bulk-copied at kernel launch, and the CPU can't touch it while a kernel runs. That's shared addressing without real virtual-memory behavior.
- **Pascal+ on Linux.** A true demand-paged virtual memory system. The CUDA driver's [UVM](#uvm-unified-virtual-memory-driver) (Unified Virtual Memory) component manages the GPU side and keeps it consistent with the CPU side.
- **[HMM](#hmm-heterogeneous-memory-management) (CUDA 12.2+, Linux).** Unified Memory is integrated with the **Linux kernel's own virtual memory**, so even plain `malloc` memory participates.
- **[Grace Hopper / Grace Blackwell](#grace-hopper--grace-blackwell) (ATS + NVLink-C2C, the chip-to-chip link).** The GPU uses the **operating system's own page tables** directly. Here Unified Memory isn't a separate virtual memory layered on top: it **is** the OS virtual memory, shared by the CPU and the GPU.

The trend over time is clear. Unified Memory started as a copying convenience and became an independent GPU virtual memory system. On newer hardware it's merging into the single, OS-managed virtual memory that the CPU and the GPU share.

## What a managed pointer points to

### Allocating managed memory

Managed memory is allocated with `cudaMallocManaged`, the Unified Memory counterpart of `cudaMalloc`. For the API details, see [`cudaMallocManaged`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) in the CUDA Runtime API reference.

The returned pointer works in both host code and kernels. Free it with `cudaFree`, the same as `cudaMalloc` memory. A typical round trip:

```cpp
float *data;
size_t size = N * sizeof(float);
cudaMallocManaged(&data, size);       // one allocation, no host/device copies

for (int i = 0; i < N; i++)           // CPU writes directly
    data[i] = i;

kernel<<<grid, block>>>(data, N);     // GPU uses the same pointer
cudaDeviceSynchronize();              // wait before the CPU reads results

printf("%f\n", data[0]);              // CPU reads directly
cudaFree(data);
```

The `cudaDeviceSynchronize()` is required. Kernel launches are asynchronous, so without it the CPU could read results before the kernel has written them. On systems with limited support, touching managed memory while a kernel runs even causes a segmentation fault.

For a global variable, the `__managed__` qualifier gives the same behavior without an allocation call:

```cpp
__device__ __managed__ int counter = 0;   // visible to host code and kernels
```

### What the pointer holds

In `cudaMallocManaged(&data, size)`, `data` holds a **virtual address** that's valid on **both** the CPU and the GPU. Where the bytes physically live is decided separately, page by page, and can change over time.

Three separate things are involved:

```cpp
float *data;                          // 1. the pointer variable
cudaMallocManaged(&data, size);       // 2. the address it holds  3. the physical memory behind it
```

1. **The variable `data` itself** is an ordinary C++ variable in **CPU memory** (on the host stack here). It's just 8 bytes holding an address.
2. **The address stored in `data`** is a virtual address in the **unified virtual address space** shared by the CPU and the GPU. The same numeric value works in host code and in a kernel.
3. **The physical memory behind that address** is not fixed. Each page lives in CPU RAM **or** GPU memory at any given moment, and the driver moves pages when they're touched or prefetched. The address never changes.

On Pascal+ Linux, `cudaMallocManaged` usually only reserves the virtual range. Physical pages are created **on first touch**, wherever that touch happens:

```cpp
cudaMallocManaged(&data, size);  // virtual range reserved, no physical pages yet
data[0] = 1.0f;                  // CPU touches → page created in CPU RAM
kernel<<<...>>>(data);           // GPU touches → page migrates to GPU memory
printf("%f", data[0]);           // CPU touches → page migrates back to CPU RAM
```

`data` holds the same value at every line. Only the page tables change.

### Comparison with other allocators

| Allocation | Address valid on CPU? | Address valid on GPU? | Physical memory |
|---|---|---|---|
| `malloc` | Yes | No (yes only with HMM/ATS) | CPU RAM |
| `cudaMalloc` | No: dereferencing it on the CPU crashes | Yes | GPU memory, fixed |
| `cudaMallocHost` ([pinned](#pinned-memory)) | Yes | Yes, but each GPU access goes over PCIe (Peripheral Component Interconnect Express) | CPU RAM, fixed |
| **`cudaMallocManaged`** | **Yes** | **Yes** | **Moves between CPU and GPU** |

With `cudaMalloc`, the pointer really does point into GPU memory: it's a device address the CPU can't dereference. With `cudaMallocManaged`, it points to a location in a shared address space whose physical home moves around.

## On-demand faulting

**On-demand faulting** (demand paging) means data moves **only when something actually tries to use it**, and the [page fault](#page-fault) is the trigger. Nothing is copied ahead of time: a processor touches a page that isn't resident locally, the access faults, the UVM driver migrates the page, and the access is replayed. The data arrives gradually, piece by piece, in the order the kernel happens to touch it.

```cpp
cudaMallocManaged(&data, size);
init_on_cpu(data);                 // pages now live in CPU memory
kernel<<<grid, block>>>(data);     // each first touch: fault → migrate → replay
```

It's a **mechanism, not an API**. You never call it. On Pascal+ Linux it's simply how Unified Memory works whenever a processor touches managed memory (or `malloc` memory under HMM/ATS) that it doesn't hold. Plain `cudaMalloc` memory never faults and migrates: it always lives on the GPU.

**What it replaced.** Kepler/Maxwell GPUs couldn't fault, so the driver copied **all** managed data to the GPU at every kernel launch. Allocations had to fit in GPU memory, and the CPU couldn't touch managed data while a kernel ran. Pascal's GPU page faulting made on-demand migration possible: only touched pages move, which is what enables oversubscription.

### What happens on a fault

Suppose a kernel reads `data[i]` and the page holding it lives in CPU RAM. The access goes through these steps:

1. **The GPU faults.** The GPU's [TLB](#tlb-translation-lookaside-buffer) (Translation Lookaside Buffer) and page-table walk find no valid mapping for the address. The faulting **warp stalls**, while other warps on the SM (streaming multiprocessor) keep running.
2. **The fault is recorded.** The GPU writes an entry (address, access type, which unit faulted) into a hardware **fault buffer** and raises an interrupt to the CPU.
3. **The driver reads faults in batches.** The [UVM driver](#uvm-unified-virtual-memory-driver) (`nvidia-uvm.ko`) runs **on the CPU**, not the GPU. Thousands of threads tend to fault at once, so it drains the buffer in batches and removes duplicate faults on the same page.
4. **It decides how much to migrate.** It rarely moves just the faulting 4 KB. It works in larger blocks (typically 64 KB), and if nearby pages are also being faulted on, its prefetch heuristics grow the region up to 2 MB.
5. **It makes room if needed.** If GPU memory is full ([oversubscription](#unified-memory-as-a-virtual-memory-system)), it first **[evicts](#eviction)** other pages, usually the least recently used, back to CPU RAM.
6. **It unmaps the page on the CPU.** The CPU's page-table entry is removed so the two sides never both hold a writable copy. A later CPU access will fault in turn.
7. **It copies and maps the page on the GPU.** The GPU's **[copy engines](#dma-direct-memory-access-and-copy-engines)** move the data by DMA (direct memory access) over PCIe or NVLink. The driver then writes the new entry into the GPU's page table.
8. **The warp replays its access.** The driver tells the GPU to retry. The stalled warp's load now hits local GPU memory and the kernel continues.

The reverse direction works the same way. If the CPU touches a page that lives on the GPU, the **CPU's** MMU (memory management unit) faults, the operating system hands the fault to the UVM driver, and the driver migrates the page back.

Steps 2–7 are where the "tens of microseconds per fault batch" in the costs below comes from. A [prefetch](#prefetching) skips steps 1–3 and 8 entirely and does steps 4–7 in bulk, ahead of time.

### Strengths and costs

**Strengths:**
- **Automatic.** No copy code, and only data that's actually used gets moved.
- **Enables oversubscription.** The GPU holds only the working set; cold pages stay in, or are evicted to, CPU memory.
- **Handles unpredictable access**, such as graph traversal, where you can't know in advance which pages will be touched.

**Costs:**
- **Overhead per fault batch** (stalls, interrupt, driver work), roughly tens of microseconds.
- **Small, scattered transfers** that use PCIe less efficiently than one large copy.
- **The cost lands inside the kernel**, on the critical path, instead of overlapping with compute.
- **[Thrashing](#thrashing)** when the CPU and GPU take turns touching the same pages, or when the working set doesn't fit in GPU memory.

**Is it still useful today?** On x86 + PCIe it's essential: it's what makes managed memory, HMM, oversubscription and models like `nvc++ -stdpar` correct. On Grace Hopper / Grace Blackwell it matters much less, because the GPU can read CPU memory directly over coherent [NVLink-C2C](#cache-coherent-nvlink-c2c), and the driver can migrate hot pages based on hardware **[access counters](#access-counters)** (Volta+) instead of faults. On Windows, managed memory has no on-demand faulting at all.

## Prefetching

**Prefetching** means moving data to where it will be needed **before** it's needed. In Unified Memory it's done with `cudaMemPrefetchAsync`, an explicit API (alongside the [`cudaMemAdvise` hints](#memory-advice-hints)) that tells the driver: "migrate this range to that processor now." It's usually paired with `cudaStreamSynchronize`, which makes the CPU wait until the migration (and anything queued before it) has finished.

For the API details, see [`cudaMemPrefetchAsync`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) and [`cudaStreamSynchronize`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) in the CUDA Runtime API reference, and [CUDA Programming Guide §4.1 Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html) for how prefetching fits with faulting and advice.

### What happens to the memory

A prefetch decides where each page in the range **physically** lives. The virtual address in your pointer never changes ([see above](#what-the-pointer-holds)). For each page in the range:

| The page…                                     | Effect of prefetching it to the GPU                                                                                                                                                                                        |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| lives in CPU RAM                              | It's **copied** to GPU memory by the [copy engines](#dma-direct-memory-access-and-copy-engines), unmapped on the CPU, and mapped in the GPU's page table (steps 6–7 of [fault servicing](#what-happens-on-a-fault)). |
| has never been touched (no physical page yet) | A physical page is **allocated directly** in GPU memory and mapped. There is nothing to copy, so this is cheap.                                                                                                            |
| already lives on this GPU                     | Nothing moves.                                                                                                                                                                                                             |
| lives on another GPU                          | It's **migrated GPU to GPU**, over NVLink or PCIe peer-to-peer.                                                                                                                                                            |
| is marked `cudaMemAdviseSetReadMostly`        | A **read-only copy** is made on the GPU, and the existing copy stays where it is. A later write invalidates all copies except the writer's.                                                                                |

If GPU memory is full, the driver first **[evicts](#eviction)** pages of other managed allocations to CPU RAM, as in step 5 of fault servicing. Memory from `cudaMalloc` is never evicted. Prefetching more than fits pushes out managed data you may still need.

Prefetching to the CPU works the same way in the other direction, without the eviction step.

One practical caveat: "Async" means the call doesn't wait for the copy, but the driver may still do part of the page-table work in the calling CPU thread. So a large prefetch can take noticeable host time. Issue it early, ideally from a point where the CPU has nothing else urgent to do.

### Putting it together

```cpp
float *data;                                         // one pointer, used by both CPU and GPU
size_t size = N * sizeof(float);                     // bytes to allocate and prefetch
cudaMallocManaged(&data, size);                      // virtual range reserved, no physical pages yet
init_on_cpu(data, N);                                // first touch on the CPU: pages live in CPU RAM

int device;                                          // ID of the GPU to prefetch to
cudaGetDevice(&device);                              // the GPU this thread is currently using
cudaStream_t stream;                                 // queue that orders prefetches and the kernel
cudaStreamCreate(&stream);                           // a non-default stream, so other streams can overlap

cudaMemLocation gpu = {cudaMemLocationTypeDevice, device};  // destination: this GPU's memory
cudaMemLocation cpu = {cudaMemLocationTypeHost, 0};         // destination: host memory (id ignored)

cudaMemPrefetchAsync(data, size, gpu, 0, stream);   // 1. bulk-migrate to the GPU
kernel<<<grid, block, 0, stream>>>(data, N);         // 2. runs after 1; pages are local, so no faults
cudaMemPrefetchAsync(data, size, cpu, 0, stream);   // 3. runs after 2; move results back to the CPU
cudaStreamSynchronize(stream);                       // 4. CPU waits for 1–3

printf("%f\n", data[0]);                             // CPU reads locally, no fault
cudaStreamDestroy(stream);                           // release the stream
cudaFree(data);                                      // free the managed allocation, wherever its pages are
```

All three operations go into the **same stream**, so they run strictly in order without any extra synchronization in between. Only the CPU needs an explicit wait, at step 4. `cudaStreamSynchronize` waits for that one stream only, so other streams (for example, one prefetching the next batch) keep running. `cudaDeviceSynchronize` would wait for all of them.

### Compared with on-demand faulting

- **One large transfer instead of many small ones**, at close to full PCIe/NVLink bandwidth, like a `cudaMemcpy`.
- **No fault overhead.** By the time the kernel runs, the pages are resident and mapped on the GPU.
- **Asynchronous and stream-ordered.** The kernel after it in the same stream waits for the migration, and you can prefetch the *next* batch in another stream while the current kernel computes, hiding the transfer time.

The UVM driver also prefetches **automatically**: when servicing a fault, it may migrate a larger region (64 KB up to 2 MB) if the access looks sequential. That's still a guess that starts with a fault. An explicit prefetch tells the driver exactly what's needed and when.

**Is it still useful today?** Yes. On x86 + PCIe it's the main fix for the cost of faulting, so managed memory with prefetching gets close to explicit-copy performance. On Grace Hopper / Grace Blackwell it's still useful for **bandwidth** rather than correctness: GPU HBM (high-bandwidth memory) gives several TB/s versus ~450 GB/s per direction over NVLink-C2C, so moving hot data into GPU memory pays off.

| | On-demand faulting | Prefetching |
|---|---|---|
| What it is | Automatic mechanism (the default) | API you call (an optimization) |
| When data moves | When it's first touched | Before it's needed |
| Triggered by | A page fault | Your code (`cudaMemPrefetchAsync`) |
| Transfer pattern | Many small, scattered transfers (64 KB–2 MB blocks) | One large bulk transfer |
| Overlap with compute | Little: faulting warps stall until their pages arrive | Yes, when the compute runs in another stream |
| Needed for correctness? | Yes on x86 + PCIe: it catches every access that wasn't prefetched | No, only for performance |
| Best when | Access pattern is unknown or sparse | You know what the kernel will use |

In practice you combine them: prefetch the data you know you'll need, and let on-demand faulting handle whatever you didn't predict.

"Prefetching" inside kernels usually means something else: on-chip loads into shared memory or cache ahead of use (`cp.async`, Hopper's TMA (Tensor Memory Accelerator), L2 (level-2) cache prefetch). That moves data within the GPU, not pages between the CPU and GPU.

## Memory advice hints

A prefetch moves data **once, now**. **Advice**, set with `cudaMemAdvise`, attaches a standing **policy** to a range of managed memory: how the driver should treat those pages on every later access, fault and migration. Advice is only a hint. It never affects correctness, and the driver can still override it, for example by evicting pages when GPU memory is full.

For the API details, including the `Set…` / `Unset…` value for each hint, see [`cudaMemAdvise`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) in the CUDA Runtime API reference.

Unlike prefetching, there's **no stream argument**. Advice isn't an operation waiting in a queue. It's a property of the range, so it takes effect as soon as the call returns and lasts until you `Unset` it or free the memory. Calling it doesn't move any data either. It only changes what the driver does the next time the pages are touched, faulted on or prefetched.

### The three hints

#### `cudaMemAdviseSetReadMostly`: read duplication

Normally each page has exactly one physical home, so if the CPU and GPU both read it, the page migrates back and forth. With `ReadMostly`, **each processor that reads the page gets its own read-only copy**. Both sides then read locally at full speed, and nothing migrates.

The catch is writes. When any processor **writes** to the page, every copy except the writer's is invalidated: the driver unmaps the page everywhere else, which is expensive. Use this hint only for data that's written rarely, or not at all after initialization.

- **Good for:** lookup tables, constants, model weights, and input data read by the CPU and GPU or by several GPUs.
- Prefetching a `ReadMostly` range to the GPU creates the GPU's copy up front (see the table in [What happens to the memory](#what-happens-to-the-memory)).

#### `cudaMemAdviseSetPreferredLocation`: a home for the pages

This tells the driver where the pages **should** live. It resists moving them away from there. When another processor faults on them, the driver prefers to **map** the page into that processor's page table and let it access the data remotely over the link, instead of migrating the page.

Remote mapping only works if a hardware path exists:

- A **GPU** can access **CPU memory** over PCIe or NVLink, so a GPU fault on CPU-preferred pages is usually handled by mapping them.
- On [x86 + PCIe](#x86--pcie-machines), the **CPU** can't access **GPU memory**, so a CPU fault on GPU-preferred pages still migrates them.

The hint doesn't move anything by itself. Pages that already live somewhere else stay there until something faults on them or prefetches them. An explicit `cudaMemPrefetchAsync` always wins over the preferred location.

- **Good for:** stopping thrashing. Pin data the GPU uses heavily to the GPU, so occasional CPU touches don't pull it all back. Or set a large dataset that the GPU reads sparsely to the CPU, so it isn't migrated page by page.

#### `cudaMemAdviseSetAccessedBy`: keep a mapping

This tells the driver that the given processor will access the range, so it should **always keep the range mapped in that processor's page table**, wherever the pages physically are. That processor's accesses then **never fault**: they go straight to local memory, or over the link if the page lives elsewhere. When a page migrates, the driver updates the mapping instead of removing it.

It doesn't move data or change where data lives. You can set it for several processors on the same range.

- **Good for:** a GPU that occasionally reads data living in CPU memory (combine with a preferred location on the CPU), and multiple GPUs reading each other's data over NVLink.
- The trade-off is that every remote access pays link latency and bandwidth. If the GPU reads the same data heavily, migrating it (by prefetching or faulting) is faster.

If `ReadMostly` and `PreferredLocation` are both set on a range, read duplication takes priority.

| Hint | Moves data by itself? | What changes | Best for |
|---|---|---|---|
| `SetReadMostly` | No | Reads create local read-only copies; a write invalidates the other copies | Data that's read a lot and written rarely |
| `SetPreferredLocation` | No | Pages tend to stay home; other processors get remote mappings when possible | Avoiding thrashing; data with a clear owner |
| `SetAccessedBy` | No | That processor stays mapped, so it never faults on the range | Occasional remote access without migration |

### Putting the hints together

```cpp
int device;
cudaGetDevice(&device);
cudaMemLocation gpu = {cudaMemLocationTypeDevice, device};
cudaMemLocation cpu = {cudaMemLocationTypeHost, 0};

// Lookup table: read by both sides, never written after init → duplicate it
cudaMemAdvise(table, tableBytes, cudaMemAdviseSetReadMostly, gpu);        // location ignored

// Working array: the GPU owns it; the CPU only peeks at it → keep it on the GPU
cudaMemAdvise(work, workBytes, cudaMemAdviseSetPreferredLocation, gpu);

// Huge input, read once and sparsely by the GPU → leave it in CPU RAM, map it on the GPU
cudaMemAdvise(input, inputBytes, cudaMemAdviseSetPreferredLocation, cpu);
cudaMemAdvise(input, inputBytes, cudaMemAdviseSetAccessedBy, gpu);

// Advice took effect immediately. Only the operations below are stream-ordered.
cudaMemPrefetchAsync(table, tableBytes, gpu, 0, stream);   // creates the GPU's read-only copy
cudaMemPrefetchAsync(work, workBytes, gpu, 0, stream);     // moves work to its home now
kernel<<<grid, block, 0, stream>>>(table, work, input);    // reads input remotely, with no faults
cudaStreamSynchronize(stream);
```

To check which advice is in effect on a range, use `cudaMemRangeGetAttribute` (for example with `cudaMemRangeAttributeReadMostly` or `cudaMemRangeAttributePreferredLocation`).

**Is it still useful today?** On x86 + PCIe, yes: `PreferredLocation` and `ReadMostly` are the main tools against thrashing, and `AccessedBy` gives zero-copy-style access without faults. On Grace Hopper / Grace Blackwell, the GPU can already read CPU memory through [ATS](#ats-address-translation-services) without faulting, and access counters move hot pages automatically. That makes `AccessedBy` largely unnecessary there, while `PreferredLocation` and `ReadMostly` still help keep hot data in fast GPU memory.

## System-wide atomics

Pascal+ on Linux lets the CPU and a running kernel touch the same managed memory **at the same time**. When both sides do a read-modify-write on the same word, each update must be atomic with respect to **both** processors. Otherwise updates get lost. That's what **system-scope atomics** guarantee.

For the API details, see [Atomic Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions) in the CUDA C++ Programming Guide, and [CUDA Programming Guide §4.1 Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html) for which systems support concurrent access.

### Atomic scope

Every CUDA atomic has a **scope**: the set of threads it's guaranteed to be atomic against. A wider scope costs more, so use the narrowest one that's correct.

| Function | Atomic with respect to |
|---|---|
| `atomicAdd_block` | Threads in the same thread block |
| `atomicAdd` (default) | All threads on **the same GPU** |
| `atomicAdd_system` | All threads on **every GPU and the CPU** |

A plain `atomicAdd` is only atomic among threads on one GPU. If the CPU updates the same word at the same moment, one of the two updates can be lost. The same `_block` / `_system` suffixes exist for the other atomic functions (`atomicCAS_system`, `atomicExch_system`, …).

### Example: CPU and GPU incrementing one counter

```cpp
__global__ void mykernel(int *addr) {
    atomicAdd_system(addr, 10);             // GPU side: atomic across the whole system
}

void foo() {
    int *addr;
    cudaMallocManaged(&addr, sizeof(int));
    *addr = 0;

    mykernel<<<grid, block>>>(addr);        // launch returns immediately
    __sync_fetch_and_add(addr, 10);         // CPU atomic (GCC builtin), runs while the kernel runs
    cudaDeviceSynchronize();

    // *addr == 10 * (number of GPU threads) + 10: no update lost
    cudaFree(addr);
}
```

The key detail is that the kernel launch is **asynchronous**, so the CPU's atomic really does overlap with the GPU's. On Kepler/Maxwell, or on Windows today, this code can't work. The CPU isn't allowed to touch managed memory while a kernel runs (it segfaults), and system-scope atomics don't exist before Pascal. The `concurrentManagedAccess` device attribute tells you whether concurrent access is supported.

### How it's implemented: NVLink vs PCIe

- **NVLink: native hardware atomics.** The NVLink protocol carries atomic operations, so one processor can perform an atomic directly on memory that lives on the other side, with no migration. Examples are POWER9 + V100 (CPU–GPU NVLink) and, today, [Grace Hopper / Grace Blackwell](#grace-hopper--grace-blackwell) over coherent [NVLink-C2C](#cache-coherent-nvlink-c2c).
- **PCIe: software-assisted.** On [x86 + PCIe](#x86--pcie-machines), the GPU generally can't do an atomic on CPU memory that is coherent with the CPU's own atomics. For managed memory, the UVM driver gets correctness through the [fault machinery](#on-demand-faulting) instead: a page has only one writable home at a time, so the processor doing the atomic faults, the page is unmapped on the other side and migrated, and the atomic then runs on **local** memory.

The PCIe path is correct but **slow under contention**. Each change of owner costs a fault plus a migration, roughly tens of microseconds, and a hot counter used by both sides [ping-pongs](#thrashing) between CPU and GPU. PCIe does define AtomicOps (FetchAdd, Swap, CAS), but platform support is uneven. The `hostNativeAtomicSupported` device attribute (`cudaDevAttrHostNativeAtomicSupported`) reports whether the GPU can do native atomics on host memory over the link.

### Atomicity is not ordering

An atomic only guarantees that **one word** is updated without loss. If the GPU writes a buffer and then sets a flag for the CPU, the CPU can still see the flag before the data unless the GPU puts a system-scope fence (`__threadfence_system()`) between the two writes. The same applies in the other direction on the CPU side.

**Is it still useful today?** Yes, for **occasional** CPU–GPU coordination: flags, work queues, progress counters, producer–consumer handoffs. On x86 + PCIe, avoid a counter that both sides update heavily; accumulate on the GPU with device-scope atomics or a reduction, and let the CPU read the result after synchronizing. On Grace Hopper / Grace Blackwell, system atomics are handled by coherent hardware and are cheap enough for fine-grained CPU–GPU cooperation.

## Where Unified Memory is a good fit

- **Prototyping and porting CPU code.** You can get code running on the GPU without restructuring every data movement first.
- **Complex, pointer-heavy data structures** such as linked lists, trees and graphs, where deep-copying to the device is painful.
- **Datasets larger than GPU memory.** Oversubscription (Pascal+, Linux) lets you run instead of failing. RAPIDS (cuDF, and RMM, the RAPIDS Memory Manager), for example, offers a managed-memory resource for this.
- **Higher-level models built on it.** `nvc++ -stdpar` (the parallel algorithms of standard ISO C++ running on the GPU; ISO is the International Organization for Standardization) and OpenACC's managed mode rely on managed memory or HMM so plain C++ data just works.
- **Grace Hopper / Grace Blackwell systems**, where coherent hardware ([NVLink-C2C](#cache-coherent-nvlink-c2c) + [ATS](#ats-address-translation-services)) makes the convenience nearly free.

## Where explicit memory is still preferred

- **Performance-critical production code** on [x86 + PCIe machines](#x86--pcie-machines) (see [why](#why-explicit-memory-is-preferred-on-x86--pcie) below). Deep learning frameworks (PyTorch, JAX), NCCL (NVIDIA Collective Communications Library) and most hand-tuned HPC (high-performance computing) kernels use explicit `cudaMalloc` / `cudaMallocAsync` and async copies overlapped with compute. That gives predictable performance with no surprise page faults.
- **Windows.** UM still uses the pre-Pascal behavior there: no oversubscription and no concurrent CPU/GPU access.
- **Data that moves back and forth a lot.** Fault-driven migration costs tens of microseconds per batch, and thrashing (pages ping-ponging between CPU and GPU) can be far slower than a planned copy.

A common middle ground is to keep managed memory but add [hints](#memory-advice-hints) and [prefetches](#prefetching) where performance matters:

```cpp
cudaMallocManaged(&data, size);
cudaMemLocation gpu = {cudaMemLocationTypeDevice, device};
cudaMemAdvise(data, size, cudaMemAdviseSetPreferredLocation, gpu);
cudaMemPrefetchAsync(data, size, gpu, 0, stream);   // migrate in bulk, before the kernel
kernel<<<grid, block, 0, stream>>>(data);
```

### Why explicit memory is preferred on x86 + PCIe

Each reason comes from a limit of PCIe:

1. **The link is slow compared with GPU memory.** PCIe Gen4/Gen5 x16 gives ~32–64 GB/s, while HBM on the GPU gives 2–8 TB/s, about 50–100× faster. Every byte that crosses PCIe is expensive, so you want to control exactly when and how much crosses.
2. **There's no hardware coherence.** Over PCIe, the CPU and GPU can't cheaply share live data. Unified Memory keeps them consistent in **software**: page faults, the UVM driver running on the CPU, unmapping, and DMA migration. Each fault batch costs roughly **tens of microseconds**, during which the faulting warps stall.
3. **Fault-driven migration moves data in small, unpredictable pieces.** On-demand faults bring in 4 KB–2 MB chunks as the kernel happens to touch them. That uses PCIe far less efficiently than one large planned `cudaMemcpyAsync`, which runs at close to full link bandwidth.
4. **Explicit copies can overlap with compute.** With `cudaMallocAsync` plus async copies on separate streams, you can transfer the next batch while the current one computes, which hides PCIe time almost entirely. Faults happen *during* the kernel, so their cost lands on the critical path.
5. **Explicit copies are predictable.** Production code (PyTorch, NCCL, HPC codes) needs steady, repeatable performance. Fault behavior depends on access patterns, driver heuristics and memory pressure, which makes it hard to reason about and tune.

On Grace Hopper these costs mostly disappear: the link is about 7× faster, coherence is in hardware, and ATS removes the need for page faults to keep the two sides consistent. That's why Unified Memory is close to the natural default there, while on x86 + PCIe it's mainly a convenience you pay for unless you add prefetching and hints.

## Appendix: Virtual memory terms

### Page

A **page** is the fixed-size block in which memory is tracked, mapped and moved. The system never manages memory byte by byte, only page by page.

- **CPU pages:** usually 4 KB.
- **GPU pages:** typically 64 KB or 2 MB.
- **Unified Memory migration:** usually moves chunks of 4 KB to 2 MB.

### Page table

Programs use **virtual addresses** (the pointer values you see, like `data[i]`). A **page table** is the map, kept for each processor, from every **virtual page** to a **physical page**: a real location in CPU RAM or GPU memory.

```
virtual page        →  where it physically is right now
data[0..16K]        →  GPU memory, frame 0x1A
data[16K..32K]      →  CPU RAM, frame 0x7F3   (not mapped on GPU)
data[32K..48K]      →  GPU memory, frame 0x1B
```

- **Who uses it.** The processor's **MMU** (memory management unit) consults the page table on every memory access to translate the virtual address into a physical one.
- **Why that's fast.** Recently used translations are cached in the [TLB](#tlb-translation-lookaside-buffer), so most accesses never walk the full table.
- **What an entry holds.** Each entry records where the page physically is and whether it's **valid** (mapped) on this processor, plus permissions such as read-only. An access to a page with no valid entry causes a [page fault](#page-fault).
- **In Unified Memory.** The CPU and the GPU each keep their own page table, and the UVM driver keeps them consistent: when a page migrates, it is unmapped in one table and mapped in the other. With [ATS](#ats-address-translation-services), the GPU uses the CPU's page table directly. With HMM, the Linux kernel mirrors the CPU's page table into the GPU's.

### TLB (Translation Lookaside Buffer)

A **TLB** is a small, very fast **cache of recent address translations** (virtual page → physical page), built into the MMU. The page table has several levels (typically four on x86-64), so walking it to translate one address costs several extra memory reads. To avoid that on every access, the MMU checks the TLB first:

- **TLB hit:** the translation is found immediately, and the access goes ahead. This is what happens almost all the time.
- **TLB miss:** the hardware **walks the page table**, finds the translation and caches it in the TLB. This is slower, but still handled entirely by hardware.
- **Page fault:** the walk finds **no valid entry**. The hardware can't fix that, so software has to step in (see [Page fault](#page-fault)).

So a TLB miss is **not** a page fault, only a slower lookup.

GPUs have a hierarchy of TLBs: each SM has a small L1 TLB, backed by larger L2 TLBs shared across the chip. Three things follow for Unified Memory:

- **Large pages stretch the TLB.** One entry covers one page, so a 2 MB page covers 512× more memory per entry than a 4 KB page. This is one reason GPU pages are 64 KB or 2 MB.
- **Scattered access hurts** even when everything is resident. Random access across a huge array (a graph, a hash table) touches many pages and keeps missing in the TLB.
- **Migration has to flush TLBs.** When the UVM driver unmaps a page ([step 6](#what-happens-on-a-fault)), updating the page table isn't enough. Every TLB that might still hold the old translation must be invalidated (a **TLB shootdown**), or a processor could keep using a stale mapping. This is part of why migration is expensive.

### Paging

**Paging** is the system of managing memory in page units: deciding where each page lives, keeping the page tables up to date, and moving pages between locations as needed. **Demand paging** means a page is brought in only when it's first touched, not in advance.

For managed memory, paging is what lets one pointer work on both CPU and GPU. The **pointer never changes**. Only the page table entries change when a page moves, and the hardware translates `data[i]` to wherever that page currently sits.

### Page fault

On every memory access, the processor's **MMU** (memory management unit) looks up the page table to translate the address. A **page fault** happens when that lookup fails because **this processor has no valid mapping for the page**. In Unified Memory that usually means the page currently lives on the *other* processor.

The hardware can't complete the access, so:

1. The access **stops** (on a GPU, the faulting warp stalls; other warps keep running).
2. The fault is **reported** to software (the UVM driver, running on the CPU).
3. The driver **migrates** the page over PCIe or NVLink and **updates the page table**.
4. The access is **replayed** and now succeeds.

A fault here isn't a bug or a crash. It's a normal signal meaning "this data isn't here yet, go get it." The program never sees it and only feels the delay, often tens of microseconds per batch of faults. GPU page faulting was introduced with Pascal; earlier GPUs couldn't fault, which is why they had no demand paging or oversubscription.


### Eviction

When GPU memory is full and the driver needs room, for a faulting page or a prefetch, it **evicts** pages: copies them back to CPU RAM and unmaps them on the GPU, usually least recently used first. Eviction is what makes **oversubscription** possible, because GPU memory then behaves like a cache in front of CPU RAM.

Only managed memory (and HMM memory) can be evicted. `cudaMalloc` memory is never evicted, which is why a `cudaMalloc` that doesn't fit simply fails.

### Thrashing

**Thrashing** is when pages move back and forth so often that the system spends more time migrating than computing. In Unified Memory it usually has one of two causes:

- **Ping-pong.** The CPU and the GPU take turns touching the same pages, so every turn faults and migrates them again.
- **A working set larger than GPU memory.** Under oversubscription, pages are evicted just before they're needed again.

The fixes are the [advice hints](#memory-advice-hints) (`PreferredLocation` or `AccessedBy` to map instead of migrate, `ReadMostly` for shared read-only data), or restructuring the work so each phase's working set fits in GPU memory.

### Pinned memory

**Pinned** (page-locked) memory is CPU memory that the OS promises not to swap out or move, so its physical address stays fixed. Ordinary `malloc` memory is **pageable**: the OS may move it or write it to disk at any time.

This matters for [DMA](#dma-direct-memory-access-and-copy-engines). A copy engine works with physical addresses, so it can only safely transfer memory that won't move during the copy. That leads to two cases:

- **A `cudaMemcpy` from pageable memory** takes two hops. The driver first copies the data into an internal pinned staging buffer, then DMAs it from there.
- **Memory from `cudaMallocHost`** is pinned from the start, so copies go directly. They're faster and can be truly asynchronous. The GPU can also read and write it directly over PCIe ("zero-copy"), as in the [allocator table](#comparison-with-other-allocators).

## Appendix: Hardware terms

### DMA (Direct Memory Access) and copy engines

**DMA** means a device moves data to or from memory **by itself**, without a CPU core executing a load and a store for every byte. Software only describes the transfer (source, destination, size), the DMA hardware carries it out, and it signals when it's done.

On NVIDIA GPUs the DMA hardware is the **copy engines** (also called async engines): dedicated units, separate from the SMs, that move data over PCIe or NVLink. Because they're separate, copies can run **while kernels compute**. The `asyncEngineCount` device property says how many copies can overlap with kernel execution (2 means one in each direction at once).

The copy engines do the transfers for `cudaMemcpy` / `cudaMemcpyAsync`, for `cudaMemPrefetchAsync`, and for fault-driven migration and eviction in Unified Memory ([step 7](#what-happens-on-a-fault)). DMA needs fixed physical addresses, which is why [pinned memory](#pinned-memory) matters for explicit copies.

### NUMA (Non-Uniform Memory Access)

In a **NUMA** system, memory is split into **nodes**, each attached to a particular processor. Accessing the local node is faster than accessing a remote one. Two common examples:

- **Multi-socket x86 servers.** Each CPU socket has its own RAM, and reaching the other socket's RAM crosses the link between sockets. A GPU in a PCIe slot wired to socket 0 is "closer" to socket 0's memory.
- **Grace Hopper / Grace Blackwell.** Linux sees the CPU memory (LPDDR5X, low-power DDR, i.e. double data rate, memory) and the GPU memory (HBM) as separate NUMA nodes of one system.

For Unified Memory this matters when data moves to "the CPU": which node it lands on affects bandwidth. That's why CUDA 13's `cudaMemLocation` can name a specific host NUMA node (`cudaMemLocationTypeHostNuma`) or the calling thread's node (`cudaMemLocationTypeHostNumaCurrent`), not only "the host".

### Access counters

Volta and later GPUs have hardware **access counters** that count how often the GPU touches memory it reaches through a **remote mapping**, i.e. memory that physically lives elsewhere and is read without faulting. When a region's count crosses a threshold, the GPU notifies the UVM driver, which can then migrate those hot pages into GPU memory.

The difference from on-demand faulting is what triggers migration: **how much** memory is used rather than the **first touch**. Cold or rarely used data stays where it is and is accessed remotely, and only hot data moves. It's used mainly on systems where the GPU can access CPU memory directly, such as Grace Hopper with ATS.

### Cache-coherent NVLink-C2C

**NVLink-C2C** ("chip-to-chip") is NVIDIA's link that joins the Grace CPU and the Hopper or Blackwell GPU in one package (GH200, GB200). It carries about **900 GB/s total (~450 GB/s each way)**. That's roughly 7× PCIe Gen5 x16.

**Cache-coherent** means the hardware keeps CPU caches and GPU caches consistent automatically. If the GPU writes to an address the CPU has cached, the CPU's stale copy is invalidated or updated by the hardware, just as it would be between two cores of the same CPU. No software has to step in to make the two sides agree.

As a result, the GPU can read and write CPU memory directly, at high bandwidth, with correct atomics. It doesn't need to migrate pages first or take page faults to stay consistent.

### ATS (Address Translation Services)

**ATS** lets the GPU use the **CPU's own page tables** to translate addresses, instead of only its own separate GPU page tables.

Normally the CPU and GPU each have their own page tables, and the CUDA driver keeps them in sync. That's why ordinary `malloc` memory used to be invisible to the GPU: it existed only in the CPU's page table.

With ATS, the GPU sends a translation request to the CPU's memory management unit (via the IOMMU, the input–output memory management unit, which Arm systems such as Grace call the SMMU, or System MMU). Any valid CPU pointer then works on the GPU automatically, including `malloc`, `new`, stack variables and memory-mapped files. Combined with NVLink-C2C coherence, CPU and GPU truly share one address space and one memory system. This is why plain C++ data "just works" in kernels on Grace Hopper.

[HMM](#hmm-heterogeneous-memory-management) is the software approach to the same goal on ordinary Linux machines.

### x86 + PCIe machines

This is the standard GPU server or PC:

- **x86**: an Intel Xeon/Core or AMD EPYC/Ryzen CPU.
- **PCIe**: the GPU is a card plugged into a PCI Express slot, which is its only path to the CPU and system RAM.

Most workstations, gaming PCs, cloud GPU instances and DGX-style servers built on x86 CPUs look like this. (DGX boxes have NVLink between GPUs, but the CPU–GPU connection is still PCIe.)

### Grace Hopper / Grace Blackwell

These are NVIDIA **superchips**: a CPU and one or more GPUs in a single package.

- **Grace** is the **CPU**: NVIDIA's Arm-based processor (72 Neoverse V2 cores).
- **Hopper** (H100/H200) or **Blackwell** (B200) is the **GPU**. GH200 pairs one Grace with one Hopper. GB200 pairs one Grace with two Blackwells.
- The CPU and GPU are joined by [NVLink-C2C](#cache-coherent-nvlink-c2c) instead of PCIe, and the GPU translates addresses through [ATS](#ats-address-translation-services).

Each side keeps its own physical memory, so there are two pools:

| Memory | Attached to | Type | Rough capacity | Rough bandwidth |
|---|---|---|---|---|
| CPU memory | Grace (CPU) | **LPDDR5X** (low-power DDR, soldered on the package) | up to ~480 GB | ~500 GB/s to the CPU, ~450 GB/s each way to the GPU over C2C |
| GPU memory | Hopper / Blackwell (GPU) | **HBM** (HBM3 / HBM3e) | ~96–192 GB per GPU | ~4–8 TB/s |

LPDDR5X is the CPU's main system memory, the counterpart of the DDR5 DIMMs on an x86 server. Linux exposes the two pools as separate [NUMA](#numa-non-uniform-memory-access) nodes.

For Unified Memory, the result is a **two-tier memory system** in one coherent address space. The GPU can read LPDDR5X directly, so going beyond HBM capacity is cheap and doesn't depend on fault-driven migration. However, HBM is still about 10× faster for the GPU, so the hot working set should live there.

## Appendix: Driver and software terms

### UVM (Unified Virtual Memory) driver

The **UVM driver** is the part of NVIDIA's Linux driver that implements Unified Memory. It's a separate kernel module, `nvidia-uvm.ko`, loaded alongside the main `nvidia.ko`. "Unified Virtual Memory" is the driver's internal name. The documentation calls the feature Unified Memory.

It runs **on the CPU**, inside the Linux kernel, and handles:

- **Page faults** on managed memory from both the GPU and the CPU: draining the fault buffer, batching, and replay (see [What happens on a fault](#what-happens-on-a-fault)).
- **Migration and [eviction](#eviction)**, using the GPU's copy engines.
- **`cudaMemPrefetchAsync` and `cudaMemAdvise`.**
- **Page-table consistency**: keeping the CPU and GPU page tables in step, including HMM mirroring and access-counter notifications.

Because it's software running on the CPU, every fault it services costs interrupt latency and CPU time. That's the root of the "tens of microseconds per fault batch". Its source is public as part of NVIDIA's open GPU kernel modules.

### UVA (Unified Virtual Addressing)

**UVA** (CUDA 4.0+, 64-bit) puts host memory and the memory of every GPU into **one virtual address space**, so no two allocations share an address. The runtime can therefore tell from a pointer value alone where it points. For example, `cudaMemcpy` with `cudaMemcpyDefault` works out the copy direction by itself, and pinned host memory has the same pointer on the host and the device.

UVA is only about **addresses**. It doesn't move data, and a `cudaMalloc` pointer still can't be dereferenced on the CPU. Unified Memory builds on it: managed pointers live in this same address space, and the driver adds migration on top. That's why pre-Pascal GPUs and Windows have UVA but no demand paging.

### HMM (Heterogeneous Memory Management)

**HMM** is a Linux kernel feature that lets device drivers **mirror a process's CPU page tables into a device's page tables**. NVIDIA uses it (CUDA 12.2+, with a recent kernel and NVIDIA's open GPU kernel modules) so that ordinary system memory (`malloc`, `new`, stack variables, memory-mapped files) can be used directly in kernels on regular [x86 + PCIe machines](#x86--pcie-machines).

It's the software counterpart of [ATS](#ats-address-translation-services). The result is the same, since any CPU pointer works on the GPU, but it's achieved with page faults and migration through the UVM driver rather than direct hardware translation. The costs of [on-demand faulting](#on-demand-faulting) therefore still apply.

## References

1. NVIDIA / OLCF (Oak Ridge Leadership Computing Facility), *CUDA Training Series*, Session 6: Managed Memory. Lecture videos: [YouTube playlist](https://youtube.com/playlist?list=PL6RdenZrxrw-zNX7uuGppWETdxt_JxdMj). Slides and recordings: [OLCF CUDA Training Series page](https://www.olcf.ornl.gov/cuda-training-series/).
2. NVIDIA, *CUDA Programming Guide*, [§2.6 Unified and System Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html). Definitions of unified and managed memory, and system-allocated memory under HMM/ATS.
3. NVIDIA, *CUDA Programming Guide*, [§4.1 Unified Memory](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html). Full vs limited support (`concurrentManagedAccess`, Windows, pre-Pascal), page migration, and performance hints (`cudaMemAdvise`, `cudaMemPrefetchAsync`).
4. NVIDIA Developer Blog, [*NVIDIA Grace Hopper Superchip Architecture In-Depth*](https://developer.nvidia.com/blog/nvidia-grace-hopper-superchip-architecture-in-depth/). NVLink-C2C bandwidth (900 GB/s, 7× PCIe Gen5 x16), hardware coherence, and ATS.
5. NVIDIA Developer Blog, [*Simplifying GPU Application Development with Heterogeneous Memory Management*](https://developer.nvidia.com/blog/simplifying-gpu-application-development-with-heterogeneous-memory-management/). HMM on PCIe-connected GPUs (CUDA 12.2+).
6. NVIDIA, *CUDA Runtime API*, [Memory Management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html). `cudaMallocManaged`, `cudaMemPrefetchAsync` and `cudaMemAdvise`.
7. NVIDIA, *CUDA C++ Programming Guide*, [Atomic Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#atomic-functions). Atomic scopes (`_block`, default, `_system`).
