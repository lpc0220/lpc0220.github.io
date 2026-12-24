---
layout: post
title: "Start a Cluster with a Relaxed Rendezvous, Then Push Data with st.async"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How the CTAs of a cluster publish their barriers without a GPU-scope memory barrier, and how one CTA writes into another's SMEM with st.async so the receiver waits on its own barrier."
series: "Effective GPU Kernel Programming · Item 81"
---

*Effective GPU Kernel Programming · Item 81*

## Start-up: initialize, fence, rendezvous

The CTAs of a cluster can write each other's SMEM and arrive on each other's mbarriers. Before any CTA touches a peer's barrier, that barrier must be initialized and the initialization visible. The sequence:

1. One thread initializes the CTA's barriers with `mbarrier.init`.
2. The same thread executes `fence.mbarrier_init.release.cluster`: a release at cluster scope that covers only that thread's barrier inits.
3. `__syncthreads()` orders the CTA's own threads.
4. Every thread executes `barrier.cluster.arrive.relaxed`, then `barrier.cluster.wait`, which is an acquire by default.

Without `.relaxed`, the arrive is a release: it orders all earlier memory accesses of the thread at cluster scope. On GB200, the compiler implemented that release with a GPU-scope memory barrier (`MEMBAR.ALL.GPU` in SASS) before the arrive. The fence has already released the barrier inits, so the stronger arrive orders nothing the peers need; the PTX ISA lists this exact sequence among its fence examples. The relaxed arrive publishes nothing else: if peers will read other data written before the rendezvous, keep the release arrive, or fence that data.

Place the rendezvous at kernel start. In one decode kernel, moving it to just before the first cross-CTA store measured neutral to slightly slower, likely because CTAs that finished early then waited for slow ones before they could send.

## Push instead of pull

To pull, the merging CTA reads its peers' SMEM with `ld.shared::cluster`. It needs a cluster barrier to learn that the data is ready, it waits out each remote load itself, and the peers must not exit until it has read everything. To push, each sender writes into the receiver's SMEM:

- **`mapa`** turns a shared address of this CTA into the address of the same variable in CTA rank r. Map both the destination slot and the receiver's barrier; `st.async` requires both in the same CTA.
- **`st.async.shared::cluster.mbarrier::complete_tx::bytes`** stores 4, 8 or 16 bytes and does not wait. When the bytes land, the hardware performs a complete-tx on that barrier with the number of bytes stored. There is no 2-byte form; pack BF16 values in pairs.
- **The receiver arms its own barrier** once with `mbarrier.arrive.expect_tx`: one arrival plus the total bytes that will arrive. Then it waits with an ordinary local `mbarrier.try_wait`, as for a TMA load.

The receiver polls no flag and issues no fence: once a barrier phase completes, the ISA lets every thread waiting on it read the results of the asynchronous operations it tracked. Bytes may land before the arm, because the transaction count may go negative and the phase cannot complete before the receiver's own arrival. The expected count must be exact: too high hangs, too low completes the phase early. A cluster launch control request with `.multicast::cluster::all` delivers its response the same way ([Item 40][clc]). In the example below, every CTA of a four-CTA cluster pushes its (row max, row sum) pair into CTA 0:

```cuda
constexpr int CLUSTER = 4;
__device__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Every CTA of a 4-CTA cluster pushes its (max, sum) pair into slot [rank] of CTA 0.
__global__ void __cluster_dims__(CLUSTER, 1, 1) merge_partials(const float2* part, float* out) {
  __shared__ uint64_t full;
  __shared__ float2 mailbox[CLUSTER];
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const uint32_t bar = smem_u32(&full);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");  // releases the init, nothing else
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // no second release
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");            // acquire by default
  if (threadIdx.x != 0) return;
  if (rank == 0)  // one arrival plus the bytes of all pushes
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(CLUSTER * 8) : "memory");
  uint32_t slot, remote_bar;  // the same SMEM offsets, in CTA 0
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(slot) : "r"(smem_u32(&mailbox[rank])));
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote_bar) : "r"(bar));
  const float2 v = part[blockIdx.x];
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], { %1, %2 }, [%3];"
               :: "r"(slot), "f"(v.x), "f"(v.y), "r"(remote_bar) : "memory");
  if (rank != 0) return;
  uint32_t done = 0;
  while (!done)  // a local wait, as for a TMA load
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                 : "=r"(done) : "r"(bar) : "memory");
  float m = mailbox[0].x, l = 0.f;
  for (int r = 1; r < CLUSTER; ++r) m = fmaxf(m, mailbox[r].x);
  for (int r = 0; r < CLUSTER; ++r) l += exp2f(mailbox[r].x - m) * mailbox[r].y;
  out[blockIdx.x / CLUSTER] = m + log2f(l);
}
```

## Evidence

All results are BF16 decode attention on GB200: one query token, 64 query heads, 8 KV heads, head dimension 128, with each head's KV sequence split over the CTAs of a cluster. Inputs are deterministic pseudo-random values in [−1, 1).

**Relaxed rendezvous,** batch 1, clusters of 8 CTAs, the same K and V in every launch (L2-resident below S_kv 16,384). Each value is the mean of 200 launches replayed in one CUDA graph; the number of repeats was not recorded. Only the arrive changed, and the SASS lost its one GPU-scope memory barrier. The saving stays flat over a 32× range of S_kv, the mark of a start-up cost:

| S_kv | Release arrive (µs) | Relaxed arrive (µs) | Saved |
| --- | --- | --- | --- |
| 1,024 | 3.33 | 3.17 | 0.16 µs (4.8%) |
| 2,048 | 3.84 | 3.67 | 0.17 µs (4.4%) |
| 4,096 | 4.76 | 4.59 | 0.17 µs (3.6%) |
| 8,192 | 6.57 | 6.38 | 0.19 µs (2.9%) |
| 16,384 | 10.22 | 10.02 | 0.20 µs (2.0%) |
| 32,768 | 22.40 | 22.22 | 0.18 µs (0.8%) |

**Push against pull,** batch 1, 2 and 4, clusters of 4 or 8 CTAs, interleaved A/B, identical tile loop. In the pull version, CTA 0 read every peer's partial results with `ld.shared::cluster` and merged all 8 query heads alone, between two cluster barriers. In the push version, every CTA pushed its partials with `st.async` to the CTA owning each query head, and each CTA merged its own heads. The gain therefore combines the push and the parallel merge. Each launch was timed in its own CUDA graph, where an empty kernel with 64 CTAs in clusters of 8 took 4.09 µs, so the percentages understate the change in the kernel itself. At batch 1, S_kv 1,024, the time went from 10.27 to 8.22 µs. The losses at long S_kv repeated; run-to-run spread there was about ±0.15 µs. Positive = push faster:

| Batch | S_kv 1,024 | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | +20.0% | +3.9% | +9.9% | +0.2% | −0.1% | −0.9% |
| 2 | +4.9% | +11.1% | +0.8% | +0.3% | +0.2% | −1.8% |
| 4 | +3.9% | +13.1% | +0.1% | +1.0% | +0.1% | −0.2% |

**The mailbox race.** The pull version reused the mailbox as scratch inside the tile loop, because it stayed unused until after the loop. With the push, a peer that finished early wrote into it while the receiver was still in the loop. Batch 1 passed, since its CTAs finish together; batch 2 at S_kv 32,768 and batch 4 at S_kv ≥ 8,192 failed. Giving the scratch its own 128 bytes fixed it.

## When to use it

- **Relaxed rendezvous** whenever the fenced barrier inits are all the peers need from before it. The saving is fixed per launch, so it shows on kernels of a few microseconds.
- **Push** for one-way hand-offs inside a cluster, such as the split-KV merge of decode attention. It paid most on the shortest launches and was flat to −1.8% on the longest.
- **GMEM exchange** when the CTAs do not fit one cluster: 8 portably, 16 with the non-portable opt-in. At batch 2, S_kv 32,768, with 9 KV splits, a 9-CTA cluster pushing into CTA 0 took 62.20 µs; the same kernel exchanging partials through GMEM, with an atomic counter electing the last CTA to merge, took 49.21 µs. Large clusters also cost on their own ([Item 46][multicast]).

## Things to remember

- **After `fence.mbarrier_init.release.cluster`, arrive relaxed:** the release arrive added a GPU-scope memory barrier and 0.16–0.20 µs to every batch-1 decode launch on GB200.
- **Push with `st.async` into a slot and barrier mapped with `mapa`; the receiver arms its own barrier with the exact byte count and waits locally:** with the merge also spread over the CTAs, batch 1 at S_kv 1,024 ran 20% faster.
- **A mailbox is live from the rendezvous on:** never reuse it as scratch; the race passed at batch 1 and failed at batch 2 and 4.

[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
[multicast]: https://lpc0220.github.io/blog/multicast-shared-operands/
