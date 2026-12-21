---
layout: post
title: "Use Cluster Launch Control for Load Balance, a Static Order for Locality"
author: "Pengcheng Li"
date: "2026-12-21"
description: "How clusterlaunchcontrol.try_cancel hands persistent CTAs their next tile, how one request serves a two-CTA cluster, and when it beats a static order or an atomic tile counter."
series: "Effective GPU Kernel Programming · Item 40"
---

*Effective GPU Kernel Programming · Item 40*

## Three ways to hand out tiles

A persistent kernel keeps each CTA resident and loops over output tiles. It pays its setup (barrier initialization, TMEM allocation, prologue) once per CTA instead of once per tile, and the next tile's loads can overlap the current tile's epilogue. Each CTA needs a rule for picking its next tile, and there are three:

| | Static order | Atomic tile counter | Cluster launch control (CLC) |
| --- | --- | --- | --- |
| Grid launched | One CTA or cluster per SM | One CTA or cluster per SM | The whole problem: one CTA or cluster per tile |
| Next tile | `tile += number of CTAs` | `atomicAdd` on a GMEM counter | `try_cancel` on a cluster that has not launched |
| Cost per tile | None | One GMEM atomic round trip | One asynchronous request; a 16-byte response in SMEM |
| Balances uneven tiles | No | Yes | Yes |
| Yields SMs to a higher-priority kernel | No | No | Yes |
| Tile order | Chosen by the kernel | Claim order | Follows the hardware; not guaranteed |
| State between launches | None | The counter must be reset | None |

## How CLC hands out a tile

Launch the full problem grid, as a non-persistent kernel would. The hardware starts as many clusters as fit and queues the rest. Each running CTA then:

1. **Processes its own tile first:** the one its `blockIdx` names.
2. **Requests the next one:** `clusterlaunchcontrol.try_cancel` atomically cancels one queued cluster. The hardware writes a 16-byte response to SMEM and performs a 16-byte complete-tx on an mbarrier.
3. **Decodes the response:** `query_cancel.is_canceled` reports whether a cluster was canceled, and `get_first_ctaid` gives the `ctaid` of its first CTA. No other request in the grid receives the same `ctaid`. The CTA processes that cluster's tile as if it had been launched for it.
4. **Stops after a failure:** a request fails when no cluster is queued, or when the hardware declines, for example to schedule a higher-priority kernel. Issuing another `try_cancel` after observing a failure is undefined.

CLC is work stealing from the launch queue: a CTA that finishes early takes more tiles, and one held up by an expensive tile takes fewer. Clusters that are never canceled launch normally.

In a warp-specialized kernel, one lane of a scheduler warp issues the requests, and every warp that needs the tile index reads the response. A ring of response slots, each with a full and an empty mbarrier, lets the next tile's request complete while the current tile computes:

```cpp
// Scheduler warp, one lane, once every reader has released slot s:
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;"
             :: "r"(full_bar[s]) : "memory");
asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta"
             ".mbarrier::complete_tx::bytes.b128 [%0], [%1];"
             :: "r"(response[s]), "r"(full_bar[s]) : "memory");
```

```cpp
// Every warp that needs the tile, after waiting on full_bar[s]:
uint32_t canceled, first_x;
asm volatile("{ .reg .b128 h; .reg .pred p;\n"
             "  ld.shared.b128 h, [%2];\n"
             "  clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n"
             "  selp.u32 %0, 1, 0, p;\n"
             "  @p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, h; }"
             : "=r"(canceled), "=r"(first_x) : "r"(response[s]) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) arrive(empty_bar[s]);   // slot s may now be refilled
```

The empty barrier's arrival count equals the number of reading warps, and each response slot must be 16-byte aligned.

## Free a slot only after every read has completed

The full barrier orders the hardware's write before the reads: waiting on it acquires the complete-tx. The reverse edge, every read before the next write to the same slot, has no barrier of its own, and program order does not supply it. An `ld.shared` returns its data many cycles after it issues, and the arrive does not use the loaded registers, so it can issue right behind the load. The scheduler then sees the slot free and issues `try_cancel`; the load still in flight returns the next response.

Two instructions close the gap:

- **`fence.proxy.async.shared::cta`** orders the lane's SMEM accesses before later async-proxy writes. On sm_100a it compiles to a memory barrier that holds the lane until its load has returned.
- **`__syncwarp()`** makes lane 0's arrive follow the fences of all 32 lanes. A fence orders only the lane that executes it.

The PTX ISA's own example expresses the same edge with `fence.proxy.async::generic.release` after the read and a matching acquire fence before the next `try_cancel`.

## Two CTAs, one request

With a two-CTA MMA, the two CTAs of a cluster each compute half of one tile, so both need the same tile index at the same time.

An atomic counter takes five steps per tile:

1. The leader CTA does an `atomicAdd` on the GMEM counter.
2. The leader writes the tile index to its SMEM.
3. The leader increments a sequence counter.
4. The peer CTA spins on that counter across the cluster.
5. The peer reads the index from the leader's SMEM.

Two of these steps cross between the CTAs, and all five sit between one tile and the next.

CLC replaces them with one request. Launch two-CTA clusters, `__cluster_dims__(2, 1, 1)`, over the full grid; only the leader CTA issues requests:

```cpp
// Leader CTA, scheduler warp, once both CTAs' readers have released slot s:
if (lane < 2) {                        // lane 0 arms CTA 0's barrier, lane 1 arms CTA 1's
  uint32_t bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(bar) : "r"(full_bar[s]), "r"(lane));
  asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], 16;"
               :: "r"(bar) : "memory");
}
__syncwarp();
if (lane == 0)
  asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta"
               ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0], [%1];"
               :: "r"(response[s]), "r"(full_bar[s]) : "memory");
```

`.multicast::cluster::all` writes the response to the same SMEM offset in every CTA of the cluster and completes each CTA's own barrier at the barrier's offset. Each CTA reads its local copy; both decode the same first `ctaid`, and the tile index is `first_x / 2`.

Releases converge on the leader. Every reading warp in both CTAs arrives on the leader's empty barrier, whose count is twice the number of reading warps per CTA:

```cpp
uint32_t leader_empty;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
             : "=r"(leader_empty) : "r"(empty_bar[s]));
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
             :: "r"(leader_empty) : "memory");
```

Three rules keep the pair from hanging:

- **Every counted warp arrives for every slot,** including warps with no work for the tile, such as the peer's scheduler warp. One missing arrive stalls the leader's next request forever.
- **No CTA exits early.** Multicast is undefined once any CTA of the cluster has exited. Each warp keeps reading responses until it reads the failure, so neither CTA exits before the last request completes.
- **The first tile comes from `blockIdx`;** requests start with the second.

## Evidence

**Static vs CLC, variable-length attention.** BF16 causal attention forward on B200, CUDA 13, one-CTA MMA: 128 sequences of 29 to 291 tokens, 32 query heads, 4 KV heads, head dimension 128. Only the scheduler changed; best of three runs.

| Scheduler | TFLOPS |
| --- | --- |
| Static | 185.2 |
| CLC | 213.0 (+15.0%) |

Sequence lengths and the causal mask make tile costs uneven. The explanation recorded with the measurement, a hypothesis: under the static order a few CTAs finish last with the long tiles while the others idle, and CLC rebalances them.

**Atomic counter vs CLC, MoE grouped GEMM.** BF16 on GB200, compiler not recorded: 128 experts with skewed token counts; N × K = 1,536 × 2,048 (FC1) and 2,048 × 768 (FC2). A two-CTA kernel computes each expert's full 256-row tiles, then a one-CTA persistent kernel computes every expert's leftover rows in 128-row tiles: 12,272 rows in total for 112,368 tokens, 16,128 for 245,760. The table times the second kernel, counting unpadded rows only.

| Tokens | Layer | Atomic counter (TFLOPS) | CLC (TFLOPS) | CLC change |
| --- | --- | --- | --- | --- |
| 112,368 | FC1 | 401 | 493 | +23% |
| 112,368 | FC2 | 249 | 389 | +56% |
| 245,760 | FC1 | 468 | 587 | +25% |
| 245,760 | FC2 | 285 | 459 | +61% |

This is not a scheduler-only A/B. The CLC version also gave each warp its own tile loop in place of a shared outer loop. Each number comes from one cold run, and the unchanged first-phase kernel varied by 5–15% between the same runs. The explanation recorded with the measurement, a hypothesis: the work is small and latency-bound, and CLC removes the GMEM round trip from each tile claim.

**Atomic counter vs CLC, dense GEMM.** FP16 on GB200, CUDA 12.9: M = 4,864, N = 4,096, K = 7,168; 256 × 256 tiles on two-CTA clusters, 304 tiles. Both schedulers prefetch through a two-slot response ring.

| Scheduler | TFLOPS |
| --- | --- |
| Atomic counter with peer relay | 1,637–1,666 |
| CLC with multicast response | 1,637 and 1,666 (two sessions) |

Throughput did not change measurably. The gain is in the code: five steps between tiles became one instruction, and the counter reset and the cross-CTA spin-wait disappeared.

**Static vs CLC, attention forward.** BF16 on GB200, CUDA 13.0: head dimension 128, 32 query heads. Each row changes only the scheduler; the rows come from different stages of one kernel's development, so compare within a row.

| MMA | Batch × sequence | KV heads | Mask and tile order | Static (TFLOPS) | CLC (TFLOPS) | CLC change |
| --- | --- | --- | --- | --- | --- | --- |
| One-CTA | 128 × 240 | 4 | Full | ~915 | ~910 | −0.5% |
| One-CTA | 8 × 4,608 | 4 | Full | ~1,600 | ~1,616 | +1% |
| One-CTA | 8 × 4,608 | 32 | Full | 1,615 | 1,706 | +5.6% |
| One-CTA | 8 × 4,608 | 32 | Causal, heaviest tile first | 1,468.6 | 1,495.3–1,496.3 | +1.9% |
| One-CTA | 8 × 4,608 | 32 | Causal, L2-aware order | 1,541.7–1,545.4 | 1,525.6–1,526.8 | −1.1% |
| Two-CTA ([item 1][two-cta]) | 8 × 4,608 | 32 | Full | 1,880.2 | 1,781.7 | −5.2% |

The L2-aware order groups tiles so that the CTAs running at the same time read the same K and V from L2. The causal rows come from three interleaved runs each.

Two more two-CTA measurements: at a later configuration, CLC and static tied (1,689.4 vs 1,691.7 TFLOPS); in a configuration that gave the scheduler warp a 48-register budget, CLC lost 26% (1,360.9 vs 1,841).

**Non-persistent can win.** In a BF16 block-sparse attention backward on GB200 with equal-cost work items, a non-persistent launch, one CTA per item, beat both persistent forms: static by 3–9% and CLC by 1–11%.

**Slot reuse.** Without the fence, one sparse attention kernel hung in one of three runs at 262K tokens and passed 36 of 36 runs with it. On B300, the same race dropped or misplaced tiles in about one call in 100,000.

The causes are hypotheses:

- **Short sequences.** Each CTA does only a few tiles, so stealing has little imbalance to fix and does not repay its handshake.
- **Long sequences, causal masks, and variable lengths.** CTAs finish at different times, and CLC fills the tail that a static order leaves idle.
- **L2-aware order.** CLC hands out tiles in an order the kernel does not control, breaking the grouping.
- **Two-CTA.** Each slot's handshake spans both CTAs and twice the warps, and it costs more than the tail it removes.
- **Non-persistent.** With equal items there is nothing to steal, and the hand-offs between items serialize the pipeline's drain and refill.

## When to use it

- **Use CLC when tile costs vary or the GPU is shared:** causal masks, variable lengths, and sparse work lists. It balances without a counter and gives SMs back to higher-priority kernels.
- **Prefer it to an atomic counter:** it was 23–61% faster on a small grouped-GEMM tail kernel and tied on a large dense GEMM. In two-CTA kernels, one multicast request also replaces the counter, its reset, and the peer relay.
- **Keep a static order when the order is the optimization,** such as a raster or grouping that relies on which tiles run together. CLC does not guarantee an order.
- **Measure short problems and two-CTA kernels,** where the handshake and the scheduler warp's registers can cost more than the balance gains. Measure a non-persistent launch as well.

## Things to remember

- **Use CLC for uneven work and a static order for locality, and A/B both on each kernel:** CLC gained 15% on variable-length attention and lost 5.2% on a two-CTA dense one.
- **Launch the full grid, take the first tile from `blockIdx`, then steal with `try_cancel` until the first failure.** Free a response slot only after every lane's read has completed: proxy fence, `__syncwarp()`, then one arrive. In a two-CTA cluster, the leader's one multicast request feeds both CTAs.

[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
