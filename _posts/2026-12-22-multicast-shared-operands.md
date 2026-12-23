---
layout: post
title: "Multicast a Shared Operand, and Keep the Cluster Small"
author: "Pengcheng Li"
date: "2026-12-22"
description: "How one TMA multicast load fills the SMEM of several CTAs, what it saves, and why the cluster size decides whether it pays."
series: "Effective GPU Kernel Programming · Item 46"
---

*Effective GPU Kernel Programming · Item 46*

## Several CTAs, one operand tile

Many kernels run CTAs that compute independently but read the same operand tile. In attention forward, the CTAs for neighboring Q tiles of one head read the same K and V tiles. In a GEMM, the CTAs for neighboring output tiles of one row read the same slab of A. When each CTA loads its own copy, L2 serves the same lines once per CTA.

With multicast, those CTAs form a cluster, and one TMA load writes a tile into the SMEM of every CTA named in a mask, at the same SMEM offset in each. L2 serves the tile once per cluster.

A two-CTA MMA ([item 1][two-cta]) is a different mechanism: one MMA reads its operands from the SMEM of two CTAs. The two combine; a multicast load can fill several CTA pairs.

## The protocol

With N CTAs in the cluster:

- **Split the issue.** Each CTA loads 1/N of the tile with the full mask, so every CTA receives the whole tile and no thread issues all of it.
- **Expect the whole tile.** Each CTA's full barrier expects the bytes of the whole tile, not of its own 1/N.
- **Release a slot in every CTA.** The next load into a slot writes into all N CTAs, so the slot is free only when all of them have consumed it. Each empty barrier counts N arrivals, and each CTA's MMA warp arrives on the empty barrier of every CTA; `tcgen05.commit` with `.multicast::cluster` does it in one instruction.
- **Start and stop together.** Fence the barrier initialization at cluster scope and pass a cluster barrier before the first multicast. Pass another before any CTA exits, so no CTA leaves while a peer still writes into its SMEM.

```cpp
// Load this CTA's slice into every CTA in cta_mask, at the same SMEM offset in each.
__device__ void tma_load_2d_multicast(uint32_t smem_dst, const void* tensor_map,
                                      uint32_t full_barrier, int x, int y, uint16_t cta_mask) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
      ".mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, { %3, %4 }], [%2], %5;"
      :: "r"(smem_dst), "l"(tensor_map), "r"(full_barrier), "r"(x), "r"(y), "h"(cta_mask)
      : "memory");
}

// Once the MMAs issued so far finish, arrive on the empty barrier at this offset in every CTA.
__device__ void release_slot_everywhere(uint32_t empty_barrier, uint16_t cta_mask) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster"
      ".multicast::cluster.b64 [%0], %1;" :: "r"(empty_barrier), "h"(cta_mask));
}

// Load warp of CTA rank r, mask = (1 << N) - 1, for each stage s:
//   wait empty[s]; arrive.expect_tx(full[s], TILE_BYTES);   // the whole tile
//   tma_load_2d_multicast(slot[s] + r * SLICE_BYTES, map, full[s], x, y + r * SLICE_ROWS, mask);
// MMA warp: wait full[s]; issue the MMAs on slot[s]; release_slot_everywhere(empty[s], mask);
```

## What it saves

Multicast cuts the reads that L2 serves, and the DRAM reads when the operand does not stay in L2. It does not cut the bytes each SM receives: every CTA still receives the whole tile. So it can pay only when L2 or DRAM limits the kernel, not when the path into the SM does. In a copy benchmark on GB200 with every SM loading, multicast never delivered more bytes per SM than per-CTA loads.

It also adds waiting. A slot is refilled only after the slowest CTA of the cluster releases it, so the ring needs more stages in flight to keep the same throughput.

## Keep the cluster small

Larger clusters fit on fewer SMs. On a Rubin GPU with 212 SMs, at most 46 four-CTA clusters (184 SMs) ran at once: requiring four-CTA clusters left 28 SMs idle and ran the remaining clusters as a second wave. On GB200, a GEMM's four-CTA clusters ran on 120 of 152 SMs at once.

On GPUs that support it, request the large cluster as a preference and a two-CTA cluster as the requirement (`cudaLaunchAttributePreferredClusterDimension`). The GPU then fills the leftover SMs with two-CTA clusters, which load their operands without multicast.

## Evidence

**Attention forward, BF16, GB200.** One sequence of 75,600 tokens, 32 heads, head dimension 128, full mask. Two-CTA clusters of neighboring Q tiles share every K and V tile, and each CTA still runs its own one-CTA MMAs. TFLOPS from interleaved runs, 2 or 3 per configuration:

| Inputs | Without multicast | With multicast | Change |
| --- | --- | --- | --- |
| Constant (clock at its maximum) | 2,224.9 | 2,239.4 | +0.7% |
| Random integers (at the power limit) | 1,844.9 | 1,906.8 | +3.4% |

Four-CTA clusters on the same 148-CTA grid ran at 1,126.4 against 1,905.4 for two-CTA clusters, with random integers. With the grid cut to 144 CTAs, they reached 2,131.4 against 2,239.2 with constant inputs (−4.8%).

**NVFP4 GEMM, Rubin**, constant inputs. Two CTA pairs in a four-CTA cluster share A and its scales; the clusters are preferred four-CTA clusters in both configurations:

| M × N × K | Private A | A multicast | Change |
| --- | --- | --- | --- |
| 27,136 × 4,096 × 65,536 | 25,567.2 | 26,957.9 | +5.4% |
| 12,288 × 4,096 × 49,152 (184 SMs) | 19,529.0 | 19,441.3 | −0.4% |

On the first shape, against a kernel that also ordered its tiles differently, DRAM reads fell from 3.72 to 2.21 GB, while the bytes delivered into SMEM stayed at 23.12 GB in both. On the second, both versions moved the same 7.85 GB into SMEM.

**Copy benchmark, GB200**, every SM loading 16 KB chunks that every CTA of its cluster receives, GB/s delivered per SM, best of 3:

| Cluster size, load warps | Multicast | Per-CTA loads |
| --- | --- | --- |
| 2, 4 | 130 | 192 |
| 2, 8 | 158 | 172 |
| 4, 4 | 129 | 182 |
| 4, 8 | 158 | 167 |

**Cluster size, NVFP4 GEMM, Rubin.** Requiring four-CTA clusters instead of preferring them, with two-CTA clusters as the fallback, lost 39% to 49% on nine sizes.

## When to use it

- **When several CTAs read the same tile at about the same time and L2 or DRAM is the limit.** When the path into each SM is the limit, multicast cannot help.
- **Use two-CTA clusters, or prefer larger ones with a two-CTA requirement.** Never require a cluster size that leaves SMs idle.
- **Give the ring more stages:** every slot now waits for the slowest CTA of the cluster.

## Things to remember

- **Multicast saves L2 and DRAM reads, not the bytes each SM receives;** it gained 0.7% to 5.4% in the cases above and nothing on a second GEMM shape.
- **Each CTA expects the whole tile, and a slot is free only when every CTA of the cluster has released it.**
- **Larger clusters fit on fewer SMs:** requiring four-CTA clusters lost 39% to 49%.

[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/
