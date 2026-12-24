---
layout: post
title: "Elect One Lane for the Issue, and Keep the Setup Warp-Wide"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Why tcgen05 and TMA commands need exactly one issuing lane, why the condition should cover only the issue, how elect.sync lets the compiler drop it, and why a predicate must not be used to skip work."
series: "Effective GPU Kernel Programming · Item 11"
---

*Effective GPU Kernel Programming · Item 11*

## One lane issues, one operation runs

`tcgen05.mma`, `tcgen05.cp` and `tcgen05.commit` have single-thread semantics: one thread issuing the instruction starts the whole operation. A TMA copy (`cp.async.bulk.tensor`) and `mbarrier.arrive.expect_tx` are per-thread as well: every lane that executes them starts its own copy or makes its own arrival. A warp that drives these commands lets exactly one lane execute them.

Everything around the issue is the same in all 32 lanes: the barrier wait, the stage index, the SMEM and barrier addresses, the TMA coordinates and the MMA descriptors. So the whole warp should run that setup, and only the issue should sit under the one-lane condition.

## Why the size of the condition matters

Besides per-thread registers, a warp has uniform registers, which hold one value for the whole warp, and uniform instructions, which run once per warp. In SASS, the tensor-core and TMA instructions (`UTCHMMA`, `UTCBAR`, `UTMALDG`) read their operands from uniform registers. When the setup runs in the converged warp, the compiler can prove each value is the same in every lane and computes it in uniform registers directly. Inside a one-lane branch the warp has diverged. There the compiler may compute values per thread and copy them across with `R2UR`, and it may wrap the branch in a reconvergence region (`BSSY`/`BSYNC`). Waits belong to the whole warp too; a wait inside the branch keeps the warp diverged while it spins.

## Narrow the condition to the issue

```cuda
__device__ __forceinline__ uint32_t elect_one() {
  uint32_t leader;
  asm volatile("{ .reg .pred p;\n\t elect.sync _|p, 0xffffffff;\n\t selp.u32 %0, 1, 0, p; }"
               : "=r"(leader));
  return leader;
}
// tcgen05.mma under the issuer predicate, inside the asm: no branch in the C++ code.
__device__ __forceinline__ void mma_from(uint32_t leader, uint32_t d_tmem, uint64_t a_desc,
                                         uint64_t b_desc, uint32_t idesc, uint32_t accumulate) {
  asm volatile("{ .reg .pred q, p;\n\t"
               "setp.ne.b32 q, %0, 0;\n\t"
               "setp.ne.b32 p, %5, 0;\n\t"
               "@q tcgen05.mma.cta_group::1.kind::f16 [%1], %2, %3, %4, p; }"
               :: "r"(leader), "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(accumulate)
               : "memory");
}

// MMA warp. commit_from() is tcgen05.commit under the same predicate.
const uint32_t leader = elect_one();                    // once, with all 32 lanes active
for (int k = 0; k < k_tiles; ++k) {
  const int s = k % STAGES;
  wait_parity(full_bar + 8 * s, (k / STAGES) & 1);      // the whole warp waits
  const uint64_t a = a_desc0 + s * STAGE_DESC_STEP;      // the whole warp computes the descriptors
  const uint64_t b = b_desc0 + s * STAGE_DESC_STEP;
  #pragma unroll
  for (int j = 0; j < K_STEPS; ++j)
    mma_from(leader, d_tmem, a + 2 * j, b + 2 * j, idesc, (k | j) != 0);
  commit_from(leader, empty_bar + 8 * s);
}

// Load warp: the branch holds only the arrival and the copies.
for (int k = 0; k < k_tiles; ++k) {
  const int s = k % STAGES;
  wait_parity(empty_bar + 8 * s, ((k / STAGES) & 1) ^ 1);
  const uint32_t full = full_bar + 8 * s, dst = smem_ab + s * STAGE_BYTES;
  if (elect_one()) {
    arrive_expect_tx(full, STAGE_BYTES);                // mbarrier.arrive.expect_tx
    tma_load_2d(dst, &map_a, full, k * K_TILE, m0);     // cp.async.bulk.tensor.2d
    tma_load_2d(dst + STAGE_BYTES / 2, &map_b, full, k * K_TILE, n0);
  }
}
```

Compiled for GB200 and GB300, both guards disappear from the tensor-core and TMA instructions: no branch and no predicate on `UTCHMMA`, `UTCBAR` or `UTMALDG`, and no `ELECT` left in the MMA warp. Only the arrival keeps a per-thread predicate, set by one `ELECT`. The two forms in the example, `if (elect_one())` right at the issue and one election used as a predicate inside the asm, both compile this way. Electing once and then branching on the result in C++ left one reconvergence region per K tile. (An issue-bound MMA warp can also walk its descriptors in place: [Item 10](https://lpc0220.github.io/blog/descriptor-walk/).)

Pick the lane with `elect.sync`, not a lane test. Over the full mask, `elect.sync` gives exactly one leader, and the compiler uses that. With `lane == 0` it cannot, so it turns each tensor-core issue into a small loop: elect, issue, branch back while another lane qualifies. Call `elect.sync` where all 32 lanes are active; its `.sync` waits for every lane in the mask.

## A predicate picks a lane; it does not skip work

A predicated-off tensor-core instruction still costs time. On a Rubin GPU, a `tcgen05.cp` with a false predicate took about 40 cycles and a `tcgen05.mma` about 100. A predicate is right when the warp issues the instruction anyway and the predicate only picks the lane. When a run-time condition turns an instruction off for the whole warp (a disabled pass, an optional copy), use `if constexpr` or a branch. Do not fold such a condition into the issuer predicate: `elect_one() & flag` made the compiler keep a predicate and a loop on every MMA.

## Evidence

**MMA warp, BF16 attention forward on GB200,** one-CTA MMA, head dim 128, 32 query heads, paired runs on 2 GPUs. Every `if (leader) { tcgen05 ... }` block became a predicated issue, with the descriptor walk moved out to all lanes. Reconvergence regions in the MMA warp went from 4 to 6 per work item to 0. TFLOPS:

| Sequences × tokens, mask | KV heads | Branch | Predicate | Change |
| --- | --- | --- | --- | --- |
| 128 × 240, full | 4 | 984 | 990 | +0.6% |
| 8 × 4,608, full | 4 | 1,905 | 1,902 | −0.2% (noise) |
| 8 × 4,608, full | 32 | 1,809 | 1,832 | +1.3% |
| 1 × 75,600, full | 32 | 1,840 | 1,869 | +1.6% |
| 8 × 4,608, causal | 32 | 1,529 | 1,598 | +4.5% |

**Load warp, same attention forward,** 8 × 4,608 tokens, 32 heads, constant inputs, A/B/A runs. Moving the waits and the coordinate math out of the elected-lane block, leaving only the arrival and the TMA copies, gave 1,726.2 → 1,746.9 TFLOPS (+1.2%) with one-CTA MMA, and 1,958.3 → 1,962.5 (+0.2%) with two-CTA MMA, where `R2UR` in the load warp fell from 6 to 0. In the two-CTA kernel, splitting the arrival and the copies into two elected blocks cost 11.6 TFLOPS (0.6%).

**FP4 GEMM on a Rubin GPU,** M 27,136 × N 4,096 × K 65,536, one screening result each. Running the whole MMA loop, waits included, in the elected lane: 19,305 against 28,827 TFLOPS. Running the load loops in one lane per warp: 27,674.5 against 28,624.0 (−3.3%).

**Predicated-off instructions on a Rubin GPU,** one 4-CTA cluster, cycles per K tile. A pass of 4 MMAs took 512 when the 8 skipped scale copies compiled to a branch, and 831 when they stayed in as predicated-off instructions. A pass of 8 copies took 419 and 819 the same way, with 4 skipped MMAs.

**Compile check,** 8 MMAs and 1 commit per K tile, K loop not unrolled; GB200 and GB300 gave the same counts. The 59 against 75 is descriptor arithmetic, not the guard:

| Issuer condition | Instructions | `ELECT` | Reconvergence regions | Predicated `UTCHMMA` + `UTCBAR` |
| --- | --- | --- | --- | --- |
| `if (elect_one())` at each issue | 59 | 0 | 0 | 0 |
| One election, predicate in the asm | 75 | 0 | 0 | 0 |
| One election, C++ `if` at each issue | 65 | 1 | 1 | 0 |
| `lane == 0`, C++ `if` at each issue | 110 | 9 | 1 | 0 |
| `lane == 0`, predicate in the asm | 139 | 9 | 0 | 9 |
| Election and a run-time flag, predicate | 141 | 10 | 0 | 9 |

**Waits in one lane, GB300 block-sparse attention forward** (1 sequence of 524,288 tokens, 8 heads, head dim 128, 25% of blocks): a `lane == 0` block holding an atomic and a spin loop removed the load warp's uniform selects (21 → 0), added 30 reconvergence regions, and brought back a 72-byte spill in the 128-token-block variant. `elect.sync` in place of the lane test did the same. A predicated atomic in one lane, with the whole warp running the wait loop, left the other warps' code unchanged and every build free of spills.

## When to use it

- **In every role that issues tcgen05, TMA or arrival commands:** the whole warp waits and computes; one lane issues. Elect at the issue, or predicate inside the asm, once per issue site.
- **Skip whole-warp work with `if constexpr` or a branch,** never with the issuer predicate.
- **Measure each kernel.** In a two-CTA attention forward on GB200 (8 × 4,608 tokens, 32 heads), a predicated issue of the P × V MMAs lost 1.3% to the branch it replaced and was reverted.
- **An arrival by the elected lane orders only that lane's memory accesses.** If all lanes read the slot it releases, put `__syncwarp()` before the arrival.

## Things to remember

- **Guard only the issue:** waits, addresses, coordinates and descriptors run in the whole warp, where they stay in uniform registers.
- **Pick the lane with `elect.sync`:** the compiler then drops the guard on tensor-core and TMA instructions; a lane test turns every issue into a loop.
- **A predicate picks a lane; it does not skip work:** on Rubin, a predicated-off `tcgen05.mma` still costs about 100 cycles.
