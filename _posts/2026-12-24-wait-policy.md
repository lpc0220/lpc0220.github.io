---
layout: post
title: "Drop the Time Hint Only on the Waits That Pace the MMA"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How mbarrier.try_wait waits with and without a time hint, which waits should wake fastest, why the other warps can sleep, and why spacing a barrier is an experiment rather than a rule."
series: "Effective GPU Kernel Programming · Item 73"
---

*Effective GPU Kernel Programming · Item 73*

## Three ways to wait on an mbarrier

PTX gives a consumer three ways to check an mbarrier phase:

- **`mbarrier.test_wait`** does not block. A loop around it polls the barrier again and again.
- **`mbarrier.try_wait`** may block. If the phase is not complete, the hardware may suspend the thread until the phase completes or until a system-dependent time limit passes; then it returns false and the loop tries again.
- **`mbarrier.try_wait` with a time hint** takes a trailing 32-bit operand, in nanoseconds, that the hardware may use instead of the system-dependent limit.

Both `try_wait` forms compile to the same first check. They differ only after a failed attempt: without the hint, the loop checks again at once; with it, the compiled retry path puts the warp to sleep first. Keep the loop inside one `asm` block. On GB200, a C++ `while` loop around a single `try_wait` picked up compiler-inserted YIELD instructions. Removing them gained 1.5 TFLOPS out of 1,615 (0.1%) in an attention forward kernel (8 sequences × 4,608 tokens, 32 heads, constant inputs): those polls ran in warps that were waiting anyway.

## What a waiting warp costs the other warps

Each SM sub-partition issues one warp instruction per clock, shared by the warps that run on it. A warp blocked inside `try_wait` issues nothing. These numbers were measured on a Rubin GPU, in an otherwise idle CTA:

| Wait | Cycles per attempt | Arrive-to-wake latency, cycles |
| --- | --- | --- |
| `try_wait`, whole warp, no hint | 7,911 | 72–85 |
| `try_wait`, whole warp, 10 ms hint | 7,978 | 70–73 or 120–123 (median 120) |
| `try_wait` from lane 0, other lanes at `__syncwarp()` | about 170 | not measured |
| `test_wait` loop | about 100 | not measured |

For a whole-warp wait, the hint barely changes how often the warp issues. It changes how fast the warp wakes: about 47 cycles later when the warp had gone to sleep. A warp takes issue slots from its neighbors when it polls: in a `test_wait` loop, or in a `try_wait` that only some of its lanes run.

## Wake the MMA warp fastest, and let the rest sleep

In a warp-specialized attention kernel, the MMA warp waits for Q and K/V tiles, for a free S/P/O buffer, and for the last P. Each of these waits sits on the path that sets the time per tile, so its wake latency adds directly to that time. Use no hint there. The load, correction, epilogue and scheduler warps have slack, and removing the hint from their waits measured flat. Keep the hint on their waits.

Call either form from all 32 lanes of the warp. Do not let one lane wait while the others sit at a convergence point:

```cuda
// No hint: for the waits of the MMA warp.
__device__ __forceinline__ void wait_hot(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "RETRY:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra RETRY;\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}

// 10 ms hint: for the load, correction, epilogue and scheduler warps.
__device__ __forceinline__ void wait_suspend(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "RETRY:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 10000000;\n"
      "@!P1 bra RETRY;\n"
      "}\n" :: "r"(bar), "r"(parity) : "memory");
}
```

## A faster wake can expose a race

Removing the hint from the MMA warp's wait for the next K tile made a causal GQA case fail verification in 3 of 5 runs (1 sequence of 600 tokens, 8 query heads, head dim 128, pseudo-random integer inputs). The wait form was not the bug. The softmax warps wrote P to TMEM with `tcgen05.st` and then arrived on the barrier after `tcgen05.fence::before_thread_sync`. That fence orders the stores but does not wait for them to complete. With the hint, the MMA warp usually woke late enough that the stores had finished; without it, the MMA warp sometimes read TMEM first. With `tcgen05.wait::st` before the arrive, an amplified reproducer went from 10 failures in 10 runs to 12 passes in 12. After that fix, all nine MMA-warp waits dropped the hint in every case. If changing a wait's form changes correctness, look for a missing completion wait in the producer.

## Spacing a barrier is an experiment, not a rule

A sleeping waiter can wake before its own phase completes. In one GB200 attention kernel (1 sequence of 75,600 tokens, 32 heads), instruction counts showed a softmax wait with the hint polling about 14 times per wait. Its barrier sat in a block of barriers that other warps arrive on every tile. Moving it 128 bytes away from that block helped some workloads and hurt others (table below). No document describes such a wake range: 128 bytes is the distance that worked, not a measured size. On a Rubin GPU, completions on an unrelated barrier did not shorten a waiting `try_wait` in an idle CTA. Measure the move for each workload and enable it only where it wins.

## Evidence

**Attention forward on GB200, the MMA warp's waits with the hint against without.** BF16, head dim 128, full mask unless noted, 4 interleaved pairs on 2 GPUs (all faster in the first three rows), TFLOPS:

| Sequences × tokens, query / KV heads | With hint | No hint | Change |
| --- | --- | --- | --- |
| 128 × 240, 32 / 4 | 982.7 | 994.7 | +1.2% |
| 8 × 4,608, 32 / 4 | 1,897.1 | 1,920.5 | +1.2% |
| 1 × 75,600, 32 / 4 | 1,923.5 | 1,941.0 | +0.9% |
| 8 × 4,608, 32 / 32 | 1,831.3 | 1,838.7 | +0.4% |
| 1 × 75,600, 32 / 32 | 1,867.9 | 1,877.0 | +0.5% |
| 8 × 4,608, 32 / 32, causal | 1,597.8 | 1,613.6 | +1.0%, before the race fix |

**Other warps without the hint gained little or nothing:**

- GB200, softmax and epilogue waits, 128 × 240 GQA: flat (pairs from −2.6 to +1.3 TFLOPS).
- GB200, softmax waits on full-mask GQA: +2.0 TFLOPS at 8 × 4,608 (4 of 4 pairs), +3.0 at 128 × 240 (3 of 4), flat at 1 × 75,600.
- Rubin, block-sparse attention (below), every wait without the hint: −0.4%, 0.0% and −0.1% at 8K, 16K and 32K tokens. Counters showed the MMA, softmax, correction and load waits almost never needed a second attempt.
- FP4 GEMMs on GB200 and Rubin, load or epilogue warps with the hint against without: −0.3% to +1.5%.

**Whole-warp scheduler wait on Rubin.** Block-sparse attention forward, 1 sequence, 8 heads, head dim 128, 25% of the KV blocks per query block, random inputs, interleaved pairs. Before, lane 0 waited while the other lanes sat at `__syncwarp()`, and it polled about every 250 cycles on a sub-partition shared with three softmax and correction warps:

| Tokens | Pairs faster | Mean change | Extra attempts per CTA, before → after |
| --- | --- | --- | --- |
| 8,192 | 9 of 13 | +0.42% | 179 → 6.2 |
| 16,384 | 13 of 13 | +0.41% | 667 → 25 |
| 32,768 | 7 of 8 | +0.13% | 2,524 → 99 |

**Moving one barrier 128 bytes, GB200 attention,** change in TFLOPS (MHA = 32 / 32 heads, GQA = 32 / 4):

| Kernel | GQA 128 × 240 | GQA 8 × 4,608 | GQA 1 × 75,600 | MHA 8 × 4,608, causal |
| --- | --- | --- | --- | --- |
| One CTA per tile | −9.6 | +8.3 | +7.8 | −4.8 |
| Two-CTA tiles | +10.0 | −25.5 | −27.5 | not applied |
| One CTA, also moving the two S/P/O ring barriers, against one | not measured | −20 | −13 | not measured |

## When to use it

- **No hint on the waits that set the time per tile:** the MMA warp's operand and buffer waits. Measure each workload: the gain was 0.4% to 1.2%.
- **Keep the hint elsewhere.** Load, correction, epilogue and scheduler waits measured flat without it.
- **Make the whole warp wait.** A partial-warp `try_wait` or a `test_wait` loop polls and takes issue slots from its neighbors.
- **Check correctness after every change of wait form,** and fix the producer's publish when a faster wake breaks it.
- **Move a barrier only after measuring each workload,** and enable the move only where it wins.

## Things to remember

- **The hint changes how fast a waiter wakes, not how much it issues:** a whole-warp `try_wait` blocks in hardware with or without it; on Rubin, a wake from the sleep cost about 47 cycles more.
- **Only the MMA warp's waits gained from dropping the hint:** +0.4% to +1.2% on GB200 attention forward; the other roles gained at most 0.3%.
- **Polling takes issue slots:** let the whole warp wait (+0.4% on Rubin), and treat a failure that appears with a faster wake as a producer bug.
