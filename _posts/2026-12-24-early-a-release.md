---
layout: post
title: "Release the A Stage When the MMA Has Read It, Not When It Completes"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How the A-read form of tcgen05.commit on a Rubin GPU frees an A stage in SMEM while the MMAs still compute, what still needs the plain commit, when it can help, and that it lost 3.6% in an FP4 GEMM."
series: "Effective GPU Kernel Programming · Item 139"
---

*Effective GPU Kernel Programming · Item 139*

## Two moments in an MMA's life

A `tcgen05.mma` reads A and B from SMEM, multiplies, and adds into D in TMEM. The MMA warp releases an operand stage with `tcgen05.commit`. The commit makes an mbarrier track all prior asynchronous tcgen05 operations of the issuing thread, and arrives on it when they have completed ([Item 75](https://lpc0220.github.io/blog/mbarrier-rings/)). For an operand stage, that is later than needed. Once the MMAs have read A, the A bytes in SMEM are dead, while the tensor core is still computing and writing D.

PTX ISA 9.4 adds a qualifier for the Rubin GPU, `.sync_restrict::shared::read::mma::a`. It is legal only on the `sm_107f` family; GB200 and GB300 do not have it. With it, the commit arrives "upon completion of read of A matrix from shared memory for all prior tcgen05.mma operations". The ISA adds: "This does not signal the overall completion of any prior tcgen05.mma operations." The A load warp can then start the next copy into that stage while the last MMAs are still running.

## What it covers, and what it does not

The ISA defines the signal narrowly. Everything outside it keeps the plain commit.

- **A only.** There is no B form. A B stage is still released on completion, so A and B need separate empty barriers.
- **A in SMEM only.** The definition covers A read from SMEM. It says nothing about an MMA that takes A from TMEM.
- **Only the MMA's reads.** The definition names `tcgen05.mma`, not `tcgen05.cp`. In an FP4 GEMM the block scales go from SMEM to TMEM by `tcgen05.cp`, and the plain commit is what covers those copies ([Item 67](https://lpc0220.github.io/blog/block-scales/)). A stage that holds A's scales next to A's data must still wait for completion, or the scales need stages and a barrier of their own.
- **Not completion.** The epilogue reads D, so the accumulator-full barrier takes the plain commit. Releasing TMEM early is a separate decision ([Item 20](https://lpc0220.github.io/blog/tmem-release/)).

## When it could help

This section is reasoning from the ISA, not a measurement. Per stage, the early arrive gains the time between the last A read of that stage's MMAs and their completion: the math and the D write of the last MMA. That is a fraction of a stage, so it matters only when the A refill is on the critical path:

- **Few A stages.** SMEM went to B stages, scales and output buffers, and the A ring barely covers the load latency.
- **The A load warp waits on the empty barrier.** A warp trace should show the A load warp blocked on A's empty barrier while the MMA warp is blocked on A's full barrier. If the A copies are instead in flight and waiting for bytes, delivery is the limit, and freeing the stage sooner only queues the next copy sooner.

Otherwise it adds a barrier to keep right and gains nothing.

## The code

```cuda
// Rubin GPU (sm_107a), one thread of the MMA warp. A and B have their own SMEM rings.
constexpr int A_STAGES = 4, B_STAGES = 6;
__device__ __forceinline__ void wait(uint32_t bar, uint32_t parity) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void commit_a_read(uint32_t bar) {   // arrives once prior MMAs have read A
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one"
               ".sync_restrict::shared::read::mma::a.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void commit_done(uint32_t bar) {     // arrives once prior MMAs have completed
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mma(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
               :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}

for (int kb = 0; kb < k_blocks; ++kb) {
  const int sa = kb % A_STAGES, sb = kb % B_STAGES;
  wait(a_full[sa], (kb / A_STAGES) & 1);
  wait(b_full[sb], (kb / B_STAGES) & 1);
  for (int k = 0; k < 4; ++k)                                   // K = 16 per MMA; descriptors advance 32 bytes
    mma(d_tmem, a_desc[sa] + 2 * k, b_desc[sb] + 2 * k, idesc, (kb | k) != 0);
  commit_a_read(a_empty[sa]);                                   // the A load warp may refill sa now
  commit_done(b_empty[sb]);                                     // B, and anything tcgen05.cp reads: completion
}
commit_done(acc_full);                                          // the epilogue reads D: completion only
```

Both commits after a stage track the same MMAs; only the moment they arrive differs.

## Evidence

**A-read release, FP4 GEMM on a Rubin GPU.** Each two-CTA pair computes two 256 × 256 tiles that share B, and the pairs of a four-CTA cluster share A by multicast. M × N × K = 27,136 × 4,096 × 65,536. The inputs were not recorded; the throughput matches this GEMM's constant-input runs (1.0 data with patterned block scales), not its random-input runs. To release the A data alone, the A scales got their own load path and their own barrier, released by the plain commit; the record does not say whether the plain-commit row used the same split. One result per configuration; the number of runs was not recorded.

| A data stage released by | TFLOPS | Change |
| --- | --- | --- |
| Plain commit (completion) | 27,205.3 | |
| A-read commit | 26,227.0 | −3.6% |

The loss was not attributed. One reading, not tested: in this GEMM the waits for A track how fast L2 delivers bytes into the SMs, and an earlier release does not deliver bytes faster.

**Re-sizing the rings around it.** Changing the A and B ring depths together with early release and smaller output buffers peaked at 27,224.1 TFLOPS in short screening runs on another Rubin GPU (inputs not recorded): no better than the plain commit above (+0.07%, across GPUs).

**An earlier 224-column prototype** of the same GEMM stayed within 1% of its baseline with early A release. Its shape, inputs and run count were not recorded.

**Where the MMA warp waited.** In an instrumented warp trace of one CTA of an earlier build, at 27,136 × 4,096 × 131,072 (inputs not recorded), the MMA warp spent 40.7% of its lifetime waiting for A and 8.6% waiting for B.

## When to use it

- **Only on the `sm_107f` family,** and only for A read from SMEM by `tcgen05.mma`.
- **When a trace shows the A refill on the critical path:** the A load warp waits on its empty barrier while the MMA warp waits on A's full barrier, typically with few A stages.
- **Keep the plain commit** for B stages, stages read by `tcgen05.cp` (block scales), and the accumulator-full barrier.
- **Measure it against the plain commit** on the target shapes. In the FP4 GEMM above, it lost.

## Things to remember

- **The A-read commit frees A's SMEM and nothing else:** B, block scales copied by `tcgen05.cp`, and D in TMEM still need the plain commit.
- **It moves a release earlier by the tail of the stage's last MMA,** a fraction of a stage by the reasoning above (not measured), so it can pay only when the A refill is on the critical path.
- **It lost 3.6% in a Rubin FP4 GEMM,** and re-sized rings around it did not beat the plain commit; measure before adopting it.
