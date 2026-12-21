---
layout: post
title: "Walk MMA Descriptors in Place When the MMA Warp Is Issue-Bound"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Advance a tcgen05 SMEM descriptor with one 32-bit add per K step: why it shortens an issue-bound MMA warp, and why the same change can slow a warp that waits."
series: "Effective GPU Kernel Programming · Item 10"
---

*Effective GPU Kernel Programming · Item 10*

## Only the low word changes

[Item 147][descriptors] builds one 64-bit SMEM descriptor per operand and SMEM stage, then advances its start address for each K step. The start address lives in the low 32-bit word; everything in the high word stays fixed for the whole tile:

| Word | Fields | Per K step (BF16, K-major) |
| --- | --- | --- |
| Low, bits 0–31 | Start address >> 4, LBO >> 4 | +2, which is 32 bytes |
| High, bits 32–63 | SBO >> 4, version, base offset, swizzle | Unchanged |

The start-address field holds 14 bits of a 16-byte-unit address, which covers 256 KiB. An add that keeps the address inside SMEM never carries into LBO.

## Plain arithmetic rebuilds the high word

The natural loop forms each K step's descriptor from a base:

```cpp
for (int k = 0; k < 4; ++k)                    // a K tile of 64 = four K steps
  mma(d_tmem, desc_a + 2 * k, desc_b + 2 * k, idesc, k > 0);  // issues tcgen05.mma
```

The MMA reads its descriptors from uniform registers, as two 32-bit halves. Each `desc + 2 * k` is a separate 64-bit value, and the compiler produces both halves for each one, spending an instruction on a high word that never changes. A plain C++ add to the low half ends the same way: the compiler folds the chain of adds back into independent base-plus-offset values and rebuilds each high word with a `UMOV`.

```
schematic SASS, per descriptor:
  UMOV    UR_hi, 0x<high word>         ; rebuild the high word
  UIADD3  UR_lo, UR_base, 0x<offset>   ; low word = base + offset
```

In a warp that issues MMAs back to back, these instructions sit between the MMAs.

## Walk the low word in place

Add to the low word with inline PTX marked `volatile`, once per K step:

```cpp
__device__ inline void advance_desc(uint64_t& desc, uint32_t step) {
  asm volatile("{ .reg .b32 lo, hi;\n"
               "  mov.b64 {lo, hi}, %0;\n"
               "  add.u32 lo, lo, %1;\n"
               "  mov.b64 %0, {lo, hi}; }"
               : "+l"(desc) : "r"(step));
}

for (int k = 0; k < 4; ++k) {
  mma(d_tmem, desc_a, desc_b, idesc, k > 0);
  advance_desc(desc_a, 2);                     // +32 bytes
  advance_desc(desc_b, 2);
}
```

Each K step is now one add to a register that already holds the low word; the high word never moves:

```
schematic SASS, per K step:
  UIADD3  UR_lo, UR_lo, 0x2            ; low word += 2
```

`volatile` keeps that form. nvcc treats a non-`volatile` `asm` statement as a pure function of its inputs, so it may merge identical statements and turn the chain back into independent values. In one attention kernel, the PTX kept 480 walk steps with `volatile` and 192 without.

The walk trades parallelism for fewer instructions: each add depends on the previous one, while base-plus-offset descriptors are independent of each other.

## Evidence

BF16 attention forward on GB200, CUDA 13.0: head dimension 128, 8 sequences of 4,608 tokens, 32 query heads, full mask. The baseline added to the low half in plain C++; only the walk changed.

| MMA form | KV heads | MMA warp | Plain add (TFLOPS) | `volatile` walk (TFLOPS) | Change |
| --- | --- | --- | --- | --- | --- |
| One-CTA ([item 2][one-cta]) | 4 | Issue-bound | 1880.4 | 1998.5 | +6.3% |
| Two-CTA ([item 1][two-cta]) | 32 | Has wait time | 1962.5–1962.8 | 1947.4–1948.4 | −0.7% |

In the one-CTA kernel, the instructions between MMAs fell from 126 to 71, and the `UMOV`s that rebuild a high word from 89 to 44. Both results come from interleaved A/B runs: three for the one-CTA kernel, which varied by ±0.4 TFLOPS, and repeated on two GPUs for the two-CTA kernel.

Why the two-CTA kernel lost is a hypothesis: its MMA warp waits on barriers, which hides the extra instructions, and the serial chain of adds then costs more than it saves.

## When to use it

- **Use it when the MMA warp is issue-bound,** issuing short MMAs back to back with little waiting, so the instructions between MMAs set its rate.
- **Measure it when the warp waits,** as on many two-CTA kernels. The same change moved these two kernels in opposite directions.
- **Hopper's `wgmma` descriptor** keeps the start address in bits 0–13 as well; the walk applies there but has not been measured.

## Things to remember

- **Advance a descriptor with one 32-bit add to its low word per K step,** in `asm volatile`, so the compiler cannot rebuild the high word for every MMA.
- **A/B it on each kernel:** it gained 6.3% on an issue-bound MMA warp and lost 0.7% on one with wait time.

[descriptors]: https://lpc0220.github.io/blog/mma-descriptors/
[one-cta]: https://lpc0220.github.io/blog/one-cta-mma/
[two-cta]: https://lpc0220.github.io/blog/two-cta-mma/

