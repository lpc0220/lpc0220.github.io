---
layout: post
title: "Deliver Block Scales in Few Bytes, Copied Right Before the MMA"
author: "Pengcheng Li"
date: "2026-12-22"
description: "How FP4 block scales travel from GMEM to TMEM for a Blackwell block-scaled MMA, why their cost is their bytes, and how to pack, copy, and ring them."
series: "Effective GPU Kernel Programming · Item 67"
---

*Effective GPU Kernel Programming · Item 67*

## Where the scales go

A block-scaled FP4 GEMM carries one scale per block of K elements in every row of A and every column of B. In MXFP4 the scale is an 8-bit power of two (UE8M0) for each 32 elements; NVFP4 uses an 8-bit E4M3 scale for each 16. The kernels measured here use the 32-element format.

`tcgen05.mma ... .block_scale` reads A and B from SMEM, but it reads the scales from TMEM. They take one more step than the data:

```text
GMEM --TMA--> SMEM --tcgen05.cp--> TMEM --> tcgen05.mma .block_scale
```

## Their cost is their bytes

Scales are small: one byte per 32 FP4 values is 6.25% of the FP4 bytes. They still cost about that share of the load time, because what limits loading is the bytes that reach each SM, not the number of requests. On GB200, a 256 × 128 two-CTA tile needed 24 KB per CTA per stage for A and B, and 26 KB with scales. A model of fixed bytes per SM per nanosecond predicted 87.6% and 80.6% of peak; the kernel measured 87.4–87.6% and 80.7–80.9%. So every byte of scale counts, and the next sections cut them to the minimum.

## Pack two MMAs into each scale word

A K=64 MMA reads 2 scale bytes per row, but a TMEM cell is 32 bits. Put the scales of two consecutive MMAs in one cell and select the half with the instruction descriptor's scale-factor IDs: 0 for bytes 0–1, 2 for bytes 2–3. Compared with one MMA per cell and 2 bytes of padding, this halves both the scale bytes and the copies.

## Store the scales in copy order

`tcgen05.cp.32x128b.warpx4` copies 512 bytes, 16 for each of 32 rows, into 4 TMEM columns and repeats them in all four 32-lane quarters. Row r of a 128-row tile goes to lane r mod 32 and column r / 32. TMA and the copy move bytes in place, so the scale tensor must already be in that order in GMEM. For row r of a 128-row band and 32-element block j, the byte goes at

> (j / 4) · 512 + (r mod 32) · 16 + (r / 32) · 4 + (j mod 4)

The producer of the scales writes them in this layout once, and no thread rearranges them at run time.

## Give each CTA of a pair the scales it reads

In a two-CTA MMA each CTA computes its own 128 rows for all N columns, and each reads scales only from its own TMEM. A's scales split by rows, like A. B's scales do not split like B: each CTA needs the scales of all N columns. One multicast TMA delivers them to both CTAs.

The scale loads of the peer CTA must use the two-CTA form of TMA, like A and B, so their completion reaches the leader's barrier. With the plain form, the leader's barrier never completed and the first stage hung.

## Copy right before the MMA, from the same thread

A `tcgen05.cp` followed by a `tcgen05.mma` from the same thread runs in issue order, so the MMA warp issues the copies just before the MMAs that read them, with no wait. The stage's `tcgen05.commit` then covers the copies and the MMAs, and releases the SMEM slot as before.

```cuda
__device__ void copy_scales(uint32_t tmem, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" :: "r"(tmem), "l"(smem_desc));
}
__device__ void mma_block_scaled(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                 uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::2X "
               "[%0], %1, %2, %3, [%4], [%5], p;\n}"
               :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate));
}

// MMA warp, one elected thread, after the stage's full barrier: 4 MMAs of K = 64.
// idesc[0] and idesc[1] differ only in their scale-factor IDs (0 and 2).
for (int k = 0; k < 4; ++k) {
  if (k % 2 == 0) {                       // one 512-byte cell group per 2 MMAs
    copy_scales(sfa_tmem + 4 * (k / 2), sfa_desc + 32 * (k / 2));
    copy_scales(sfb_tmem + 4 * (k / 2), sfb_desc + 32 * (k / 2));
  }
  mma_block_scaled(d_tmem, a_desc + 2 * k, b_desc + 2 * k, idesc[k % 2],
                   sfa_tmem + 4 * (k / 2), sfb_tmem + 4 * (k / 2), stage > 0 || k > 0);
}
```

The copies queue behind the MMAs and cost almost nothing there. Issuing them from another warp costs more: that warp has to wait for the MMAs that free its slot, and the handover lands in every K block.

## Keep a short TMEM ring for the scales

A scale slot lives for one stage: its copies write it, and its MMAs read it. The next stage's copies need another slot, so two slots are enough, however deep the SMEM ring is. With 256-column tiles that matters: two partly overlapping accumulators take 448 of TMEM's 512 columns, and two slots of 24 columns fit beside them. Two slots rely on the copies and MMAs running in issue order, which was observed but goes beyond what the PTX ISA states. A one-slot ring also produced exact results.

Test with scales that change from one K block to the next. Constant scales, or scales that repeat every two K blocks, hide a slot overwritten too early. Powers of two for both values and scales make every output exact, so any mix-up of rows, bytes, or IDs fails loudly.

## Evidence

**FP4 GEMM on GB200,** 256 × 128 two-CTA tiles, constant FP4 values with patterned power-of-two scales, TFLOPS. "No scale traffic" loads constant scales once: an upper bound.

| M × N × K | No scale traffic | One MMA per scale word | Two MMAs per scale word |
| --- | --- | --- | --- |
| 30,720 × 2,048 × 4,096 | 7,089 | 5,964 | 6,520 (+9.3%) |
| 30,720 × 2,048 × 8,192 | 8,368 | 6,734 | 7,486 (+11.2%) |
| 30,720 × 2,048 × 16,384 | 8,329 | 7,071 | 7,816 (+10.5%) |
| 30,720 × 4,096 × 8,192 | 8,753 | 7,233 | 7,990 (+10.5%) |
| 30,720 × 4,096 × 16,384 | 8,378 | 7,048 | 7,717 (+9.5%) |

**What the cost follows.** On the 30,720 × 4,096 × 8,192 shape, A's scales alone cost about 3.2 points of peak, B's about 3.4, and both 5.8. Sending them in one 16 KB request instead cost 23 to 29 points. Delivering B's scales by one multicast load instead of two loads, changing the issue order, or splitting barriers did not help. Reserving the SMEM for the scales without loading them cost nothing.

**The copies themselves.** On GB200, one two-CTA cluster issuing 4,096 MMAs took 32.85 ns per MMA alone and 32.81 to 32.85 ns with the scale copies. In the kernel, turning the copies off gained 0.3%. On a Rubin GPU, five copies behind four MMAs added 3 to 13 cycles to a 512-cycle K block. Issuing the copies from a second warp made the kernel 3.4% to 3.8% slower: 686 cycles per K block against 616.

**Two scale slots against twelve,** Rubin, 256 × 128 tiles, 9 shapes with M 30,976 and K from 256 to 30,720, random and constant inputs: −0.41% to +0.19% for the 18 comparisons with a fixed tile order. Both verified.

## When to use it

- **Every block-scaled MMA kernel** takes this path; budget the scale bytes as part of the stage.
- **Pack two MMAs per scale word** whenever the format allows: 32-element blocks with K=64 MMAs. The 16-element format needs 4 bytes per row per MMA and fills the word alone, which doubles the scale bytes.
- **Issue the copies from the MMA thread,** just before the MMAs that read them.
- **Keep two TMEM scale slots,** and spend the saved columns on the accumulators.

## Things to remember

- **Scales cost their bytes into each SM:** packing two MMAs per word gained 9% to 11% on GB200.
- **Store them in GMEM in the order the copy writes them,** and give each CTA of a pair all of B's scales.
- **Copy from the same thread right before the MMA:** no wait, almost no cost; from another warp, 3% to 4% slower on Rubin.
