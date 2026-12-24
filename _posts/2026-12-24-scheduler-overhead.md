---
layout: post
title: "Decode Tile Indices with Fast Divmod, and Read the Next One Before the Epilogue Drains"
author: "Pengcheng Li"
date: "2026-12-24"
description: "What a runtime integer division costs in SASS, how a precomputed multiplier and shift replace it, why the measured gains were small, and where the slowest reader should take its next tile index."
series: "Effective GPU Kernel Programming · Item 102"
---

*Effective GPU Kernel Programming · Item 102*

## Two costs between tiles

In a persistent kernel ([Item 148][persistent]), every warp that needs a tile index takes it from a scheduler ([Item 40][clc]) through a ring of slots ([Item 38][ring]) and turns it into coordinates: an attention work item becomes a sequence, a head, and a query block. Two things can put the scheduler on the critical path: the division that decodes the index, and the moment at which the slowest reader takes the next index.

## A runtime division is a long chain

The GPU has no integer divide instruction. PTX has `div` and `rem`, but they compile into a sequence. In the SASS of a Blackwell attention kernel, one signed 32-bit division of two kernel parameters took 21 instructions: a float reciprocal (`I2F.RP`, `MUFU.RCP`, `F2I.FTZ.U32.TRUNC.NTZ`), a refinement with two `IMAD.HI.U32`, two conditional corrections of the quotient, and a sign fix. Sixteen of them form one dependent chain. Both operands were the same in every thread, yet the conversions ran in per-thread registers and the result was copied back to a uniform register.

When the divisor is a compile-time constant, the compiler already replaces the division with a multiply-high and a shift. It cannot do that for a divisor that comes from the problem shape, such as the number of heads or of query blocks per sequence. Those divisors are fixed for a whole launch, so the multiplier can be computed once on the host.

## Fast divmod: multiply-high, shift, multiply-subtract

For a divisor d ≥ 2, let l = ⌈log₂ d⌉. Then:

> m = ⌈2^(31+l) / d⌉, s = l − 1, q = umulhi(n, m) >> s, r = n − q · d

This is CUTLASS's FastDivmod form. It is exact for every dividend 0 ≤ n < 2^31: m · d exceeds 2^(31+l) by less than d, so the error it adds to n / d stays below 1 / d and never carries the quotient past the next integer. Since d > 2^(l−1), m fits in 32 bits. A divisor of 1 needs a shift of −1, so it is handled as the identity. Building m takes a 64-bit division, which is why it belongs on the host.

```cuda
// Built once per launch on the host and passed as a kernel parameter.
struct FastDivmod {
  int d;
  unsigned mul, shr;
  __host__ explicit FastDivmod(int divisor) : d(divisor), mul(0), shr(0) {
    if (d == 1) return;
    unsigned l = 0;
    while ((1u << l) < (unsigned)d) ++l;                        // l = ceil(log2 d)
    mul = (unsigned)(((1ull << (31 + l)) + d - 1) / d);         // ceil(2^(31+l) / d)
    shr = l - 1;
  }
  __device__ void divmod(int n, int& q, int& r) const {         // requires 0 <= n < 2^31
    q = (d == 1) ? n : (int)(__umulhi((unsigned)n, mul) >> shr);
    r = n - q * d;
  }
};
```

`__umulhi` returns the upper 32 bits of the 64-bit product, like PTX `mul.hi.u32`. In the same attention kernel, each quotient and remainder of the per-tile decode compiled to six uniform-register instructions (`UIMAD.WIDE.U32`, `USHF.R.U32.HI`, a compare and a select for d = 1, then `UIADD3` and `UIMAD` for the remainder), with no conversions and no `MUFU`. The struct was checked on the CPU against `/` and `%` for every dividend below 2^31 with 29 divisors, and for 400 million random pairs, without a mismatch.

Dividends up to 2^32 − 1 would need a 33-bit multiplier for some divisors, such as 7, plus an add-and-shift fix-up. Tile indices stay far below 2^31, so the 32-bit form is enough. Where the kernel chooses a divisor itself, such as a group of heads, a power of two turns the divmod into a shift and a mask.

## Test with divisors that differ

A decode that takes several divisors can take the wrong one. In a two-CTA block-sparse attention kernel on GB200, the decode used the multiplier for the number of heads where it needed the one for query-block pairs per sequence. With 8 heads and 32 blocks, both divisors were 8, so the kernel was correct at that shape and faulted at every other.

## Read the next index before the drain

The epilogue is the slowest reader of the ring. If it takes the response for tile N + 1 after draining tile N, it holds that slot through the whole drain, and the scheduler cannot refill it. CUTLASS's Blackwell GEMM epilogue reads the next response at the top of each tile instead, then drains:

1. Wait for the slot of tile N + 1 and read its index. The load warp already waited for the same response before it loaded tile N + 1, which happens before the MMAs of tile N end, so this wait normally passes at once.
2. Release the slot, after the proxy fence and the convergence of every reading warp ([Item 40][clc]).
3. Decode tile N and drain it.

The slot then frees one drain earlier, which reduces the reader skew that sets the ring depth ([Item 38][ring]). This is reasoning from the structure: the placement was not A/B tested in these kernels.

## Evidence

**Fast divmod in block-sparse attention forward on GB200,** BF16, one sequence, 8 heads, head dimension 128, 64 blocks per sequence, each query block selecting 16 key blocks; random inputs. Each row replaces three runtime divisions per decode and changes nothing else.

| Kernel | SASS change | Throughput |
| --- | --- | --- |
| One-CTA MMA, 64-token blocks (4,096 tokens) | `MUFU.RCP` 12 → 2, `I2F` and `F2I` 10 → 0, −208 instructions | flat |
| One-CTA MMA, 128-token blocks (8,192 tokens) | −200 instructions | flat |
| Two-CTA MMA, 128-token blocks (8,192 tokens) | `MUFU.RCP` 6 → 2, `I2F` and `F2I` 4 → 0, 3,352 → 3,248 instructions | −1.6% |

Two more shapes for the two-CTA kernel: 16 heads, 32 blocks, 8 selected: −1.5%; 4 heads, 8 blocks, 4 selected: flat. Ten order-swapped pairs per shape; the one-CTA rows are medians of interleaved pairs. In the two-CTA kernel, registers (128) and spills (none) did not change. The cause of the loss is unknown; the explanation recorded for the flat results, a hypothesis, is that the decode runs once per work item and the MMA pipeline hides it.

**A runtime division in a short work item.** Dense BF16 attention forward on GB200: 128 sequences of 240 tokens, 32 query heads, 4 KV heads, head dimension 128, non-causal, so each work item covers only 2 key tiles. A change added one runtime ceiling division to the decode in each of five warp roles; a second version computed the same count with a compare. Six runs each; inputs not recorded.

| Version | Division instructions (`I2F`, `F2I`, `MUFU.RCP`) | TFLOPS | Against its baseline |
| --- | --- | --- | --- |
| With the runtime division | 23 (baseline 8) | 900.6 | −0.9% |
| Division-free | 8 | 913.0 | 912.6, neutral |

The baselines come from two measurement windows.

## When to use it

- **For divisors known only at launch,** such as heads or tiles per row, in a decode that every role runs per tile. Compile-time divisors need nothing.
- **Expect fewer instructions, not throughput, when work items are long:** the one-CTA block-sparse kernels lost 200 instructions and no time. Short work items, as in the 240-token attention, are where a division showed up in TFLOPS.
- **Choose powers of two** for the divisors the kernel picks itself.
- **Move the slowest reader's response read ahead of its drain** when the ring is shallow, and measure it.

## Things to remember

- **A runtime division is 21 SASS instructions with a float reciprocal; fast divmod is a multiply-high, a shift, and a multiply-subtract.** Build m = ⌈2^(31+l) / d⌉ and s = l − 1 on the host once; it is exact for dividends below 2^31.
- **The measured gains were small:** flat and −1.5% where the division was replaced, 0.9% where one was added to short work items. Test with shapes whose divisors differ.
- **Let the epilogue take the next tile index before it drains:** the load warp has already waited for that response, and the slot frees one drain earlier. This is CUTLASS's order, not a measured result here.

[persistent]: https://lpc0220.github.io/blog/persistent-kernels/
[clc]: https://lpc0220.github.io/blog/cluster-launch-control/
[ring]: https://lpc0220.github.io/blog/tile-index-ring/
