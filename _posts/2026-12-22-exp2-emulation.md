---
layout: post
title: "Split Softmax Exponentials Between MUFU and Packed FMA"
author: "Pengcheng Li"
date: "2026-12-22"
description: "Why BF16 attention forward on GB200 runs short of exponential throughput, how to compute some exp2 values with a short polynomial on the FMA pipe, how many to move, and when not to."
series: "Effective GPU Kernel Programming · Item 111"
---

*Effective GPU Kernel Programming · Item 111*

## The exponential unit has no slack

Attention forward takes one exp2 per score in its softmax. On GB200, the multi-function unit (MUFU) produces 16 exp2 results per clock per SM, and the tensor core does 8,192 BF16 FLOPs per clock per SM. At head dimension 128, each score costs 2 × 128 × 2 = 512 FLOPs across Q·Kᵀ and P·V, so the tensor core makes 16 scores per clock per SM, as many as MUFU can exponentiate. On paper, MUFU has no slack left for anything else.

The FMA pipe has room: 128 FP32 FMAs per clock per SM, and the packed f32x2 instructions do two per instruction. Computing some of the exponentials there takes load off MUFU.

## Compute exp2 with a polynomial

Write 2^x = 2^⌊x⌋ · 2^f, with f = x − ⌊x⌋ in [0, 1):

1. **Floor.** Adding 1.5 · 2^23 with rounding toward −∞ puts ⌊x⌋ in the low mantissa bits; subtracting it back gives ⌊x⌋ as a float, and f follows.
2. **Polynomial.** p(f) ≈ 2^f with a few FMAs.
3. **Scale.** Adding ⌊x⌋ to the exponent field of p is an integer add of the shifted bits.

```cpp
// 2^x for softmax arguments x <= 0; a masked -inf clamps to -127 and returns 0.
__device__ float exp2_poly3(float x) {
  x = fmaxf(x, -127.f);
  float t = __fadd_rd(x, 12582912.f);           // 1.5 * 2^23: floor(x) in the low mantissa bits
  float f = x - (t - 12582912.f);               // fraction in [0, 1)
  float p = fmaf(fmaf(fmaf(0.07711909f, f, 0.22756439f), f, 0.69514614f), f, 1.0f);  // ~2^f
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));  // times 2^floor(x)
}
```

Process two elements at a time with the packed instructions (`add.rm.f32x2`, `sub.rn.f32x2` and `fma.rn.f32x2` in PTX), so each step is one instruction for the pair. A pair then takes about 10 instructions on the FMA and integer pipes, against 2 MUFU instructions.

The degree-3 polynomial has a maximum relative error of 8.8 · 10⁻⁵. A degree-2 polynomial, `fmaf(fmaf(0.32992330f, f, 0.66596603f), f, 1.0f)`, saves one packed FMA per pair at 2.1 · 10⁻³. P is stored in BF16, whose rounding is 2⁻⁹ to 2⁻⁸ relative, so the degree-2 error is about the size of that rounding.

## Move about a quarter of them

Emulate a fixed subset of each row and spread it among the MUFU exponentials, so both pipes work at once. On the kernel below, emulating 14 to 16 of the 64 pairs in each 128-element row was fastest; emulating fewer or more cost up to 10%. Placement matters as well: moving two emulated pairs to just before the P store lost 3.5%.

## Evidence

BF16 attention forward on GB200, head dimension 128, 32 heads, full mask, interleaved runs. "Constant" inputs run at the maximum clock; "random integers" run at the power limit.

**Emulation on vs off,** 8 sequences of 4,608 tokens, constant inputs: emulation added 63 TFLOPS to reach 1,647 (+4.0%).

**How many pairs to emulate,** one sequence of 75,600 tokens, degree 2, constant inputs, 1 or 2 runs each:

| Pairs emulated of 64 | 10 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TFLOPS | 2,084.6 | 2,175.8 | 2,216.6 | 2,232.2 | 2,224.9 | 2,216.2 | 2,193.9 | 2,019.0 |

**Degree 3 to degree 2,** same shape, 15 pairs:

| Inputs | Degree 3 | Degree 2 | Change | Runs |
| --- | --- | --- | --- | --- |
| Constant | 2,242.0 | 2,257.1 | +0.7% | 2 each |
| Random integers | 1,698.9 | 1,719.6 | +1.2% | 4 each |

With degree 2, 2.3% of the outputs moved by at most one BF16 unit in the last place, and the mean error against an FP32 reference did not change.

**Rubin** has four times Blackwell's BF16 and FP16 exponential throughput per clock per SM, and twice its FP32 throughput. Turning the emulation off gained 3.0% to 5.9% on six attention shapes with a two-CTA kernel, and −0.5% to +4.3% with a one-CTA kernel. The Rubin kernels use MUFU only.

## When to use it

- **When MUFU is the limit,** as in BF16 attention forward on GB200 at head dimension 128. On memory-bound shapes it tied.
- **Sweep the number of emulated pairs and where they sit** on each kernel; the best split depends on the rest of the instruction stream.
- **Use degree 2 when P is stored in BF16,** after checking the output error.
- **Not on Rubin.** Its MUFU keeps up without help, and the emulation cost up to 5.9%.

## Things to remember

- **At head dimension 128, GB200's MUFU can just keep up with the tensor core;** computing about a quarter of the exponentials with packed FMAs gained 4%.
- **A degree-2 polynomial is about as accurate as BF16 rounding** and gained another 0.7% to 1.2%.
- **Rubin needs no exp2 emulation:** its MUFU has 4x Blackwell's BF16 and 2x its FP32 exponential throughput.
