---
layout: post
title: "Skip Conversion Steps with Rubin's Narrow-Format Instructions"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Packed FP16 exp2, the FP16-plus-FP32 mixed add and the scaled FP8 conversion each fold a conversion into one Rubin GPU instruction: where that paid in attention softmax, where it lost, and which form is only compile-checked."
series: "Effective GPU Kernel Programming · Item 134"
---

*Effective GPU Kernel Programming · Item 134*

## A conversion is an instruction

Kernels that keep data in FP16, BF16 or FP8 still do much of their math in FP32, and every change of format is a warp instruction, issued like any other. On GB200 and GB300, adding a pair of FP16 values to a pair of FP32 sums takes three instructions, two conversions (`HADD2.F32`) and one packed add (`FADD2`), or two scalar mixed adds (`FHADD`). Scaling an FP16 pair by a power of two and converting it to FP8 takes two: `HFMA2` and `F2FP`.

The Rubin GPU adds PTX forms that do the conversion inside the arithmetic. The PTX ISA lists them for the sm_107f family only, so GB200 and GB300 reject them:

| Form | PTX | Per 16-bit lane |
| --- | --- | --- |
| Mixed packed add | `add.rn.f32x2.f16x2.f32x2 d, a, c;` | d = float(a) + c |
| Scaled conversion | `cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f16x2 d, a, s;` | d = e4m3(a / 2^(s − 127)) |

The mixed add also comes as `sub`, as `fma` with an FP32 multiplier, and with `.bf16x2` for `a`; GB200 and GB300 have only the scalar `add.rn.f32.f16`, one instruction per element. The scaled conversion also writes E5M2, FP6 and FP4, from FP16 or BF16 pairs; `s` is a byte holding a UE8M0 power of two.

## Packed exp2 halves the MUFU instructions

[Item 111](https://lpc0220.github.io/blog/exp2-emulation/) gave the Rubin GPU's exponential throughput: four times Blackwell's for BF16 and FP16, twice for FP32. A microbenchmark on a Rubin GPU (one CTA per SM, 1,024 threads, eight independent chains per thread, timed in SM cycles) measured 32 exp2 results per clock per SM for `ex2.approx.ftz.f32`, 64 for `ex2.approx.f16x2` and 63 for `ex2.approx.ftz.bf16x2`. The packed forms issue as often as the FP32 form and return two results each. GB300 also issues one MUFU instruction per pair; GB200 issues two, so it saves nothing there.

The cost is in the argument. The packed forms take x rounded to 16 bits, and an absolute error d in x becomes a relative error of about 0.69·d in 2^x. For x in [4, 8), half a unit in the last place is 2⁻⁹ in FP16, 0.14% in the result, and 2⁻⁶ in BF16, 1.1%. FP16 also has a range: P must stay below 65,504, and on a Rubin GPU `ex2.approx.f16x2` returned subnormal results down to 2⁻²⁴ and zero below.

## Keep the whole chain narrow

A packed form saves an instruction only if no conversion is added around it. Attention softmax computes P = 2^x per score, adds P into an FP32 row sum, and stores P for the P·V MMA. When P·V runs in FP8 E4M3, P keeps 3 mantissa bits, so FP16 is precise enough, and P ≤ 2⁸ fits FP16 without a shift. Per pair of scores, both paths take five instructions on the Rubin GPU:

| Step | FP32 exp2 | FP16 exp2 |
| --- | --- | --- |
| x = score · scale − row max | `FFMA2` | `FFMA2` |
| x to FP16 | | `F2FP` |
| exp2 | 2 × `MUFU.EX2` | 1 × `MUFU.EX2.F16x2` |
| Row sum in FP32 | `FADD2` | `FHADD2.F32x2.F16x2` (mixed add) |
| P to E4M3 | `F2FP` from FP32 | `F2FP` from FP16 |

The FP16 path trades one MUFU instruction for one conversion. The mixed add keeps the count even: without it, each FP16 pair would need two widening conversions before the FP32 add. Four row sums instead of one keep the mixed adds out of one long dependency chain ([Item 95](https://lpc0220.github.io/blog/packed-fp32/)).

```cuda
#include <cstdint>
// Rubin GPU only. x[c] = score * scale - row max for 2N scores; x <= 8, so P <= 256 fits FP16.
// Writes P as E4M3, four per word with the lowest score in the low byte, and adds P to four FP32-pair sums.
template <int N>
__device__ __forceinline__ void softmax_row_fp8(const float2 (&x)[N], uint32_t (&p8)[N / 2],
                                                uint64_t (&sum)[4]) {
  uint32_t p[N];
#pragma unroll
  for (int c = 0; c < N; ++c) {
    uint32_t h;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x[c].y), "f"(x[c].x));
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(p[c]) : "r"(h));                      // one MUFU for the pair
    asm("add.rn.f32x2.f16x2.f32x2 %0, %1, %0;" : "+l"(sum[c % 4]) : "r"(p[c]));  // widen and add
  }
#pragma unroll
  for (int w = 0; w < N / 2; ++w)
    asm("{ .reg .b16 lo, hi;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n\t"
        "mov.b32 %0, { lo, hi }; }"
        : "=r"(p8[w]) : "r"(p[2 * w]), "r"(p[2 * w + 1]));
}
```

## Check what the compiler builds

`.scaled::n1::ue8m0` divides each lane by 2^(s − 127) before rounding to FP8, FP6 or FP4, so a block-scaled quantizer needs one instruction per pair instead of two. The scale is a power of two, so the division is exact; the ISA flushes subnormal inputs to zero. In builds for the Rubin GPU it compiled to one `F2FP` from FP16 and BF16 pairs, but only when the source value was warp-uniform. With a per-thread source, as in any real quantizer, and with FP32 sources, the compiler failed with an internal error. No kernel used it, and no run checked its results.

A mixed form can also compile and be wrong. `mul.bf16x2.bf16x2.f16x2` should convert FP16 to BF16 in one instruction; at default optimization it compiled to a plain BF16 multiply that read the FP16 bits as BF16. All 2,048 test values on a Rubin GPU were wrong, with no error or warning. The mixed adds in the same kernel were correct.

## Evidence

Block-sparse attention forward on a Rubin GPU: one sequence of S tokens, 8 heads, head dimension 128, 128-token blocks, each query block attending 25% of the key blocks, Q·Kᵀ in BF16, random BF16 inputs, interleaved sustained runs. GB200 and GB300 instruction counts above come from compiling for this post; the Rubin GPU counts come from the measured builds. Not measured: packed exp2 throughput on GB300, the mixed add in isolation, and the scaled conversion at run time.

**FP8 P·V, FP32 vs FP16 exp2.** P in TMEM and V in E4M3, V converted before the kernel; median of 3 runs. The output error matched the FP32-exp2 build to four digits at 4K and 8K tokens. The FP16 build also split the row sum into four chains; on its own, in the BF16 kernel, that split measured −0.5% to +0.7%.

| Tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K | 512K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 exp2, TFLOPS | 1,791 | 2,720 | 3,129 | 3,362 | 3,360 | 3,388 | 3,264 | 2,699 |
| FP16 exp2, TFLOPS | 1,774 | 2,764 | 3,254 | 3,467 | 3,445 | 3,475 | 3,447 | 2,772 |
| Change | −0.9% | +1.6% | +4.0% | +3.1% | +2.5% | +2.6% | +5.6% | +2.7% |

**BF16 P·V, three exp2 modes.** Mean of 2 runs, Gaussian random inputs. FP16 exp2 must widen P and round it again to BF16, six instructions per pair; BF16 exp2 returns P in BF16, four per pair.

| Tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K | 512K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 exp2, TFLOPS | 1,332 | 1,764 | 2,317 | 2,577 | 2,619 | 2,711 | 2,664 | 2,731 |
| FP16 exp2 | −3.2% | −2.1% | −1.4% | −1.6% | −1.4% | −1.1% | −2.0% | −8.3% |
| BF16 exp2 | −0.2% | +0.6% | −0.0% | +0.6% | +0.5% | +0.8% | +0.8% | −1.3% |

RMS error against an FP32 reference, relative to the FP32-exp2 build: FP16 exp2 1.06–1.07×; BF16 exp2 1.17× on uniform random inputs and 1.37–1.38× on Gaussian inputs, where its largest relative error at 4K tokens was 8.2% against 4.6%.

**Why only FP8 gained.** At 64K tokens, a BF16 step over two 128-row tiles took 2,076 cycles against 2,048 cycles of tensor-core work, so a cheaper softmax had nothing to shorten. With FP8 P·V the tensor work falls to 1,280 cycles, and the step, with FP16 exp2, took 1,551: the softmax sets the pace.

## When to use it

- **When the values end narrower than FP16 anyway,** as P for an FP8 P·V. FP16 exp2 then cost no accuracy in the checks at 4K and 8K tokens; round the argument to FP16, not BF16.
- **When the softmax, not the tensor core, sets the step time.** In the BF16 kernel, no exp2 mode helped.
- **Count instructions per pair, conversions included.** FP16 exp2 feeding BF16 P added one per pair and lost up to 8.3%.
- **Keep the scaled conversion out of production code** until the compiler builds it for per-thread values, and check every mixed form at run time.

## Things to remember

- **A packed narrow instruction pays only when the chain around it stays narrow:** FP16 exp2, mixed add and an FP16-to-E4M3 conversion gained 1.6% to 5.6% at 8K to 512K tokens on a Rubin GPU; FP16 exp2 feeding BF16 P lost 1.1% to 8.3%.
- **The mixed add sums an FP16 or BF16 pair into FP32 in one instruction on the Rubin GPU;** GB200 and GB300 need two or three.
- **Check the compiler's output and the numbers at run time, not just the ISA:** one mixed multiply miscompiled silently, and the scaled conversion compiled only for warp-uniform values, so it is still unmeasured.
