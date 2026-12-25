---
layout: post
title: "Choose the Epilogue Strip Width: Two Checks, a 32-Byte Floor, Then a Sweep"
author: "Pengcheng Li"
date: "2026-12-24"
description: "What the column width of an epilogue strip trades between SMEM and per-strip store work, two checks to make before sweeping it, why each row of a strip should cover a whole 32-byte sector, and why the sweep must be repeated after every epilogue or ring change."
series: "Effective GPU Kernel Programming · Item 32"
---

*Effective GPU Kernel Programming · Item 32*

## What the width trades

A Blackwell GEMM epilogue drains the accumulator from TMEM in strips. Each strip of C columns is converted, written to one of two SMEM buffers, and stored to GMEM with a TMA store. [Item 27](https://lpc0220.github.io/blog/epilogue-stores/) covers the two buffers, the wait before a buffer is reused, and one store chain per warp. This item is about C.

With BF16 output and 128 rows per CTA, the two buffers take 2 × 128 × C × 2 bytes: 32 KB at 64 columns, 16 KB at 32, 8 KB at 16.

- **Narrower strips** take less SMEM, which the operand ring can use. The first TMA store of a tile leaves after fewer columns are converted, and each store finishes reading its buffer sooner, so the wait before that buffer is rewritten is shorter.
- **Wider strips** mean fewer strips per tile: fewer buffer waits, barriers, fences and TMA store issues. A 256-column tile is 4 strips at 64 columns and 16 strips at 16.

Neither side wins in general: two checks show where the width can matter, and a sweep decides.

## Check 1: does a narrower strip free a whole stage?

Freed SMEM helps only if, together with the slack already there, it adds up to one more operand stage. Count it:

```cuda
// Strip-width checks for a two-buffer BF16 epilogue with 128 output rows per CTA.
constexpr int kRows = 128, kBufs = 2, kOutBytes = 2;
constexpr int kSmemCap = 232448;  // 227 KB: largest dynamic SMEM per block on GB200

constexpr int buffer_bytes(int cols) { return kBufs * kRows * cols * kOutBytes; }
constexpr int stages_that_fit(int cols, int stage_bytes, int other_bytes) {
  return (kSmemCap - other_bytes - buffer_bytes(cols)) / stage_bytes;
}
constexpr bool whole_sectors(int cols) { return cols * kOutBytes % 32 == 0; }  // per row

// FP4 GEMM, 256 x 128 two-CTA tile: A 16 KB + B 8 KB + scales 2 KB per stage.
// other_bytes: 1,280 for alignment and barriers in both kernels.
static_assert(stages_that_fit(64, 26624, 1280) == 7, "");
static_assert(stages_that_fit(32, 26624, 1280) == 8, "");  // 16 KB freed: one more stage
static_assert(stages_that_fit(16, 26624, 1280) == 8, "");  // 8 KB more: nothing
// BF16 GEMM, 256 x 256 two-CTA tile, K step 64: 32 KB per stage.
static_assert(stages_that_fit(64, 32768, 1280) == 6, "");
static_assert(stages_that_fit(8, 32768, 1280) == 6, "");   // no width reaches a seventh
static_assert(whole_sectors(16) && !whole_sectors(8), "");
```

In an FP4 GEMM on GB200 with 256 × 128 two-CTA tiles, going from 64 to 32 columns freed 16 KB, and the ring went from 7 to 8 stages. With 256 × 256 tiles and separate A and B rings, the next 8 KB (32 → 16) did fit one more B stage, and that stage measured nothing. In a BF16 GEMM with 256 × 256 tiles, no width reaches a seventh stage: even 8 columns leaves it 2.3 KB over. There, every difference between widths comes from the store side.

## Check 2: is the epilogue on the critical path?

Compare the epilogue's time per tile with the MMA's. In the FP4 GEMM on GB200, with 256 × 128 tiles and one store chain per warp, in-kernel timers at M × N × K = 30,720 × 5,120 × 2,048 measured the MMAs at 1,067 ns per tile and the epilogue busy for 1,160 ns. The two were balanced, and 32-column strips lost 0.9% there and 4.3% at M = 14,080. At long K a tile's MMAs take many times longer, and the epilogue is mostly hidden. The width then matters less, but not never: in the same kernel with 256 × 256 tiles, 16 columns still gained 0.8 points of peak over 32 at K = 16,384.

## The floor: 32 bytes per row

A TMA box must be a multiple of 16 bytes wide (CUDA Driver API, `cuTensorMapEncodeTiled`), so 8 BF16 columns is the narrowest legal strip. GMEM is accessed in 32-byte units: "the data access unit is 32-byte" (CUDA C++ Best Practices Guide, Coalesced Access to Global Memory). A strip of 16 BF16 columns writes 32 bytes per row, one whole aligned sector when the column offset is a multiple of 16 and the row pitch a multiple of 32 bytes. At 8 columns, two strips write the two halves of each sector at different times. This is reasoning, not an isolated measurement. 8 columns lost on every shape in two BF16 GEMMs (below), but it also doubles the number of strips. Keep at least 32 bytes per row: 16 columns for BF16, 8 for FP32, 32 for FP8.

## Sweep 16, 32 and 64, and sweep again

The FP4 GEMM on GB200 tested a new width four times (table below) and kept it twice. The same 32 → 16 change measured neutral one day and +1.7% the next. In between, the epilogue code did not change; the load side did: a bug that skipped A loads was fixed, and the A and B rings were re-balanced. Later, with one store chain per warp, going back to 32 lost up to 4.3%. The best width depends on the epilogue, the rings and the shape.

## Evidence

**FP4 GEMM on GB200** (E2M1 with block-32 UE8M0 scales, BF16 output). Constant inputs, 10 warmup and 100 timed launches per point; the log records one result per variant:

| Setup | Change | Result |
| --- | --- | --- |
| 256 × 128 tiles | 64 → 32; ring 7 → 8 stages | 30,720 × 4,096 × 8,192: 79.8 → 80.7–80.9% of peak; 14,080 × 5,120 × 2,048: 56.4 → 60.5%. Same step: B scales loaded once by multicast, scale copies interleaved with the MMAs |
| 256 × 256 tiles, separate A and B rings | 32 → 16 | 8,554 → 8,560 TFLOPS, shape not recorded; with one more B stage, 8,539 |
| Same epilogue, after the load-side changes | 32 → 16 | 30,720 × 4,096 × 8,192: 8,504 → 8,645 TFLOPS (+1.7%); with one more B stage, 8,639 |
| 256 × 128 tiles, one store chain per warp, K = 2,048 | 16 → 32 | 14,080 × 5,120 × 2,048: −4.3%; 30,720 × 5,120 × 2,048: −0.9% |

The kernel's log attributes the +1.7% to finer store pipelining; that was not isolated. In the full A/B of that step, 16 columns won or tied every shape, % of the 10,000 TFLOPS dense FP4 peak:

| M × N × K | 32 columns | 16 columns |
| --- | --- | --- |
| 30,720 × 4,096 × 8,192 | 85.0 | 86.4 |
| 122,880 × 4,096 × 16,384 | 91.9 | 92.7 |
| 61,440 × 16,384 × 4,096 | 86.3 | 87.6 |
| 61,440 × 4,096 × 16,384 | 90.5 | 91.3 |
| N = 5,120 or 10,240, K = 2,048 | | +0.8 to +1.4 points |

**BF16 GEMM on GB300,** ported from a GB200 kernel that had kept 64 columns without a sweep. 256 × 256 two-CTA tiles (256 × 128 when N = 128), 6 stages, two buffers. Inputs from a fixed pattern in [−0.5, 0.5), 10 warmup and 100 timed launches, one run per point, TFLOPS:

| M × N × K | 64 | 32 | 16 | 8 |
| --- | --- | --- | --- | --- |
| 14,080 × 128 × 2,048 | 1,072 | 1,167 | 1,164 | 1,077 |
| 14,080 × 5,120 × 2,048 | 2,226 | 2,230 | 2,226 | 2,180 |
| 14,080 × 2,048 × 4,096 | 2,196 | 2,208 | 2,206 | 2,170 |
| 30,720 × 128 × 2,048 | 794 | 743 | 767 | 733 |
| 30,720 × 5,120 × 2,048 | 2,258 | 2,257 | 2,251 | 2,210 |
| 30,720 × 2,048 × 4,096 | 2,235 | 2,238 | 2,234 | 2,209 |

On the four wide shapes, 16, 32 and 64 are within 0.6%. On the two N = 128 shapes, 32 columns gained 8.9% at M = 14,080 and lost 6.4% at M = 30,720 against 64. 8 columns lost on all six, by 1.3% to 7.7% against the best width.

## When to use it

- **Stay at 32 bytes per row or more:** 16 BF16 columns. 8 columns lost everywhere it was measured.
- **Narrow for SMEM** only when the freed bytes and the existing slack add a whole operand stage. Count it.
- **Expect the most from the width** when the epilogue's time per tile is close to the MMA's: short K, few K blocks per tile.
- **Re-sweep 16, 32 and 64** after any change to the epilogue (store chains, buffers, TMEM release) or to the operand rings.

## Things to remember

- **The width trades SMEM and a finer store chain against per-strip work;** the stage it frees often adds nothing.
- **Check two things before sweeping:** does a narrower strip free a whole stage, and does the epilogue take about as long per tile as the MMA.
- **The best width moves:** in one FP4 GEMM, 32 → 16 measured neutral, then +1.7% after load-side changes alone. Sweep again after every epilogue or ring change.
