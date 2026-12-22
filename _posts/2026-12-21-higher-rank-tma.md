---
layout: post
title: "Fold Subtiles into One Higher-Rank TMA Copy"
author: "Pengcheng Li"
date: "2026-12-21"
description: "Why one operand tile often takes several TMA copies, how an extra tensor-map dimension folds them into one, when the fold is free, and when a larger box loses."
series: "Effective GPU Kernel Programming · Item 47"
---

*Effective GPU Kernel Programming · Item 47*

## Why one tile takes several copies

A TMA copy moves one box, a block of the tensor whose shape the tensor map fixes. Three limits bound the box:

- A tensor map has one to five dimensions, and the box has the same rank.
- Each box dimension holds at most 256 elements.
- With a swizzled SMEM layout, the innermost box dimension spans at most one swizzle width: 128 bytes, or 64 BF16 elements, for the 128-byte swizzle ([item 146][swizzle]).

Take the K tile of attention with head dimension 128: 128 tokens of 128 BF16 elements, so each token row is 256 bytes, two swizzle widths. A 2D map over K, stored as tokens × (KV heads × 128), covers one 64-column subtile per copy, and the load warp issues two copies per tile:

```cpp
// 2D map: dim 0 = columns (KV heads x 128), dim 1 = tokens; box {64, 128}.
for (int s = 0; s < 2; ++s)
  tma_load_2d(smem_k + s * SUBTILE_BYTES, &map_k_2d, full_bar,
              head * 128 + s * 64, token);
```

## Fold the subtiles into a box dimension

A tensor map describes a view of GMEM, not the tensor's logical shape. Split the column dimension into the 64 columns of one swizzle width and the index of that 64-column chunk, and give the index its own dimension:

```cpp
// 3D map over the same K: {64 columns, tokens, 64-column chunks}.
uint64_t dims[3]    = {64, tokens, kv_heads * 128 / 64};
uint64_t strides[2] = {kv_heads * 128 * 2,   // bytes from one token to the next
                       64 * 2};              // bytes from one chunk to the next
uint32_t box[3]     = {64, 128, 2};
```

One copy now loads the whole tile:

```cpp
tma_load_3d(smem_k, &map_k_3d, full_bar, 0, token, head * 2);
```

The box fills SMEM innermost dimension first, so with the chunk index outermost, subtile 0 lands before subtile 1, the layout the two-copy loop produced; the MMA descriptors do not change. The chunk stride, 128 bytes, is smaller than the token stride; the map does not need its strides in increasing order.

The fold moves the same bytes. It removes one copy instruction per extra subtile, with its coordinate math, from the load warp.

An extra dimension can also gather rows. In grouped-query attention, the query heads that share a KV head can share one MMA tile. A map over {head dimension, query heads, tokens} with box {64, group size, tokens per tile} loads a 64-column chunk of the whole group in one copy; a 2D map over tokens × (query heads × head dimension) needs one copy per head for each chunk.

## When the fold is not free

Folding a dimension that the swizzle does not split is free. Folding the dimension that the swizzle runs along is not: the chunk index becomes that coordinate ÷ 64, so the coordinate must be a multiple of 64.

V, stored transposed for the second product, has its tokens contiguous, so the swizzle splits the token dimension. Folding V's two token chunks into one copy needs each tile's first token to be a multiple of 64. With variable-length sequences packed back to back, sequence starts are not, and the fold then needs every sequence padded to a multiple of 64 tokens. Zero-fill does not help: it works on whole dimensions, and a sequence end inside a chunk is not one.

## Fold only copies issued together

The fold replaces copies that the load warp issues back to back for the same tile. Copies spread over time are different: an epilogue that stores each output subtile as soon as it is converted overlaps each store with the conversion of the next subtile. One large store at the end of the tile gives that overlap up.

## Evidence

**Folds of copies issued together.** BF16 attention forward on GB200, head dimension 128:

| Kernel | Copy | Copies per tile | TFLOPS before | TFLOPS after |
| --- | --- | --- | --- | --- |
| Block-sparse, 64-token blocks | Q load | 2 → 1 | ~581 | ~593 (+2%) |
| Block-sparse, 64-token blocks | O store | 2 → 1 | — | neutral |
| Block-sparse, 128-token blocks | V load | 2 → 1 | ~1,150 | ~1,150 |
| Dense, two-CTA MMA, six shapes | Q load | 2 → 1 | — | −12.3 to +0.4 TFLOPS, each under 1% |

The block-sparse kernel ran one sequence of 64 blocks (4,096 tokens with 64-token blocks, 8,192 with 128-token blocks), 8 heads, and each query block attending to 16 of the 64 KV blocks. The dense shapes ranged from 128 sequences of 240 tokens to one sequence of 75,600, with 32 query heads. Q and O move once per tile, while K and V move at every K step.

**A fold along the swizzled dimension.** Folding V in the dense two-CTA kernel gained 2.1 TFLOPS, within noise, on sequences whose lengths are multiples of 64, and produced wrong results on a 240-token sequence; it was reverted. A test with every input element equal to 1.0 passed at a ragged shape even though V came from the wrong positions; a placement change needs position-dependent test data.

**One large store instead of eight.** BF16 MoE grouped GEMM on GB200, 128 experts, output tile 128 × 256. FC1 has K = 2,048 and N = 1,536; FC2 has K = 768 and N = 2,048; the experts' rows sum to 112,368 or 245,760. Eight 8 KB stores, each issued as its 32 columns are converted, against one 64 KB store at the end of the tile, both with five pipeline stages:

| Case | Eight 8 KB stores | One 64 KB store | Change |
| --- | --- | --- | --- |
| FC1, 112,368 rows | 1,728 | 1,655 | −4.2% |
| FC2, 112,368 rows | 1,374 | 1,250 | −9.0% |
| FC1, 245,760 rows | 2,003 | 1,924 | −3.9% |
| FC2, 245,760 rows | 1,518 | 1,406 | −7.4% |

TFLOPS from a cold first round; medians over three rounds lost 3.9% to 14.0%. That the end-of-tile wait, which no other work hides, causes the loss is a hypothesis.

## When to use it

- **Fold copies that the load warp issues together** when the folded dimension is not the swizzled one; it costs nothing.
- **Fold the swizzled dimension only when the coordinate is already aligned** to the swizzle width, or the inputs are padded for another reason.
- **Keep copies separate when their timing matters:** subtile stores that overlap the epilogue's conversion should stay subtile stores.

## Things to remember

- **A 128-byte swizzle caps a box row at 64 BF16 elements;** an extra dimension carries the rest of the row in the same copy.
- **The fold saves instructions, not bytes:** folding once-per-tile copies gained 2% at most.
- **A larger box that delays the copy loses:** one 64 KB store per GEMM tile lost 3.9% to 9.0% against eight overlapped 8 KB stores.

[swizzle]: https://lpc0220.github.io/blog/swizzle/
