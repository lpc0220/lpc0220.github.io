---
layout: post
title: "Let Tensor-Map Bounds Handle Ragged Tiles Instead of Padding Inputs"
author: "Pengcheng Li"
date: "2026-12-24"
description: "How TMA zero-fills loads and clips stores at the edges of a tensor map, how a sequence dimension bounds every sequence of a packed batch, which alignment padding remains, and when a flat bulk copy is the better tool."
series: "Effective GPU Kernel Programming · Item 48"
---

*Effective GPU Kernel Programming · Item 48*

## A tensor map clips at the edges of its dimensions

A TMA copy moves a box out of a tensor that the tensor map describes: one to five dimensions, each with a size and a byte stride. When a box crosses the end of a dimension:

- a **load** fills the elements outside with zeros (or with a special NaN, if the map asks for it);
- a **store** writes only the elements inside. Its coordinates must not be negative, but the box may run past the upper end.

A partial tile therefore needs neither padded inputs nor a masked store. The load still reports the whole box to the mbarrier: the kernels below arm the barrier with the full box size, and tiles that lie partly or entirely outside complete normally.

The catch is the word *dimension*. A map clips at the edges of its dimensions and nowhere else.

## Make each sequence end an edge

A batch of sequences is usually packed: sequence s occupies tokens `cu_seqlens[s]` to `cu_seqlens[s+1]`. A map over all packed tokens has a single edge, at the end of the batch. A tile that runs past the end of one sequence is inside that map: its load reads the next sequence's first tokens, and its store overwrites them.

When the sequences have equal length, split the token dimension into token-within-sequence and sequence. Every sequence end is then an edge:

```cuda
// Q and O: [sequences][seq_len][heads * 128] BF16, sizes held as cuuint64_t.
// Map dimensions, innermost first: column, token within the sequence, sequence.
cuuint64_t dims[3]    = {heads * 128ull, seq_len, sequences};
cuuint64_t strides[2] = {heads * 128 * 2ull, seq_len * heads * 128 * 2ull};  // bytes
cuuint32_t box[3]     = {64, 128, 1}, unit[3] = {1, 1, 1};                  // 16 KB per copy
cuTensorMapEncodeTiled(&map_q, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, q, dims, strides, box, unit,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);  // out-of-range elements load as 0
// map_o is encoded the same way; both reach the kernel as __grid_constant__ parameters.

// Load: tokens >= seq_len arrive as zeros; the barrier still expects all 16,384 bytes.
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(16384) : "memory");
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
             " [%0], [%1, { %2, %3, %4 }], [%5];"
             :: "r"(smem_q), "l"(&map_q), "r"(col), "r"(token0), "r"(seq), "r"(bar) : "memory");

// Store, after the SMEM writes, fence.proxy.async and a barrier: tokens >= seq_len are not written.
asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, { %1, %2, %3 }], [%4];"
             :: "l"(&map_o), "r"(col), "r"(token0), "r"(seq), "r"(smem_o) : "memory");

// LSE: 128 contiguous FP32 values, unswizzled in SMEM, so a flat copy with no tensor map.
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar_lse), "r"(512) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
             :: "r"(smem_lse), "l"(lse + row0), "r"(512), "r"(bar_lse) : "memory");
```

The sequence dimension takes one of the five dimensions a map may have. One map cannot bound sequences of different lengths. For those, the attention kernels measured here used one map over the packed tokens, let the last K/V tile read the next sequence's real tokens behind the key mask, and stored the output through registers with a per-row predicate. A map per sequence would restore the bounds. On a Rubin GPU, a TMA instruction can also replace the map's base address, sizes and strides for that one copy (8-bit sizes, zero coordinates). Neither was measured.

## Zero-fill replaces padding, not masks

A zero is harmless where it adds nothing. Past the end of K in a GEMM, both A and B load zeros, and their products add 0. The extra rows of a partial M or N tile compute values that the clipped store never writes.

Attention is different. A zero key gives a score of 0, not −∞, and exp(0 − max) still adds to the softmax sum. The last K/V tile keeps its key mask. Zero rows also still pass through the MMA: bounds remove padded copies of the inputs, not the work on a partial tile.

## The padding that remains

Bounds count elements; alignment rules count bytes. A tensor map needs a 16-byte-aligned base address, strides that are multiples of 16 bytes, an innermost box dimension that is a multiple of 16 bytes (and at most the swizzle width), and box dimensions of at most 256 elements. The PTX ISA also requires each box to start at a 16-byte-aligned address.

These rules bite when the ragged dimension is the contiguous one. V stored transposed for the second attention product, as head dimension × tokens, has tokens contiguous. Every sequence start is then the inner coordinate of a box, and must be a multiple of 8 BF16 tokens. Padding each sequence to 8 tokens is enough, and costs far less than padding it to a tile. A boundary inside a dimension that the layout splits, such as a contiguous token dimension cut into 64-token swizzle chunks, is not a dimension edge; there, the sequences still need padding to the chunk.

## Use flat bulk copies for contiguous rows

The backward pass of attention reads, per block of 128 queries, 128 FP32 LSE values and 128 Delta values: 512 contiguous bytes each, used unswizzled. `cp.async.bulk` copies them with four operands: destination, source, size and mbarrier. There is no tensor map to encode on the host and no descriptor to pass. The rules: both addresses 16-byte aligned, the size a multiple of 16, and the whole source range allocated. A flat copy has no bounds and no fill. Keep the tensor form for strided or swizzled tiles, and for rows whose ragged tail must read as zero. The two forms were not compared by measurement.

## Evidence

**A sequence dimension instead of a map over packed tokens.** BF16 attention forward on GB200, head dimension 128, 32 query heads and 4 KV heads unless noted, pseudo-random position-dependent inputs. 240 is not a multiple of the query tile.

| Shape | Q and O maps | Result |
| --- | --- | --- |
| 128 sequences × 240 tokens, causal | 3D, over packed tokens | wrong from token 240 on, deterministically |
| same, non-causal | 3D, over packed tokens | passed: the correct tile happened to store last |
| 128 × 240: causal or not, 4 or 32 KV heads; causal at 512 tokens | 4D, with a sequence dimension | correct, one-CTA and two-CTA kernels |
| 4 sequences × 8,192 tokens, no ragged tile | 4D | 1,664 TFLOPS one-CTA, 1,642 two-CTA, mean of 20 runs |

The change was reported as leaving throughput unchanged; the values before it were not recorded. In an earlier kernel that stored full 128-row boxes into the packed output, 63% of the output elements of the 128 × 240 case were wrong.

**Alignment.** A batch of 128 text sequences of 29 to 291 tokens (14,046 in total) with V transposed: packing each sequence at its real start put the first box at token 29, and the copy raised an illegal-instruction error. Sequences of 240 tokens hid the bug, because 240 is a multiple of 8. Three sequences of 333 tokens give a V row stride of 999 × 2 = 1,998 bytes, which no tensor map accepts.

**K/V tokens after padding that batch,** computed from the sequence lengths; no padding pass was timed:

| Each sequence padded to a multiple of | K/V tokens | Extra |
| --- | --- | --- |
| 1 (none) | 14,046 | — |
| 8 | 14,464 | +3.0% |
| 64 | 17,536 | +24.8% |
| 128 | 22,016 | +56.7% |

## When to use it

- **Partial tiles in M, N, K or tokens:** bound the map at the real size, arm the barrier with the full box, and let the store clip.
- **Packed sequences:** with equal lengths, add a sequence dimension; with different lengths, keep the key mask on the over-read and store the output with a per-row predicate or through a map per sequence.
- **Pad only what the byte rules require:** 8 BF16 tokens per sequence when tokens are the contiguous dimension, a full chunk when a fold splits the ragged dimension.
- **Contiguous unswizzled rows:** a flat `cp.async.bulk`.

## Things to remember

- **A tensor map clips only at the edges of its dimensions:** over packed tokens, a tile's store overwrites the next sequence.
- **Zero-fill replaces padding, not masking:** a zero key still scores 0, so attention keeps its key mask.
- **The 16-byte rules are the padding that remains:** 8 tokens per sequence added 3.0% to the 128-sequence text batch; padding to 128 would add 56.7%.
