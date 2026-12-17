---
layout: post
title: "Lay Out MMA Operands as One Chain from Global to Tensor Memory"
author: "Pengcheng Li"
date: "2026-12-16"
description: "How Blackwell tcgen05.mma operands A and B are laid out in global, shared, and tensor memory, and which descriptor fields must agree."
series: "Effective GPU Kernel Programming · Item 145"
---

*Effective GPU Kernel Programming · Item 145*

## Three memories, one operand

A `tcgen05.mma` operand can pass through three memories before the tensor core reads it. Each step has its own layout rule, set in a different place: the tensor map on the host, the shared-memory and instruction descriptors in the MMA warp, and whatever code writes tensor memory. A mismatch produces wrong numbers, not an error.

| Memory | A | B | Layout set by |
| --- | --- | --- | --- |
| Global | Yes | Yes | The tensor's strides; TMA copies boxes from it |
| Shared | Optional | Always | TMA tensor map (writer); MMA descriptor and transpose bit (reader) |
| Tensor | Optional | Never | `tcgen05.st`, `tcgen05.cp`, or an earlier MMA |

Choose the three layouts together, starting from global memory.

## Global memory: the contiguous dimension becomes the shared-memory row

TMA copies a box without transposing it. In our kernels the box's inner dimension is one 128-byte swizzle row, 64 BF16 values, taken along the tensor's contiguous dimension. That dimension sets the operand's major-ness in shared memory:

- **K contiguous: K-major.** A 128-byte row holds 64 K values of one M or N index.
- **M or N contiguous: MN-major.** A 128-byte row holds 64 M or N values at one K.

Our sparse-attention backward kernel stores Q and dO as [token, head-dim] and loads each 128-token tile as two subtiles of 64 head-dim values: 128 rows of 128 bytes, 16 KiB each.

Transpose on the host only when the MMA kind cannot read MN-major, such as `.kind::mxf4` and `.kind::mxf4nvf4` (PTX Table 64). For static weights, a one-time transpose to K-major also lets A and B share one tensor-map configuration.

## Shared memory: one tile, two readings

The MMA reads shared memory through a 64-bit descriptor; the transpose bit for A or B in the instruction descriptor selects MN-major. Three things must match what TMA wrote:

1. **Swizzle.** The tensor map and the descriptor both use 128-byte swizzling. The pattern repeats every 8 rows of 128 bytes and is applied to the absolute address, so place each tile on a 1024-byte boundary.
2. **Strides.** The stride byte offset (SBO) is 1024 bytes in both modes: the next 8 rows. The leading byte offset (LBO) is unused for K-major (encoded as 16 bytes); for MN-major it is the distance to the next 64-element chunk along M or N.
3. **K step.** Every dense atom reads 32 bytes of K per row, so one 128-byte row holds four atoms: 64 BF16, 128 FP8, or 256 FP4 K values. K-major advances 32 bytes along the row; MN-major advances one 128-byte row per K value, 2048 bytes for a BF16 atom.

Because major-ness is a descriptor choice, one tile in shared memory can serve both orientations. The backward kernel contracts Q and dO over head-dim in one product and over tokens in another, from the same subtiles and with no transpose pass:

```cpp
// 128 tokens x 64 head-dim BF16, 128-byte swizzle; arguments: address, SBO, LBO, swizzle
uint64_t q_k  = build_smem_desc_blackwell(q, 1024, 16,    B128);  // K = head-dim, +32 B per atom
uint64_t q_mn = build_smem_desc_blackwell(q, 1024, 16384, B128);  // K = tokens, +2048 B per atom
// The MN-major product also sets transpose-B in its instruction descriptor.
```

LBO 16384 bytes reaches the second 64-head-dim subtile, which an N=128 product needs. Restrictions come from PTX Tables 64 and 67: the MX FP4 kinds have no MN-major form, and `.kind::tf32` reads MN-major only with the 128-byte swizzle of 32-byte atomicity, which other kinds cannot use for MN-major.

## Tensor memory: only A, packed along its lanes

B cannot live in tensor memory. A can, in a fixed row-major format with no descriptor and no swizzle:

- **Rows on lanes,** following the MMA's data-path layout: row m on lane m for layout D; for `.ws` layout E, lane i + 64h holds row i of half h ([item 6][ws]).
- **K packed into 32-bit columns:** two BF16, four FP8, or one TF32 value per column. Every dense atom reads 8 columns, and the next atom starts 8 columns later.

D, by contrast, keeps one value per 32-bit column even for 16-bit outputs. Converting an FP32 tile of D into a BF16 A operand therefore halves its columns; the backward kernel writes the BF16 pairs into the first half of the columns each warp has just read.

Data enters tensor memory from registers (`tcgen05.st`), from shared memory (`tcgen05.cp`), or as an earlier MMA's output. For an operand that starts in global memory, tensor memory only adds a copy: A belongs there when an earlier product or a register stage produced it. [Item 144][guide] compares atom rates with A in shared and tensor memory.

## Evidence

- Our microbenchmarks build K-major, 128-byte-swizzled tiles on the host and check two-CTA BF16 products against host math, with maximum error 1.4e-6.
- The `.ws` probe stores two different A halves in tensor memory with `tcgen05.st` and verifies both products, with maximum error 1.3e-6.
- The backward kernel reads the same Q and dO subtiles K-major and MN-major. We have not measured whether MN-major reads change the atom rate.

## Things to remember

- **Start from global memory.** Its contiguous dimension fixes the shared-memory major-ness, and the tensor map, descriptor strides, and transpose bit must all describe that one layout.
- **Transpose with descriptors, not copies,** where the kind supports MN-major. Tensor memory holds only A, row-major and packed into 32-bit columns.

[ws]: https://lpc0220.github.io/blog/ws-mma-layout/
[guide]: https://lpc0220.github.io/blog/mma-layout-guide/
