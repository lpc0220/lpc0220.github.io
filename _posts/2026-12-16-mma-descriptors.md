---
layout: post
title: "Describe Each MMA Operand Three Times, Consistently"
author: "Pengcheng Li"
date: "2026-12-16"
description: "K-major and MN-major operands on Blackwell, and how the TMA tensor map, the tcgen05 SMEM descriptor, and the instruction descriptor must describe the same layout."
series: "Effective GPU Kernel Programming · Item 147"
---

*Effective GPU Kernel Programming · Item 147*

## One layout, three descriptions

An MMA operand that TMA loads from GMEM into SMEM has its layout written down three times, by different code. Nothing checks that the three agree; a mismatch produces wrong values, not an error.

| Descriptor | Size | Built | Describes |
| --- | --- | --- | --- |
| Tensor map | 128 B, opaque | On the host, `cuTensorMapEncodeTiled` | The GMEM tensor and the box TMA copies into SMEM |
| SMEM descriptor | 64 bits | On the device: built per operand and SMEM stage; the start address advances per K step | Where the SMEM tile starts and how its SMEM atoms are strided |
| Instruction descriptor | 32 bits | On the device, per MMA shape | Data types, M, N, and each operand's major-ness |

## K-major and MN-major

Take D = A·B, where A is M × K, B is K × N, and K is the dimension the product sums over. In GMEM, each matrix has one contiguous dimension. TMA copies a box without reordering it, so the contiguous dimension stays contiguous in SMEM. Major-ness names that dimension:

- **K-major:** consecutive K values of one row of A, or one column of B, are adjacent.
- **MN-major:** consecutive M values of A, or N values of B, at one K are adjacent.

| Operand | Stored row-major in GMEM as | Contiguous dimension | SMEM layout | Transpose bit |
| --- | --- | --- | --- | --- |
| A | M × K | K | K-major | 0 |
| A | K × M | M | M-major | 1 |
| B | N × K | K | K-major | 0 |
| B | K × N | N | N-major | 1 |

Attention uses both cases on one tensor. Q is stored as tokens × head-dim, with head-dim contiguous. Which layout that is depends on the role head-dim plays in the product. With q query tokens, kv key-value tokens, and head-dim hd:

| Product | Shapes | M | K (summed) | N | Q's role | Head-dim is | Q's layout |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S = Q·K^T | [q × hd]·[hd × kv] | q | hd | kv | A, M × K | K | K-major |
| dK = dS^T·Q | [kv × q]·[q × hd] | kv | q | hd | B, K × N | N | N-major |

The bytes are the same in both products; only the role of head-dim changes.

Transpose in a separate pass only when the MMA kind has no MN-major form: `.kind::mxf4`, `.kind::mxf4nvf4`, and the 6- and 4-bit types at dense K = 64 (PTX Table 64). Weights that never change can be transposed to K-major once, ahead of time.

## The tensor map: GMEM tensor and SMEM box

The tensor map lists dimensions innermost first, so dimension 0 is the contiguous one. For a K-major BF16 A of M × K:

```cpp
cuuint64_t dims[2]    = {K, M};      // dimension 0 is contiguous
cuuint64_t strides[1] = {K * 2};     // bytes from one row to the next
cuuint32_t box[2]     = {64, 128};   // 64 K values (128 B) x 128 rows
cuuint32_t elem[2]    = {1, 1};
cuTensorMapEncodeTiled(&map_a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a_gmem,
                       dims, strides, box, elem,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
```

For an N-major B stored as K × N, the dimensions are {N, K}, and a 64-wide box covers 64 N values; an N = 128 tile takes two boxes. The driver requires a 16-byte-aligned GMEM address, strides that are multiples of 16 bytes, at most 256 elements per box dimension, and an inner box no wider than the swizzle span. The map itself must sit on a 64-byte boundary.

## The SMEM descriptor: start, strides, swizzle

The MMA reads each SMEM operand through a 64-bit descriptor (PTX Table 51):

| Bits | Field |
| --- | --- |
| 0–14 | Start address >> 4 |
| 16–30 | Leading byte offset (LBO) >> 4 |
| 32–45 | Stride byte offset (SBO) >> 4 |
| 46–48 | Fixed 0b001 |
| 49–51 | Base offset: 0 when the tile starts on the swizzle's 1024-byte repeat |
| 61–63 | Swizzle: 2 = 128-byte, 4 = 64-byte, 6 = 32-byte, 0 = none |

LBO and SBO mean different things for the two major-nesses. With the 128-byte swizzle and BF16, where each MMA instruction covers one K step of 16:

| Field | K-major | MN-major |
| --- | --- | --- |
| SBO | 1024 B: the next 8 rows of M or N | 1024 B: the next 8 K lines |
| LBO | Unused, encoded as 16 B | Bytes to the next 64-element chunk of M or N |
| Start address per K step | +32 B along the line | +16 lines, 2048 B |

```cpp
uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4)
       | (uint64_t)((lbo  & 0x3FFFF) >> 4) << 16
       | (uint64_t)((sbo  & 0x3FFFF) >> 4) << 32
       | 1ull << 46 | 2ull << 61;   // fixed 0b001; 128-byte swizzle
}
```

Advance the start address for each K step; the hardware applies the swizzle to the resulting address ([item 146][swizzle]).

## The instruction descriptor: types, shape, transpose

The 32-bit instruction descriptor names the data types, the shape, and the major-ness of A and B (PTX Table 53, for `.kind::f16` and others):

| Bits | Field | BF16 inputs, FP32 accumulation |
| --- | --- | --- |
| 4–5 | D type | F32 = 1 |
| 7–9 | A type | BF16 = 1 |
| 10–12 | B type | BF16 = 1 |
| 15 | Transpose A: M-major | 0 or 1 |
| 16 | Transpose B: N-major | 0 or 1 |
| 17–22 | N >> 3 | |
| 24–28 | M >> 4 | |

```cpp
uint32_t instr_desc(int M, int N, bool a_m_major, bool b_n_major) {
  return 1u << 4 | 1u << 7 | 1u << 10
       | (uint32_t)a_m_major << 15 | (uint32_t)b_n_major << 16
       | (uint32_t)(N >> 3) << 17 | (uint32_t)(M >> 4) << 24;
}
```

The transpose bits are the only place the MMA learns an operand's major-ness; the SMEM descriptor's LBO and SBO must already match it. Not every kind allows MN-major: besides the kinds above, `.kind::tf32` reads MN-major only with the 128-byte swizzle of 32-byte atomicity, and 8-bit transpose-B restricts N (PTX Tables 64, 65, and 67).

## One BF16 tile, all three descriptions

A 128 × 128 × 64 BF16 tile, four K steps of 16, with A stored M × K and B stored K × N, `cta_group::1`:

| | A | B |
| --- | --- | --- |
| GMEM | M × K, K contiguous | K × N, N contiguous |
| Tensor map dimensions and box | {K, M}, box {64, 128} | {N, K}, box {64, 64}, two boxes |
| SMEM tile | 128 lines × 128 B = 16 KiB | 2 chunks × 64 lines × 128 B = 16 KiB |
| SMEM descriptor | LBO 16, SBO 1024 | LBO 8192, SBO 1024 |
| Start address per K step | +32 B | +2048 B |
| Instruction descriptor | Transpose A = 0 | Transpose B = 1 |

For B, LBO 8192 is the size of one 64-wide N chunk, 64 K lines of 128 bytes, so the N = 128 product reaches the second chunk.

## Evidence

- An MMA microbenchmark that builds K-major, 128-byte-swizzled tiles on the host matches host math for two-CTA BF16 products, with maximum error 1.4e-6.
- An attention backward kernel that reads one Q tile both K-major and N-major passes its reference check. Whether MN-major reads change the MMA atom rate has not been measured.

## Things to remember

- **Start from the GMEM contiguous dimension.** It fixes the SMEM major-ness, which the tensor map, the SMEM descriptor's LBO and SBO, and the instruction descriptor's transpose bit must all describe.
- **Transpose with descriptors, not copies,** wherever the MMA kind supports MN-major.

[swizzle]: https://lpc0220.github.io/blog/swizzle/
