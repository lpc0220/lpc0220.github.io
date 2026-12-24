---
layout: post
title: "Use Rubin's Lookup-Table MMA, TMA Validity Reports, and TMEM 2:4 Pruning Only Where the Data Fits"
author: "Pengcheng Li"
date: "2026-12-24"
description: "What three Rubin-only instruction forms do, the PTX for each, the data condition each one depends on, and what has and has not been checked."
series: "Effective GPU Kernel Programming · Item 140"
---

*Effective GPU Kernel Programming · Item 140*

A Rubin GPU (PTX target `sm_107a`) adds three instruction forms that act on data on its way into the tensor core or into SMEM. Each removes work only when the data meets a condition: a small set of values, a reserved sentinel, or an accuracy budget for losing half the values. The GB200 and GB300 targets (`sm_100a`, `sm_103a`) reject all three.

## Compressed FP8 weights: a lookup table for B

`tcgen05.mma ... .decompress::lut::b` reads B from SMEM as 3-bit indices instead of E4M3 bytes. A lookup table in TMEM holds the values: in one MMA, every aligned 8-column slice of B (N 0–7, 8–15, ...) shares a set of 8 E4M3 values, and each index picks one. The MMA expands the indices as it reads them. The indices take 3/8 of B's FP8 bytes in GMEM, in the copies from L2 to SMEM, and in SMEM; the tables come on top.

The PTX ISA sets the limits:

- **Kinds:** `.kind::f8f6f4`, and `.kind::mxf8f6f4.block_scale` with `.block32` scales. `.kind::mxf4nvf4` has no such form, so FP4 GEMMs cannot use it.
- **Operands:** B must be E4M3 and not transposed. A is unchanged and may sit in SMEM or TMEM.
- **Table placement:** not in data-path layouts B, C or F ([Item 144](https://lpc0220.github.io/blog/mma-layout-guide/)), that is, not with M = 128 across two CTAs and not with M = 64 outside the `.ws` form.
- **Reads:** the MMA reads a 48-byte block of indices (128 values along K) and uses 24 bytes of it; bit 53 of the SMEM descriptor picks the half.

B must be weights prepared offline as indices plus tables. Arbitrary FP8 weights can use any of the 256 E4M3 codes in a slice, so fitting them to 8 is a new, lossy quantization with its own accuracy cost. Runtime operands, such as the K and V of attention, do not fit.

## TMA payload reports: arrived is not the same as valid

A flag-free exchange (Lamport style, as in a one-shot all-reduce over NVLink) pre-fills the receive buffer in GMEM with a sentinel the data never takes, such as FP32 −0.0. Writers store only data. The reader reloads until no sentinel is left, with no flag to write or poll.

On a Rubin GPU, the TMA copy from GMEM to SMEM can do that check. With `.mbarrier::report::validity::...`, the copy compares the source with the sentinel and, on a match, sets a payload report on its mbarrier. The mbarrier then has two phases:

- the **primary phase** completes when the arrivals and transaction bytes are in, as before: the transfer is complete;
- the **conditional phase** completes only if that phase's report is also zero: the payload is valid.

A wait with `.phase_type::primary` returns both, as `done|stale`; on `stale`, the reader copies again in the next phase. A thread that only consumes the data can wait with `.phase_type::conditional` (parity form only), which never completes on a stale payload.

| Report suffix | Data | Sentinel | Checked |
| --- | --- | --- | --- |
| `per_16bytes::80000000` | FP32 | −0.0 | one sampled element per aligned 16 bytes |
| `per_16bytes::8000`, `::80`, `::8` | FP16, FP8, FP4 | −0 | same |
| `per_element::ff` | 8-bit or 4-bit | 0xFF (NaN) or 0xF | every element |

The protocol has to supply three things:

- **An mbarrier initialized with `.layout::v1`;** otherwise the behavior is undefined. A v1 mbarrier counts at most 511 arrivals.
- **A sentinel the data never takes:** for example, writers turn −0.0 into +0.0.
- **Chunks that become valid whole.** The per-16-byte forms check one element, so a chunk whose other elements are still in flight passes. Write each chunk with one 16-byte store, and read with the copy's strong 16-byte form (`.relaxed.sys` with `.b128`). The PTX memory model treats vector stores as separate element stores, so test the write side on hardware.

## Load from TMEM and prune to 2:4

`tcgen05.ld.spcompress` loads FP32 values from TMEM like a `32x32b` load and keeps 2 of every 4 adjacent columns in each lane: the two largest or smallest (`.max`, `.min`), by magnitude with `.abs`. The kept values arrive bit-exact in `num/2` registers and their 2-bit positions in `ceil(num/32)` registers. NaN is always kept.

When the accumulator's columns become the K dimension of the next MMA's A, as the key columns of S = QKᵀ do for P × V, four adjacent columns of one lane are four adjacent K values in one row of A: the grouping a 2:4 sparse MMA (`tcgen05.mma.sp`) expects. The load does the select-and-index step of building a sparse A. Converting the kept values to the MMA's input type, and storing values and indices in the sparse MMA's SMEM or TMEM layouts, remain. Whether the index bits can be stored unchanged as sparse-MMA metadata has not been checked.

It is lossy: half the values are dropped, not rounded. Magnitude pruning costs little when the dropped values are near zero and a lot when the four are comparable. One candidate is the probability matrix P of attention: the two largest scores of a group are also its two largest probabilities, because the exponential is monotonic. The attention output still changes, so the accuracy budget has to be measured per model.

## The PTX

```text
.reg .pred accumulate, done, stale;
.reg .b8   info;                       // report value: must be .b8

// (a) D (TMEM) += A x B; B = 3-bit indices in SMEM, values from the TMEM table at [lut]
tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b [d_tmem], a_desc, b_index_desc, [lut], idesc, accumulate;

// (b) Copy 4 KiB from a sentinel-filled GMEM buffer and learn whether a sentinel was still there
mbarrier.init.layout::v1.shared::cta.b64 [bar], 1;
mbarrier.arrive.expect_tx.shared::cta.b64 _, [bar], 4096;
cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::80000000 [buf], [src], 4096, [bar];
wait:
mbarrier.try_wait.parity.phase_type::primary.shared::cta.b64 done|stale, info, [bar], 0;
@!done bra wait;
@stale bra reload;                     // a -0.0 sentinel was seen: copy again in the next phase

// (c) Each thread: 4 FP32 columns of its TMEM lane -> the 2 largest values and their 2-bit indices
tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.f32.b2 { meta }, { kept0, kept1 }, [taddr];
tcgen05.wait::ld.sync.aligned;
```

## Evidence

Nothing here was run on a GPU, and no speed was measured. Every form above was compiled to a cubin for each target and disassembled:

| Form | `sm_107a` (Rubin) | `sm_100a` / `sm_103a` (GB200 / GB300) | Rubin SASS |
| --- | --- | --- | --- |
| LUT MMA, A in SMEM or in TMEM | compiles | rejected | one MMA instruction |
| Bulk copy with an FP32 report, weak or strong 16-byte reads; 2D tensor copy with an FP16 report | compiles | rejected | one copy instruction with a check |
| `.layout::v1` init; primary and conditional waits | compiles | compiles | primary wait returns two predicates |
| `tcgen05.ld.spcompress` `.x4`, `.max` and `.max.abs` | compiles | rejected | one TMEM load |

Further compile-only checks covered all six report forms, the MXFP8 and two-CTA LUT forms, and all `tcgen05.ld{.red}.spcompress` sizes and modifiers (`.x4` to `.x128`). The report value of a validity report compiled to a constant zero, as the ISA describes: these reports set only the predicate.

| Not checked yet | LUT MMA | Payload reports | Load-and-prune |
| --- | --- | --- | --- |
| Results on a Rubin GPU | no | no | no |
| Speed against the plain form | no | no (against flag and poll) | no (against a separate select pass) |
| Open question | cost of fitting weights to 8 values | write-side atomicity of 16-byte chunks | metadata compatibility; accuracy |

## When to use it

- **LUT MMA:** FP8 GEMMs whose B is weights that can be quantized offline to 8 E4M3 values per 8 output columns per MMA, and whose B bytes, from L2 or in SMEM, limit the kernel. Not for FP4, not for runtime activations.
- **Payload reports:** data that other CTAs or GPUs write into GMEM without a flag, when a sentinel value can be reserved and 16-byte chunks can be written whole. Not for loads of data that is known to be complete.
- **Load-and-prune:** an accumulator in TMEM that feeds a 2:4 sparse MMA as A, after the accuracy loss of dropping half its values has been measured and accepted.

## Things to remember

- **Each form needs a data condition first:** 8 values per 8 columns for the LUT, a reserved sentinel for reports, an accuracy budget for pruning.
- **The primary phase means the bytes arrived; the conditional phase means they were valid.** Retry on the first, consume on the second.
- **These are compile-level facts so far:** each new form compiles to one SASS instruction on Rubin and is rejected for GB200 and GB300; correctness and speed on hardware are still unmeasured.
