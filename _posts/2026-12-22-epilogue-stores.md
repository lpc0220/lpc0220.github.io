---
layout: post
title: "Pipeline the Epilogue Stores: Two Buffers, and One Chain per Warp When Stores Pace the MMA"
author: "Pengcheng Li"
date: "2026-12-22"
description: "How a Blackwell GEMM epilogue moves the accumulator from TMEM to GMEM through SMEM and TMA stores, who must wait before a buffer is reused, and when each warp should run its own store chain."
series: "Effective GPU Kernel Programming · Item 27"
---

*Effective GPU Kernel Programming · Item 27*

## The path of one strip

The epilogue drains the accumulator in strips of a few columns. For each strip, 128 epilogue threads (four warps, one output row per thread) do:

1. **Load** the strip from TMEM with `tcgen05.ld`, then `tcgen05.wait::ld`.
2. **Convert** FP32 pairs to BF16 pairs and **write** them to an SMEM buffer, in the swizzled layout the TMA store reads.
3. **Fence** with `fence.proxy.async.shared::cta`, because the TMA engine reads SMEM through the async proxy, and **synchronize** the 128 threads.
4. One thread **issues** the TMA store of the buffer and commits it as a bulk group.

The writes go through SMEM because rows sit on lanes: each thread holds one row, so direct global stores from the threads scatter across 32 rows per instruction. On GB200, writing straight to GMEM from the threads was 43% slower than staging in SMEM. Writing the staging buffer with `stmatrix` instead of indexed scalar stores, into the same swizzled layout, gained 12.2% in an FP16 GEMM whose epilogue was not overlapped with the next tile.

## Two buffers, and the wait belongs to the issuing thread

With one buffer, the threads wait for each store to finish reading SMEM before they write the next strip. With two, they write one buffer while the TMA engine reads the other. Before reusing a buffer, the store issued two strips earlier must have finished reading it: `cp.async.bulk.wait_group.read 1` waits for that, and ignores the slower writes to GMEM.

Bulk groups belong to the thread that committed them. In the other threads, the same `wait_group` has nothing to wait for and returns at once. So only the issuing thread waits, and a barrier then holds every writer until it has:

```cuda
// 128 epilogue threads; thread t writes output row t of each strip. TMA box: 128 rows x COLS columns.
constexpr int BUFS = 2;
for (int s = 0; s < strips; ++s) {
  const uint32_t buf = smem_d + (s % BUFS) * buf_bytes;
  float v[COLS];
  load_accumulator_strip(v, tmem_acc, s);   // tcgen05.ld, then tcgen05.wait::ld
  if (s >= BUFS) {                          // the store issued BUFS strips ago must have read buf
    if (is_issuer) asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(BUFS - 1) : "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
  }
  stage_row(buf, threadIdx.x, v);           // BF16 pairs, swizzled 16-byte SMEM stores
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (is_issuer) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, { %1, %2 }], [%3];"
                 :: "l"(tmap_d), "r"(n0 + s * COLS), "r"(m0), "r"(buf) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
}
if (is_issuer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
```

A GB200 GEMM first had every thread call the wait itself. The 127 threads with no groups ran ahead and overwrote a buffer that the TMA engine was still reading. It showed up only with strips of 32 columns or fewer and more than one tile per CTA, and only in the first tile; the drain at the end of the last tile hid it there. Inputs whose expected outputs differ from strip to strip exposed it.

More buffers did not help. On GB200, an FP4 GEMM with four buffers was 2.3% and 4.3% slower than with two: more stores in flight competed with the operand loads. Giving each buffer its own chain in a different lane was 12% to 16% slower: each chain then holds one store and waits for its full completion before reusing the buffer, while a single chain with `wait_group.read 1` keeps a store in flight.

## One chain per warp when the stores pace the MMA

With one chain, every strip costs two 128-thread barriers, and a single thread issues all the stores. When the MMAs of a tile are short, that path becomes the limit. In an FP4 GEMM on GB200 with K = 2,048, a tile's MMAs took 1.016 µs and its store path about 1.1 µs.

Splitting the chain by warp removes the barriers. Each warp owns the 32 rows it holds in TMEM, writes its own slice of each buffer, and issues and waits for its own 32-row TMA stores from one lane. The barriers become `__syncwarp`, and the TMA box is 32 rows high. Each warp moves at its own pace, so anything the barriers used to keep in step needs its own synchronization: in that GEMM, one warp released a shared scheduler slot before the other warps had read it, and the kernel hung.

Four chains issue four times the stores. With long K, the MMA hides the epilogue anyway, and the extra stores compete with the operand loads.

## Evidence

**Double buffering on GB200:** FP16 GEMM 4,864 × 4,096 × 7,168, 256 × 256 two-CTA tiles: 1,540 TFLOPS with one buffer, 1,566 with two (+1.7%).

**One chain per warp, FP4 GEMM on GB200,** 256 × 128 two-CTA tiles, K = 2,048, % of peak:

| M × N × K | One chain | One chain per warp |
| --- | --- | --- |
| 14,080 × 5,120 × 2,048 | 69.0 | 73.8 |
| 14,080 × 128 × 2,048 | 18.2 | 19.4 |
| 30,720 × 128 × 2,048 | 26.1 | 26.6 |
| 30,720 × 5,120 × 2,048 | 71.3 | 71.5 |

With 256 × 256 tiles and deep K, per-warp chains lost about half a point, and those kept the single chain.

**One chain per warp, FP4 GEMM on a Rubin GPU,** M 30,976, N 4,096, 256 × 256 tiles, 16-column BF16 strips, median of 4 paired runs:

| K | Constant inputs | Random inputs |
| --- | --- | --- |
| 256 | +7.2% | +7.9% |
| 512 | +12.2% | +12.3% |
| 1,024 | +7.6% | +4.3% |
| 2,048 | +1.5% | +0.9% |
| 4,096 to 30,720 | −0.2% to −1.8% | −0.03% to −0.7% |

## When to use it

- **Always stage through SMEM** and store with TMA; write the staging buffer in the swizzled layout the TMA box reads.
- **Two buffers.** Wait with `wait_group.read` in the issuing thread, then a barrier, before anyone writes the buffer.
- **One chain per warp** when the epilogue of a tile takes about as long as its MMAs: short K, or narrow tiles. Keep one chain at long K.

## Things to remember

- **Only the thread that committed a bulk group can wait for it;** the other writers wait at a barrier after it.
- **Two buffers are enough:** +1.7% over one on GB200; four were slower.
- **Per-warp store chains pay when stores pace the MMA:** up to +12% on Rubin and +4.8 points on GB200 at short K, a small loss at long K.
