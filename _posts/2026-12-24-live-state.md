---
layout: post
title: "Keep Loop-Carried State Small So Warp Roles Do Not Spill"
author: "Pengcheng Li"
date: "2026-12-24"
description: "Why barrier addresses, phases and work-item coordinates spill in a persistent warp role, and four measured ways to shrink them: one barrier base, packed phase bits, role-local recomputation, and a loop tested at the top."
series: "Effective GPU Kernel Programming · Item 82"
---

*Effective GPU Kernel Programming · Item 82*

## The state that lives through the whole loop

A persistent warp role carries a few scalars from its first work item to its last: the SMEM addresses of its barriers, the phase of each barrier, the work item's coordinates, and the scheduler's stage. Each holds a register for the whole kernel, including the step where the role's math peaks. When the role is at its register budget, the compiler can spill these rarely used scalars instead of the tile data. They come back from the stack inside the hot loop, often right before a barrier wait, so a local-memory load sits on the hand-off between roles. The softmax warps of a sparse attention forward kernel on GB300 show the pattern. Their budget was 192 registers; one step peaked at 166 live, and only 6 registers stayed live across the whole step. The compiler spilled about 23 long-lived scalars and reloaded them every K tile. [Item 86](https://lpc0220.github.io/blog/register-donation/) gives a role more registers. This Item makes it need fewer.

## One base register for a role's barriers

The softmax role kept five barrier addresses, one register each, for the whole loop. Its barriers sit at fixed byte distances from each other, and a PTX address operand can be `[reg+immOff]`, with the offset a constant in the instruction. One base register then addresses all of them; the compiled arrive below reads `[R6+UR4+0x10]`. The six barriers of the step shared one register, and the kernel's 104-byte stack frame went to zero.

## Pack cold bits, recompute cheap values

`mbarrier.try_wait.parity` uses only the parity of its phase operand, bit 0. The other bits of the register that tracks the phase are free for state that changes rarely. In the same kernel with 64-token blocks, the scheduler's stage and phase, touched once per work item, live in bits 1 and 2 of the register that holds the softmax's score-barrier phase: add 2 per fetch.

Values computed before the role dispatch stay live in every role that uses them later. Recompute cheap ones inside the role that consumes them: from `%ctaid.x`, or by re-reading a value the prologue stored in SMEM, such as the TMEM base. A few integer instructions replace a register held through every role.

## Test the persistent loop at the top

Loop shape alone can decide what spills. `while (true) { body; fetch; if (!valid) break; }` and `while (id >= 0) { body; id = fetch(); }`, with the fetch returning −1 at the end, mean the same thing. At the register cap, the compiler kept the phase words in registers for the second form and spilled them for the first.

```cuda
// Kind k of the two tiles' barriers sits at bar[2 * k + tile], so kinds are 16 bytes apart.
constexpr int FULL_S = 0, EMPTY_S = 1;
template <int OFF>
__device__ __forceinline__ void arrive_at(uint32_t base) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0+%1];" :: "r"(base), "n"(OFF) : "memory");
}
template <int OFF>
__device__ __forceinline__ void wait_at(uint32_t base, uint32_t parity) {
  asm volatile("{ .reg .pred p;\n"
               "WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [%0+%2], %1;\n"
               "@!p bra WAIT; }" :: "r"(base), "r"(parity), "n"(OFF) : "memory");
}

__device__ int tiles_of(int item);
__device__ void softmax_step(int item, int k);
__device__ int next_item(uint32_t stage, uint32_t phase);  // -1 when no work is left
__device__ void softmax_role(uint64_t* bar, int tile) {
  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(bar + tile);  // one base for all kinds
  uint32_t ph = 0;  // bit 0: S phase; bits 1-2: scheduler stage and phase
  int item = blockIdx.x;
  while (item >= 0) {  // tested at the top; the fetch returns -1 at the end
    for (int k = 0; k < tiles_of(item); ++k) {
      wait_at<16 * FULL_S>(bars, ph & 1);
      softmax_step(item, k);
      arrive_at<16 * EMPTY_S>(bars);
      ph ^= 1;
    }
    item = next_item((ph >> 1) & 1, (ph >> 2) & 1);
    ph += 2;
  }
}
```

## Evidence

**Sparse attention forward on GB300,** 128-token blocks, 1 sequence, 8 heads, head dim 128, 25% of blocks selected, BF16, random inputs. Levers tried on the softmax spill, stack bytes:

| Change | Stack frame |
| --- | --- |
| None | 104 B (91 stack loads and stores) |
| Row sum in 2 accumulators | 120 B |
| Row sum in 4 accumulators | 72 B |
| 32-bit SMEM address for the final store | 88 B |
| Barriers as one base + immediate offsets | 0 B |

The correction role's 20 spill instructions also disappeared, although its code did not change; its peak went from 76 to 52 live registers. Outputs stayed bit-identical. Throughput, 2 passes ordered before, after, after, before, each run at least 1.5 s warm-up and 1.5 s timed. 524,288 tokens is left out: launches there were bimodal for an unrelated reason ([Item 121](https://lpc0220.github.io/blog/sparse-sweep-locality/)). The [profiling post](https://lpc0220.github.io/blog/profiling-gpu-kernels/) shows how the spill was found.

| Tokens | Before, TFLOPS | After, TFLOPS | Change |
| --- | --- | --- | --- |
| 4,096 | 961.6 | 1,050.6 | +9.3% |
| 8,192 | 1,218.4 | 1,274.6 | +4.6% |
| 16,384 | 1,260.6 | 1,315.3 | +4.3% |
| 32,768 | 1,393.0 | 1,448.8 | +4.0% |
| 65,536 | 1,418.3 | 1,468.2 | +3.5% |
| 131,072 | 1,440.4 | 1,493.8 | +3.7% |
| 262,144 | 1,441.4 | 1,500.2 | +4.1% |

**Loop shape, sparse attention backward on GB200,** 64-token blocks, 1 sequence, 8 heads, head dim 128, 25% of blocks selected, random inputs, compute warp at 128 registers:

| Work-item loop | Stack frame | Spill instructions | Throughput vs the `for` loop, 4K to 524K tokens |
| --- | --- | --- | --- |
| `for` loop | 8 B | 8 | baseline |
| `while (true)`, exit at the bottom | 64 B | 56 | −2.3% to −3.5% (32K: 798 → 770 TFLOPS) |
| `while (id >= 0)`, exit at the top | 8 B | 8 | −0.6% to +0.5% |

Each loop form was compared with the `for` loop in a separate A/B, at eight sizes. The spilled values were six barrier phase words and the scheduler's stage and phase, with a stack load and store around every barrier wait. Nesting the body in an `if`, inlining the fetch, and moving the declarations each left 56 to 60 spill instructions.

**Recomputed coordinates, multi-head sparse attention forward on GB200,** causal, 64 query heads sharing 8 KV heads, head dim 128, 128-token KV blocks, 131,072 tokens, 256 blocks selected per query token, random inputs. Four stack slots held work-item coordinates computed before the role dispatch. Recomputing them from `%ctaid.x` inside each role took the stack frame from 16 to 0 bytes and the stack loads and stores from 17 to 0, at 72 registers both times. The same change also rewrote the index loads and the output store, so its 2.96% runtime reduction (median of 5 interleaved pairs) is not attributed to the spill alone.

**A cold spill costs little.** The GB300 forward kernel with 64-token blocks, same shapes and inputs, spilled the softmax role's scheduler stage and phase: 4 stack loads and 2 stores per work item, none per K tile. Packing them into the phase register removed them. Together with a bounded epilogue unroll that removed the correction role's spill, the stack went from 16 to 0 bytes. Throughput moved −1.2% to +1.8% from 4,096 to 262,144 tokens, 2 passes each.

## When to use it

- **When a register-capped role spills** and the stack slots hold addresses, phases or coordinates rather than tile data.
- **When the reloads sit on the per-tile path,** next to barrier waits. A spill touched once per work item measured flat.
- **After any change to a role's control flow:** check the stack frame and the count of stack loads and stores before timing.

## Things to remember

- **Long-lived scalars are the usual spill.** In each case here, a role at its register budget spilled barrier addresses, phases or coordinates, not tile data.
- **Shrink the state, not just the step:** one barrier base with immediate offsets, spare bits of a live phase register, and recomputation inside the consuming role.
- **Write persistent loops tested at the top.** A bottom exit grew one backward kernel's spills from 8 to 56 instructions and cost 2.3% to 3.5%.
