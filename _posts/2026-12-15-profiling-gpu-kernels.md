---
layout: post
title: "Profiling GPU Kernels: From Hardware Evidence to Code"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Using Nsight Compute, SASS attribution, and warp timelines to turn performance symptoms into concrete kernel changes."
series: "Effective GPU Kernel Programming · 01"
---

*Effective GPU Kernel Programming · 01*

A GPU kernel can execute fewer instructions and still run slower. A warp can spend most of its time waiting without being the cause of the slowdown. Even a detailed trace can reverse the apparent winner between two implementations.

These are situations we encountered while developing GEMM and attention kernels on Blackwell. The useful question was rarely just *where is time spent?* It was *which dependency prevents the next useful operation from proceeding, and what code creates it?*

This first article in **Effective GPU Kernel Programming** describes how we answer that question. We combine runtime counters, the instructions that actually execute, and warp-level timelines. Examples come from our kernel development logs; the capture commands use Nsight Compute and IKET.

## Three views of the same kernel

In a warp-specialized kernel, different warps load operands, issue matrix operations, compute softmax, drain accumulators, or acquire work. Their activities overlap. A kernel-wide utilization number combines these roles and can hide the dependency limiting progress.

We use three complementary views:

| Question | Tool | Evidence |
| --- | --- | --- |
| What executes, and where are the runtime symptoms? | Nsight Compute (NCU) | Memory traffic, execution counts, sampled stalls, and resource utilization |
| Which role and code produced those instructions? | Disassembly and our SASS attribution tools | Register dependencies, spills, uniform arithmetic, and role ownership |
| How do producers and consumers progress together? | IKET and our WARP_PROF | Compute/wait intervals, buffer handoffs, and skew between work items |

For example, a long MMA-warp wait does not immediately justify optimizing the wait instruction. The load warp may be delivering operands late, softmax may not have published probabilities, or the epilogue may still own an accumulator buffer. Follow the blocked dependency to its producer before choosing a transformation.

## Read NCU evidence at the instruction that consumes a result

Start with one representative launch and collect the sections needed for the current question. Expand the capture when the first report leaves something unresolved. NCU may replay a kernel to collect metrics; replay, cache control, and collection overhead can change the execution being observed. Its [profiling guide][ncu-guide] explains these mechanisms.

For example, capture a selected launch and inspect its report:

```bash
ncu --set detailed -k 'regex:my_kernel' -s 5 -c 1 \
  -o kernel.ncu-rep ./build/kernel

ncu --import kernel.ncu-rep --page details
ncu-ui kernel.ncu-rep
```

Here `./build/kernel` and `my_kernel` are placeholders. Choose the matching launch deliberately; skipping five launches is not a prescription for sufficient warmup. The [NCU CLI guide][ncu-cli] documents launch filtering, section selection, and report export. In the UI, correlate source and SASS with the collected execution and stall data; our automation reads the same report through NCU's Python interface.

Keep three distinctions explicit:

- **Static instructions versus dynamic execution.** One spill-load instruction inside a loop can execute many times. Removing ten cold instructions can matter less than removing one hot reload.
- **Stall samples versus elapsed cycles.** A sampled PC identifies where a warp was observed waiting. Its sample count is not a direct duration or a prediction of removable runtime.
- **Latency versus issue throughput.** A dependency chain may need independent work between a producer and its first consumer. A saturated execution pipe instead needs fewer operations on that pipe or work moved elsewhere.

Also read each metric's denominator. An L2 read hit rate and an L2 reduction hit rate describe different request populations. Neither alone establishes the cache behavior of the entire kernel. Use the [NCU metric reference][ncu-guide] to check what each collected metric counts before drawing a conclusion from it.

## Map the instructions back to warp roles

Compile the optimized kernel with `-lineinfo` and keep its matching binary and source. PTX expresses the proposed operations; SASS shows the compiled instructions, register choices, and scheduling that execute.

A source line is useful attribution, but it is not a reliable warp-role identifier. Several roles can call the same inline barrier helper, and compiler transformations can move instructions away from their apparent source region. Our `sass_attrib.py` partitions the compiled control-flow graph around the warp dispatch, then assigns role names. `sass_warp.py` also supports focused inspection and comparisons between binaries.

The standard [CUDA binary utilities][binary-tools] provide the disassembly:

```bash
cuobjdump --dump-sass ./build/kernel > kernel.sass
```

In NCU's source view, inspect the producer and consumer registers around a sampled instruction. Our additional CFG attribution follows each warp-dispatch branch to identify which role owns the code. Keep physical warps and logical roles separate: several warps may execute one shared role body.

### Example: six barrier pointers became one base

One VSA build on GB300 had a **104-byte stack frame and 91 static `LDL`/`STL` instructions**. The expensive state was not just the numerical tile. Several barrier addresses remained live through a register-heavy softmax step and were repeatedly reloaded.

The change represented those addresses as **one shared-memory base plus immediate offsets**, rather than keeping separate pointers live. The resulting SASS used base-plus-offset barrier operands. The stack frame and static spill-access count both fell to zero. At sequence length 4096, recorded throughput rose from **961.6 to 1050.6 TFLOP/s**, a **9.3% improvement**. The comparison used BF16 inputs, batch 1, eight heads, head dimension 128, 128-token blocks, and 25% selected-block density. The validated outputs remained bit-identical.

The lesson is specific: address state can be the part that spills when arithmetic results dominate the live range. Reducing that state can preserve the numerical computation while removing traffic from the handoff path.

## Trace handoffs, not just source regions

[IKET (In-Kernel Event Tracing)][iket-guide] provides device-side markers and trace export. Our WARP_PROF records selected warp events into private buffers and exports timelines and statistics. We place markers around useful operations, waits, and work-item boundaries, then interpret them against the kernel's producer/consumer protocol.

For an already IKET-instrumented binary, a single-cluster capture is:

```bash
run-iket --output-dir ./iket_output --clobber \
  profile --enabled-cluster 0,0,0 --postprocess all -- ./kernel_iket
```

The workload controls how many launches it executes. Open the resulting Perfetto trace to inspect the recorded regions. Run NCU and IKET captures separately; the [IKET guide][iket-guide] documents the profiling-resource conflicts. Our WARP_PROF backend provides another route to per-warp traces, with explicit control over local-cycle versus global-timer capture.

An asynchronous issue needs particular care:

```cpp
mark(TMA_ISSUE);
issue_tma_copy(...);       // returns before the transfer completes

// In the consuming warp:
mark(WAIT_BEGIN);
wait_for_full_stage(...);
mark(WAIT_END);
consume_tile(...);
```

This is illustrative pseudocode. The producer marker does not timestamp transfer completion. If the consumer genuinely blocks on that transfer's completion barrier, the wait brackets when completion became observable. If the wait returns immediately, the transfer may have completed much earlier. The same distinction applies to asynchronously issued MMA work.

![A conceptual producer/consumer timeline distinguishing issue, independent work, and the consumer wait.](/assets/images/profiling-gpu-kernels/profiling-async.svg)

*Illustration, not a measured trace. Software markers show issue and consumer progress; they do not directly observe the hardware completion event.*

Choose the clock and capture window for the question. WARP_PROF's `%clock64` mode gives local cycle timing; counters on different SMs cannot simply be placed on one shared axis. For cross-SM comparisons we use `%globaltimer`. Its observed granularity in our Blackwell captures was approximately **32 ns**, so short intervals are quantized. That observation is not a portable timer-resolution guarantee; the [PTX ISA][ptx-timers] defines the underlying timer registers.

Record only the required CTAs, roles, and steady-state window. Check event counts for truncation before interpreting missing activity. Match producer and consumer events by buffer stage and generation: adjacent-looking events on a timeline need not refer to the same tile. This bookkeeping belongs in the trace exporter, so that a visual arrow represents a specific handoff rather than a guessed relationship.

### Example: the sampled copy was waiting for a load

In an MSA epilogue, NCU recorded **32,404 dependency-stall samples** at a register-copy instruction consuming a shared-memory load. Deleting the copy alone would not explain the dependency: its input still had to arrive.

The revision issued the lookahead shared-memory loads **before the tensor-memory load** and wrote directly into the registers for the next entry. This removed the intermediate copy and gave the shared-memory result more time to arrive before use. The complete candidate reduced median paired runtime by **1.24%**, measured with five same-GPU A/B pairs. This was a complete MSA candidate change; the percentage should not be attributed to deleting one copy instruction in isolation.

Here profiling led to a concrete scheduling change: move a producer earlier, use independent work to cover its latency, and remove an unnecessary intermediate dependency.

## Check whether tracing changed the behavior

Private event buffers avoid contention between writers, but recording events still adds stores, instructions, and register lifetimes. Those additions can change the overlap being investigated.

One FMHA experiment compared a softmax-throttling option:

| Build | Throttle on (TFLOP/s) | Throttle off (TFLOP/s) |
| --- | ---: | ---: |
| Clean | 1836.7 | 1797.8 |
| WARP_PROF instrumented | 883.6 | 1203.8 |

The clean build favored throttling by about **2.2%**. The traced build favored disabling it by about **36%**. Identical instrumentation did not impose identical overhead: it disrupted the phase relationship responsible for the optimization. We recorded these values while investigating the overlap between the two softmax warp groups.

Use the trace to investigate ordering and dependencies, and check its perturbation against the clean build. Sparse markers and shorter captures can reduce the disturbance. Establish the final performance result with clean binaries; the [measurement article][measurement] covers that procedure in detail.

## What to remember

NCU locates runtime symptoms. SASS attribution connects them to instructions and warp roles. Warp timelines reveal the handoffs that aggregate counters cannot explain. Together, they let us turn a symptom into a testable code change—shorter address lifetimes, earlier loads, a different instruction sequence, or a revised buffer handoff—and verify its effect in the executable.

[ncu-guide]: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
[iket-guide]: https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/iket_profiling.html
[ptx-timers]: https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-clock64
[ncu-cli]: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
[binary-tools]: https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
[measurement]: https://lpc0220.github.io/blog/fair-gpu-kernel-measurement/
