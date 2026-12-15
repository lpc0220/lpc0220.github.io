---
layout: post
title: "Measuring GPU Kernel Performance Fairly"
author: "Pengcheng Li"
date: "2026-12-15"
description: "Compare the same work under matched conditions: timing boundaries, inputs, CUDA graphs, cache state, and paired GPU measurements."
series: "Effective GPU Kernel Programming · 02"
---

*Effective GPU Kernel Programming · 02*

A performance improvement should survive a change in measurement order, another run of the same workload, and a check that both implementations actually perform the same operation. That sounds straightforward. In practice, a missing preprocessing step, a warm cache, or the first launch of a CUDA graph can produce a convincing result without any improvement to the kernel.

This second article in **Effective GPU Kernel Programming** describes how we make comparisons fair. The [first article][profiling] explains how profiling leads to code changes. Here, the question is whether the resulting implementation is actually faster under the conditions we intend to report.

## Define the operation before starting the timer

Comparing two main kernels is not necessarily comparing two implementations of an operation. One may require a transpose, packing pass, sparse-index conversion, or reduction of partial outputs that the other performs internally.

Choose the input and output boundary first. Then time everything each implementation needs between those boundaries:

| Work | Treatment |
| --- | --- |
| Compilation, allocation, and reference calculation | Outside a steady-state execution measurement; report separately if startup matters |
| Packing or metadata generation required for each invocation | Inside the operation's timing boundary |
| Preparation reused across many invocations | State the reuse assumption and report its cost or amortization |
| Partial-result merging, output conversion, or postprocessing | Inside when required to produce the agreed output |

For example, one sparse-attention backward experiment sorted GPU-produced work counts on the CPU. The main kernel benefited from the new order, but its GPU event window omitted the device-to-host copy, CPU sort, and remap upload. We later moved ordering into device preprocessing and included it in the operation's GPU window. Those are different measurements, even if the main kernel is unchanged.

A kernel-only result can still be useful. Label its input representation and excluded preparation explicitly. For a host-inclusive result, use synchronized wall-clock timing around the complete operation; GPU events alone do not account for CPU work outside their interval.

## Match the inputs and the numerical contract

Use the same logical tensors, shapes, selection indices, masks, and initial state. A shared seed is helpful, but saving or sharing the actual inputs is stronger: generators and tensor layouts can differ between implementations.

Precision is part of the comparison. Match input/output types, accumulation accuracy, and the required error tolerance. Validate the same binary and execution path that will be timed. A diagnostic mode that skips a matrix product is not an optimization result.

Sparse inputs require particular care. At sequence length 131072 with 128-token KV blocks, an implementation processing 32 selected blocks is doing different work from one processing 256. Match the actual selections and causal semantics. If a baseline needs multiple launches to cover the larger selection, include the required merging.

**Input values can also change performance.** In one GB200 BF16 attention experiment, the same executable and shape—batch 1, sequence length 75600, 32 heads, head dimension 128—produced:

| Input fill | Throughput (TFLOP/s) | Observed SM clock (MHz) |
| --- | ---: | ---: |
| All ones | 2222 | 2062 |
| Deterministic values from −3 through 3 | 1690 | approximately 1530–1620 |

The experiment used a configured 1200 W power limit. Input-dependent switching activity affected the operating point; attention's data-dependent rescaling can also change the executed work. The table is not an isolated measurement of either mechanism. It demonstrates why changing the fill is not a controlled comparison of two implementations.

Constant inputs can be useful for a narrowly defined microbenchmark. Application-performance claims need representative, matched inputs. Record the distribution, magnitude, and sparsity pattern alongside the seed.

## Time completed GPU work

A CPU timer around an asynchronous launch mainly observes submission unless completion is synchronized. For device execution, place CUDA events in the stream containing the work and wait for the stop event before reading the duration. The [CUDA timing guide][cuda-timing] describes this mechanism.

The following sketch measures a batch of complete operations. Buffers, events, and other resources already exist; `run_operation` enqueues the agreed work on `stream`.

```cpp
// Warmup and any state preparation happen before this interval.
cudaEventRecord(begin, stream);
for (int i = 0; i < repetitions; ++i) {
    run_operation(stream, buffers[i % buffer_count]);
}
cudaEventRecord(end, stream);
cudaEventSynchronize(end);

float batch_ms = 0;
cudaEventElapsedTime(&batch_ms, begin, end);
double us_per_operation = 1000.0 * batch_ms / repetitions;
```

Error checking is omitted here. If work spans several streams, the stop event must depend on completion in all of them. Avoid unrelated work on the measured GPU during an isolated-kernel comparison. Use optimized, uninstrumented builds for final measurements, and collect profiler or tracing runs separately.

This gives an average over the batch, not a distribution of individual request latencies. Host launch gaps can still enter the interval. For very short kernels, graph replay can reduce submission gaps; compare both implementations under the same launch model and distinguish sustained throughput from isolated-request latency.

## Warm the executable graph, not just the kernel

Warming up individual launches does not warm a newly instantiated executable graph. In one decode experiment, we measured the same binary at batch 1 and KV length 1024 using a graph containing 200 kernel nodes:

| Measurement setup | Reported time per kernel, amortized over the graph (µs) |
| --- | ---: |
| First graph launch, with events outside the graph | 3.71–3.89 |
| Replay once, then measure the next launch | 3.527–3.542 |
| Explicit graph upload, then measure the first launch | 3.526–3.542 |

The approximately 0.3 µs difference was a measurement-path cost. There was no kernel optimization between these runs. Moving events inside the graph changed which costs the interval included, another reason to keep event placement consistent.

For a steady-state graph benchmark, replay the actual executable graph before timing it, or explicitly upload it and wait for that upload to complete. CUDA's [graph documentation][cuda-graphs] describes graph setup and execution. Cold-start latency is also a valid target; measure and label it separately.

Warmup must also establish the intended operating state. A fixed number of launches can mean milliseconds for one workload and seconds for another. Observe clocks and temperature over a sufficient duration, and keep the warmup/rest schedule consistent across implementations.

## Choose a cache regime deliberately

Repeatedly reading the same buffers may keep inputs in L2. That can represent an application with reused weights, or it can overstate performance for a streaming workload. Neither a warm-cache result nor a cold-cache result answers every question.

For streaming measurements, preallocate a rotating pool and change addresses between invocations. Make the accessed footprint large enough to discourage retention, and verify the resulting traffic rather than assuming that a particular buffer count guarantees cold data. If weights are intentionally reused, state that policy instead of evicting them just to make everything cold.

Keep the address schedule and declared cache conditions matched. When using CUDA graphs, capture the intended buffer choices; replaying one graph with fixed addresses does not implement rotation automatically. NVIDIA's [GEMM measurement guidelines][cutlass-measurement] discuss buffer rotation and hardware-state monitoring.

Cache reuse inside one invocation is different from reuse left by a previous invocation. A cache flush before a launch does not remove locality created by cooperating CTAs during the launch. Conversely, a profiler's cache controls can change the regime being investigated; inspect profiler settings before comparing its numbers with clean execution.

## Compare nearby in time, on the same GPU

Running every baseline measurement first and every candidate measurement later makes clock or temperature drift look like a code effect. Interleave independent measurement batches on the same GPU, for example:

```text
baseline → candidate → candidate → baseline
```

Reestablish the declared cache and input-state conditions for each sample. Interleaving alone does not make them equivalent. For in-place kernels and recurrent-state updates, use fresh state per repetition or define repeated updates as the workload. Handle the chosen behavior identically for both implementations.

Record actual clocks, power, temperature, and the device identity. A requested clock lock is not proof that the GPU sustained that frequency. With a fixed power budget, a genuine optimization may itself change the achieved clock; record that outcome rather than silently normalizing it away. When moving to another GPU, remeasure the baseline there instead of comparing with a historical time from another device.

Longer runs can expose behavior that a short burst misses. In one long-sequence GB300 VSA case, the same binary produced launches near 230 ms or around 300–345 ms. Investigation connected the modes to drift between CTAs' KV sweeps and the resulting L2 reuse. Selecting the fastest launch would have hidden the instability.

Retain the samples. Report a defined statistic—such as the median of batch-average runtimes—plus variation. If there are distinct modes, show them instead of reducing everything to one error bar. A small claimed improvement should repeat across independently measured pairs. After searching many candidates, remeasure the selected winner in a fresh comparison so that an unusually favorable sample does not become the final result.

## Report latency alongside useful throughput

For the same workload, `speedup = baseline_time / candidate_time`. Useful TFLOP/s can make a scaling plot easier to read, but both implementations need the same work-count convention.

For GEMM, state the dimensions and multiply-add counting convention. For sparse attention, count selected, causally valid query/key pairs across the appropriate query heads, not the equivalent dense matrix or padded tiles. If softmax and merging are timed but excluded from the FLOP count, say so. Useful-work throughput is not necessarily hardware instruction throughput or directly comparable with a tensor-core peak.

Keep enough information to reproduce the comparison: workload and inputs, correctness tolerance, timed boundary, launch model, cache policy, GPU and software versions, operating state, repetitions, summary statistic, and raw samples. Identify any adapted baseline or unsupported cases.

**A fair speedup is a reduction in the time needed to produce the same required result under matched conditions.** Profiling explains a possible improvement; a controlled measurement establishes whether it holds.

[profiling]: https://lpc0220.github.io/blog/profiling-gpu-kernels/
[cuda-timing]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing
[cuda-graphs]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
[cutlass-measurement]: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html
