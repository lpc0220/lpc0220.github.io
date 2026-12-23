---
layout: post
title: "Give Each Locality Domain Its Own Work and Its Own Memory"
author: "Pengcheng Li"
date: "2026-12-22"
description: "On a GPU with more than one locality domain, split the work by domain and allocate each part's data in that domain's memory; memory in the wrong domain cost up to 30%."
series: "Effective GPU Kernel Programming · Item 149"
---

*Effective GPU Kernel Programming · Item 149*

## What a locality domain is

A locality domain is a portion of a GPU that contains SMs and device memory. An SM reaches the memory of its own domain directly and the memory of another domain through the link between them. CUDA reports the domains; memory from `cudaMalloc` is not localized.

The Rubin GPU measured here exposed two domains, each guaranteed 100 SMs plus a few supplemental ones: 212 SMs in all, split 102 and 110, 108 and 104, or 100 and 112 on different GPUs. The CTAs of a cluster always ran in one domain.

## Split the work and the memory together

1. **Split the SMs.** Create one green context per domain from the SMs of that domain, including its supplemental SMs, and a stream in each.
2. **Split the memory.** Create one memory pool per domain and allocate each part's data from the pool of the domain that computes it.
3. **Split the work.** For a GEMM, give each domain a contiguous range of output rows, sized by its SM count. Put those rows of A, their scales, and the matching rows of D in the domain's memory, and give each domain its own copy of B.

```cpp
int domains = 0;
cudaDeviceGetAttribute(&domains, cudaDevAttrLocalityDomainCount, device);

cudaDevResource all_sms;
cudaDeviceGetDevResource(device, &all_sms, cudaDevResourceTypeSm);
std::vector<cudaDevSmResourceGroupParams> groups(domains);
std::vector<cudaDevResource> sms(domains);
for (int d = 0; d < domains; ++d) {
  groups[d] = {};
  groups[d].flags = cudaDevSmResourceGroupLocalityDomainId |
                    cudaDevSmResourceGroupLocalityDomainSupplementalSms;
  groups[d].localityDomainId = d;               // smCount 0: take every SM of the domain
}
cudaDevSmResourceSplit(sms.data(), domains, &all_sms, nullptr, 0, groups.data());

std::vector<cudaExecutionContext_t> context(domains);
std::vector<cudaStream_t> stream(domains);
std::vector<cudaMemPool_t> pool(domains);
for (int d = 0; d < domains; ++d) {
  cudaDevResourceDesc_t desc;
  cudaDevResourceGenerateDesc(&desc, &sms[d], 1);
  cudaGreenCtxCreate(&context[d], desc, device, 0);
  cudaExecutionCtxStreamCreate(&stream[d], context[d], cudaStreamDefault, 0);

  cudaMemPoolProps props = {};
  props.allocType = cudaMemAllocationTypePinned;
  props.location.type = cudaMemLocationTypeDeviceLocalityDomain;
  props.location.localized.deviceId = device;
  props.location.localized.localityDomainId = d;
  cudaMemPoolCreate(&pool[d], &props);
}
// Domain d: allocate its rows of A and D, its A scales, and a copy of B and its scales
// from pool[d] with cudaMallocFromPoolAsync, then launch its part of the GEMM on stream[d].
```

The kernel itself does not change; each launch gets tensor maps that point at its domain's buffers.

## Evidence

NVFP4 GEMM on a Rubin GPU with 212 SMs, constant inputs, so the clock held at 2,412 MHz. Each row uses one green context per domain with the same split of the work; only the memory placement changes:

- **Local:** each domain's data in its own memory.
- **Interleaved:** each allocation spread across both domains.
- **Crossed:** each domain's data in the other domain's memory.
- **One grid:** a single launch over all SMs with ordinary memory, for reference.

TFLOPS, 2 runs each:

| M × N × K | One grid | Local | Interleaved | Crossed |
| --- | --- | --- | --- | --- |
| 27,136 × 4,096 × 131,072 | 27,482.6 | 26,767.0 | 24,989.8 (−6.6%) | 22,633.8 (−15.4%) |
| 27,136 × 4,096 × 65,536 | 27,860.6 | 27,639.2 | 27,351.9 (−1.0%) | 24,368.7 (−11.8%) |
| 27,136 × 1,024 × 65,536 | 23,521.9 | 25,777.8 | 24,522.5 (−4.9%) | 18,148.8 (−29.6%) |

Percentages are against Local. The first two rows ran on one GPU and the third on another.

- **Memory in the wrong domain is expensive.** On the same SMs with the same work, crossed placement lost 12% to 30% and interleaved placement 1% to 7%.
- **The split pays when the operands do not stay in L2.** At N = 4,096 each row of A is reused across 4,096 output columns, and the split with local memory came within 3% of one grid. At N = 1,024 the GEMM reads four times as many A bytes per FLOP, and the split with local memory beat one grid by 9.6%.

With random inputs, which run at the power limit, local placement against one grid ranged from −3% to +6% on two other shapes.

## When to use it

- **On a GPU that reports more than one locality domain,** for kernels that read more operand bytes than L2 can hold.
- **Split compute and memory together.** A domain's SMs reading another domain's memory lost up to 30%; the CUDA guide also notes that localizing only one of the two typically does not help.
- **Size each domain's share by its SM count,** which differs between GPUs of the same model.

## Things to remember

- **Each locality domain has its own SMs and memory;** keep each domain's work on its SMs and its data in its memory.
- **Crossed placement cost 12% to 30%** on the same SMs; local placement beat one grid by 9.6% when the GEMM read many bytes per FLOP.
