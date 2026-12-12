# Q-mini Max Performance and Energy Architecture

**Objective:** make the same integrated Brain fast, predictable and efficient on real hardware. “Fast” must mean measured user-visible latency and throughput, not just fewer theoretical operations.

## 1. Do not copy biological bottlenecks

The human brain is an extraordinary adaptive system, but it is not a perfect blueprint. It is shaped by biological constraints, noisy electrochemical signaling, finite metabolic supply, wiring distance, development and evolutionary trade-offs. The often-cited estimate is that the brain uses about 20% of resting body energy despite being roughly 2% of body mass. A substantial share of neural energy supports signaling and synaptic activity. This does not prove that humans simply “lost unused intelligence” due to low energy; that is too simple an evolutionary explanation.

Q-mini Max should borrow useful principles—hierarchy, recurrent feedback, distributed specialization, sparse activity, predictive processing, plasticity and memory—while deliberately avoiding fixed biological limitations where digital hardware offers a better option.

## 2. One model, two execution regimes

These are runtime policies over one parameterized model, not separate autonomous agents:

### Fast Path
- Fixed-shape, fused and vectorized kernels for the latency-critical path.
- Low-precision / quantized inference where measured quality remains acceptable.
- Reuse recurrent state and hot memory; avoid repeated encoding and host-device copies.
- Minimize synchronization barriers and small kernel launches.
- Use optimized dense kernels when sparse dispatch overhead would be slower.

### Adaptive Path
- Activate optional depth, memory, retrieval and planner compute only when uncertainty or task complexity justifies it.
- Early-exit easy inputs after a calibrated confidence / residual test.
- Route only selected tokens or features to expensive modules when routing overhead is lower than the saved compute.
- Use top-k retrieval with bounded candidate counts and exact reranking.
- Enforce hard budgets for depth, candidate rollouts, memory reads and tool proposals.

The scheduler must be measured: dynamic sparsity can reduce arithmetic but may reduce GPU/TPU utilization or increase latency. Never assume conditional execution is automatically faster.

## 3. Architecture priorities for speed

1. **Causal recurrent core:** keep per-token state compact and explicit. Compare sequential recurrence with a parallel/chunked affine-scan implementation. The sequential reference remains the correctness oracle; a scan kernel is accepted only after numerical and causal parity tests.
2. **Locality-first memory:** keep frequently used state close to compute. Separate fast working state, bounded episodic cache and external archival storage. Avoid synchronous retrieval from slow external storage in the token-critical path.
3. **Selective workspace:** use a fixed-capacity workspace and sparse broadcasts rather than all-to-all traffic. Measure contention and interference as workspace capacity changes.
4. **Conditional depth:** support bounded extra refinement for hard inputs and shallow paths for easy inputs, with calibration and worst-case latency limits.
5. **Kernel fusion and layout:** fuse normalization, gates, quantize/dequantize and recurrent update where mathematically safe; co-design tensor layout with device memory access.
6. **Precision tiers:** compare BF16/FP16/FP32 for training and INT8/INT4/five-symbol formats for inference. Keep accumulation precision and numerical safeguards explicit.
7. **Asynchronous pipeline:** overlap input preparation, transfers and independent encoders where supported. Do not introduce hidden state races or unmeasured buffering.
8. **Compilation and caching:** use graph capture / compilation / prepacking only when warm-up, cache size and compilation time are reported separately.

## 4. CPU, GPU, TPU and neuromorphic strategy

- **CPU:** correctness oracle, model construction, data validation, packaging, deterministic inference baseline and low-volume deployment. Optimize vectorization and cache locality.
- **GPU:** primary high-throughput training and batched inference path. Profile occupancy, memory bandwidth, launch overhead, fused kernels and batch/sequence shapes.
- **TPU:** add only through a backend that passes recurrence, scan, gradient, checkpoint-resume and deterministic-evaluation tests. Do not claim TPU support merely because PyTorch can install.
- **Neuromorphic / event-driven hardware:** a later research backend for sparse event streams and low-power workloads. It must compare equivalent task quality, I/O, host overhead and full-system energy against GPU/CPU baselines.

A single code path is not expected to be optimal on all devices. Keep mathematical contracts shared while allowing device-specific kernels.

## 5. Mandatory performance scoreboard

Report at least:

| Metric | Required reporting |
|---|---|
| Time to first token | cold and warm, p50 / p95 |
| Decode latency | per-token p50 / p95 at specified batch and context |
| Throughput | tokens/s and sequences/s; batch size and sequence length |
| Training throughput | supervised tokens/s, step time and data-loader wait |
| Energy | joules/request and joules/token where measurement hardware permits |
| Memory | peak host RAM, peak VRAM/HBM, recurrent state and cache bytes |
| Model size | parameter count, checkpoint bytes and quantized payload bytes |
| Quality | held-out loss/task metrics, calibration and matched baseline delta |
| Reliability | numerical failures, OOM rate, resume correctness and worst-case latency |

Record hardware model, driver/runtime, compiler, precision, clock/power policy, software versions, seeds, model/config/data fingerprints and exact commands. Report cold-start separately from steady state. A benchmark without hardware metadata is not a comparable speed claim.

## 6. Optimize the whole system, not just matrix arithmetic

Measure data movement, tokenization, routing, memory reads, host-device transfers, kernel launches, synchronization, checkpointing and output serialization. A faster arithmetic kernel may make the overall assistant slower if it increases memory traffic or launch overhead.

The five-symbol QZ1 codebook and alternate EVO codebook remain different versioned formats. Quantized storage estimates must not be confused with full runtime memory. Discrete weights may permit add/sub/shift implementations for selected layers; gates, normalization and other operations may still multiply.

## 7. Performance gates for EVO-Core 50M

Before architecture freeze:
- define two target profiles (low-latency interactive and high-throughput batch);
- choose representative CPU and accelerator hardware;
- establish a small verified baseline and full-system profiler trace;
- allocate parameter, activation, state and workspace budgets;
- define target p50/p95 latency, throughput and memory ceilings as measurable goals;
- add regression benchmarks to CI where stable.

No speed target is declared achieved until a reproducible benchmark passes at equal quality and a matched configuration. “Fastest in the world” is not a project status; it must never appear as a result without a credible comparative benchmark.

## 8. References

- [Non-signalling energy use in the brain](https://pmc.ncbi.nlm.nih.gov/articles/PMC4560575/), *The Journal of Physiology*.
- [Brain energy metabolism: A roadmap for future research](https://onlinelibrary.wiley.com/doi/10.1111/jnc.16032).
- [Balancing Flexibility and Interference in Working Memory](https://www.annualreviews.org/content/journals/10.1146/annurev-vision-100419-104831), *Annual Review of Vision Science*.
- Kudithipudi et al. (2025), [Neuromorphic computing at scale](https://www.nature.com/articles/s41586-024-08253-8), *Nature*.
- [Conditional computation in neural networks: Principles and research trends](https://arxiv.org/abs/2403.07965).
