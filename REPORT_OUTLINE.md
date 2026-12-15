# Report outline — fill in with your own words, then export as report.pdf

> The brief requires a 3–5 page PDF **written and typed by the team in
> its own words**, with AI-assisted coding disclosed. Use this outline
> as a checklist; replace every TODO with your own writing based on
> your actual Colab T4 runs. Do not paste AI-generated narrative.

## 1. Hypothesis (what trade-off, what you expected on each workload)

- TODO: In 3–4 sentences, state the tension between TTFT and streaming
  gaps, and what you predicted batched decode + decode-aware chunking
  would do on Burst vs Pressure.
- TODO: What did you expect the prefix cache to affect, and on which
  workload would it matter most? Why?

## 2. Design (one full step, cache ownership, exactness)

- TODO: Walk through one `step()` of `submission.py`: admission,
  batched decode, prefill phase, cleanup. Name the files/functions.
- TODO: How is KV state owned per request? How are stores merged for a
  batched decode (padding, mask, positions) and split back?
- TODO: Why is output still exactly the target's greedy sequence
  (argmax tie rule, EOS as ordinary token, prefix reuse leaving one
  token to run, rollback not needed because nothing speculative)?

## 3. Measurements (from your T4 run of run_practice.py)

Fill from `results/practice.json` → `summary` (medians of 3 trials),
and verify the guards (exact fraction; makespan vs baseline):

| Workload | Variant | Exact frac | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Burst | baseline | 1.000 | 10113.2 | – | 14104.3 | 3076 |
| Burst | optimized | 1.000 | 5002.2 | – | 6603.1 | 3335 |
| Burst | ablation | 1.000 | 9035.9 | – | 14300.5 | 3100 |
| Pressure | baseline | 1.000 | 14632.4 | 449.2 | 16312.0 | 3084 |
| Pressure | optimized | 1.000 | 6900.6 | 197.6 | 8296.0 | 3441 |
| Pressure | ablation | 1.000 | 14414.1 | 512.8 | 16473.1 | 3205 |

- Raw data: `results/practice.json` in this repo
  (https://github.com/dudpatil07/Two-Clocks), generated on a Colab Tesla
  T4 at commit `5c85c02` (torch 2.12.0+cu126, transformers 5.15.1,
  target revision `8faed761d45a263340a0528343f099c05c9a4323`). All exact
  fractions are 1.000 (min over trials also 1.000).
- TODO: One or two sentences on methodology (warmup, fresh state,
  median of 3, peak-memory protocol).

## 4. Analysis (one win/regression via a counter or trace + one limit)

- Pick ONE concrete effect and tie it to a counter from the run log
  (`decode_batches`, `prefill_tokens`, `prefix_hit_tokens`, …) or a
  commit-timestamp trace. Example shape (rewrite with your numbers):
  "Pressure p95 gap fell from X to Y ms. In the same run the optimized
  engine used N batched decode forwards for M decode tokens instead of
  M single forwards, and the prefill chunk cap dropped to 32 tokens
  while 8 requests were decoding, so …"
- TODO: Describe one real regression, surprise, or limit you observed
  (e.g. TTFT of the longest prompt under SJF admission, a step where a
  full idle prefill delayed a delivery, prefix-cache memory cost) and
  your best explanation. A measured regression with a sound experiment
  still earns full credit — honesty here is worth points.

## 5. Contributions and disclosure

Team: **ixd!d** — VJTI, Mumbai.

- Shubham Patil: engine/scheduler design and implementation
  (`submission.py` — batched decode, decode-aware chunked prefill,
  shortest-first admission, exact prefix-KV reuse), practice driver
  and metrics (`run_practice.py`), CPU exactness tests, Colab T4
  practice runs (`results/practice.json`), and debugging the CUDA OOM
  (`torch.no_grad()` fix).
- TODO (team): add remaining members' names and contributions, if any.
- Reused organizer material: problem statement, baseline policy spec,
  workload data (`public-workloads.json`) and benchmark kit
  (`benchmark/prepare_inputs.py`, `benchmark/setup_t4.py`, pinned
  requirements). Libraries: PyTorch and Hugging Face Transformers
  (target model Qwen/Qwen2.5-1.5B).
- AI disclosure (rewrite in your own words in `report.pdf`): AI coding
  assistance was used for boilerplate and testing/debugging support
  (including CPU-test drafting and diagnosing the `no_grad` CUDA OOM);
  scheduler constants were tuned from our T4 measurements and all
  report text/interpretation is the team's own.

### References (verify before citing in `report.pdf`)

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based
  Generative Models*, OSDI 2022 — iteration-level/continuous batching:
  https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference
  with Sarathi-Serve*, arXiv:2403.02310 — chunked prefill:
  https://arxiv.org/abs/2403.02310
- Kwon et al., *Efficient Memory Management for Large Language Model
  Serving with PagedAttention* (vLLM), SOSP 2023, arXiv:2309.06180 —
  KV-cache management/sharing: https://arxiv.org/abs/2309.06180
- Zheng et al., *SGLang: Efficient Execution of Structured Language
  Model Programs*, arXiv:2312.07104 — RadixAttention prefix reuse:
  https://arxiv.org/abs/2312.07104
