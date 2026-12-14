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
| Burst | baseline | TODO | TODO | – | TODO | TODO |
| Burst | optimized | TODO | TODO | – | TODO | TODO |
| Burst | ablation | TODO | TODO | – | TODO | TODO |
| Pressure | baseline | TODO | TODO | TODO | TODO | TODO |
| Pressure | optimized | TODO | TODO | TODO | TODO | TODO |
| Pressure | ablation | TODO | TODO | TODO | TODO | TODO |

- TODO: Link the raw `results/practice.json` and commit SHA.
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

- TODO: List each member's contributions.
- TODO: List reused organizer code (baseline policy spec, workload
  preparation, driver contract) and libraries.
- TODO: Disclose AI-assisted coding precisely (what was generated vs
  what the team designed/debug-verified). Example:
  "AI assistance was used to draft engine boilerplate and CPU tests;
  scheduler constants were tuned from our T4 measurements and all
  report text/interpretation below is our own."
