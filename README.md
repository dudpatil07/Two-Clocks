# Drafts on Two Clocks — submission

_IIPC Winter Hackathon · AI inference systems challenge_
Team: **ixd!d** — Shubham Patil · VJTI, Mumbai

## Idea in one paragraph

One engine, two clocks: new requests want a fast first token (Burst
p95 TTFT), running streams want a steady token rhythm (Pressure p95
worst inter-token gap). Our optimized engine advances **all decoding
requests in a single batched forward** (per-request KV stores are
left-padded, merged, run, and split back), and prefills with a
**decode-aware chunk size**: the more requests are decoding, the
smaller the prefill chunk, so a long prompt can never stall active
streams for long; when nothing is decoding, prefill runs in large
chunks so first tokens land fast. Admission and prefill order use
shortest-first on the arrived requests' own lengths, and an exact
**prefix-KV cache** (within one replay) skips recomputing shared
prompt prefixes. Every committed token is the target's greedy argmax
(lowest ID on ties); EOS is an ordinary token and the full output
budget is always emitted.

The ablation variant is the same engine with the scheduler replaced
by the reference policy (FIFO admission, sequential decode, fixed
128-token prefill chunk, oldest-prefill-first) while keeping the
prefix cache — so the practice runs isolate the scheduler's effect.

## Repository layout

| Path | What |
| --- | --- |
| `submission.py` | Benchmark adapter: `make_engine(context, variant)` |
| `run_practice.py` | Practice driver: reference baseline, replay contract, metrics, `results/practice.json` writer |
| `benchmark/` | Organizer kit scripts (`prepare_inputs.py`, `setup_t4.py`, pinned requirements) |
| `public-workloads.json` | Organizer practice workload definitions |
| `tests/test_engine_cpu.py` | CPU exactness tests vs an independent oracle (tiny random Qwen2) |
| `colab.ipynb` | Colab runbook notebook (select a T4 first!) |
| `REPORT_OUTLINE.md` | Fill-in outline for the hand-typed `report.pdf` |
| `results/practice.json` | Raw practice output (generated on a Colab T4) |

## Reproduce the practice results (Colab T4)

1. **Runtime → Change runtime type → T4 GPU**, then confirm with
   `nvidia-smi` that the device is a Tesla T4.
2. Get this repository onto the runtime (clone it, or upload/unzip it
   under `/content/drafts-on-two-clocks`).
3. Install the pinned environment and verify the T4:
   `python benchmark/setup_t4.py`
4. Run the experiment (this is the documented reproduction command):

   ```bash
   python run_practice.py --out results/practice.json
   ```

   It tokenizes the public workloads with the pinned tokenizer, runs
   the warmup, then baseline / optimized / ablation × burst / pressure
   × 3 trials, and writes raw token IDs, scheduled arrivals and commit
   timestamps plus a median summary.
5. Fill the tables in `REPORT_OUTLINE.md` from the printed summary,
   write your own 3–5 page `report.pdf`, and commit everything.

`colab.ipynb` runs steps 3–4 for you (edit `REPO_DIR` if needed).

## Local CPU debugging (no GPU needed)

The adapter logic (batching, chunking, prefix reuse, exact budgets)
can be tested on CPU with a tiny random Qwen2 model:

```bash
python tests/test_engine_cpu.py
```

These tests check exact greedy equivalence against an independent
oracle, >8-request queueing, prefix-cache hits, and the practice
driver's Pressure trigger handling. They are **not** timing evidence —
official numbers must come from a Colab T4 (step 4 above).

## Design notes for the live check

- `submission.py`, `_Engine.step`: admit → one batched decode → one
  bounded prefill phase. Point at `_decode_batched` (merge/split of KV
  stores) and the adaptive chunk formula when explaining a timestamp.
- Counters live in `engine.stats` (`decode_batches`, `prefill_tokens`,
  `prefix_hit_tokens`, …) and are printed by `run_practice.py` per
  trial — use them to link a measured win/regression to a mechanism.
- Invariants: at most one commit per request per step (limit is 8),
  fresh state per `make_engine` call, no cross-replay reuse, no
  request-ID or future-arrival peeking.

## Related research

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based
  Generative Models*, OSDI 2022 — iteration-level (continuous) batching:
  https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference
  with Sarathi-Serve*, arXiv:2403.02310 — chunked prefill / stall-free
  scheduling: https://arxiv.org/abs/2403.02310
- Kwon et al., *Efficient Memory Management for Large Language Model
  Serving with PagedAttention* (vLLM), SOSP 2023, arXiv:2309.06180 —
  KV-cache memory management and sharing:
  https://arxiv.org/abs/2309.06180
- Zheng et al., *SGLang: Efficient Execution of Structured Language
  Model Programs*, arXiv:2312.07104 — RadixAttention KV-prefix reuse:
  https://arxiv.org/abs/2312.07104

## Credits / disclosure

Team **ixd!d** (Shubham Patil), VJTI, Mumbai. Problem statement,
baseline policy, workload data and benchmark scripts © the hackathon
organizers. Engine, scheduler and practice driver written for this
hackathon. AI coding assistance was used for boilerplate and
testing/debugging support; the report text and interpretation are the
team's own.
