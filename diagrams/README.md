# Report figures — Drafts on Two Clocks (team ixd!d)

All figures here are **original diagrams drawn for this project**
(inspired by the mechanisms in the cited papers, not reproduced from
them). Regenerate with:

```bash
python diagrams/make_diagrams.py   # needs matplotlib; reads ../results/practice.json
```

Each figure is exported as PNG (300 dpi) and SVG (vector, best for
`report.pdf`).

| File | What it shows | Suggested placement |
| --- | --- | --- |
| `fig1_engine_step` | One `step()`: arrivals → shortest-first admission → batched decode → adaptive prefill → emit/cleanup, plus prefix-KV reuse | §2 Design |
| `fig2_kv_merge_split` | Per-request KV stores left-padded, merged into one batch, run, split back (+1 token each) | §2 Design |
| `fig3_adaptive_chunk` | Prefill chunk cap vs #decoding requests (512 idle → 32 at 8 streams; fixed-128 reference dashed) — from `submission.py` constants | §2 Design or §4 Analysis |
| `fig4_results` | Measured T4 results: p95 TTFT, Pressure p95 gap, makespan, peak MiB — medians of 3 trials from `results/practice.json` | §3 Measurements |
| `fig5_scheduler_timeline` | Schematic: sequential decode (8 forwards + chunk) vs one batched forward — **steps, not to time scale**; measured gap/forwards annotated | §4 Analysis |

Notes for captions (write in your own words in the report):

- Fig. 4 values are the `summary` medians in `../results/practice.json`
  (Colab Tesla T4, commit `5c85c02`); exact fraction 1.000 throughout.
- Fig. 5 is a step schematic, not a timing trace — its annotated
  numbers (449.2 → 197.6 ms gap; 308 → 87 decode forwards) are the
  measured Pressure medians/counters.
- Fig. 3 encodes `_IDLE_CHUNK = 512` and `max(32, 256 // n_decoding)`
  in `submission.py`, against the reference fixed 128-token chunk.
