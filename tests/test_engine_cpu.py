"""CPU exactness tests for submission.py using a tiny random Qwen2 model.

Run:  python tests/test_engine_cpu.py
The oracle here is deliberately independent of the engines: it recomputes
the full sequence (no KV cache) and greedily decodes token by token.
"""

from __future__ import annotations

import sys
import traceback
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import run_practice
from submission import _argmax_lowest, make_engine

VOCAB = 1024


def make_context(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=128, intermediate_size=256,
                      num_hidden_layers=2, num_attention_heads=8,
                      num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8), model


def oracle(model, prompt, n_tokens):
    toks = []
    for _ in range(n_tokens):
        ids = torch.tensor([list(prompt) + toks], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=ids)
        toks.append(int(_argmax_lowest(out.logits[0, -1]).item()))
    return toks


def drive(engine, batches, budgets, max_steps=10000):
    """Feed batches[step] arrivals per step; empty steps afterwards."""
    outs = defaultdict(list)
    for step_i in range(max_steps):
        arrivals = batches[step_i] if step_i < len(batches) else []
        counts = defaultdict(int)

        def emit(rid, tok):
            assert isinstance(tok, int) and not isinstance(tok, bool)
            outs[rid].append(tok)
            counts[rid] += 1

        engine.step(arrivals, emit)
        assert all(c <= 8 for c in counts.values()), "commit-per-step limit violated"
        if all(len(outs[r]) >= n for r, n in budgets.items()):
            return dict(outs)
    raise AssertionError("engine did not finish within max_steps")


def req(rid, prompt, n):
    return {"request_id": rid, "arrival_ms": 0, "prompt_ids": list(prompt),
            "output_tokens": n}


def rand_prompt(rng: torch.Generator, length: int):
    return torch.randint(3, VOCAB, (length,), generator=rng).tolist()


def test_canary_argmax_ties():
    rows = torch.tensor([[0, 0, 0, 0, 0, 3, 0, 0],
                         [0, 0, 4, 0, 0, 0, 4, 0],
                         [5, 0, 0, 0, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 0, 0, 6]], dtype=torch.float32)
    got = _argmax_lowest(rows).tolist()
    assert got == [5, 2, 0, 7], got


def test_mixed_lengths_both_variants_exact():
    ctx, model = make_context()
    rng = torch.Generator().manual_seed(7)
    specs = [("a", 37, 6), ("b", 64, 4), ("c", 1, 3), ("d", 5, 5), ("e", 128, 2)]
    prompts = {rid: rand_prompt(rng, ln) for rid, ln, _ in specs}
    budgets = {rid: n for rid, _, n in specs}
    expected = {rid: oracle(model, prompts[rid], budgets[rid]) for rid, _l, _n in specs}
    batches = [
        [req("a", prompts["a"], 6), req("b", prompts["b"], 4), req("c", prompts["c"], 3)],
        [], [],
        [req("d", prompts["d"], 5), req("e", prompts["e"], 2)],
    ]
    for variant in ("optimized", "ablation"):
        engine = make_engine(ctx, variant)
        outs = drive(engine, batches, budgets)
        assert outs == expected, (variant, outs, expected)


def test_queue_more_than_eight_exact():
    ctx, model = make_context()
    rng = torch.Generator().manual_seed(11)
    specs = [(f"r{i}", 9 + 3 * i, 1 + (i % 6)) for i in range(10)]
    prompts = {rid: rand_prompt(rng, ln) for rid, ln, _ in specs}
    budgets = {rid: n for rid, _, n in specs}
    expected = {rid: oracle(model, prompts[rid], budgets[rid]) for rid, _l, _n in specs}
    engine = make_engine(ctx, "optimized")
    outs = drive(engine, [[req(r, prompts[r], budgets[r]) for r, _, _ in specs]], budgets)
    assert outs == expected
    assert all(len(outs[r]) == budgets[r] for r in budgets)


def test_eos_is_ordinary_token():
    ctx, model = make_context()
    rng = torch.Generator().manual_seed(3)
    prompt = rand_prompt(rng, 21)
    expected = oracle(model, prompt, 4)
    ctx.eos_id = expected[0]  # even if EOS appears first, budget must be emitted
    engine = make_engine(ctx, "optimized")
    outs = drive(engine, [[req("x", prompt, 4)]], {"x": 4})
    assert outs["x"] == expected and len(outs["x"]) == 4


def test_prefix_reuse_exact_and_counted():
    ctx, model = make_context()
    rng = torch.Generator().manual_seed(5)
    prompt = rand_prompt(rng, 50)
    expected_a = oracle(model, prompt, 3)
    expected_b = oracle(model, prompt, 3)
    engine = make_engine(ctx, "optimized")
    outs_a = drive(engine, [[req("first", prompt, 3)]], {"first": 3})
    assert outs_a["first"] == expected_a
    outs_b = drive(engine, [[req("second", prompt, 3)]], {"second": 3})
    assert outs_b["second"] == expected_b
    hits = engine.stats["prefix_hit_tokens"]
    assert engine.stats["prefix_hits"] >= 1 and hits >= 49, engine.stats


def test_baseline_exact_via_driver():
    ctx, model = make_context()
    requests = [
        {"request_id": "x", "arrival_ms": 0, "prompt_ids": [5] * 20, "output_tokens": 4},
        {"request_id": "y", "arrival_ms": 0, "prompt_ids": [9] * 33, "output_tokens": 3},
    ]
    engine = run_practice.BaselineEngine(ctx)
    record = run_practice.replay(engine, requests, mode="burst", deadline_s=120)
    for r in requests:
        exp = oracle(model, r["prompt_ids"], r["output_tokens"])
        assert record["token_ids"][r["request_id"]] == exp


def test_pressure_trigger_conversion():
    ctx, model = make_context()
    rng = torch.Generator().manual_seed(13)
    requests = []
    for i in range(4):
        requests.append({"request_id": f"s{i}", "arrival_ms": 0,
                         "prompt_ids": rand_prompt(rng, 16), "output_tokens": 12,
                         "steady": True})
    requests.append({"request_id": "p0", "arrival_ms": 0,
                     "prompt_ids": rand_prompt(rng, 48), "output_tokens": 4, "steady": False})
    requests.append({"request_id": "p1", "arrival_ms": 30,
                     "prompt_ids": rand_prompt(rng, 33), "output_tokens": 3, "steady": False})
    engine = make_engine(ctx, "optimized")
    record = run_practice.replay(engine, requests, mode="pressure", deadline_s=300)
    trigger = min(record["commit_ms"][f"s{i}"][3] for i in range(4))
    assert record["scheduled_arrival_ms"]["p0"] == trigger
    assert abs(record["scheduled_arrival_ms"]["p1"] - (trigger + 30)) < 1e-6
    for r in requests:
        exp = oracle(model, r["prompt_ids"], r["output_tokens"])
        assert record["token_ids"][r["request_id"]] == exp, r["request_id"]


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
