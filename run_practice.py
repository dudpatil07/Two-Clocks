"""Practice experiment driver for Drafts on Two Clocks.

Implements the published driver contract: two-request warmup before each
variant/workload, fresh engine state per replay, arrivals passed in
scheduled order (ties by fixture order), host-monotonic timestamps taken
inside the emit callback, Streaming Pressure trigger conversion, and
three trials per variant per workload. Writes results/practice.json in
the required schema, plus a `summary` block with medians for the report.

One documented command reproduces the raw results:

    python run_practice.py --out results/practice.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from submission import _argmax_lowest, make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Input preparation (adapted from the organizer kit's prepare_inputs.py)
# --------------------------------------------------------------------------
def prepare(manifest, tokenizer):
    records = manifest["records"]
    encoded = [
        tokenizer.encode(manifest["common"] + "\n".join(records[i:] + records[:i]) + "\nNext entry:",
                         add_special_tokens=False)
        for i in range(len(records))
    ]
    result = {}
    for name in ("burst", "pressure"):
        result[name] = []
        for row in manifest[name]:
            ids = encoded[row["topic"]]
            length = row["prompt_tokens"]
            prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
            result[name].append(dict(request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                                     prompt_ids=prompt, output_tokens=row["output_tokens"],
                                     steady=row.get("steady", False)))
    return result


# --------------------------------------------------------------------------
# Reference baseline (exactly the published target-only policy)
#
# FIFO admission up to eight active requests; per step, decode one token
# for each already-decoding request in admission order, then one
# 128-token prefill chunk for the oldest request still in prefill.
# One request per forward. EOS is an ordinary token.
# --------------------------------------------------------------------------
class _BaselineReq:
    __slots__ = ("request_id", "prompt", "output_tokens", "seq", "emitted",
                 "offset", "past", "last_token", "state")

    def __init__(self, request_id, prompt, output_tokens, seq):
        self.request_id = request_id
        self.prompt = prompt
        self.output_tokens = output_tokens
        self.seq = seq
        self.emitted = 0
        self.offset = 0
        self.past = None
        self.last_token = None
        self.state = "prefill"


class BaselineEngine:
    def __init__(self, context):
        self.target = context.target
        self.device = context.device
        self.max_active = int(context.max_active)
        self.waiting: list[_BaselineReq] = []
        self.active: list[_BaselineReq] = []
        self._seq = 0
        self.stats = {"steps": 0, "decode_forwards": 0, "prefill_forwards": 0,
                      "prefill_tokens": 0, "emitted_tokens": 0}

    def has_work(self) -> bool:
        return bool(self.active or self.waiting)

    def _step_decode(self, req: _BaselineReq, emit) -> None:
        ids = torch.tensor([[req.last_token]], dtype=torch.long, device=self.device)
        out = self.target(input_ids=ids, past_key_values=req.past, use_cache=True)
        req.past = out.past_key_values
        self.stats["decode_forwards"] += 1
        tok = int(_argmax_lowest(out.logits[0, -1]).item())
        req.last_token = tok
        req.emitted += 1
        self.stats["emitted_tokens"] += 1
        emit(req.request_id, tok)
        if req.emitted >= req.output_tokens:
            req.state = "done"

    @torch.no_grad()
    def step(self, arrivals, emit) -> None:
        for a in arrivals:
            self.waiting.append(_BaselineReq(str(a["request_id"]), list(a["prompt_ids"]),
                                             int(a["output_tokens"]), self._seq))
            self._seq += 1
        while len(self.active) < self.max_active and self.waiting:
            req = min(self.waiting, key=lambda r: r.seq)  # FIFO
            self.waiting.remove(req)
            self.active.append(req)

        for req in list(self.active):  # admission order
            if req.state == "decode" and req.emitted < req.output_tokens:
                self._step_decode(req, emit)

        prefilling = [r for r in self.active if r.state == "prefill"]
        if prefilling:
            req = min(prefilling, key=lambda r: r.seq)  # oldest first
            chunk = req.prompt[req.offset:req.offset + 128]
            ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
            out = self.target(input_ids=ids, past_key_values=req.past, use_cache=True)
            req.past = out.past_key_values
            req.offset += len(chunk)
            self.stats["prefill_forwards"] += 1
            self.stats["prefill_tokens"] += len(chunk)
            if req.offset >= len(req.prompt):
                tok = int(_argmax_lowest(out.logits[0, -1]).item())
                req.last_token = tok
                req.emitted += 1
                self.stats["emitted_tokens"] += 1
                emit(req.request_id, tok)
                req.state = "done" if req.emitted >= req.output_tokens else "decode"

        self.active = [r for r in self.active if r.state != "done"]
        self.stats["steps"] += 1


def make_for_variant(context, variant: str):
    if variant == "baseline":
        return BaselineEngine(context)
    return make_engine(context, variant)


# --------------------------------------------------------------------------
# Oracle: each request alone, 128-token prefill chunks, greedy argmax.
# --------------------------------------------------------------------------
@torch.no_grad()
def oracle_tokens(model, device, request, chunk: int = 128) -> list[int]:
    prompt = list(request["prompt_ids"])
    tokens: list[int] = []
    past = None
    offset = 0
    while offset < len(prompt):
        part = prompt[offset:offset + chunk]
        ids = torch.tensor([part], dtype=torch.long, device=device)
        out = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        offset += len(part)
        if offset >= len(prompt):
            tokens.append(int(_argmax_lowest(out.logits[0, -1]).item()))
    while len(tokens) < int(request["output_tokens"]):
        ids = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
        out = model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        tokens.append(int(_argmax_lowest(out.logits[0, -1]).item()))
    return tokens


# --------------------------------------------------------------------------
# Timed replay driver (published contract)
# --------------------------------------------------------------------------
def replay(engine, requests, mode: str = "burst", deadline_s: float = 90.0) -> dict:
    start = time.perf_counter()

    def elapsed_ms() -> float:
        return (time.perf_counter() - start) * 1000.0

    items = []
    for idx, r in enumerate(requests):
        steady = bool(r.get("steady", False))
        held = mode == "pressure" and not steady
        items.append({
            "idx": idx, "id": str(r["request_id"]), "prompt_ids": list(r["prompt_ids"]),
            "output_tokens": int(r["output_tokens"]), "steady": steady,
            "offset": float(r["arrival_ms"]),
            "sched": None if held else float(r["arrival_ms"]),
            "delivered": False,
        })
    by_id = {it["id"]: it for it in items}
    expected = sum(it["output_tokens"] for it in items)
    token_ids: dict[str, list[int]] = {it["id"]: [] for it in items}
    commit_ms: dict[str, list[float]] = {it["id"]: [] for it in items}
    per_step: dict[str, int] = {}
    trigger_ms = None

    def emit(request_id: str, token_id: int) -> None:
        nonlocal trigger_ms
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"token_id must be a Python int, got {type(token_id)}")
        per_step[request_id] = per_step.get(request_id, 0) + 1
        if per_step[request_id] > 8:
            raise RuntimeError(f">8 commits for {request_id} in one step")
        now = elapsed_ms()
        token_ids[request_id].append(token_id)
        commit_ms[request_id].append(now)
        if (trigger_ms is None and by_id[request_id]["steady"]
                and len(token_ids[request_id]) == 4):
            trigger_ms = now
            for it in items:
                if it["sched"] is None:
                    it["sched"] = trigger_ms + it["offset"]

    steps = 0
    while steps < 200000:
        if elapsed_ms() / 1000.0 > deadline_s:
            raise TimeoutError(f"replay exceeded {deadline_s}s deadline")
        done_tokens = sum(len(v) for v in token_ids.values())
        if done_tokens >= expected:
            break
        now = elapsed_ms()
        due = [it for it in items
               if not it["delivered"] and it["sched"] is not None and it["sched"] <= now]
        due.sort(key=lambda it: (it["sched"], it["idx"]))
        arrivals = []
        for it in due:
            it["delivered"] = True
            arrivals.append({"request_id": it["id"], "arrival_ms": it["sched"],
                             "prompt_ids": it["prompt_ids"],
                             "output_tokens": it["output_tokens"]})
        per_step.clear()
        before = sum(len(v) for v in token_ids.values())
        engine.step(arrivals, emit)
        steps += 1
        after = sum(len(v) for v in token_ids.values())
        if after >= expected:
            break
        if after == before:
            has = engine.has_work() if hasattr(engine, "has_work") else True
            if not has:
                upcoming = [it["sched"] for it in items
                            if not it["delivered"] and it["sched"] is not None]
                if not upcoming:
                    raise RuntimeError("engine idle with undelivered requests "
                                       "(pressure trigger never fired?)")
                wait_s = (min(upcoming) - elapsed_ms()) / 1000.0
                if wait_s > 0:
                    time.sleep(wait_s)
    else:
        raise RuntimeError("step limit exceeded")

    return {
        "token_ids": token_ids,
        "commit_ms": commit_ms,
        "scheduled_arrival_ms": {it["id"]: float(it["sched"]) for it in items},
    }


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def p95_nearest_rank(values) -> float:
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return float(ordered[max(0, idx)])


def trial_metrics(record: dict, oracle: dict, steady_ids, mode: str) -> dict:
    token_ids = record["token_ids"]
    commits = record["commit_ms"]
    sched = record["scheduled_arrival_ms"]
    exact = {rid: token_ids[rid] == oracle[rid] for rid in token_ids}
    ttfts = [commits[rid][0] - sched[rid] for rid in token_ids]
    makespan = max(t for v in commits.values() for t in v) - min(sched.values())
    metrics = {
        "exact_fraction": sum(exact.values()) / len(exact),
        "p95_ttft_ms": p95_nearest_rank(ttfts),
        "makespan_ms": float(makespan),
    }
    if mode == "pressure":
        worst = []
        for rid in steady_ids:
            times = commits[rid]
            gaps = [b - a for a, b in zip(times, times[1:])]
            worst.append(max(gaps) if gaps else 0.0)
        metrics["p95_worst_gap_ms"] = p95_nearest_rank(worst)
    return metrics


def warmup(context, variant: str, deadline_s: float) -> dict:
    engine = make_for_variant(context, variant)
    requests = [
        {"request_id": "warm0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warm1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    replay(engine, requests, mode="burst", deadline_s=deadline_s)
    return getattr(engine, "stats", {})


def load_context(model_id: str, revision: str, device_arg: str):
    import transformers

    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype).to(device).eval()
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = getattr(model.config, "eos_token_id", 0)
    context = SimpleNamespace(target=model, device=device, eos_id=int(eos), max_active=8)
    env = {
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu (debug only)",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": revision,
    }
    return context, tokenizer, env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--inputs", type=Path, default=None,
                        help="prepared inputs JSON (default: tokenize public-workloads.json)")
    parser.add_argument("--workloads-json", type=Path, default=ROOT / "public-workloads.json")
    parser.add_argument("--model", default=TARGET)
    parser.add_argument("--revision", default=TARGET_REVISION)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--deadline-s", type=float, default=90.0)
    parser.add_argument("--variants", default="baseline,optimized,ablation")
    parser.add_argument("--workloads", default="burst,pressure")
    args = parser.parse_args()

    context, tokenizer, env = load_context(args.model, args.revision, args.device)
    on_cuda = context.device == "cuda"
    if args.inputs is not None:
        workloads = json.loads(args.inputs.read_text(encoding="utf-8"))
    else:
        manifest = json.loads(args.workloads_json.read_text(encoding="utf-8"))
        workloads = prepare(manifest, tokenizer)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    workload_names = [w.strip() for w in args.workloads.split(",") if w.strip()]

    results: dict = {"environment": env, "workloads": {}, "summary": {}}
    for wname in workload_names:
        requests = workloads[wname]
        steady_ids = [r["request_id"] for r in requests if r.get("steady", False)]
        oracle = {r["request_id"]: oracle_tokens(context.target, context.device, r)
                  for r in requests}
        results["workloads"][wname] = {}
        results["summary"][wname] = {}
        for variant in variants:
            warmup(context, variant, args.deadline_s)
            trials, metric_rows = [], []
            for _ in range(args.trials):
                if on_cuda:
                    torch.cuda.reset_peak_memory_stats()
                engine = make_for_variant(context, variant)
                record = replay(engine, requests, mode=wname, deadline_s=args.deadline_s)
                peak = (torch.cuda.max_memory_allocated() / 2**20) if on_cuda else 0.0
                trials.append({
                    "peak_allocated_mib": float(peak),
                    "token_ids": record["token_ids"],
                    "scheduled_arrival_ms": record["scheduled_arrival_ms"],
                    "commit_ms": record["commit_ms"],
                })
                metrics = trial_metrics(record, oracle, steady_ids, wname)
                metric_rows.append(metrics)
                stats = getattr(engine, "stats", {})
                print(f"[{wname}][{variant}] exact={metrics['exact_fraction']:.3f} "
                      f"p95_ttft={metrics['p95_ttft_ms']:.1f}ms "
                      f"makespan={metrics['makespan_ms']:.1f}ms "
                      + (f"p95_gap={metrics['p95_worst_gap_ms']:.1f}ms "
                         if "p95_worst_gap_ms" in metrics else "")
                      + f"peak={peak:.0f}MiB stats={stats}", flush=True)
            results["workloads"][wname][variant] = {"trials": trials}
            summary = {k: float(statistics.median([m[k] for m in metric_rows]))
                       for k in metric_rows[0]}
            summary["min_exact_fraction"] = float(min(m["exact_fraction"] for m in metric_rows))
            results["summary"][wname][variant] = summary

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
