"""Drafts on Two Clocks adapter.

Optimized variant:
  * continuous batched decode -- every decoding request advances in one
    forward pass (per-request KV stores are left-padded, merged for the
    forward, then split back), instead of one forward per request;
  * decode-aware chunked prefill -- prefill chunk size shrinks as the
    number of decoding requests grows, so a long prompt can never stall
    active streams for long, while idle pipelines prefill in large chunks;
  * shortest-remaining prefill / shortest-prompt admission (uses only the
    arrived request's own length and the observed queue, as the brief
    allows);
  * exact prefix-KV reuse inside one replay (longest common prefix with
    an already-computed prompt, always leaving >= 1 token to run so the
    next-token logits are produced by the target).

Ablation variant: identical engine and prefix cache, but the scheduler is
replaced by the reference policy (FIFO admission, sequential decode,
fixed 128-token prefill chunk for the oldest prefilling request). This
isolates the scheduler mechanisms above in a controlled comparison.

Correctness notes: greedy argmax picks the lowest token ID on ties, EOS
is an ordinary token (the full output budget is always emitted), and all
state is per-engine-instance, so every measured replay starts fresh.
"""

from __future__ import annotations

import collections
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

import torch

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


# Scheduler constants (optimized variant).
_MIN_PREFIX_REUSE = 16        # minimum reusable prefix, in tokens
_PREFIX_CACHE_MAX = 6         # retained prompt-KV entries (LRU)
_PREFILL_BUDGET_DECODE = 256  # max prefill tokens per step while decoding
_PREFILL_BUDGET_IDLE = 512    # max prefill tokens per step when idle
_IDLE_CHUNK = 512             # prefill chunk when nothing is decoding
_ABLATION_CHUNK = 128         # fixed chunk of the reference policy


def _argmax_lowest(logits: torch.Tensor) -> torch.Tensor:
    """Greedy argmax over the last dim; lowest token ID wins ties."""
    vocab = logits.shape[-1]
    top = logits.amax(dim=-1, keepdim=True)
    ids = torch.arange(vocab, device=logits.device)
    cand = torch.where(logits >= top, ids, torch.full_like(ids, vocab))
    return cand.amin(dim=-1)


def _past_to_layers(past) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract per-layer (K, V) tensors from any supported cache shape."""
    if past is None:
        return []
    if isinstance(past, (list, tuple)):
        return [(k, v) for k, v in past if k is not None]
    key_cache = getattr(past, "key_cache", None)
    value_cache = getattr(past, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        return [(k, v) for k, v in zip(key_cache, value_cache) if k is not None]
    layers = getattr(past, "layers", None)
    if layers is not None:
        out = []
        for layer in layers:
            k = getattr(layer, "keys", None)
            if k is None:
                k = getattr(layer, "key", None)
            v = getattr(layer, "values", None)
            if v is None:
                v = getattr(layer, "value", None)
            if k is not None:
                out.append((k, v))
        if out:
            return out
    to_legacy = getattr(past, "to_legacy_cache", None)
    if callable(to_legacy):
        return [(k, v) for k, v in to_legacy() if k is not None]
    return [(k, v) for k, v in past if k is not None]


def _layers_to_past(layers):
    """Build a past_key_values argument from per-layer (K, V) tensors."""
    if not layers:
        return None
    try:
        from transformers import DynamicCache

        from_legacy = getattr(DynamicCache, "from_legacy_cache", None)
        if callable(from_legacy):
            return from_legacy(tuple(layers))
    except Exception:
        pass
    try:
        from transformers import DynamicCache

        cache = DynamicCache()
        for i, (k, v) in enumerate(layers):
            cache.update(k, v, i)
        return cache
    except Exception:
        pass
    try:
        from transformers import DynamicCache

        cache = DynamicCache()
        layer_objs = getattr(cache, "layers", None)
        if layer_objs is not None:
            for i, (k, v) in enumerate(layers):
                layer = layer_objs[i]
                try:
                    layer.keys = k
                except Exception:
                    layer.key = k
                try:
                    layer.values = v
                except Exception:
                    layer.value = v
            return cache
    except Exception:
        pass
    return tuple(layers)


def _lcp_len(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _Req:
    __slots__ = ("request_id", "prompt", "output_tokens", "seq", "emitted",
                 "offset", "kv", "last_token", "state")

    def __init__(self, request_id, prompt, output_tokens, seq):
        self.request_id = request_id
        self.prompt = prompt
        self.output_tokens = output_tokens
        self.seq = seq
        self.emitted = 0
        self.offset = 0          # next prompt token index to prefill
        self.kv = None           # list[(K, V)] per layer, or None
        self.last_token = None   # last committed token, fed to next decode
        self.state = "prefill"   # prefill -> decode -> done


class _Engine:
    def __init__(self, context: Context, variant: str):
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = int(context.max_active)
        # Ablation keeps the prefix cache; only the scheduler changes.
        self.optimized = variant == "optimized"
        self.batched = self.optimized
        self.adaptive = self.optimized
        self.use_prefix = True
        self.waiting: list[_Req] = []
        self.active: list[_Req] = []
        self._seq = 0
        self._prefix_cache: collections.OrderedDict = collections.OrderedDict()
        self.stats = {
            "steps": 0, "decode_forwards": 0, "decode_batches": 0,
            "prefill_forwards": 0, "prefill_tokens": 0, "prefill_chunks": 0,
            "prefix_hits": 0, "prefix_hit_tokens": 0, "emitted_tokens": 0,
        }

    # -- driver introspection (practice driver only; judge ignores it) --
    def has_work(self) -> bool:
        return bool(self.active or self.waiting)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _kv_len(req: _Req) -> int:
        return req.kv[0][0].shape[2] if req.kv else req.offset

    def _admit(self) -> None:
        while len(self.active) < self.max_active and self.waiting:
            if self.adaptive:
                pick = min(self.waiting, key=lambda r: (len(r.prompt), r.seq))
            else:
                pick = min(self.waiting, key=lambda r: r.seq)
            self.waiting.remove(pick)
            self._apply_prefix_reuse(pick)
            self.active.append(pick)

    def _apply_prefix_reuse(self, req: _Req) -> None:
        if not self.use_prefix or len(req.prompt) <= _MIN_PREFIX_REUSE:
            return
        cap = len(req.prompt) - 1  # always leave >= 1 token to run
        best_len, best_layers = 0, None
        sources = list(self._prefix_cache.values())
        for other in self.active:
            if other.kv:
                fed = self._kv_len(other)
                sources.append((tuple(other.prompt[:fed]), other.kv))
        for tokens, layers in sources:
            usable = min(_lcp_len(req.prompt, tokens), cap)
            if usable > best_len:
                best_len, best_layers = usable, layers
        if best_layers is not None and best_len >= _MIN_PREFIX_REUSE:
            req.kv = [(k[:, :, :best_len].clone(), v[:, :, :best_len].clone())
                      for k, v in best_layers]
            req.offset = best_len
            self.stats["prefix_hits"] += 1
            self.stats["prefix_hit_tokens"] += best_len

    def _finish(self, req: _Req) -> None:
        req.state = "done"
        if self.use_prefix and req.kv and len(req.prompt) >= _MIN_PREFIX_REUSE:
            plen = len(req.prompt)
            entry = (tuple(req.prompt),
                     [(k[:, :, :plen].clone(), v[:, :, :plen].clone())
                      for k, v in req.kv])
            self._prefix_cache[req.seq] = entry
            self._prefix_cache.move_to_end(req.seq)
            while len(self._prefix_cache) > _PREFIX_CACHE_MAX:
                self._prefix_cache.popitem(last=False)

    def _emit(self, req: _Req, token: int, emit) -> None:
        req.last_token = int(token)
        req.emitted += 1
        self.stats["emitted_tokens"] += 1
        emit(req.request_id, int(token))
        if req.emitted >= req.output_tokens:
            self._finish(req)

    # -- decode ------------------------------------------------------------
    def _decode_one(self, req: _Req, emit) -> None:
        length = self._kv_len(req)
        ids = torch.tensor([[req.last_token]], dtype=torch.long, device=self.device)
        kwargs = {"input_ids": ids, "use_cache": True}
        if req.kv:
            kwargs["past_key_values"] = _layers_to_past(req.kv)
            kwargs["attention_mask"] = torch.ones(
                (1, length + 1), dtype=torch.long, device=self.device)
        kwargs["position_ids"] = torch.tensor([[length]], dtype=torch.long,
                                              device=self.device)
        out = self.target(**kwargs)
        req.kv = _past_to_layers(out.past_key_values)
        self.stats["decode_forwards"] += 1
        self._emit(req, int(_argmax_lowest(out.logits[0, -1]).item()), emit)

    def _decode_batched(self, reqs: list[_Req], emit) -> None:
        batch = len(reqs)
        lens = [self._kv_len(r) for r in reqs]
        lmax = max(lens)
        merged = []
        for layer in range(len(reqs[0].kv)):
            ks, vs = [], []
            for r, length in zip(reqs, lens):
                k, v = r.kv[layer]
                pad = lmax - length
                if pad:
                    zeros_k = torch.zeros((1, k.shape[1], pad, k.shape[3]),
                                          dtype=k.dtype, device=k.device)
                    zeros_v = torch.zeros((1, v.shape[1], pad, v.shape[3]),
                                          dtype=v.dtype, device=v.device)
                    k = torch.cat([zeros_k, k], dim=2)
                    v = torch.cat([zeros_v, v], dim=2)
                ks.append(k)
                vs.append(v)
            merged.append((torch.cat(ks, dim=0), torch.cat(vs, dim=0)))
        mask = torch.ones((batch, lmax + 1), dtype=torch.long, device=self.device)
        for i, length in enumerate(lens):
            if length < lmax:
                mask[i, :lmax - length] = 0
        ids = torch.tensor([[r.last_token] for r in reqs], dtype=torch.long,
                           device=self.device)
        pos = torch.tensor([[length] for length in lens], dtype=torch.long,
                           device=self.device)
        out = self.target(input_ids=ids, attention_mask=mask, position_ids=pos,
                          past_key_values=_layers_to_past(merged), use_cache=True)
        new_layers = _past_to_layers(out.past_key_values)
        for i, req in enumerate(reqs):
            start = lmax - lens[i]
            req.kv = [(k[i:i + 1, :, start:, :].contiguous(),
                       v[i:i + 1, :, start:, :].contiguous())
                      for k, v in new_layers]
        self.stats["decode_forwards"] += 1
        self.stats["decode_batches"] += 1
        tokens = _argmax_lowest(out.logits[:, -1, :]).tolist()
        for req, tok in zip(reqs, tokens):
            self._emit(req, int(tok), emit)

    # -- prefill -----------------------------------------------------------
    def _pick_prefill(self):
        cands = [r for r in self.active if r.state == "prefill"]
        if not cands:
            return None
        if self.adaptive:
            return min(cands, key=lambda r: (len(r.prompt) - r.offset, r.seq))
        return min(cands, key=lambda r: r.seq)

    def _prefill_chunk(self, req: _Req, chunk_len: int, emit) -> int:
        start = req.offset
        chunk = req.prompt[start:start + chunk_len]
        ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        kwargs = {"input_ids": ids, "use_cache": True,
                  "position_ids": torch.arange(
                      start, start + len(chunk), dtype=torch.long,
                      device=self.device).unsqueeze(0)}
        if req.kv:
            kwargs["past_key_values"] = _layers_to_past(req.kv)
            kwargs["attention_mask"] = torch.ones(
                (1, start + len(chunk)), dtype=torch.long, device=self.device)
        out = self.target(**kwargs)
        req.kv = _past_to_layers(out.past_key_values)
        req.offset = start + len(chunk)
        self.stats["prefill_forwards"] += 1
        self.stats["prefill_chunks"] += 1
        self.stats["prefill_tokens"] += len(chunk)
        if req.offset >= len(req.prompt):
            req.state = "decode"
            self._emit(req, int(_argmax_lowest(out.logits[0, -1]).item()), emit)
        return len(chunk)

    # -- main entry ----------------------------------------------------------
    @torch.no_grad()
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for a in arrivals:
            self.waiting.append(_Req(str(a["request_id"]), list(a["prompt_ids"]),
                                     int(a["output_tokens"]), self._seq))
            self._seq += 1
        self._admit()

        decoding = [r for r in self.active
                    if r.state == "decode" and r.emitted < r.output_tokens]
        if decoding:
            if self.batched:
                self._decode_batched(decoding, emit)
            else:
                for req in decoding:
                    self._decode_one(req, emit)

        if self.adaptive:
            budget = _PREFILL_BUDGET_IDLE if not decoding else _PREFILL_BUDGET_DECODE
            spent = 0
            while spent < budget:
                cand = self._pick_prefill()
                if cand is None:
                    break
                remaining = len(cand.prompt) - cand.offset
                if decoding:
                    cap = max(32, 256 // len(decoding))
                else:
                    cap = _IDLE_CHUNK
                chunk = min(remaining, cap, budget - spent)
                self._prefill_chunk(cand, chunk, emit)
                spent += chunk
                if cand.state == "prefill":
                    break  # partial chunk: yield the GPU back to decoders
        else:
            cand = self._pick_prefill()
            if cand is not None:
                chunk = min(_ABLATION_CHUNK, len(cand.prompt) - cand.offset)
                self._prefill_chunk(cand, chunk, emit)

        self.active = [r for r in self.active if r.state != "done"]
        self.stats["steps"] += 1


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    if variant not in ("optimized", "ablation"):
        raise ValueError(f"unknown variant: {variant!r}")
    return _Engine(context, variant)
