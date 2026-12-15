"""Generate report figures for Drafts on Two Clocks.

Original figures drawn for this project (not copied from any paper).
Results charts read medians from ../results/practice.json; scheduler
and timeline schematics encode the constants/logic in ../submission.py
and ../run_practice.py. Run:  python diagrams/make_diagrams.py
Outputs PNG (300 dpi) + SVG next to this file.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
GREY, AMBER, BLUE, TEAL = "#6b7280", "#d97706", "#1f6fbf", "#0f766e"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, title, body, fc, ec="#111827"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color="white")
    ax.text(x + w / 2, y + h / 2 - 0.24, body, ha="center", va="center",
            fontsize=9, color="white", linespacing=1.35)


def arrow(ax, p1, p2, color="#111827"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=1.6))


# ---------------------------------------------------------------- fig1 --
def fig_engine_step():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(6, 4.38, "One step of the optimized engine — two clocks: fast first token (TTFT) vs steady rhythm (gap)",
            ha="center", fontsize=11.5, fontweight="bold")
    steps = [
        ("1 · ARRIVALS", "scheduled order\n(ties: fixture order)", "#374151"),
        ("2 · ADMIT", "shortest prompt first\nmax 8 active", "#374151"),
        ("3 · BATCH DECODE", "ALL decoding requests\nONE forward pass", BLUE),
        ("4 · PREFILL", "chunk size\nshrinks as more\nrequests decode", TEAL),
        ("5 · EMIT + CLEANUP", "≤1 token / request / step\nfinished → cache insert", "#374151"),
    ]
    w, gap, y, h = 2.05, 0.25, 1.55, 1.30
    centers = []
    x = 0.2
    for i, (t, b, c) in enumerate(steps):
        box(ax, x, y, w, h, t, b, c)
        centers.append(x + w / 2)
        if i < len(steps) - 1:
            arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
        x += w + gap
    # prefix-KV side box above the prefill step
    px, pw, py, ph = centers[3] - 1.9, 3.8, 3.05, 0.95
    box(ax, px, py, pw, ph, "prefix-KV reuse", "shared prefix skipped\n(≥1 token always runs)", AMBER)
    arrow(ax, (centers[3], py), (centers[3], y + h))
    # loop-back routed below the boxes
    ly = 1.05
    ax.plot([centers[4], centers[4]], [y, ly], color="#111827", lw=1.6)
    ax.plot([centers[4], centers[1]], [ly, ly], color="#111827", lw=1.6)
    ax.annotate("", xy=(centers[1], y - 0.02), xytext=(centers[1], ly),
                arrowprops=dict(arrowstyle="-|>", color="#111827", lw=1.6))
    ax.text(6, 0.72, "next step — loop until every output budget is emitted", ha="center",
            fontsize=9.5, style="italic")
    ax.text(0.2, 0.15, "Ablation variant: same boxes, but FIFO admission · sequential decode · fixed 128-token chunks.",
            fontsize=9.5, style="italic")
    save(fig, "fig1_engine_step")


# ---------------------------------------------------------------- fig2 --
def fig_kv_merge_split():
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(5.25, 4.42, "Batched decode: per-request KV stores are left-padded, merged, run, and split back (per layer)",
            ha="center", fontsize=11.5, fontweight="bold")
    lens, labels = [5, 3, 4], ["R1", "R2", "R3"]
    lmax = max(lens)
    ax.text(1.15, 3.95, "per-request KV (each own store)", ha="center", fontsize=10, fontweight="bold")
    cell = 0.34
    for i, (lab, L) in enumerate(zip(labels, lens)):
        yy = 3.15 - i * 0.78
        ax.text(0.28, yy + 0.22, lab, fontsize=10, fontweight="bold", va="center")
        for j in range(L):
            ax.add_patch(Rectangle((0.62 + j * cell, yy), cell - 0.03, 0.46, fc=BLUE, ec="white"))
        ax.text(0.62 + L * cell + 0.12, yy + 0.23, f"len={L}", fontsize=9, va="center")
    # middle: merged cells first, border on top afterwards
    mx = 4.35
    ax.text(mx + 1.15, 3.95, "merged batch for one forward", ha="center", fontsize=10, fontweight="bold")
    for i, L in enumerate(lens):
        yy = 3.15 - i * 0.78
        pad = lmax - L
        for j in range(pad):
            ax.add_patch(Rectangle((mx + 0.17 + j * cell, yy), cell - 0.03, 0.46,
                                   fc="#e5e7eb", ec="white", hatch="//"))
        for j in range(L):
            ax.add_patch(Rectangle((mx + 0.17 + (pad + j) * cell, yy), cell - 0.03, 0.46,
                                   fc=BLUE, ec="white"))
        ax.add_patch(Rectangle((mx + 0.17 + lmax * cell, yy), cell - 0.03, 0.46,
                               fc=TEAL, ec="white"))  # new token position
    ax.add_patch(Rectangle((mx - 0.02, 1.44), lmax * cell + 0.72, 2.30,
                           fc="none", ec="#111827", lw=1.4, zorder=5))
    ax.text(mx + 0.17, 0.55, "hatched = zero-pad (masked)      teal = new decode token", fontsize=9)
    arrow(ax, (3.55, 2.15), (4.15, 2.15)); ax.text(3.85, 2.38, "merge", ha="center", fontsize=9)
    # right: split back
    rx = 7.55
    ax.text(rx + 1.15, 3.95, "split back (+1 token each)", ha="center", fontsize=10, fontweight="bold")
    for i, L in enumerate(lens):
        yy = 3.15 - i * 0.78
        for j in range(L):
            ax.add_patch(Rectangle((rx + j * cell, yy), cell - 0.03, 0.46, fc=BLUE, ec="white"))
        ax.add_patch(Rectangle((rx + L * cell, yy), cell - 0.03, 0.46, fc=TEAL, ec="white"))
        ax.text(rx + (L + 1) * cell + 0.12, yy + 0.23, f"len={L+1}", fontsize=9, va="center")
    arrow(ax, (6.55, 2.15), (7.25, 2.15)); ax.text(7.05, 2.52, "split", ha="center", fontsize=9)
    ax.text(5.25, 0.12, "Qwen2.5-1.5B: 28 layers · 2 KV heads · head-dim 128 — one merged (K, V) pair per layer, attention mask zeroes the pads.",
            ha="center", fontsize=9, style="italic")
    save(fig, "fig2_kv_merge_split")


# ---------------------------------------------------------------- fig3 --
def fig_adaptive_chunk():
    n = list(range(0, 9))
    cap = [512 if i == 0 else max(32, 256 // i) for i in n]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.step(n, cap, where="mid", color=BLUE, lw=2.4)
    ax.scatter(n, cap, color=BLUE, zorder=3)
    for i, c in zip(n, cap):
        ax.annotate(str(c), (i, c), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9)
    ax.axhline(128, color=AMBER, ls="--", lw=1.8, label="reference / ablation fixed chunk: 128")
    ax.set_xlabel("requests currently decoding in this step")
    ax.set_ylabel("prefill chunk cap (tokens per forward)")
    ax.set_title("Decode-aware prefill chunking (submission.py)")
    ax.set_xticks(n); ax.set_ylim(0, 580); ax.grid(axis="y", alpha=0.25)
    ax.annotate("idle: large chunks\n→ fast first token", (0, 512),
                xytext=(1.1, 480), fontsize=9.5, color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL))
    ax.annotate("many streams: small chunks\n→ long prompts can't stall them", (8, 32),
                xytext=(4.0, 150), fontsize=9.5, color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL))
    ax.legend(frameon=False, fontsize=9)
    save(fig, "fig3_adaptive_chunk")


# ---------------------------------------------------------------- fig5 --
def fig_timeline():
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.set_xlim(0, 20); ax.set_ylim(0, 5.4); ax.axis("off")
    ax.text(10, 5.2, "Why gaps shrink (schematic — steps, not to time scale)", ha="center",
            fontsize=12, fontweight="bold")
    # baseline: heading above its row
    ax.text(0.2, 4.62, "Baseline — sequential decode (one forward per request)", fontsize=10.5,
            fontweight="bold", va="center")
    x = 0.2
    for k in range(8):
        ax.add_patch(Rectangle((x, 3.95), 1.95, 0.5, fc=GREY, ec="white"))
        ax.text(x + 0.98, 4.20, f"R{k+1}", ha="center", va="center", color="white", fontsize=9.5)
        x += 2.0
    ax.add_patch(Rectangle((0.2, 3.25), 2.8, 0.42, fc=AMBER, ec="white", hatch="//"))
    ax.text(1.6, 3.46, "prefill 128", ha="center", va="center", fontsize=9, color="white",
            fontweight="bold")
    ax.text(3.25, 3.46, "prefill runs after all decodes — each stream waits for 7 other forwards + chunk",
            fontsize=9.5, va="center")
    # optimized: heading above its row
    ax.text(0.2, 2.55, "Optimized — batched decode (all streams advance together)", fontsize=10.5,
            fontweight="bold", va="center", color=BLUE)
    ax.add_patch(Rectangle((0.2, 1.85), 8.6, 0.5, fc=BLUE, ec="white"))
    ax.text(4.5, 2.10, "1 batched forward: R1–R8 together", ha="center", va="center",
            color="white", fontsize=10, fontweight="bold")
    ax.add_patch(Rectangle((9.0, 1.92), 2.0, 0.36, fc=TEAL, ec="white"))
    ax.text(10.0, 2.10, "small prefill", ha="center", va="center", color="white", fontsize=8.5)
    ax.text(11.3, 2.10, "bounded chunk, then next step", fontsize=9.5, va="center")
    ax.text(10, 0.75, "Measured on T4 (practice.json): Pressure p95 worst gap 449.2 ms (baseline) → 197.6 ms (optimized);",
            ha="center", fontsize=9.5, style="italic")
    ax.text(10, 0.35, "decode forwards 308 → 87 batched forwards.", ha="center", fontsize=9.5, style="italic")
    save(fig, "fig5_scheduler_timeline")


# ---------------------------------------------------------------- fig4 --
def fig_results():
    d = json.loads((ROOT / "results" / "practice.json").read_text())
    variants = ["baseline", "ablation", "optimized"]
    colors = {"baseline": GREY, "ablation": AMBER, "optimized": BLUE}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    panels = [
        ("p95_ttft_ms", "p95 TTFT (ms) ↓", ["burst", "pressure"], "First-token latency (both workloads)"),
        ("p95_worst_gap_ms", "Pressure p95 worst gap (ms) ↓", ["pressure"], "Streaming gap — Pressure only"),
        ("makespan_ms", "makespan (ms) ↓", ["burst", "pressure"], "Total wall time"),
        (None, "peak allocated memory (MiB) ↓", ["burst", "pressure"], "Memory cost of the win (+8–12%)"),
    ]
    for ax, (key, ylabel, workloads, title) in zip(axes.flat, panels):
        width = 0.22
        for gi, wl in enumerate(workloads):
            for vi, v in enumerate(variants):
                if key is None:
                    val = max(t["peak_allocated_mib"] for t in d["workloads"][wl][v]["trials"])
                elif key in d["summary"][wl][v]:
                    val = d["summary"][wl][v][key]
                else:
                    continue
                x = gi + (vi - 1) * (width + 0.03)
                ax.bar(x, val, width, color=colors[v])
                ax.text(x, val * 1.02, f"{val:.0f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(len(workloads)))
        ax.set_xticklabels(workloads)
        ax.set_xlim(-0.55, len(workloads) - 0.45)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        # headroom for value labels
        top = ax.get_ylim()[1]
        ax.set_ylim(top=top * 1.12)
    handles = [Patch(fc=colors[v], label=v) for v in variants]
    fig.suptitle("T4 practice results — medians of 3 trials (exact fraction = 1.000 for every bar)",
                 fontsize=12.5, fontweight="bold")
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.94))
    fig.subplots_adjust(top=0.86, hspace=0.55, wspace=0.22, left=0.09, right=0.97, bottom=0.08)
    save(fig, "fig4_results")


if __name__ == "__main__":
    fig_engine_step()
    fig_kv_merge_split()
    fig_adaptive_chunk()
    fig_timeline()
    fig_results()
