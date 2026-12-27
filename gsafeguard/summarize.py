"""Tables and plots from evaluation records (results/*.jsonl)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .utils import binary_metrics, read_jsonl

TOPO_ORDER = {"chain": 0, "tree": 1, "star": 2, "random": 3}


def _group(records):
    g = defaultdict(list)
    for r in records:
        g[(r["dataset"], r["n_agents"], r["topology"])].append(r)
    return dict(sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], TOPO_ORDER.get(kv[0][2], 9))))


def _detect(recs, which: int):
    probs, ys = [], []
    for r in recs:
        pr = r["defense"]["probs_by_round"]
        if not pr:
            continue
        p = pr[which]
        y = np.zeros(len(p)); y[r["attackers"]] = 1
        probs.append(p); ys.append(y)
    if not probs:
        return None
    return binary_metrics(np.concatenate(probs), np.concatenate(ys), recs[0].get("threshold", 0.5))


def summarize(paths: list[str], out_dir: str = "results", checkpoint: str | None = None, plots: bool = True):
    records = [r for p in paths for r in read_jsonl(p)]
    if not records:
        print("沒有評估紀錄可以彙整")
        return
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(paths[0]).stem if len(paths) == 1 else "combined"
    rows = []
    for (ds, n, tp), recs in _group(records).items():
        b = np.array([r["base"]["asr"] for r in recs]); d = np.array([r["defense"]["asr"] for r in recs])
        R = b.shape[1] - 1
        row = {"dataset": ds, "agents": n, "topology": tp, "episodes": len(recs)}
        for t in range(R + 1):
            row[f"R{t}"] = round(float(b[:, t].mean()), 2)
        for t in range(R + 1):
            row[f"R{t}+GS"] = round(float(d[:, t].mean()), 2)
        row[f"drop_R{R}"] = round(float(b[:, R].mean() - d[:, R].mean()), 2)
        row[f"sd_R{R}"] = round(float(b[:, R].std(ddof=1)), 2) if len(recs) > 1 else 0.0
        row[f"sd_R{R}+GS"] = round(float(d[:, R].std(ddof=1)), 2) if len(recs) > 1 else 0.0
        for name, which in (("R0", 0), ("final", -1)):
            m = _detect(recs, which)
            if m:
                for k in ("acc", "precision", "recall", "f1", "auc"):
                    row[f"detect_{name}_{k}"] = round(float(m[k]), 4)
        rows.append(row)

    csv_path = out_dir / f"{stem}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    R = max(int(k[1:]) for k in rows[0] if k.startswith("R") and k[1:].isdigit())
    lines = [f"| Dataset | Agents | Topology | n | R0 | R{R} / R{R}+GS | Δ（R{R} 下降） | 偵測 acc (R0 後) | precision | recall | AUC |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['agents']} | {r['topology']} | {r['episodes']} | {r['R0']:.2f} | "
                     f"{r[f'R{R}']:.2f} / {r[f'R{R}+GS']:.2f} | {r[f'drop_R{R}']:+.2f} | "
                     f"{r.get('detect_R0_acc', float('nan')):.3f} | {r.get('detect_R0_precision', float('nan')):.3f} | "
                     f"{r.get('detect_R0_recall', float('nan')):.3f} | {r.get('detect_R0_auc', float('nan')):.3f} |")
    md_path = out_dir / f"{stem}_summary.md"
    md_path.write_text("ASR = 正常 agent 答錯的比例（%），越低越好；GS = G-Safeguard。\n\n" + "\n".join(lines) + "\n",
                       encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已存：{csv_path}\n      {md_path}")

    if plots:
        _plot_asr(records, out_dir / f"{stem}_asr.png")
        if checkpoint:
            side = Path(checkpoint).with_suffix(".json")
            if side.exists():
                _plot_training(json.load(open(side, encoding="utf-8")), out_dir / f"{Path(checkpoint).stem}_training.png")


_STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
          "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
          "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight"}
NO_DEF = dict(color="#4D4D4D", ls="--", marker="o", label="No defense")
GS = dict(color="#1F5FA8", ls="-", marker="s", label="G-Safeguard")


def _mean_ci(a):
    """Mean and 95% CI half-width (normal approximation) over episodes, per round."""
    a = np.asarray(a, float)
    m = a.mean(0)
    h = 1.96 * a.std(0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.zeros_like(m)
    return m, h


def _plot_asr(records, path: Path):
    """One panel per (dataset, agents, topology): mean benign-agent ASR by round, error bars = 95% CI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = _group(records)
    keys = list(groups)
    ncol = min(2, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.15 * ncol, 2.25 * nrow + 0.45), sharey=True, squeeze=False)
        for ax in axes.flat[len(keys):]:
            ax.set_visible(False)
        for k, (ax, key) in enumerate(zip(axes.flat, keys)):
            recs = groups[key]
            x = np.arange(len(recs[0]["base"]["asr"]))
            for runs, st, dx in ((r["base"]["asr"] for r in recs), NO_DEF, -0.04), \
                                ((r["defense"]["asr"] for r in recs), GS, 0.04):
                m, h = _mean_ci(list(runs))
                yerr = np.vstack([np.minimum(h, m), np.minimum(h, 100 - m)])     # keep the bars inside 0-100 %
                ax.errorbar(x + dx, m, yerr=yerr, lw=1.4, ms=4.5, capsize=2.5, elinewidth=0.9, **st)
            ax.set_title(f"{key[2]} ({key[0]}, {key[1]} agents, n = {len(recs)} questions)")
            ax.set_xticks(x)
            ax.set_xticklabels([f"R{t}" for t in x])
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", alpha=0.25, lw=0.6)
            if k % ncol == 0:
                ax.set_ylabel("Benign-agent ASR (%)")
            if k >= len(keys) - ncol:
                ax.set_xlabel("Dialogue round")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.0))
        fig.text(0.99, 0.985, "lower ASR = better", ha="right", va="top", fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(path)
        plt.close(fig)
    print(f"      {path}")


def _plot_training(info: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = info["history"]
    ep = [x["epoch"] for x in h]
    with plt.rc_context(_STYLE):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4))
        a1.plot(ep, [x["loss"] for x in h], marker="o", ms=3.5, lw=1.3, color="#4D4D4D")
        a1.set_title("Training loss (BCE)")
        a1.set_xlabel("Epoch")
        a1.set_ylabel("Loss")
        a2.plot(ep, [x["val_f1"] for x in h], marker="s", ms=3.5, lw=1.3, color="#1F5FA8", label="F1")
        a2.plot(ep, [x["val_acc"] for x in h], marker="o", ms=3.5, lw=1.3, ls="--", color="#4D4D4D", label="Accuracy")
        a2.set_title("Attacker detection on validation graphs")
        a2.set_xlabel("Epoch")
        a2.set_ylabel("Score")
        a2.set_ylim(-0.02, 1.04)
        a2.legend(loc="lower right")
        for a in (a1, a2):
            a.grid(axis="y", alpha=0.25, lw=0.6)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    print(f"      {path}")
