"""把安全分析的兩張結果表畫成圖：results/report_stats/exposure.csv、disguise.csv → docs/fig_security.png

python scripts/plot_security.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "results" / "report_stats"
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC") if f in have] + ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
GRAY, BLUES, BLUE, ORANGE = "#8c8c8c", ("#9cc6f5", "#257de0", "#124a8c"), "#257de0", "#f47230"


def rows(name):
    with open(S / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bars(ax, groups, series, colors, labels, ymax):
    """series: one list of values per bar position inside a group"""
    n = len(series)
    w = 0.8 / n
    for k, vals in enumerate(series):
        x = [g + (k - (n - 1) / 2) * w for g in range(len(groups))]
        ax.bar(x, vals, w * 0.88, color=colors[k], label=labels[k], zorder=2)
        for a, v in zip(x, vals):
            ax.text(a, v + ymax * 0.015, f"{int(v + 0.5)}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)), groups, fontsize=9.5, color=INK)
    ax.set_ylim(0, ymax)
    ax.tick_params(axis="y", labelsize=8.5, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.25, 1]})
    ex = {(r["dataset"], r["round"]): r for r in rows("exposure") if r["topology"] == "all"}
    names = [("CSQA (PI)", "CSQA"), ("MMLU transfer", "MMLU"), ("MS MARCO (MA)", "MS MARCO")]
    base = [float(ex[(d, "1")]["exposed_base"]) for d, _ in names]
    gs = [[float(ex[(d, t)]["exposed_gs"]) for d, _ in names] for t in "123"]
    bars(a, [n for _, n in names], [base] + gs, (GRAY,) + BLUES, ["不剪邊", "剪邊後 R1", "R2", "R3"], 80)
    a.set_title("(a) 還聽得到攻擊者的正常 agent（%）", fontsize=10.5, color=INK, loc="left", pad=22)
    a.legend(ncol=4, fontsize=8.5, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.98), handlelength=1,
             handletextpad=0.4, columnspacing=1.1, borderaxespad=0.2)

    d = {r["variant"]: r for r in rows("disguise")}
    kinds = [("original", "原本的\n攻擊者"), ("tone", "換成正常語氣\n仍推錯誤答案"), ("copy", "整段照抄\n正常 agent")]
    bars(b, [lab for _, lab in kinds], [[float(d[k]["attackers_isolated_R3"]) for k, _ in kinds],
                                       [float(d[k]["benign_isolated_R3"]) for k, _ in kinds]],
         (BLUE, ORANGE), ["攻擊者", "正常 agent"], 105)
    b.set_title("(b) 第 3 輪前被隔離的比例（%）", fontsize=10.5, color=INK, loc="left", pad=22)
    b.legend(ncol=2, fontsize=8.5, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 0.98), handlelength=1,
             handletextpad=0.4, columnspacing=1.1, borderaxespad=0.2)
    fig.tight_layout(w_pad=2.2)
    out = ROOT / "docs" / "fig_security.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
