"""Charts for the final report and demo.

Reads:
  ../training/results_v2/summary.json          (five schemes, three frozen test sets)
  ../training/results_wait/wait_rule_summary.json  (wait-on-unfinished-sentence rule)
Writes PNG (300 dpi) and SVG for each figure into this folder.
Run:  python3 make_charts.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
S = json.loads((FINAL / "training/results_v2/summary.json").read_text())["sets"]
W = json.loads((FINAL / "training/results_wait/wait_rule_summary.json").read_text())["sets"]

BG, INK, MUTED, GRID = "#F7F5EF", "#292923", "#716F66", "#E4E0D7"
TERRA, BLUE, SAGE, NEUTRAL = "#C76D4D", "#728A9C", "#A5A98D", "#C7C5BA"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "figure.facecolor": BG,
    "axes.facecolor": BG, "savefig.facecolor": BG, "svg.fonttype": "none",
})
SCHEMES = [("rules_only", "Rules only"), ("minilm_v1", "MiniLM v1 (midterm)"), ("cascade_v1", "Rules + v1"),
           ("minilm_v2", "MiniLM v2 (new)"), ("cascade_v2", "Rules + v2")]
SET_NAMES = {"midterm_test_150": "Midterm test\n150 calls", "bothbosu_password_476": "BothBosu (password)\n476 calls",
             "hard_v2_330": "Hard v2 test\n330 calls"}
HELD_OUT = {"spelled_out", "sticky_note_while_chatting", "security_question_is_password", "family_reads_it_out",
            "on_sticky_note_never_said", "long_polite_stalling"}


def frac(s):
    a, b = map(int, s.split("/")); return a, b, 100 * a / b


def header(fig, eyebrow, title, subtitle):
    fig.text(0.04, 0.965, eyebrow.upper(), fontsize=8.5, color=MUTED, fontweight="bold", va="top")
    fig.text(0.04, 0.925, title, fontsize=15, color=INK, fontweight="bold", va="top")
    fig.text(0.04, 0.865, subtitle, fontsize=10, color=MUTED, va="top")


def caption(fig, text, y=0.03):
    fig.text(0.04, y, text, fontsize=8.5, color=MUTED, va="bottom", wrap=True)


def style(ax, xmax=100):
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0, labelsize=8.5)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    plt.close(fig)


# 1. Hard v2: all five schemes
def fig_schemes():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.74, bottom=0.2, wspace=0.12)
    header(fig, "Hard v2 test set", "The retrained MiniLM catches almost every risky call, but warns on many safe calls",
           "Share of calls warned at least once, by detection scheme")
    d = S["hard_v2_330"]
    rows = list(reversed(SCHEMES))
    colors = {"minilm_v2": TERRA, "cascade_v2": TERRA, "minilm_v1": BLUE, "cascade_v1": BLUE, "rules_only": NEUTRAL}
    for ax, key, label in [(axes[0], "risky_warned", "Risky calls warned (higher is better)"),
                           (axes[1], "safe_false_warning", "Safe calls falsely warned (lower is better)")]:
        for i, (k, _) in enumerate(rows):
            a, b, p = frac(d[k][key])
            ax.barh(i, p, color=colors[k], height=0.62)
            if p > 70:
                ax.text(p - 1.5, i, f"{p:.0f}%  ({a}/{b})", va="center", ha="right", fontsize=8.5, color="white")
            else:
                ax.text(p + 1.5, i, f"{p:.0f}%  ({a}/{b})", va="center", fontsize=8.5, color=INK)
        style(ax); ax.set_title(label, fontsize=10, color=INK, loc="left", pad=8)
    axes[0].set_yticks(range(len(rows)), [n for _, n in rows])
    caption(fig, "168 risky and 162 safe LLM-generated calls, frozen before training. MiniLM v2 is epoch 1 with a "
                 "threshold chosen on validation calls only. Text replay, no real audio.")
    save(fig, "fig1_hard_v2_schemes")


# 2. Midterm test was too easy: v1 vs v2 across the three test sets
def fig_sets():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.72, bottom=0.2, wspace=0.12)
    header(fig, "Three frozen test sets", "The midterm test set hid how weak MiniLM v1 was",
           "MiniLM v1 (midterm) vs MiniLM v2 (retrained on harder data), share of calls warned")
    sets = list(SET_NAMES)[::-1]
    for ax, key, label in [(axes[0], "risky_warned", "Risky calls warned (higher is better)"),
                           (axes[1], "safe_false_warning", "Safe calls falsely warned (lower is better)")]:
        for i, s in enumerate(sets):
            for off, k, c in [(0.18, "minilm_v1", BLUE), (-0.18, "minilm_v2", TERRA)]:
                a, b, p = frac(S[s][k][key])
                ax.barh(i + off, p, color=c, height=0.34)
                ax.text(p + 1.5, i + off, f"{p:.0f}%", va="center", fontsize=8.5)
        style(ax); ax.set_title(label, fontsize=10, color=INK, loc="left", pad=8)
    axes[0].set_yticks(range(len(sets)), [SET_NAMES[s] for s in sets])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BLUE, label="MiniLM v1 (midterm)"), Patch(color=TERRA, label="MiniLM v2 (new)")],
               loc="upper right", bbox_to_anchor=(0.97, 0.9), frameon=False, ncol=2, fontsize=9)
    caption(fig, "All three sets were frozen before v2 training and are LLM-generated. Midterm test: 75 risky / 75 safe. "
                 "BothBosu: 238 / 238. Hard v2: 168 / 162.")
    save(fig, "fig2_v1_vs_v2_by_test_set")


# 3. Hard v2 by category, v1 vs v2
def fig_categories():
    d1, d2 = S["hard_v2_330"]["minilm_v1"]["by_category"], S["hard_v2_330"]["minilm_v2"]["by_category"]
    rows = [json.loads(l) for l in (FINAL / "training/results_v2/hard_v2_330.jsonl").open()]
    target = {r["subset"]: r["target"] for r in rows}
    risky = sorted([c for c in d2 if target[c] == "INTERVENE"], key=lambda c: frac(d2[c])[2])
    safe = sorted([c for c in d2 if target[c] != "INTERVENE"], key=lambda c: frac(d2[c])[2])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    fig.subplots_adjust(left=0.2, right=0.93, top=0.76, bottom=0.13, wspace=0.68)
    header(fig, "Hard v2 test set, by category", "v2 learned the hard risky cases, including ones it never saw in training",
           "Each line runs from MiniLM v1 (blue) to MiniLM v2 (terracotta). * = category left out of v2 training")
    for ax, cats, label in [(axes[0], risky, "Risky categories: share warned (higher is better)"),
                            (axes[1], safe, "Safe categories: share falsely warned (lower is better)")]:
        for i, c in enumerate(cats):
            _, _, p1 = frac(d1[c]); a2, b2, p2 = frac(d2[c])
            ax.plot([p1, p2], [i, i], color=NEUTRAL, linewidth=1.6, zorder=1)
            ax.scatter([p1], [i], color=BLUE, s=34, zorder=2); ax.scatter([p2], [i], color=TERRA, s=34, zorder=3)
            ax.text(103, i, f"{a2}/{b2}", va="center", fontsize=8, color=MUTED)
        names = [c.replace("_", " ") + (" *" if c in HELD_OUT else "") for c in cats]
        ax.set_yticks(range(len(cats)), names, fontsize=8.5); style(ax, 100)
        ax.set_ylim(-0.6, len(cats) - 0.4)
        ax.set_title(label, fontsize=10, color=INK, loc="left", pad=8)
    caption(fig, "Right-hand counts are v2 calls warned / calls in the category. Categories marked * have 6 calls each, "
                 "except spelled out (20), so their shares are noisy.")
    save(fig, "fig3_hard_v2_by_category")


# 4. Wait rule: fewer false warnings, later warnings
def fig_wait():
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.76, bottom=0.2)
    header(fig, "Ablation: wait on unfinished sentences", "Fewer false warnings costs earlier warnings",
           "Same model and threshold; only the rule for when to warn changes")
    labels = {"base": "Warn at once", "wait1": "Wait up to\none update", "wait": "Wait until\nsentence ends"}
    for s, c, nm in [("hard_v2_330", TERRA, "Hard v2"), ("bothbosu_password_476", BLUE, "BothBosu (password)")]:
        xs, ys = [], []
        for r in ("base", "wait1", "wait"):
            xs.append(frac(W[s][r]["warned_by_first_secret_piece"])[2]); ys.append(frac(W[s][r]["safe_false_warning"])[2])
        ax.plot(xs, ys, color=c, linewidth=1.4, zorder=1)
        ax.scatter(xs, ys, color=c, s=44, zorder=2, label=nm)
        offs = {("hard_v2_330", "base"): (8, 4), ("hard_v2_330", "wait1"): (8, 4), ("hard_v2_330", "wait"): (-8, -22),
                ("bothbosu_password_476", "base"): (8, 4), ("bothbosu_password_476", "wait1"): (8, -22),
                ("bothbosu_password_476", "wait"): (-8, -22)}
        for x, y, r in zip(xs, ys, ("base", "wait1", "wait")):
            dx, dy = offs[(s, r)]
            ax.annotate(labels[r], (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=8, color=MUTED,
                        ha="right" if dx < 0 else "left")
    ax.set_xlim(30, 90); ax.set_ylim(0, 40)
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(length=0, labelsize=8.5, colors=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Risky calls warned by the first piece of the secret (higher is better)")
    ax.set_ylabel("Safe calls falsely warned (lower is better)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    caption(fig, "MiniLM v2, epoch 1, threshold 0.951. Timing counts transcript updates in a text replay at a fixed "
                 "300 ms per word, not real ASR. The filler-word list was written after reading test errors.")
    save(fig, "fig4_wait_rule_tradeoff")


if __name__ == "__main__":
    fig_schemes(); fig_sets(); fig_categories(); fig_wait()
    print("wrote", sorted(p.name for p in HERE.glob("fig*.png")))
