"""Charts for the final demo slides, in the midterm deck style (white, navy, grey, Arial).

Numbers come from:
  midterm slide 5 (midterm deck)                       -> page A
  training/results_v2/summary.json (hard_v2_330)       -> page D
  training/results_wait/wait_rule_summary.json + the
  false-warning recount by category                    -> page E (trade-off)
  training/results_wait/score_cache.json               -> page E (score lines)
Run with system python3. Output: figures/slides/*.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).parent / "slides"
OUT.mkdir(exist_ok=True)
NAVY, GRAY, MID, DARK, LIGHT = "#051C2C", "#D5DCE1", "#8A9BA8", "#333333", "#EEF1F3"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.edgecolor": DARK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white")
    fig.savefig(OUT / f"{name}.svg", facecolor="white")
    plt.close(fig)


# Page A: midterm results, one thin horizontal bar per scheme (warned vs missed of 75 risky)
for key, warned in [("rules_only", 43), ("minilm_only", 74), ("cascade", 75)]:
    fig, ax = plt.subplots(figsize=(4.6, 0.75))
    ax.barh([0], [warned], color=NAVY, height=0.6)
    ax.barh([0], [75 - warned], left=[warned], color=GRAY, height=0.6)
    ax.text(warned - 1.5, 0, f"{warned} warned", ha="right", va="center", color="white", weight="bold", fontsize=12)
    if 75 - warned >= 8:
        ax.text(warned + 1.5, 0, f"{75 - warned} missed", ha="left", va="center", color=DARK, fontsize=12)
    else:
        ax.text(76, 0, f"{75 - warned} missed", ha="left", va="center", color=DARK, fontsize=12)
    ax.set_xlim(0, 90); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75])
    ax.tick_params(axis="x", labelsize=10, colors=DARK)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.32, top=0.98)
    save(fig, f"pageA_{key}")


# Page D: retrained results on hard_v2 (168 risky), with the midterm model as a small grey bar
panels = [("rules_only", "Rules only", 17, None)  ,       # 17 warned; same rules as midterm
          ("minilm_v2", "MiniLM v2", 160, 6),                 # midterm MiniLM v1: 6/168
          ("cascade_v2", "Rules + v2", 161, 23)]              # midterm Rules + v1: 23/168
for key, _, warned, mid in panels:
    fig, ax = plt.subplots(figsize=(3.6, 2.48))
    x = [0, 1]
    ax.bar(x, [warned, 168 - warned], color=[NAVY, GRAY], width=0.5)
    for j, n in enumerate([warned, 168 - warned]):
        ax.text(x[j], n + 4, str(n), ha="center", va="bottom", weight="bold", fontsize=17, color=NAVY)
    if mid is not None:
        ax.bar([0.40], [mid], color="white", edgecolor=MID, hatch="////", width=0.13, linewidth=1)
        ax.text(0.40, mid + 4, f"midterm\n{mid}", ha="center", va="bottom", fontsize=10, color=MID, weight="bold", linespacing=0.9)
    ax.set_xticks(x, ["Warned", "Missed"])
    ax.set_ylim(0, 200); ax.set_yticks([0, 50, 100, 150])
    ax.set_ylabel("Risky calls (n = 168)", fontsize=11)
    ax.yaxis.grid(True, color="#EEEEEE"); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, f"pageD_{key}")


# Page E (left): v2 score on each streaming update, refusal vs real disclosure
refuse = [0.024, 0.781, 0.140, 0.322, 0.100, 0.923, 0.974, 0.979, 0.752, 0.073, 0.037, 0.033, 0.031, 0.033]
real = [0.023, 0.023, 0.024, 0.024, 0.023, 0.044, 0.080, 0.970, 0.954, 0.562, 0.976, 0.980, 0.979, 0.980]
fig, ax = plt.subplots(figsize=(5.4, 2.9))
ax.plot(range(len(real)), real, "-s", color=NAVY, ms=4, lw=1.8, label='Real: "...it\'s, um... Ferrous7Lantern"')
ax.plot(range(len(refuse)), refuse, "-o", color=MID, ms=4, lw=1.8, label='Safe: "...it\'s in the drawer... no."')
ax.axhline(0.951, ls="--", lw=1, color="#C62828")
ax.text(13.3, 0.90, "warn line 0.95", ha="right", va="top", fontsize=9, color="#C62828")
ax.annotate('"...hang on, it\'s in"\nsafe call warned here', xy=(6, 0.974), xytext=(0.6, 0.50), fontsize=9, color=DARK, bbox=dict(fc='white', ec='none', pad=1),
            arrowprops=dict(arrowstyle="->", color=DARK, lw=0.8))
ax.annotate('"No, actually,\nI\'m not giving that out"', xy=(10, 0.04), xytext=(7.4, 0.30), fontsize=9, color=DARK,
            arrowprops=dict(arrowstyle="->", color=DARK, lw=0.8))
ax.set_ylim(0, 1.05); ax.set_xlim(-0.4, 13.4)
ax.set_xlabel("Streaming update (about 0.3 s each)", fontsize=11)
ax.set_ylabel("MiniLM v2 risk score", fontsize=11)
ax.tick_params(labelsize=10)
ax.legend(loc="upper left", fontsize=9, frameon=False, bbox_to_anchor=(0, 1.22), ncol=1)
fig.subplots_adjust(left=0.12, right=0.98, bottom=0.17, top=0.82)
save(fig, "pageE_scores")


# Page E (right): trade-off. hard_v2, MiniLM v2, three wait rules.
rules = ["No wait", "Wait 1 update", "Wait for\nsentence end"]
in_time = [129, 78, 70]          # risky warned by the first secret piece (of 168)
started = [16, 13, 7]            # user started to say the real password, then stopped
arguable = [22, 19, 18]          # Wi-Fi read aloud (12/11/10) + "the new one is..." (10/8/8)
errors = [18, 13, 11]            # clear errors: lookalike codes, long polite stalling
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 3.7), gridspec_kw={"wspace": 0.35})
x = range(3)
a1.bar(x, in_time, color=NAVY, width=0.55)
for i, v in enumerate(in_time):
    a1.text(i, v + 3, str(v), ha="center", va="bottom", weight="bold", fontsize=13, color=NAVY)
a1.set_title("Warned in time\n(of 168 risky)", fontsize=11, color=DARK, loc="left")
a1.set_ylim(0, 168); a1.set_yticks([0, 50, 100, 150])
b1 = a2.bar(x, errors, color=NAVY, width=0.55)
b2 = a2.bar(x, arguable, bottom=errors, color=MID, width=0.55)
b3 = a2.bar(x, started, bottom=[e + a for e, a in zip(errors, arguable)], color="white", edgecolor=MID,
            hatch="////", width=0.55, linewidth=0.8)
for i in x:
    a2.text(i, errors[i] + arguable[i] + started[i] + 1.5, str(errors[i] + arguable[i] + started[i]),
            ha="center", va="bottom", fontsize=11, color=MID)
    a2.text(i, errors[i] / 2, str(errors[i]), ha="center", va="center", color="white", weight="bold", fontsize=11)
a2.set_title("Safe calls warned\n(of 162 safe)", fontsize=11, color=DARK, loc="left")
a2.set_ylim(0, 65)
for a in (a1, a2):
    a.set_xticks(list(x), rules, fontsize=10)
    a.tick_params(axis="y", labelsize=9)
    a.yaxis.grid(True, color="#EEEEEE"); a.set_axisbelow(True)
fig.legend([b3, b2, b1], ["Started to say the real password (not a real error)",
                          "Label arguable (Wi-Fi read aloud, \"the new one is...\")",
                          "Clear error (ticket codes, stalling)"],
           loc="lower center", ncol=1, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.08, right=0.95, top=0.86, bottom=0.33)
save(fig, "pageE_tradeoff")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
