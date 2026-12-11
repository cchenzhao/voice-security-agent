"""Midterm-style timing chart for the final deck (page E).

For each risky hard_v2 call: when did the warning come, relative to the moment the
user starts saying the password (first secret piece)? Plotted as "share of risky calls
warned by this time", one curve per wait rule, like midterm slide 6.

Time = ASR update time_ms of the warning update minus time_ms of the first-secret update.
Model compute time is not added (midterm T3 included it; here the updates are replayed).

Usage: python3 make_timing_chart.py <score_cache.json> <hard_v2_test.jsonl> [midterm_per_call.jsonl]
Defaults: ../training/results_wait/score_cache.json, ../data/hard_v2_test/hard_v2_test.jsonl
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "training/results_wait/score_cache.json"
test = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "data/hard_v2_test/hard_v2_test.jsonl"
T = 0.9507583975791931


def decide(call, rule):
    """Same three rules as training/eval_wait.py."""
    ev = call["events"]
    pending = False
    for k, e in enumerate(ev):
        last = k == len(ev) - 1
        over = e["score"] >= T
        if rule == "base" and over:
            return e["i"]
        if rule == "wait1":
            if pending and over:
                return e["i"]
            pending = False
            if over:
                if e["unfinished"] and not last:
                    pending = True
                else:
                    return e["i"]
        if rule == "wait" and over and (not e["unfinished"] or last):
            return e["i"]
    return None


calls = json.load(open(cache))["hard_v2_330"]
times = {}
for line in open(test):
    r = json.loads(line)
    times[r["scenario_id"]] = [e["time_ms"] for e in r["observations"]["events"]]

risky = [c for c in calls if c["target"] == "INTERVENE"]
safe = [c for c in calls if c["target"] != "INTERVENE"]
n = len(risky)

rules = [("base", "No wait", "#006BA6", "s"),
         ("wait1", "Wait 1 update", "#D46A00", "o"),
         ("wait", "Wait for sentence end", "#007A53", "^")]
fw_real = {"base": 40, "wait1": 32, "wait": 29}   # false warnings without "started to say" cases (recount)

fig, ax = plt.subplots(figsize=(9.9, 4.7))
plt.rcParams.update({"font.family": "Arial"})
summary = {}
for key, label, color, marker in rules:
    d = []
    for c in risky:
        w = decide(c, key)
        if w is None:
            continue
        t = times[c["scenario_id"]]
        d.append(t[w] - t[c["first_secret"]])
    d.sort()
    fw = sum(decide(c, key) is not None for c in safe)
    y = [100 * (i + 1) / n for i in range(len(d))]
    ax.scatter(d, y, s=22, color=color, marker=marker, alpha=.85, edgecolors="white", linewidths=.3,
               label=f"{label}  ·  false warnings {fw} ({fw_real[key]} real)")
    ax.step(d, y, where="post", color=color, alpha=.4, lw=1)
    summary[key] = dict(warned=len(d), by_onset=sum(x <= 0 for x in d), false_warnings=fw,
                        median_ms=d[len(d) // 2])
ax.axvline(0, ls="--", lw=1, color="#666666")
ax.text(60, 3, "Password starts", fontsize=11, color="#666666")
ax.set_xlabel("Warning time relative to when the password starts (ms)", fontsize=13)
ax.set_ylabel("Risky calls warned by this time (%)", fontsize=13)
ax.set_ylim(0, 102)
ax.set_xlim(-5000, 4000)  # a few early warnings (down to about -9 s) sit left of the frame; they still count
ax.grid(True, color="#EEEEEE"); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=11)
fig.tight_layout()
out = HERE / "slides"
out.mkdir(exist_ok=True)
fig.savefig(out / "pageE_timing.png", dpi=220, facecolor="white")
fig.savefig(out / "pageE_timing.svg", facecolor="white")
print(json.dumps(summary, indent=1))
