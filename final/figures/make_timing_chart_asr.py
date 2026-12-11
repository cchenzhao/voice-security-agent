"""Midterm-style timing chart for the final deck, from REAL streaming ASR (Deepgram Nova-3) on hard_v2.

Input: training/results_asr_hard_v2/per_call.jsonl (made by asr/eval_asr.py from data/hard_v2_asr/).
  T1 = ASR word timestamp of the first password word; T3 = arrival of the ASR partial that triggered the warning.
  x = T3 - T1 (ms). y = share of the 168 risky calls warned by that time (calls never warned or with no T1
  stay in the denominator, as in the midterm chart).
Legend: safe calls warned, and the same count without "hesitate_then_refuse" calls
(the user really started to say the password, then stopped).

Usage: python3 make_timing_chart_asr.py [per_call.jsonl]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "training/results_asr_hard_v2/per_call.jsonl"
mode = sys.argv[2] if len(sys.argv) > 2 else "wait"   # "wait": v2 wait rules; "layers": rules / v2 / rules + v2;
# "wait_small": the wait-rule chart sized for the right half of a slide
rows = defaultdict(list)
for line in open(src):
    r = json.loads(line)
    rows[r["scheme"]].append(r)

plt.rcParams.update({"font.family": "Arial"})
schemes = [("minilm_v2", "v2, no wait", "#006BA6", "s"),
           ("minilm_v2_wait1", "v2, wait 1 update", "#D46A00", "o"),
           ("minilm_v2_wait", "v2, wait for sentence end", "#007A53", "^"),
           ("cascade_v1", "Midterm (rules + v1)", "#9AA5AE", "D")]
if mode == "layers":  # same three layers and colors as midterm slide 6
    schemes = [("rules_only", "Rules only", "#D46A00", "o"),
               ("minilm_v2", "MiniLM v2 only", "#006BA6", "s"),
               ("cascade_v2", "Rules + MiniLM v2", "#007A53", "^")]
small = mode == "wait_small"
fig, ax = plt.subplots(figsize=(6.0, 4.2) if small else (9.9, 4.7))
summary = {}
for key, label, color, marker in schemes:
    g = rows[key]
    risky = [r for r in g if r["target"] == "INTERVENE"]
    safe = [r for r in g if r["target"] != "INTERVENE"]
    n = len(risky)
    d = sorted(r["delta_ms"] for r in risky if r["delta_ms"] is not None)
    fw = sum(r["warned"] for r in safe)
    fw_real = sum(r["warned"] and r["subset"] != "hesitate_then_refuse" for r in safe)
    y = [100 * (i + 1) / n for i in range(len(d))]
    ax.scatter(d, y, s=22, color=color, marker=marker, alpha=.85, edgecolors="white", linewidths=.3,
               label=(f"{label}  ·  warned {sum(r['warned'] for r in risky)}/{n} risky" if mode == "layers"
                      else f"{label}: {fw} safe warned ({fw_real} real)" if small
                      else f"{label}  ·  safe warned {fw} ({fw_real} without “started to say”)"))
    ax.step(d, y, where="post", color=color, alpha=.4, lw=1)
    summary[key] = {"risky_warned": sum(r["warned"] for r in risky), "with_t1": len(d),
                    "by_onset": sum(x <= 0 for x in d), "within_1s": sum(x <= 1000 for x in d),
                    "median_ms": d[len(d) // 2] if d else None, "safe_warned": fw, "safe_warned_real": fw_real}
ax.axvline(0, ls="--", lw=1, color="#666666")
ax.text(-80, 40, "Password starts", fontsize=9.5 if small else 11, color="#666666", ha="right")
ax.set_xlabel("Warning time vs. password start: T3 − T1 (ms)" if small else "Warning time relative to when the password starts: T3 − T1 (ms)", fontsize=11 if small else 13)
ax.set_ylabel("Risky calls warned by this time (%)", fontsize=11 if small else 13)
ax.set_ylim(0, 102)
ax.set_xlim(-5000, 6000)
ax.grid(True, color="#EEEEEE"); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=9.5 if small else 10.5)
fig.tight_layout()
out = HERE / "slides"
out.mkdir(exist_ok=True)
name = {"layers": "pageD_timing_asr", "wait_small": "pageE_timing_asr_small"}.get(mode, "pageE_timing_asr")
fig.savefig(out / f"{name}.png", dpi=220, facecolor="white")
fig.savefig(out / f"{name}.svg", facecolor="white")
print(json.dumps(summary, indent=1))
