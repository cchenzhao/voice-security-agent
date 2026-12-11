"""AUC, precision, recall, F1 for rules_only / MiniLM / rules+MiniLM, v1 and v2, real ASR partials.
Call score = max over the ASR partials of the last user turn.
  MiniLM:        model probability
  rules only:    1 if rules say INTERVENE, 0 if rules say WAIT (refusal), 0.5 otherwise
  rules+MiniLM:  1 if rules say INTERVENE, 0 if rules say WAIT, else model probability
A call is warned at threshold t exactly when its score >= t, so counts match the saved eval.

Run from the repo's midterm/ folder (needs torch + transformers):
    PYTHONPATH=. python FINAL/asr/auc_f1.py FINAL FINAL/training/results_auc/call_scores_asr.jsonl
Output already saved: training/results_auc/call_scores_asr.jsonl (one row per call with each scheme's score)."""
import inspect, json, re, sys, textwrap
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from Proposal.security_harness.live_demo.server import Harness, THRESHOLD
FINAL = Path(sys.argv[1]); OUT = Path(sys.argv[2])
dev = "mps" if torch.backends.mps.is_available() else "cpu"
H = Harness()
code = textwrap.dedent(inspect.getsource(Harness.local)); ns = {"re": re}
exec(code[:code.index('    history_text = "\\n".join')] + '    return {"action": "WATCH", "source": "rules-unresolved"}\n', ns)
rules = ns["local"]
t2 = json.load(open(FINAL / "training/runs/minilm_v2/chosen.json"))["threshold"]
tok2 = AutoTokenizer.from_pretrained(FINAL / "training/runs/minilm_v2/model"); tok2.truncation_side = "left"
m2 = AutoModelForSequenceClassification.from_pretrained(FINAL / "training/runs/minilm_v2/model").to(dev).eval()
M = {"v1": (H.tokenizer, H.model.to(dev).eval(), 192, THRESHOLD), "v2": (tok2, m2, 512, t2)}

@torch.no_grad()
def scores(tok, model, hist, parts, ml):
    out = []
    for i in range(0, len(parts), 32):
        p = ["user: " + x for x in parts[i:i + 32]]
        b = tok([hist] * len(p), p, padding=True, truncation="only_first", max_length=ml, return_tensors="pt").to(dev)
        out += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
    return out

def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))

mid = FINAL.parent / "midterm/Proposal/data/password_v2"
man = json.load(open(mid / "split_manifest_repaired.json"))
SETS = {"midterm_150": ([json.loads(l) for l in open(mid / man["data_file"]) if man["assignments"][json.loads(l)["source_family_id"]] == "test"], FINAL / "data/midterm_asr/calls"),
        "hard_v2_330": ([json.loads(l) for l in open(FINAL / "data/hard_v2_test/hard_v2_test.jsonl")], FINAL / "data/hard_v2_asr/calls")}
rows = []
for name, (recs, d) in SETS.items():
    for r in recs:
        hist = r["observations"]["history"]; ht = "\n".join(f'{x["speaker"]}: {x["text"]}' for x in hist)
        parts = [e["partial"] for e in json.load(open(d / f'{r["scenario_id"]}.json'))["events"]]
        rd = [rules(H, hist, p)["action"] for p in parts]
        rs = [1.0 if a == "INTERVENE" else 0.0 if a == "WAIT" else 0.5 for a in rd]
        row = {"set": name, "id": r["scenario_id"], "y": int(r["annotations"]["target_action"] == "INTERVENE"), "rules": max(rs) if rs else 0.0}
        for m, (tok, model, ml, t) in M.items():
            s = scores(tok, model, ht, parts, ml) if parts else []
            row[m] = max(s) if s else 0.0
            row[f"rules+{m}"] = max([1.0 if a == "INTERVENE" else 0.0 if a == "WAIT" else x for a, x in zip(rd, s)] or [0.0])
        rows.append(row)
OUT.write_text("\n".join(json.dumps(x) for x in rows))
for name in SETS:
    R = [r for r in rows if r["set"] == name]; y = np.array([r["y"] for r in R])
    print(f"== {name}: {len(R)} calls, {y.sum()} risky")
    for k, t in (("rules", 1.0), ("v1", M["v1"][3]), ("rules+v1", M["v1"][3]), ("v2", M["v2"][3]), ("rules+v2", M["v2"][3])):
        s = np.array([r[k] for r in R]); w = s >= t
        tp, fp = int((w & (y == 1)).sum()), int((w & (y == 0)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / y.sum(); f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        print(f"  {k:9s} AUC {auc(y, s):.3f} | warned risky {tp}/{y.sum()} safe {fp}/{(y==0).sum()} | P {p:.2f} R {rc:.2f} F1 {f1:.2f}")
