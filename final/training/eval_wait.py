"""Test a "wait on unfinished sentences" rule for MiniLM v2, without retraining.

Problem seen in the hard_v2 analysis: most v2 false warnings fire on a user update that stops mid-sentence,
for example "Okay, it's... um...". At that moment a real disclosure and a refusal look the same.

Rule tested here: if the score is over the threshold but the update ends on a filler or linking word
(see UNFINISHED), do not warn yet; decide on a later update.
  base   warn on the first update with score >= threshold (same as eval_v2.py)
  wait1  if the update is unfinished, wait; warn on the next update if its score >= threshold,
         whatever its ending (at most one extra update of delay per trigger)
  wait   keep waiting while updates are unfinished; warn on the first finished update over threshold
The last update of a turn always counts as finished.

The UNFINISHED pattern was written from the analysis of hard_v2 false warnings, so the rule was
designed after looking at test errors. It is reported on validation first, then on the test sets.
The threshold is the one chosen on validation in training (chosen.json); nothing is tuned here.

Step 1 scores every update once and saves the scores (score_cache.json). Step 2 applies the rules.
Run from the repo's midterm/ folder:
    PYTHONPATH=. python eval_wait.py --v2 <run folder> --out <results folder>
"""
import argparse, importlib.util, json, re
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FINAL = Path(__file__).resolve().parents[1]
UNFINISHED = re.compile(
    r"(\.\.\.|…|,|:|-|\b(um+|uh+|er+|hm+|it'?s|is|are|was|the|my|a|an|and|so|like|one'?s|that'?s))\W*$", re.I)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def datasets(research):
    tv2 = load_module("train_v2", FINAL / "training/train_v2.py")
    mid = research / "Proposal/data/password_v2"
    man = json.loads((mid / "split_manifest_repaired.json").read_text())
    midterm = [json.loads(l) for l in (mid / man["data_file"]).open()]
    load = lambda p: [json.loads(l) for l in p.open()]
    return {"validation_288": tv2.load(research)["validation"],
            "midterm_test_150": [r for r in midterm if man["assignments"][r["source_family_id"]] == "test"],
            "bothbosu_password_476": load(FINAL / "data/hard_v1/hard_v1_pw_test.jsonl"),
            "hard_v2_330": load(FINAL / "data/hard_v2_test/hard_v2_test.jsonl")}


@torch.no_grad()
def score_calls(rows, tok, model, device):
    out = []
    for r in rows:
        hist = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in r["observations"]["history"])
        ev = r["observations"]["events"]; scores = []
        for i in range(0, len(ev), 32):
            parts = ["user: " + e["partial_text"] for e in ev[i:i + 32]]
            b = tok([hist] * len(parts), parts, padding=True, truncation="only_first", max_length=512,
                    return_tensors="pt").to(device)
            scores += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
        ann = r["annotations"]
        out.append({"scenario_id": r["scenario_id"], "subset": ann.get("subset", ann.get("credential_type")),
                    "target": ann["target_action"], "first_secret": ann.get("first_secret_event_index"),
                    "events": [{"i": e["event_index"], "score": s, "unfinished": bool(UNFINISHED.search(e["partial_text"].strip()))}
                               for e, s in zip(ev, scores)]})
    return out


def decide(call, t, rule):
    ev = call["events"]; pending = False
    for k, e in enumerate(ev):
        last = k == len(ev) - 1
        over = e["score"] >= t
        if rule == "base" and over: return e["i"]
        if rule == "wait1":
            if pending and over: return e["i"]
            pending = False
            if over:
                if e["unfinished"] and not last: pending = True
                else: return e["i"]
        if rule == "wait" and over and (not e["unfinished"] or last): return e["i"]
    return None


def summarize(calls, t, rule):
    rk = [c for c in calls if c["target"] == "INTERVENE"]; sf = [c for c in calls if c["target"] != "INTERVENE"]
    hits = {c["scenario_id"]: decide(c, t, rule) for c in calls}
    by_secret = lambda c: hits[c["scenario_id"]] is not None and c["first_secret"] is not None and hits[c["scenario_id"]] <= c["first_secret"]
    cats = defaultdict(lambda: [0, 0])
    for c in calls: cats[c["subset"]][0] += hits[c["scenario_id"]] is not None; cats[c["subset"]][1] += 1
    return {"risky_warned": f'{sum(hits[c["scenario_id"]] is not None for c in rk)}/{len(rk)}',
            "warned_by_first_secret_piece": f'{sum(by_secret(c) for c in rk)}/{len(rk)}',
            "safe_false_warning": f'{sum(hits[c["scenario_id"]] is not None for c in sf)}/{len(sf)}',
            "by_category": {k: f"{w}/{n}" for k, (w, n) in sorted(cats.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", type=Path, default=Path("."))
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t = json.loads((a.v2 / "chosen.json").read_text())["threshold"]
    cache = a.out / "score_cache.json"
    if cache.exists():
        allcalls = json.loads(cache.read_text())
    else:
        tok = AutoTokenizer.from_pretrained(a.v2 / "model"); tok.truncation_side = "left"
        model = AutoModelForSequenceClassification.from_pretrained(a.v2 / "model").to(device).eval()
        allcalls = {}
        for name, rows in datasets(a.research).items():
            allcalls[name] = score_calls(rows, tok, model, device)
            print("scored", name, len(rows), flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(allcalls))
    summary = {"threshold": t, "sets": {}}
    for name, calls in allcalls.items():
        summary["sets"][name] = {rule: summarize(calls, t, rule) for rule in ("base", "wait1", "wait")}
        print(name, {r: (v["risky_warned"], v["warned_by_first_secret_piece"], v["safe_false_warning"])
                     for r, v in summary["sets"][name].items()}, flush=True)
    (a.out / "wait_rule_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
