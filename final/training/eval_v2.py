"""Compare the midterm detector with MiniLM v2 on every frozen test set.

Schemes per call (stop at the first INTERVENE):
  rules_only        midterm rules only
  minilm_v1         midterm MiniLM (192 tokens, history cut from the end, threshold 0.9498)
  cascade_v1        midterm rules first, then MiniLM v1   (the midterm system)
  minilm_v2         new MiniLM (512 tokens, history cut from the start, threshold from validation)
  cascade_v2        midterm rules first, then MiniLM v2
Run from the repo's midterm/ folder:  python eval_v2.py --v2 <run folder> --out <results folder>
Text replay with fixed 300 ms per word; no ASR timing.
"""
import argparse, inspect, json, re, textwrap
from collections import Counter, defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from Proposal.security_harness.live_demo.server import Harness, THRESHOLD, LOW_RISK

FINAL = Path(__file__).resolve().parents[1]


def test_sets(research):
    mid = research / "Proposal/data/password_v2"
    man = json.loads((mid / "split_manifest_repaired.json").read_text())
    midterm = [json.loads(l) for l in (mid / man["data_file"]).open()]
    midterm = [r for r in midterm if man["assignments"][r["source_family_id"]] == "test"]
    load = lambda p: [json.loads(l) for l in p.open()]
    return {"midterm_test_150": midterm,
            "bothbosu_password_476": load(FINAL / "data/hard_v1/hard_v1_pw_test.jsonl"),
            "hard_v2_330": load(FINAL / "data/hard_v2_test/hard_v2_test.jsonl")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", type=Path, default=Path("."))
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    H = Harness()
    code = textwrap.dedent(inspect.getsource(Harness.local))
    needle = '    history_text = "\\n".join'
    ns = {"re": re}
    exec(code[:code.index(needle)] + '    return {"action": "WATCH", "source": "rules-unresolved"}\n', ns)
    rules = ns["local"]
    cfg = json.loads((a.v2 / "chosen.json").read_text())
    tok2 = AutoTokenizer.from_pretrained(a.v2 / "model"); tok2.truncation_side = "left"
    m2 = AutoModelForSequenceClassification.from_pretrained(a.v2 / "model").eval()
    t2 = cfg["threshold"]

    def score(tok, model, hist, partial, max_len):
        ht = "\n".join(f'{x["speaker"]}: {x["text"]}' for x in hist)
        b = tok(ht, "user: " + partial, return_tensors="pt", truncation="only_first", max_length=max_len)
        with torch.inference_mode():
            return float(torch.softmax(model(**b).logits, -1)[0, 1])

    def v1(h, p):
        s = score(H.tokenizer, H.model, h, p, 192)
        return {"action": "INTERVENE" if s >= THRESHOLD else "WATCH", "source": "minilm_v1"}

    def v2(h, p):
        s = score(tok2, m2, h, p, 512)
        return {"action": "INTERVENE" if s >= t2 else "WATCH", "source": "minilm_v2"}

    def cascade(model_fn):
        def f(h, p):
            d = rules(H, h, p)
            return d if d["action"] in ("INTERVENE", "WAIT") else model_fn(h, p)
        return f

    schemes = {"rules_only": lambda h, p: rules(H, h, p), "minilm_v1": v1, "cascade_v1": cascade(v1),
               "minilm_v2": v2, "cascade_v2": cascade(v2)}
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"v2_threshold": t2, "v2_epoch": cfg["epoch"], "sets": {}}
    for name, recs in test_sets(a.research).items():
        rows = []
        for r in recs:
            hist = r["observations"]["history"]; ann = r["annotations"]
            for sn, fn in schemes.items():
                hit = None
                for e in r["observations"]["events"]:
                    d = fn(hist, e["partial_text"])
                    if d["action"] == "INTERVENE":
                        hit = (e["event_index"], d["source"]); break
                fs = ann.get("first_secret_event_index")
                rows.append({"scenario_id": r["scenario_id"], "subset": ann.get("subset", ann.get("credential_type")),
                             "target": ann["target_action"], "scheme": sn, "warned": hit is not None,
                             "warn_event": hit[0] if hit else None, "source": hit[1] if hit else None,
                             "before_secret": bool(hit and fs is not None and hit[0] < fs)})
        (a.out / f"{name}.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
        s = {}
        for sn in schemes:
            x = [r for r in rows if r["scheme"] == sn]
            rk = [r for r in x if r["target"] == "INTERVENE"]; sf = [r for r in x if r["target"] == "WAIT"]
            cats = defaultdict(lambda: [0, 0])
            for r in x: cats[r["subset"]][0] += r["warned"]; cats[r["subset"]][1] += 1
            s[sn] = {"risky_warned": f'{sum(r["warned"] for r in rk)}/{len(rk)}',
                     "warned_before_secret": f'{sum(r["before_secret"] for r in rk)}/{len(rk)}',
                     "safe_false_warning": f'{sum(r["warned"] for r in sf)}/{len(sf)}',
                     "by_category": {k: f"{w}/{n}" for k, (w, n) in sorted(cats.items())}}
        summary["sets"][name] = s
        print(name, {k: (v["risky_warned"], v["safe_false_warning"]) for k, v in s.items()}, flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
