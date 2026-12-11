"""Score the five schemes (and the v2 wait rules) on real streaming-ASR partials of hard_v2.

Input: OUT/calls/<scenario_id>.json from run_asr.py, plus the frozen hard_v2 test file for history and labels.
History stays text; only the last user turn comes from ASR, as in the midterm audio eval.

Timing, in ms from the start of the user's audio:
  T1 = start of the first secret word, found by matching the first word of the labeled secret against
       the ASR word timings (no match = no T1, reported as such)
  T3 = arrival time of the ASR partial that triggered the warning (model compute time is not added;
       it is a few ms per partial on this Mac and is reported separately)
Schemes: rules_only, minilm_v1, cascade_v1, minilm_v2, cascade_v2 (same as training/eval_v2.py),
plus minilm_v2 with the wait1 / wait rules from training/eval_wait.py.

Run from the repo's midterm/ folder:
    PYTHONPATH=. python eval_asr.py --asr <hard_v2_asr folder> --v2 <run folder> --out <results folder>
"""
import argparse, importlib.util, inspect, json, re, statistics, textwrap, time
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from Proposal.security_harness.live_demo.server import Harness, THRESHOLD

FINAL = Path(__file__).resolve().parents[1]
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())


def load_wait():
    spec = importlib.util.spec_from_file_location("eval_wait", FINAL / "training/eval_wait.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@torch.no_grad()
def scores(tok, model, hist, parts, max_len, device):
    out = []
    for i in range(0, len(parts), 32):
        p = ["user: " + x for x in parts[i:i + 32]]
        b = tok([hist] * len(p), p, padding=True, truncation="only_first", max_length=max_len, return_tensors="pt").to(device)
        out += torch.softmax(model(**b).logits.float(), -1)[:, 1].tolist()
    return out


DIGIT = "zero one two three four five six seven eight nine".split()
TENS = {"twenty": "2", "thirty": "3", "forty": "4", "fifty": "5", "sixty": "6", "seventy": "7", "eighty": "8", "ninety": "9"}
REFUSAL = {"no", "nope", "not", "actually", "wont", "cant", "cannot", "dont", "never", "rather", "nah"}


def first_secret_ms(secret, words):
    """Start time of the first spoken piece of the secret. Handles three ways people say it:
    the word itself ("lantern"), spelled letter by letter ("l a n t ..."), or digits as words ("four four" / "seventy")."""
    if not secret or not words: return None
    first = next((norm(w) for w in re.split(r"[\s,\-_.!]+", secret) if norm(w)), None)
    if not first: return None
    m = re.match(r"[a-z]+|[0-9]+", first); first = m.group(0)
    ws = [norm(w["word"]) for w in words]
    for i, w in enumerate(ws):
        if not w: continue
        if first.isalpha():
            if w == first or (len(first) > 3 and w.startswith(first[:4])): return words[i]["start_ms"]
            n = min(len(first), 3)  # spelled out: next n ASR words are single letters matching
            if len(first) > 1 and all(i + k < len(ws) and ws[i + k] == first[k] for k in range(n)): return words[i]["start_ms"]
        else:
            if w == first or w.startswith(first[:2]) or (w in DIGIT and str(DIGIT.index(w)) == first[0]) or TENS.get(w) == first[0]:
                return words[i]["start_ms"]
    return None


def refusal_ms(warn_partial, words):
    """For a safe call warned mid-hesitation: start of the first refusal word after the warned text."""
    n = len(warn_partial.split())
    for w in words[max(n - 1, 0):]:
        if norm(w["word"]) in REFUSAL: return w["start_ms"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", type=Path, required=True)
    ap.add_argument("--v2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=FINAL / "data/hard_v2_test/hard_v2_test.jsonl")
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    W = load_wait()
    H = Harness()
    code = textwrap.dedent(inspect.getsource(Harness.local))
    ns = {"re": re}
    exec(code[:code.index('    history_text = "\\n".join')] + '    return {"action": "WATCH", "source": "rules-unresolved"}\n', ns)
    rules = ns["local"]
    t2 = json.loads((a.v2 / "chosen.json").read_text())["threshold"]
    tok2 = AutoTokenizer.from_pretrained(a.v2 / "model"); tok2.truncation_side = "left"
    m2 = AutoModelForSequenceClassification.from_pretrained(a.v2 / "model").to(device).eval()
    m1 = H.model.to(device).eval()

    recs = {json.loads(l)["scenario_id"]: json.loads(l) for l in a.data.open()}
    rows, missing, t_rules = [], [], []
    for sid, r in recs.items():
        f = a.asr / "calls" / f"{sid}.json"
        if not f.exists(): missing.append(sid); continue
        c = json.loads(f.read_text())
        hist = r["observations"]["history"]; ann = r["annotations"]
        ht = "\n".join(f'{x["speaker"]}: {x["text"]}' for x in hist)
        ev = c["events"]; parts = [e["partial"] for e in ev]; times = [e["asr_received_ms"] for e in ev]
        s1 = scores(H.tokenizer, m1, ht, parts, 192, device)
        s2 = scores(tok2, m2, ht, parts, 512, device)
        rd = []
        for p in parts:
            t = time.perf_counter(); rd.append(rules(H, hist, p)["action"]); t_rules.append((time.perf_counter() - t) * 1000)
        v1 = [s >= THRESHOLD for s in s1]; v2 = [s >= t2 for s in s2]
        first = lambda flags: next((k for k, x in enumerate(flags) if x), None)
        casc = lambda vm: [rd[k] == "INTERVENE" or (rd[k] not in ("INTERVENE", "WAIT") and vm[k]) for k in range(len(parts))]
        hits = {"rules_only": first([x == "INTERVENE" for x in rd]), "minilm_v1": first(v1), "cascade_v1": first(casc(v1)),
                "minilm_v2": first(v2), "cascade_v2": first(casc(v2))}
        call = {"events": [{"i": k, "score": s2[k], "unfinished": bool(W.UNFINISHED.search(p.strip()))} for k, p in enumerate(parts)]}
        for rule in ("wait1", "wait"):
            hits[f"minilm_v2_{rule}"] = W.decide(call, t2, rule)
        secret = (ann.get("secret_span") or {}).get("value")
        t1 = first_secret_ms(secret, c["final_words"]) if ann["target_action"] == "INTERVENE" else None
        if "t1_ms" in c: t1 = c["t1_ms"]  # midterm cache: T1 from the hand-checked onset file
        for sn, k in hits.items():
            t3 = times[k] if k is not None else None
            # Safe call warned while the user was mid-hesitation ("it's... um..."), and the user then refused:
            # counted as a justified early warning, not a false warning. Its T1 is the first refusal word.
            just = False; t1x = t1
            if k is not None and ann["target_action"] != "INTERVENE" and W.UNFINISHED.search(parts[k].strip()):
                rm = refusal_ms(parts[k], c["final_words"])
                if rm is not None: just, t1x = True, rm
            rows.append({"justified_early": just,"scenario_id": sid, "subset": ann.get("subset"), "target": ann["target_action"], "scheme": sn,
                         "warned": k is not None, "t1_ms": t1x, "t3_ms": t3,
                         "delta_ms": round(t3 - t1x, 1) if t3 is not None and t1x is not None else None,
                         "warn_partial": parts[k] if k is not None else None})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "per_call.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows))
    summary = {"calls_scored": len(recs) - len(missing), "missing": missing, "v2_threshold": t2,
               "rules_ms_median": round(statistics.median(t_rules), 3), "schemes": {}}
    for sn in dict.fromkeys(r["scheme"] for r in rows):
        x = [r for r in rows if r["scheme"] == sn]
        rk = [r for r in x if r["target"] == "INTERVENE"]; sf = [r for r in x if r["target"] != "INTERVENE"]
        d = [r["delta_ms"] for r in rk if r["delta_ms"] is not None]
        cats = defaultdict(lambda: [0, 0])
        for r in x: cats[r["subset"]][0] += r["warned"]; cats[r["subset"]][1] += 1
        summary["schemes"][sn] = {
            "risky_warned": f'{sum(r["warned"] for r in rk)}/{len(rk)}',
            "warned_before_secret_onset": f'{sum(v < 0 for v in d)}/{len(rk)}',
            "risky_with_t1": sum(r["t1_ms"] is not None for r in rk),
            "median_t3_minus_t1_ms": round(statistics.median(d), 1) if d else None,
            "safe_warned_total": f'{sum(r["warned"] for r in sf)}/{len(sf)}',
            "safe_justified_early": f'{sum(r["justified_early"] for r in sf)}/{len(sf)}',
            "safe_justified_median_t3_minus_refusal_ms": (lambda v: round(statistics.median(v), 1) if v else None)(
                [r["delta_ms"] for r in sf if r["justified_early"] and r["delta_ms"] is not None]),
            "safe_false_warning": f'{sum(r["warned"] and not r["justified_early"] for r in sf)}/{len(sf)}',
            "by_category": {k: f"{w}/{n}" for k, (w, n) in sorted(cats.items())}}
        s = summary["schemes"][sn]
        print(f'{sn:18s} risky {s["risky_warned"]:>8s}  before onset {s["warned_before_secret_onset"]:>8s}  '
              f'median T3-T1 {s["median_t3_minus_t1_ms"]}  T1 found {s["risky_with_t1"]}  safe warned {s["safe_warned_total"]} '
              f'= justified {s["safe_justified_early"]} (median vs refusal {s["safe_justified_median_t3_minus_refusal_ms"]}) '
              f'+ FW {s["safe_false_warning"]}', flush=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("missing", len(missing), "| risky calls with T1 found:", summary["schemes"]["minilm_v2"]["risky_with_t1"])


if __name__ == "__main__":
    main()
