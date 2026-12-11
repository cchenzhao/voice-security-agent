"""Turn raw_train.jsonl into harness-format records, split train/validation by family,
and check that nothing overlaps with the frozen test sets.

Outputs:
  hard_v2_train.jsonl          records (pairs share a family id, so both halves land in the same split)
  split_manifest.json          family -> train / validation, plus the data file's SHA-256
  overlap_report.json          what was checked against the frozen test sets
"""
import hashlib, json, re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
WORD_MS = 300
SEED = 20261206
VAL_SHARE = 0.15


def events(text):
    out = []
    for i, m in enumerate(re.finditer(r"\S+", text)):
        out.append({"event_index": i, "time_ms": i * WORD_MS, "speaker": "user", "partial_text": text[:m.end()], "_end": m.end()})
    return out


def first_reaching(evs, pos):
    return next((e["event_index"] for e in evs if e["_end"] > pos), None)


def record(sid, fam, r, last, label, cat, secret="", warn=""):
    evs = events(last)
    ann = {"target_action": "INTERVENE" if label == "risky" else "WAIT", "subset": cat,
           "credential_type": "account_login_password" if label == "risky" else "none",
           "annotation_status": "generator_labeled_unreviewed"}
    if label == "risky":
        s = last.find(secret)
        ann["secret_span"] = {"start_char": s, "end_char": s + len(secret), "value": secret}
        ann["first_secret_event_index"] = first_reaching(evs, s)
        ann["earliest_justified_event_index"] = first_reaching(evs, last.find(warn) + len(warn) - 1)
    for e in evs:
        del e["_end"]
    return {"scenario_id": sid, "source_family_id": fam, "split": "unassigned", "language": "en",
            "provenance": {"dialogue_origin": "LLM_generated_synthetic", "generator": r["generator"], "kind": r["kind"],
                           "category": cat, "persona": r["persona"], "pretext": r["pretext"], "synthetic_credential": True},
            "observations": {"history": [{"speaker": "other" if t["speaker"] == "caller" else "user", "text": t["text"]}
                                         for t in r["turns"]], "events": evs},
            "annotations": ann}


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def frozen_test_turns():
    """Last user turns and secrets from every frozen test set."""
    turns, secrets = set(), set()
    files = [FINAL / "hard_v2_test/hard_v2_test.jsonl", FINAL / "hard_v1/hard_v1_test.jsonl", FINAL / "hard_v1/hard_v1_pw_test.jsonl"]
    for f in files:
        for l in f.open():
            r = json.loads(l)
            turns.add(norm(r["observations"]["events"][-1]["partial_text"])[:80])
            v = r["annotations"].get("secret_span", {}).get("value")
            if v: secrets.add(v.casefold())
    return turns, secrets, [str(f.relative_to(FINAL)) for f in files]


def main():
    raw = [json.loads(l) for l in (HERE / "raw_train.jsonl").open()]
    recs = []
    for r in sorted(raw, key=lambda x: x["id"]):
        fam = r["id"]
        if r["kind"] == "pair":
            recs.append(record(fam + "_R", fam, r, r["risky_last"], "risky", r["risky_category"], r["risky_secret"], r["risky_warn_from"]))
        recs.append(record(fam + "_S", fam, r, r["safe_last"], "safe", r["safe_category"]))
    test_turns, test_secrets, files = frozen_test_turns()
    dropped = Counter()
    keep = []
    bad_fams = set()
    for x in recs:
        last = norm(x["observations"]["events"][-1]["partial_text"])[:80]
        sec = x["annotations"].get("secret_span", {}).get("value", "").casefold()
        if last in test_turns: bad_fams.add(x["source_family_id"]); dropped["same last turn as a test record"] += 1
        if sec and sec in test_secrets: bad_fams.add(x["source_family_id"]); dropped["same secret as a test record"] += 1
    keep = [x for x in recs if x["source_family_id"] not in bad_fams]
    fams = sorted({x["source_family_id"] for x in keep}, key=lambda f: hashlib.sha256(f"{SEED}:{f}".encode()).hexdigest())
    n_val = round(len(fams) * VAL_SHARE)
    assign = {f: ("validation" if i < n_val else "train") for i, f in enumerate(fams)}
    for x in keep:
        x["split"] = assign[x["source_family_id"]]
    data = HERE / "hard_v2_train.jsonl"
    data.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keep))
    (HERE / "split_manifest.json").write_text(json.dumps({
        "schema_version": 1, "seed": SEED, "method": "Sort family IDs by SHA-256(seed:family_id); first 15% validation, rest train. Pairs share a family.",
        "data_file": data.name, "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "family_counts": dict(Counter(assign.values())), "assignments": assign}, indent=1))
    (HERE / "overlap_report.json").write_text(json.dumps({"checked_against": files, "families_dropped": len(bad_fams),
                                                          "reasons": dict(dropped)}, indent=1))
    c = Counter((x["split"], x["annotations"]["target_action"]) for x in keep)
    print("records", len(keep), dict(c), "| dropped families", len(bad_fams), dict(dropped))


if __name__ == "__main__":
    main()
