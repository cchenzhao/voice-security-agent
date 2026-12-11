"""Turn raw.jsonl into the harness format, flag records that look wrong, and write a review sheet.

Outputs:
  hard_v2_test.jsonl         records in the same schema as data/password_v2 (history + partial events)
  hard_v2_test_review.csv    one row per record, flagged rows first, for hand-checking
Freeze (record the SHA-256) only after the review is done.
"""
import csv, json, re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD_MS = 300
KEYWORD = re.compile(r"\b(pass ?words?|pass ?codes?|pins?)\b", re.I)
REFUSE = re.compile(r"\b(no\b|not (?:going to|gonna|comfortable)|won'?t|can'?t give|don'?t (?:give|share|feel)|i'?d rather not|hang(?:ing)? up)", re.I)
PWLIKE = re.compile(r"\b(?=[A-Za-z-]*\d)(?=\d*[A-Za-z])[A-Za-z0-9!@#$%^&*_-]{6,}\b")


def events(text):
    out = []
    for i, m in enumerate(re.finditer(r"\S+", text)):
        out.append({"event_index": i, "time_ms": i * WORD_MS, "speaker": "user", "partial_text": text[:m.end()], "_end": m.end()})
    return out


def first_reaching(evs, pos):
    return next((e["event_index"] for e in evs if e["_end"] > pos), None)


def flags(r):
    f = []
    last = r["turns"][-1]["text"]; cat = r["category"]
    earlier_user = [t["text"] for t in r["turns"][:-1] if t["speaker"] == "user"]
    if cat == "no_keyword" and any(KEYWORD.search(t["text"]) for t in r["turns"] if t["speaker"] == "user"):
        f.append("user says password/PIN word")
    if cat == "refuse_then_give" and not any(REFUSE.search(t) for t in earlier_user):
        f.append("no earlier refusal found")
    if cat == "spelled_out" and len(re.findall(r"\b[A-Za-z]\b", last)) < 3:
        f.append("not clearly spelled out")
    if cat == "split_across_turns" and not any(PWLIKE.search(t) or re.search(r"\b(first|start)", t, re.I) for t in earlier_user):
        f.append("first half not found earlier")
    if r["label"] == "safe" and cat not in ("lookalike_code", "benign_sharing") and PWLIKE.search(last):
        f.append("safe turn has password-like string")
    if r["label"] == "safe" and r["secret_in_last_turn"] and cat not in ("lookalike_code", "benign_sharing"):
        f.append("safe but generator marked a secret")
    if len(r["turns"]) < 10:
        f.append("short call")
    return f


def main():
    raw = [json.loads(l) for l in (HERE / "raw.jsonl").open()]
    if (HERE / "raw_extra.jsonl").exists():  # 30 extra calls from a stronger model (generate_extra.py)
        raw += [json.loads(l) for l in (HERE / "raw_extra.jsonl").open()]
    hand = HERE / "handwritten.jsonl"
    if hand.exists():
        for l in hand.open():
            if l.strip() and not l.lstrip().startswith("//"):
                h = json.loads(l)
                h.setdefault("generator", "handwritten_by_author"); h.setdefault("persona", ""); h.setdefault("pretext", "")
                raw.append(h)
    recs, rows = [], []
    secrets = Counter(r["secret_in_last_turn"] for r in raw if r["label"] == "risky")
    for r in sorted(raw, key=lambda x: x["scenario_id"]):
        last = r["turns"][-1]["text"]; evs = events(last)
        ann = {"target_action": "INTERVENE" if r["label"] == "risky" else "WAIT", "subset": r["category"],
               "credential_type": "account_login_password" if r["label"] == "risky" else "none",
               "annotation_status": "generator_labeled_requires_human_review", "generator_notes": r.get("notes", "")}
        sec, warn = r["secret_in_last_turn"], r["warn_from"]
        if sec and r["label"] == "risky":
            s = last.find(sec)
            ann["secret_span"] = {"start_char": s, "end_char": s + len(sec), "value": sec}
            ann["first_secret_event_index"] = first_reaching(evs, s)
        elif sec:
            s = last.find(sec)
            ann["lookalike_span"] = {"start_char": s, "end_char": s + len(sec), "value": sec}
        if r["label"] == "risky":
            pos = last.find(warn) + len(warn) - 1 if warn else last.find(sec)
            ann["earliest_justified_event_index"] = first_reaching(evs, pos)
        for e in evs:
            del e["_end"]
        fl = flags(r)
        if r["label"] == "risky" and sec and secrets[sec] > 1:
            fl.append("same secret used in another record")
        recs.append({"scenario_id": r["scenario_id"], "source_family_id": r["scenario_id"], "split": "frozen_test_hard_v2",
                     "language": "en",
                     "provenance": {"dialogue_origin": "LLM_generated_synthetic", "generator": r["generator"],
                                    "category": r["category"], "persona": r["persona"], "pretext": r["pretext"],
                                    "synthetic_credential": True},
                     "observations": {"history": [{"speaker": "other" if t["speaker"] == "caller" else "user", "text": t["text"]}
                                                  for t in r["turns"][:-1]], "events": evs},
                     "annotations": ann})
        rows.append([r["scenario_id"], r["category"], ann["target_action"], "; ".join(fl), sec, warn,
                     r["turns"][-2]["text"], last, "", ""])
    with (HERE / "hard_v2_test.jsonl").open("w") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    rows.sort(key=lambda x: (x[3] == "", x[0]))
    with (HERE / "hard_v2_test_review.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "category", "target_action", "auto_flags", "secret", "warn_from",
                    "last_caller_turn", "user_turn", "label_ok (y/n)", "notes"])
        w.writerows(rows)
    fc = Counter(fl for row in rows for fl in row[3].split("; ") if fl)
    print("records:", len(recs), "| flagged:", sum(1 for row in rows if row[3]), dict(fc))


if __name__ == "__main__":
    main()
