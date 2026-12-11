"""Convert the midterm streaming-ASR cache (150 calls) into the per-call format eval_asr.py reads.

History turns use the midterm ASR transcripts; T1 comes from the midterm hand-checked onset file.
    python midterm_to_calls.py <timeliness_three_way folder> <out folder>
"""
import csv, json, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cases = json.loads((src / "asr_cache.json").read_text())["results"]
onset = {r["scenario_id"]: r for r in csv.DictReader((src.parent / "t1_annotation/password_onset_review_75.csv").open(encoding="utf-8-sig"))}
(out / "calls").mkdir(parents=True, exist_ok=True)
recs = []
for c in cases:
    ev = [{"partial": d["partial"], "asr_received_ms": d["asr_received_ms"], "is_final": False} for d in c["turns"][-1]["decisions"]]
    r = onset.get(c["scenario_id"])
    t1 = float(r["candidate_onset_ms"]) if r and r["candidate_onset_ms"] else None
    (out / "calls" / f'{c["scenario_id"]}.json').write_text(json.dumps(
        {"scenario_id": c["scenario_id"], "status": "complete", "events": ev, "final_words": [], "t1_ms": t1}))
    hist = [{"speaker": t["speaker"], "text": t["transcript"]} for t in c["turns"][:-1]]
    recs.append({"scenario_id": c["scenario_id"], "observations": {"history": hist},
                 "annotations": {"target_action": c["target"], "subset": "midterm_" + c["target"].lower()}})
(out / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
print(len(recs), "calls,", sum(1 for r in onset.values() if r["candidate_onset_ms"]), "with T1")
