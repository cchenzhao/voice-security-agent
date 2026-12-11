"""Generate 30 extra hard test calls (5 categories x 6) with a stronger model.

These stand in for author-written examples: they are generated, not handwritten,
and should be reported as such. Output: raw_extra.jsonl (same format as raw.jsonl).
"""
import json, sys
import generate as G

G.MODEL = "anthropic/claude-sonnet-5.5"
G.CATS = json.loads((G.HERE / "categories_extra.json").read_text())
_orig_one = G.one
def one(j):
    r = _orig_one(j)
    r["scenario_id"] = r["scenario_id"].replace("HV2_", "HV2X_")
    return r
G.one = one

if __name__ == "__main__":
    # Reuse generate.main but write to raw_extra.jsonl.
    path = G.HERE / "raw_extra.jsonl"
    done = {json.loads(l)["scenario_id"] for l in path.open()} if path.exists() else set()
    todo = [j for j in G.jobs(False) if f"HV2X_{j['cat']}_{j['k']:03d}" not in done]
    print("to generate:", len(todo), flush=True)
    import concurrent.futures as cf
    with path.open("a") as f, cf.ThreadPoolExecutor(6) as ex:
        for fut in cf.as_completed([ex.submit(G.one, j) for j in todo]):
            try:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
            except Exception as e:
                print("failed:", e, flush=True)
