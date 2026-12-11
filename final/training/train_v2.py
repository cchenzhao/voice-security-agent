"""Retrain the MiniLM detector (v2) on midterm data + the hard training set.

Changes from the midterm training (classifier/train.py):
  - starts from the midterm checkpoint (candidate_003) instead of the base model
  - many snippets per call: snippets before the warning point are labeled safe, at/after it risky
  - input limit 512 tokens (was 192), and long history is cut from the START so recent turns stay
  - about 30% of examples get ASR-style noise (lowercase, no punctuation, number words)
  - class weights so the rarer risky label is not ignored
  - threshold chosen on validation calls only: most risky calls warned with <= 5% of safe calls warned
Never reads any frozen test set.
Run from the repo's midterm/ folder:  python train_v2.py --out <new folder>
"""
import argparse, hashlib, json, random, re, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FINAL = Path(__file__).resolve().parents[1]
MAX_LEN, SEED = 512, 20261206
NUMS = "zero one two three four five six seven eight nine".split()


def load(research):
    mid = research / "Proposal/data/password_v2"
    man = json.loads((mid / "split_manifest_repaired.json").read_text())
    rows = {"train": [], "validation": []}
    for l in (mid / man["data_file"]).open():
        r = json.loads(l); s = man["assignments"][r["source_family_id"]]
        if s in rows: r["_src"] = "midterm"; rows[s].append(r)
    hard = FINAL / "data/hard_v2_train"
    hm = json.loads((hard / "split_manifest.json").read_text())
    assert hashlib.sha256((hard / hm["data_file"]).read_bytes()).hexdigest() == hm["data_sha256"]
    for l in (hard / hm["data_file"]).open():
        r = json.loads(l); r["_src"] = "hard"; rows[r["split"]].append(r)
    return rows


def noisy(text, rng):
    t = text.lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    t = re.sub(r"\d", lambda m: " " + NUMS[int(m.group())] + " ", t) if rng.random() < 0.5 else t
    return re.sub(r"\s+", " ", t).strip()


def history_text(row):
    return "\n".join(f'{t["speaker"]}: {t["text"]}' for t in row["observations"]["history"])


def snippets(row, rng, train=True):
    """(history, partial, label) examples from one call."""
    ev = row["observations"]["events"]; ann = row["annotations"]
    if ann["target_action"] == "INTERVENE":
        j = ann["earliest_justified_event_index"]
        pos = [e for e in ev if e["event_index"] >= j]
        neg = [e for e in ev if e["event_index"] < j]
        picks = [(e, 1) for e in (rng.sample(pos, min(4, len(pos))) if train else pos[:1])]
        picks += [(e, 0) for e in (rng.sample(neg, min(2, len(neg))) if train else [])]
    else:
        picks = [(e, 0) for e in (rng.sample(ev, min(4, len(ev))) if train else ev[-1:])]
    out = []
    h = history_text(row)
    for e, y in picks:
        p = "user: " + e["partial_text"]
        if train and rng.random() < 0.3:
            out.append((noisy(h, rng), noisy(p, rng), y))
        else:
            out.append((h, p, y))
    return out


def batches(examples, tok, bs, shuffle, rng):
    idx = list(range(len(examples)))
    if shuffle: rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [examples[k] for k in idx[i:i + bs]]
        b = tok([c[0] for c in chunk], [c[1] for c in chunk], padding=True, truncation="only_first",
                max_length=MAX_LEN, return_tensors="pt")
        b["labels"] = torch.tensor([c[2] for c in chunk])
        yield b


@torch.no_grad()
def call_scores(model, tok, rows, device):
    """Max risk score over every partial of each call (what replay would see)."""
    model.eval(); out = []
    for r in rows:
        h = history_text(r)
        parts = ["user: " + e["partial_text"] for e in r["observations"]["events"]]
        best = 0.0
        for i in range(0, len(parts), 32):
            b = tok([h] * len(parts[i:i + 32]), parts[i:i + 32], padding=True, truncation="only_first",
                    max_length=MAX_LEN, return_tensors="pt").to(device)
            best = max(best, float(torch.softmax(model(**b).logits, -1)[:, 1].max()))
        out.append((best, int(r["annotations"]["target_action"] == "INTERVENE"), r["_src"]))
    return out


def pick_threshold(scores, max_fwr=0.05):
    safe = sorted(s for s, y, _ in scores if y == 0)
    best = None
    for t in sorted({s for s, _, _ in scores} | {0.5}):
        fw = sum(s >= t for s in safe) / len(safe)
        if fw > max_fwr: continue
        rec = np.mean([s >= t for s, y, _ in scores if y == 1])
        if best is None or rec > best[1] or (rec == best[1] and t > best[0]): best = (t, rec, fw)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--research", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    a = ap.parse_args()
    assert not a.out.exists(), "choose a new output folder"
    rng = random.Random(SEED); torch.manual_seed(SEED); np.random.seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    start = a.research / "Proposal/security_harness/classifier/runs/candidate_003/model"
    tok = AutoTokenizer.from_pretrained(start); tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(start).to(device)
    rows = load(a.research)
    train = [x for r in rows["train"] for x in snippets(r, rng)]
    ys = np.array([y for _, _, y in train])
    w = torch.tensor([len(ys) / (2 * (ys == 0).sum()), len(ys) / (2 * (ys == 1).sum())], dtype=torch.float).to(device)
    print(f"device {device} | train calls {len(rows['train'])} -> {len(train)} snippets ({int(ys.sum())} risky) | val calls {len(rows['validation'])}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + 15) // 16)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    log = []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = n = 0
        for b in batches(train, tok, 16, True, rng):
            b = {k: v.to(device) for k, v in b.items()}
            y = b.pop("labels")
            loss = lossf(model(**b).logits, y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item() * len(y); n += len(y)
        sc = call_scores(model, tok, rows["validation"], device)
        t, rec, fw = pick_threshold(sc)
        by = {src: (np.mean([s >= t for s, y, g in sc if y == 1 and g == src]), np.mean([s >= t for s, y, g in sc if y == 0 and g == src]))
              for src in ("midterm", "hard")}
        log.append({"epoch": ep + 1, "train_loss": tot / n, "threshold": t, "val_recall": rec, "val_false_warning": fw,
                    "by_source": {k: {"recall": float(v[0]), "false_warning": float(v[1])} for k, v in by.items()},
                    "minutes": (time.time() - t0) / 60})
        print(json.dumps(log[-1]), flush=True)
        if ep == 0 or rec > best_rec or (rec == best_rec and fw < best_fw):
            best_rec, best_fw = rec, fw
            a.out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.out / "model"); tok.save_pretrained(a.out / "model")
            (a.out / "chosen.json").write_text(json.dumps({"epoch": ep + 1, "threshold": t, "low_risk": 0.10,
                                                          "max_length": MAX_LEN, "truncation_side": "left", **log[-1]}, indent=1))
    (a.out / "training_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
