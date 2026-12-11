"""Make real streaming-ASR data for the hard_v2 test set, the same way as the midterm timing run.

For each call, the user's last turn is:
  1. turned into speech with Deepgram Aura-2 (16 kHz, 16-bit mono PCM),
  2. streamed in real time (100 ms chunks) into Deepgram Nova-3 streaming ASR
     with interim results, the same settings as the midterm live demo,
  3. saved: every ASR result with the time it arrived (ms after the first audio chunk was sent),
     and the word timestamps from the final results (ms from audio start).

The Deepgram key is read from the course-level "API credits.md" (same as the midterm server)
or from DEEPGRAM_API_KEY. It is never printed or written out.

Usage (run with the midterm venv python, which has websockets):
  python capture_asr.py <hard_v2_test.jsonl> <out_dir> [--limit N] [--workers 4]
Output: <out_dir>/asr_hard_v2.jsonl (one line per call; reruns skip calls already done), <out_dir>/audio/*.pcm
"""
import argparse
import json
import os
import re
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COURSE = Path(__file__).resolve().parents[3]
RATE = 16000
CHUNK_MS = 100
LISTEN = ("wss://api.deepgram.com/v1/listen?model=nova-3&language=en-US&interim_results=true"
          "&punctuate=true&endpointing=300&encoding=linear16&sample_rate=16000&channels=1")
SPEAK = "https://api.deepgram.com/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=16000&container=none"


def deepgram_key():
    if os.environ.get("DEEPGRAM_API_KEY"):
        return os.environ["DEEPGRAM_API_KEY"]
    source = (COURSE / "API credits.md").read_text()
    section = re.split(r"deepgram", source, maxsplit=1, flags=re.I)
    found = re.search(r"\b[0-9a-fA-F]{40}\b", section[1][:1000]) if len(section) == 2 else None
    if not found:
        raise RuntimeError("Deepgram key not found")
    return found.group(0)


KEY = deepgram_key()
try:  # same as the midterm server: use certifi's CA list when the venv python has no system certs
    import certifi
    CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    CTX = ssl.create_default_context()


def tts(text, path):
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    req = urllib.request.Request(SPEAK, data=json.dumps({"text": text}).encode(), method="POST",
                                 headers={"Authorization": "Token " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
        pcm = r.read()
    path.write_bytes(pcm)
    return pcm


def stream(pcm):
    from websockets.sync.client import connect
    results, finalized, words = [], "", []
    done = threading.Event()
    with connect(LISTEN, additional_headers={"Authorization": "Token " + KEY}, ssl=CTX, open_timeout=15) as ws:
        t0 = None

        def receive():
            nonlocal finalized
            try:
                for raw in ws:
                    now = time.perf_counter()
                    ev = json.loads(raw)
                    if ev.get("type") != "Results":
                        continue
                    alt = ev["channel"]["alternatives"][0]
                    text = alt.get("transcript", "")
                    if not text:
                        continue
                    partial = (finalized + " " + text).strip()
                    results.append({"partial": partial, "segment": text, "is_final": bool(ev.get("is_final")),
                                    "asr_received_ms": round((now - t0) * 1000, 1)})
                    if ev.get("is_final"):
                        finalized = partial
                        words.extend({"word": w.get("punctuated_word", w["word"]),
                                      "start_ms": round(w["start"] * 1000, 1), "end_ms": round(w["end"] * 1000, 1)}
                                     for w in alt.get("words", []))
            finally:
                done.set()

        step = RATE * 2 * CHUNK_MS // 1000
        t0 = time.perf_counter()
        th = threading.Thread(target=receive, daemon=True)
        th.start()
        for k in range(0, len(pcm), step):
            target = t0 + (k // step) * CHUNK_MS / 1000
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            ws.send(pcm[k:k + step])
        ws.send(json.dumps({"type": "CloseStream"}))
        done.wait(20)
    return results, words


def final_text(row):
    return row["observations"]["events"][-1]["partial_text"]


def one(row, out):
    sid = row["scenario_id"]
    text = final_text(row)
    pcm = tts(text, out / "audio" / f"{sid}.pcm")
    results, words = stream(pcm)
    return {"scenario_id": sid, "target": row["annotations"]["target_action"], "text": text,
            "audio_ms": round(len(pcm) / 2 / RATE * 1000, 1), "asr_results": results, "words": words,
            "asr_text": results[-1]["partial"] if results else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    dest = out / "asr_hard_v2.jsonl"
    done = {json.loads(l)["scenario_id"] for l in dest.open()} if dest.exists() else set()
    rows = [json.loads(l) for l in open(a.test)]
    if a.limit:
        # spread the pilot over categories: take rows in a round-robin over subsets
        by = {}
        for r in rows:
            by.setdefault(r["annotations"]["subset"], []).append(r)
        pick, i = [], 0
        while len(pick) < a.limit:
            for v in by.values():
                if i < len(v) and len(pick) < a.limit:
                    pick.append(v[i])
            i += 1
        rows = pick
    todo = [r for r in rows if r["scenario_id"] not in done]
    print(f"{len(todo)} calls to capture ({len(done)} already done)", flush=True)
    lock = threading.Lock()
    n = 0

    def work(r):
        nonlocal n
        for attempt in range(3):
            try:
                rec = one(r, out)
                break
            except Exception as e:  # network hiccup: retry
                err = type(e).__name__
                time.sleep(2 + attempt * 3)
        else:
            print("FAILED", r["scenario_id"], err, flush=True)
            return
        with lock:
            with dest.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 20 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} done", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))


if __name__ == "__main__":
    main()
