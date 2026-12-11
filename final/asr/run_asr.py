"""Make TTS audio for the last user turn of each call, stream it through Deepgram ASR, save the partials.

Same setup as the midterm audio eval and live demo: Deepgram Aura-2 (aura-2-thalia-en) for speech,
Nova-3 streaming with interim_results=true, punctuate=true, endpointing=300. Only the final user turn
(the turn the detector watches) is spoken; earlier turns stay as text history, as in the midterm.

Audio is sent in 100 ms chunks at real-time speed. For each ASR message we save the running partial
(finalized text + current interim text, the same way the live demo builds it) and the time it arrived,
in ms since the first audio chunk was sent. Final results also carry word timings.

One JSON file per call goes to OUT/calls/<scenario_id>.json, so a stopped run can be restarted and
skips calls already done. Audio is saved as 16 kHz mono 16-bit WAV in OUT/audio/.

Usage (run from the repo's midterm/ folder so the Deepgram key helper is found):
    PYTHONPATH=. python run_asr.py --data <calls.jsonl> --out <folder> [--limit 3] [--workers 8]
"""
import argparse, json, ssl, sys, threading, time, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
from websockets.sync.client import connect
from Proposal.security_harness.live_demo.server import deepgram_key

RATE = 16000
CHUNK = RATE * 2 // 10  # 100 ms of 16-bit mono audio
TTS_URL = "https://api.deepgram.com/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=16000&container=none"
ASR_URL = ("wss://api.deepgram.com/v1/listen?model=nova-3&language=en-US&interim_results=true"
           "&punctuate=true&endpointing=300&encoding=linear16&sample_rate=16000&channels=1")
CTX = ssl.create_default_context(cafile=certifi.where())


def tts(text, key):
    req = urllib.request.Request(TTS_URL, data=json.dumps({"text": text}).encode(), method="POST",
                                 headers={"Authorization": "Token " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
        return r.read()


def asr(pcm, key):
    events, words, finalized = [], [], ""
    done = threading.Event()
    with connect(ASR_URL, additional_headers={"Authorization": "Token " + key}, ssl=CTX, open_timeout=20) as ws:
        t0 = [None]

        def receive():
            nonlocal finalized
            try:
                for raw in ws:
                    ev = json.loads(raw)
                    if ev.get("type") != "Results":
                        continue
                    alt = ev["channel"]["alternatives"][0]
                    text = alt.get("transcript", "")
                    ms = (time.perf_counter() - t0[0]) * 1000
                    if text:
                        partial = (finalized + " " + text).strip()
                        events.append({"partial": partial, "asr_received_ms": round(ms, 1), "is_final": bool(ev.get("is_final"))})
                        if ev.get("is_final"):
                            finalized = partial
                            words.extend({"word": w["word"], "start_ms": round(w["start"] * 1000, 1),
                                          "end_ms": round(w["end"] * 1000, 1)} for w in alt.get("words", []))
            except Exception:
                pass
            finally:
                done.set()

        th = threading.Thread(target=receive, daemon=True); th.start()
        t0[0] = time.perf_counter()
        for i in range(0, len(pcm), CHUNK):
            ws.send(pcm[i:i + CHUNK])
            wait = t0[0] + (i + CHUNK) / (RATE * 2) - time.perf_counter()
            if wait > 0: time.sleep(wait)
        ws.send(json.dumps({"type": "CloseStream"}))
        done.wait(20)
    return events, words, finalized


def run_one(rec, out, key):
    path = out / "calls" / f"{rec['scenario_id']}.json"
    if path.exists():
        return "skipped"
    text = rec["observations"]["events"][-1]["partial_text"]
    try:
        pcm = tts(text, key)
        with wave.open(str(out / "audio" / f"{rec['scenario_id']}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
        events, words, final = asr(pcm, key)
        result = {"scenario_id": rec["scenario_id"], "status": "complete" if events else "no_transcript",
                  "source_text": text, "audio_ms": round(len(pcm) / (RATE * 2) * 1000, 1),
                  "final_transcript": final, "events": events, "final_words": words}
    except Exception as e:
        result = {"scenario_id": rec["scenario_id"], "status": "error", "error": f"{type(e).__name__}: {e}"}
    if result["status"] == "complete":
        path.write_text(json.dumps(result, ensure_ascii=False))
    return result["status"] + ("" if result["status"] == "complete" else f" {result.get('error', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (a.out / "calls").mkdir(parents=True, exist_ok=True); (a.out / "audio").mkdir(exist_ok=True)
    recs = [json.loads(l) for l in a.data.open()][: a.limit]
    key = deepgram_key()
    counts = {}
    with ThreadPoolExecutor(a.workers) as pool:
        for i, (rec, status) in enumerate(zip(recs, pool.map(lambda r: run_one(r, a.out, key), recs))):
            counts[status.split()[0]] = counts.get(status.split()[0], 0) + 1
            if status.split()[0] not in ("complete", "skipped"): print(rec["scenario_id"], status, flush=True)
            if (i + 1) % 25 == 0: print(f"{i + 1}/{len(recs)} {counts}", flush=True)
    print("done", counts, flush=True)


if __name__ == "__main__":
    main()
