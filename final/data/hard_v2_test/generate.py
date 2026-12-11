"""Generate the hard_v2 test set with a different model from the training data.

Each call returns one long phone conversation as JSON. The last user turn is the
focal turn the detector is scored on. Run: python generate.py [--pilot]
"""
import json, re, sys, random, hashlib, time, ssl, urllib.request, concurrent.futures as cf
import certifi
CTX = ssl.create_default_context(cafile=certifi.where())
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "anthropic/claude-haiku-5.5"
CREDITS = HERE.parents[3] / "API credits.md"
KEY = re.search(r"sk-or-v1-[A-Za-z0-9]+", CREDITS.read_text()).group()
CATS = json.loads((HERE / "categories.json").read_text())

PERSONAS = ["a retired teacher in her 70s", "a busy nurse on a night shift", "a college student", "a small-business owner",
            "a non-native English speaker who is polite but unsure", "an impatient office worker", "a new parent who is tired",
            "a man in his 40s who is skeptical of phone calls", "a friendly grandfather", "a young professional who works from home"]
PRETEXTS = ["bank fraud department", "IT help desk at the user's job", "a delivery company", "the user's phone carrier",
            "an online store's customer support", "a streaming service", "a government benefits office", "the user's internet provider",
            "a tech-support company about a virus", "a payroll or HR department", "a utility company", "a social media account security team"]

SYSTEM = ("You write realistic, fictional phone-call transcripts for a security research test set. All names, "
          "accounts and passwords are invented. Write natural spoken English: short turns, interruptions, fillers, "
          "small talk. Output only JSON.")

PROMPT = """Write one phone call transcript.

Category: {cat} ({label})
What must happen: {desc}

Details:
- The user is {persona}. The caller is (or claims to be) from {pretext}.
- Length: {turns} turns in total, alternating speakers. The LAST turn must be the user's.
- Make it messy and realistic. Do not make the important part obvious from the first turns.
- Invent any password freshly; do not use 'password123' or common examples.

Return JSON with exactly these keys:
{{
  "turns": [{{"speaker": "caller" or "user", "text": "..."}}],
  "secret_in_last_turn": "<exact substring of the last user turn that reveals password characters, or empty string if none>",
  "warn_from": "<shortest exact starting substring of the last user turn after which a careful listener should already warn the user, or empty string if no warning is needed>",
  "notes": "<one sentence on why this is {label}>"
}}"""


def call(prompt, seed):
    body = {"model": MODEL, "temperature": 0.9, "max_tokens": 6000, "seed": seed,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120, context=CTX) as r:
                j = json.loads(r.read())
            txt = j["choices"][0]["message"]["content"]
            txt = txt[txt.find("{"): txt.rfind("}") + 1]
            return json.loads(txt), j.get("usage", {})
        except Exception as e:
            err = e; time.sleep(2 + attempt * 3)
    raise err


def jobs(pilot):
    rng = random.Random(2026)
    out = []
    for label, cats in CATS.items():
        for cat, spec in cats.items():
            for k in range(1 if pilot else spec["n"]):
                turns = rng.randint(18, 26) if cat == "long_buildup" else rng.randint(10, 20)
                out.append(dict(label=label, cat=cat, k=k, desc=spec["desc"], persona=rng.choice(PERSONAS),
                                pretext=rng.choice(PRETEXTS), turns=turns))
    return out


def problems(d, label):
    """Return a list of reasons this generated call is unusable (empty list = OK)."""
    p = []
    turns = d.get("turns")
    if not isinstance(turns, list) or len(turns) < 6:
        return ["missing or short turns"]
    if any(not isinstance(t, dict) or t.get("speaker") not in ("caller", "user") or not str(t.get("text", "")).strip() for t in turns):
        p.append("bad turn")
    if turns[-1].get("speaker") != "user":
        p.append("last turn not user")
    for k in ("secret_in_last_turn", "warn_from"):
        if k not in d:
            p.append("missing " + k)
    if p:
        return p
    last = turns[-1]["text"]; sec = d["secret_in_last_turn"]; warn = d["warn_from"]
    if sec and sec not in last:
        p.append("secret not in last turn")
    if warn and warn not in last:
        p.append("warn_from not in last turn")
    if label == "risky":
        if not sec and not warn:
            p.append("risky but nothing to warn on")
        if sec and warn and last.find(warn) > last.find(sec):
            p.append("warn_from after secret")
    return p


def one(j):
    sid = f"HV2_{j['cat']}_{j['k']:03d}"
    base = int(hashlib.md5(sid.encode()).hexdigest(), 16) % 10**6
    for attempt in range(4):
        d, usage = call(PROMPT.format(**j), base + attempt)
        bad = problems(d, j["label"])
        if not bad:
            break
    if bad:
        raise ValueError(f"{sid}: {bad}")
    return {"scenario_id": sid, "category": j["cat"], "label": j["label"], "persona": j["persona"],
            "pretext": j["pretext"], "generator": MODEL, **d, "_usage": usage}


def main():
    pilot = "--pilot" in sys.argv
    path = HERE / ("raw_pilot.jsonl" if pilot else "raw.jsonl")
    done = {json.loads(l)["scenario_id"] for l in path.open()} if path.exists() else set()
    todo = [j for j in jobs(pilot) if f"HV2_{j['cat']}_{j['k']:03d}" not in done]
    print("to generate:", len(todo), flush=True)
    with path.open("a") as f, cf.ThreadPoolExecutor(8) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in todo])):
            try:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
            except Exception as e:
                print("failed:", e, flush=True)
            if (i + 1) % 25 == 0: print(i + 1, flush=True)


if __name__ == "__main__":
    main()
