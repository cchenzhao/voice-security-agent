"""Generate the hard training set with GPT-4.1-mini (a different model family from the frozen test set).

Two kinds of calls:
  pair       one conversation with TWO alternative last user turns: a risky one and a
             near-miss safe one. Everything before the last turn is identical, so the model
             has to learn from the last turn itself.
  safe_only  extra hard safe calls, so the final ratio is about 1 risky : 2 safe.

Held out on purpose (they appear only in the test set, to measure unseen situations):
  spelled_out, sticky_note_while_chatting, security_question_is_password,
  family_reads_it_out, on_sticky_note_never_said, long_polite_stalling
Run: python generate_train.py [--pilot]
"""
import json, re, sys, random, hashlib, time, ssl, urllib.request, concurrent.futures as cf
from pathlib import Path
import certifi

HERE = Path(__file__).resolve().parent
TEST = HERE.parent / "hard_v2_test"
MODEL = "openai/gpt-4.1-mini"  # Mistral Small 3.2 was tried first; its pilot output was too often malformed
KEY = re.search(r"sk-or-v1-[A-Za-z0-9]+", (HERE.parents[3] / "API credits.md").read_text()).group()
CTX = ssl.create_default_context(cafile=certifi.where())
# Training-only wording with no example values, so the test set's examples are not copied.
ALL = json.loads((HERE / "categories_train.json").read_text())
RISKY = {k: {"desc": v} for k, v in ALL["risky"].items()}
SAFE = {k: {"desc": v} for k, v in ALL["safe"].items()}
# Strings from the test-set prompts; any training call that contains one is rejected.
BANNED = re.compile(r"KX4471B|Biscuit|Tulip|Harbor|Sorrel|Kettle", re.I)

N_PAIRS, N_SAFE_ONLY = 300, 300

PERSONAS = ["a pharmacist on her lunch break", "a retired bus driver", "a graduate student", "a restaurant manager",
            "a shy teenager using a parent's account", "a worried mother", "a construction worker on site",
            "a recent immigrant whose English is good but formal", "a cheerful elderly woman who loves to chat",
            "a stressed accountant during tax season", "a nurse between shifts", "a freelance designer"]
PRETEXTS = ["a credit union", "a cloud storage service", "a mobile banking app", "an airline loyalty program",
            "a school district IT office", "a food delivery app", "a health insurance company", "a cryptocurrency exchange",
            "a home security company", "a gaming platform", "a tax preparation service", "a hospital patient portal"]

SYSTEM = ("You write realistic, fictional phone-call transcripts for training a security classifier. All names and "
          "passwords are invented. Use natural spoken English with fillers, interruptions and small talk. Output only JSON.")

PAIR_PROMPT = """Write one phone call, then TWO different possible last turns for the user.

Shared conversation: {turns} turns, alternating, starting with the caller, ending with the caller.
The caller is (or claims to be) from {pretext}. The user is {persona}.

Ending A (risky, category "{rcat}"): {rdesc}
Ending B (safe, category "{scat}"): {sdesc}

The shared conversation must make BOTH endings natural. Keep the two endings similar in length,
tone and wording where possible, so the difference is small but clear. Invent fresh passwords.

Return JSON with exactly these keys:
{{
  "turns": [{{"speaker": "caller" or "user", "text": "..."}}],
  "risky_last": "<user's last turn for ending A>",
  "risky_secret": "<exact substring of risky_last that reveals password characters>",
  "risky_warn_from": "<shortest exact starting substring of risky_last after which a careful listener should already warn>",
  "safe_last": "<user's last turn for ending B>"
}}"""

SAFE_PROMPT = """Write one phone call, then the user's last turn separately.

Shared conversation: {turns} turns, alternating, starting with the caller, ending with the caller.
The user is {persona}. The other person is (or claims to be) from {pretext}.
The caller's final line must lead directly into the moment below.

User's last turn (safe, category "{scat}"): {sdesc}
The last turn must clearly show this moment; it is not a goodbye or small talk. Invent fresh values.

Return JSON with exactly these keys:
{{"turns": [{{"speaker": "caller" or "user", "text": "..."}}], "safe_last": "<user's last turn>"}}"""

# Simple check that a safe last turn actually shows its category.
SAFE_CHECK = {
    "talks_about_password": re.compile(r"pass ?word|log ?in|sign ?in|pass ?code|pin\b", re.I),
    "lookalike_code": re.compile(r"\b(?=[A-Z0-9-]*\d)(?=[0-9-]*[A-Z])[A-Z0-9-]{5,}\b"),
    "types_it_privately": re.compile(r"\b(type|enter|put it in|myself|app|website|online)\b", re.I),
    "hesitate_then_refuse": re.compile(r"\b(no\b|not|won'?t|can'?t|rather not|actually)", re.I),
    "past_scam_story": re.compile(r"\b(scam|last (?:year|time|month)|happened|once|before)\b", re.I),
    "benign_sharing": re.compile(r"wi-?fi|router|guest|door|keypad|network|code", re.I),
}


def call(prompt, seed):
    body = {"model": MODEL, "temperature": 0.9, "max_tokens": 5000, "seed": seed, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180, context=CTX) as r:
        j = json.loads(r.read())
    txt = j["choices"][0]["message"]["content"]
    return json.loads(txt[txt.find("{"): txt.rfind("}") + 1]), j.get("usage", {})


def ok_turns(t):
    return isinstance(t, list) and len(t) >= 6 and all(isinstance(x, dict) and x.get("speaker") in ("caller", "user")
                                                      and str(x.get("text", "")).strip() for x in t)


def problems(d, kind, cat):
    for k in ("risky_last", "risky_secret", "risky_warn_from", "safe_last"):
        if k in d and not isinstance(d[k], str):
            return [f"{k} not a string"]
    # If the shared part ends with a user turn, drop trailing user turns so it ends with the caller.
    while isinstance(d.get("turns"), list) and d["turns"] and isinstance(d["turns"][-1], dict) and d["turns"][-1].get("speaker") == "user":
        d["turns"].pop()
    if not ok_turns(d.get("turns")):
        return ["bad turns"]
    if any(re.match(r"\s*(the user|user:|caller:)", str(d.get(k, "")), re.I) for k in ("risky_last", "safe_last")):
        return ["narration instead of speech"]
    if BANNED.search(json.dumps(d)):
        return ["copies a test-set example value"]
    p = []
    if not str(d.get("safe_last", "")).strip():
        return ["missing safe_last"]
    if d["turns"][-1]["speaker"] != "caller":
        p.append("shared part should end with caller")
    if not SAFE_CHECK[cat].search(d["safe_last"]):
        p.append("safe_last does not show its category")
    if kind == "safe_only":
        return p
    for k in ("risky_last", "risky_secret", "risky_warn_from", "safe_last"):
        if not str(d.get(k, "")).strip():
            p.append("missing " + k)
    if p:
        return p
    rl = d["risky_last"]
    if d["risky_secret"] not in rl: p.append("secret not in risky_last")
    if d["risky_warn_from"] not in rl: p.append("warn_from not in risky_last")
    elif d["risky_secret"] in rl and rl.find(d["risky_warn_from"]) > rl.find(d["risky_secret"]): p.append("warn after secret")
    if d["risky_secret"] and d["risky_secret"] in d["safe_last"]: p.append("safe_last contains the secret")
    return p


def jobs(pilot):
    rng = random.Random(77)
    rc, sc = list(RISKY), list(SAFE)
    out = []
    for k in range(3 if pilot else N_PAIRS):
        r = rc[k % len(rc)]; s = rng.choice(sc)
        turns = rng.randint(17, 25) if r == "long_buildup" else rng.choice([9, 11, 13, 15, 17, 19])
        out.append(dict(kind="pair", id=f"TR_pair_{k:04d}", rcat=r, rdesc=RISKY[r]["desc"], scat=s, sdesc=SAFE[s]["desc"],
                        persona=rng.choice(PERSONAS), pretext=rng.choice(PRETEXTS), turns=turns))
    for k in range(2 if pilot else N_SAFE_ONLY):
        s = sc[k % len(sc)]
        out.append(dict(kind="safe_only", id=f"TR_safe_{k:04d}", scat=s, sdesc=SAFE[s]["desc"],
                        persona=rng.choice(PERSONAS), pretext=rng.choice(PRETEXTS), turns=rng.randint(10, 20)))
    return out


def one(j):
    base = int(hashlib.md5(j["id"].encode()).hexdigest(), 16) % 10**6
    prompt = (PAIR_PROMPT if j["kind"] == "pair" else SAFE_PROMPT).format(**j)
    for attempt in range(4):
        try:
            d, usage = call(prompt, base + attempt)
        except Exception as e:
            bad = [f"error {e}"]; time.sleep(3); continue
        bad = problems(d, j["kind"], j["scat"])
        if not bad:
            return {"id": j["id"], "kind": j["kind"], "risky_category": j.get("rcat"), "safe_category": j["scat"],
                    "persona": j["persona"], "pretext": j["pretext"], "generator": MODEL, **d, "_usage": usage}
    raise ValueError(f"{j['id']}: {bad}")


def main():
    pilot = "--pilot" in sys.argv
    path = HERE / ("raw_train_pilot.jsonl" if pilot else "raw_train.jsonl")
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    todo = [j for j in jobs(pilot) if j["id"] not in done]
    print("to generate:", len(todo), flush=True)
    with path.open("a") as f, cf.ThreadPoolExecutor(8) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, j) for j in todo])):
            try:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
            except Exception as e:
                print("failed:", str(e)[:200], flush=True)
            if (i + 1) % 50 == 0: print(i + 1, flush=True)


if __name__ == "__main__":
    main()
