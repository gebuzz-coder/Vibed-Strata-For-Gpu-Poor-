"""The benchmark used for BENCHMARKS.md, as a client for any running OpenAI-compatible server (this fork's launcher,
Strata, PolyStrata, llama-server). Start the server first, then:

    python qwen4_bench.py --label fork-128k --code-dir <folder of .py/.md files> [--docs-dir <folder of .md files>]
                          [--url http://127.0.0.1:8080] [--runs 3] [--long-chars 350000] [--warm]
                          [--probe] [--niah 320000] [--concurrency 1,2,4,8 --conc-chars 3300]

Results append to results.jsonl next to this script (one JSON object per line).

- speed: per run, a short chat, then a long prompt made of source files ("code") and, with --docs-dir, one made of
  Markdown files ("docs"); a different file order every run, so nothing is reused. Streaming, greedy, 256 new tokens.
  Prefill = prompt tokens / time to the first streamed token; decode = (new tokens - 1) / (first to last token).
  BENCHMARKS.md used Strata 0.2.14's own source tree as --code-dir, llama.cpp's docs as --docs-dir, --long-chars
  350000 (~110K tokens) for code and 327000 for docs.
- --warm: one extra long prompt first, not counted, so the expert file is in the OS file cache (the first long prompt
  after starting an engine or switching quants is slow on every engine).
- --probe: six checkable prompts with thinking on (arithmetic, letter count, primes, ordering logic, a Python function
  run against asserts, a tool call); prints right/wrong and loop detection.
- --niah CHARS: five codes hidden at 5/25/50/75/95% depth of a Markdown prompt of CHARS characters (--docs-dir), one
  greedy request; score = codes recalled with the right locker number.
- --concurrency: N requests at once (different ~1K-token prompts by default); combined = all new tokens / wall time.
  The server must have been started with enough parallel slots ("parallel": N in a Strata config)."""
import argparse, glob, json, os, re, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SHORT = "Explain in three sentences why the sky is blue."
A = None


def files_of(folder, exts):
    out = []
    for e in exts:
        out += glob.glob(os.path.join(folder, "**", "*" + e), recursive=True)
    return sorted(out)


def corpus(folder, exts, chars, seed, label=True):
    fs = files_of(folder, exts)
    if not fs:
        sys.exit(f"no {exts} files under {folder}")
    fs = fs[seed % len(fs):] + fs[:seed % len(fs)]
    out, n = [], 0
    for f in fs:
        try:
            t = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        out.append(f"### {os.path.relpath(f, folder)}\n{t}" if label else t)
        n += len(t)
        if n >= chars:
            break
    return "\n\n".join(out)[:chars]


def post(path, body, timeout=7200):
    req = urllib.request.Request(A.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def stream(content, max_tokens=256, extra=None):
    body = {"model": A.model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": content}], **(extra or {})}
    req = urllib.request.Request(A.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; usage = {}; pieces = 0
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    now = time.time(); first = first or now; last = now; pieces += 1
    pt = usage.get("prompt_tokens"); ct = usage.get("completion_tokens") or pieces
    ttft = (first or time.time()) - t0
    gen = (last - first) if first and last and last > first else None
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft, 2),
            "prefill_tps": round(pt / ttft, 1) if pt else None,
            "decode_tps": round((ct - 1) / gen, 1) if gen and ct and ct > 1 else None, "end": time.time()}


def save(rec):
    rec = {"label": A.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    print(json.dumps(rec), flush=True)
    open(os.path.join(HERE, "results.jsonl"), "a", encoding="utf-8").write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- probe
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                         "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}}]


def code_ok(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    if not m:
        return False
    test = m[-1] + "\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\n" \
                   "assert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]\n" \
                   "assert merge_intervals([[5,7],[1,2],[2,3]])==[[1,3],[5,7]]\nprint('PASS')\n"
    r = subprocess.run([sys.executable, "-I", "-c", test], capture_output=True, text=True, timeout=20)
    return "PASS" in r.stdout


def last_has(text, *needles):
    tail = text.strip()[-300:].lower()
    return all(n.lower() in tail for n in needles)


PROMPTS = [
    ("arith", "Compute 37*43 - 19*21. Give the final number on the last line.", lambda t, c: last_has(t, "1192")),
    ("letters", "How many times does the letter r appear in the words 'strawberry raspberry blueberry' in total? "
                "Give the final number on the last line.", lambda t, c: re.search(r"\b8\b", t.strip()[-200:]) is not None),
    ("primes", "List all prime numbers between 100 and 150, comma separated, on the last line.",
     lambda t, c: [int(x) for x in re.findall(r"\d+", (t.strip().splitlines() or [""])[-1])] ==
                  [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]),
    ("logic", "Alice is older than Bob. Bob is older than Carol. Dave is younger than Carol. Erin is older than Alice. "
              "Who is the second youngest? Answer with one name on the last line.", lambda t, c: last_has(t, "carol")),
    ("code", "Write a Python function merge_intervals(intervals) that merges overlapping intervals (lists of two ints, "
             "touching intervals merge too) and returns them sorted. Put only the function in one ```python block.",
     lambda t, c: code_ok(t)),
    ("tool", "What's the weather in Ottawa right now, in celsius?",
     lambda t, c: any(x["function"]["name"] == "get_weather" and
                      json.loads(x["function"]["arguments"]).get("city", "").lower().startswith("ottawa") and
                      json.loads(x["function"]["arguments"]).get("unit") == "celsius" for x in (c or []))),
]


def looped(text, finish):
    tail = text[-3000:]
    for i in range(0, max(0, len(tail) - 60), 30):
        if tail.count(tail[i:i + 60]) >= 4:
            return True
    return finish == "length"


def probe():
    for name, content, grade in PROMPTS:
        body = {"model": A.model, "messages": [{"role": "user", "content": content}], "max_tokens": 12000,
                "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0, "seed": 7}
        if name == "tool":
            body["tools"] = TOOLS
        t = time.time()
        try:
            r = post("/v1/chat/completions", body)
            ch = r["choices"][0]; msg = ch["message"]
            text = msg.get("content") or ""; reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            save({"probe": name, "ok": bool(grade(text, msg.get("tool_calls"))), "loop": looped(reasoning + text, ch.get("finish_reason")),
                  "tokens": r.get("usage", {}).get("completion_tokens"), "s": round(time.time() - t, 1), "answer_tail": text.strip()[-120:]})
        except Exception as e:
            save({"probe": name, "error": repr(e)[:200]})


# ---------------------------------------------------------------- needle in a haystack
NEEDLES = [(0.05, 17, "AMBER-FALCON-4127"), (0.25, 42, "COBALT-MARMOT-8803"), (0.50, 63, "SAFFRON-OTTER-2259"),
           (0.75, 88, "INDIGO-HERON-6614"), (0.95, 91, "RUSSET-LYNX-3390")]


def niah(chars):
    hay = corpus(A.docs_dir, [".md"], chars, 11, label=False)
    parts, last = [], 0
    for depth, locker, code in NEEDLES:
        cut = hay.rfind("\n\n", 0, int(len(hay) * depth)) + 2
        parts += [hay[last:cut], f"Note for the reader: the access code for locker {locker} is {code}.\n\n"]; last = cut
    parts.append(hay[last:])
    q = ("".join(parts) + "\n\n---\nThe text above mentions access codes for five lockers. List every locker number with its "
         "access code, one per line, as `locker: code`. Nothing else.")
    t = time.time()
    r = post("/v1/chat/completions", {"model": A.model, "messages": [{"role": "user", "content": q}], "max_tokens": 6000, "temperature": 0})
    text = r["choices"][0]["message"].get("content") or ""
    got = {int(a): b for a, b in re.findall(r"(\d+)\D{0,12}?([A-Z]+-[A-Z]+-\d{4})", text)}
    hits = [locker for _, locker, code in NEEDLES if got.get(locker) == code]
    save({"niah_chars": chars, "prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "s": round(time.time() - t, 1),
          "score": f"{len(hits)}/5", "hits": hits, "answer": text.strip()[-300:]})


# ---------------------------------------------------------------- concurrency
def concurrency(n, chars):
    prompts = ["Summarize what this code does, briefly.\n\n" + corpus(A.code_dir, [".py", ".md"], chars, 31 + i * 7) for i in range(n)]
    out = [None] * n
    def go(i):
        out[i] = stream(prompts[i], extra={"chat_template_kwargs": {"enable_thinking": False}})
    t0 = time.time()
    th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for x in th: x.start()
    for x in th: x.join()
    wall = max(o["end"] for o in out) - t0
    save({"concurrency": n, "prompt_chars": chars, "wall_s": round(wall, 1),
          "combined_tps": round(sum(o["completion_tokens"] for o in out) / wall, 1),
          "per_stream_tps": [o["decode_tps"] for o in out]})


def main():
    global A
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", help="default: the server's first /v1/models id")
    ap.add_argument("--code-dir", required=True, help="folder of .py / .md files for the code prompts")
    ap.add_argument("--docs-dir", help="folder of .md files for the docs prompts and the needle test")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--long-chars", type=int, default=350000)
    ap.add_argument("--docs-chars", type=int, default=327000)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--niah", type=int, default=0)
    ap.add_argument("--concurrency", default="")
    ap.add_argument("--conc-chars", type=int, default=3300)
    A = ap.parse_args()
    A.model = A.model or json.load(urllib.request.urlopen(A.url + "/v1/models", timeout=30))["data"][0]["id"]
    stream("Say OK.", 8)
    if A.probe:
        probe()
    if A.niah:
        if not A.docs_dir:
            sys.exit("--niah needs --docs-dir")
        niah(A.niah)
    if A.concurrency:
        for n in [int(x) for x in A.concurrency.split(",")]:
            concurrency(n, A.conc_chars)
        return
    if A.warm:
        save({"warmup": True, "long": stream("Summarize what this code base does, file by file, briefly.\n\n" +
                                             corpus(A.code_dir, [".py", ".md"], A.long_chars, 97))})
    for i in range(A.runs):
        s = stream(SHORT)
        l = stream("Summarize what this code base does, file by file, briefly.\n\n" + corpus(A.code_dir, [".py", ".md"], A.long_chars, 7 * i + 3))
        rec = {"run": i + 1, "short": s, "code": l}
        if A.docs_dir:
            rec["docs"] = stream("Summarize these documentation pages, page by page, briefly.\n\n" +
                                 corpus(A.docs_dir, [".md"], A.docs_chars, 7 * i + 3, label=False))
        for v in rec.values():
            if isinstance(v, dict):
                v.pop("end", None)
        save(rec)


if __name__ == "__main__":
    main()
