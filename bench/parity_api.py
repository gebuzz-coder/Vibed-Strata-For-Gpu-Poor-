"""Greedy output of two OpenAI-compatible servers side by side (e.g. llama-server and this fork), same prompts.

    python parity_api.py --a http://127.0.0.1:8092 --b http://127.0.0.1:8080 [--tokens 64]

For each prompt, both servers answer greedily with thinking off; prints both answers and how many leading words agree.
Expect them to part within a few words: different engines (and even two runs of the same Strata engine) do not give
bit-identical greedy output. What matters is that both stay fluent and correct. For a token-level check of the
tokenizer, compare /tokenize on llama-server with the pack's tokenizer (tools/strata_tokenizer.py)."""
import argparse, json, urllib.request

PROMPTS = ["What is the capital of Australia? Answer in one sentence.",
           "Write a Python function that returns the n-th Fibonacci number.",
           "Explain in two sentences why the sky is blue.",
           "Continue this sentence: The capital of France is",
           "Continue this story: Once upon a time, in a small village by the sea,"]


def ask(url, prompt, n):
    model = json.load(urllib.request.urlopen(url + "/v1/models", timeout=30))["data"][0]["id"]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "top_k": 1, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first server URL (e.g. llama-server)")
    ap.add_argument("--b", required=True, help="second server URL (e.g. this fork)")
    ap.add_argument("--tokens", type=int, default=64)
    a = ap.parse_args()
    for p in PROMPTS:
        x, y = ask(a.a, p, a.tokens), ask(a.b, p, a.tokens)
        wx, wy = x.split(), y.split()
        same = next((i for i in range(min(len(wx), len(wy))) if wx[i] != wy[i]), min(len(wx), len(wy)))
        print(f"## {p}\n  A: {x[:200]!r}\n  B: {y[:200]!r}\n  same for the first {same} words\n")


if __name__ == "__main__":
    main()
