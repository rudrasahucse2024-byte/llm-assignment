"""Benchmark two Ollama model tags: tokens/sec, memory (ollama ps), saved outputs."""
import json, subprocess, urllib.request

MODELS = ["qwen2.5:3b-instruct-fp16", "qwen2.5:3b-instruct-q4_K_M"]
prompts = json.load(open("prompts.json"))

def generate(model, prompt):
    req = urllib.request.Request("http://localhost:11434/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0, "seed": 0, "num_predict": 200}}).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))

results = {}
for m in MODELS:
    rows, speeds = [], []
    for p in prompts:
        r = generate(m, p)
        tps = r["eval_count"] / (r["eval_duration"] / 1e9)
        speeds.append(tps)
        rows.append({"prompt": p, "output": r["response"], "tok_per_s": tps})
    mem = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    results[m] = {"avg_tok_per_s": sum(speeds) / len(speeds), "ollama_ps": mem, "rows": rows}
    print(f"{m}: {results[m]['avg_tok_per_s']:.1f} tok/s\n{mem}")
json.dump(results, open("results.json", "w"), indent=1)
