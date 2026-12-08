import json, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from common import MODEL, build_prompt

use_base = "--base" in sys.argv
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda()
if not use_base:
    model = PeftModel.from_pretrained(model, "adapter")
model.eval()

test = [json.loads(l) for l in open("test.jsonl")]
valid = exact = 0
failures = []
for i in range(0, len(test), 16):
    batch = test[i:i + 16]
    enc = tok([build_prompt(e["prompt"]) for e in batch], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
    for e, o in zip(batch, out):
        text = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
        try:
            ok_json = True
            pred = json.loads(text)
        except Exception:
            ok_json = False
            pred = None
        valid += ok_json
        if ok_json and pred == json.loads(e["target"]):
            exact += 1
        else:
            failures.append({"prompt": e["prompt"], "expected": e["target"], "got": text})

n = len(test)
print(f"{'BASE' if use_base else 'FINETUNED'}: valid_json={valid/n:.3f} exact_match={exact/n:.3f} (n={n})")
json.dump(failures, open("failures_base.json" if use_base else "failures.json", "w"), indent=1)
