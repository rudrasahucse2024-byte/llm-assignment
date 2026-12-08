import json, torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer,
                          TrainingArguments, DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model
from common import MODEL, build_prompt

LORA_R, LORA_ALPHA, LR, EPOCHS = 16, 32, 2e-4, 2

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).cuda()
model = get_peft_model(model, LoraConfig(
    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
model.print_trainable_parameters()

def encode(ex):
    p = tok(build_prompt(ex["prompt"]))["input_ids"]
    t = tok(ex["target"])["input_ids"] + [tok.eos_token_id]
    return {"input_ids": p + t, "attention_mask": [1] * (len(p) + len(t)),
            "labels": [-100] * len(p) + t}

rows = [json.loads(l) for l in open("train.jsonl")]
ds = [encode(r) for r in rows]

args = TrainingArguments(output_dir="out", num_train_epochs=EPOCHS, learning_rate=LR,
    per_device_train_batch_size=8, gradient_accumulation_steps=2, logging_steps=10,
    fp16=True, save_strategy="no", report_to="none", lr_scheduler_type="cosine", warmup_ratio=0.05)
Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True)).train()
model.save_pretrained("adapter")
