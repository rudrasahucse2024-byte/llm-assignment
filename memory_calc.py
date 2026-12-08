"""Rough GPU memory for a 7B model. Edit assumptions; explain each line in your report."""
P = 7e9
GB = 1e9

# Full fine-tuning, mixed precision + Adam
weights_fp16 = 2 * P
grads_fp16 = 2 * P
master_fp32 = 4 * P
adam_states = 8 * P
full = weights_fp16 + grads_fp16 + master_fp32 + adam_states
print(f"(a) full FT states: {full/GB:.0f} GB (+ activations)")

# LoRA
lora_params = 40e6
lora_states = lora_params * (2 + 2 + 4 + 8)
lora = weights_fp16 + lora_states
print(f"(b) LoRA: {lora/GB:.1f} GB (+ activations)")

# QLoRA
base_4bit = 0.5 * P * 1.1
qlora = base_4bit + lora_states
print(f"(c) QLoRA: {qlora/GB:.1f} GB (+ activations)")

print("Activations depend on batch size, sequence length, gradient checkpointing; add a margin.")
