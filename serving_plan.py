"""Back-of-envelope: 20 concurrent users on one 24 GB GPU. Edit assumptions; state them in the report."""
params = 8e9
bytes_per_weight = 0.5
layers, kv_heads, head_dim = 32, 8, 128
kv_bytes = 2
ctx_tokens = 2048
users = 20
overhead_gb = 2.0

weights_gb = params * bytes_per_weight / 1e9
kv_per_token = 2 * layers * kv_heads * head_dim * kv_bytes
kv_total_gb = kv_per_token * ctx_tokens * users / 1e9
total = weights_gb + kv_total_gb + overhead_gb
print(f"weights {weights_gb:.1f} GB | KV/token {kv_per_token/1024:.0f} KiB | "
      f"KV total {kv_total_gb:.1f} GB | total {total:.1f} GB of 24 GB")
