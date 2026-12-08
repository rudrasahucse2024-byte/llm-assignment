MODEL = "Qwen/Qwen2.5-0.5B"

def build_prompt(request: str) -> str:
    return f"Request: {request}\nJSON:\n"
