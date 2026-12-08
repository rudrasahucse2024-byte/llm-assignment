# LLM Assignment: LoRA/QLoRA, RAG from scratch, Local inference

Run order and what to record. All numbers in your report must come from your own runs.

## Task 1: LoRA fine-tuning (Colab/Kaggle GPU)

```bash
pip install -q transformers peft accelerate datasets torch
cd task1_lora
python make_data.py
python evaluate.py --base
python train.py
python evaluate.py
python memory_calc.py
```

## Task 2: RAG from scratch

```bash
pip install -q pypdf sentence-transformers faiss-cpu numpy anthropic
```

Put at least 30 pages of public documents in `task2_rag/docs/`, then write
15 questions in `questions.json`, each with an exact answer snippet copied from the documents.

```bash
cd task2_rag
python rag.py eval
python rag.py ask "your question"
```

## Task 3: Local model, two settings

```bash
ollama pull qwen2.5:3b-instruct-fp16
ollama pull qwen2.5:3b-instruct-q4_K_M
cd task3_local
python bench_ollama.py
python serving_plan.py
```

## Report

Fill in `REPORT.md` with your results and explanations.
