"""RAG from scratch: chunk -> embed -> FAISS -> retrieve -> LLM answer. No frameworks."""
import glob, json, os, re, sys
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMB = SentenceTransformer("all-MiniLM-L6-v2")

def load_docs(folder="docs"):
    docs = {}
    for path in glob.glob(f"{folder}/*"):
        if path.endswith(".pdf"):
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        elif path.endswith((".txt", ".md")):
            text = open(path, encoding="utf-8").read()
        else:
            continue
        docs[os.path.basename(path)] = text
    return docs

def chunk(text, size, overlap):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]

def build_index(docs, size, overlap):
    chunks = []
    for name, text in docs.items():
        for c in chunk(text, size, overlap):
            chunks.append({"file": name, "text": c})
    vecs = EMB.encode([c["text"] for c in chunks], normalize_embeddings=True,
                      show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, chunks

def retrieve(index, chunks, query, k=5):
    q = EMB.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, k)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0])]

def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()

def recall_at_k(docs, questions, size, k=5):
    index, chunks = build_index(docs, size, overlap=size // 5)
    hits, misses = 0, []
    for q in questions:
        res = retrieve(index, chunks, q["question"], k)
        found = any(norm(q["answer_snippet"]) in norm(c["text"]) for c, _ in res)
        hits += found
        if not found:
            misses.append(q["question"])
    return hits / len(questions), misses

def answer(question, passages):
    import anthropic
    ctx = "\n\n".join(f"[{i+1}] {c['text']}" for i, (c, _) in enumerate(passages))
    msg = anthropic.Anthropic().messages.create(
        model="claude-sonnet-5-5", max_tokens=500,
        messages=[{"role": "user", "content":
                   f"Answer using only the context. If it is not there, say so.\n\nContext:\n{ctx}\n\nQuestion: {question}"}])
    return msg.content[0].text

if __name__ == "__main__":
    docs = load_docs()
    if sys.argv[1] == "eval":
        questions = json.load(open("questions.json"))
        for size in (200, 500):
            r, misses = recall_at_k(docs, questions, size)
            print(f"chunk={size} words: recall@5={r:.3f}")
            print("  missed:", misses)
    elif sys.argv[1] == "ask":
        index, chunks = build_index(docs, 200, 40)
        passages = retrieve(index, chunks, sys.argv[2])
        print(answer(sys.argv[2], passages))
