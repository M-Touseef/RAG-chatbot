import hashlib
import json
import re
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "badminton_dataset.jsonl"
INDEX_DIR = BASE_DIR / "index_cache"
INDEX_PATH = INDEX_DIR / "faiss.index"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
METADATA_PATH = INDEX_DIR / "metadata.json"

EMBED_MODEL = "all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"

TOP_K = 5
CONTEXT_CHUNKS = 3
MIN_COSINE_SIM = 0.38
DIRECT_ANSWER_SIM = 0.68
FALLBACK_MESSAGE = (
    "I don't have enough relevant information to answer that. "
    "Please ask a question about badminton rules, rankings, or tournaments."
)

BROKEN_UNICODE = {
    "u2014": "-",
    "u2019": "'",
    "u201c": '"',
    "u201d": '"',
    "u2018": "'",
    "u2122": "",
}


def clean_text(text: str) -> str:
    """Clean escaped punctuation and repeated whitespace in source records."""
    for broken, replacement in BROKEN_UNICODE.items():
        text = text.replace(broken, replacement)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_documents() -> list[dict]:
    """Load records and merge duplicate questions, preferring fuller answers."""
    by_question: dict[str, dict] = {}
    with DATASET_PATH.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                instruction = clean_text(row["instruction"])
                response = clean_text(row["response"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid dataset record on line {line_number}") from exc

            if not instruction or not response:
                continue

            key = instruction.casefold()
            doc = {key: value for key, value in row.items() if key not in {"instruction", "response"}}
            doc.update(
                {
                    "instruction": instruction,
                    "response": response,
                    "text": f"{instruction} {response}",
                }
            )
            if key not in by_question or len(response) > len(by_question[key]["response"]):
                by_question[key] = doc

    if not by_question:
        raise ValueError("The badminton dataset contains no usable records.")
    return list(by_question.values())


documents = load_documents()
corpus_texts = [doc["text"] for doc in documents]
documents_by_question = {doc["instruction"].casefold(): doc for doc in documents}
embed_model = SentenceTransformer(EMBED_MODEL)
dimension = embed_model.get_sentence_embedding_dimension()


def cache_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(DATASET_PATH.read_bytes())
    digest.update(EMBED_MODEL.encode())
    digest.update(str(len(documents)).encode())
    return digest.hexdigest()


def cache_is_valid() -> bool:
    if not all(path.exists() for path in (INDEX_PATH, EMBEDDINGS_PATH, METADATA_PATH)):
        return False
    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        return (
            metadata["fingerprint"] == cache_fingerprint()
            and metadata["dimension"] == dimension
            and metadata["document_count"] == len(documents)
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def build_cache() -> tuple[np.ndarray, faiss.Index]:
    vectors = embed_model.encode(
        corpus_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, vectors)
    faiss.write_index(index, str(INDEX_PATH))
    METADATA_PATH.write_text(
        json.dumps(
            {
                "fingerprint": cache_fingerprint(),
                "dimension": dimension,
                "document_count": len(documents),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return vectors, index


def load_or_build_cache() -> tuple[np.ndarray, faiss.Index]:
    if cache_is_valid():
        try:
            vectors = np.load(EMBEDDINGS_PATH, allow_pickle=False).astype("float32")
            index = faiss.read_index(str(INDEX_PATH))
            if vectors.shape == (len(documents), dimension) and index.ntotal == len(documents):
                return vectors, index
        except (OSError, ValueError, RuntimeError):
            pass
    return build_cache()


embeddings, faiss_index = load_or_build_cache()
bm25 = BM25Okapi([tokenize(text) for text in corpus_texts])

_gen_tokenizer = None
_gen_model = None
_gen_device = "cuda" if torch.cuda.is_available() else "cpu"


def encode_query(query: str) -> np.ndarray:
    return embed_model.encode([query], normalize_embeddings=True).astype("float32")[0]


def cosine_with_query_vec(query_vec: np.ndarray, doc_idx: int) -> float:
    return float(np.dot(query_vec, embeddings[doc_idx]))


def retrieve(query: str, query_vec: np.ndarray) -> list[tuple[int, float]]:
    """Rank dense candidates, using positive BM25 scores only as a small boost."""
    vector_sims, vector_ids = faiss_index.search(query_vec.reshape(1, -1), TOP_K)
    scores = {
        int(doc_id): float(similarity)
        for doc_id, similarity in zip(vector_ids[0], vector_sims[0])
        if doc_id >= 0
    }

    bm25_scores = bm25.get_scores(tokenize(query))
    positive_ids = np.flatnonzero(bm25_scores > 0)
    if positive_ids.size:
        max_bm25 = float(np.max(bm25_scores[positive_ids]))
        best_lexical_ids = positive_ids[np.argsort(bm25_scores[positive_ids])[::-1][:TOP_K]]
        for doc_id in best_lexical_ids:
            dense_score = cosine_with_query_vec(query_vec, int(doc_id))
            lexical_boost = 0.08 * float(bm25_scores[doc_id] / max_bm25)
            scores[int(doc_id)] = dense_score + lexical_boost

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:TOP_K]


def build_context(query_vec: np.ndarray, ranked: list[tuple[int, float]]) -> str:
    blocks = []
    for doc_id, _ in ranked:
        if cosine_with_query_vec(query_vec, doc_id) < MIN_COSINE_SIM:
            continue
        doc = documents[doc_id]
        source = format_source(doc)
        source_line = f"\nSource: {source}" if source else ""
        blocks.append(f"Q: {doc['instruction']}\nA: {doc['response']}{source_line}")
        if len(blocks) >= CONTEXT_CHUNKS:
            break
    return "\n\n".join(blocks)


def format_source(doc: dict) -> str:
    title = doc.get("source_title") or doc.get("source_file")
    section = doc.get("source_section")
    clause = doc.get("source_clause")
    version = doc.get("version")

    parts = [str(part) for part in (title, section, f"clause {clause}" if clause else None) if part]
    source = ", ".join(parts)
    if version:
        source = f"{source}, version {version}" if source else f"version {version}"
    return source


def format_answer(doc: dict) -> str:
    source = format_source(doc)
    if not source:
        return doc["response"]
    return f"{doc['response']}\n\nSource: {source}"


def generate_answer(prompt: str) -> str:
    global _gen_tokenizer, _gen_model
    if _gen_model is None:
        _gen_tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
        _gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)
        _gen_model.to(_gen_device)
        _gen_model.eval()

    inputs = _gen_tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(_gen_device)
    with torch.inference_mode():
        output_ids = _gen_model.generate(**inputs, max_new_tokens=150, do_sample=False)
    return _gen_tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def answer_question(query: str) -> str:
    query = clean_text(query)
    if not query:
        return "Please enter a badminton question."
    if len(query) > 500:
        return "Please shorten the question to 500 characters or fewer."

    exact_match = documents_by_question.get(query.casefold())
    if exact_match:
        return format_answer(exact_match)

    query_vec = encode_query(query)
    ranked = retrieve(query, query_vec)
    if not ranked:
        return FALLBACK_MESSAGE

    top_id = ranked[0][0]
    top_cosine = cosine_with_query_vec(query_vec, top_id)
    if top_cosine < MIN_COSINE_SIM:
        return FALLBACK_MESSAGE
    if top_cosine >= DIRECT_ANSWER_SIM:
        return format_answer(documents[top_id])

    context = build_context(query_vec, ranked)
    if not context:
        return FALLBACK_MESSAGE

    prompt = (
        "Answer the badminton question using only the context below. "
        "Give a concise answer. If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    )
    try:
        generated = generate_answer(prompt)
        return generated or format_answer(documents[top_id])
    except Exception as exc:
        print(f"Generation failed; returning the best retrieved answer: {exc}")
        return format_answer(documents[top_id])


def chat(message: str, history: list[dict] | None = None) -> str:
    del history
    return answer_question(message)


demo = gr.ChatInterface(
    fn=chat,
    title="Badminton AI Chatbot",
    description=(
        "Ask about badminton rules, rankings, tournaments, officiating, and venue requirements. "
        "Answers are grounded in the included BWF dataset."
    ),
    examples=[
        "How are badminton players ranked?",
        "What happens if a line judge makes a wrong call?",
        "What is the minimum lighting level for Grade 1 tournaments?",
    ],
)

if __name__ == "__main__":
    demo.launch()
