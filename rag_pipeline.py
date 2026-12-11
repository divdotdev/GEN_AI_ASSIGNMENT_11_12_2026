"""8-Step Image-to-Text RAG Pipeline for Scanned PDFs."""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "hostel_handbook_scanned.pdf"
DEFAULT_GOLDEN = BASE_DIR / "golden_test_set.csv"
DEFAULT_RESULTS = BASE_DIR / "results.csv"
DEFAULT_OUTPUT = BASE_DIR / "terminal_output.txt"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.30
MIN_CHUNK_CHARS = 120
MAX_CHUNK_CHARS = 700
REFUSAL_THRESHOLD = 0.30
TOP_K = 3
RRF_K = 60

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "may", "of", "on", "or", "the", "to", "will",
    "with", "can", "i", "my", "do", "what", "how", "who", "when", "where",
    "this", "that", "their", "they", "only", "must", "any", "per",
}


@dataclass
class Chunk:
    chunk_id: str
    page: int
    text: str


class TeeLogger:
    """Writes output to both stdout and an in-memory buffer for saving terminal_output.txt."""

    def __init__(self) -> None:
        self._buf = io.StringIO()

    def log(self, text: str = "") -> None:
        print(text)
        self._buf.write(text + "\n")

    def getvalue(self) -> str:
        return self._buf.getvalue()


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def tesseract_version() -> str:
    try:
        out = subprocess.check_output(["tesseract", "--version"], text=True, stderr=subprocess.STDOUT)
        first_line = out.strip().splitlines()[0]
        parts = first_line.split()
        return f"Tesseract {parts[1]}" if len(parts) >= 2 else first_line
    except Exception:
        return "Tesseract (unknown)"


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    result = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        result.append(t)
    return result


def content_tokens(text: str) -> set[str]:
    return set(tokenize(text))


# ---------------------------------------------------------------------------
# STEP 1: LOAD & EXTRACT (IMAGE TO TEXT)
# ---------------------------------------------------------------------------
def step1_load_and_extract(pdf_path: Path, logger: TeeLogger, dpi: int = 300) -> list[dict]:
    logger.log("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    logger.log(f"File: {pdf_path.name}")

    doc = pymupdf.open(pdf_path)
    pages_data: list[dict] = []

    logger.log(f"Pages loaded: {len(doc)}")
    logger.log("Page | Text layer chars | Images | OCR chars | Method")

    total_chars = 0
    for idx, page in enumerate(doc, start=1):
        text_layer = (page.get_text("text") or "").strip()
        images = page.get_images(full=True)

        if len(text_layer) > 20:
            extracted = text_layer
            ocr_chars = 0
            method = "Text layer"
        else:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            extracted = pytesseract.image_to_string(img)
            ocr_chars = len(extracted)
            method = f"OCR (Tesseract, {dpi} dpi)"

        total_chars += len(extracted)
        logger.log(f"{idx:<4} | {len(text_layer):<16} | {len(images):<6} | {ocr_chars:<9} | {method}")
        pages_data.append({"page": idx, "text": extracted})

    doc.close()
    logger.log(f"Total characters: {total_chars}")
    logger.log("\n")
    return pages_data


# ---------------------------------------------------------------------------
# STEP 2: CLEAN
# ---------------------------------------------------------------------------
def step2_clean(pages_data: list[dict], logger: TeeLogger) -> list[dict]:
    logger.log("========== STEP 2: CLEAN ==========")
    chars_before = sum(len(p["text"]) for p in pages_data)

    stats = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    first_lines = []
    last_lines = []
    for p in pages_data:
        lines = [ln.strip() for ln in p["text"].splitlines() if ln.strip()]
        if lines:
            first_lines.append(lines[0])
            last_lines.append(lines[-1])

    repeated_headers = {line for line, cnt in Counter(first_lines).items() if cnt > 1}
    repeated_footers = {line for line, cnt in Counter(last_lines).items() if cnt > 1}

    cleaned_pages: list[dict] = []
    for p in pages_data:
        raw_text = p["text"]
        kept_lines: list[str] = []
        seen_lines: set[str] = set()

        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                kept_lines.append("")
                continue

            # Page Number Removal
            if re.fullmatch(r"(page\s*\d+(\s*of\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?)", stripped, re.IGNORECASE):
                stats["Page Number Removal"] += 1
                continue
            if re.search(r"\bpage\s*\d+(\s*of\s*\d+)?\b", stripped, re.IGNORECASE):
                stats["Page Number Removal"] += 1
                stripped = re.sub(r"\bpage\s*\d+(\s*of\s*\d+)?\b", "", stripped, flags=re.IGNORECASE).strip()
                if not stripped:
                    continue

            # Header and Footer Removal
            if (
                stripped in repeated_headers
                or stripped in repeated_footers
                or "Hostel Handbook" in stripped
                or "Hostel Administration" in stripped
            ):
                stats["Header and Footer Removal"] += 1
                continue

            # Duplicate Text Removal
            if stripped in seen_lines and len(stripped) > 20:
                stats["Duplicate Text Removal"] += 1
                continue
            seen_lines.add(stripped)

            kept_lines.append(stripped)

        text = "\n".join(kept_lines)

        # Text Normalization
        norm = unicodedata.normalize("NFKC", text)
        norm = norm.replace("“", '"').replace("”", '"').replace("’", "'").replace("—", "-")
        stats["Text Normalization"] += 1
        text = norm

        # Whitespace Removal
        before_ws = text
        text = re.sub(r"[ \t]{2,}", " ", text)
        ws_blocks = len(re.findall(r"\n{3,}", text))
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text != before_ws:
            stats["Whitespace Removal"] += max(1, ws_blocks)

        cleaned_pages.append({"page": p["page"], "raw_text": raw_text, "text": text})

    chars_after = sum(len(p["text"]) for p in cleaned_pages)
    logger.log(f"Characters before cleaning: {chars_before}")
    logger.log(f"Characters after cleaning : {chars_after}")
    logger.log("Method                      | Count")
    for method, count in stats.items():
        logger.log(f"{method:<27} | {count}")
    logger.log("--- Sample BEFORE (page 1, first 300 characters) ---")
    logger.log(cleaned_pages[0]["raw_text"][:300])
    logger.log("--- Sample AFTER (page 1, first 300 characters) ---")
    logger.log(cleaned_pages[0]["text"][:300])
    logger.log("\n")
    return cleaned_pages


# ---------------------------------------------------------------------------
# STEP 3: CHUNK (SEMANTIC)
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        for part in re.split(r"(?<=[.!?])\s+", para):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def step3_semantic_chunk(cleaned_pages: list[dict], model: SentenceTransformer, logger: TeeLogger) -> list[Chunk]:
    chunks: list[Chunk] = []
    counter = 0

    for page_obj in cleaned_pages:
        page_num = page_obj["page"]
        sentences = split_sentences(page_obj["text"])
        if not sentences:
            continue

        sent_embs = model.encode(sentences, convert_to_numpy=True)
        current: list[str] = [sentences[0]]

        for i in range(1, len(sentences)):
            cur_text = " ".join(current)
            sim = cosine_sim(sent_embs[i - 1], sent_embs[i])
            next_len = len(cur_text) + 1 + len(sentences[i])

            if (sim < SIMILARITY_THRESHOLD and len(cur_text) >= MIN_CHUNK_CHARS) or next_len > MAX_CHUNK_CHARS:
                chunks.append(Chunk(chunk_id=f"p{page_num}_c{counter:02d}", page=page_num, text=cur_text))
                counter += 1
                current = [sentences[i]]
            else:
                current.append(sentences[i])

        if current:
            chunks.append(Chunk(chunk_id=f"p{page_num}_c{counter:02d}", page=page_num, text=" ".join(current)))
            counter += 1

    lengths = [len(c.text) for c in chunks]
    logger.log("========== STEP 3: CHUNK (SEMANTIC) ==========")
    logger.log("Method: Semantic Chunking (split where similarity between neighbouring sentences drops)")
    logger.log(
        f"Parameters: model={EMBED_MODEL_NAME}, similarity_threshold={SIMILARITY_THRESHOLD:g}, "
        f"min_chars={MIN_CHUNK_CHARS}, max_chars={MAX_CHUNK_CHARS}, never across pages"
    )
    logger.log(f"Number of chunks: {len(chunks)}")
    logger.log(f"Chunk length (characters): min {min(lengths)} | avg {round(sum(lengths) / len(lengths))} | max {max(lengths)}")
    for idx, c in enumerate(chunks[:2], start=1):
        logger.log(f"--- Sample chunk {idx} ---")
        logger.log(f"id: {c.chunk_id} | metadata: page {c.page}")
        logger.log(c.text)
    logger.log("\n")
    return chunks


# ---------------------------------------------------------------------------
# STEP 4: EMBED
# ---------------------------------------------------------------------------
def step4_embed(chunks: list[Chunk], model: SentenceTransformer, logger: TeeLogger) -> np.ndarray:
    t0 = time.time()
    embeddings = model.encode([c.text for c in chunks], normalize_embeddings=True, convert_to_numpy=True)
    elapsed = time.time() - t0

    logger.log("========== STEP 4: EMBED ==========")
    logger.log(f"Model: sentence-transformers/{EMBED_MODEL_NAME} (SBERT)")
    logger.log(f"Embedding dimension: {embeddings.shape[1]}")
    logger.log(f"Vectors created: {len(chunks)}")
    logger.log(f"Time taken: {elapsed:.2f} s")
    logger.log("\n")
    return embeddings


# ---------------------------------------------------------------------------
# STEP 5: VECTOR STORE (ChromaDB)
# ---------------------------------------------------------------------------
def step5_vector_store(chunks: list[Chunk], embeddings: np.ndarray, logger: TeeLogger):
    client = chromadb.Client()
    collection_name = "hostel_handbook"
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)

    collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[{"page": c.page} for c in chunks],
    )

    logger.log("========== STEP 5: VECTOR STORE ==========")
    logger.log("Store: ChromaDB")
    logger.log(f"Collection / index name: {collection_name}")
    logger.log(f"Vectors stored: {collection.count()}")
    logger.log("Distance metric: cosine")
    logger.log("\n")
    return collection


# ---------------------------------------------------------------------------
# STEP 6: RETRIEVE (HYBRID SEARCH + NAIVE BASELINE)
# ---------------------------------------------------------------------------
def naive_retrieve(collection, model: SentenceTransformer, question: str, k: int = TOP_K) -> list[dict]:
    q_emb = model.encode([question], normalize_embeddings=True, convert_to_numpy=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=k, include=["documents", "metadatas", "distances"])
    hits = []
    for i in range(len(res["ids"][0])):
        hits.append(
            {
                "id": res["ids"][0][i],
                "page": res["metadatas"][0][i]["page"],
                "text": res["documents"][0][i],
                "dense_rank": i + 1,
                "bm25_rank": None,
                "rrf_score": None,
                "score": 1.0 - float(res["distances"][0][i]),
            }
        )
    return hits


def hybrid_retrieve(
    collection,
    chunks: list[Chunk],
    model: SentenceTransformer,
    bm25: BM25Okapi,
    question: str,
    k: int = TOP_K,
) -> list[dict]:
    q_emb = model.encode([question], normalize_embeddings=True, convert_to_numpy=True).tolist()
    res = collection.query(
        query_embeddings=q_emb,
        n_results=len(chunks),
        include=["documents", "metadatas", "distances"],
    )

    dense_ranks: dict[str, int] = {}
    dense_scores: dict[str, float] = {}
    for rank, cid in enumerate(res["ids"][0], start=1):
        dense_ranks[cid] = rank
        dense_scores[cid] = 1.0 - float(res["distances"][0][rank - 1])

    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)
    bm25_ranks = {chunks[idx].chunk_id: rank for rank, idx in enumerate(bm25_order, start=1) if bm25_scores[idx] > 0}

    fused = []
    for c in chunks:
        d_rank = dense_ranks.get(c.chunk_id)
        b_rank = bm25_ranks.get(c.chunk_id)
        rrf = (1.0 / (RRF_K + d_rank) if d_rank else 0.0) + (1.0 / (RRF_K + b_rank) if b_rank else 0.0)
        fused.append(
            {
                "id": c.chunk_id,
                "page": c.page,
                "text": c.text,
                "dense_rank": d_rank,
                "bm25_rank": b_rank,
                "rrf_score": rrf,
                "score": dense_scores.get(c.chunk_id, 0.0),
            }
        )

    fused.sort(key=lambda x: (x["rrf_score"], x["score"]), reverse=True)
    return fused[:k]


# ---------------------------------------------------------------------------
# STEP 7: ANSWER & REFUSAL
# ---------------------------------------------------------------------------
def answer_question(hits: list[dict]) -> dict:
    if not hits:
        return {"answer": "I couldn't find this in the document.", "sources": [], "refused": True, "top_score": 0.0}

    top_score = max(h["score"] for h in hits)
    sources = [h["id"] for h in hits]
    if top_score < REFUSAL_THRESHOLD:
        return {
            "answer": "I couldn't find this in the document.",
            "sources": sources,
            "refused": True,
            "top_score": top_score,
        }

    best = hits[0]
    return {
        "answer": f"{best['text']}  [page {best['page']}]",
        "sources": sources,
        "refused": False,
        "top_score": top_score,
    }


# ---------------------------------------------------------------------------
# STEP 8: EVALUATION (K = 3)
# ---------------------------------------------------------------------------
def overlap_ratio(pred: str, ref: str) -> float:
    ref_toks = content_tokens(ref)
    pred_toks = content_tokens(pred)
    if not ref_toks:
        return 1.0
    return len(ref_toks & pred_toks) / len(ref_toks)


def faithfulness(answer: str, hits: list[dict]) -> float:
    ans_toks = content_tokens(re.sub(r"\[page \d+\]", "", answer))
    ctx_toks = set()
    for h in hits:
        ctx_toks |= content_tokens(h["text"])
    if not ans_toks:
        return 1.0
    return len(ans_toks & ctx_toks) / len(ans_toks)


def evaluate_pipeline(name: str, retrieve_fn, golden_rows: list[dict]) -> tuple[list[dict], dict]:
    rows_out = []
    hits_list, rrs, corr_list, faith_list, latencies = [], [], [], [], []
    oos_total = 0
    oos_refused = 0
    wrongly_refused = 0

    for row in golden_rows:
        t0 = time.time()
        retrieved = retrieve_fn(row["question"])
        res = answer_question(retrieved)
        latency = time.time() - t0
        latencies.append(latency)

        in_scope = row["in_scope"].strip().lower() == "yes"
        refused = res["refused"]

        if in_scope:
            if refused:
                wrongly_refused += 1
            exp_page = int(row["expected_page"])
            rank = next((i for i, h in enumerate(retrieved, start=1) if h["page"] == exp_page), None)
            hit = 1 if rank is not None else 0
            rr = 1.0 / rank if rank is not None else 0.0
            corr = 0.0 if refused else overlap_ratio(res["answer"], row["reference_answer"])
            faith = 1.0 if refused else faithfulness(res["answer"], retrieved)

            hits_list.append(hit)
            rrs.append(rr)
            corr_list.append(corr)
            faith_list.append(faith)

            rows_out.append(
                {
                    "pipeline": name,
                    "id": row["id"],
                    "in_scope": "yes",
                    "hit_at_3": hit,
                    "rr": f"{rr:.2f}",
                    "correctness": f"{corr:.2f}",
                    "faithfulness": f"{faith:.2f}",
                    "refused": "yes" if refused else "no",
                    "top_score": f"{res['top_score']:.2f}",
                    "latency_s": f"{latency:.4f}",
                }
            )
        else:
            oos_total += 1
            if refused:
                oos_refused += 1
            rows_out.append(
                {
                    "pipeline": name,
                    "id": row["id"],
                    "in_scope": "no",
                    "hit_at_3": "-",
                    "rr": "-",
                    "correctness": "-",
                    "faithfulness": "-",
                    "refused": "yes" if refused else "no",
                    "top_score": f"{res['top_score']:.2f}",
                    "latency_s": f"{latency:.4f}",
                }
            )

    summary = {
        "pipeline": name,
        "hit_at_3": sum(hits_list) / len(hits_list),
        "mrr": sum(rrs) / len(rrs),
        "correctness": sum(corr_list) / len(corr_list),
        "faithfulness": sum(faith_list) / len(faith_list),
        "refusal_rate": oos_refused / oos_total if oos_total else 0.0,
        "oos_refused": oos_refused,
        "oos_total": oos_total,
        "wrongly_refused": wrongly_refused,
        "avg_latency": sum(latencies) / len(latencies),
    }
    return rows_out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="8-Step Image-to-Text RAG Pipeline")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--student", type=str, default="Sample Student (R-000)")
    parser.add_argument("--question", type=str, default=None, help="Optional single question for live demo")
    args = parser.parse_args()

    logger = TeeLogger()
    run_t0 = time.time()

    # STEP 0
    logger.log("========== STEP 0: RUN INFO ==========")
    logger.log(f"Student / team : {args.student}")
    logger.log(f"Document       : {args.pdf.name}")
    logger.log(f"Python version : {sys.version.split()[0]}")
    logger.log(
        "Libraries      : "
        f"pymupdf=={pkg_version('pymupdf')}, "
        f"pytesseract=={pkg_version('pytesseract')}, "
        f"sentence-transformers=={pkg_version('sentence-transformers')}, "
        f"chromadb=={pkg_version('chromadb')}, "
        f"rank-bm25=={pkg_version('rank-bm25')}"
    )
    logger.log(f"OCR engine     : {tesseract_version()}")
    logger.log("LLM used       : none (best passage returned as the answer)")
    logger.log(f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.log("\n")

    # STEPS 1-5
    pages_data = step1_load_and_extract(args.pdf, logger)
    cleaned_pages = step2_clean(pages_data, logger)
    model = SentenceTransformer(EMBED_MODEL_NAME)
    chunks = step3_semantic_chunk(cleaned_pages, model, logger)
    embeddings = step4_embed(chunks, model, logger)
    collection = step5_vector_store(chunks, embeddings, logger)
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    # STEP 6
    sample_q = "I am going home for a week. Can I get money back for meals?"
    sample_hits = hybrid_retrieve(collection, chunks, model, bm25, sample_q, k=TOP_K)
    logger.log("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    logger.log(f"Question: {sample_q}")
    logger.log("Rank | Chunk id | Page | Dense rank | BM25 rank | RRF score")
    for rank, h in enumerate(sample_hits, start=1):
        b_str = str(h["bm25_rank"]) if h["bm25_rank"] is not None else "-"
        logger.log(f"{rank:<4} | {h['id']:<8} | {h['page']:<4} | {h['dense_rank']:<10} | {b_str:<9} | {h['rrf_score']:.4f}")
    logger.log("\n")

    # STEP 7
    demo_qs = [
        ("Q1", "What time do the hostel gates close on a Saturday?"),
        ("Q2", "Can I keep an electric kettle in my room?"),
        ("Q3 (out of scope)", "What is the placement record of the college?"),
    ]
    if args.question:
        demo_qs.append(("Q4 (custom)", args.question))

    logger.log("========== STEP 7: ANSWERS ==========")
    for label, q_text in demo_qs:
        hits = hybrid_retrieve(collection, chunks, model, bm25, q_text, k=TOP_K)
        res = answer_question(hits)
        a_label = label.split()[0].replace("Q", "A")
        logger.log(f"{label}: {q_text}")
        logger.log(f"{a_label}: {res['answer']}")
        logger.log(f"Sources: {', '.join(res['sources'])}")
        logger.log(f"Refused: {'YES' if res['refused'] else 'NO'} (top score {res['top_score']:.2f}, threshold {REFUSAL_THRESHOLD:g})")
        logger.log("----------")
    logger.log("\n")

    # STEP 8
    with open(args.golden, newline="", encoding="utf-8") as f:
        golden_rows = list(csv.DictReader(f))

    naive_rows, naive_sum = evaluate_pipeline(
        "Naive RAG",
        lambda q: naive_retrieve(collection, model, q, k=TOP_K),
        golden_rows,
    )
    hybrid_rows, hybrid_sum = evaluate_pipeline(
        "Required (Hybrid)",
        lambda q: hybrid_retrieve(collection, chunks, model, bm25, q, k=TOP_K),
        golden_rows,
    )

    with open(DEFAULT_RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["pipeline", "id", "in_scope", "hit_at_3", "rr", "correctness", "faithfulness", "refused", "top_score", "latency_s"],
        )
        writer.writeheader()
        writer.writerows(naive_rows + hybrid_rows)

    logger.log("========== STEP 8: EVALUATION (K = 3) ==========")
    for p_name, rows in [("Naive RAG", naive_rows), ("Required (Hybrid)", hybrid_rows)]:
        logger.log(f"Pipeline: {p_name}")
        logger.log("ID  | Hit@3 | RR   | Correctness | Faithfulness | Refused")
        for r in rows:
            logger.log(
                f"{r['id']:<3} | {str(r['hit_at_3']):<5} | {str(r['rr']):<4} | "
                f"{str(r['correctness']):<11} | {str(r['faithfulness']):<12} | {r['refused']}"
            )
        logger.log("\n")

    logger.log("---------- SUMMARY ----------")
    logger.log("Pipeline           | Hit@3 | MRR  | Correctness | Faithfulness | Refusal rate")
    for s in [naive_sum, hybrid_sum]:
        ref_str = f"{s['refusal_rate']:.2f} ({s['oos_refused']} of {s['oos_total']})"
        logger.log(
            f"{s['pipeline']:<18} | {s['hit_at_3']:.2f}  | {s['mrr']:.2f} | "
            f"{s['correctness']:.2f}        | {s['faithfulness']:.2f}         | {ref_str}"
        )
    logger.log(f"Wrongly refused in-scope questions: Naive {naive_sum['wrongly_refused']} | Required {hybrid_sum['wrongly_refused']}")
    logger.log(f"Average time per question: Naive {naive_sum['avg_latency']:.2f} s | Required {hybrid_sum['avg_latency']:.2f} s")
    logger.log("Saved per-question results to results.csv")
    logger.log("\n")
    logger.log(f"========== RUN COMPLETE: {time.time() - run_t0:.1f} s ==========")

    DEFAULT_OUTPUT.write_text(logger.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
