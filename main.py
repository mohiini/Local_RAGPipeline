import os
import sys
import time
import json
import zipfile
import logging
import threading
from queue import Queue, Empty
from typing import List, Dict, Tuple, Optional
import numpy as np
import faiss
import pickle
import hashlib
import requests
import fitz
import docx
import pptx
import openpyxl

from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Configuration
DOCS_ROOT = os.getenv("DOCS_ROOT", "docs")
INDEX_PATH = os.getenv("INDEX_PATH", "docs.index")
META_PATH = os.getenv("META_PATH", "metadata.pkl")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/all-MiniLM-L6-v2")
#ollama pull llama3.1:8b-instruct
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama3.1:8b-instruct")
WATCH_DEBOUNCE_SECONDS = float(os.getenv("WATCH_DEBOUNCE_SECONDS", "1.0"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

#Ollama API
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

# Logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger("local-rag")

# Globals and locks
INDEX_LOCK = threading.Lock()
WORKER_QUEUE: "Queue[str]" = Queue()
WORKER_THREAD: Optional[threading.Thread] = None
STOP_EVENT = threading.Event()

# Embedding Model
EMBED_MODEL = None
try:
    # If using offline HF, set TRANSFORMERS_OFFLINE=0, $env:TRANSFORMERS_OFFLINE="1" in env before starting the app
    os.environ.setdefault("TRANSFORMERS_OFFLINE", os.getenv("TRANSFORMERS_OFFLINE", "0"))
    logger.info(f"Loading SentenceTransformer from: {EMBEDDING_MODEL_NAME}")
    EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    logger.info("Embedding model loaded successfully.")
except Exception as e:
    logger.error(f"Could not load SentenceTransformer model: {e}", exc_info=True)
    EMBED_MODEL = None

# Extractors
def extract_text_from_pdf(path: str) -> str:
    """Extracts text from each page using PyMuPDF. (No OCR fallback in base version)"""
    parts = []
    try:
        with fitz.open(path) as doc:
            for page in doc:
                try:
                    text = page.get_text("text", sort=True)
                    if text and text.strip():
                        parts.append(text)
                except Exception:
                    # Continue if a page fails
                    logger.debug(f"PDF page extraction failed for {path} page {page.number}", exc_info=True)
    except Exception as e:
        logger.error(f"Error opening PDF {path}: {e}", exc_info=True)
    return "\n".join(parts)

def extract_text_from_docx(path: str) -> str:
    """Extract paragraphs, tables, headers, footers from docx."""
    try:
        doc = docx.Document(path)
        parts: List[str] = []
        parts.extend([p.text for p in doc.paragraphs if p.text.strip()])
        for table in doc.tables:
            for r in table.rows:
                row_text = " | ".join(cell.text for cell in r.cells)
                if row_text.strip():
                    parts.append(row_text)
        # headers/footers
        for section in doc.sections:
            for p in section.header.paragraphs:
                if p.text.strip():
                    parts.append(p.text)
            for p in section.footer.paragraphs:
                if p.text.strip():
                    parts.append(p.text)
        return "\n".join(parts)
    except Exception as e:
        logger.error(f"Error extracting DOCX {path}: {e}", exc_info=True)
        return ""

def extract_text_from_pptx(path: str) -> str:
    """Extract text frames and tables from pptx slides."""
    try:
        prs = pptx.Presentation(path)
        parts: List[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                try:
                    if hasattr(shape, "has_text_frame") and shape.has_text_frame:
                        txt = shape.text
                        if txt and txt.strip():
                            parts.append(txt)
                    elif hasattr(shape, "has_table") and shape.has_table:
                        table = shape.table
                        for r in range(len(table.rows)):
                            row_text = " | ".join(table.cell(r, c).text for c in range(len(table.columns)))
                            if row_text.strip():
                                parts.append(row_text)
                except Exception:
                    continue
        return "\n".join([p for p in parts if p.strip()])
    except Exception as e:
        logger.error(f"Error extracting PPTX {path}: {e}", exc_info=True)
        return ""

def extract_text_from_xlsx(path: str) -> str:
    """Extracts text from xlsx worksheets."""
    try:
        wb = openpyxl.load_workbook(path, data_only=True)
        parts: List[str] = []
        for sheet in wb:
            for row in sheet.iter_rows(values_only=True):
                row_text = " | ".join(str(cell) for cell in row if cell is not None)
                if row_text.strip():
                    parts.append(row_text)
        return "\n".join(parts)
    except Exception as e:
        logger.error(f"Error extracting XLSX {path}: {e}", exc_info=True)
        return ""

def extract_text_from_txt(path: str) -> str:
    """Safely open text files (utf-8 fallback)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error reading TXT {path}: {e}", exc_info=True)
        return ""

# Dispatcher for extension
EXTRACTORS = {
    ".pdf": extract_text_from_pdf,
    ".docx": extract_text_from_docx,
    ".pptx": extract_text_from_pptx,
    ".xlsx": extract_text_from_xlsx,
    ".txt": extract_text_from_txt,
}

def extract_content_by_extension(path: str) -> str:
    """Route file path to correct extractor based on extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".zip":
        return ""
    extractor = EXTRACTORS.get(ext)
    if extractor:
        return extractor(path)
    logger.warning(f"No extractor for extension {ext} (file: {path})")
    return ""

# Utility helpers
def md5_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def atomic_write_index(index: faiss.Index, path: str) -> None:
    tmp = path + ".tmp"
    faiss.write_index(index, tmp)
    os.replace(tmp, path)

def atomic_write_bytes(data: bytes, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)

def atomic_pickle(obj, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)

# Ingestion & Indexing
def load_documents(root: str = DOCS_ROOT) -> List[Dict[str, str]]:
    """
    Walk `root`, extract supported files, unzip zip files at root level,
    and return a list of dicts: {"content": text, "source": relative_path}
    """
    if not os.path.exists(root):
        os.makedirs(root)
        return []

    for item in os.listdir(root):
        p = os.path.join(root, item)
        if item.lower().endswith(".zip") and os.path.isfile(p):
            try:
                with zipfile.ZipFile(p, "r") as z:
                    logger.info(f"Extracting ZIP: {p}")
                    z.extractall(root)
                # optional: keep zip for auditing; remove if preferred
                # os.remove(p)
            except Exception as e:
                logger.error(f"Failed extracting zip {p}: {e}", exc_info=True)

    docs: List[Dict[str, str]] = []
    for dirpath, _, files in os.walk(root):
        for fname in files:
            if fname.startswith(".") or fname.startswith("~") or fname.lower().endswith(".zip"):
                continue
            full = os.path.join(dirpath, fname)
            content = extract_content_by_extension(full)
            if content and content.strip():
                rel = os.path.relpath(full, root)
                docs.append({"content": content, "source": rel})
    return docs

def safe_load_metadata(meta_path: str) -> Tuple[List[str], List[str]]:
    """Load metadata, return (texts, sources). If corrupted/missing, return empty lists."""
    if not os.path.exists(meta_path):
        return [], []
    try:
        with open(meta_path, "rb") as f:
            texts, sources = pickle.load(f)
            if not isinstance(texts, list) or not isinstance(sources, list):
                raise ValueError("Invalid metadata format")
            return texts, sources
    except Exception as e:
        logger.warning(f"Could not load metadata {meta_path}: {e}. Starting fresh.", exc_info=True)
        return [], []

def build_index(docs: List[Dict[str, str]], index_path: str = INDEX_PATH, meta_path: str = META_PATH, force_rebuild: bool = False) -> None:
    if EMBED_MODEL is None:
        logger.error("Indexing skipped: embedding model unavailable.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    candidate_texts: List[str] = []
    candidate_sources: List[str] = []
    for d in docs:
        chunks = splitter.split_text(d["content"])
        if chunks:
            candidate_texts.extend(chunks)
            candidate_sources.extend([d["source"]] * len(chunks))

    if not candidate_texts:
        logger.info("No chunks extracted from provided docs.")
        return
        
    if force_rebuild:
        logger.info(f"Force rebuild: Indexing {len(candidate_texts)} chunks from scratch.")
        embeddings = EMBED_MODEL.encode(candidate_texts, convert_to_numpy=True, show_progress_bar=False)
        embeddings = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        
        with INDEX_LOCK:
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            atomic_write_index(index, index_path)
            atomic_pickle((candidate_texts, candidate_sources), meta_path)
            logger.info(f"Rebuild complete. Indexed {index.ntotal} chunks.")
        return

    existing_texts, existing_sources = safe_load_metadata(meta_path)
    existing_hashes = {md5_hash(t) for t in existing_texts}

    new_texts_with_sources: List[Tuple[str, str]] = []
    for t, s in zip(candidate_texts, candidate_sources):
        h = md5_hash(t)
        if h not in existing_hashes:
            new_texts_with_sources.append((t, s))
            existing_hashes.add(h)

    if not new_texts_with_sources:
        logger.info("No new unique chunks to index after deduplication.")
        return

    new_texts, new_sources = zip(*new_texts_with_sources)
    logger.info(f"Encoding {len(new_texts)} new chunks.")
    embeddings = EMBED_MODEL.encode(list(new_texts), convert_to_numpy=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]

    with INDEX_LOCK:
        index: Optional[faiss.Index] = None
        need_rebuild_all = False

        if os.path.exists(index_path):
            try:
                index = faiss.read_index(index_path)
                if index.d != dim:
                    logger.warning(f"Index dimension mismatch ({index.d} vs {dim}). Rebuilding all.")
                    need_rebuild_all = True
            except Exception as e:
                logger.warning(f"Could not read index ({e}). Rebuilding.")
                need_rebuild_all = True
        
        if need_rebuild_all:
            all_texts = list(existing_texts) + list(new_texts)
            all_sources = list(existing_sources) + list(new_sources)
            logger.info(f"Rebuilding index with {len(all_texts)} total chunks.")
            all_embeddings = EMBED_MODEL.encode(all_texts, convert_to_numpy=True)
            all_embeddings = np.array(all_embeddings, dtype="float32")
            faiss.normalize_L2(all_embeddings)
            index = faiss.IndexFlatIP(all_embeddings.shape[1])
            index.add(all_embeddings)
            atomic_write_index(index, index_path)
            atomic_pickle((all_texts, all_sources), meta_path)
            logger.info(f"Rebuild complete. Indexed {index.ntotal} chunks.")
            return

        if index is None:
            index = faiss.IndexFlatIP(dim)

        index.add(embeddings)
        updated_texts = list(existing_texts) + list(new_texts)
        updated_sources = list(existing_sources) + list(new_sources)

        atomic_write_index(index, index_path)
        atomic_pickle((updated_texts, updated_sources), meta_path)
        logger.info(f"Added {len(new_texts)} chunks. Total: {index.ntotal}. Press Ctrl + C for Prompt.")

# Retrieval & LLM
def retrieve(query: str, k: int = 5, index_path: str = INDEX_PATH, meta_path: str = META_PATH) -> List[Tuple[str, str]]:
    """Return list[(source, text)] for top-k results"""
    if EMBED_MODEL is None:
        logger.error("Cannot retrieve: embedding model not available.")
        return []

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        logger.warning("Index or metadata not found. Please index documents first.")
        return []

    with INDEX_LOCK:
        try:
            index = faiss.read_index(index_path)
        except Exception as e:
            logger.error(f"Failed to read index: {e}", exc_info=True)
            return []
        try:
            texts, sources = pickle.load(open(meta_path, "rb"))
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}", exc_info=True)
            return []

    q_embed = EMBED_MODEL.encode([query], convert_to_numpy=True)
    q_embed = np.array(q_embed, dtype="float32")
    if q_embed.ndim == 1:
        q_embed = q_embed.reshape(1, -1)
    faiss.normalize_L2(q_embed)

    total = index.ntotal
    if total == 0:
        return []
    k = min(k, total)
    D, I = index.search(q_embed, k)
    results: List[Tuple[str, str]] = []
    for idx in I[0]:
        if idx < len(texts):
            results.append((sources[idx], texts[idx]))
    return results

def ask_llm(prompt: str, model: str = LLM_MODEL_NAME, timeout: int = 120) -> str:
    payload = {"model": model, "prompt": prompt, "stream": True}
    out_parts: List[str] = []
    try:
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line: continue
                try:
                    obj = json.loads(line)
                    if response_part := obj.get("response"):
                        out_parts.append(response_part)
                    if obj.get("done"):
                        break
                except json.JSONDecodeError:
                    continue
        return "".join(out_parts).strip() or "[No output from model]"
    except requests.exceptions.RequestException as e:
        logger.error(f"LLM request failed: {e}", exc_info=True)
        return f"LLM error: {e}"

def answer_query(query: str, k: int = 10) -> str:
    """RAG: retrieve + build a constrained prompt + ask LLM"""
    results = retrieve(query, k=k)
    if not results:
        return "I could not find an answer in the documents."

    context_parts = []
    for src, txt in results:
        context_parts.append(f"Source: {src}\nContent: {txt}")
    context = "\n\n".join(context_parts)

    prompt =f"""You are an expert Q&A assistant. Your primary goal is to answer the user's question based exclusively on the provided context.
                Follow these rules strictly:
                1. Synthesize the information from the context to construct a comprehensive answer. Do not add any outside information.
                2. For each piece of information you provide, you MUST cite the source from the context it came from. For example, if the information is from 'source1.txt', end the sentence with `(Source: source1). Don't include suffix in the citation like '.txt'`.
                3. If the context does not contain the answer, you must respond with the exact phrase: "I could not find an answer in the documents."

Context:
---
{context}
---

Question: {query}

Answer:"""

    return ask_llm(prompt, model=LLM_MODEL_NAME)

# Watcher + worker
def index_worker():
    logger.info("Index worker started.")
    while not STOP_EVENT.is_set():
        try:
            path = WORKER_QUEUE.get(timeout=1)
        except Empty:
            continue
        
        time.sleep(WATCH_DEBOUNCE_SECONDS)
        paths_to_process = {path}
        while not WORKER_QUEUE.empty():
            paths_to_process.add(WORKER_QUEUE.get_nowait())

        docs_to_index: List[Dict[str, str]] = []
        for p in paths_to_process:
            if not os.path.exists(p):
                logger.debug(f"Skipping event for deleted path: {p}")
                continue

            if p.lower().endswith(".zip"):
                logger.info(f"Extracting zip file: {p}")
                try:
                    with zipfile.ZipFile(p, "r") as z: z.extractall(DOCS_ROOT)
                except Exception as e:
                    logger.error(f"Failed to extract zip {p}: {e}", exc_info=True)
            elif any(p.lower().endswith(ext) for ext in EXTRACTORS.keys()):
                content = extract_content_by_extension(p)
                if content and content.strip():
                    source = os.path.relpath(p, DOCS_ROOT)
                    docs_to_index.append({"content": content, "source": source})
        
        if docs_to_index:
            logger.info(f"Indexing {len(docs_to_index)} changed document(s).")
            build_index(docs_to_index)
            
    logger.info("Index worker stopped.")

class DocChangeHandler(FileSystemEventHandler):
    """Push events into a queue for the worker to handle (debounced, serialized)."""
    def on_created(self, event):
        if event.is_directory:
            return
        WORKER_QUEUE.put(event.src_path)

    def on_modified(self, event):
        if event.is_directory:
            return
        WORKER_QUEUE.put(event.src_path)

def start_watcher():
    global WORKER_THREAD
    if not os.path.exists(DOCS_ROOT):
        os.makedirs(DOCS_ROOT)
    observer = Observer()
    handler = DocChangeHandler()
    observer.schedule(handler, path=DOCS_ROOT, recursive=True)
    observer.start()
    WORKER_THREAD = threading.Thread(target=index_worker, daemon=True)
    WORKER_THREAD.start()
    logger.info(f"Watching '{DOCS_ROOT}' for changes. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down watcher.")
        observer.stop()
        STOP_EVENT.set()
        observer.join()
        WORKER_THREAD.join()
        logger.info("Watcher stopped.")

# Main CLI
def main():
    if not os.path.exists(DOCS_ROOT):
        os.makedirs(DOCS_ROOT)
        logger.info(f"Created docs root: {DOCS_ROOT}")

    logger.info("Initial scan and indexing (if any documents present).")
    docs = load_documents(DOCS_ROOT)
    if docs:
        build_index(docs)
    else:
        logger.info("No documents found during initial scan.")

    try:
        while True:
            q = input("\nAsk a question (type 'exit' to quit, 'watch' to watch folder): ").strip()
            if not q:
                continue
            if q.lower() == "exit":
                break
            if q.lower() == "watch":
                start_watcher()
                continue
            if q.lower() == "reindex":
                docs = load_documents(DOCS_ROOT)
                if docs:
                    build_index(docs, force_rebuild=True)
                else:
                    logger.info("No documents found to reindex.")
                continue

            logger.info("Retrieving context.")
            if not os.path.exists(INDEX_PATH):
                logger.warning("Index not found. Add docs to the docs/ folder and run 'reindex' or start watcher.")
                continue
            print("\nThinking...\n")
            ans = answer_query(q)
            print("\nResponse:\n")
            print(ans)
    except (KeyboardInterrupt, EOFError):
        logger.info("Exiting...")

if __name__ == "__main__":
    main()