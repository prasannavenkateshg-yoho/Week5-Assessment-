"""
Week 5 Weekly Assessment | Task 1: Multi-Format Incremental Ingestion
- Ingests all files in data/ (PDFs incl. scanned OCR + HR-only, DOCX, XLSX with 2 sheets)
- Attaches metadata: source, page_or_section, created_date, last_synced_at, allowed_roles
- Uses SHA-256 hashing (index_registry.json) to skip unchanged files
- Demonstrates Run 1 (index all), Run 2 (skip all), Run 3 (modify 1 file -> re-index only that file)
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter

from document_loader import load_document

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
REGISTRY_PATH = BASE_DIR / "index_registry.json"
COLLECTION_NAME = "week5_assessment_docs"

# Role-based access mapping (HR-only confidential docs restricted to "hr")
ROLE_RULES = {
    "hr_salary_revision_confidential.pdf": "hr",
}


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}


def save_registry(reg: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )


def ingest_directory(data_dir: Path = DATA_DIR, chunk_size: int = 450, chunk_overlap: int = 50) -> dict:
    registry = load_registry()
    collection = get_collection()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    supported_exts = {".pdf", ".docx", ".xlsx"}
    files = sorted(f for f in data_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_exts)

    indexed_files = 0
    indexed_chunks = 0
    skipped_files = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for fpath in files:
        fhash = compute_sha256(fpath)
        prev = registry.get(fpath.name)
        if prev and prev.get("hash") == fhash:
            skipped_files += 1
            continue

        items = load_document(fpath)
        created_iso = datetime.fromtimestamp(fpath.stat().st_ctime, tz=timezone.utc).date().isoformat()
        allowed_roles = ROLE_RULES.get(fpath.name, "employee,hr")

        try:
            collection.delete(where={"source": fpath.name})
        except Exception:
            pass

        ids, docs, metas = [], [], []
        c_idx = 0
        for item in items:
            for piece in splitter.split_text(item["text"]):
                c_idx += 1
                ids.append(f"{fpath.name}::{fhash[:8]}::{c_idx}")
                docs.append(piece)
                metas.append({
                    "source": item["source"],
                    "page_or_section": item["page_or_section"],
                    "created_date": created_iso,
                    "last_synced_at": now_iso,
                    "allowed_roles": allowed_roles,
                })

        if ids:
            collection.add(ids=ids, documents=docs, metadatas=metas)

        registry[fpath.name] = {
            "hash": fhash,
            "chunks": len(ids),
            "allowed_roles": allowed_roles,
            "last_synced_at": now_iso,
        }
        indexed_files += 1
        indexed_chunks += len(ids)

    save_registry(registry)
    return {
        "total_files": len(files),
        "indexed_files": indexed_files,
        "indexed_chunks": indexed_chunks,
        "skipped_files": skipped_files,
    }


def main():
    parser = argparse.ArgumentParser(description="Task 1: Incremental Multi-Format Ingestion Demo")
    parser.add_argument("--demo-3-runs", action="store_true", help="Demonstrate Run 1, Run 2 (skip), Run 3 (1 changed)")
    args = parser.parse_args()

    if args.demo_3_runs:
        if REGISTRY_PATH.exists():
            REGISTRY_PATH.unlink()
        r1 = ingest_directory()
        print(f"Run 1: indexed {r1['indexed_files']} files, {r1['indexed_chunks']} chunks")

        r2 = ingest_directory()
        print(f"Run 2: {r2['skipped_files']} unchanged -> skipped")

        # Simulate changing 1 file (append a temporary whitespace note to employee_handbook.docx, then restore)
        from docx import Document
        hb = DATA_DIR / "employee_handbook.docx"
        orig_bytes = hb.read_bytes()
        try:
            d = Document(hb)
            d.add_paragraph("Updated revision note: Reviewed for Q4 compliance.")
            d.save(hb)
            r3 = ingest_directory()
            print(f"Run 3 (1 changed): re-indexed {r3['indexed_files']} file ({r3['indexed_chunks']} chunks), skipped {r3['skipped_files']} unchanged")
        finally:
            hb.write_bytes(orig_bytes)
            ingest_directory()
    else:
        r = ingest_directory()
        print(f"Indexed: {r['indexed_files']} files ({r['indexed_chunks']} chunks) | Skipped (unchanged): {r['skipped_files']}")


if __name__ == "__main__":
    main()
