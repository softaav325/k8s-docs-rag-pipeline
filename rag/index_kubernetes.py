import os
import sys
import time
import re
import hashlib
from pathlib import Path

import chromadb
import ollama

ROOT = Path(__file__).resolve().parents[1]

DOCS = Path(os.getenv(
    "DOCS_PATH",
    ROOT / "datasets/raw/kubernetes_docs/content/en/docs"
))
EXAMPLES = DOCS.parent / "examples"
DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "rag/vector_db"))

# A separate collection is used so the existing Nomic collection remains untouched.
COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "kubernetes_docs_nemotron35_1b"
)

# Local indexing model. The matching OpenRouter model is used later by the Vercel API.
MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "maternion/nemotron-3.5-embed:1b"
)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
QUERY_EMBED_MODEL = os.getenv(
    "OPENROUTER_QUERY_EMBED_MODEL",
    "nvidia/nemotron-3.5-embed-1b:free"
)

EXTENSIONS = {".md", ".mdx"}
SKIP = {".git", "node_modules", "vendor", "public", "static", "testdata"}

# Ollama accepts a list of input texts in one embedding request.
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "64"))
MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "5"))
RETRY_BASE_SECONDS = 2

# Set RESET_COLLECTION=1 only when intentionally rebuilding this target collection.
# This never deletes the original `kubernetes_docs` collection.
RESET_COLLECTION = os.getenv("RESET_COLLECTION", "0") == "1"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180


def ollama_embed(client, texts):
    """Create local embeddings with one persistent Ollama client; preserve input order."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = client.embed(model=MODEL, input=texts)
            embeddings = (
                result.get("embeddings") if isinstance(result, dict)
                else getattr(result, "embeddings", None)
            )

            if not isinstance(embeddings, list) or len(embeddings) != len(texts):
                raise RuntimeError(
                    "Ollama returned an unexpected number of embeddings: "
                    f"expected {len(texts)}, got "
                    f"{len(embeddings) if isinstance(embeddings, list) else 'invalid response'}"
                )

            if any(not isinstance(vector, list) or not vector for vector in embeddings):
                raise RuntimeError("Ollama returned an empty or invalid embedding.")

            dimensions = {len(vector) for vector in embeddings}
            if len(dimensions) != 1:
                raise RuntimeError(f"Inconsistent embedding dimensions: {dimensions}")

            return embeddings

        except Exception as error:
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Ollama embedding failed after {MAX_RETRIES} attempts: {error}"
                ) from error

            delay = RETRY_BASE_SECONDS * (2 ** (attempt - 1))
            print(
                f"Ollama embedding error; retry {attempt}/{MAX_RETRIES} "
                f"in {delay}s: {error}"
            )
            time.sleep(delay)

    raise RuntimeError("Ollama embedding request failed.")


def expand_code_shortcodes(text: str) -> str:
    pattern = re.compile(
        r'\{\{[%<]\s*(?:codenew|code_sample)\s+'
        r'file=["\']([^"\']+)["\']\s*[%>]}}'
    )

    def replace_code(match):
        relative_path = match.group(1).replace("\\", "/").lstrip("/")
        example_path = (EXAMPLES / relative_path).resolve()

        try:
            example_path.relative_to(EXAMPLES.resolve())
        except ValueError:
            print(f"WARNING: Invalid example path: {relative_path}")
            return f"\n[Example path rejected: {relative_path}]\n"

        if not example_path.is_file():
            print(f"WARNING: Example not found: {relative_path}")
            return f"\n[Example file not found: {relative_path}]\n"

        try:
            code = example_path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).strip()
        except OSError as error:
            print(f"WARNING: Cannot read {relative_path}: {error}")
            return f"\n[Example could not be read: {relative_path}]\n"

        if not code:
            print(f"WARNING: Empty example: {relative_path}")
            return f"\n[Example file is empty: {relative_path}]\n"

        language = example_path.suffix.lstrip(".") or "text"

        print(f"Loaded example: {relative_path}")

        return f"\n```{language}\n{code}\n```\n"

    return pattern.sub(replace_code, text)

def clean_markdown(text: str) -> str:
    # 0. Substitute external Kubernetes examples content
    text = expand_code_shortcodes(text)

    # 1. Remove YAML front matter
    text = re.sub(
        r"\A---\s*\n.*?\n---\s*\n?",
        "",
        text,
        count=1,
        flags=re.DOTALL
    )

    # 2. Remove Hugo "What's next" section
    text = re.sub(
        r'(?ims)^\s*#{1,6}\s*(?:'
        r'\{\{[%<]\s*heading\s+["\']whatsnext["\']\s*[%>]\}\}'
        r'|what[’\']s next'
        r')\s*\n.*?(?=^\s*#{1,6}\s+|\Z)',
        '',
        text
    )

    # 3. Preserve visible glossary_tooltip text (supports both {{< and {{%)
    def glossary_replacement(match):
        attrs = match.group(1)
        found = re.search(r'\btext=["\']([^"\']+)["\']', attrs)
        if found:
            return found.group(1)
        found = re.search(r'\bterm_id=["\']([^"\']+)["\']', attrs)
        return found.group(1).replace("-", " ") if found else ""

    text = re.sub(
        r'\{\{[%<]\s*glossary_tooltip\s+(.*?)\s*[%>]\}\}',
        glossary_replacement,
        text
    )

    # === NEW: Extract meaning from glossary_definition before removal (supports both {{< and {{%) ===
    def glossary_definition_replacement(match):
        attrs = match.group(1)
        prepend = re.search(r'\bprepend=["\']([^"\']+)["\']', attrs)
        term_id = re.search(r'\bterm_id=["\']([^"\']+)["\']', attrs)
        
        parts = []
        if prepend:
            parts.append(prepend.group(1).strip())
        if term_id:
            parts.append(f"(Reference term: {term_id.group(1).replace('-', ' ')})")
            
        return " ".join(parts) if parts else ""

    text = re.sub(
        r'\{\{[%<]\s*glossary_definition\s+(.*?)\s*[%>]\}\}',
        glossary_definition_replacement,
        text
    )
    
    # 4. Preserve Hugo link text (supports both {{< and {{%)
    text = re.sub(
        r'\{\{[%<]\s*link\s+text=["\']([^"\']+)["\'][^>]*?[%>]\}\}',
        r'\1',
        text
    )

    # 5. Remove alert, note, caution, warning, and tip wrappers
    text = re.sub(
        r'\{\{[%<]\s*/?\s*(?:alert|note|caution|warning|tip)\b[^}%]*[%>]\}\}',
        '',
        text
    )

    # 5b. Remove mermaid diagrams entirely
    text = re.sub(
        r'\{\{<\s*mermaid\s*>\}\}.*?\{\{<\s*/\s*mermaid\s*>\}\}',
        '',
        text,
        flags=re.DOTALL
    )

    # 6. Remove remaining Hugo shortcodes (now safe to do)
    text = re.sub(
        r'\{\{[%<].*?[%>]\}\}',
        '',
        text,
        flags=re.DOTALL
    )

    # 7. Remove HTML comments
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

    # 8. Remove empty headings
    text = re.sub(r'(?m)^\s{0,3}#{1,6}\s*$', '', text)

    # 9. Remove excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()

def preview_cleaning(docs_dir, limit=10):
    if not docs_dir.exists():
        print(f"Documentation directory not found: {docs_dir}")
        sys.exit(1)

    files = [
        p for p in docs_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not any(part in SKIP for part in p.relative_to(docs_dir).parts)
    ]

    files.sort()

    print(f"\nFound {len(files)} documentation files.")

    if not files:
        print("No files to preview.")
        return

    print(f"Cleaning preview: {min(limit, len(files))} documents\n")

    for index, path in enumerate(files[:limit], 1):
        original = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        cleaned = clean_markdown(original)

        print("\n" + "=" * 90)
        print(f"[{index}/{min(limit, len(files))}] {path.relative_to(docs_dir)}")
        print("=" * 90)

        print("\n--- CLEANED TEXT ---\n")
        print(cleaned[:3000])

        print("\n--- CHECKS ---")
        print(f"Original: {len(original)} chars")
        print(f"Cleaned:  {len(cleaned)} chars")
        print(f"Removed:  {len(original) - len(cleaned)} chars")
        print(f"Hugo shortcodes remaining: {len(re.findall(r'\{\{[%<]', cleaned))}")
        print(f"Front matter remaining: {bool(re.match(r'^---\s*\n', cleaned))}")

    print("\nPreview completed. ChromaDB was not modified.")

def chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    # Remove only extra spaces within lines, but preserve line breaks (\n)
    # This is critical for preserving Markdown and code structure
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    if not text:
        return

    # Simple character-based chunker respecting word boundaries
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        
        # Try to find a word boundary to avoid splitting words
        if end < len(text):
            # Look for the last space or newline within the chunk
            last_space = text.rfind(' ', start, end)
            last_newline = text.rfind('\n', start, end)
            split_point = max(last_space, last_newline)
            
            if split_point > start + (size // 2):  # If an adequate boundary is found
                end = split_point

        chunk = text[start:end].strip()
        if len(chunk) >= 80:
            yield chunk

        if end >= len(text):
            break
            
        start = end - overlap

def main():
    if not DOCS.exists():
        print(f"Documentation directory not found: {DOCS}")
        sys.exit(1)

    # Check that the local Ollama service and embedding model are available
    # before scanning and preparing the entire documentation corpus.
    ollama_client = ollama.Client(host=OLLAMA_HOST, timeout=300)

    try:
        ollama_client.embed(
            model=MODEL,
            input="Kubernetes documentation embedding test"
        )
    except Exception as error:
        print(f"ERROR: Cannot create embeddings with Ollama model '{MODEL}'.")
        print(f"Ollama host: {OLLAMA_HOST}")
        print(f"Details: {error}")
        print("Check that Ollama is running and the model has been pulled.")
        sys.exit(1)

    files = [
        p for p in DOCS.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not any(part in SKIP for part in p.relative_to(DOCS).parts)
    ]
    files.sort()

    print(f"Documentation: {DOCS}")
    print(f"Markdown files: {len(files)}")
    print(f"Embedding provider: Ollama ({OLLAMA_HOST})")
    print(f"Local embedding model: {MODEL}")
    print(f"Expected query model in Vercel: {QUERY_EMBED_MODEL}")
    print(f"Embedding batch size: {EMBED_BATCH_SIZE}")
    print(f"Chunk size / overlap: {CHUNK_SIZE} / {CHUNK_OVERLAP}")
    print(f"ChromaDB path: {DB_PATH}")
    print(f"Target collection: {COLLECTION}")

    # Prepare the same cleaned chunks as the original indexer.
    prepared = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
            content = clean_markdown(content)
            if not content:
                continue
        except OSError as error:
            print(f"WARNING: Cannot read {path}: {error}")
            continue

        relative_path = path.relative_to(DOCS).as_posix()
        for index, chunk in enumerate(chunks(content)):
            prepared.append((relative_path, index, chunk, hashlib.sha256(chunk.encode("utf-8")).hexdigest()))

    total_chunks = len(prepared)
    print(f"Total chunks: {total_chunks}")

    if total_chunks == 0:
        print("No chunks found. Nothing to index.")
        return

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Never delete the original `kubernetes_docs` collection.
    # By default, reruns upsert into the target collection using stable IDs.
    if RESET_COLLECTION:
        try:
            client.delete_collection(COLLECTION)
            print(f"Deleted target collection for rebuild: {COLLECTION}")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={
            "hnsw:space": "cosine",
            "embedding_provider": "ollama",
            "embedding_model": MODEL,
            "query_embedding_provider": "openrouter",
            "query_embedding_model": QUERY_EMBED_MODEL,
            "query_prefix": "",
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP
        }
    )

    # Prevent accidentally mixing vectors from different embedding models.
    collection_metadata = collection.metadata or {}
    stored_model = collection_metadata.get("embedding_model")
    if stored_model and stored_model != MODEL:
        raise RuntimeError(
            f"Collection '{COLLECTION}' already contains embeddings from "
            f"'{stored_model}', not '{MODEL}'. Use a new collection name or "
            "set RESET_COLLECTION=1 to rebuild this target collection."
        )

    # Read existing IDs and hashes once. The previous version queried Chroma
    # separately for every embedding batch, adding hundreds of database reads.
    existing = collection.get(include=["metadatas"])
    existing_hashes = {
        item_id: metadata.get("content_sha256")
        for item_id, metadata in zip(
            existing.get("ids", []),
            existing.get("metadatas", [])
        )
        if metadata
    }
    print(f"Existing chunks available for resume: {len(existing_hashes)}")

    batch_ids = []
    batch_docs = []
    batch_meta = []

    indexed = 0
    skipped = 0
    started = time.time()
    embedding_dimensions = None

    def save_batch():
        nonlocal indexed, skipped, batch_ids, batch_docs, batch_meta
        nonlocal embedding_dimensions

        if not batch_docs:
            return

        # Skip unchanged chunks using the one-time hash snapshot loaded above.
        pending = [
            (item_id, document, metadata)
            for item_id, document, metadata in zip(batch_ids, batch_docs, batch_meta)
            if existing_hashes.get(item_id) != metadata["content_sha256"]
        ]
        skipped += len(batch_docs) - len(pending)

        if not pending:
            batch_ids = []
            batch_docs = []
            batch_meta = []
            print(f"Skipped {skipped} already indexed unchanged chunks")
            return

        batch_ids = [item[0] for item in pending]
        batch_docs = [item[1] for item in pending]
        batch_meta = [item[2] for item in pending]

        embeddings = ollama_embed(ollama_client, batch_docs)
        current_dimensions = len(embeddings[0])

        if embedding_dimensions is None:
            embedding_dimensions = current_dimensions
            print(f"Embedding dimensions: {embedding_dimensions}")
        elif current_dimensions != embedding_dimensions:
            raise RuntimeError(
                f"Embedding dimension changed: {current_dimensions} "
                f"(expected {embedding_dimensions})"
            )

        # upsert makes a restarted run safe for IDs already written.
        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=embeddings
        )

        for item_id, metadata in zip(batch_ids, batch_meta):
            existing_hashes[item_id] = metadata["content_sha256"]

        # ChromaDB does not allow modifying collection metadata containing
        # the immutable `hnsw:space` distance-function setting. The vector
        # dimension is validated above and is also enforced by ChromaDB on
        # subsequent writes, so do not call collection.modify() here.

        indexed += len(batch_docs)
        elapsed = time.time() - started
        speed = indexed / elapsed if elapsed else 0
        remaining = (total_chunks - indexed) / speed if speed else 0

        print(
            f"Indexed this run {indexed}/{total_chunks} | skipped unchanged: {skipped} | "
            f"collection count: {collection.count()} | "
            f"{speed:.2f} chunks/sec | ETA: {remaining / 60:.1f} min"
        )

        batch_ids = []
        batch_docs = []
        batch_meta = []

    print("\\nStarting local Ollama embedding and ChromaDB ingestion...\\n")

    for relative_path, index, chunk, content_hash in prepared:
        batch_ids.append(f"{relative_path}::{index}")
        batch_docs.append(chunk)
        batch_meta.append({
            "source": relative_path,
            "chunk": index,
            "content_sha256": content_hash
        })

        if len(batch_docs) >= EMBED_BATCH_SIZE:
            save_batch()

    save_batch()

    elapsed = time.time() - started
    print("\\nIngestion completed.")
    print(f"Indexed this run: {indexed}")
    print(f"Skipped unchanged chunks: {skipped}")
    print(f"Collection count: {collection.count()}")
    print(f"Embedding provider: Ollama")
    print(f"Embedding model: {MODEL}")
    print(f"Expected OpenRouter query model: {QUERY_EMBED_MODEL}")
    print(f"Embedding dimensions: {embedding_dimensions}")
    print(f"Time: {elapsed / 60:.1f} minutes")
    print(f"Database: {DB_PATH}")
    print(f"Collection: {COLLECTION}")


if __name__ == "__main__":
    if "--preview" in sys.argv:
        preview_cleaning(DOCS, limit=10)
        sys.exit(0)
    main()
