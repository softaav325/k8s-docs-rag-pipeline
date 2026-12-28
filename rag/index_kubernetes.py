#!/usr/bin/env python3
"""Build the Kubernetes RAG index: Ollama embeddings -> ChromaDB + portable export."""
import os, sys, re, json, time, hashlib, statistics
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import yaml
import chromadb
import ollama

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(os.getenv("DOCS_PATH", ROOT / "datasets/raw/kubernetes_docs/content/en/docs"))
EXAMPLES = Path(os.getenv("EXAMPLES_PATH", DOCS.parent / "examples"))
DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "rag/vector_db"))
EXPORT = Path(os.getenv("EXPORT_PATH", ROOT / "rag/export"))

MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
COLLECTION = os.getenv("CHROMA_COLLECTION", "kubernetes_docs_bgem3")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
HARD_MAX = int(os.getenv("CHUNK_HARD_MAX", "3000"))
MIN_CHUNK = 80
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "5"))
RESET_COLLECTION = os.getenv("RESET_COLLECTION", "0") == "1"
MAX_DOCS = int(os.getenv("MAX_DOCS", "0"))

IS_NOMIC = "nomic" in MODEL.lower()
DOC_PREFIX = "search_document: " if IS_NOMIC else ""
QUERY_PREFIX = "search_query: " if IS_NOMIC else ""

EXTENSIONS = {".md"}
SKIP_DIRS = {".git", "node_modules", "vendor", "public", "static", "testdata", "includes"}

if CHUNK_OVERLAP >= CHUNK_SIZE // 2:
    sys.exit("CHUNK_OVERLAP must be < CHUNK_SIZE/2")

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
SHORTCODE_RE = re.compile(r"\{\{[%<]\s*(?P<name>/?[\w-]+)\s*(?P<attrs>[^}]*?)\s*[%>]\}\}")
CODE_SC = {"codenew", "code_sample", "code"}
FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def attr(attrs, key):
    m = re.search(rf'\b{key}\s*=\s*["\']([^"\']+)["\']', attrs)
    return m.group(1) if m else None


def parse_front_matter(text):
    m = FM_RE.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, text[m.end():]


def expand_code_shortcodes(text, stats):
    def repl(m):
        if m.group("name") not in CODE_SC:
            return m.group(0)
        rel = attr(m.group("attrs"), "file")
        if not rel:
            return m.group(0)
        rel = rel.replace("\\", "/").lstrip("/")
        p = (EXAMPLES / rel).resolve()
        try:
            p.relative_to(EXAMPLES.resolve())
        except ValueError:
            stats["example_path_rejected"] += 1
            return ""
        if not p.is_file():
            stats["example_missing"] += 1
            return ""
        try:
            body = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            stats["example_unreadable"] += 1
            return ""
        if not body:
            return ""
        lang = attr(m.group("attrs"), "language") or p.suffix.lstrip(".") or "text"
        stats["examples_inlined"] += 1
        fence = "`" * 3
        return f"\n{fence}{lang}\n{body}\n{fence}\n"
    return SHORTCODE_RE.sub(repl, text)


def clean_markdown(text, stats):
    text = expand_code_shortcodes(text, stats)

    def glossary_tip(m):
        a = m.group("attrs")
        return attr(a, "text") or (attr(a, "term_id") or "").replace("-", " ")

    text = re.sub(r"\{\{[%<]\s*glossary_tooltip\s+(?P<attrs>[^}]*?)\s*[%>]\}\}", glossary_tip, text)

    def glossary_def(m):
        a = m.group("attrs")
        parts = [p for p in (attr(a, "prepend"), (attr(a, "term_id") or "").replace("-", " ")) if p]
        return " ".join(parts)

    text = re.sub(r"\{\{[%<]\s*glossary_definition\s+(?P<attrs>[^}]*?)\s*[%>]\}\}", glossary_def, text)
    text = re.sub(r"\{\{[%<]\s*link\s+(?P<attrs>[^}]*?)\s*[%>]\}\}",
                  lambda m: attr(m.group("attrs"), "text") or "", text)
    text = re.sub(r"\{\{<\s*mermaid\s*>\}\}.*?\{\{<\s*/\s*mermaid\s*>\}\}", "", text, flags=re.DOTALL)
    text = SHORTCODE_RE.sub("", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(
        r"(?im)^\s{0,3}#{1,6}\s*(?:what['\u2019]s next|\{\{[%<]\s*heading\s+\"whatsnext\")\s*$.*?(?=^\s{0,3}#{1,6}\s|\Z)",
        "", text, flags=re.DOTALL)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*$", "", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)   
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_blocks(text):
    blocks, buf, fence = [], [], None
    for line in text.split("\n"):
        m = FENCE_RE.match(line)
        if fence is None and m:
            if buf:
                blocks.append("\n".join(buf)); buf = []
            fence = (m.group(1)[0], len(m.group(1))); buf = [line]; continue
        if fence is not None:
            buf.append(line)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1] and not m.group(2).strip():
                blocks.append("\n".join(buf)); buf = []; fence = None
            continue
        if not line.strip():
            if buf:
                blocks.append("\n".join(buf)); buf = []
            continue
        if HEADING_RE.match(line):
            if buf:
                blocks.append("\n".join(buf)); buf = []
            blocks.append(line); continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))
    return [b for b in blocks if b.strip()]


def split_plain(block, size):
    out, cur, n = [], [], 0
    for sent in re.split(r"(?<=[.!?])\s+", block):
        if n + len(sent) > size and cur:
            out.append(" ".join(cur)); cur, n = [], 0
        while len(sent) > size:
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            out.append(sent[:cut]); sent = sent[cut:].lstrip()
        cur.append(sent); n += len(sent) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def split_code(block, hard_max):
    lines = block.split("\n")
    m = FENCE_RE.match(lines[0])
    if not m:
        return split_plain(block, hard_max)
    opening, closing = lines[0], m.group(1)
    parts, cur, n = [], [], len(opening) + len(closing) + 2
    for ln in lines[1:-1]:
        if n + len(ln) > hard_max and cur:
            parts.append("\n".join([opening, *cur, closing])); cur, n = [], len(opening) + len(closing) + 2
        cur.append(ln); n += len(ln) + 1
    if cur:
        parts.append("\n".join([opening, *cur, closing]))
    return parts


def chunk_document(text, title):
    stack, out, cur, cur_len = {}, [], [], 0

    def breadcrumb():
        return " > ".join([title] + [stack[k] for k in sorted(stack)
                                     if stack[k].lower() != title.lower()])

    def flush():
        nonlocal cur, cur_len
        if not cur:
            return
        crumb = cur[0][1]
        body = "\n\n".join(b for b, _ in cur).strip()
        if len(body) >= MIN_CHUNK:
            out.append((f"{crumb}\n\n{body}", crumb))
        carry, n = [], 0
        for item in reversed(cur):
            if n + len(item[0]) > CHUNK_OVERLAP:
                break
            carry.insert(0, item); n += len(item[0])
        cur, cur_len = carry, n

    for block in split_blocks(text):
        h = HEADING_RE.match(block)
        if h:
            lvl = len(h.group(1))
            if cur and cur_len >= CHUNK_SIZE * 0.4:
                flush()
            stack[lvl] = h.group(2).strip()
            for k in [k for k in stack if k > lvl]:
                del stack[k]
        if FENCE_RE.match(block) and len(block) > HARD_MAX:
            pieces = split_code(block, HARD_MAX)
        elif len(block) > CHUNK_SIZE:
            pieces = split_plain(block, CHUNK_SIZE)
        else:
            pieces = [block]
        for piece in pieces:
            if cur and cur_len + len(piece) > CHUNK_SIZE:
                flush()
            cur.append((piece, breadcrumb())); cur_len += len(piece) + 2
    flush()

    seen, uniq = set(), []
    for body, sec in out:
        k = body.strip()
        if k not in seen:
            seen.add(k); uniq.append((body, sec))
    return uniq


def doc_url(rel):
    p = rel[:-3] if rel.endswith(".md") else rel
    for suffix in ("/_index", "/index"):
        if p.endswith(suffix):
            p = p[: -len(suffix)]
    return "https://kubernetes.io/docs/" + (p.strip("/") + "/" if p else "")


def ollama_embed(client, texts):
    payload = [DOC_PREFIX + t for t in texts]
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            res = client.embed(model=MODEL, input=payload, truncate=True, keep_alive="30m")
            vecs = res.get("embeddings") if isinstance(res, dict) else getattr(res, "embeddings", None)
            if not isinstance(vecs, list) or len(vecs) != len(texts):
                raise RuntimeError(
                    f"expected {len(texts)} embeddings, got {len(vecs) if isinstance(vecs, list) else 'invalid'}")
            dims = {len(v) for v in vecs}
            if len(dims) != 1 or 0 in dims:
                raise RuntimeError(f"bad embedding dimensions: {dims}")
            return [list(map(float, v)) for v in vecs]
        except Exception as e:
            msg = str(e).lower()
            if "not found" in msg or "no such model" in msg:
                raise RuntimeError(f"Model '{MODEL}' is not pulled: {e}") from e
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Ollama failed after {MAX_RETRIES} attempts: {e}") from e
            delay = 2 ** attempt
            print(f"  retry {attempt}/{MAX_RETRIES} in {delay}s: {e}", flush=True)
            time.sleep(delay)


def quality_check(chunks):
    fence = "`" * 3
    issues = {"unbalanced_fences": 0, "leftover_shortcodes": 0,
              "invalid_yaml_blocks": 0, "yaml_blocks": 0}
    for body, _ in chunks:
        if body.count(fence) % 2:
            issues["unbalanced_fences"] += 1
        issues["leftover_shortcodes"] += len(re.findall(r"\{\{[%<]", body))
        for m in re.finditer(re.escape(fence) + r"ya?ml\n(.*?)\n" + re.escape(fence), body, re.DOTALL):
            issues["yaml_blocks"] += 1
            try:
                list(yaml.safe_load_all(m.group(1)))
            except yaml.YAMLError:
                issues["invalid_yaml_blocks"] += 1
    return issues


def export_collection(collection, manifest_extra):
    EXPORT.mkdir(parents=True, exist_ok=True)
    ids, docs, metas, vecs = [], [], [], []
    offset, page = 0, 500
    while True:
        batch = collection.get(limit=page, offset=offset,
                               include=["documents", "metadatas", "embeddings"])
        got = batch.get("ids", [])
        if not got:
            break
        ids.extend(got)
        docs.extend(batch["documents"])
        metas.extend(batch["metadatas"])
        vecs.extend(batch["embeddings"])
        offset += len(got)
    if not ids:
        raise RuntimeError("Collection is empty; refusing to export.")

    mat = np.asarray(vecs, dtype=np.float32)
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    np.save(EXPORT / "vectors.f16.npy", mat.astype(np.float16))

    with (EXPORT / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for i, d, m in zip(ids, docs, metas):
            fh.write(json.dumps({"id": i, "text": d, **m}, ensure_ascii=False) + "\n")

    manifest = {
        "count": len(ids), "dim": int(mat.shape[1]), "metric": "cosine",
        "normalized": True, "dtype": "float16",
        "embedding_model": MODEL, "embedding_provider": "ollama",
        "cloud_twin": os.getenv("CLOUD_TWIN", "@cf/baai/bge-m3"),
        "doc_prefix": DOC_PREFIX, "query_prefix": QUERY_PREFIX,
        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **manifest_extra,
    }
    manifest["sha256"] = {
        name: hashlib.sha256((EXPORT / name).read_bytes()).hexdigest()
        for name in ("vectors.f16.npy", "chunks.jsonl")
    }
    (EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size_mb = sum(f.stat().st_size for f in EXPORT.iterdir()) / 1e6
    print(f"Export: {len(ids)} vectors, dim {mat.shape[1]}, {size_mb:.1f} MB -> {EXPORT}")
    return manifest


def collect_files():
    files = [p for p in DOCS.rglob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONS
             and not any(part in SKIP_DIRS for part in p.relative_to(DOCS).parts[:-1])]
    files.sort()
    return files[:MAX_DOCS] if MAX_DOCS else files


def main():
    if not DOCS.exists():
        sys.exit(f"Documentation directory not found: {DOCS}")
    client = ollama.Client(host=OLLAMA_HOST, timeout=600)
    try:
        probe = ollama_embed(client, ["Kubernetes probe"])
    except Exception as e:
        sys.exit(f"Ollama probe failed ({OLLAMA_HOST}, model {MODEL}): {e}")
    dim = len(probe[0])

    files = collect_files()
    print(f"Docs: {DOCS}\nFiles: {len(files)}\nModel: {MODEL} (dim {dim})\n"
          f"Chunk: {CHUNK_SIZE}/{CHUNK_OVERLAP} hard_max={HARD_MAX}\nCollection: {COLLECTION}", flush=True)

    stats = dict.fromkeys(("examples_inlined", "example_missing",
                           "example_unreadable", "example_path_rejected"), 0)
    prepared, all_chunks = [], []
    for path in files:
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as e:
            print(f"WARNING: cannot read {path}: {e}")
            continue
        meta, body = parse_front_matter(raw)
        if meta.get("draft") is True:
            continue
        body = clean_markdown(body, stats)
        if not body:
            continue
        rel = path.relative_to(DOCS).as_posix()
        title = str(meta.get("title") or rel)
        for idx, (chunk, section) in enumerate(chunk_document(body, title)):
            all_chunks.append((chunk, section))
            prepared.append({
                "id": f"{rel}::{idx}",
                "text": chunk,
                "meta": {"source": rel, "url": doc_url(rel), "title": title, "section": section,
                         "chunk": idx,
                         "content_sha256": hashlib.sha256(chunk.encode()).hexdigest()},
            })

    total = len(prepared)
    if total == 0:
        sys.exit("No chunks produced - aborting (bad clone or wrong DOCS_PATH).")
    issues = quality_check(all_chunks)
    lengths = [len(c) for c, _ in all_chunks]
    print(f"Chunks: {total} | median {int(statistics.median(lengths))} | "
          f"p95 {int(np.percentile(lengths, 95))} | max {max(lengths)}")
    print(f"Shortcodes inlined: {stats['examples_inlined']} | missing examples: {stats['example_missing']}")
    print(f"Quality: {issues}", flush=True)

    chroma = chromadb.PersistentClient(path=str(DB_PATH))
    if RESET_COLLECTION:
        try:
            chroma.delete_collection(COLLECTION)
            print(f"Deleted collection {COLLECTION}")
        except Exception:
            pass
    meta = {"hnsw:space": "cosine", "embedding_provider": "ollama", "embedding_model": MODEL,
            "embedding_dim": dim, "query_prefix": QUERY_PREFIX, "doc_prefix": DOC_PREFIX,
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP}
    try:
        collection = chroma.get_collection(COLLECTION)
    except Exception:
        collection = chroma.create_collection(COLLECTION, metadata=meta)

    stored = (collection.metadata or {}).get("embedding_model")
    if stored and stored != MODEL:
        sys.exit(f"Collection '{COLLECTION}' holds vectors from '{stored}', not '{MODEL}'. "
                 "Use a new collection or RESET_COLLECTION=1.")

    existing = collection.get(include=["metadatas"])
    existing_hashes = {i: (m or {}).get("content_sha256")
                       for i, m in zip(existing.get("ids", []), existing.get("metadatas", []))}
    print(f"Resumable chunks already in DB: {len(existing_hashes)}", flush=True)

    expected = {p["id"] for p in prepared}
    stale = sorted(set(existing_hashes) - expected)
    if stale and len(expected) < 0.5 * max(len(existing_hashes), 1):
        sys.exit(f"Refusing to delete {len(stale)} chunks: corpus shrank >50%. Check the clone.")
    for i in range(0, len(stale), 500):
        collection.delete(ids=stale[i:i + 500])
    print(f"Deleted stale chunks: {len(stale)}")

    indexed = skipped = 0
    started = time.time()
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = prepared[start:start + EMBED_BATCH_SIZE]
        pending = [p for p in batch if existing_hashes.get(p["id"]) != p["meta"]["content_sha256"]]
        skipped += len(batch) - len(pending)
        if not pending:
            continue
        vecs = ollama_embed(client, [p["text"] for p in pending])
        collection.upsert(ids=[p["id"] for p in pending],
                          documents=[p["text"] for p in pending],
                          metadatas=[p["meta"] for p in pending],
                          embeddings=vecs)
        for p in pending:
            existing_hashes[p["id"]] = p["meta"]["content_sha256"]
        indexed += len(pending)
        el = time.time() - started
        rate = indexed / el if el else 0
        left = (total - start - len(batch)) / rate if rate else 0
        print(f"{start + len(batch)}/{total} | new {indexed} | reuse {skipped} | "
              f"{rate:.1f} ch/s | ETA {left / 60:.1f} min", flush=True)

    manifest = export_collection(collection, {
        "kubernetes_website_commit": os.getenv("K8S_WEBSITE_COMMIT", "unknown"),
        "files": len(files), "chunks_indexed_this_run": indexed, "chunks_reused": skipped,
        "chunks_deleted_stale": len(stale), "quality": issues, "shortcode_stats": stats,
    })
    (EXPORT / "quality-report.json").write_text(json.dumps(
        {"total_chunks": total, "collection_count": collection.count(),
         "elapsed_min": round((time.time() - started) / 60, 2),
         "quality": issues, "stats": stats, "manifest": manifest}, indent=2), encoding="utf-8")

    if issues["unbalanced_fences"] or issues["leftover_shortcodes"]:
        sys.exit("Quality gate failed: broken code fences or leftover Hugo shortcodes.")
    if issues["yaml_blocks"] and issues["invalid_yaml_blocks"] / issues["yaml_blocks"] > 0.05:
        sys.exit("Quality gate failed: >5% of YAML blocks do not parse.")
    print(f"Done in {(time.time() - started) / 60:.1f} min. Collection count: {collection.count()}")


def preview(limit=5):
    stats = dict.fromkeys(("examples_inlined", "example_missing",
                           "example_unreadable", "example_path_rejected"), 0)
    for path in collect_files()[:limit]:
        meta, body = parse_front_matter(path.read_text(encoding="utf-8", errors="ignore"))
        body = clean_markdown(body, stats)
        cs = chunk_document(body, str(meta.get("title") or path.name))
        print("=" * 90)
        print(path.relative_to(DOCS), "| title:", meta.get("title"), "| chunks:", len(cs))
        print(quality_check(cs))
        if cs:
            print(cs[0][0][:1200])


if __name__ == "__main__":
    preview() if "--preview" in sys.argv else main()