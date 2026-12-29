#!/usr/bin/env python3
"""
Kubernetes RAG indexer.

Markdown/MDX -> front matter -> shortcode expansion -> prose-only cleaning ->
fence-aware chunking -> QUALITY GATE -> Ollama embeddings -> ChromaDB ->
portable export (vectors.f16.npy + chunks.jsonl + manifest.json).

Modes:
  python rag/index_kubernetes.py       full build
  python rag/index_kubernetes.py --dry-run  chunk + quality only (no Ollama, no Chroma)
  python rag/index_kubernetes.py --preview  print cleaned samples
  python rag/index_kubernetes.py --merge    merge rag/part_* into rag/export

Sharding (GitHub Actions matrix):
  SHARD_INDEX=0..N-1 SHARD_TOTAL=N -> writes rag/vector_db_<i> and rag/part_<i>
"""
import os
import sys
import re
import json
import time
import hashlib
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

SHARD_INDEX = int(os.getenv("SHARD_INDEX", "0"))
SHARD_TOTAL = int(os.getenv("SHARD_TOTAL", "1"))
if not 0 <= SHARD_INDEX < SHARD_TOTAL:
    sys.exit("SHARD_INDEX must be in [0, SHARD_TOTAL)")
_SUFFIX = f"_{SHARD_INDEX}" if SHARD_TOTAL > 1 else ""

DOCS = Path(os.getenv("DOCS_PATH", ROOT / "datasets/raw/kubernetes_docs/content/en/docs"))
EXAMPLES = Path(os.getenv("EXAMPLES_PATH", DOCS.parent / "examples"))
DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / f"rag/vector_db{_SUFFIX}"))
EXPORT = Path(os.getenv("EXPORT_PATH",
                        ROOT / (f"rag/part_{SHARD_INDEX}" if SHARD_TOTAL > 1 else "rag/export")))
MERGE_OUT = Path(os.getenv("MERGE_OUT", ROOT / "rag/export"))

MODEL = os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b")
COLLECTION = os.getenv("CHROMA_COLLECTION", "kubernetes_docs_qwen3_06b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
HARD_MAX = int(os.getenv("CHUNK_HARD_MAX", "3000"))
MIN_CHUNK = int(os.getenv("MIN_CHUNK", "80"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
EMBED_WORKERS = int(os.getenv("EMBED_WORKERS", "1"))
MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "5"))
RESET_COLLECTION = os.getenv("RESET_COLLECTION", "0") == "1"
MAX_DOCS = int(os.getenv("MAX_DOCS", "0"))          # per shard, 0 = no limit
MAX_YAML_ERROR_RATE = float(os.getenv("MAX_YAML_ERROR_RATE", "0.05"))
STRICT_QUALITY = os.getenv("STRICT_QUALITY", "1") == "1"

# Qwen3 Embedding: documents are embedded without an instruction.
# Queries should use the same task instruction in both Ollama and Vercel AI Gateway.
IS_NOMIC = "nomic" in MODEL.lower()
IS_QWEN3 = "qwen3-embedding" in MODEL.lower()
QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a Kubernetes documentation search query, "
    "retrieve relevant passages that answer the query.\nQuery: "
)
DOC_PREFIX = "search_document: " if IS_NOMIC else ""
if IS_NOMIC:
    QUERY_PREFIX = "search_query: "
elif IS_QWEN3:
    QUERY_PREFIX = QWEN3_QUERY_INSTRUCTION
else:
    QUERY_PREFIX = ""

EXPECTED_DIM = int(os.getenv("EXPECTED_EMBEDDING_DIM", "1024")) if IS_QWEN3 else 0

EXTENSIONS = {".md", ".mdx"}
SKIP_DIRS = {".git", "node_modules", "vendor", "public", "static", "testdata", "includes"}

if CHUNK_SIZE < 200:
    sys.exit("CHUNK_SIZE must be >= 200")
if CHUNK_OVERLAP >= CHUNK_SIZE // 2:
    sys.exit("CHUNK_OVERLAP must be < CHUNK_SIZE/2")
if HARD_MAX < CHUNK_SIZE:
    sys.exit("CHUNK_HARD_MAX must be >= CHUNK_SIZE")
if EMBED_BATCH_SIZE < 1 or EMBED_WORKERS < 1 or MIN_CHUNK < 1:
    sys.exit("EMBED_BATCH_SIZE, EMBED_WORKERS and MIN_CHUNK must be >= 1")

HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
# Any indentation: Kubernetes docs indent fenced code inside numbered steps.
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})[ \t]*(.*)$")
SHORTCODE_RE = re.compile(
    r"\{\{[%<]\s*(?P<name>/\s*[\w-]+|[\w-]+)"
    r"(?P<attrs>(?:[^}\"']|\"[^\"]*\"|'[^']*'){0,400})"
    r"[%>]\}\}",
    re.DOTALL,
)
CODE_SC = {"codenew", "code_sample", "code"}
FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
FENCE = "`" * 3
INLINE_CODE_RE = re.compile(r"`{1,2}[^`\n]+`{1,2}")


# --------------------------------------------------------------------------- #
# Markdown: split into code and prose
# --------------------------------------------------------------------------- #
def attr(attrs, key):
    """Read a named Hugo shortcode attribute regardless of its position."""
    m = re.search(rf'\b{key}\s*=\s*["\']([^"\']+)["\']', attrs)
    return m.group(1) if m else None


def opens(m):
    """A backtick run whose info string contains a backtick is inline code, not a fence."""
    return not (m.group(2)[0] == "`" and "`" in m.group(3))


def closes_fence(match, opening):
    """Return True only for a plausible closing fence for the active opening fence.

    opening is (marker_char, marker_length, indentation_width). The indentation
    allowance supports fences nested in Markdown list/container content while
    preventing a more deeply-indented code line from prematurely closing a fence.
    """
    return bool(
        match
        and match.group(2)[0] == opening[0]
        and len(match.group(2)) >= opening[1]
        and len(match.group(1).expandtabs(4)) <= opening[2] + 3
        and not match.group(3).strip()
    )


def segment(text):
    """Return [(kind, text)] with kind in {code, prose}. Code is never regex-cleaned."""
    segs, buf, fence = [], [], None
    for line in text.split("\n"):
        m = FENCE_RE.match(line)
        if fence is None:
            if m and opens(m):
                if buf:
                    segs.append(("prose", "\n".join(buf)))
                    buf = []
                fence = (m.group(2)[0], len(m.group(2)), len(m.group(1).expandtabs(4)))
                buf = [line]
                continue
            buf.append(line)
            continue
        buf.append(line)
        if closes_fence(m, fence):
            segs.append(("code", "\n".join(buf)))
            buf = []
            fence = None
    if buf:
        segs.append(("code" if fence else "prose", "\n".join(buf)))
    return [(k, t) for k, t in segs if t.strip()]


def _detect_version():
    """Read the docs version from hugo.toml so version shortcodes keep their meaning."""
    p = ROOT / "datasets/raw/kubernetes_docs/hugo.toml"
    try:
        m = re.search(r'^\s*version\s*=\s*["\']([^"\']+)["\']',
                      p.read_text(encoding="utf-8"), re.M)
        return m.group(1) if m else "latest"
    except OSError:
        return "latest"


K8S_VERSION = os.getenv("K8S_VERSION") or _detect_version()


def parse_front_matter(text):
    """Strip YAML front matter and return it as metadata."""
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
    """Inline codenew / code_sample files. Attribute order does not matter."""
    def repl(m):
        if m.group("name").lstrip("/").strip() not in CODE_SC:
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
        return "\n" + FENCE + lang + "\n" + body + "\n" + FENCE + "\n"

    return SHORTCODE_RE.sub(repl, text)


def _clean_prose(t):
    # Remove "What's next" BEFORE the generic shortcode strip. Needs i + m + s flags.
    t = re.sub(
        r"(?ims)^\s{0,3}#{1,6}\s*(?:what['\u2019]s next|"
        r"\{\{[%<]\s*heading\s+[\"']whatsnext[\"']\s*[%>]\}\})\s*$.*?(?=^\s{0,3}#{1,6}\s|\Z)",
        "", t)
    t = re.sub(r"\{\{<\s*mermaid\s*>\}\}.*?\{\{<\s*/\s*mermaid\s*>\}\}", "", t, flags=re.DOTALL)
    t = re.sub(
        r"\{\{[%<]\s*glossary_tooltip\s+(?P<attrs>[^}]*?)\s*[%>]\}\}",
        lambda m: attr(m.group("attrs"), "text")
        or (attr(m.group("attrs"), "term_id") or "").replace("-", " "), t)

    def gdef(m):
        a = m.group("attrs")
        return " ".join(p for p in (attr(a, "prepend"),
                                    (attr(a, "term_id") or "").replace("-", " ")) if p)

    t = re.sub(r"\{\{[%<]\s*glossary_definition\s+(?P<attrs>[^}]*?)\s*[%>]\}\}", gdef, t)
    t = re.sub(r"\{\{[%<]\s*link\s+(?P<attrs>[^}]*?)\s*[%>]\}\}",
               lambda m: attr(m.group("attrs"), "text") or "", t)
    # Version shortcodes carry meaning: substitute, do not delete.
    t = re.sub(r"\{\{[%<]\s*(?:param\s+[\"']?(?:version|latest)[\"']?|latest-version)\s*[%>]\}\}",
               K8S_VERSION, t)
    t = re.sub(r"\{\{[%<]\s*latest-semver\s*[%>]\}\}", K8S_VERSION.lstrip("v"), t)
    t = SHORTCODE_RE.sub("", t)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.DOTALL)
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*$", "", t)
    t = re.sub(r"[ \t]+$", "", t, flags=re.MULTILINE)   # trailing whitespace only
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def clean_markdown(text, stats):
    """Expand code shortcodes in prose, then clean prose only. Code stays byte-exact."""
    text = "\n\n".join(expand_code_shortcodes(t, stats) if k == "prose" else t
                       for k, t in segment(text))
    return "\n\n".join(_clean_prose(t) if k == "prose" else t
                       for k, t in segment(text)).strip()


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def split_blocks(text):
    """Atomic blocks: whole fenced regions at any indent, headings, paragraphs."""
    blocks, buf, fence = [], [], None
    for line in text.split("\n"):
        m = FENCE_RE.match(line)
        if fence is None:
            if m and opens(m):
                if buf:
                    blocks.append("\n".join(buf))
                    buf = []
                fence = (m.group(2)[0], len(m.group(2)), len(m.group(1).expandtabs(4)))
                buf = [line]
                continue
            if not line.strip():
                if buf:
                    blocks.append("\n".join(buf))
                    buf = []
                continue
            if HEADING_RE.match(line):
                if buf:
                    blocks.append("\n".join(buf))
                    buf = []
                blocks.append(line)
                continue
            buf.append(line)
            continue
        buf.append(line)
        if closes_fence(m, fence):
            blocks.append("\n".join(buf))
            buf = []
            fence = None
    if buf:
        blocks.append("\n".join(buf))
    return [b for b in blocks if b.strip()]


def split_plain(block, size):
    """Split prose on sentence boundaries, then on word boundaries."""
    out, cur, n = [], [], 0
    for sent in re.split(r"(?<=[.!?])\s+", block):
        if n + len(sent) > size and cur:
            out.append(" ".join(cur))
            cur, n = [], 0
        while len(sent) > size:
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            out.append(sent[:cut])
            sent = sent[cut:].lstrip()
        cur.append(sent)
        n += len(sent) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def split_code(block, hard_max):
    """Split an oversized fenced block by lines, re-opening the fence in every piece."""
    lines = block.split("\n")
    m = FENCE_RE.match(lines[0])
    if not m:
        return split_plain(block, hard_max)
    opening = lines[0]
    closing = m.group(1) + m.group(2)          # preserve the original indentation
    parts, cur, n = [], [], len(opening) + len(closing) + 2
    for ln in lines[1:-1]:
        if n + len(ln) > hard_max and cur:
            parts.append("\n".join([opening, *cur, closing]))
            cur, n = [], len(opening) + len(closing) + 2
        cur.append(ln)
        n += len(ln) + 1
    if cur:
        parts.append("\n".join([opening, *cur, closing]))
    return parts


def chunk_document(text, title):
    """Pack blocks into chunks, preserving fenced code blocks and breadcrumbs."""
    stack, out, cur, cur_len = {}, [], [], 0

    def breadcrumb():
        return " > ".join(
            [title] + [
                stack[k]
                for k in sorted(stack)
                if stack[k].lower() != title.lower()
            ]
        )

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
            carry.insert(0, item)
            n += len(item[0]) + 2

        cur = carry
        cur_len = n

    for block in split_blocks(text):
        h = HEADING_RE.match(block)
        if h:
            lvl = len(h.group(1))
            if cur and cur_len >= CHUNK_SIZE * 0.4:
                flush()
            stack[lvl] = h.group(2).strip()
            for k in [k for k in stack if k > lvl]:
                del stack[k]
        m = FENCE_RE.match(block)

        if m and opens(m):
            # Keep normal fenced code blocks intact.
            # Oversized blocks must be split with fences reopened.
            if len(block) > HARD_MAX:
                pieces = split_code(block, HARD_MAX)
            else:
                pieces = [block]

        elif len(block) > CHUNK_SIZE:
            pieces = split_plain(block, CHUNK_SIZE)
        else:
            pieces = [block]
        for piece in pieces:
            if cur and cur_len + len(piece) > CHUNK_SIZE:
                flush()
            cur.append((piece, breadcrumb()))
            cur_len += len(piece) + 2

    flush()

    # Remove duplicate chunks.
    seen, uniq = set(), []

    for body, sec in out:
        key = body.strip()

        if key not in seen:
            seen.add(key)
            uniq.append((body, sec))

    return uniq


def doc_url(rel):
    """Map a docs-relative markdown path to its public kubernetes.io URL."""
    p = (rel[:-3] if rel.endswith(".md") else rel).strip("/")
    for name in ("_index", "index"):
        if p == name:
            p = ""
        elif p.endswith("/" + name):
            p = p[: -(len(name) + 1)]
    return "https://kubernetes.io/docs/" + (p + "/" if p else "")


# --------------------------------------------------------------------------- #
# Quality gate
# --------------------------------------------------------------------------- #
def scan_fences(body):
    """Return (has_unclosed_fence, [yaml blocks with the fence indentation removed])."""
    opened, cur, yamls = None, None, []
    for line in body.split("\n"):
        m = FENCE_RE.match(line)
        if opened is None:
            if m and opens(m):
                opened = (m.group(2)[0], len(m.group(2)),
                           len(m.group(1).expandtabs(4)),
                           m.group(3).strip().lower())
                cur = []
            continue
        if closes_fence(m, opened):
            if opened[3] in ("yaml", "yml"):
                yamls.append("\n".join(cur))
            opened, cur = None, None
        else:
            # CommonMark removes at most the opening fence's indentation from
            # each content line. Do NOT strip the line's full indentation:
            # that destroys YAML nesting (spec/containers/items, etc.).
            fence_indent = opened[2]
            expanded = line.expandtabs(4)
            leading = len(expanded) - len(expanded.lstrip(" "))
            remove = min(fence_indent, leading)
            cur.append(expanded[remove:])
    return opened is not None, yamls


def _shortcode_count_in_prose(document):
    """Count actual leftover shortcodes, excluding literal Hugo examples and code."""
    count = 0
    for kind, part in segment(document):
        if kind != "prose":
            continue
        # Hugo's documented escaped form: {{</* shortcode */>}} / {{%/* ... */%}}.
        part = re.sub(r"\{\{\s*[%<]\s*/?\*.*?\*/\s*[%>]\s*\}\}", "", part, flags=re.DOTALL)
        part = INLINE_CODE_RE.sub("", part)
        # Indented Markdown code blocks are examples too, not live shortcodes.
        part = re.sub(r"(?m)^(?: {4,}|\t).*?(?:\n|$)", "", part)
        count += len(re.findall(r"\{\{[%<]", part))
    return count


def quality_check(chunks, offenders=None, source=None, sources=None, sections=None,
                  documents=None):
    """Validate complete source documents; chunk-only fallback is for legacy callers.

    Fence balance and YAML syntax are document-level properties. Checking each
    retrieval chunk independently creates false positives when a fence spans a
    chunk boundary. `documents` is an iterable of (source_path, cleaned_markdown).
    """
    issues = {"unbalanced_fences": 0, "leftover_shortcodes": 0,
              "invalid_yaml_blocks": 0, "yaml_blocks": 0,
              "yaml_placeholder_blocks": 0, "documents_checked": 0}

    if documents is not None:
        for doc_source, body in documents:
            issues["documents_checked"] += 1
            bad, yamls = scan_fences(body)
            left = _shortcode_count_in_prose(body)
            broken = 0
            yaml_errors = []
            for yaml_body in yamls:
                issues["yaml_blocks"] += 1
                # Kubernetes docs often use a standalone YAML ellipsis to mean
                # "fields omitted". It is documentation notation, not a complete
                # manifest; report it separately instead of calling it invalid.
                if re.search(r"(?m)^\s*\.\.\.\s*$", yaml_body):
                    issues["yaml_placeholder_blocks"] += 1
                    continue
                try:
                    list(yaml.safe_load_all(yaml_body))
                except yaml.YAMLError as exc:
                    broken += 1
                    yaml_errors.append(str(exc))
            issues["unbalanced_fences"] += int(bad)
            issues["leftover_shortcodes"] += left
            issues["invalid_yaml_blocks"] += broken
            if offenders is not None and (bad or left or broken) and len(offenders) < 500:
                offenders.append({
                    "source": doc_source, "scope": "document", "chunk": None,
                    "unbalanced": bad, "leftover": left,
                    "broken_yaml": broken, "yaml_errors": yaml_errors[:5],
                    "excerpt": body[:1600], "full_text": body if bad else None,
                })
        return issues

    # Legacy fallback: do not use for the main build or merged shard exports.
    for i, (body, section) in enumerate(chunks):
        bad, yamls = scan_fences(body)
        left = _shortcode_count_in_prose(body)
        broken = 0
        yaml_errors = []
        for yaml_body in yamls:
            issues["yaml_blocks"] += 1
            if re.search(r"(?m)^\s*\.\.\.\s*$", yaml_body):
                issues["yaml_placeholder_blocks"] += 1
                continue
            try:
                list(yaml.safe_load_all(yaml_body))
            except yaml.YAMLError as exc:
                broken += 1
                yaml_errors.append(str(exc))
        issues["unbalanced_fences"] += int(bad)
        issues["leftover_shortcodes"] += left
        issues["invalid_yaml_blocks"] += broken
        if offenders is not None and (bad or left or broken) and len(offenders) < 500:
            offenders.append({"source": sources[i] if sources and i < len(sources) else source,
                              "section": sections[i] if sections and i < len(sections) else section,
                              "chunk": i, "unbalanced": bad, "leftover": left,
                              "broken_yaml": broken, "yaml_errors": yaml_errors[:5],
                              "excerpt": body[:1600], "full_text": body if bad else None})
    return issues


def gate(issues, where):
    if not STRICT_QUALITY:
        print(f"WARNING: quality gate disabled (STRICT_QUALITY=0), {where}: {issues}", flush=True)
        return
    if issues["unbalanced_fences"] or issues["leftover_shortcodes"]:
        sys.exit(f"Quality gate failed {where}: "
                 f"{issues['unbalanced_fences']} unclosed fences, "
                 f"{issues['leftover_shortcodes']} leftover shortcodes. "
                 "See quality-offenders.json")
    checked_yaml = issues["yaml_blocks"] - issues.get("yaml_placeholder_blocks", 0)
    if (checked_yaml
            and issues["invalid_yaml_blocks"] / checked_yaml > MAX_YAML_ERROR_RATE):
        sys.exit(f"Quality gate failed {where}: "
                 f"{issues['invalid_yaml_blocks']}/{checked_yaml} invalid YAML "
                 f"(> {MAX_YAML_ERROR_RATE:.0%}). See quality-offenders.json")


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
def _embed_call(client, payload):
    """Tolerate older ollama-python builds without truncate/keep_alive or embed()."""
    if hasattr(client, "embed"):
        try:
            return client.embed(model=MODEL, input=payload, truncate=True, keep_alive="30m")
        except TypeError:
            return client.embed(model=MODEL, input=payload)
    out = []
    for t in payload:
        r = client.embeddings(model=MODEL, prompt=t)
        out.append(r["embedding"] if isinstance(r, dict) else r.embedding)
    return {"embeddings": out}


def ollama_embed(client, texts):
    """Embed a batch with retries; preserve input order and validate dimensions."""
    payload = [DOC_PREFIX + t for t in texts]
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            res = _embed_call(client, payload)
            vecs = res.get("embeddings") if isinstance(res, dict) else getattr(res, "embeddings", None)
            if not isinstance(vecs, list) or len(vecs) != len(texts):
                got = len(vecs) if isinstance(vecs, list) else "invalid"
                raise RuntimeError(f"expected {len(texts)} embeddings, got {got}")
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


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def write_manifest(path, ids, mat, extra):
    manifest = {
        "count": len(ids), "dim": int(mat.shape[1]), "metric": "cosine",
        "normalized": True, "dtype": "float16",
        "embedding_model": MODEL, "embedding_provider": "ollama",
        "query_embedding_provider": "vercel_ai_gateway",
        "doc_prefix": DOC_PREFIX, "query_prefix": QUERY_PREFIX,
        "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "chunk_hard_max": HARD_MAX,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra,
    }
    manifest["sha256"] = {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in ("vectors.f16.npy", "chunks.jsonl")
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_collection(collection, extra):
    """Read the WHOLE collection, not only this run's chunks, so resume stays complete."""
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

    manifest = write_manifest(EXPORT, ids, mat, extra)
    size_mb = sum(f.stat().st_size for f in EXPORT.iterdir()) / 1e6
    print(f"Export: {len(ids)} vectors, dim {mat.shape[1]}, {size_mb:.1f} MB -> {EXPORT}")
    return manifest


def merge_parts():
    """Concatenate shard exports into one portable index and re-run the quality gate."""
    parts = sorted(p for p in ROOT.glob(os.getenv("MERGE_GLOB", "rag/part_*"))
                   if (p / "manifest.json").is_file())
    if not parts:
        sys.exit("No parts found (rag/part_*). Nothing to merge.")
    manifests = [json.loads((p / "manifest.json").read_text(encoding="utf-8")) for p in parts]
    for key in ("embedding_model", "dim", "doc_prefix", "query_prefix",
                "chunk_size", "chunk_overlap"):
        vals = {m[key] for m in manifests}
        if len(vals) != 1:
            sys.exit(f"Part mismatch on '{key}': {vals}. Rebuild all shards identically.")

    MERGE_OUT.mkdir(parents=True, exist_ok=True)
    mats, rows, seen = [], [], set()
    for p in parts:
        mats.append(np.load(p / "vectors.f16.npy").astype(np.float32))
        for line in (p / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            rows.append(row)
    mat = np.concatenate(mats, axis=0)
    if mat.shape[0] != len(rows):
        sys.exit(f"Merge alignment error: {mat.shape[0]} vectors vs {len(rows)} chunks.")
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    np.save(MERGE_OUT / "vectors.f16.npy", mat.astype(np.float16))
    with (MERGE_OUT / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # The shards already ran the document-level quality gate before embedding.
    # Rechecking exported chunks here would reintroduce false fence-boundary errors.
    issue_keys = ("unbalanced_fences", "leftover_shortcodes",
                  "invalid_yaml_blocks", "yaml_blocks", "yaml_placeholder_blocks",
                  "documents_checked")
    issues = {key: 0 for key in issue_keys}
    offenders = []
    for part in parts:
        report_path = part / "quality-report.json"
        if not report_path.is_file():
            sys.exit(f"Missing quality report for {part}; refusing merge.")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        part_quality = report.get("quality") or report.get("manifest", {}).get("quality")
        if not isinstance(part_quality, dict):
            sys.exit(f"Invalid quality report for {part}; refusing merge.")
        for key in issue_keys:
            issues[key] += int(part_quality.get(key, 0))
        offender_path = part / "quality-offenders.json"
        if offender_path.is_file():
            try:
                part_offenders = json.loads(offender_path.read_text(encoding="utf-8"))
                offenders.extend(part_offenders[:max(0, 500 - len(offenders))])
            except (ValueError, OSError):
                sys.exit(f"Cannot read quality offenders for {part}; refusing merge.")
    (MERGE_OUT / "quality-offenders.json").write_text(
        json.dumps(offenders, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Merged {len(parts)} parts -> {len(rows)} chunks. Quality: {issues}")
    gate(issues, "after merge")

    manifest = write_manifest(MERGE_OUT, [r["id"] for r in rows], mat, {
        "kubernetes_website_commit": manifests[0].get("kubernetes_website_commit", "unknown"),
        "shards": len(parts), "quality": issues,
    })
    (MERGE_OUT / "quality-report.json").write_text(json.dumps(
        {"total_chunks": len(rows), "shards": len(parts), "quality": issues,
         "manifest": manifest}, indent=2), encoding="utf-8")
    size_mb = sum(f.stat().st_size for f in MERGE_OUT.iterdir()) / 1e6
    print(f"Final export: {size_mb:.1f} MB -> {MERGE_OUT}")


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def collect_files():
    files = [p for p in DOCS.rglob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONS
             and not any(part in SKIP_DIRS for part in p.relative_to(DOCS).parts[:-1])]
    files.sort()
    if SHARD_TOTAL > 1:
        files = files[SHARD_INDEX::SHARD_TOTAL]
    return files[:MAX_DOCS] if MAX_DOCS else files


def new_stats():
    return dict.fromkeys(("examples_inlined", "example_missing",
                          "example_unreadable", "example_path_rejected"), 0)


def prepare_chunks(files, stats):
    prepared, all_chunks, cleaned_documents = [], [], []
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
        cleaned_documents.append((rel, body))
        title = str(meta.get("title") or rel)
        for idx, (chunk, section) in enumerate(chunk_document(body, title)):
            all_chunks.append((chunk, section))
            prepared.append({
                "id": f"{rel}::{idx}",
                "text": chunk,
                "meta": {"source": rel, "url": doc_url(rel), "title": title,
                         "section": section, "chunk": idx,
                         "content_sha256": hashlib.sha256(chunk.encode("utf-8")).hexdigest()},
            })
    return prepared, all_chunks, cleaned_documents


def main():
    dry = "--dry-run" in sys.argv
    if not DOCS.exists():
        sys.exit(f"Documentation directory not found: {DOCS}")

    files = collect_files()
    shard_note = f" (shard {SHARD_INDEX + 1}/{SHARD_TOTAL})" if SHARD_TOTAL > 1 else ""
    print(f"Docs: {DOCS}\nFiles: {len(files)}{shard_note}")
    print(f"Model: {MODEL}\nQuery prefix: {QUERY_PREFIX!r}\nChunk: {CHUNK_SIZE}/{CHUNK_OVERLAP} hard_max={HARD_MAX}\n"
          f"Collection: {COLLECTION}\nK8s version string: {K8S_VERSION}", flush=True)

    stats = new_stats()
    prepared, all_chunks, cleaned_documents = prepare_chunks(files, stats)
    total = len(prepared)
    if total == 0:
        sys.exit("No chunks produced - aborting (bad clone or wrong DOCS_PATH).")

    lengths = [len(c) for c, _ in all_chunks]
    offenders = []
    issues = quality_check(all_chunks, offenders, documents=cleaned_documents)
    EXPORT.mkdir(parents=True, exist_ok=True)
    (EXPORT / "quality-offenders.json").write_text(
        json.dumps(offenders, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Chunks: {total} | median {int(statistics.median(lengths))} | "
          f"p95 {int(np.percentile(lengths, 95))} | max {max(lengths)}")
    print(f"Shortcodes inlined: {stats['examples_inlined']} | "
          f"missing examples: {stats['example_missing']}")
    print(f"Quality: {issues}", flush=True)

    if dry:
        (EXPORT / "quality-report.json").write_text(json.dumps(
            {"dry_run": True, "files": len(files), "total_chunks": total,
             "quality": issues, "stats": stats}, indent=2), encoding="utf-8")
        print(f"Dry run only. Offenders: {EXPORT / 'quality-offenders.json'}")
        gate(issues, "on dry run")
        return

    # Gate BEFORE embedding: a failure costs seconds, not hours.
    gate(issues, "BEFORE embedding")

    import chromadb
    import ollama

    client = ollama.Client(host=OLLAMA_HOST, timeout=600)
    try:
        probe = ollama_embed(client, ["Kubernetes probe"])
    except Exception as e:
        sys.exit(f"Ollama probe failed ({OLLAMA_HOST}, model {MODEL}): {e}")
    dim = len(probe[0])
    if EXPECTED_DIM and dim != EXPECTED_DIM:
        sys.exit(
            f"Unexpected embedding dimension: model returned {dim}, "
            f"expected {EXPECTED_DIM}. Do not reuse/create this collection."
        )
    print(f"Embedding dim: {dim} | batch {EMBED_BATCH_SIZE} | workers {EMBED_WORKERS}", flush=True)

    chroma = chromadb.PersistentClient(path=str(DB_PATH))
    if RESET_COLLECTION:
        try:
            chroma.delete_collection(COLLECTION)
            print(f"Deleted collection {COLLECTION}")
        except Exception:
            pass
    cmeta = {"hnsw:space": "cosine", "embedding_provider": "ollama", "embedding_model": MODEL,
             "embedding_dim": dim, "query_prefix": QUERY_PREFIX, "doc_prefix": DOC_PREFIX,
             "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP}
    try:
        collection = chroma.get_collection(COLLECTION)
    except Exception:
        collection = chroma.create_collection(COLLECTION, metadata=cmeta)

    stored_meta = collection.metadata or {}
    stored_model = stored_meta.get("embedding_model")
    if stored_model and stored_model != MODEL:
        sys.exit(
            f"Collection '{COLLECTION}' holds vectors from '{stored_model}', not '{MODEL}'. "
            "Use a new collection name or RESET_COLLECTION=1."
        )
    stored_dim = stored_meta.get("embedding_dim")
    if stored_dim is not None and int(stored_dim) != dim:
        sys.exit(
            f"Collection dimension is {stored_dim}, current model returns {dim}. "
            "Use a new collection name or RESET_COLLECTION=1."
        )
    for key, expected in (("doc_prefix", DOC_PREFIX), ("query_prefix", QUERY_PREFIX)):
        actual = stored_meta.get(key)
        if actual is not None and actual != expected:
            sys.exit(
                f"Collection {key} mismatch: stored={actual!r}, current={expected!r}. "
                "Use a new collection name or RESET_COLLECTION=1."
            )

    existing = collection.get(include=["metadatas"])
    existing_hashes = {i: (m or {}).get("content_sha256")
                       for i, m in zip(existing.get("ids", []), existing.get("metadatas", []))}
    print(f"Resumable chunks already in DB: {len(existing_hashes)}", flush=True)

    # Delete orphaned chunks: documents that were removed or shrank.
    expected = {p["id"] for p in prepared}
    stale = sorted(set(existing_hashes) - expected)
    if stale and len(expected) < 0.5 * max(len(existing_hashes), 1):
        sys.exit(f"Refusing to delete {len(stale)} chunks: corpus shrank >50%. Check the clone.")
    for i in range(0, len(stale), 500):
        collection.delete(ids=stale[i:i + 500])
    print(f"Deleted stale chunks: {len(stale)}")

    jobs, skipped = [], 0
    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = prepared[start:start + EMBED_BATCH_SIZE]
        pending = [p for p in batch
                   if existing_hashes.get(p["id"]) != p["meta"]["content_sha256"]]
        skipped += len(batch) - len(pending)
        if pending:
            jobs.append((start, len(batch), pending))
    print(f"To embed: {sum(len(j[2]) for j in jobs)} | reuse: {skipped}", flush=True)

    indexed = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
        queued = [(s, n, p, pool.submit(ollama_embed, client, [x["text"] for x in p]))
                  for s, n, p in jobs]
        for start, size, pending, fut in queued:
            vecs = fut.result()
            collection.upsert(ids=[p["id"] for p in pending],
                              documents=[p["text"] for p in pending],
                              metadatas=[p["meta"] for p in pending],
                              embeddings=vecs)
            for p in pending:
                existing_hashes[p["id"]] = p["meta"]["content_sha256"]
            indexed += len(pending)
            el = time.time() - started
            rate = indexed / el if el else 0
            left = (total - start - size) / rate if rate else 0
            print(f"{start + size}/{total} | new {indexed} | reuse {skipped} | "
                  f"{rate:.1f} ch/s | ETA {left / 60:.1f} min", flush=True)

    manifest = export_collection(collection, {
        "kubernetes_website_commit": os.getenv("K8S_WEBSITE_COMMIT", "unknown"),
        "shard_index": SHARD_INDEX, "shard_total": SHARD_TOTAL,
        "files": len(files), "chunks_indexed_this_run": indexed, "chunks_reused": skipped,
        "chunks_deleted_stale": len(stale), "quality": issues, "shortcode_stats": stats,
    })
    (EXPORT / "quality-report.json").write_text(json.dumps(
        {"total_chunks": total, "collection_count": collection.count(),
         "elapsed_min": round((time.time() - started) / 60, 2),
         "quality": issues, "stats": stats, "manifest": manifest}, indent=2), encoding="utf-8")
    print(f"Done in {(time.time() - started) / 60:.1f} min. "
          f"Collection count: {collection.count()}")


def preview(limit=5):
    stats = new_stats()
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
    if "--merge" in sys.argv:
        merge_parts()
    elif "--preview" in sys.argv:
        preview()
    else:
        main()
