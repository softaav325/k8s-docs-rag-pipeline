
import os
import sys
import time
import re
from pathlib import Path

import chromadb
from ollama import Client

ROOT = Path(__file__).resolve().parents[1]

DOCS = Path(os.getenv(
    "DOCS_PATH",
    ROOT / "datasets/raw/kubernetes_docs/content/en/docs"
))
EXAMPLES = DOCS.parent / "examples"

DB_PATH = Path(os.getenv("CHROMA_PATH", ROOT / "rag/vector_db"))

COLLECTION = "kubernetes_docs"
MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

EXTENSIONS = {".md", ".mdx"}
SKIP = {".git", "node_modules", "vendor", "public", "static", "testdata"}

# Сколько текстов отправлять Ollama за один запрос
EMBED_BATCH_SIZE = 64

# Сколько векторов одновременно записывать в ChromaDB
DB_BATCH_SIZE = 256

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
    # 0. Подставляем содержимое внешних Kubernetes examples
    text = expand_code_shortcodes(text)

    # 1. Удаляем YAML front matter (ваша текущая версия уже правильная!)
    text = re.sub(
        r"\A---\s*\n.*?\n---\s*\n?",
        "",
        text,
        count=1,
        flags=re.DOTALL
    )

    # 2. Удаляем Hugo-секцию What's next
    text = re.sub(
        r'(?ims)^\s*#{1,6}\s*(?:'
        r'\{\{[%<]\s*heading\s+["\']whatsnext["\']\s*[%>]\}\}'
        r'|what[’\']s next'
        r')\s*\n.*?(?=^\s*#{1,6}\s+|\Z)',
        '',
        text
    )

    # 3. Сохраняем видимый текст glossary_tooltip
    def glossary_replacement(match):
        attrs = match.group(1)
        found = re.search(r'\btext=["\']([^"\']+)["\']', attrs)
        if found:
            return found.group(1)
        found = re.search(r'\bterm_id=["\']([^"\']+)["\']', attrs)
        return found.group(1).replace("-", " ") if found else ""

    text = re.sub(
        r'\{\{<\s*glossary_tooltip\s+([^>]*)>\}\}',
        glossary_replacement,
        text
    )

    # === НОВОЕ: Извлекаем смысл из glossary_definition перед удалением ===
    def glossary_definition_replacement(match):
        attrs = match.group(1)
        prepend = re.search(r'\bprepend=["\']([^"\']+)["\']', attrs)
        term_id = re.search(r'\bterm_id=["\']([^"\']+)["\']', attrs)
        
        parts = []
        if prepend:
            parts.append(prepend.group(1).strip())
        if term_id:
            parts.append(f"(Справочный термин: {term_id.group(1).replace('-', ' ')})")
            
        return " ".join(parts) if parts else ""

    text = re.sub(
        r'\{\{<\s*glossary_definition\s+([^>]*)>\}\}',
        glossary_definition_replacement,
        text
    )
    
    # 4. Сохраняем текст Hugo link
    text = re.sub(
        r'\{\{<\s*link\s+text=["\']([^"\']+)["\'][^>]*>\}\}',
        r'\1',
        text
    )

    # 5. Удаляем обёртки alert, note, caution и tip
    text = re.sub(
        r'\{\{[%<]\s*/?\s*(?:alert|note|caution|warning|tip)\b[^}%]*[%>]\}\}',
        '',
        text
    )

    # 5b. Удаляем mermaid-диаграммы целиком
    text = re.sub(
        r'\{\{<\s*mermaid\s*>\}\}.*?\{\{<\s*/\s*mermaid\s*>\}\}',
        '',
        text,
        flags=re.DOTALL
    )

    # 6. Удаляем остальные Hugo shortcodes (теперь это безопасно)
    text = re.sub(
        r'\{\{[%<].*?[%>]\}\}',
        '',
        text,
        flags=re.DOTALL
    )

    # 7. Удаляем HTML-комментарии
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

    # 8. Убираем пустые заголовки
    text = re.sub(r'(?m)^\s{0,3}#{1,6}\s*$', '', text)

    # 9. Убираем лишние пустые строки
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
        print(f"Hugo shortcodes remaining: {len(re.findall(r'\\{\\{[%<]', cleaned))}")
        print(f"Front matter remaining: {bool(re.match(r'^---\\s*\\n', cleaned))}")

    print("\nPreview completed. ChromaDB was not modified.")

def chunks(text: str, size: int = 1200, overlap: int = 180):
    # Убираем только лишние пробелы внутри строк, но сохраняем переносы строк (\n)
    # Это критично для сохранения структуры Markdown и кода
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    if not text:
        return

    # Простой чанкер по символам с учетом границ слов
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        
        # Пытаемся найти границу слова, чтобы не резать слова пополам
        if end < len(text):
            # Ищем последний пробел или перенос строки в пределах чанка
            last_space = text.rfind(' ', start, end)
            last_newline = text.rfind('\n', start, end)
            split_point = max(last_space, last_newline)
            
            if split_point > start + (size // 2): # Если нашли адекватную границу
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

    files = [
        p for p in DOCS.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
        and not any(part in SKIP for part in p.relative_to(DOCS).parts)
    ]

    print(f"Documentation: {DOCS}")
    print(f"Markdown files: {len(files)}")
    print(f"Embedding model: {MODEL}")
    print(f"Embedding batch size: {EMBED_BATCH_SIZE}")

    ollama = Client(host=OLLAMA_HOST)

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # ВНИМАНИЕ: удаляет предыдущую коллекцию целиком.
    # При каждом полном переиндексировании это ожидаемое поведение.
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    collection = client.create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )

    batch_ids = []
    batch_docs = []
    batch_meta = []

    indexed = 0
    started = time.time()

    def save_batch():
        nonlocal indexed, batch_ids, batch_docs, batch_meta

        if not batch_docs:
            return

        # Один запрос Ollama на всю партию текстов
        response = ollama.embed(
            model=MODEL,
            input=batch_docs
        )

        embeddings = response.embeddings

        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=embeddings
        )

        indexed += len(batch_docs)

        elapsed = time.time() - started
        speed = indexed / elapsed if elapsed else 0
        remaining = (total_chunks - indexed) / speed if speed else 0

        print(
            f"Indexed {indexed}/{total_chunks} | "
            f"{speed:.1f} chunks/sec | "
            f"ETA: {remaining / 60:.1f} min"
        )

        batch_ids = []
        batch_docs = []
        batch_meta = []

    # Сначала собираем чанки и считаем их точное количество
    prepared = []

    for path in files:
        try:
            content = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )
            content = clean_markdown(content)
            if not content:
                continue
        except OSError:
            continue
            

        relative_path = path.relative_to(DOCS).as_posix()

        for index, chunk in enumerate(chunks(content)):
            prepared.append((relative_path, index, chunk))

    total_chunks = len(prepared)

    print(f"Total chunks: {total_chunks}")
    print("Starting embedding...\n")

    # Отправляем тексты в Ollama партиями
    for relative_path, index, chunk in prepared:
        batch_ids.append(f"{relative_path}::{index}")
        batch_docs.append(chunk)
        batch_meta.append({
            "source": relative_path,
            "chunk": index
        })

        if len(batch_docs) >= EMBED_BATCH_SIZE:
            save_batch()

    # Записываем остаток
    save_batch()

    elapsed = time.time() - started

    print("\nIngestion completed.")
    print(f"Indexed chunks: {indexed}")
    print(f"Time: {elapsed / 60:.1f} minutes")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    if "--preview" in sys.argv:
        preview_cleaning(DOCS, limit=10)
        sys.exit(0)   
    main()
