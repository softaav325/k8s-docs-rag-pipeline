import os
import re
import csv
import sys
from pathlib import Path

import chromadb
from datasets import load_dataset
from ollama import Client

ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = Path(os.getenv("CHROMA_PATH", str(ROOT / "rag" / "vector_db"))).resolve()
COLLECTION  = os.getenv("COLLECTION", "kubernetes_docs")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# то же имя переменной, что в ингесте; EMBED_MODEL оставлен для совместимости
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL",
                        os.getenv("EMBED_MODEL", "nomic-embed-text:latest"))
SPLIT       = os.getenv("SPLIT", "test")     # test = 785 вопросов
SAMPLE      = int(os.getenv("SAMPLE", "0"))  # 0 = все; для отладки 50
BATCH       = 64
MAX_K       = 10
KS          = (1, 3, 5, 10)
GOLD_COVER  = 0.8

STOPWORDS = set("""a an and are as at be but by can do does for from has have how if in is
it its may more most must no not of on or other should some such than that the their then
there these they this to was were what when which will with you your""".split())


def norm_tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def meta_page(meta: dict) -> str:
    # 'concepts/architecture/_index.md' -> 'concepts_architecture' (без хвостового '_')
    p = re.sub(r"\.mdx?$", "", meta.get("source", ""))
    p = re.sub(r"/_index$", "", p)
    return p.strip("/").replace("/", "_")


def open_collection():
    db_file = CHROMA_PATH / "chroma.sqlite3"
    if not db_file.exists():
        sys.exit(
            f"[ОШИБКА] В {CHROMA_PATH} нет chroma.sqlite3 — база не создана.\n"
            f"Сначала выполните ингест (БЕЗ --preview) либо задайте CHROMA_PATH\n"
            f"на папку, где реально лежит chroma.sqlite3."
        )
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    # list_collections в разных версиях chroma возвращает то имена, то объекты
    names = [c if isinstance(c, str) else getattr(c, "name", str(c))
             for c in client.list_collections()]
    if COLLECTION not in names:
        sys.exit(
            f"[ОШИБКА] Коллекция '{COLLECTION}' не найдена в {CHROMA_PATH}\n"
            f"Доступные коллекции: {names or '(пусто)'}\n"
            f"Проверьте: 1) ингест дошёл до 'Ingestion completed';\n"
            f"2) CHROMA_PATH совпадает с ингестом; 3) имя коллекции / env COLLECTION."
        )
    col = client.get_collection(COLLECTION)
    if col.count() == 0:
        sys.exit("[ОШИБКА] Коллекция пустая (0 чанков) — ингест не проиндексировал документы.")
    return col


def main():
    print("Загрузка бенчмарка (первый раз ~130 МБ)...")
    qa = load_dataset("evgenypal/k8s-docs-rag-bench", "qa", split=SPLIT)
    corpus = load_dataset("evgenypal/k8s-docs-rag-bench", "corpus", split="train")
    gold_text = {row["id"]: row["text"] for row in corpus}

    rows = list(qa)[:SAMPLE] if SAMPLE else list(qa)
    if not rows:
        sys.exit("[ОШИБКА] Нет вопросов для оценки.")
    print(f"Вопросов: {len(rows)}")

    col = open_collection()
    print(f"Chroma: {CHROMA_PATH} | коллекция '{COLLECTION}' | чанков: {col.count()}")

    # консистентность модели: если ингест записал embed_model в metadata — верим ему
    cmeta = col.metadata or {}
    embed_model = EMBED_MODEL
    if cmeta.get("embed_model") and cmeta["embed_model"] != EMBED_MODEL:
        print(f"WARNING: индекс построен моделью '{cmeta['embed_model']}', "
              f"а не '{EMBED_MODEL}'. Использую модель индекса.")
        embed_model = cmeta["embed_model"]
    query_prefix = cmeta.get("query_prefix", "")  # для nomic: 'search_query: '

    # какие страницы бенчмарка вообще есть в вашем индексе (снапшот docs может отличаться)
    indexed_pages = {meta_page(m) for m in col.get(include=["metadatas"])["metadatas"]}
    gold_pages = {r["source_page"] for r in rows}
    missing_pages = sorted(gold_pages - indexed_pages)
    print(f"Тестовых страниц: {len(gold_pages)} | из них НЕТ в вашем индексе: {len(missing_pages)}")
    for p in missing_pages[:20]:
        print(f"  missing: {p}")

    missing_gold = [r["id"] for r in rows if r["source_chunk"] not in gold_text]
    if missing_gold:
        print(f"WARNING: {len(missing_gold)} вопросов с source_chunk, отсутствующим в corpus")

    # --- эмбеддинг вопросов + поиск батчами ---
    retrieved = []
    ollama = Client(host=OLLAMA_HOST)
    for i in range(0, len(rows), BATCH):
        batch = rows[i:i + BATCH]
        emb = ollama.embed(
            model=embed_model,
            input=[query_prefix + r["question"] for r in batch],
        ).embeddings
        hits = col.query(query_embeddings=emb, n_results=MAX_K,
                         include=["metadatas", "documents"])
        retrieved.extend(zip(hits["metadatas"], hits["documents"]))
        print(f"queried {min(i + BATCH, len(rows))}/{len(rows)}")

    # --- метрики ---
    page_hits  = {k: 0 for k in KS}   # страница золотого чанка в top-k (основная, честная)
    chunk_hits = {k: 0 for k in KS}   # один ваш чанк покрывает >=80% токенов золотого
    union_hits = {k: 0 for k in KS}   # ОБЪЕДИНЕНИЕ top-k покрывает >=80% (честно к другой нарезке)
    page_hits_present = {k: 0 for k in KS}
    mrr_page = mrr_chunk = cover_sum = 0.0
    n_present = 0
    report = []

    for row, (metas, docs) in zip(rows, retrieved):
        gold = norm_tokens(gold_text.get(row["source_chunk"], ""))
        page_in_index = row["source_page"] in indexed_pages
        n_present += int(page_in_index)

        chunk_rank = page_rank = union_rank = None
        union = set()
        for rank, (meta, doc) in enumerate(zip(metas, docs), start=1):
            dt = norm_tokens(doc)
            if chunk_rank is None and gold and len(gold & dt) / len(gold) >= GOLD_COVER:
                chunk_rank = rank
            if page_rank is None and meta_page(meta) == row["source_page"]:
                page_rank = rank
            union |= dt
            if union_rank is None and gold and len(gold & union) / len(gold) >= GOLD_COVER:
                union_rank = rank

        coverage = len(gold & union) / len(gold) if gold else 0.0
        cover_sum += coverage
        for k in KS:
            if page_rank  and page_rank  <= k:
                page_hits[k] += 1
                if page_in_index:
                    page_hits_present[k] += 1
            if chunk_rank and chunk_rank <= k: chunk_hits[k] += 1
            if union_rank and union_rank <= k: union_hits[k] += 1
        if page_rank:  mrr_page  += 1.0 / page_rank
        if chunk_rank: mrr_chunk += 1.0 / chunk_rank

        report.append({
            "id": row["id"], "question": row["question"],
            "source_page": row["source_page"],
            "page_in_index": int(page_in_index),
            "source_chunk": row["source_chunk"],
            "chunk_rank": chunk_rank or "", "page_rank": page_rank or "",
            "union_rank": union_rank or "", "coverage_at_10": f"{coverage:.3f}",
            "top5_pages": ";".join(meta_page(m) for m in metas[:5]),
        })

    n = len(rows)
    print(f"\n===== Ваш RAG на '{SPLIT}' ({n} вопросов), модель {embed_model} =====")
    print(f"{'k':>4} | {'page recall@k':>14} | {'chunk recall@k':>15} | {'union recall@k':>15}")
    for k in KS:
        print(f"{k:>4} | {page_hits[k]/n:>14.1%} | {chunk_hits[k]/n:>15.1%} | {union_hits[k]/n:>15.1%}")
    print(f"MRR@{MAX_K}: page={mrr_page/n:.3f} | chunk={mrr_chunk/n:.3f}")
    print(f"Среднее покрытие золотого чанка top-{MAX_K}: {cover_sum/n:.1%}")
    if n_present and n_present != n:
        print(f"\n-- Только страницы, присутствующие в индексе ({n_present} вопросов) --")
        for k in KS:
            print(f"page recall@{k}: {page_hits_present[k]/n_present:.1%}")

    out = Path("bench_report.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=report[0].keys())
        w.writeheader()
        w.writerows(report)
    print(f"\nПодробности по каждому вопросу: {out.resolve()}")


if __name__ == "__main__":
    main()