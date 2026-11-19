"""ChromaDB e encoder de recuperação densa; P5-P7 sempre consultam o índice P0."""
from __future__ import annotations
import os
import time
from pathlib import Path
from .core import apply_preprocess, canonicalize_chapter, load_chunks, read_jsonl, save_csv, save_json, sha256


def _deps():
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError('Instale as dependências: pip install -e ".[retrieval]"') from e
    return chromadb, SentenceTransformer


def export_original_chroma(db_path, collection_name, out):
    chromadb, _ = _deps()
    col = chromadb.PersistentClient(path=str(Path(db_path).resolve())).get_collection(collection_name)
    rows = []
    for offset in range(0, col.count(), 500):
        batch = col.get(limit=500, offset=offset, include=["documents", "metadatas"])
        for i, cid in enumerate(batch["ids"]):
            rows.append({"chunk_id": cid, "texto_original": batch["documents"][i],
                         "metadata": (batch["metadatas"] or [{}])[i] or {}})
    # Falha antes de salvar se não soubermos mapear um capítulo.
    import json
    from .core import save_jsonl
    tmp = Path(out).with_name("_chunks_export_validation.jsonl")
    save_jsonl(tmp, rows)
    try:
        chunks = load_chunks(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    save_jsonl(out, chunks)
    return len(chunks)


def _encoder(config):
    _, Model = _deps()
    return Model(config["encoder"])


def _db_collection(config, variant, create=False):
    chromadb, _ = _deps()
    if variant in ("P5", "P6", "P7"):
        variant = "P0"
    if variant == "P0" and config.get("p0_source") == "original":
        if not config.get("original_chroma_path") or not config.get("original_chroma_collection"):
            raise ValueError("p0_source=original exige original_chroma_path e original_chroma_collection")
        db = chromadb.PersistentClient(path=config["original_chroma_path"])
        return db.get_collection(config["original_chroma_collection"])
    db = chromadb.PersistentClient(path=config["index_path"])
    name = f"{config['collection_prefix']}_{variant.lower()}"
    if create:
        try:
            # API atual do Chroma: configuração de HNSW declarada explicitamente.
            return db.get_or_create_collection(name, configuration={"hnsw": {"space": config["distance_metric"]}})
        except TypeError:
            # Compatibilidade com versões antigas do Chroma.
            return db.get_or_create_collection(name, metadata={"hnsw:space": config["distance_metric"]})
    return db.get_collection(name)


def build_indices(config, variants=("P0", "P1", "P2", "P3", "P4"), replace=False):
    chunks = load_chunks(config["chunks_path"])
    encoder = _encoder(config)
    chromadb, _ = _deps()
    db = chromadb.PersistentClient(path=config["index_path"])
    report = []
    for variant in variants:
        if variant not in ("P0", "P1", "P2", "P3", "P4"):
            raise ValueError("Somente P0-P4 recebem coleções separadas")
        if variant == "P0" and config.get("p0_source") == "original":
            print("P0 reutiliza índice original; não o reconstruindo.")
            continue
        name = f"{config['collection_prefix']}_{variant.lower()}"
        existing = {c if isinstance(c, str) else c.name for c in db.list_collections()}
        if name in existing:
            if not replace:
                raise RuntimeError(f"Coleção {name} já existe. Use --replace somente após preservar resultados anteriores.")
            db.delete_collection(name)
        col = _db_collection(config, variant, create=True)
        t0 = time.time()
        for start in range(0, len(chunks), config["batch_size"]):
            current = chunks[start:start + config["batch_size"]]
            texts = [apply_preprocess(x["texto_original"], variant) for x in current]
            embeddings = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=bool(config.get("normalize_embeddings", False)))
            col.add(ids=[x["chunk_id"] for x in current], embeddings=embeddings.tolist(), documents=texts,
                    metadatas=[{"capitulo_id": x["capitulo_id"], "capitulo_original": x["capitulo_original"],
                                "documento": x["documento"], "secao": x["secao"], "pagina": x["pagina"]}
                               for x in current])
        if col.count() != len(chunks):
            raise RuntimeError(f"Índice incompleto {variant}: {col.count()} != {len(chunks)}")
        report.append({"variant": variant, "collection": name, "chunks": len(chunks), "seconds": round(time.time()-t0,1),
                       "encoder": config["encoder"], "chunks_sha256": sha256(config["chunks_path"]),
                       "normalize_embeddings": bool(config.get("normalize_embeddings", False))})
        print(f"{variant}: {len(chunks)} chunks indexados em {report[-1]['seconds']}s", flush=True)
    save_json(Path(config["root_path"])/"results/runs/index_build.json", report)
    return report


def _validate_chapter_metadata(collection):
    if collection.count() == 0:
        raise ValueError(f"Índice vazio: {collection.name}")
    sample = collection.get(limit=1, include=["metadatas", "embeddings"])
    vec = sample.get("embeddings")
    if vec is not None and len(vec) and len(vec[0]) != 768:
        raise ValueError(f"Dimensão do índice {collection.name}: {len(vec[0])} (esperado 768 para all-mpnet-base-v2)")
    meta = (sample.get("metadatas") or [{}])[0] or {}
    if not (meta.get("capitulo_id") or meta.get("capitulo_original") or meta.get("capitulo") or meta.get("chapter") or meta.get("chapter_name")):
        raise ValueError(f"Índice {collection.name} não possui metadados de capítulo; campos encontrados: {list(meta)}")


def _result_chapter(metadata):
    for k in ("capitulo_id", "capitulo_original", "capitulo", "chapter", "chapter_name"):
        if metadata.get(k):
            return canonicalize_chapter(metadata[k]), str(metadata[k])
    raise ValueError(f"Chunk recuperado sem capítulo: {metadata}")


def retrieve(config, qa, approved, variants=("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"), allow_partial=False):
    encoder = _encoder(config)
    rows = []
    coverage = {}
    for v in variants:
        queries = []
        for q in qa:
            if v in ("P5", "P6", "P7"):
                if (q["question_id"], v) not in approved:
                    if allow_partial:
                        continue
                    raise ValueError(f"Paráfrase ausente/não aprovada: {(q['question_id'], v)}")
                text = approved[(q["question_id"], v)]
            else:
                text = apply_preprocess(q["query"], v)
            queries.append((q, text))
        col = _db_collection(config, v)
        _validate_chapter_metadata(col)
        coverage[v] = {"completed": len(queries), "expected": len(qa), "collection": col.name}
        print(f"Consultando {v}: {len(queries)}/{len(qa)} consultas no índice {col.name}", flush=True)
        for start in range(0, len(queries), config["batch_size"]):
            pairs = queries[start:start+config["batch_size"]]
            embeddings = encoder.encode([text for _, text in pairs], show_progress_bar=False,
                                        normalize_embeddings=bool(config.get("normalize_embeddings", False)))
            result = col.query(query_embeddings=embeddings.tolist(), n_results=min(config["top_k"], col.count()),
                               include=["metadatas", "distances"])
            for i, (q, text) in enumerate(pairs):
                for rank, (cid, metadata, distance) in enumerate(zip(result["ids"][i], result["metadatas"][i], result["distances"][i]), start=1):
                    chapter_id, chapter_raw = _result_chapter(metadata or {})
                    rows.append({"question_id": q["question_id"], "variant": v,
                                 "query_text": text, "type": q["type"], "difficulty": q["difficulty"],
                                 "target_id": q["target_id"], "rank": rank,
                                 "chunk_id": cid, "chapter_id": chapter_id, "chapter_original": chapter_raw,
                                 "distance": round(float(distance),8), "hit": int(chapter_id == q["target_id"]),
                                 "collection": col.name})
    base = Path(config["root_path"])/"results"
    save_csv(base/"raw/rankings.csv", rows,
             ["question_id", "variant", "query_text", "type", "difficulty", "target_id", "rank", "chunk_id", "chapter_id", "chapter_original", "distance", "hit", "collection"])
    save_json(base/"runs/coverage.json", coverage)
    print(f"Salvos {len(rows)} resultados de ranking.")
    return coverage
