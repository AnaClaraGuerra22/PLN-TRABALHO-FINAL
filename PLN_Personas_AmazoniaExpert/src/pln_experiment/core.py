"""Estruturas, caminhos, validação e pré-processamento; sem dependências pesadas."""
from __future__ import annotations
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

VARIANTS = tuple(f"P{x}" for x in range(8))
PARAPHRASE_VARIANTS = ("P5", "P6", "P7")


def read_config(path: str | Path) -> dict:
    p = Path(path).resolve()
    config = json.loads(p.read_text(encoding="utf-8"))
    # Relative paths are relative to repo root (parent of configs/).
    base = p.parent.parent if p.parent.name == "configs" else p.parent
    for key in ("qa_path", "chunks_path", "generated_path", "review_csv", "index_path", "original_chroma_path"):
        if config.get(key):
            x = Path(config[key])
            config[key] = str(x if x.is_absolute() else (base / x).resolve())
    config["root_path"] = str(base)
    return config


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(p)


def save_csv(path, rows, columns=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonicalize_chapter(value):
    if value is None or not str(value).strip():
        raise ValueError(f"Capítulo vazio: {value!r}")
    s = unicodedata.normalize("NFKD", str(value).strip())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[_-]+", " ", s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^capitulo\s+", "", s)
    if s in ("cc2", "cross chapter 2"):
        return "cross_chapter_2"
    if s in ("cc1", "cross chapter 1"):
        return "cross_chapter_1"
    m = re.fullmatch(r"(?:chapter\s+)?([0-9]{1,2})", s)
    if m and 1 <= int(m.group(1)) <= 34:
        return f"chapter_{int(m.group(1)):02d}"
    m = re.fullmatch(r"(?:annex|anexo)\s*([12])", s)
    if m:
        return f"annex_{int(m.group(1)):02d}"
    raise ValueError(f"Capítulo não reconhecido (não normalizar silenciosamente): {value!r}")


def load_qa(path: str, expected=None):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("SPAmazon-QA deve ser lista de registros")
    records = []
    for q in data:
        meta = q["metadados_pergunta"]
        query = q["conjunto_curado"]["pergunta"].strip()
        if not query:
            raise ValueError(f"Pergunta vazia: {q.get('id_questao')}")
        records.append({
            "question_id": int(q["id_questao"]),
            "query": query,
            "target_original": str(meta["capitulo_alvo"]),
            "target_id": canonicalize_chapter(meta["capitulo_alvo"]),
            "difficulty": str(meta["dificuldade"]),
            "type": str(meta["tipo"]),
            "subjectivity": float(meta.get("indice_subjetividade") or 0.0),
        })
    ids = [x["question_id"] for x in records]
    if len(ids) != len(set(ids)):
        raise ValueError("IDs de questões duplicados")
    if expected is not None and len(records) != expected:
        raise ValueError(f"Esperadas {expected} perguntas, encontradas {len(records)}")
    return sorted(records, key=lambda x: x["question_id"])


def load_chunks(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Chunks não encontrados: {p}; exporte o ChromaDB original ou forneça JSONL")
    if p.suffix.lower() == ".jsonl":
        data = read_jsonl(p)
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("chunks", [])
    elif p.suffix.lower() == ".csv":
        data = read_csv(p)
    else:
        raise ValueError("Chunks precisam estar em JSON, JSONL ou CSV")
    out, seen = [], set()
    for i, raw in enumerate(data):
        metadata = raw.get("metadata") or raw.get("metadados") or {}
        cid = str(raw.get("chunk_id") or raw.get("id") or "").strip()
        content = str(raw.get("texto_original") or raw.get("document") or raw.get("texto") or raw.get("text") or "").strip()
        ch = raw.get("capitulo_original") or raw.get("capitulo") or raw.get("chapter") or metadata.get("capitulo_original") or metadata.get("capitulo") or metadata.get("chapter") or metadata.get("chapter_name")
        if not cid or not content or not ch:
            raise ValueError(f"Chunk {i}: exige ID, texto efetivamente vetorizado e capítulo; disponível={list(raw)} metadata={list(metadata)}")
        if cid in seen:
            raise ValueError(f"ID de chunk duplicado: {cid}")
        seen.add(cid)
        out.append({"chunk_id": cid, "texto_original": content, "capitulo_original": str(ch),
                    "capitulo_id": canonicalize_chapter(ch), "documento": str(raw.get("documento") or metadata.get("documento") or ""),
                    "secao": str(raw.get("secao") or metadata.get("secao") or ""),
                    "pagina": str(raw.get("pagina") or metadata.get("pagina") or "")})
    if not out:
        raise ValueError("Nenhum chunk carregado")
    return out


def apply_preprocess(text: str, variant: str):
    if variant == "P0":
        return text
    lowered = text.lower()
    if variant == "P1":
        return lowered
    if variant not in ("P2", "P3", "P4"):
        raise ValueError(f"Apenas P0-P4 processam texto/chunks: {variant}")
    # spaCy é carregado apenas quando necessário; cache na função para evitar reabrir pipeline.
    if not hasattr(apply_preprocess, "_spacy"):
        import spacy
        apply_preprocess._spacy = spacy.blank("en")
    nlp = apply_preprocess._spacy
    if variant == "P2":
        doc = nlp.make_doc(lowered)
        protected = {"no", "not", "nor", "neither", "never", "without"}
        words = [tok.text + tok.whitespace_ for tok in doc if not (tok.is_stop and tok.text not in protected)]
        result = "".join(words).strip()
    elif variant == "P3":
        if not hasattr(apply_preprocess, "_lemmatizer"):
            import spacy
            try:
                apply_preprocess._lemmatizer = spacy.load("en_core_web_sm", disable=["ner", "parser"])
            except OSError as e:
                raise RuntimeError("Instale en_core_web_sm: python -m spacy download en_core_web_sm") from e
        result = "".join((tok.lemma_ if tok.is_alpha and tok.lemma_ else tok.text) + tok.whitespace_ for tok in apply_preprocess._lemmatizer(lowered)).strip()
    else:
        from nltk.stem import PorterStemmer
        if not hasattr(apply_preprocess, "_stemmer"):
            apply_preprocess._stemmer = PorterStemmer()
        protected = {"co2", "pg", "c", "n", "p", "ph", "nh4", "no3"}
        doc = nlp.make_doc(lowered)
        result = "".join((apply_preprocess._stemmer.stem(tok.text) if tok.is_alpha and tok.text not in protected else tok.text) + tok.whitespace_ for tok in doc).strip()
    if not result:
        raise ValueError(f"Pré-processamento {variant} gerou texto vazio: {text[:80]}")
    return result


def diagnostic_stats(qa):
    return {"n_qa": len(qa), "unique_chapters": len(set(q["target_id"] for q in qa)),
            "types": dict(Counter(q["type"] for q in qa)),
            "difficulty": dict(Counter(q["difficulty"] for q in qa))}
