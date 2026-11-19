"""Paráfrases P5/P6/P7 com modelo Ollama local; sem acesso à resposta de referência."""
from __future__ import annotations
import hashlib
import json
import re
import time
from pathlib import Path
from urllib import request, error
from .core import PARAPHRASE_VARIANTS, read_jsonl, save_jsonl, save_csv, read_csv

ROLE_GUIDANCE = {
    "P5": "Rewrite neutrally, in clear natural English. Do not assume any particular background knowledge.",
    "P6": "Rewrite as a non-specialist member of the public would naturally ask. Use everyday English and explain or replace scientific jargon only if the same exact information request remains. Do not omit required distinctions, scope, quantities or entities.",
    "P7": "Rewrite as an environmental researcher would ask a peer. Use accurate domain-specific scientific terminology where appropriate, but do not introduce new hypotheses, measurements, geographical restrictions, time frames, or additional requested information.",
}

PROMPT_VERSION = "personas-v1-2026-10"


def build_prompt(original: str, variant: str):
    if variant not in ROLE_GUIDANCE:
        raise ValueError(variant)
    return ("You produce controlled English paraphrases for an information retrieval experiment.\n"
            "You must preserve the ENTIRE information need of the question, including all subquestions, named entities, numeric constraints, conditions, comparisons, polarity, and scope.\n"
            "You must NOT answer the question, add factual information or introduce new topics.\n"
            "Keep output in English, as a SINGLE question (multiple sentences okay).\n"
            f"STYLE CONDITION: {ROLE_GUIDANCE[variant]}\n"
            "Return ONLY one JSON object with a string field named 'paraphrase'.\n"
            f"ORIGINAL QUESTION:\n{original}")


def ollama_paraphrase(original: str, variant: str, config: dict) -> str:
    prompt = build_prompt(original, variant)
    payload = {
        "model": config["ollama_model"], "prompt": prompt, "stream": False,
        "format": "json",
        "options": {"temperature": config.get("ollama_temperature", 0),
                    "seed": config.get("ollama_seed", 42),
                    "num_ctx": config.get("ollama_num_ctx", 4096)},
    }
    req = request.Request(config["ollama_url"], data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=180) as resp:
            response = json.loads(resp.read().decode("utf-8"))
    except (OSError, error.URLError) as e:
        raise RuntimeError("Não foi possível consultar o Ollama local; execute 'ollama serve' e 'ollama pull qwen2.5:3b'") from e
    raw = response.get("response", "")
    try:
        obj = json.loads(raw)
        text = obj["paraphrase"].strip()
    except Exception as e:
        raise ValueError(f"Resposta do Qwen sem JSON 'paraphrase': {raw[:240]!r}") from e
    if not text or len(text) < 10 or len(text) > max(4000, len(original) * 5):
        raise ValueError(f"Paráfrase suspeita: {text[:150]!r}")
    return text


def risks(original: str, rewrite: str):
    flags = []
    if original.strip().casefold() == rewrite.strip().casefold():
        flags.append("identical_to_original")
    # Heurísticas de alerta, não testes suficientes de equivalência semântica.
    nums = lambda s: sorted(re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?", s))
    if nums(original) != nums(rewrite):
        flags.append("numeric_change_check")
    negatives = {"not", "never", "without", "neither", "nor", "no"}
    ot = set(re.findall(r"\b[a-z]+\b", original.lower())) & negatives
    rt = set(re.findall(r"\b[a-z]+\b", rewrite.lower())) & negatives
    if ot != rt:
        flags.append("negation_change_check")
    ratio = len(rewrite) / max(1, len(original))
    if ratio < .40 or ratio > 2.60:
        flags.append("length_ratio_check")
    if not ("?" in rewrite):
        flags.append("not_a_question")
    return flags


def generate(qa, config, limit=None, force=False, variants=PARAPHRASE_VARIANTS, ids=None):
    file = Path(config["generated_path"])
    existing = read_jsonl(file)
    by_key = {(int(row["question_id"]), row["variant"]): row for row in existing}
    n_generated = 0
    if ids is not None:
        selected_ids = set(int(x) for x in ids)
        known_ids = {q["question_id"] for q in qa}
        if unknown := selected_ids - known_ids:
            raise ValueError(f"IDs não presentes no QA: {sorted(unknown)}")
        questions = [q for q in qa if q["question_id"] in selected_ids]
    else:
        questions = qa[:limit] if limit else qa
    for q in questions:
        for v in variants:
            key = (q["question_id"], v)
            if key in by_key and not force:
                continue
            if v not in PARAPHRASE_VARIANTS:
                raise ValueError(f"Variante inválida de paráfrase: {v}")
            out = ollama_paraphrase(q["query"], v, config)
            fl = risks(q["query"], out)
            by_key[key] = {
                "question_id": q["question_id"], "variant": v,
                "original": q["query"], "paraphrase": out,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256(build_prompt(q["query"],v).encode()).hexdigest(),
                "model": config["ollama_model"], "model_seed": config.get("ollama_seed", 42),
                "temperature": config.get("ollama_temperature", 0.0),
                "risk_flags": fl, "review_status": "pending", "review_notes": "",
            }
            save_jsonl(file, [by_key[k] for k in sorted(by_key)])
            n_generated += 1
            print(f"Gerada {v} questão {q['question_id']} ({n_generated} nesta execução), alertas: {fl or 'nenhum'}", flush=True)
    return n_generated


def export_review(qa, config):
    by_key = {(int(r["question_id"]), r["variant"]): r for r in read_jsonl(config["generated_path"])}
    rows = []
    for q in qa:
        for v in PARAPHRASE_VARIANTS:
            p = by_key.get((q["question_id"], v))
            if p:
                rows.append({"question_id": q["question_id"], "variant": v,
                             "original": q["query"], "paraphrase": p["paraphrase"],
                             "risk_flags": ";".join(p.get("risk_flags", [])),
                             "review_status": p.get("review_status", "pending"), "review_notes": p.get("review_notes", "")})
    save_csv(config["review_csv"], rows, ["question_id", "variant", "original", "paraphrase", "risk_flags", "review_status", "review_notes"])
    return len(rows)


def import_review(config):
    review = read_csv(config["review_csv"])
    file = Path(config["generated_path"])
    source = read_jsonl(file)
    by_key = {(int(r["question_id"]), r["variant"]): r for r in source}
    statuses = {"pending", "approved", "rejected"}
    seen = set()
    changed = 0
    for row in review:
        key = (int(row["question_id"]), row["variant"])
        if key in seen:
            raise ValueError(f"Duplicidade na planilha de revisão: {key}")
        seen.add(key)
        if key not in by_key:
            raise ValueError(f"Paráfrase não existe: {key}")
        if row["paraphrase"] != by_key[key]["paraphrase"] or row["original"] != by_key[key]["original"]:
            raise ValueError(f"Pergunta ou paráfrase modificada na planilha: {key}. Rejeite/regenere pelo fluxo controlado.")
        status = row["review_status"].strip().lower()
        if status not in statuses:
            raise ValueError(f"Status inválido {status!r} para {key}. Use pending/approved/rejected")
        if status == "approved" and "identical_to_original" in by_key[key].get("risk_flags", []):
            raise ValueError(f"Não aprovar paráfrase idêntica: {key}")
        if status != by_key[key].get("review_status") or row.get("review_notes", "") != by_key[key].get("review_notes", ""):
            changed += 1
        by_key[key]["review_status"] = status
        by_key[key]["review_notes"] = row.get("review_notes", "")
    save_jsonl(file, [by_key[k] for k in sorted(by_key)])
    return changed


def approved_queries(qa, config, strict=True, variants=PARAPHRASE_VARIANTS):
    rows = read_jsonl(config["generated_path"])
    base = {q["question_id"]: q for q in qa}
    seen = set()
    out = {}
    for row in rows:
        key = (int(row["question_id"]), row["variant"])
        if key in seen:
            raise ValueError(f"Chave duplicada nas paráfrases: {key}")
        seen.add(key)
        if key[0] not in base or key[1] not in PARAPHRASE_VARIANTS:
            raise ValueError(f"ID/variante inesperado: {key}")
        if row["original"] != base[key[0]]["query"]:
            raise ValueError(f"Pergunta original divergente em {key}")
        if row.get("review_status") == "approved":
            if row.get("risk_flags") and "identical_to_original" in row["risk_flags"]:
                raise ValueError(f"Paráfrase idêntica não pode ser aprovada: {key}")
            out[key] = row["paraphrase"]
    missing = [(q["question_id"], v) for q in qa for v in variants if (q["question_id"], v) not in out]
    if missing and strict:
        raise ValueError(f"Paráfrases aprovadas incompletas: {len(missing)} de {len(qa)*len(variants)} ausentes. Exemplos: {missing[:5]}. Para análise parcial use --allow-partial.")
    return out
