#!/usr/bin/env python3
"""Piloto V2 de respostas RAG P0/P5/P6/P7, isolado da versão histórica V1.

O V2 usa chama direta llama_cpp, BOS unico, limite curto de geracao e streaming
para inspeção da qualidade e diagnostico de desempenho. Nao comparavel diretamente
com V1 sem declarar os protocolos diferentes.
Nenhuma chamada a Groq, nenhuma alteracao do ChromaDB ou SPAmazon-QA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("P0", "P5", "P6", "P7")
COLUMNS = {"P0": "P0_original", "P5": "P5_neutra_GPT6", "P6": "P6_leigo_GPT6", "P7": "P7_cientista_GPT6"}
PROTOCOL = "spamazon-persona-rag-pilot-v2-cpu"
SEED = 42
TEMPERATURE = 0.1
MAX_TOKENS = 384
N_CTX = 4096
N_GPU_LAYERS = 0
N_THREADS = 8
N_BATCH = 128
PROGRESS_EVERY = 32
REPEAT_PENALTY = 1.15
TOP_P = 0.9
TOP_K = 40
STOP = ["</s>", "Question:", "[INST]"]

# Template do gerador histórico, EXCETO pela remoção de <s> inicial para evitar BOS duplicado.
PROMPT_TEMPLATE = '<s>[INST] You are a highly qualified scientific assistant specializing in the sustainable development of the Amazon. \nYour task is to answer the question primarily based on the provided context from the Science Panel for the Amazon (SPA) reports. \n\nStrict Rules you MUST follow:\n1. Direct Answer: Answer exactly what is asked. You may use your internal scientific expertise to complement the information, but do not contradict the context.\n2. Conciseness: Keep your answer between 1 to 3 short paragraphs. \n3. No Filler Words: DO NOT use conversational fillers like "Based on the provided text...", "According to the context...", or "In conclusion...". State the facts directly.\n\nContext extracted from SPA reports:\n{context}\n\nQuestion: {question}\nScientific Answer: [/INST]'
# O runtime llama_cpp insere BOS, portanto o prompt textual nao o repete.
PROMPT_TEMPLATE = PROMPT_TEMPLATE.removeprefix("<s>")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def csv_rows(path: Path, fields: set[str]) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        first_line = f.readline()
        f.seek(0)
        delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: colunas ausentes: {sorted(missing)}")
        return list(reader)


def qa_records(path: Path) -> dict[int, dict]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or len(records) != 130:
        raise ValueError("SPAmazon-QA.json: esperados 130 registros")
    lookup = {}
    for item in records:
        qid = int(item["id_questao"])
        if qid in lookup:
            raise ValueError(f"ID duplicado no QA: {qid}")
        question = item["conjunto_curado"]["pergunta"]
        answer = item["conjunto_curado"]["resposta_esperada"]
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Q{qid}: pergunta ou gabarito vazio")
        lookup[qid] = item
    if set(lookup) != set(range(1, 131)):
        raise ValueError("SPAmazon-QA: IDs esperados 1..130")
    return lookup


def read_paraphrases(path: Path, qa: dict[int, dict]) -> dict[int, dict]:
    rows = csv_rows(path, {"id_questao", "capitulo", *COLUMNS.values()})
    if len(rows) != 130:
        raise ValueError(f"CSV de paráfrases: esperados 130 registros; encontrados {len(rows)}")
    result = {}
    for row in rows:
        qid = int(row["id_questao"])
        if qid not in qa or qid in result:
            raise ValueError(f"CSV de paráfrases: ID ausente/duplicado Q{qid}")
        if row["P0_original"] != qa[qid]["conjunto_curado"]["pergunta"]:
            raise ValueError(f"Q{qid}: P0 difere de SPAmazon-QA")
        if any(not row[c].strip() for c in COLUMNS.values()):
            raise ValueError(f"Q{qid}: há pergunta vazia")
        result[qid] = row
    return result


def read_candidates(path: Path) -> list[int]:
    rows = csv_rows(path, {"id_questao"})
    ids = [int(r["id_questao"]) for r in rows]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Arquivo de trios favoráveis contém ID duplicado ou está vazio")
    return sorted(ids)


def selected_ids(selection: str, candidates: list[int]) -> list[int]:
    if selection.lower() == "all":
        return candidates
    try:
        ids = sorted({int(v.strip()) for v in selection.split(",") if v.strip()})
    except ValueError as e:
        raise ValueError("--ids precisa conter inteiros separados por vírgula ou all") from e
    if not ids or not set(ids).issubset(candidates):
        raise ValueError(f"IDs não constam da lista de trios favoráveis: {sorted(set(ids)-set(candidates))}")
    return ids


def validate_audit(path: Path, paraphrases: dict[int, dict], ids: list[int]) -> str:
    rows = csv_rows(path, {"id_questao", "variant", "original", "paraphrase", "parecer_automatico", "n_julgamentos", "approved"})
    if len(rows) != 390:
        raise ValueError(f"Auditoria: esperados 390 registros; encontrados {len(rows)}")
    lookup = {}
    for row in rows:
        key = (int(row["id_questao"]), row["variant"])
        if key in lookup:
            raise ValueError(f"Auditoria duplicada: {key}")
        lookup[key] = row
    selected_evidence = []
    for qid in ids:
        for variant in VARIANTS[1:]:
            row = lookup.get((qid, variant))
            if row is None:
                raise ValueError(f"Ausente auditoria Q{qid}/{variant}")
            source = paraphrases[qid]
            if row["original"] != source[COLUMNS["P0"]] or row["paraphrase"] != source[COLUMNS[variant]]:
                raise ValueError(f"Q{qid}/{variant}: texto da auditoria difere do CSV")
            if row["parecer_automatico"] != "FAVORAVEL_AUTO" or int(row["n_julgamentos"]) != 2:
                raise ValueError(f"Q{qid}/{variant}: não possui 2 pareceres favoráveis automáticos")
            if str(row["approved"]).strip().lower() in ("1", "true"):
                raise ValueError("Este protocolo é apenas para trios de auditoria automática, não confundir com revisão humana")
            selected_evidence.append({k: row.get(k, "") for k in (
                "id_questao", "variant", "original", "paraphrase", "parecer_automatico",
                "n_julgamentos", "approved", "hash_entrada")})
    return sha256_text(json.dumps(selected_evidence, ensure_ascii=False, sort_keys=True))


def read_rankings(paths: dict[str, Path], ids: list[int]) -> dict[tuple[int, str], list[dict]]:
    result: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for name, variants in (("p0_ranks", {"P0"}), ("p5_ranks", {"P5"}), ("p67_ranks", {"P6", "P7"})):
        rows = csv_rows(paths[name], {"id_questao", "variant", "rank", "chunk_id"})
        for row in rows:
            v = row["variant"]
            if v not in variants:
                if name == "p0_ranks":
                    continue  # Histórico controlado também contém P1..P4.
                raise ValueError(f"{paths[name]}: variante inesperada {v}")
            qid = int(row["id_questao"])
            if qid in ids:
                result[(qid, v)].append(row)
    for qid in ids:
        for variant in VARIANTS:
            key = qid, variant
            rows = result.get(key, [])
            ranks = sorted(int(r["rank"]) for r in rows)
            if ranks != list(range(1, 11)):
                raise ValueError(f"Q{qid}/{variant}: Top-10 inválido (ranks={ranks})")
            if any(not str(r["chunk_id"]).strip() for r in rows):
                raise ValueError(f"Q{qid}/{variant}: chunk_id vazio")
            result[key] = sorted(rows, key=lambda r: int(r["rank"]))
    return result


def read_p0_chunks(path: Path, needed: set[str], expected_chunks: int) -> tuple[dict[str, dict], int]:
    chunks = {}
    seen = set()
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = str(rec["chunk_id"])
            if cid in seen:
                raise ValueError(f"P0 contém chunk duplicado: {cid}")
            seen.add(cid)
            count += 1
            if cid in needed:
                doc = rec["document"]
                if not isinstance(doc, str) or not doc.strip():
                    raise ValueError(f"Chunk {cid}: texto original vazio")
                chunks[cid] = {"document": doc, "metadata": rec.get("metadata", {})}
    if expected_chunks and count != expected_chunks:
        raise ValueError(f"Corpus P0 contém {count} chunks, esperados {expected_chunks}")
    if missing := needed - set(chunks):
        raise ValueError(f"Chunks dos Top-5 não encontrados no corpus original: {sorted(missing)[:12]}")
    return chunks, count


def files_from_args(args) -> dict[str, Path]:
    return {k: Path(getattr(args, k)).expanduser().resolve() for k in (
        "qa", "paraphrases", "audit", "triads", "p0_ranks", "p5_ranks", "p67_ranks", "p0_chunks")}


def prepare(args) -> tuple[list[dict], dict, dict[str, Path]]:
    paths = files_from_args(args)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Arquivos locais obrigatórios ausentes:\n" + "\n".join(missing))
    qa = qa_records(paths["qa"])
    paraphrases = read_paraphrases(paths["paraphrases"], qa)
    candidates = read_candidates(paths["triads"])
    ids = selected_ids(args.ids, candidates)
    selected_audit_sha = validate_audit(paths["audit"], paraphrases, ids)
    rankings = read_rankings(paths, ids)
    needed = {r["chunk_id"] for (qid, v), group in rankings.items() for r in group[:5]}
    chunks, count = read_p0_chunks(paths["p0_chunks"], needed, args.expect_chunks)
    plan = []
    for qid in ids:
        qa_record = qa[qid]
        source = paraphrases[qid]
        for variant in VARIANTS:
            ranks = rankings[(qid, variant)][:5]
            context = "\n\n".join(f'[Trecho {index}]: {chunks[row["chunk_id"]]["document"]}' for index, row in enumerate(ranks, 1))
            question = source[COLUMNS[variant]]
            prompt = PROMPT_TEMPLATE.format(context=context, question=question)
            plan.append({
                "id_questao": qid, "variant": variant,
                "pergunta": question,
                "pergunta_original": source[COLUMNS["P0"]],
                "gabarito": qa_record["conjunto_curado"]["resposta_esperada"],
                "capitulo_alvo": qa_record["metadados_pergunta"].get("capitulo_alvo", ""),
                "tipo": qa_record["metadados_pergunta"].get("tipo", ""),
                "dificuldade": qa_record["metadados_pergunta"].get("dificuldade", ""),
                "chunk_ids_top5": [row["chunk_id"] for row in ranks],
                "sources_top5": [str(chunks[row["chunk_id"]]["metadata"].get("source", "")) for row in ranks],
                "context_sha256": sha256_text(context),
                "prompt_sha256": sha256_text(prompt),
                "prompt": prompt,
            })
    meta = {"protocol": PROTOCOL, "selected_ids": ids, "candidate_ids_count": len(candidates),
            "n_original_chunks": count, "n_generation_tasks": len(plan),
            "input_sha256": {key: sha256_file(path) for key, path in paths.items() if key not in ("audit", "triads")},
            "selected_audit_sha256": selected_audit_sha,
            "input_paths": {key: str(path) for key, path in paths.items()},
            "prompt_template_sha256": sha256_text(PROMPT_TEMPLATE),
            "generation_parameters": {"seed": SEED, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                                      "n_ctx": N_CTX, "n_gpu_layers": N_GPU_LAYERS,
                                      "repeat_penalty": REPEAT_PENALTY, "top_p": TOP_P, "top_k": TOP_K, "stop": STOP},
            "audit_limit": "Somente parecer FAVORAVEL_AUTO, não equivalência aprovada por humano.",
            "retrieval": "P0 histórico, P5/P6/P7 rankings congelados; Top-5 com textos ORIGINAIS P0 por variante."}
    return plan, meta, paths


def model_identity(model: Path) -> dict:
    st = model.stat()
    return {"path": str(model.resolve()), "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def read_outputs(path: Path, plan: list[dict]) -> list[dict]:
    if not path.is_file():
        return []
    known = {(r["id_questao"], r["variant"]): r for r in plan}
    found = set()
    results = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Cache de respostas inválido na linha {line_no}; preserve e investigue") from exc
            key = (int(rec["id_questao"]), rec["variant"])
            if key not in known or key in found:
                raise ValueError(f"Cache contém combinação inválida/duplicada: {key}")
            expected = known[key]
            if rec.get("prompt_sha256") != expected["prompt_sha256"] or rec.get("context_sha256") != expected["context_sha256"] or rec.get("protocol") != PROTOCOL or rec.get("seed") != SEED:
                raise ValueError(f"Cache incompatível com inputs atuais: {key}")
            if not isinstance(rec.get("resposta_rag"), str) or not rec["resposta_rag"].strip():
                raise ValueError(f"Resposta vazia em {key}")
            found.add(key)
            results.append(rec)
    return results


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".answers_", suffix=".csv", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: (int(r["id_questao"]), VARIANTS.index(r["variant"]))))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def checkpoint_append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def generate_completion(client, prompt: str, runtime: dict) -> tuple[str, dict]:
    """Completa por streaming. Jamais salva texto parcial como resposta concluida."""
    if hasattr(client, "reset"):
        client.reset()
    if hasattr(client, "set_seed"):
        client.set_seed(SEED)
    if not hasattr(client, "tokenize"):
        raise RuntimeError("Backend sem tokenizador; nao e seguro ignorar limite de contexto")
    prompt_tokens = len(client.tokenize(prompt.encode("utf-8"), add_bos=True))
    budget = runtime["n_ctx"] - prompt_tokens - 8
    if budget < runtime["max_tokens"]:
        raise ValueError(
            f"Prompt com {prompt_tokens} tokens e n_ctx={runtime['n_ctx']}: "
            f"sem espaco para max_tokens={runtime['max_tokens']}. "
            "Nao truncar chunks; use outro --outdir e --n-ctx adequado."
        )
    print(f"  Prompt={prompt_tokens} tokens; limite_resposta={runtime['max_tokens']}; iniciando processamento...", flush=True)
    started = time.monotonic()
    fragments = []
    n_fragments = 0
    finish_reason = None
    iterator = client.create_completion(
        prompt=prompt, max_tokens=runtime["max_tokens"], temperature=TEMPERATURE,
        top_p=TOP_P, top_k=TOP_K, repeat_penalty=REPEAT_PENALTY,
        stop=STOP, seed=SEED, stream=True,
    )
    for chunk in iterator:
        choice = chunk["choices"][0]
        part = str(choice.get("text") or "")
        if part:
            fragments.append(part)
            n_fragments += 1
            if n_fragments == 1 or n_fragments % runtime["progress_every"] == 0:
                print(f"  Streaming: {n_fragments} fragmentos; {time.monotonic()-started:.1f}s", flush=True)
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
    response = "".join(fragments).strip()
    if not response:
        raise ValueError("ClimateChat produziu resposta vazia")
    elapsed = round(time.monotonic() - started, 3)
    print(f"  Completa: {n_fragments} fragmentos; {elapsed}s; finish_reason={finish_reason}", flush=True)
    return response, {"prompt_tokens": prompt_tokens, "stream_fragments": n_fragments,
                      "duration_seconds": elapsed, "finish_reason": finish_reason,
                      "quality_warning": "ATINGIU_LIMITE_TOKENS" if finish_reason == "length" else ""}


def runtime_from_args(args) -> dict:
    return {"n_ctx": args.n_ctx, "max_tokens": args.max_tokens,
            "n_gpu_layers": 0, "n_threads": args.n_threads,
            "n_batch": args.n_batch, "progress_every": args.progress_every,
            "use_mmap": True, "bos_strategy": "runtime_adds_one_BOS",
            "backend": "llama_cpp_direct_stream"}


def run_generate(args, plan: list[dict], meta: dict) -> None:
    if not args.ack_automatic_only:
        raise ValueError("Use --ack-automatic-only para reconhecer que a selecao e automatica e exploratoria")
    model = Path(args.model).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Modelo local ClimateChat nao encontrado: {model}")
    outdir = Path(args.outdir).expanduser().resolve()
    manifest_path = outdir / "manifest.json"
    output = outdir / "answers.jsonl"
    expected_manifest = {**meta, "model": model_identity(model)}
    if manifest_path.exists():
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, val in expected_manifest.items():
            if current.get(key) != val:
                raise ValueError(f"Manifesto incompatível: {key}; use outro --outdir")
    else:
        if outdir.exists() and any(outdir.iterdir()):
            raise FileExistsError(f"Saída ja contem arquivos, mas nao possui manifesto compativel: {outdir}")
        outdir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({**expected_manifest, "created_utc": now(),
            "python_version": platform.python_version()}, ensure_ascii=False, indent=2), encoding="utf-8")
    existing = read_outputs(output, plan)
    completed = {(int(r["id_questao"]), r["variant"]) for r in existing}
    pending = [r for r in plan if (r["id_questao"], r["variant"]) not in completed]
    if args.max_new is not None:
        pending = pending[:args.max_new]
    print(f"Planejadas={len(plan)}; existentes={len(existing)}; novas nesta execução={len(pending)}", flush=True)
    if not pending:
        write_csv_atomic(outdir / "answers.csv", existing)
        print("Nenhuma geração pendente")
        return
    from llama_cpp import Llama
    runtime = runtime_from_args(args)
    print("Carregando ClimateChat CPU: mmap habilitado; aguarde inicializacao", flush=True)
    llm = Llama(
        model_path=str(model), n_ctx=runtime["n_ctx"], n_gpu_layers=0,
        n_threads=runtime["n_threads"], n_threads_batch=runtime["n_threads"],
        n_batch=runtime["n_batch"], use_mmap=True, use_mlock=False,
        seed=SEED, verbose=False,
    )
    for task in pending:
        key = (task["id_questao"], task["variant"])
        print(f"Gerando Q{key[0]}/{key[1]} (seed={SEED})", flush=True)
        answer, diagnostics = generate_completion(llm, task["prompt"], runtime)
        record = {k: v for k, v in task.items() if k != "prompt"}
        record.update({"resposta_rag": answer, "response_sha256": sha256_text(answer),
                       "protocol": PROTOCOL, "seed": SEED, "generated_utc": now(),
                       "generation_diagnostics": diagnostics})
        checkpoint_append(output, record)
        existing.append(record)
        write_csv_atomic(outdir / "answers.csv", existing)
        print(f"Q{key[0]}/{key[1]} persistida em {output}", flush=True)
    print(f"Total persistido neste piloto: {len(existing)}/{len(plan)}")


def export_judge(args, plan: list[dict]) -> None:
    outdir = Path(args.outdir).expanduser().resolve()
    rows = read_outputs(outdir / "answers.jsonl", plan)
    if not rows:
        raise ValueError("Nenhuma resposta RAG salva para exportar")
    data = [{"id_questao": r["id_questao"], "variant": r["variant"], "pergunta": r["pergunta"],
             "gabarito": r["gabarito"], "resposta_rag": r["resposta_rag"],
             "prompt_sha256": r["prompt_sha256"], "status_auditoria": "FAVORAVEL_AUTO_NAO_HUMANO"} for r in rows]
    write_csv_atomic(outdir / "judge_inputs_PENDENTE.csv", data)
    print(f"Exportado arquivo para avaliação FUTURA, SEM atribuir notas: {outdir / 'judge_inputs_PENDENTE.csv'}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Piloto RAG de paráfrases P0/P5/P6/P7 - sem modificação de dados históricos")
    p.add_argument("command", choices=("preflight", "generate", "export-judge"))
    p.add_argument("--ids", default="all", help="all=20 trios favoráveis automáticos; ou IDs selecionados do arquivo")
    p.add_argument("--qa", type=Path, default=ROOT / "SPAmazon-QA.json")
    p.add_argument("--paraphrases", type=Path, default=ROOT / "results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv")
    p.add_argument("--audit", type=Path, default=ROOT / "results/personas_gpt6/auditoria_automatica_v1/auditoria_390.csv")
    p.add_argument("--triads", type=Path, default=ROOT / "results/personas_gpt6/auditoria_automatica_v1/trios_favoraveis_auto.csv")
    p.add_argument("--p0-ranks", type=Path, default=ROOT / "results/raw/controlled_rankings.csv")
    p.add_argument("--p5-ranks", type=Path, default=ROOT / "results/personas_gpt6/recuperacao_exploratoria_p5/todos_130/rankings.csv")
    p.add_argument("--p67-ranks", type=Path, default=ROOT / "results/personas_gpt6/recuperacao_exploratoria/todos_130/rankings.csv")
    p.add_argument("--p0-chunks", type=Path, default=ROOT / "data/reference/p0_chunks.jsonl")
    p.add_argument("--expect-chunks", type=int, default=6900, help="Contagem congelada do corpus do TCC (6900)")
    p.add_argument("--model", type=Path, default=Path(r"C:\TCCII\MODELO\ClimateChat.i1-Q4_K_M.gguf"))
    p.add_argument("--outdir", type=Path, default=ROOT / "results/personas_gpt6/geracao_rag_piloto_v2_cpu")
    p.add_argument("--max-new", type=int, default=None, help="Limitar novas respostas nesta execucao")
    p.add_argument("--n-ctx", type=int, default=N_CTX, help="Janela do contexto (padrão 4096)")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="Limite de resposta (padrao 384)")
    p.add_argument("--n-threads", type=int, default=N_THREADS, help="Threads CPU (padrao 8)")
    p.add_argument("--n-batch", type=int, default=N_BATCH, help="Batch de processamento (padrao 128)")
    p.add_argument("--progress-every", type=int, default=PROGRESS_EVERY, help="Mostrar progresso a cada N fragmentos")
    p.add_argument("--ack-automatic-only", action="store_true", help="Reconhecer que FAVORAVEL_AUTO não é validação humana")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.max_new is not None and args.max_new < 1:
        p.error("--max-new deve ser positivo")
    if args.n_ctx < 1024 or args.max_tokens < 1 or args.n_ctx <= args.max_tokens + 8:
        p.error("--n-ctx insuficiente para --max-tokens")
    if args.n_threads < 1 or args.n_batch < 1 or args.progress_every < 1:
        p.error("--n-threads, --n-batch e --progress-every devem ser positivos")
    # Congela os IDs do piloto na primeira geração. Se a auditoria avançar e
    # trios_favoraveis_auto.csv crescer, a retomada ainda usa a coorte original.
    if args.ids.lower() == "all" and args.command in ("generate", "export-judge"):
        previous = Path(args.outdir).expanduser() / "manifest.json"
        if previous.is_file():
            old_meta = json.loads(previous.read_text(encoding="utf-8"))
            saved_ids = old_meta.get("selected_ids")
            if not saved_ids or not all(isinstance(x, int) for x in saved_ids):
                raise ValueError("Manifesto anterior sem lista de IDs válida")
            args.ids = ",".join(map(str, saved_ids))
    plan, meta, _ = prepare(args)
    meta["generation_parameters"].update(runtime_from_args(args))
    if args.command == "preflight":
        for item in plan[:min(4, len(plan))]:
            print(f"Tamanho prompt Q{item['id_questao']}/{item['variant']}: {len(item['prompt'])} caracteres (contagem exata de tokens na geracao)")
    print(f"PREFLIGHT OK: {len(meta['selected_ids'])} questões, {len(plan)} condições; Top-5 usa corpus P0 original")
    print("AVISO: paráfrases aprovadas apenas automaticamente; piloto exploratório.")
    if args.command == "preflight":
        print("IDs:", ",".join(map(str, meta["selected_ids"])))
    elif args.command == "generate":
        run_generate(args, plan, meta)
    else:
        export_judge(args, plan)


if __name__ == "__main__":
    main()
