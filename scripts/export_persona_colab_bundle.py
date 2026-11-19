#!/usr/bin/env python3
"""Exporta prompts congelados do piloto de personas para inferência remota.
Não executa o modelo, não usa API e não altera os resultados anteriores.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts" / "run_persona_rag_pilot_v2.py"
DEFAULT_OUT = ROOT / "results" / "personas_gpt6" / "pln_persona_colab_inputs.zip"

def checksum(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def main() -> None:
    p = argparse.ArgumentParser(description="Exportar prompts P0/P5/P6/P7 para Colab")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--ids", default="all", help="all ou IDs candidatos, ex.: 1,2")
    a = p.parse_args()
    if not SOURCE.is_file():
        raise SystemExit(f"Gerador V2 ausente: {SOURCE}")
    spec = importlib.util.spec_from_file_location("pln_persona_v2", SOURCE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    args = m.parser().parse_args(["preflight", "--ids", a.ids])
    plan, meta, _ = m.prepare(args)
    if not plan:
        raise SystemExit("Nenhum prompt foi selecionado")
    keys = [(r["id_questao"], r["variant"]) for r in plan]
    if len(keys) != len(set(keys)):
        raise SystemExit("Questões-variantes repetidas")
    for r in plan:
        if m.sha256_text(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"Hash inválido Q{r['id_questao']}/{r['variant']}")
    payload = ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in plan) + "\n").encode("utf-8")
    params = dict(meta["generation_parameters"])
    params.update(m.runtime_from_args(args))
    # O backend CUDA muda, mas o modelo, os textos e os parâmetros de amostragem são preservados.
    manifest = {
        "export_schema": "spamazon-persona-prompts-colab-v1",
        "source_protocol": m.PROTOCOL,
        "selected_ids": meta["selected_ids"],
        "n_tasks": len(plan),
        "n_original_chunks": meta["n_original_chunks"],
        "prompt_template_sha256": meta["prompt_template_sha256"],
        "selected_audit_sha256": meta["selected_audit_sha256"],
        "input_sha256": meta["input_sha256"],
        "params_source": params,
        "prompts_jsonl_sha256": checksum(payload),
        "limitation": "Paráfrases com parecer automatizado favorável, sem validação humana",
        "privacy_note": "Os prompts incluem trechos originais do corpus, perguntas e gabaritos; revisão antes de compartilhar fora do projeto",
    }
    out = a.out.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"Arquivo existente (não sobrescrever): {out}")
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr("prompts.jsonl", payload)
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"OK: {len(plan)} prompts de {len(meta['selected_ids'])} questões")
    print(f"Pacote: {out}")
    print(f"SHA256 prompts: {manifest['prompts_jsonl_sha256']}")
    print("Não houve geração nem alteração dos resultados históricos.")

if __name__ == '__main__':
    main()
