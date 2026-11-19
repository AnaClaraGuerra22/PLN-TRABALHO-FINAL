"""Interface de linha de comando em etapas, executável: python -m pln_experiment.cli."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from .core import read_config, load_qa, load_chunks, diagnostic_stats, save_json, sha256, PARAPHRASE_VARIANTS


def parser():
    p = argparse.ArgumentParser(description="Experimento SPAmazon-QA: P0-P7 e reformulações por persona")
    p.add_argument("--config", default="configs/experiment.json", help="Arquivo de configuração JSON")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="Validar o benchmark e opcionalmente chunks")
    v.add_argument("--chunks", action="store_true", help="Validar também os chunks")
    e = sub.add_parser("export-chroma", help="Exportar documentos/metadados do ChromaDB do TCC em JSONL")
    e.add_argument("--db", required=True)
    e.add_argument("--collection", required=True)
    g = sub.add_parser("generate", help="Gerar paráfrases P5-P7 usando Ollama local")
    g.add_argument("--limit", type=int, help="Apenas as primeiras N questões, para piloto")
    g.add_argument("--ids", type=int, nargs="+", help="IDs exatos para gerar/regenerar sem mexer nas outras perguntas")
    g.add_argument("--force", action="store_true", help="Regenerar e zerar revisão para IDs selecionados")
    g.add_argument("--variants", nargs="+", default=list(PARAPHRASE_VARIANTS), choices=PARAPHRASE_VARIANTS)
    sub.add_parser("review-export", help="Exportar CSV de aprovação manual das paráfrases")
    sub.add_parser("review-import", help="Importar decisões approved/rejected/pending do CSV")
    b = sub.add_parser("build", help="Indexar P0-P4 em ChromaDB separado")
    b.add_argument("--variants", nargs="+", default=["P0", "P1", "P2", "P3", "P4"], choices=["P0", "P1", "P2", "P3", "P4"])
    b.add_argument("--replace", action="store_true", help="Sobrescrever coleções derivadas existentes")
    r = sub.add_parser("retrieve", help="Recuperar Top-10 com as variantes solicitadas")
    r.add_argument("--variants", nargs="+", default=[f"P{i}" for i in range(8)], choices=[f"P{i}" for i in range(8)])
    r.add_argument("--allow-partial", action="store_true", help="Piloto: usar apenas paráfrases aprovadas, com cobertura explícita")
    sub.add_parser("analyze", help="Calcular métricas e contrastes pareados a partir dos rankings")
    vd = sub.add_parser("vector-diagnostics", help="Medir tokens e deslocamento vetorial das consultas")
    vd.add_argument("--variants", nargs="+", default=[f"P{i}" for i in range(8)], choices=[f"P{i}" for i in range(8)])
    vd.add_argument("--allow-partial", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = read_config(args.config)
    qa = load_qa(cfg["qa_path"], cfg.get("expected_qa_count", 130))
    base = Path(cfg["root_path"])
    if args.command == "validate":
        result = {"qa_path": cfg["qa_path"], "qa_sha256": sha256(cfg["qa_path"]), **diagnostic_stats(qa)}
        if args.chunks:
            chunks = load_chunks(cfg["chunks_path"])
            result.update({"chunks_count": len(chunks), "chunks_sha256": sha256(cfg["chunks_path"]),
                           "chunks_unique_chapters": len({x["capitulo_id"] for x in chunks}),
                           "qa_targets_absent_in_chunks": sorted({x["target_id"] for x in qa} - {x["capitulo_id"] for x in chunks})})
            if result["qa_targets_absent_in_chunks"]:
                raise ValueError(f"Faltam capítulos do QA nos chunks: {result['qa_targets_absent_in_chunks']}")
        save_json(base/"results/runs/validation.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "export-chroma":
        from .retrieval import export_original_chroma
        n = export_original_chroma(args.db, args.collection, cfg["chunks_path"])
        print(f"Exportados {n} chunks para {cfg['chunks_path']}; configure p0_source=original para reutilizar a coleção original.")
    elif args.command == "generate":
        from .paraphrases import generate
        if args.ids and args.limit:
            raise ValueError("Use --ids ou --limit, não ambos")
        print(f"Novas paráfrases geradas: {generate(qa, cfg, limit=args.limit, force=args.force, variants=args.variants, ids=args.ids)}")
    elif args.command == "review-export":
        from .paraphrases import export_review
        n = export_review(qa, cfg)
        print(f"{n} linhas na planilha de revisão: {cfg['review_csv']}")
    elif args.command == "review-import":
        from .paraphrases import import_review
        n = import_review(cfg)
        print(f"Decisões de revisão atualizadas: {n}")
    elif args.command == "build":
        from .retrieval import build_indices
        build_indices(cfg, args.variants, replace=args.replace)
    elif args.command == "retrieve":
        from .paraphrases import approved_queries
        from .retrieval import retrieve
        # Se não analisar P5-P7, não exija paráfrases.
        selected = [v for v in args.variants if v in PARAPHRASE_VARIANTS]
        approved = approved_queries(qa, cfg, strict=not args.allow_partial, variants=selected) if selected else {}
        retrieve(cfg, qa, approved, variants=args.variants, allow_partial=args.allow_partial)
    elif args.command == "analyze":
        from .analysis import analyze
        summary = analyze(cfg)
        for s in summary:
            if s["stratum"] == "all":
                print(f"{s['variant']}: n={s['n']} Hit@5={s['chapter_hit@5']} MRR@10={s['mrr@10']}")
    elif args.command == "vector-diagnostics":
        from .vector_diagnostics import compute_vector_diagnostics
        compute_vector_diagnostics(cfg, qa, variants=args.variants, allow_partial=args.allow_partial)

if __name__ == "__main__":
    main()
