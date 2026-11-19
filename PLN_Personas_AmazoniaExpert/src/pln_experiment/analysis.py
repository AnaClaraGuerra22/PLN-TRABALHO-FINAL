"""Métricas por capítulo e análises pareadas, sem inventar rótulos em nível de chunk."""
from __future__ import annotations
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from .core import save_csv, read_csv, read_jsonl

KS = (1, 3, 5, 10)


def question_metric(ranks, target_id, ks=KS):
    """Hit@k e MRR@10 por capítulo. Usa posição absoluta do primeiro chunk-alvo."""
    ordered = sorted(ranks, key=lambda r: int(r["rank"]))
    first = next((int(r["rank"]) for r in ordered if r["chapter_id"] == target_id), None)
    out = {f"chapter_hit@{k}": int(first is not None and first <= k) for k in ks}
    out["first_hit_rank"] = first if first is not None else ""
    out["mrr@10"] = 1.0 / first if first is not None and first <= 10 else 0.0
    return out


def mean(values):
    values = list(values)
    return sum(values)/len(values) if values else float("nan")


def _boots_ci(deltas, seed=42, samples=2000):
    if not deltas:
        return "", ""
    rng = random.Random(seed)
    n = len(deltas)
    distribution = sorted(sum(rng.choices(deltas, k=n))/n for _ in range(samples))
    return distribution[int(.025 * samples)], distribution[min(samples-1, int(.975*samples))]


def _round(x):
    return round(float(x), 5) if x != "" and math.isfinite(float(x)) else ""


def analyze(config):
    raw_path = Path(config["root_path"])/"results/raw/rankings.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Rode retrieve primeiro: {raw_path}")
    raw = read_csv(raw_path)
    grouped = defaultdict(list)
    for row in raw:
        grouped[(int(row["question_id"]), row["variant"])].append(row)
    if not grouped:
        raise ValueError("Rankings vazios")
    questions = []
    lookup_rank = {}
    for (qid, v), ranked in sorted(grouped.items()):
        base = ranked[0]
        metrics = question_metric(ranked, base["target_id"])
        item = {"question_id": qid, "variant": v, "type": base["type"], "difficulty": base["difficulty"],
                "target_id": base["target_id"], "query_text": base["query_text"], **metrics}
        questions.append(item)
        lookup_rank[(qid, v)] = ranked
    by_variant = defaultdict(dict)
    for q in questions:
        by_variant[q["variant"]][q["question_id"]] = q
    metrics_to_report = [f"chapter_hit@{k}" for k in KS] + ["mrr@10"]
    summary = []
    for variant, recs in sorted(by_variant.items()):
        for group_by in ("all", "type", "difficulty"):
            groups = {"overall": list(recs.values())} if group_by == "all" else defaultdict(list)
            if group_by != "all":
                for q in recs.values():
                    groups[q[group_by]].append(q)
            for group_name, items in sorted(groups.items()):
                row = {"variant": variant, "stratum": group_by, "group": group_name, "n": len(items)}
                for m in metrics_to_report:
                    row[m] = _round(mean(float(q[m]) for q in items))
                summary.append(row)
    # Comparações sempre feitas sobre mesmos question_id, mesmo quando o experimento é parcial.
    paired = []
    for v in sorted(by_variant):
        if v == "P0":
            continue
        refs = [("P0", "versus_p0")]
        if v in ("P2", "P3", "P4"):
            refs.append(("P1", "versus_p1"))
        if v == "P7":
            refs.append(("P6", "versus_leigo"))
        for ref, contrast_name in refs:
            common = sorted(set(by_variant[v]) & set(by_variant[ref]))
            for metric in metrics_to_report:
                deltas = [float(by_variant[v][id][metric]) - float(by_variant[ref][id][metric]) for id in common]
                ci_l, ci_u = _boots_ci(deltas, seed=config.get("seed", 42))
                paired.append({"variant": v, "reference": ref, "contrast": contrast_name, "metric": metric,
                               "n_paired": len(common), "mean_delta": _round(mean(deltas)),
                               "bootstrap_ci_95_low": _round(ci_l), "bootstrap_ci_95_high": _round(ci_u),
                               "wins": sum(x > 1e-10 for x in deltas), "ties": sum(abs(x) <= 1e-10 for x in deltas),
                               "losses": sum(x < -1e-10 for x in deltas)})
    overlap = []
    for qid in sorted({qid for qid, _ in grouped}):
        vset = {v for (id, v) in grouped if id == qid}
        for v in sorted(vset - {"P0"}):
            if (qid, "P0") not in lookup_rank:
                continue
            orig = {r["chunk_id"] for r in lookup_rank[(qid,"P0")][:10]}
            current = {r["chunk_id"] for r in lookup_rank[(qid,v)][:10]}
            overlap.append({"question_id": qid, "variant": v, "intersect_top10": len(orig & current),
                            "jaccard_top10": _round(len(orig & current) / len(orig | current)) if orig|current else "",
                            "rank_first_hit_p0": by_variant["P0"][qid]["first_hit_rank"],
                            "rank_first_hit_variant": by_variant[v][qid]["first_hit_rank"]})
    # Casos P6 vs P7 mostram wins/losses específicos das duas personas.
    cases = []
    for qid in sorted(set(by_variant.get("P6", {})) & set(by_variant.get("P7", {}))):
        a, b = by_variant["P6"][qid], by_variant["P7"][qid]
        diff = float(b["mrr@10"]) - float(a["mrr@10"])
        cases.append({"question_id": qid, "delta_mrr_p7_minus_p6": _round(diff),
                      "p6_mrr": a["mrr@10"], "p7_mrr": b["mrr@10"],
                      "p6_hit5": a["chapter_hit@5"], "p7_hit5": b["chapter_hit@5"],
                      "p6_first_rank": a["first_hit_rank"], "p7_first_rank": b["first_hit_rank"],
                      "p6_question": a["query_text"], "p7_question": b["query_text"],
                      "case": "P7_better" if diff>0 else "P6_better" if diff<0 else "tie"})
    cases.sort(key=lambda x: -abs(x["delta_mrr_p7_minus_p6"]))
    # Caracterização lexical, NÃO validando equivalência semântica por similaridade superficial.
    original = {(int(x["question_id"]), x["variant"]): x for x in read_jsonl(config["generated_path"])}
    linguistic = []
    for key, p in sorted(original.items()):
        a = p["original"].lower()
        b = p["paraphrase"].lower()
        tok = lambda s: re.findall(r"[a-z0-9]+", s)
        ta,tb=tok(a),tok(b)
        sa,sb = set(ta),set(tb)
        linguistic.append({"question_id": p["question_id"], "variant": p["variant"],
                           "review_status": p.get("review_status", "pending"),
                           "n_tokens_original": len(ta), "n_tokens_paraphrase": len(tb),
                           "delta_tokens": len(tb)-len(ta), "lexical_jaccard": _round(len(sa&sb)/len(sa|sb)) if sa|sb else "",
                           "n_characters_original":len(p["original"]), "n_characters_paraphrase":len(p["paraphrase"]),
                           "risk_flags": ";".join(p.get("risk_flags", []))})
    base = Path(config["root_path"])/"results/metrics"
    save_csv(base/"question_metrics.csv", questions)
    save_csv(base/"summary.csv", summary)
    save_csv(base/"paired_deltas.csv", paired)
    save_csv(base/"top10_overlap.csv", overlap)
    save_csv(base/"persona_cases.csv", cases)
    save_csv(base/"linguistic_stats.csv", linguistic)
    _plot(config, summary)
    print(f"Analisados {len(grouped)} pares questão-variante. Arquivos salvos em {base}")
    return summary


def _plot(config, summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib ausente; tabelas CSV foram geradas, sem figuras.")
        return
    rows = [r for r in summary if r["stratum"] == "all"]
    if not rows:
        return
    for metric, title, file in (("chapter_hit@5","Chapter Hit@5 por configuração","chapter_hit5.png"),
                                ("mrr@10","MRR@10 por configuração","mrr10.png")):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        vals = [float(x[metric]) for x in rows]
        ax.bar([x["variant"] for x in rows], vals)
        ax.set(title=title, ylabel="Média (0 a 1)", xlabel="Configuração", ylim=(0,1))
        ax.grid(axis="y", alpha=.2)
        for i,v in enumerate(vals):
            ax.text(i,min(0.99,v+.02),f"{v:.3f}",ha="center",fontsize=8)
        fig.tight_layout()
        out = Path(config["root_path"])/"results/figures"/file
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)
