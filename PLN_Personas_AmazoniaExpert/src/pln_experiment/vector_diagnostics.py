"""RQ3: variação de tokens e deslocamento vetorial das consultas (não é juiz semântico)."""
from pathlib import Path
from .core import apply_preprocess, save_csv
from .paraphrases import approved_queries


def compute_vector_diagnostics(config, qa, variants=None, allow_partial=False):
    import numpy as np
    from .retrieval import _encoder
    if variants is None:
        variants = tuple(f"P{x}" for x in range(8))
    embeddings_model = _encoder(config)
    tokenizer = getattr(embeddings_model, "tokenizer", None)
    if tokenizer is None:
        tokenizer = getattr(embeddings_model._first_module(), "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Tokenizer do SentenceTransformer indisponível; confira a versão do encoder")
    max_len = int(embeddings_model.max_seq_length)
    selected_persona = [v for v in variants if v in ("P5","P6","P7")]
    approved = approved_queries(qa, config, strict=not allow_partial, variants=selected_persona) if selected_persona else {}
    lookup = {}
    for q in qa:
        lookup[(q["question_id"],"P0")] = q["query"]
        for v in variants:
            if v in ("P0",):
                continue
            if v in ("P1","P2","P3","P4"):
                lookup[(q["question_id"],v)] = apply_preprocess(q["query"], v)
            elif (q["question_id"],v) in approved:
                lookup[(q["question_id"],v)] = approved[(q["question_id"],v)]
    keys = list(sorted(lookup))
    rows = []
    vectors = {}
    for start in range(0, len(keys), config["batch_size"]):
        block = keys[start:start+config["batch_size"]]
        strings = [lookup[k] for k in block]
        vec = embeddings_model.encode(strings, normalize_embeddings=False, show_progress_bar=False)
        lengths = [len(x) for x in tokenizer(strings, add_special_tokens=True, truncation=False)["input_ids"]]
        for key, vector, n_tokens in zip(block, vec, lengths):
            vectors[key] = vector
            rows.append({"question_id":key[0],"variant":key[1], "token_count_before_truncation":n_tokens,
                         "token_count_used": min(n_tokens,max_len), "max_sequence_length":max_len,
                         "truncated":int(n_tokens>max_len), "query_text":lookup[key]})
    for row in rows:
        key = (row["question_id"],row["variant"])
        base = vectors[(row["question_id"],"P0")]
        other = vectors[key]
        denom = float(np.linalg.norm(base) * np.linalg.norm(other))
        row["cosine_with_p0"] = round(float(np.dot(base,other))/denom,6) if denom else ""
        row["l2_with_p0"] = round(float(np.linalg.norm(base-other)),6)
    out=Path(config["root_path"])/"results/metrics/query_embedding_drift.csv"
    save_csv(out,rows)
    print(f"Diagnóstico vetorial criado: {out} ({len(rows)} linhas)")
    return rows
