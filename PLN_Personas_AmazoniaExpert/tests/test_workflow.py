import csv
import json
from pathlib import Path
import pytest
from pln_experiment.paraphrases import generate, export_review, import_review, approved_queries
from pln_experiment.core import read_jsonl, read_csv, save_csv, save_jsonl
from pln_experiment.analysis import analyze


def config(tmp_path):
    (tmp_path/'results'/'raw').mkdir(parents=True)
    (tmp_path/'results'/'runs').mkdir(parents=True)
    return {"root_path": str(tmp_path), "generated_path":str(tmp_path/'paraphrases.jsonl'),
            "review_csv":str(tmp_path/'review.csv'), "seed": 42,
            "ollama_model":"mock:3b", "ollama_seed":42, "ollama_temperature":0}


def qa():
    return [{"question_id": 1, "query":"How much carbon is in the Amazon forest and the soil?", "type":"Direct",
             "difficulty":"Hard", "target_id":"chapter_06"}]


def test_paraphrase_review_and_no_fallback(monkeypatch, tmp_path):
    cfg=config(tmp_path)
    monkeypatch.setattr('pln_experiment.paraphrases.ollama_paraphrase',
                        lambda original, v, c: f"For the {v} phrasing, {original.lower()}")
    assert generate(qa(),cfg) == 3
    assert generate(qa(),cfg) == 0  # Retomada idempotente.
    assert export_review(qa(),cfg) == 3
    rows=read_csv(cfg['review_csv'])
    assert [r['variant'] for r in rows] == ['P5','P6','P7']
    rows[0]['review_status']='approved'
    rows[1]['review_status']='approved'
    rows[2]['review_status']='rejected'
    save_csv(cfg['review_csv'],rows)
    assert import_review(cfg) == 3
    assert len(approved_queries(qa(),cfg,strict=False)) == 2
    with pytest.raises(ValueError,match='incompletas'):
        approved_queries(qa(),cfg,strict=True)
    rows[0]['paraphrase']='alterada ilegalmente'
    save_csv(cfg['review_csv'],rows)
    with pytest.raises(ValueError,match='modificada'):
        import_review(cfg)


def test_analysis_pairing_and_empty_chapter_hits(tmp_path):
    cfg=config(tmp_path)
    # Teste sintético isolado, nunca resultado científico do SPAmazon-QA.
    records=[]
    for qid in (1,2):
        for v in ('P0','P6','P7'):
            for rank in (1,2,3):
                cid=f'{qid}_{v}_{rank}'
                chap='chapter_06' if ((v=='P0' and rank==2) or (v=='P6' and rank==1) or (v=='P7' and rank==3)) else 'chapter_05'
                records.append({"question_id":qid,"variant":v,"query_text":"mock query", "type":"Direct",
                                "difficulty":"Hard", "target_id":"chapter_06", "rank":rank,"chunk_id":cid,
                                "chapter_id":chap,"chapter_original":"Capítulo 6","distance":.1,"hit":int(chap=='chapter_06')})
    save_csv(tmp_path/'results/raw/rankings.csv',records)
    save_jsonl(cfg['generated_path'],[])
    summary=analyze(cfg)
    rows=[x for x in summary if x['stratum']=='all']
    assert {x['variant'] for x in rows} == {'P0','P6','P7'}
    assert next(x for x in rows if x['variant']=='P6')['mrr@10'] == 1.0
    pair=read_csv(tmp_path/'results/metrics/paired_deltas.csv')
    contrast=next(x for x in pair if x['variant']=='P7' and x['reference']=='P6' and x['metric']=='mrr@10')
    assert contrast['n_paired']=='2'
    assert float(contrast['mean_delta'])<0
    assert len(read_csv(tmp_path/'results/metrics/persona_cases.csv')) == 2
