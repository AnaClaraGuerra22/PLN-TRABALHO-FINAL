import json
from pathlib import Path
import pytest
from pln_experiment.core import canonicalize_chapter, load_qa, apply_preprocess, load_chunks
from pln_experiment.analysis import question_metric
from pln_experiment.paraphrases import risks, build_prompt, approved_queries

@pytest.mark.parametrize('alias,expected', [
    ('Capítulo 1', 'chapter_01'),('Capítulo 34','chapter_34'),
    ('chapter_06','chapter_06'),('Capítulo CC2','cross_chapter_2'),
    ('CC2','cross_chapter_2'),('cc2','cross_chapter_2'),
    ('Capítulo Cross Chapter 2','cross_chapter_2'),
    ('Capítulo Cross Chapter 1','cross_chapter_1'),
    ('Capítulo Annex 1','annex_01'),('Capítulo Annex 2','annex_02')])
def test_chapters(alias, expected):
    assert canonicalize_chapter(alias) == expected

@pytest.mark.parametrize('invalid', ['Capítulo CC0','Capítulo 35','Capítulo 0','','foo'])
def test_invalid_chapter_fails(invalid):
    with pytest.raises(ValueError): canonicalize_chapter(invalid)

def test_preprocess_p0_p1():
    s = 'CO2 in Amazon: Does 150 Pg C matter?'
    assert apply_preprocess(s,'P0') == s
    assert apply_preprocess(s,'P1') == s.lower()

def test_preprocess_negation_p2_and_critical_tokens_p4():
    pytest.importorskip('spacy')
    pytest.importorskip('nltk')
    out = apply_preprocess('No soil carbon is without risks.', 'P2')
    assert 'no' in out.split() and 'without' in out.split()
    assert 'co2' in apply_preprocess('CO2 emissions affect forests', 'P4')

def test_metrics_first_correct_rank_and_missing():
    rows = [{'rank':1,'chapter_id':'chapter_02'},{'rank':2,'chapter_id':'chapter_01'}, {'rank':3,'chapter_id':'chapter_01'}]
    a = question_metric(rows,'chapter_01')
    assert a['chapter_hit@1']==0 and a['chapter_hit@3']==1
    assert a['mrr@10']==.5 and a['first_hit_rank']==2
    assert question_metric(rows,'chapter_10')['mrr@10']==0

def test_risks_do_not_mean_approval():
    assert 'numeric_change_check' in risks('How many 150 Pg of carbon?', 'How many 250 Pg of carbon?')
    assert 'identical_to_original' in risks('How much carbon?', 'How much carbon?')
    assert 'STYLE CONDITION:' in build_prompt('What is A?', 'P6')

def test_qa_current_file():
    root = Path(__file__).resolve().parents[1]
    qa = load_qa(root/'data/input/SPAmazon-QA.json', expected=130)
    assert len({x['question_id'] for x in qa})==130
    assert len({x['target_id'] for x in qa})==38
    assert qa[0]['query'].startswith('How much carbon')
    assert any(x['target_original']=='Capítulo CC2' for x in qa)

def test_load_chunks_contract(tmp_path):
    path=tmp_path/'chunks.jsonl'
    path.write_text(json.dumps({'chunk_id':'c1','texto_original':'Sample document','capitulo_original':'Capítulo CC2'})+'\n',encoding='utf8')
    assert load_chunks(path)[0]['capitulo_id']=='cross_chapter_2'
