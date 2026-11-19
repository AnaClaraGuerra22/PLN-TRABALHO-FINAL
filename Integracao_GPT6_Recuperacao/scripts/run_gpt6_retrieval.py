"""Avaliação EXPLORATÓRIA de recuperação P6/P7 (GPT-6 via ChatGPT).

Executar na RAIZ do projeto TRAB FINAL:
  python scripts/run_gpt6_retrieval.py preflight
  python scripts/run_gpt6_retrieval.py retrieve --ids 1,2,3
  python scripts/run_gpt6_retrieval.py retrieve --ids all

Somente LÊ P0 controlado, dados históricos e CSV de paráfrases. Não chama LLM,
não atualiza Chroma e NÃO valida semanticamente as paráfrases por conta própria.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_p5_query_rewriting import (
    QUESTIONS, DB, HISTORY, MODEL, COLLECTION, K,
    questions, select_ids, historical_p0, metric, write_csv, sha256,
)
from src.chapters import canonicalize_target, canonicalize_chunk

INPUT = ROOT / 'results/personas_gpt6/review_P6_P7_GPT6_PENDENTE.csv'
OUT = ROOT / 'results/personas_gpt6/recuperacao_exploratoria'
QUOTES = re.compile(r'''“[^”\n]+”|"[^"\n]+"|‘[^’\n]+’|(?<!\w)'[^'\n]+'(?!\w)''')
NUM_WORDS = {s:str(i) for i,s in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def issues(original, paraphrase):
    flags=[]
    if not paraphrase.strip(): flags.append('VAZIA')
    if original.strip().casefold()==paraphrase.strip().casefold(): flags.append('IDENTICA_A_P0')
    if Counter(QUOTES.findall(original))!=Counter(QUOTES.findall(paraphrase)):
        flags.append('ASPAS_ALTERADAS')
    def nums(s):
        tokens = re.findall(r'\b\d+(?:[.,]\d+)?\b|\b[a-z]+\b',s.lower())
        return Counter(NUM_WORDS.get(t,t) for t in tokens if t in NUM_WORDS or re.fullmatch(r'\d+(?:[.,]\d+)?',t))
    if nums(original)!=nums(paraphrase): flags.append('NUMEROS_DIFERENTES_REVISAR')
    if not paraphrase.strip().endswith('?'): flags.append('NAO_TERMINA_INTERROGACAO')
    return flags


def read_input(path, q):
    if not path.is_file(): raise FileNotFoundError(f'CSV das personas não encontrado: {path}')
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        required={'id_questao','variant','original','paraphrase','status_auditoria','approved'}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'CSV sem colunas: {sorted(required-set(reader.fieldnames or []))}')
        rows={}
        for row in reader:
            qid=int(row['id_questao']);var=row['variant']
            if var not in ('P6','P7') or qid not in q or (qid,var) in rows:
                raise ValueError(f'ID/variante inválida ou duplicada: Q{qid} {var}')
            if row['original']!=q[qid]['query']:
                raise ValueError(f'Q{qid}/{var}: texto original não coincide com a base P0 (não misturar datasets).')
            if not row['paraphrase'].strip(): raise ValueError(f'Q{qid}/{var}: paráfrase vazia')
            rows[(qid,var)]=row
    expected={(qid,v) for qid in q for v in ('P6','P7')}
    if set(rows)!=expected:
        raise ValueError(f'São esperados 260 registros (130×2), faltam {len(expected-set(rows))} e sobram {len(set(rows)-expected)}')
    return rows


def validate(q,rows):
    flags=[]
    for (qid,v),r in sorted(rows.items()):
        problems=issues(q[qid]['query'],r['paraphrase'])
        other=rows[(qid,'P7' if v=='P6' else 'P6')]['paraphrase']
        if r['paraphrase'].strip().casefold()==other.strip().casefold():
            problems.append('P6_P7_IDENTICAS')
        flags.append({'id_questao':qid,'variant':v,'flags':'|'.join(problems),
                      'status_auditoria':r['status_auditoria'], 'approved':r['approved'],
                      'auditoria_confirmada':int(r['approved']=='1' and r['status_auditoria']=='EQUIVALENTE')})
    return flags


def preflight(args):
    q=questions();rows=read_input(args.csv,q); flags=validate(q,rows)
    counts=Counter(f['variant'] for f in flags)
    alerts=Counter(s for f in flags for s in f['flags'].split('|') if s)
    print('CSV compatível com perguntas P0:',dict(counts))
    print('Alertas MECÂNICOS (não substituem auditoria):',dict(alerts))
    print('Paráfrases com algum alerta:',sum(bool(f['flags']) for f in flags))
    print('Auditorias confirmadas:',sum(f['auditoria_confirmada'] for f in flags),'de',len(flags))
    print('ATENÇÃO: sem auditoria humana, os resultados de recuperação são EXPLORATÓRIOS.')
    if args.report:
        write_csv(args.report,flags,list(flags[0]));print('Alertas salvos em',args.report)
    return q,rows,flags


def retrieve(args):
    q,rows,all_flags=preflight(args)
    ids=select_ids(args.ids,q)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Pasta de resultados já contém arquivos: {args.output}. Escolha outro --output.')
    if not args.db.is_dir():
        raise FileNotFoundError(f'Índice P0 CONTROLADO não encontrado: {args.db}. Não use o VECTOR_DB antigo.')
    if not args.history.is_file():raise FileNotFoundError(f'Histórico P0 não encontrado: {args.history}')
    expected=historical_p0(args.history,ids)
    # Importações pesadas só ocorrem após validar o CSV e os caminhos.
    import chromadb
    from langchain_huggingface import HuggingFaceEmbeddings
    collection=chromadb.PersistentClient(path=str(args.db)).get_collection(COLLECTION,embedding_function=None)
    total=collection.count()
    if total!=6900:raise ValueError(f'Índice diferente da P5 controlada: {total} chunks; esperados 6900')
    embedder=HuggingFaceEmbeddings(model_name=MODEL)
    if len(embedder.embed_query('Amazon'))!=768: raise ValueError('Dimensão de embeddings incorreta (esperado 768)')

    # Reconstruímos métricas P0 apenas a partir dos rankings históricos já congelados.
    p0={qid:{} for qid in ids}
    with args.history.open(encoding='utf-8-sig', newline='') as f:
        line=f.readline();f.seek(0)
        reader=csv.DictReader(f,delimiter=';' if line.count(';')>line.count(',') else ',')
        for item in reader:
            if item['variant']!='P0': continue
            qid=int(item['id_questao']);rank=int(item['rank'])
            if qid in p0:
                if expected[(qid,rank)]!=item['chunk_id']:raise ValueError('Ranking P0 histórico inconsistente')
                p0[qid][rank]=item['retrieved_canonical']
    metrics_rows=[];rankings=[];pair=[];summary=[]
    audit_map={(f['id_questao'],f['variant']):f for f in all_flags}
    for qid in ids:
        target=canonicalize_target(q[qid]['capitulo_alvo'])
        historical=[p0[qid][i] for i in range(1,11)]
        ref=metric(historical,target)
        measures={}
        for v in ('P6','P7'):
            r=rows[(qid,v)];query=r['paraphrase']
            result=collection.query(query_embeddings=[embedder.embed_query(query)],n_results=10,include=['metadatas','distances'])
            if len(result['ids'][0])!=10: raise ValueError(f'Q{qid}/{v}: Top-10 incompleto')
            chapters=[]
            for rank,(cid,metadata,distance) in enumerate(zip(result['ids'][0],result['metadatas'][0],result['distances'][0]),1):
                chapter=canonicalize_chunk(metadata)
                chapters.append(chapter)
                rankings.append({'id_questao':qid,'variant':v,'rank':rank,'chunk_id':cid,
                                 'chapter_id':chapter,'target':target,'hit':int(chapter==target),
                                 'distance':float(distance),'source':metadata.get('source','')})
            m=metric(chapters,target);measures[v]=m
            flags=audit_map[(qid,v)]
            metrics_rows.append({'id_questao':qid,'variant':v,'tipo':q[qid]['tipo'],
                                 'dificuldade':q[qid]['dificuldade'],'target':target,
                                 'source_generator':'GPT-6 via ChatGPT',
                                 'audit_status':r['status_auditoria'], 'approved':r['approved'],
                                 'mechanical_flags':flags['flags'],**m})
            print(f'Q{qid}/{v}: Hit@10={m["hit10"]}, MRR@10={m["mrr10"]:.3f}')
        rr={'id_questao':qid,'tipo':q[qid]['tipo'],'dificuldade':q[qid]['dificuldade']}
        for v,m in [('P0',ref),*measures.items()]:
            for k in ('hit1','hit3','hit5','hit10','mrr10','first_rank'):
                rr[f'{v}_{k}']=m[k]
        for v in ('P6','P7'):
            for k in ('hit1','hit3','hit5','hit10','mrr10'):
                rr[f'delta_{v}_P0_{k}']=measures[v][k]-ref[k]
        for k in ('hit1','hit3','hit5','hit10','mrr10'):
            rr[f'delta_P7_P6_{k}']=measures['P7'][k]-measures['P6'][k]
        pair.append(rr)
    for v in ('P0','P6','P7'):
        summary.append({'variant':v,'n_questoes':len(pair),
                        **{k:sum(r[f'{v}_{k}'] for r in pair)/len(pair) for k in ('hit1','hit3','hit5','hit10','mrr10')}})
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'metrics.csv',metrics_rows,list(metrics_rows[0]))
    write_csv(args.output/'rankings.csv',rankings,list(rankings[0]))
    write_csv(args.output/'paired_metrics.csv',pair,list(pair[0]))
    write_csv(args.output/'summary.csv',summary,list(summary[0]))
    write_csv(args.output/'mechanical_flags.csv',all_flags,list(all_flags[0]))
    manifest={'evaluation_type':'EXPLORATORIA_NAO_AUDITADA', 'generator':'GPT-6 via ChatGPT',
              'warning':'Paráfrases não validadas semanticamente por revisor independente; não inferir causalidade nem equivalência estabelecida.',
              'ids_evaluated':ids,'requested':len(ids),'source_csv':str(args.csv),'csv_sha256':sha256(args.csv),
              'questions_sha256':sha256(QUESTIONS),'p0_history':str(args.history),
              'p0_history_sha256':sha256(args.history),'p0_db':str(args.db),'collection':COLLECTION,
              'n_chunks':total,'embedding_model':MODEL,'embedding_dimension':768,'top_k':10,
              'normalization':'same encoder/settings as historical P5',
              'question_relevance_proxy':'capitulo_alvo (capítulo de origem), não anotação de relevância por chunk',
              'note':'P5 pré-existente não foi recalculada; comparação P5 deve ser feita separadamente e declarar troca do gerador.',
              'run_utc':datetime.now(timezone.utc).isoformat()}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RESULTADOS EXPLORATÓRIOS (NÃO AUDITADOS) em:',args.output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','retrieve'])
    parser.add_argument('--csv',type=Path,default=INPUT)
    parser.add_argument('--ids',default='1,2,3',help='1,2,3 para piloto, all para 130')
    parser.add_argument('--db',type=Path,default=DB)
    parser.add_argument('--history',type=Path,default=HISTORY)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--report',type=Path,default=None,help='CSV de flags do preflight (opcional)')
    args=parser.parse_args()
    if args.command=='preflight':preflight(args)
    else:
        if args.output is None:
            label='piloto_3' if args.ids=='1,2,3' else 'todos_130'
            args.output=OUT/label
        retrieve(args)

if __name__=='__main__':main()
