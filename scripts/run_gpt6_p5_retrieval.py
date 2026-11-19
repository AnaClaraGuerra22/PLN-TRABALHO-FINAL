"""Avaliação exploratória P5 NEUTRA produzida por GPT-6; compara ao P0 histórico.

Executar a partir da raiz de TRAB FINAL, depois de extrair este pacote na raiz:
    python scripts/run_gpt6_p5_retrieval.py preflight
    python scripts/run_gpt6_p5_retrieval.py retrieve --ids 1,2,3
    python scripts/run_gpt6_p5_retrieval.py retrieve --ids all

Nunca escreve no ChromaDB nem nos dados originais P0-P7. O judge LLM NÃO é invocado.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_p5_query_rewriting import (
    QUESTIONS, DB, HISTORY, MODEL, COLLECTION,
    questions, select_ids, historical_p0, metric, write_csv, sha256,
)
from src.chapters import canonicalize_target, canonicalize_chunk

INPUT = ROOT / 'results/personas_gpt6/review_P5_GPT6_PENDENTE.csv'
OUT = ROOT / 'results/personas_gpt6/recuperacao_exploratoria_p5'
QUOTES = re.compile(r'''“[^”\n]+”|"[^"\n]+"|‘[^’\n]+’|(?<!\w)'[^'\n]+'(?!\w)''')
NUM_WORDS = {s: str(i) for i, s in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def mechanical_alerts(original: str, paraphrase: str) -> list[str]:
    flags = []
    if not paraphrase.strip():
        flags.append('VAZIA')
    if original.strip().casefold() == paraphrase.strip().casefold():
        flags.append('IDENTICA_A_P0')
    if Counter(QUOTES.findall(original)) != Counter(QUOTES.findall(paraphrase)):
        flags.append('ASPAS_ALTERADAS')

    def count_numbers(text: str) -> Counter:
        tok = re.findall(r'\b\d+(?:[.,]\d+)?\b|\b[a-z]+\b', text.lower())
        return Counter(NUM_WORDS.get(t, t) for t in tok
                       if t in NUM_WORDS or re.fullmatch(r'\d+(?:[.,]\d+)?', t))
    if count_numbers(original) != count_numbers(paraphrase):
        flags.append('NUMEROS_DIFERENTES_REVISAR')
    if not paraphrase.strip().endswith('?'):
        flags.append('SEM_INTERROGACAO')
    return flags


def read_p5(path: Path, original_questions: dict) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f'CSV P5 GPT-6 não encontrado: {path}')
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'id_questao', 'variant', 'original', 'paraphrase', 'status_auditoria', 'approved'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Colunas ausentes: {sorted(required-set(reader.fieldnames or []))}')
        for row in reader:
            qid = int(row['id_questao'])
            if row['variant'] != 'P5' or qid not in original_questions or qid in rows:
                raise ValueError(f'P5 com ID/variante inválido ou duplicado: {qid}')
            if row['original'] != original_questions[qid]['query']:
                raise ValueError(f'Q{qid}: texto original diverge do P0. Verifique a versão do SPAmazon-QA.')
            if not row['paraphrase'].strip():
                raise ValueError(f'Q{qid}: paráfrase vazia')
            rows[qid] = row
    if set(rows) != set(original_questions):
        raise ValueError(f'Esperadas 130 questões P5; recebidas {len(rows)}.')
    return rows


def preflight(args):
    q = questions()
    rows = read_p5(args.csv, q)
    alerts = [{'id_questao': qid, 'variant': 'P5',
               'flags': '|'.join(mechanical_alerts(q[qid]['query'], row['paraphrase'])),
               'status_auditoria': row['status_auditoria'], 'approved': row['approved']}
              for qid, row in sorted(rows.items())]
    counter = Counter(s for row in alerts for s in row['flags'].split('|') if s)
    print('P5 GPT-6: 130 perguntas compatíveis com a base histórica P0.')
    print('Alertas mecânicos:', dict(counter))
    print('Registros com alertas:', sum(bool(r['flags']) for r in alerts))
    print('Auditorias confirmadas:', sum(r['approved'] == '1' and r['status_auditoria'] == 'EQUIVALENTE'
                                       for r in alerts), 'de 130')
    print('AVISO: recuperação exploratória; paráfrases sem auditoria semântica independente.')
    return q, rows, alerts


def retrieve(args):
    q, rows, alerts = preflight(args)
    ids = select_ids(args.ids, q)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'A pasta já contém dados: {args.output}. Não sobrescrever resultados.')
    if not args.db.is_dir():
        raise FileNotFoundError(f'Banco CONTROLADO original não encontrado: {args.db}')
    if not args.history.is_file():
        raise FileNotFoundError(f'Histórico de rankings P0 não encontrado: {args.history}')
    expected = historical_p0(args.history, ids)

    # Leitura read-only do índice vetorial. Embedding idêntico ao usado em P6/P7.
    import chromadb
    from langchain_huggingface import HuggingFaceEmbeddings
    collection = chromadb.PersistentClient(path=str(args.db)).get_collection(COLLECTION, embedding_function=None)
    total = collection.count()
    if total != 6900:
        raise ValueError(f'Quantidade inesperada no P0 controlado: {total}; esperado 6900')
    embedder = HuggingFaceEmbeddings(model_name=MODEL)
    if len(embedder.embed_query('Amazon')) != 768:
        raise ValueError('Dimensão de embeddings inesperada (esperado 768).')

    p0 = {qid: {} for qid in ids}
    with args.history.open(encoding='utf-8-sig', newline='') as f:
        first = f.readline()
        f.seek(0)
        reader = csv.DictReader(f, delimiter=';' if first.count(';') > first.count(',') else ',')
        for item in reader:
            if item['variant'] != 'P0':
                continue
            qid, rank = int(item['id_questao']), int(item['rank'])
            if qid in p0:
                if expected[(qid, rank)] != item['chunk_id']:
                    raise ValueError('Histórico P0 não é consistente com os IDs de chunk.')
                p0[qid][rank] = item['retrieved_canonical']

    metrics_rows, rankings, paired = [], [], []
    for qid in ids:
        target = canonicalize_target(q[qid]['capitulo_alvo'])
        original_chapters = [p0[qid][r] for r in range(1, 11)]
        p0_metrics = metric(original_chapters, target)
        qtext = rows[qid]['paraphrase']
        result = collection.query(query_embeddings=[embedder.embed_query(qtext)], n_results=10,
                                  include=['metadatas', 'distances'])
        if len(result['ids'][0]) != 10:
            raise ValueError(f'Q{qid}: Top-10 incompleto.')
        chapters = []
        for rank, (cid, metadata, distance) in enumerate(zip(
                result['ids'][0], result['metadatas'][0], result['distances'][0]), 1):
            chapter = canonicalize_chunk(metadata)
            chapters.append(chapter)
            rankings.append({'id_questao': qid, 'variant': 'P5', 'rank': rank,
                             'chunk_id': cid, 'chapter_id': chapter, 'target': target,
                             'hit': int(chapter == target), 'distance': float(distance),
                             'source': metadata.get('source', '')})
        p5_metrics = metric(chapters, target)
        flagstr = next(x['flags'] for x in alerts if x['id_questao'] == qid)
        metrics_rows.append({'id_questao': qid, 'variant': 'P5', 'tipo': q[qid]['tipo'],
                             'dificuldade': q[qid]['dificuldade'], 'target': target,
                             'source_generator': 'GPT-6 via ChatGPT',
                             'audit_status': rows[qid]['status_auditoria'],
                             'approved': rows[qid]['approved'], 'mechanical_flags': flagstr,
                             **p5_metrics})
        r = {'id_questao': qid, 'tipo': q[qid]['tipo'], 'dificuldade': q[qid]['dificuldade']}
        for variant, m in [('P0', p0_metrics), ('P5', p5_metrics)]:
            for field in ('hit1', 'hit3', 'hit5', 'hit10', 'mrr10', 'first_rank'):
                r[f'{variant}_{field}'] = m[field]
        for field in ('hit1', 'hit3', 'hit5', 'hit10', 'mrr10'):
            r[f'delta_P5_P0_{field}'] = p5_metrics[field] - p0_metrics[field]
        paired.append(r)
        print(f'Q{qid}/P5: Hit@10={p5_metrics["hit10"]}, MRR@10={p5_metrics["mrr10"]:.3f}')
    summary = [{'variant': v, 'n_questoes': len(paired),
                **{k: sum(r[f'{v}_{k}'] for r in paired)/len(paired)
                   for k in ('hit1', 'hit3', 'hit5', 'hit10', 'mrr10')}}
               for v in ('P0', 'P5')]
    # mkdir após execução bem-sucedida, assim uma falha no banco não deixa resultados parciais.
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output/'summary.csv', summary, list(summary[0]))
    write_csv(args.output/'paired_metrics.csv', paired, list(paired[0]))
    write_csv(args.output/'metrics.csv', metrics_rows, list(metrics_rows[0]))
    write_csv(args.output/'rankings.csv', rankings, list(rankings[0]))
    write_csv(args.output/'mechanical_flags.csv', alerts, list(alerts[0]))
    manifest = {'evaluation_type': 'EXPLORATORIA_NAO_AUDITADA',
                'generator': 'GPT-6 via ChatGPT', 'variant': 'P5 (paráfrase neutra)',
                'csv': str(args.csv), 'csv_sha256': sha256(args.csv),
                'original_questions_sha256': sha256(QUESTIONS),
                'p0_history': str(args.history), 'p0_history_sha256': sha256(args.history),
                'p0_database': str(args.db), 'chroma_collection': COLLECTION,
                'n_chunks': total, 'embedding_model': MODEL, 'embedding_dimension': 768,
                'n_questoes': len(ids), 'top_k': 10,
                'proxy': 'capitulo_alvo, não relevância dos chunks individualmente',
                'warning': 'A equivalência semântica das paráfrases não foi validada independentemente.',
                'run_utc': datetime.now(timezone.utc).isoformat()}
    (args.output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('P5 GPT-6 — RESULTADOS EXPLORATÓRIOS em:', args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'retrieve'])
    parser.add_argument('--csv', type=Path, default=INPUT)
    parser.add_argument('--ids', default='1,2,3')
    parser.add_argument('--db', type=Path, default=DB)
    parser.add_argument('--history', type=Path, default=HISTORY)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.command == 'preflight':
        preflight(args)
    else:
        if args.output is None:
            label = 'piloto_3' if args.ids == '1,2,3' else 'todos_130'
            args.output = OUT / label
        retrieve(args)

if __name__ == '__main__':
    main()
