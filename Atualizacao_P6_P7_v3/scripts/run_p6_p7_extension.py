"""Extensão P6/P7 do projeto PLN já existente; NÃO altera P0-P5.

Execução na raiz TRAB FINAL:
  python scripts/run_p6_p7_extension.py generate --ids 1,2,3
  python scripts/run_p6_p7_extension.py review
  # revisar manualmente o CSV e registrar status_auditoria e approved
  python scripts/run_p6_p7_extension.py evaluate --ids 1,2,3 --output results/personas_p6_p7_v3/pilot_01
  python scripts/run_p6_p7_extension.py analyze --evaluation results/personas_p6_p7_v3/pilot_01
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reusa o pipeline VALIDADO da P5, inclusive os rótulos de capítulos e a
# interpretação das métricas, sem editar nem reexecutar P0-P5.
from scripts.run_p5_query_rewriting import (
    QUESTIONS, HISTORY, DB, MODEL, COLLECTION, K,
    questions, select_ids, rewrite_flags, sha256, metric,
    write_csv, historical_p0,
)
from src.chapters import canonicalize_chunk, canonicalize_target

OUT = ROOT / 'results' / 'personas_p6_p7_v3'
CACHE_DEFAULT = OUT / 'paraphrases.jsonl'
REVIEW_DEFAULT = OUT / 'review.csv'
OLLAMA_URL = 'http://127.0.0.1:11434/api/chat'
GENERATION_OPTIONS = {'temperature': 0, 'seed': 42, 'num_predict': 256, 'num_ctx': 2048}
PROMPT_VERSION = 'persona-query-paraphrase-v3-literal-quotes-retry1'
VARIANTS = ('P6', 'P7')
BASE_PROMPT = """You are a controlled paraphrasing system for a scientific information retrieval experiment.
TASK: Rewrite the original scientific question in English so that it sounds like the specified persona would naturally formulate it. Preserve EXACTLY the same information need.
MANDATORY RULES (in priority order):
1. SEMANTIC EQUIVALENCE: Preserve answer type, every requested component, specificity, scope, uncertainty and distinctions. If two measurements are requested (e.g., a component amount and an overall total), retain BOTH as separate requests.
2. IMMUTABLE QUOTATIONS: Treat every quoted expression as an immutable span, whether written with straight double quotes, curly double quotes, or paired single quotation marks. Reproduce the quoted text and its ORIGINAL QUOTATION MARKS character for character, including case, accents, spelling, punctuation and repetitions. NEVER edit, translate, remove or add quotation marks or quoted spans.
3. PRESERVE CONSTRAINTS: Keep names, initiatives, acronyms, locations, dates, scientific units, numbers (including number words), counts, comparisons, negation, temporal or geographic constraints and singular/plural when relevant.
4. NO EXPANSION: Do not add factual assumptions, reasons, methods, findings, explanations, citations, examples, background, auxiliary questions or additional perspectives. Do not exchange the principal outcome for multiple outcomes, or a result for how it was produced.
5. LINGUISTIC DIFFERENTIATION: Adjust vocabulary and syntax to the persona. Prefer meaningful restructuring over cosmetic changes, but NEVER sacrifice scientific meaning to create novelty. Keep indispensable specialist vocabulary if its simplification changes the meaning.
6. OUTPUT: Return exactly one self-contained English interrogative sentence ending with one question mark. A single sentence may request multiple distinct quantities joined by 'and'. Do not answer or add a preamble, dialogue filler or explanations. Do not wrap the complete output in NEW quotation marks; retain every quotation mark already present in the input.
Before responding silently check: quoted spans unchanged, all quantities/components present, no new claims, persona appropriate."""
PERSONA_PROMPTS = {
    'P6': """PERSONA P6 — NON-EXPERT USER: An adult member of the general public who is curious about the Amazon and has no specialized education in environmental sciences.
STYLE: Use natural, direct, everyday English with familiar words and clear syntax. Substitute avoidable jargon only when the ordinary alternative is genuinely equivalent. Avoid academic-sounding filler and forced politeness. Never use childish language, intentional errors or oversimplification that makes the question vague. You may preserve a scientific term where replacement would be inaccurate.
The non-expert and the researcher ask for the SAME information; only their linguistic register differs.
STYLE DEMONSTRATIONS (unrelated domain; preserve the quoted title and both requests):
ORIGINAL: How much water is stored in Reservoir A, and what is the combined volume including Reservoir B?
P6: How much water is in Reservoir A, and how much is there altogether if Reservoir B is included?
ORIGINAL: Which three socioeconomic factors contributed to declining coastal fishing?
P6: What three social and economic reasons helped cause the drop in fishing along the coast?
ORIGINAL: What was the main outcome of the “Community Soil Study” initiative in Region C?
P6: What was the most important result of the “Community Soil Study” project in Region C?
Examples show only STYLE. Never transfer their content to the new question.""",
    'P7': """PERSONA P7 — SCIENTIFIC RESEARCHER: A graduate-level environmental researcher accustomed to scientific publications.
STYLE: Use concise, natural academic English, precise disciplinary terms, and clearly formulated information requirements. Prefer established field terminology only if EXACTLY semantically equivalent. Vary syntactic organization when a question is already technical; avoid copying it word for word when safe. Do NOT invent methodology, variables, analyses, causal relations, geographic precision or qualifications just to sound scientific. Do not use inflated formal language.
The researcher and the non-expert ask for the SAME information; only their linguistic register differs.
STYLE DEMONSTRATIONS (unrelated domain; preserve the quoted title and both requests):
ORIGINAL: How much water is stored in Reservoir A, and what is the combined volume including Reservoir B?
P7: What is the water-storage volume of Reservoir A and the aggregate volume when Reservoir B is included?
ORIGINAL: Which three socioeconomic factors contributed to declining coastal fishing?
P7: Which three socioeconomic drivers contributed to the decline of coastal fishery activity?
ORIGINAL: What was the main outcome of the “Community Soil Study” initiative in Region C?
P7: What was the primary outcome of the “Community Soil Study” initiative conducted in Region C?
Examples show only STYLE. Never transfer their content to the new question.""",
}
PROMPTS = {k: BASE_PROMPT + '\n\n' + v for k, v in PERSONA_PROMPTS.items()}
RETRY_POLICY_VERSION = 'v3-retry-on-mechanical-flags-once-no-fallback'
RETRY_TEMPLATE = """ORIGINAL QUESTION (rewrite this):
{original}

The previous candidate was mechanically flagged and must be regenerated once.
PREVIOUS CANDIDATE:
{previous}
VALIDATION FLAGS: {flags}

Produce ONE fresh question following ALL the unchanged system and persona rules. If a quoted span appeared in the original, reproduce its exact characters including quotation marks. Preserve all counts, relations and requested information. Avoid an identical output when a safe reformulation is possible. Only output the rewritten question."""
# Deterministic alerts that MUST block an auditor's EQUIVALENTE approval.
HARD_FLAGS = frozenset({'VAZIA_OU_IDENTICA', 'NUMEROS_DIFERENTES', 'NEGACOES_DIFERENTES',
                        'QUOTED_SPANS_ALTERADOS', 'FORMATO_PERGUNTA', 'QUEBRA_DE_LINHA'})
# Includes heuristic anomalies; they trigger at most one additional generation.
RETRY_FLAGS = HARD_FLAGS | frozenset({'POSSIVEL_FUSAO_DE_QUANTIDADES',
                       'RESULTADO_SINGULAR_VIROU_PLURAL', 'SOLICITACAO_EXTRA_SOBRE_COMO',
                       'INSTRUCAO_EXTRA_OU_ENCHIMENTO', 'PERSONAS_INDISTINTAS',
                       'NOME_CITADO_POSSIVELMENTE_ALTERADO'})
# Captures exact quoted spans, including their delimiters; contractions aren't quotes.
QUOTED_PATTERN = re.compile(r"""“[^”\n]+”|"[^"\n]+"|‘[^’\n]+’|(?<!\w)'[^'\n]+'(?!\w)""")


def quoted_spans(s: str) -> list[str]:
    """Preserva bytes de texto Unicode tal como recebidos; não normaliza conteúdo."""
    return QUOTED_PATTERN.findall(s)


def blocking_flags(original: str, paraphrase: str) -> list[str]:
    return [f for f in generation_flags(original, paraphrase) if f in HARD_FLAGS]


ALLOWED_STATES = {('EQUIVALENTE', '1'), ('SEM_ALTERACAO', '0'), ('REJEITAR', '0'), ('REVISAR', '0')}
NUMBER_WORDS = {word: str(n) for n, word in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
)}


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def number_tokens(s: str) -> Counter:
    # A P5 original verifica apenas algarismos. Personas também podem trocar 'three' por 'four'.
    found = []
    for token in re.findall(r"\b\d+(?:[.,]\d+)?\b|\b[a-z]+\b", s.casefold()):
        if token in NUMBER_WORDS:
            found.append(NUMBER_WORDS[token])
        elif re.fullmatch(r'\d+(?:[.,]\d+)?', token):
            found.append(token)
    return Counter(found)


def generation_flags(original: str, rewritten: str) -> list[str]:
    flags = list(rewrite_flags(original, rewritten))
    if number_tokens(original) != number_tokens(rewritten) and 'NUMEROS_DIFERENTES' not in flags:
        flags.append('NUMEROS_DIFERENTES')
    if quoted_spans(original) != quoted_spans(rewritten):
        flags.append('QUOTED_SPANS_ALTERADOS')
    normalized = rewritten.strip()
    if normalized.count('?') != 1 or not normalized.endswith('?'):
        flags.append('FORMATO_PERGUNTA')
    if '\n' in normalized:
        flags.append('QUEBRA_DE_LINHA')
    for marker in ('could you tell me', 'please provide insights', 'from a research perspective', 'please explain'):
        if marker in normalized.casefold():
            flags.append('INSTRUCAO_EXTRA_OU_ENCHIMENTO')
            break
    # Heuristics: flag suspicious meaning shifts, never auto-certify correctness.
    src = original.casefold()
    dst = normalized.casefold()
    if re.search(r'\b(?:main|principal|primary|most important)\s+(?:outcome|result)\b', src):
        if re.search(r'\b(?:outcomes|results|findings)\b', dst) and not re.search(r'\b(?:outcome|result)\b', dst):
            flags.append('RESULTADO_SINGULAR_VIROU_PLURAL')
    if not re.search(r'\bhow\s+(?:was|were|did|do|does|are|is)\b', src):
        if re.search(r'\b(?:and|also)\s+how\s+(?:was|were|did|do|does|are|is)\b', dst):
            flags.append('SOLICITACAO_EXTRA_SOBRE_COMO')
    # Targeted warning: asks for component quantity AND overall total, but rewritten
    # wording starts with only the overall total. False positives require manual review.
    if (re.search(r'\bhow much\b.*\band\b.*\btotal\b', src, re.DOTALL)
        and re.match(r'^(?:what (?:are|is) |how much (?:is|are) )the total\b', dst)
        and not re.search(r'\band\s+(?:the\s+)?(?:amount|quantity|stock|volume)\b', dst)):
        flags.append('POSSIVEL_FUSAO_DE_QUANTIDADES')
    return list(dict.fromkeys(flags))


def cache_records(path: Path) -> dict[tuple[int, str], dict]:
    records = {}
    if path.exists():
        with path.open(encoding='utf-8') as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                key = (int(item['id_questao']), item['variant'])
                if key in records:
                    raise ValueError(f'Cache duplicado na linha {n}: {key}')
                if key[1] not in VARIANTS:
                    raise ValueError(f'Variante de outra experiência no cache: {key}')
                records[key] = item
    return records


def ensure_compatible(item: dict, source: dict, *, model: str | None = None):
    variant = item['variant']
    if (variant not in VARIANTS or item['original'] != source['query']
        or item['prompt_version'] != PROMPT_VERSION
        or item['prompt_sha256'] != fingerprint(PROMPTS[variant])
        or item['questions_sha256'] != sha256(QUESTIONS)
        or item['options'] != GENERATION_OPTIONS
        or item.get('retry_policy_version') != RETRY_POLICY_VERSION
        or item.get('retry_template_sha256') != fingerprint(RETRY_TEMPLATE)
        or (model is not None and item['llm'] != model)):
        raise ValueError(f'Cache incompatível na questão {item.get("id_questao")}/{variant}. '
                         'Não misture versões de prompt/modelo; use novo arquivo de saída.')
    attempts = item.get('attempts', [])
    if not 1 <= len(attempts) <= 2 or item['paraphrase'] != attempts[-1].get('paraphrase'):
        raise ValueError('Cache sem trilha de tentativas válida')


def local_rewrite(question: str, variant: str, model: str, endpoint: str = OLLAMA_URL,
                  *, retry_context: dict | None = None) -> str:
    user_content = (question if retry_context is None else RETRY_TEMPLATE.format(
        original=question,
        previous=retry_context['paraphrase'],
        flags=', '.join(retry_context['flags'])))
    payload = {'model': model, 'stream': False,
               'messages': [{'role': 'system', 'content': PROMPTS[variant]},
                            {'role': 'user', 'content': user_content}],
               'options': GENERATION_OPTIONS}
    request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                      headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urlopen(request, timeout=300) as reply:
            data = json.load(reply)
    except HTTPError as e:
        raise RuntimeError(f'Ollama local retornou HTTP {e.code}: {e.read()[:200]!r}') from e
    except (URLError, TimeoutError) as e:
        raise RuntimeError('Ollama local indisponível em 127.0.0.1:11434') from e
    text = (data.get('message') or {}).get('content', '')
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'Resposta vazia do Ollama para {variant}')
    # IMPORTANTE: não fazer .strip('"“”') porque poderia destruir as aspas originais.
    return text.strip()


def generation_with_retry(question: str, variant: str, model: str,
                          *, sibling: str | None = None) -> tuple[str, list[dict]]:
    """Duas tentativas no máximo. Segunda é a candidata final; ambas são auditáveis.

    O retry independe de pontuação da recuperação; não há escolha retrospectiva
    da melhor resposta, nem fallback silencioso para P0.
    """
    attempts = []
    previous_context = None
    for attempt_number in (1, 2):
        candidate = local_rewrite(question, variant, model, retry_context=previous_context)
        flags = generation_flags(question, candidate)
        if sibling is not None and candidate.strip().casefold() == sibling.strip().casefold():
            flags.append('PERSONAS_INDISTINTAS')
        flags = list(dict.fromkeys(flags))
        attempts.append({'attempt': attempt_number, 'paraphrase': candidate,
                         'flags': flags, 'kind': 'initial' if attempt_number == 1 else 'corrective',
                         'user_message_sha256': fingerprint(question if attempt_number == 1
                             else RETRY_TEMPLATE.format(original=question,
                                 previous=previous_context['paraphrase'],
                                 flags=', '.join(previous_context['flags'])))})
        if not (set(flags) & RETRY_FLAGS) or attempt_number == 2:
            break
        previous_context = {'paraphrase': candidate, 'flags': flags}
    return attempts[-1]['paraphrase'], attempts


def generate(args):
    q = questions()
    ids = select_ids(args.ids, q)
    old = cache_records(args.cache)
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    for item in old.values():
        ensure_compatible(item, q[int(item['id_questao'])], model=args.llm)
    new_count = 0
    with args.cache.open('a', encoding='utf-8') as f:
        for qid in ids:
            for variant in VARIANTS:
                key = (qid, variant)
                if key in old:
                    print(f'Q{qid} {variant}: já existe, preservada')
                    continue
                original = q[qid]['query']
                sibling = (old.get((qid, 'P6')) or {}).get('paraphrase') if variant == 'P7' else None
                paraphrase, attempts = generation_with_retry(original, variant, args.llm,
                                                               sibling=sibling)
                item = {'id_questao': qid, 'variant': variant,
                        'original': original, 'paraphrase': paraphrase,
                        'llm_provider': 'ollama_local', 'llm': args.llm,
                        'prompt_version': PROMPT_VERSION,
                        'prompt_sha256': fingerprint(PROMPTS[variant]),
                        'retry_policy_version': RETRY_POLICY_VERSION,
                        'retry_template_sha256': fingerprint(RETRY_TEMPLATE),
                        'attempts': attempts,
                        'questions_sha256': sha256(QUESTIONS),
                        'options': GENERATION_OPTIONS,
                        'flags': attempts[-1]['flags'],
                        'utc': datetime.now(timezone.utc).isoformat()}
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                f.flush()
                old[key] = item  # P7 pode detectar igualdade com a P6 gerada neste lote.
                new_count += 1
                print(f'Q{qid} {variant}: gerada ({len(attempts)} tentativa(s)); '
                      f'alertas={item["flags"]}')
    print(f'Novas paráfrases: {new_count}. Revisão humana obrigatória antes da busca.')


def review(args):
    q = questions()
    cache = cache_records(args.cache)
    old = {}
    if args.review.exists():
        with args.review.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = (int(row['id_questao']), row['variant'])
                if key in old:
                    raise ValueError(f'Linha duplicada na revisão: {key}')
                old[key] = row
    rows = []
    for key, item in sorted(cache.items()):
        qid, variant = key
        ensure_compatible(item, q[qid])
        prev = old.get(key, {})
        same = (prev.get('original') == item['original'] and
                prev.get('paraphrase') == item['paraphrase'] and
                prev.get('prompt_sha256') == item['prompt_sha256'])
        flags = generation_flags(item['original'], item['paraphrase'])
        sibling_variant = 'P7' if variant == 'P6' else 'P6'
        sibling = cache.get((qid, sibling_variant))
        if sibling and item['paraphrase'].strip().casefold() == sibling['paraphrase'].strip().casefold():
            flags.append('PERSONAS_INDISTINTAS')
        rows.append({'id_questao': qid, 'variant': variant,
                     'original': item['original'], 'paraphrase': item['paraphrase'],
                     'flags': '|'.join(flags),
                     'n_tentativas': len(item['attempts']),
                     'status_auditoria': prev.get('status_auditoria', 'REVISAR') if same else 'REVISAR',
                     'approved': prev.get('approved', '0') if same else '0',
                     'notes': prev.get('notes', '') if same else '',
                     'prompt_sha256': item['prompt_sha256']})
    write_csv(args.review, rows, ['id_questao', 'variant', 'original', 'paraphrase',
                                  'flags', 'n_tentativas', 'status_auditoria', 'approved', 'notes', 'prompt_sha256'])
    print(f'Revisão exportada ({len(rows)} linhas): {args.review}')
    print('Edite status_auditoria: EQUIVALENTE / SEM_ALTERACAO / REJEITAR / REVISAR')
    print('approved=1 SOMENTE para EQUIVALENTE. SEM_ALTERACAO tem approved=0 na analise principal. Sem fallback.')


def audited_rows(q: dict, cache: dict, review_file: Path, ids: list[int]):
    rows = {}
    with review_file.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            key = (int(row['id_questao']), row['variant'])
            if key in rows:
                raise ValueError(f'Auditoria duplicada: {key}')
            rows[key] = row
    selected = {}
    for qid in ids:
        for variant in VARIANTS:
            key = (qid, variant)
            if key not in cache or key not in rows:
                raise ValueError(f'Falta gerar ou auditar: {key}')
            item, row = cache[key], rows[key]
            ensure_compatible(item, q[qid])
            if (row['original'] != item['original'] or row['paraphrase'] != item['paraphrase']
                or row['prompt_sha256'] != item['prompt_sha256']):
                raise ValueError(f'Auditoria diverge do cache: {key}')
            status, approved = row['status_auditoria'].strip(), row['approved'].strip()
            if (status, approved) not in ALLOWED_STATES:
                raise ValueError(f'Status/aprovação inválidos: {key}: {status!r}/{approved!r}')
            if status == 'EQUIVALENTE' and blocking_flags(item['original'], item['paraphrase']):
                raise ValueError(f'Q{qid} {variant}: EQUIVALENTE proibido por alertas objetivos: '
                                 f'{blocking_flags(item["original"], item["paraphrase"])}')
            if status == 'EQUIVALENTE' and item['original'] == item['paraphrase']:
                raise ValueError(f'Q{qid} {variant}: idêntica não pode ser EQUIVALENTE')
            if status == 'SEM_ALTERACAO' and item['original'] != item['paraphrase']:
                raise ValueError(f'Q{qid} {variant}: SEM_ALTERACAO exige consulta idêntica')
            if status == 'REVISAR':
                raise ValueError(f'Q{qid} {variant}: auditoria pendente; conclua antes de avaliar')
            selected[key] = row
    for qid in ids:
        a = selected[(qid, 'P6')]
        b = selected[(qid, 'P7')]
        if a['approved'] == b['approved'] == '1':
            if cache[(qid, 'P6')]['paraphrase'].strip().casefold() == cache[(qid, 'P7')]['paraphrase'].strip().casefold():
                raise ValueError(f'Q{qid}: P6 e P7 identicas foram aprovadas; revise a diferenciacao das personas.')
    return selected


def load_p0_history(path: Path, ids: list[int], q: dict):
    # Apenas LEITURA do ranking P0 preexistente; nenhuma recuperação P0 nova.
    historical_p0(path, ids)
    groups = {qid: [] for qid in ids}
    with path.open(encoding='utf-8-sig', newline='') as f:
        first = f.readline(); f.seek(0)
        reader = csv.DictReader(f, delimiter=';' if first.count(';') > first.count(',') else ',')
        required = {'variant', 'id_questao', 'rank', 'chunk_id', 'retrieved_canonical', 'target_canonical'}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'Ranking P0 incompleto: {required - set(reader.fieldnames or [])}')
        for row in reader:
            if row['variant'] != 'P0':
                continue
            qid = int(row['id_questao'])
            if qid not in groups:
                continue
            target = canonicalize_target(q[qid]['capitulo_alvo'])
            if row['target_canonical'] != target:
                raise ValueError(f'Alvo divergente no P0 para Q{qid}')
            groups[qid].append(row)
    for qid, records in groups.items():
        records.sort(key=lambda r: int(r['rank']))
        if [int(x['rank']) for x in records] != list(range(1, 11)):
            raise ValueError(f'Ranking P0 inválido para Q{qid}')
    return groups


def evaluate(args):
    # Importações caras são adiadas até a revisão estar completamente congelada.
    q = questions()
    ids = select_ids(args.ids, q)
    cache = cache_records(args.cache)
    audit = audited_rows(q, cache, args.review, ids)
    history = load_p0_history(args.history, ids, q)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Pasta de saída já contém arquivos: {args.output}')
    approved_ids = {variant: [qid for qid in ids if audit[(qid, variant)]['approved'] == '1']
                    for variant in VARIANTS}
    pair_ids = sorted(set(approved_ids['P6']) & set(approved_ids['P7']))
    if not pair_ids:
        raise ValueError('Nenhum par P6/P7 aprovado; revise as paráfrases')
    llm_tags = {cache[(qid, variant)]['llm'] for qid in ids for variant in VARIANTS}
    if len(llm_tags) != 1:
        raise ValueError(f'Mais de uma versão de Qwen na mesma rodada: {llm_tags}')
    if not args.db.is_dir():
        raise FileNotFoundError(f'P0 CONTROLADO indisponível: {args.db}. '
                                'Não use a pasta VECTOR_DB original neste protocolo.')
    import chromadb
    from langchain_huggingface import HuggingFaceEmbeddings
    col = chromadb.PersistentClient(path=str(args.db)).get_collection(COLLECTION, embedding_function=None)
    if col.count() != 6900:
        raise ValueError(f'Índice P0 controlado incorreto: {col.count()} chunks; esperados 6900')
    encoder = HuggingFaceEmbeddings(model_name=MODEL)
    if len(encoder.embed_query('Amazon')) != 768:
        raise ValueError('Encoder incompatível com P0 (dimensão diferente de 768)')
    rows, ranks = [], []
    for qid in ids:
        target = canonicalize_target(q[qid]['capitulo_alvo'])
        for variant in VARIANTS:
            if audit[(qid, variant)]['approved'] != '1':
                continue
            query = cache[(qid, variant)]['paraphrase']
            result = col.query(query_embeddings=[encoder.embed_query(query)], n_results=10,
                               include=['metadatas', 'distances'])
            if len(result['ids'][0]) != 10:
                raise ValueError(f'Q{qid}/{variant}: Top-10 incompleto')
            chapters = []
            for rank, (cid, meta, dist) in enumerate(zip(result['ids'][0], result['metadatas'][0], result['distances'][0]), 1):
                chapter = canonicalize_chunk(meta)
                chapters.append(chapter)
                ranks.append({'id_questao': qid, 'variant': variant, 'rank': rank,
                              'chunk_id': cid, 'chapter_id': chapter, 'target': target,
                              'hit': int(chapter == target), 'distance': float(dist),
                              'source': meta.get('source', '')})
            measures = metric(chapters, target)
            rows.append({'id_questao': qid, 'variant': variant, 'tipo': q[qid]['tipo'],
                         'dificuldade': q[qid]['dificuldade'], 'target': target,
                         'audit_status': audit[(qid, variant)]['status_auditoria'],
                         'effective_paraphrase': int(query != q[qid]['query']), **measures})
            print(f'Q{qid}/{variant}: Hit@10={measures["hit10"]}, MRR@10={measures["mrr10"]:.3f}')
    coverage = [{'id_questao': qid, 'P6_status': audit[(qid, 'P6')]['status_auditoria'],
                 'P7_status': audit[(qid, 'P7')]['status_auditoria'],
                 'both_approved': int(qid in pair_ids)} for qid in ids]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'metrics.csv', rows, list(rows[0]))
    write_csv(args.output / 'rankings.csv', ranks, list(ranks[0]))
    write_csv(args.output / 'coverage.csv', coverage, list(coverage[0]))
    manifest = {'protocol': 'P6-P7-persona-v3', 'ids_requested': ids,
                'approved_ids_per_variant': approved_ids, 'paired_ids': pair_ids,
                'no_fallback': True, 'baseline_p0_read_from_historical_csv': True,
                'target_is_operational_chapter_origin': True,
                'qa_hash': sha256(QUESTIONS), 'paraphrases_hash': sha256(args.cache),
                'audit_hash': sha256(args.review), 'history_hash': sha256(args.history),
                'db_path': str(args.db), 'collection': COLLECTION, 'chunks': 6900,
                'encoder': MODEL, 'top_k': 10, 'prompt_version': PROMPT_VERSION,
                'prompt_hashes': {v: fingerprint(PROMPTS[v]) for v in VARIANTS},
                'generation_options': GENERATION_OPTIONS,
                'retry_policy_version': RETRY_POLICY_VERSION,
                'retry_template_sha256': fingerprint(RETRY_TEMPLATE),
                'retry_attempts_by_query': {str(qid): {v: len(cache[(qid,v)]['attempts'])
                    for v in VARIANTS} for qid in ids},
                'llm_tags': sorted({cache[(qid,v)]['llm'] for qid in ids for v in VARIANTS}),
                'run_utc': datetime.now(timezone.utc).isoformat()}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Avaliação P6/P7 salva em {args.output}; pares aprovados: {len(pair_ids)}/{len(ids)}')


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def lexical_terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def compare_p5(p5_file: Path, ids: list[int], baseline: dict[int, dict]):
    p5 = {}
    for row in read_csv(p5_file):
        qid = int(row['id_questao'])
        if qid not in ids:
            continue
        if qid in p5:
            raise ValueError(f'P5 duplicado: Q{qid}')
        for k in K:
            col = f'P0_hit{k}'
            if col not in row or abs(float(row[col]) - baseline[qid][f'hit{k}']) > 1e-8:
                if qid in ids:
                    raise ValueError(f'P5 usa P0 diferente no Q{qid}. Não compare índices diferentes.')
        if qid in ids and abs(float(row['P0_mrr10']) - baseline[qid]['mrr10']) > 1e-8:
            raise ValueError(f'P5 usa P0 diferente no Q{qid}.')
        p5[qid] = {f'hit{k}': float(row[f'P5_hit{k}']) for k in K}
        p5[qid]['mrr10'] = float(row['P5_mrr10'])
        p5[qid]['query_source'] = row.get('query_source', '')
    absent = set(ids) - set(p5)
    if absent:
        raise ValueError(f'P5 sem métricas para {sorted(absent)}')
    return p5


def analyze(args):
    q = questions()
    manifest = json.loads((args.evaluation / 'manifest.json').read_text(encoding='utf-8'))
    ids = list(map(int, manifest['paired_ids']))
    # Mantém a comparação justa: SOMENTE perguntas com ambas as personas aprovadas.
    if not ids:
        raise ValueError('Sem questões aprovadas nas duas personas')
    raw_metrics = read_csv(args.evaluation / 'metrics.csv')
    metrics = {(int(r['id_questao']), r['variant']): r for r in raw_metrics}
    raw_ranks = read_csv(args.evaluation / 'rankings.csv')
    rankings = {}
    for r in raw_ranks:
        rankings.setdefault((int(r['id_questao']), r['variant']), {})[int(r['rank'])] = r['chunk_id']
    old_p0 = load_p0_history(args.history, ids, q)
    baseline = {qid: metric([r['retrieved_canonical'] for r in old_p0[qid]],
                            canonicalize_target(q[qid]['capitulo_alvo'])) for qid in ids}
    p5 = compare_p5(args.p5_metrics, ids, baseline) if args.p5_metrics else {}
    cache = cache_records(args.cache)
    if sha256(args.cache) != manifest['paraphrases_hash']:
        raise ValueError('Cache alterado após a execução. Use a versão congelada da auditoria.')
    if sha256(args.history) != manifest['history_hash']:
        raise ValueError('Ranking histórico P0 foi alterado após a execução.')
    pairs, lexical, summary = [], [], []
    for qid in ids:
        obj = {'id_questao': qid, 'tipo': q[qid]['tipo'], 'dificuldade': q[qid]['dificuldade']}
        for variant in ('P0', 'P5', 'P6', 'P7'):
            if variant == 'P0':
                measures = baseline[qid]
            elif variant == 'P5':
                if not p5:
                    continue
                measures = p5[qid]
                obj['P5_query_source'] = measures['query_source']
            else:
                row = metrics.get((qid, variant))
                if not row:
                    raise ValueError(f'Falta métrica: Q{qid} {variant}')
                measures = {f'hit{k}': float(row[f'hit{k}']) for k in K}
                measures['mrr10'] = float(row['mrr10'])
            for key in [*(f'hit{k}' for k in K), 'mrr10']:
                obj[f'{variant}_{key}'] = float(measures[key])
        for v in VARIANTS:
            obj[f'delta_{v}_P0_mrr10'] = obj[f'{v}_mrr10'] - obj['P0_mrr10']
            obj[f'delta_{v}_P0_hit10'] = obj[f'{v}_hit10'] - obj['P0_hit10']
        obj['delta_P7_P6_mrr10'] = obj['P7_mrr10'] - obj['P6_mrr10']
        obj['delta_P7_P6_hit10'] = obj['P7_hit10'] - obj['P6_hit10']
        set6 = set(rankings[(qid, 'P6')].values())
        set7 = set(rankings[(qid, 'P7')].values())
        set0 = {x['chunk_id'] for x in old_p0[qid]}
        obj.update({'overlap_P6_P7_top10': jaccard(set6, set7),
                    'overlap_P6_P0_top10': jaccard(set6, set0),
                    'overlap_P7_P0_top10': jaccard(set7, set0)})
        pairs.append(obj)
        original = q[qid]['query']
        for variant in VARIANTS:
            rewritten = cache[(qid, variant)]['paraphrase']
            lexical.append({'id_questao': qid, 'variant': variant,
                            'n_tokens_original': len(re.findall(r'\w+', original)),
                            'n_tokens_paraphrase': len(re.findall(r'\w+', rewritten)),
                            'lexical_jaccard': jaccard(lexical_terms(original), lexical_terms(rewritten)),
                            'character_count': len(rewritten)})
    variations = ('P0', 'P5', 'P6', 'P7') if p5 else ('P0', 'P6', 'P7')
    subsets = [('all_paired', pairs), ('exclude_pilot_Q11', [r for r in pairs if r['id_questao'] != 11])]
    for field in ('tipo', 'dificuldade'):
        for v in sorted({r[field] for r in pairs}):
            subsets.append((f'{field}={v}', [r for r in pairs if r[field] == v]))
    for name, subset in subsets:
        if not subset:
            continue
        for v in variations:
            s = {'subset': name, 'variant': v, 'n': len(subset)}
            for m in [*(f'hit{k}' for k in K), 'mrr10']:
                s[m] = sum(r[f'{v}_{m}'] for r in subset) / len(subset)
            summary.append(s)
    destination = args.output or args.evaluation / 'analysis'
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Análise já existe: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'paired_comparisons.csv', pairs, list(pairs[0]))
    write_csv(destination / 'summary.csv', summary, list(summary[0]))
    write_csv(destination / 'lexical_diagnostics.csv', lexical, list(lexical[0]))
    report = {'n_paired': len(ids), 'n_selected': len(manifest['ids_requested']),
              'p5_included': bool(p5), 'p5_mode': 'existing_audited_policy_as_recorded; may include fallback',
              'interpretation': 'Hit por capítulo de origem, não relevância total de todos os chunks',
              'mean_delta_p7_minus_p6_mrr10': sum(r['delta_P7_P6_mrr10'] for r in pairs)/len(pairs),
              'p7_better_mrr': sum(r['delta_P7_P6_mrr10'] > 0 for r in pairs),
              'p6_better_mrr': sum(r['delta_P7_P6_mrr10'] < 0 for r in pairs),
              'same_mrr': sum(r['delta_P7_P6_mrr10'] == 0 for r in pairs),
              'p5_metrics_source': str(args.p5_metrics) if args.p5_metrics else None,
              'p5_metrics_sha256': sha256(args.p5_metrics) if args.p5_metrics else None}
    (destination / 'analysis_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Comparação pareada pronta: {destination} (n={len(ids)}; P5 incluída={bool(p5)})')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for action, fn in [('generate', generate), ('review', review), ('evaluate', evaluate), ('analyze', analyze)]:
        sub = subs.add_parser(action)
        sub.set_defaults(func=fn)
        sub.add_argument('--cache', type=Path, default=CACHE_DEFAULT)
        if action in ('generate', 'evaluate'):
            sub.add_argument('--ids', default='1,2,3', help='1,2,3 ou all para 130')
        if action == 'generate':
            sub.add_argument('--llm', default='qwen2.5:3b')
        if action in ('review', 'evaluate'):
            sub.add_argument('--review', type=Path, default=REVIEW_DEFAULT)
        if action == 'evaluate':
            sub.add_argument('--db', type=Path, default=DB,
                             help='Chroma P0 CONTROLADO (mesmo usado em run_p5_query_rewriting.py)')
            sub.add_argument('--history', type=Path, default=HISTORY)
            sub.add_argument('--output', type=Path, required=True)
        if action == 'analyze':
            sub.add_argument('--evaluation', type=Path, required=True)
            sub.add_argument('--history', type=Path, default=HISTORY)
            sub.add_argument('--p5-metrics', type=Path, default=None,
                             help='paired_metrics.csv dos resultados já auditados da P5; nunca recalcula P5')
            sub.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
