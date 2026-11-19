"""Testes leves, sem acesso a Ollama, banco ou GPU.
Execute no projeto TRAB FINAL: python -m unittest discover -s tests -p 'test_p6_p7_extension.py' -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_p6_p7_extension as exp

class TestPersonas(unittest.TestCase):
    def test_duas_personas_distintas(self):
        self.assertNotEqual(exp.PROMPTS['P6'], exp.PROMPTS['P7'])
        self.assertIn('NON-EXPERT', exp.PROMPTS['P6'])
        self.assertIn('SCIENTIFIC RESEARCHER', exp.PROMPTS['P7'])

    def test_risco_de_duas_perguntas(self):
        f = exp.generation_flags('What is X?', 'What is X? What is Y?')
        self.assertIn('FORMATO_PERGUNTA', f)

    def test_risco_de_instrucao_extra(self):
        f = exp.generation_flags('What is X?', 'Please provide insights from a research perspective: what is X?')
        self.assertIn('INSTRUCAO_EXTRA_OU_ENCHIMENTO', f)

    def test_numeros_e_negacao(self):
        f = exp.generation_flags('List three cases where X is not Y?', 'List four cases where X is Y?')
        self.assertIn('NUMEROS_DIFERENTES', f)
        self.assertIn('NEGACOES_DIFERENTES', f)

    def test_perdas_que_o_piloto_revelou(self):
        original = ('How much carbon is stored in the Amazon forest biome in above- and '
                    'below-ground vegetation biomass, and what are the total carbon stocks including soil?')
        merged = ('What are the total carbon stocks in the Amazon forest biome, including '
                  'above- and below-ground vegetation biomass and soil?')
        self.assertIn('POSSIVEL_FUSAO_DE_QUANTIDADES', exp.generation_flags(original, merged))

        original2 = ('What was the main outcome of the "Peasant Knowledge for '
                     'Territorial Planning" experience in Caquetá, Colombia?')
        rewritten2 = ('What were the key outcomes of the "Peasant Knowledge for '
                      'Territorial Planning" experience in Caquetá, Colombia, and how were they achieved?')
        flags = exp.generation_flags(original2, rewritten2)
        self.assertIn('RESULTADO_SINGULAR_VIROU_PLURAL', flags)
        self.assertIn('SOLICITACAO_EXTRA_SOBRE_COMO', flags)

    def test_prontuario_p7_sem_perda_de_tres(self):
        original = 'What are three historical or cultural factors that contributed to X?'
        bad = 'What historical or cultural factors contributed to X?'
        self.assertIn('NUMEROS_DIFERENTES', exp.generation_flags(original, bad))

    def test_exemplos_com_ambas_as_personas(self):
        self.assertIn('Reservoir A', exp.PROMPTS['P6'])
        self.assertIn('Reservoir A', exp.PROMPTS['P7'])
        self.assertIn('everyday', exp.PROMPTS['P6'])
        self.assertIn('SCIENTIFIC RESEARCHER', exp.PROMPTS['P7'])
        self.assertIn('v3', exp.PROMPT_VERSION)
        self.assertIn('personas_p6_p7_v3', str(exp.OUT))

    def test_lexical_jaccard(self):
        self.assertAlmostEqual(exp.jaccard({'a','b'}, {'a','c'}), 1/3)

    def test_sem_cache_duplicado(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'input.jsonl'
            row = '{"id_questao":1,"variant":"P6"}\n'
            p.write_text(row + row, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicado'):
                exp.cache_records(p)

    def test_auditoria_nao_aceita_pendente(self):
        self.assertNotIn(('REVISAR','1'), exp.ALLOWED_STATES)
        self.assertIn(('REVISAR','0'), exp.ALLOWED_STATES)
        self.assertIn(('SEM_ALTERACAO','0'), exp.ALLOWED_STATES)
        self.assertNotIn(('SEM_ALTERACAO','1'), exp.ALLOWED_STATES)

    def test_nao_reescreve_baseline(self):
        self.assertEqual(exp.VARIANTS, ('P6', 'P7'))
        self.assertIn('CONTROLLED', str(exp.DB).upper())

    def test_aspas_exatas_e_aspas_originais(self):
        original = ('What was the result of the "Peasant Knowledge for Territorial Planning" '
                    'initiative and the “Community Soil Study” project?')
        self.assertEqual(exp.quoted_spans(original), [
            '"Peasant Knowledge for Territorial Planning"', '“Community Soil Study”'])
        correct = original.replace('What was the result', 'Which result was obtained')
        self.assertNotIn('QUOTED_SPANS_ALTERADOS', exp.generation_flags(original, correct))
        altered = correct.replace('Planning', 'Management')
        self.assertIn('QUOTED_SPANS_ALTERADOS', exp.generation_flags(original, altered))
        changed_delimiters = correct.replace('“Community Soil Study”', '"Community Soil Study"')
        self.assertIn('QUOTED_SPANS_ALTERADOS', exp.generation_flags(original, changed_delimiters))

    def test_aspas_inglesas_nao_se_confundem_com_contracao(self):
        self.assertEqual(exp.quoted_spans("What's the outcome of 'Study A' and ‘Study B’?"),
                         ["'Study A'", '‘Study B’'])
        self.assertEqual(exp.quoted_spans("What's happening?"), [])

    def test_aspas_adicionadas_na_saida_sao_bloqueadas(self):
        self.assertIn('QUOTED_SPANS_ALTERADOS', exp.blocking_flags(
            'What is X?', 'What is "X"?'))
        self.assertIn('QUOTED_SPANS_ALTERADOS', exp.blocking_flags(
            'What does "X" mean?', 'What does X mean?'))

    def test_regeneracao_controlada_com_uma_unica_tentativa(self):
        original = 'What were three findings from "Forest A"?'
        candidates = iter([
            'What were four findings from "Forest B"?',
            'Which three findings came from "Forest A"?'])
        with patch.object(exp, 'local_rewrite', side_effect=lambda *a, **kw: next(candidates)) as mocked:
            paraphrase, attempts = exp.generation_with_retry(original, 'P7', 'qwen2.5:3b')
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(len(attempts), 2)
        self.assertIn('QUOTED_SPANS_ALTERADOS', attempts[0]['flags'])
        self.assertIn('NUMEROS_DIFERENTES', attempts[0]['flags'])
        self.assertEqual(attempts[1]['flags'], [])
        self.assertEqual(paraphrase, attempts[1]['paraphrase'])
        self.assertEqual(attempts[1]['kind'], 'corrective')

    def test_sem_retentativa_quando_saida_valida(self):
        with patch.object(exp, 'local_rewrite', return_value='Which three findings came from "Forest A"?') as f:
            _, attempts = exp.generation_with_retry('What were three findings from "Forest A"?', 'P7', 'qwen2.5:3b')
        self.assertEqual(f.call_count, 1)
        self.assertEqual(len(attempts), 1)

    def test_segunda_saida_ruim_ainda_fica_sinalizada(self):
        original = 'List three insights from "Forest A"?'
        with patch.object(exp, 'local_rewrite', return_value='List four insights from "Forest B"?') as f:
            candidate, attempts = exp.generation_with_retry(original, 'P6', 'qwen2.5:3b')
        self.assertEqual(f.call_count, 2)
        self.assertEqual(candidate, attempts[1]['paraphrase'])
        self.assertIn('QUOTED_SPANS_ALTERADOS', attempts[1]['flags'])
        self.assertIn('NUMEROS_DIFERENTES', exp.blocking_flags(original, candidate))

    def test_saida_identica_entre_personas_dispara_tentativa(self):
        original = 'What is the main result of "Program A"?'
        candidates = iter(['What is the principal result of "Program A"?',
                           'Which outcome was most important for "Program A"?'])
        with patch.object(exp, 'local_rewrite', side_effect=lambda *a, **kw: next(candidates)) as f:
            candidate, attempts = exp.generation_with_retry(
                original, 'P7', 'qwen2.5:3b', sibling='What is the principal result of "Program A"?')
        self.assertEqual(f.call_count, 2)
        self.assertIn('PERSONAS_INDISTINTAS', attempts[0]['flags'])
        self.assertNotIn('PERSONAS_INDISTINTAS', attempts[1]['flags'])
        self.assertNotEqual(candidate, attempts[0]['paraphrase'])

    def test_bloqueio_auto_de_aprovacao_violando_aspas(self):
        orig = 'What is the result of "Program A"?'
        altered = 'What is the principal outcome of "Program B"?'
        self.assertIn('QUOTED_SPANS_ALTERADOS', exp.blocking_flags(orig, altered))
        self.assertIn(('EQUIVALENTE', '1'), exp.ALLOWED_STATES)
        self.assertNotIn(('SEM_ALTERACAO', '1'), exp.ALLOWED_STATES)

    def test_nao_altera_p5_e_base_controlada(self):
        self.assertEqual(exp.VARIANTS, ('P6', 'P7'))
        self.assertIn('CONTROLLED', str(exp.DB).upper())
        self.assertNotIn('P5', exp.OUT.name)

    def test_auditoria_impede_aprovacao_de_aspas_modificadas(self):
        import csv
        source = {'query': 'What happened in "Project A"?', 'capitulo_alvo': 'Capítulo 1'}
        bad = 'What was the outcome of "Project B"?'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'questions.jsonl'
            path.write_text('{}', encoding='utf-8')
            item = {
                'id_questao': 1, 'variant': 'P6', 'original': source['query'],
                'paraphrase': bad, 'prompt_version': exp.PROMPT_VERSION,
                'prompt_sha256': exp.fingerprint(exp.PROMPTS['P6']),
                'questions_sha256': exp.sha256(path),
                'options': exp.GENERATION_OPTIONS,
                'retry_policy_version': exp.RETRY_POLICY_VERSION,
                'retry_template_sha256': exp.fingerprint(exp.RETRY_TEMPLATE),
                'attempts': [{'attempt': 1, 'paraphrase': bad, 'flags': [], 'kind': 'initial'}],
                'llm': 'qwen2.5:3b',
            }
            review = Path(tmp) / 'review.csv'
            with review.open('w', encoding='utf-8', newline='') as out:
                writer = csv.DictWriter(out, fieldnames=['id_questao', 'variant',
                    'original', 'paraphrase', 'prompt_sha256', 'status_auditoria', 'approved'])
                writer.writeheader()
                writer.writerow({'id_questao': 1, 'variant': 'P6', 'original': source['query'],
                    'paraphrase': bad, 'prompt_sha256': item['prompt_sha256'],
                    'status_auditoria': 'EQUIVALENTE', 'approved': '1'})
            with patch.object(exp, 'QUESTIONS', path):
                with self.assertRaisesRegex(ValueError, 'EQUIVALENTE proibido'):
                    exp.audited_rows({1: source}, {(1, 'P6'): item}, review, [1])

    def test_cache_rejeita_versao_anterior(self):
        source = {'query': 'What is X?'}
        item = {'id_questao': 1, 'variant': 'P6', 'original': 'What is X?',
                'prompt_version': 'persona-query-paraphrase-v2-controlled-examples',
                'prompt_sha256': exp.fingerprint(exp.PROMPTS['P6']),
                'questions_sha256': 'unused', 'options': exp.GENERATION_OPTIONS}
        with self.assertRaisesRegex(ValueError, 'Cache incompatível'):
            exp.ensure_compatible(item, source)

if __name__ == '__main__':
    unittest.main()
