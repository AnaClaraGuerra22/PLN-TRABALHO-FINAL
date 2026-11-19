"""Testes leves, sem acesso a Ollama, banco ou GPU.
Execute no projeto TRAB FINAL: python -m unittest discover -s tests -p 'test_p6_p7_extension.py' -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_p6_p7_extension as exp

class TestPersonas(unittest.TestCase):
    def test_duas_personas_distintas(self):
        self.assertNotEqual(exp.PROMPTS['P6'], exp.PROMPTS['P7'])
        self.assertIn('NON-EXPERT', exp.PROMPTS['P6'])
        self.assertIn('RESEARCHER-style', exp.PROMPTS['P7'])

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
        self.assertIn('RESEARCHER-style', exp.PROMPTS['P7'])
        self.assertIn('v2', exp.PROMPT_VERSION)
        self.assertIn('personas_p6_p7_v2', str(exp.OUT))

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

if __name__ == '__main__':
    unittest.main()
