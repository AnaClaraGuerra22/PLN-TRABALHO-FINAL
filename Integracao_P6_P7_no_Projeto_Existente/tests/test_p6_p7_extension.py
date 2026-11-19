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
        self.assertIn('non-specialist', exp.PROMPTS['P6'])
        self.assertIn('researcher', exp.PROMPTS['P7'])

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

    def test_nao_reescreve_baseline(self):
        self.assertEqual(exp.VARIANTS, ('P6', 'P7'))
        self.assertIn('CONTROLLED', str(exp.DB).upper())

if __name__ == '__main__':
    unittest.main()
