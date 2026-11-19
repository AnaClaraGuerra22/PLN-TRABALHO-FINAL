import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'scripts'/'audit_gpt6_paraphrases.py'
spec=importlib.util.spec_from_file_location('audit_gpt6_paraphrases',path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class TestAudit(unittest.TestCase):
    def test_quoted_names_exact(self):
        a='What is the goal of "Peasant Knowledge for Territorial Planning"?'
        b='What is the aim of "Peasant Knowledge for Territorial Planning"?'
        self.assertNotIn('ASPAS_MODIFICADAS',m.mechanical_flags(a,b))
        self.assertIn('ASPAS_MODIFICADAS',m.mechanical_flags(a,b.replace('Territorial','Regional')))

    def test_quotes_reordered_permitted(self):
        self.assertEqual(m.quote_spans('"A" and "B"'),m.quote_spans('"B" then "A"'))

    def test_apostrophe_is_not_quote(self):
        self.assertFalse(m.quote_spans("Amazon's plants and people's health"))

    def test_number_words_and_digits(self):
        self.assertEqual(m.number_tokens('three reasons and 5 types'),m.number_tokens('3 reasons and five types'))
        self.assertIn('NUMEROS_DIFERENTES_REVISAR',m.mechanical_flags('Give three examples','Give two examples'))

    def test_negation_change(self):
        self.assertIn('NEGACOES_DIFERENTES_REVISAR',m.mechanical_flags('Why is it not safe?', 'Why is it safe?'))

    def test_no_change_flag(self):
        self.assertIn('SEM_ALTERACAO',m.mechanical_flags('What is carbon?','What is carbon?'))

    def test_personas_identical(self):
        self.assertIn('PERSONAS_IDENTICAS',m.mechanical_flags('What?','Why?', sibling='Why?'))

    def test_judge_parse(self):
        j={'equivalencia':'EQUIVALENTE','adequacao_persona':'NAO_APLICAVEL','gravidade':'NENHUMA','tipos_desvio':[],'justificativa':'Mantém a pergunta integralmente.','confianca':0.93}
        self.assertEqual(m.parse_judge_json(json.dumps(j),'P5')['equivalencia'],'EQUIVALENTE')
        j['adequacao_persona']='ADEQUADA'
        parsed = m.parse_judge_json(json.dumps(j),'P5')
        self.assertEqual(parsed['adequacao_persona'], 'NAO_APLICAVEL')
        self.assertEqual(parsed['adequacao_persona_bruta'], 'ADEQUADA')

        j['adequacao_persona'] = 'PARCIAL'
        parsed = m.parse_judge_json(json.dumps(j),'P5')
        self.assertEqual(parsed['adequacao_persona_bruta'], 'PARCIAL')

        row = {'variant': 'P5', 'mechanical_flags': []}
        records = [{'julgamento': parsed}, {'julgamento': parsed}]
        decision = m.decisions(row, records, 2)
        self.assertEqual(decision['decision'], 'REVISAR_AUTO')

    def test_no_auto_approval(self):
        row={'id_questao':1,'variant':'P6','original':'Why?', 'paraphrase':'For what reason?', 'mechanical_flags':[],'jaccard':0.1,'hash_entrada':'abc'}
        judgment={'equivalencia':'EQUIVALENTE','adequacao_persona':'ADEQUADA','gravidade':'NENHUMA','tipos_desvio':[],'justificativa':'Sentido preservado.','confianca':0.95}
        recs=[{'model':'test','julgamento':judgment}]*2
        with tempfile.TemporaryDirectory() as temp:
            m.render_report([row],{(1,'P6',1):recs[0],(1,'P6',2):recs[1]},Path(temp),2)
            lines=(Path(temp)/'auditoria_390.csv').read_text(encoding='utf-8-sig')
            self.assertIn('FAVORAVEL_AUTO',lines)
            self.assertIn('REVISAR,0,',lines)

    def test_cache_rejects_changed_input(self):
        row={'id_questao':1,'variant':'P5','hash_entrada':'abc'}
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cache.jsonl'
            p.write_text(json.dumps({'id_questao':1,'variant':'P5','hash_entrada':'OLD','protocolo':m.PROMPT_VERSION,'pass_no':1,'provider':'groq','model':'model'})+'\n')
            with self.assertRaises(RuntimeError):m.load_cache(p,[row])

if __name__=='__main__':
    unittest.main()
