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
        fixed=m.parse_judge_json(json.dumps(j),'P5')
        self.assertEqual(fixed['adequacao_persona'],'NAO_APLICAVEL')
        self.assertEqual(fixed['adequacao_persona_bruta'],'ADEQUADA')
        self.assertEqual(fixed['equivalencia'],'EQUIVALENTE')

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


class TestGroqSdkAndStop(unittest.TestCase):
    def test_provider_blocked_error_is_runtime_error(self):
        self.assertTrue(issubclass(m.ProviderBlockedError, RuntimeError))

    def test_groq_sdk_rejects_403_without_retries(self):
        from unittest.mock import patch
        import sys, types
        class FakeResponse:
            text = 'error code: 1010'
        class FakeStatus(Exception):
            status_code = 403
            response = FakeResponse()
        class FakeGroq:
            def __init__(self, **kwargs):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
            def create(self, **kwargs):
                raise FakeStatus()
        mockmodule = types.SimpleNamespace(Groq=FakeGroq, APIStatusError=FakeStatus, APIConnectionError=Exception)
        with patch.dict(sys.modules, {'groq': mockmodule}):
            with self.assertRaises(m.ProviderBlockedError):
                m.groq_chat_sdk('openai/gpt-oss-120b', 'system', 'user', 'dummy', 20)

    def test_groq_sdk_valid_response(self):
        from unittest.mock import patch
        import sys, types
        payload = {'equivalencia':'EQUIVALENTE','adequacao_persona':'NAO_APLICAVEL','gravidade':'NENHUMA','tipos_desvio':[],'justificativa':'Reformulação equivalente','confianca':0.90}
        class FakeGroq:
            def __init__(self, **kwargs):
                self.chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
            def create(self, **kwargs):
                self.kwargs=kwargs
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(payload)))])
        mockmodule = types.SimpleNamespace(Groq=FakeGroq, APIStatusError=Exception, APIConnectionError=Exception)
        with patch.dict(sys.modules, {'groq': mockmodule}):
            raw=m.groq_chat_sdk('openai/gpt-oss-120b', 'system', 'user', 'dummy', 20)
            self.assertEqual(m.parse_judge_json(raw,'P5')['equivalencia'],'EQUIVALENTE')


class TestP5NeutralResponseHandling(unittest.TestCase):
    def payload(self, style):
        return json.dumps({'equivalencia':'EQUIVALENTE',
                           'adequacao_persona':style,'gravidade':'NENHUMA',
                           'tipos_desvio':[],
                           'justificativa':'Mantém as restrições da pergunta original.',
                           'confianca':0.93}, ensure_ascii=False)

    def row(self):
        return {'id_questao':1,'variant':'P5','original':'What are the causes?',
                'paraphrase':'Which causes explain this?',
                'mechanical_flags':[],'jaccard':0.2,'hash_entrada':'x'}

    def test_p5_format_mismatch_safely_normalized(self):
        for style in ('ADEQUADA','PARCIAL','INADEQUADA','NAO_APLICAVEL'):
            with self.subTest(style=style):
                v=m.parse_judge_json(self.payload(style),'P5')
                self.assertEqual(v['adequacao_persona'],'NAO_APLICAVEL')
                self.assertEqual(v['adequacao_persona_bruta'],style)
                verdict=m.decisions(self.row(),[{'julgamento':v}],1)
                if style in ('PARCIAL','INADEQUADA'):
                    self.assertEqual(verdict['decision'],'REVISAR_AUTO')
                else:
                    self.assertEqual(verdict['decision'],'FAVORAVEL_AUTO')

    def test_p5_semantic_failure_not_overridden(self):
        p=json.loads(self.payload('ADEQUADA'))
        p['equivalencia']='NAO_EQUIVALENTE'
        v=m.parse_judge_json(json.dumps(p),'P5')
        self.assertEqual(m.decisions(self.row(),[{'julgamento':v}],1)['decision'],'DESFAVORAVEL_AUTO')

    def test_other_persona_styles_not_normalized(self):
        v=m.parse_judge_json(self.payload('PARCIAL'),'P6')
        self.assertEqual(v['adequacao_persona'],'PARCIAL')

    def test_raw_style_preserved_in_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            v=m.parse_judge_json(self.payload('ADEQUADA'),'P5')
            m.render_report([self.row()],{(1,'P5',1):{'julgamento':v,'model':'teste'}},Path(tmp),1)
            import csv
            with open(Path(tmp)/'auditoria_390.csv',encoding='utf-8-sig',newline='') as f:
                a=list(csv.DictReader(f))[0]
            self.assertEqual(a['adequacao_persona_juiz'],'NAO_APLICAVEL')
            self.assertEqual(a['adequacao_persona_bruta_juiz'],'ADEQUADA')
