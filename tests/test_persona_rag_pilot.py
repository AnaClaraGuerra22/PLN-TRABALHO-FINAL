"""Testes isolados: não usam modelos, Groq ou arquivos pessoais."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_persona_rag_pilot as p


def save_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class FakeClient:
    def __init__(self):
        self.calls = []
        self.seeds = []
    def reset(self):
        pass
    def set_seed(self, seed):
        self.seeds.append(seed)
    def tokenize(self, prompt, add_bos=False):
        return [1] * 100
    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"text": f"synthetic response {len(self.calls)}"}]}


class FakeLlamaCpp:
    instances = []
    def __init__(self, **kwargs):
        self.client = FakeClient()
        self.instances.append(self)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        qas = []
        paras = []
        audit = []
        for qid in range(1, 131):
            question = f"Question {qid} original?"
            qas.append({"id_questao": qid, "conjunto_curado": {"pergunta": question, "resposta_esperada": f"Gold {qid}"},
                "metadados_pergunta": {"capitulo_alvo": "Capítulo 6", "tipo": "Direct", "dificuldade": "Hard"}})
            row = {"id_questao": qid, "capitulo": "Capítulo 6", "P0_original": question,
                "P5_neutra_GPT6": f"Question {qid} neutral?", "P6_leigo_GPT6": f"Question {qid} lay?",
                "P7_cientista_GPT6": f"Question {qid} scientist?"}
            paras.append(row)
            for v in p.VARIANTS[1:]:
                audit.append({"id_questao": qid, "variant": v, "original": question,
                    "paraphrase": row[p.COLUMNS[v]],
                    "parecer_automatico": "FAVORAVEL_AUTO" if qid == 1 else "PENDENTE_JUIZ",
                    "n_julgamentos": 2 if qid == 1 else 0, "approved": 0})
        (self.root / "SPAmazon-QA.json").write_text(json.dumps(qas), encoding="utf-8")
        base = self.root / "results/personas_gpt6"
        save_csv(base / "P0_P5_P6_P7_GPT6_130.csv", list(paras[0]), paras)
        save_csv(base / "auditoria_automatica_v1/auditoria_390.csv", list(audit[0]), audit)
        save_csv(base / "auditoria_automatica_v1/trios_favoraveis_auto.csv", ["id_questao"], [{"id_questao": 1}])
        ranks = {v: [] for v in p.VARIANTS}
        chunks = []
        for v in p.VARIANTS:
            for rank in range(1, 11):
                cid = f"synthetic-{v}-{rank}"
                ranks[v].append({"id_questao": 1, "variant": v, "rank": rank, "chunk_id": cid})
                chunks.append({"chunk_id": cid, "document": f"Source {v} chunk {rank}",
                    "metadata": {"source": f"synthetic_{v}.pdf", "page": 1, "chapter_number": "6"}})
        for i in range(6900 - len(chunks)):
            chunks.append({"chunk_id": f"filler-{i}", "document": "Unused", "metadata": {}})
        p0_chunks = self.root / "data/reference/p0_chunks.jsonl"
        p0_chunks.parent.mkdir(parents=True, exist_ok=True)
        p0_chunks.write_text("".join(json.dumps(x) + "\n" for x in chunks), encoding="utf-8")
        save_csv(self.root / "results/raw/controlled_rankings.csv", list(ranks["P0"][0]), ranks["P0"])
        save_csv(base / "recuperacao_exploratoria_p5/todos_130/rankings.csv", list(ranks["P5"][0]), ranks["P5"])
        save_csv(base / "recuperacao_exploratoria/todos_130/rankings.csv", list(ranks["P6"][0]), ranks["P6"] + ranks["P7"])
        self.model = self.root / "ClimateChat.synthetic.gguf"
        self.model.write_bytes(b"fake_model_only_for_unittest")
        self.out = self.root / "results/personas_gpt6/geracao_rag_piloto_v1"
        self.args = p.parser().parse_args(["preflight", "--qa", str(self.root / "SPAmazon-QA.json"),
            "--paraphrases", str(base / "P0_P5_P6_P7_GPT6_130.csv"),
            "--audit", str(base / "auditoria_automatica_v1/auditoria_390.csv"),
            "--triads", str(base / "auditoria_automatica_v1/trios_favoraveis_auto.csv"),
            "--p0-ranks", str(self.root / "results/raw/controlled_rankings.csv"),
            "--p5-ranks", str(base / "recuperacao_exploratoria_p5/todos_130/rankings.csv"),
            "--p67-ranks", str(base / "recuperacao_exploratoria/todos_130/rankings.csv"),
            "--p0-chunks", str(p0_chunks), "--model", str(self.model), "--outdir", str(self.out)])

    def test_preflight_variant_questions_and_contexts(self):
        plan, meta, _ = p.prepare(self.args)
        self.assertEqual(len(plan), 4)
        self.assertEqual(meta["n_original_chunks"], 6900)
        self.assertEqual([r["variant"] for r in plan], list(p.VARIANTS))
        self.assertEqual(plan[0]["pergunta"], "Question 1 original?")
        self.assertEqual(plan[2]["pergunta"], "Question 1 lay?")
        self.assertIn("[Trecho 1]: Source P6 chunk 1", plan[2]["prompt"])
        self.assertIn("Question: Question 1 lay?", plan[2]["prompt"])
        self.assertNotEqual(plan[0]["prompt_sha256"], plan[2]["prompt_sha256"])
        self.assertEqual(p.sha256_text(p.PROMPT_TEMPLATE), "bf9a9226eb9df58a84d4deb6e576645e1fdb0c1b62440c024226f701a8cbc11a")

    def test_reject_non_candidate(self):
        self.args.ids = "24"
        with self.assertRaisesRegex(ValueError, "não constam"):
            p.prepare(self.args)

    def test_reject_input_mismatch(self):
        audit_file = Path(self.args.audit)
        rows = p.csv_rows(audit_file, {"id_questao", "variant"})
        rows[0]["paraphrase"] = "Changed meaning?"
        save_csv(audit_file, list(rows[0]), rows)
        with self.assertRaisesRegex(ValueError, "difere do CSV"):
            p.prepare(self.args)

    def test_incremental_generate_resume_and_manifest(self):
        plan, meta, _ = p.prepare(self.args)
        fakepackage = types.ModuleType("langchain_community")
        fakellms = types.ModuleType("langchain_community.llms")
        fakellms.LlamaCpp = FakeLlamaCpp
        self.args.ack_automatic_only = True
        self.args.max_new = 2
        with patch.dict(sys.modules, {"langchain_community": fakepackage, "langchain_community.llms": fakellms}):
            p.run_generate(self.args, plan, meta)
            saved = p.read_outputs(self.out / "answers.jsonl", plan)
            self.assertEqual(len(saved), 2)
            self.assertEqual(saved[0]["variant"], "P0")
            self.assertEqual(saved[1]["variant"], "P5")
            self.assertEqual(FakeLlamaCpp.instances[-1].client.seeds, [42, 42])
            p.run_generate(self.args, plan, meta)
            saved = p.read_outputs(self.out / "answers.jsonl", plan)
            self.assertEqual([r["variant"] for r in saved], list(p.VARIANTS))
            self.assertEqual(len(saved), 4)
            self.args.max_new = None
            p.run_generate(self.args, plan, meta)
            self.assertEqual(len(p.read_outputs(self.out / "answers.jsonl", plan)), 4)
        p.export_judge(self.args, plan)
        out = p.csv_rows(self.out / "judge_inputs_PENDENTE.csv", {"pergunta", "resposta_rag"})
        self.assertEqual(len(out), 4)
        self.assertEqual(out[2]["pergunta"], "Question 1 lay?")

    def test_audit_growth_does_not_invalidate_completed_cohort(self):
        plan, meta, _ = p.prepare(self.args)
        audit_file = Path(self.args.audit)
        rows = p.csv_rows(audit_file, {"id_questao", "variant"})
        rows[-1]["parecer_automatico"] = "DESFAVORAVEL_AUTO"
        save_csv(audit_file, list(rows[0]), rows)
        new_plan, new_meta, _ = p.prepare(self.args)
        self.assertEqual(meta["selected_audit_sha256"], new_meta["selected_audit_sha256"])
        self.assertEqual(meta["input_sha256"], new_meta["input_sha256"])
        self.assertEqual([x["prompt_sha256"] for x in plan], [x["prompt_sha256"] for x in new_plan])

    def test_manifest_refuses_changed_input(self):
        plan, meta, _ = p.prepare(self.args)
        self.args.ack_automatic_only = True
        self.args.max_new = 1
        fakepackage = types.ModuleType("langchain_community")
        fakellms = types.ModuleType("langchain_community.llms")
        fakellms.LlamaCpp = FakeLlamaCpp
        with patch.dict(sys.modules, {"langchain_community": fakepackage, "langchain_community.llms": fakellms}):
            p.run_generate(self.args, plan, meta)
            meta2 = {**meta, "input_sha256": {**meta["input_sha256"], "qa": "tampered"}}
            with self.assertRaisesRegex(ValueError, "incompatível"):
                p.run_generate(self.args, plan, meta2)


if __name__ == "__main__":
    unittest.main()
