# P5 neutra GPT-6 — extensão sem sobrescrita

Novos arquivos em `TRAB FINAL/results/personas_gpt6/`:
- `SPAmazon_QA_P0_P5_P6_P7_GPT6_130.xlsx`: comparativo completo, auditoria P5 e protocolo.
- `P0_P5_P6_P7_GPT6_130.csv`: quadro largo das quatro condições para as 130 perguntas.
- `review_P5_GPT6_PENDENTE.csv`: 130 registros P5, todos `REVISAR` e `approved=0`.
- `P5_GPT6_130.jsonl`: dados P5 em formato JSONL.
- `PROTOCOLO_PROMPT_P5_GPT6.md`: diretrizes e limitações da geração.

O script adicional `TRAB FINAL/scripts/run_gpt6_p5_retrieval.py` avalia P5 separadamente com o mesmo P0 histórico da P6/P7.

## Instalação
Extraia o ZIP **na raiz TRAB FINAL**, mantendo as subpastas `results/personas_gpt6` e `scripts`.

## Uso (a partir da raiz TRAB FINAL)
```
.\.venv\Scripts\Activate.ps1
python scripts/run_gpt6_p5_retrieval.py preflight
python scripts/run_gpt6_p5_retrieval.py retrieve --ids 1,2,3
python scripts/run_gpt6_p5_retrieval.py retrieve --ids all
```

Resultados da nova P5: `results/personas_gpt6/recuperacao_exploratoria_p5/todos_130/`.

**Importante:** este estudo é de recuperação semântica. Não há geração de respostas no AmazoniaExpert.IA nem avaliação por juiz LLM. Todos os textos P5 GPT-6 são propostas não auditadas. P5 antiga e P6/P7 GPT-6 já avaliadas não devem ser sobrescritas.
