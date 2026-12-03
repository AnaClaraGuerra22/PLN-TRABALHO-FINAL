# Protocolo de geração de paráfrases P5 — neutra (Ollama e GPT-6)

## Identificação

- **Base de entrada:** 130 perguntas científicas em inglês de `SPAmazon-QA.json`.
- **Variante:** P5 — neutra.
- **Uso do prompt:** protocolo de reformulação arquivado na execução Ollama e reutilizado na interação de geração com GPT-6 no ChatGPT, conforme confirmação da responsável pelo trabalho.
- **Resultados finais do artigo:** 130 perguntas reformuladas nessa condição, documentadas em `results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv`.
- **Processamento:** uma pergunta original por entrada, sem apresentação das respostas de referência ao gerador.

## Prompt de reformulação neutra utilizado

Texto integral preservado no campo `prompt` de `results/p5/pilot_prompt_v2/paraphrases.jsonl`, identificado como versão `conservative-v2`. A responsável confirmou a reutilização das instruções textuais do Ollama na geração interativa com GPT-6.

```text
Conservatively paraphrase the supplied scientific question in English. Change syntax and nontechnical wording while preserving EXACTLY the same information need, scope, meaning, type of activity, specificity, and answer space. Preserve domain-specific terms and technical noun phrases verbatim unless a strictly equivalent term exists. Do NOT substitute a broader, narrower or different category, action, role, relation, or process. Preserve all quantities, whether the question requests examples rather than an exhaustive set, named entities, dates, temporal direction, negations and comparative strength. Never introduce background facts, hints, examples, answers, citations, or chapter names. If a technical phrase cannot safely be rephrased, leave it unchanged and vary only grammatical structure. Return exactly one standalone English question, without preface or explanation.
```

### Entrada a ser reformulada

A instrução acima é acompanhada, para cada consulta, pela pergunta original em inglês do SPAmazon-QA. O texto original funciona como **entrada**, não como exemplo ou resposta.

### Regras complementares da formulação neutra documentadas no trabalho

O registro específico da geração interativa P5 estabelece a preservação integral de expressões entre aspas (inclusive os próprios sinais de aspas), de subtarefas, nomes, datas, siglas, valores, unidades, negações e comparações, sem acrescentar exemplos, fatos, hipóteses ou solicitações. O resultado deve ser uma única pergunta natural em inglês, sem persona leiga nem científica.

## Exemplo de entrada e saída registrada

**P0 — original:**

> How much carbon is stored in the Amazon forest biome in above- and below-ground vegetation biomass, and what are the total carbon stocks including soil?

**P5 — paráfrase GPT-6:**

> What are the carbon stocks in the Amazon forest biome's aboveground and belowground vegetation biomass, and how much carbon is stored in total when soils are included?

## Fontes e material de auditoria

- `results/p5/pilot_prompt_v2/paraphrases.jsonl` — texto completo do prompt da versão `conservative-v2`.
- `results/personas_gpt6/P5_GPT6_130.jsonl` — saída final P5 atribuída ao GPT-6 no ChatGPT.
- `results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv` — 390 paráfrases P5–P7 pareadas com 130 perguntas P0.
- `results/personas_gpt6/auditoria_automatica_v1/` — auditoria semântica automática parcial.
- `docs/EXPERIMENTO_II_FINAL.md` — identificação do Experimento II final.

## Parâmetros da implementação Ollama

O ensaio local registrou `qwen2.5:3b`, `temperature=0`, `seed=42`, `num_predict=256` e `num_ctx=2048`. São parâmetros **do Ollama**; o reuso das instruções textuais no ChatGPT não significa que esses mesmos controles tenham sido configurados na interface GPT-6.
