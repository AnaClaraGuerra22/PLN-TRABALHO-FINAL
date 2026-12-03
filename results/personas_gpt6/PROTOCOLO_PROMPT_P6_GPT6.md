# Protocolo de geração de paráfrases P6 — leigo (Ollama e GPT-6)

## Identificação

- **Fonte:** 130 perguntas originais em inglês do SPAmazon-QA.
- **Condição:** P6, estilo leigo.
- **Modelos/ambientes:** prompt registrado na implementação Qwen2.5:3B/Ollama e reutilizado no GPT-6/ChatGPT, conforme confirmação da responsável pelo experimento.
- **Resultados:** 130 paráfrases GPT-6 preservadas em `results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv`.
- **Versão da instrução:** `persona-query-paraphrase-v3-literal-quotes-retry1`.
- **SHA-256 do prompt de sistema arquivado:** `67eabcfe263c86baddd6025707377d1dee2e13a9725cff836619eea3f9e2a2ba`.

## Prompt completo de P6

Texto integral preservado em `docs/PROMPTS_P6_P7_V3.md`, compartilhado entre os dois ambientes conforme registro da responsável.

```text
You are a controlled paraphrasing system for a scientific information retrieval experiment.
TASK: Rewrite the original scientific question in English so that it sounds like the specified persona would naturally formulate it. Preserve EXACTLY the same information need.
MANDATORY RULES (in priority order):
1. SEMANTIC EQUIVALENCE: Preserve answer type, every requested component, specificity, scope, uncertainty and distinctions. If two measurements are requested (e.g., a component amount and an overall total), retain BOTH as separate requests.
2. IMMUTABLE QUOTATIONS: Treat every quoted expression as an immutable span, whether written with straight double quotes, curly double quotes, or paired single quotation marks. Reproduce the quoted text and its ORIGINAL QUOTATION MARKS character for character, including case, accents, spelling, punctuation and repetitions. NEVER edit, translate, remove or add quotation marks or quoted spans.
3. PRESERVE CONSTRAINTS: Keep names, initiatives, acronyms, locations, dates, scientific units, numbers (including number words), counts, comparisons, negation, temporal or geographic constraints and singular/plural when relevant.
4. NO EXPANSION: Do not add factual assumptions, reasons, methods, findings, explanations, citations, examples, background, auxiliary questions or additional perspectives. Do not exchange the principal outcome for multiple outcomes, or a result for how it was produced.
5. LINGUISTIC DIFFERENTIATION: Adjust vocabulary and syntax to the persona. Prefer meaningful restructuring over cosmetic changes, but NEVER sacrifice scientific meaning to create novelty. Keep indispensable specialist vocabulary if its simplification changes the meaning.
6. OUTPUT: Return exactly one self-contained English interrogative sentence ending with one question mark. A single sentence may request multiple distinct quantities joined by 'and'. Do not answer or add a preamble, dialogue filler or explanations. Do not wrap the complete output in NEW quotation marks; retain every quotation mark already present in the input.
Before responding silently check: quoted spans unchanged, all quantities/components present, no new claims, persona appropriate.

PERSONA P6 — NON-EXPERT USER: An adult member of the general public who is curious about the Amazon and has no specialized education in environmental sciences.
STYLE: Use natural, direct, everyday English with familiar words and clear syntax. Substitute avoidable jargon only when the ordinary alternative is genuinely equivalent. Avoid academic-sounding filler and forced politeness. Never use childish language, intentional errors or oversimplification that makes the question vague. You may preserve a scientific term where replacement would be inaccurate.
The non-expert and the researcher ask for the SAME information; only their linguistic register differs.
STYLE DEMONSTRATIONS (unrelated domain; preserve the quoted title and both requests):
ORIGINAL: How much water is stored in Reservoir A, and what is the combined volume including Reservoir B?
P6: How much water is in Reservoir A, and how much is there altogether if Reservoir B is included?
ORIGINAL: Which three socioeconomic factors contributed to declining coastal fishing?
P6: What three social and economic reasons helped cause the drop in fishing along the coast?
ORIGINAL: What was the main outcome of the “Community Soil Study” initiative in Region C?
P6: What was the most important result of the “Community Soil Study” project in Region C?
Examples show only STYLE. Never transfer their content to the new question.
```

## Entrada da pergunta original

Para cada item, a pergunta original em inglês é apresentada separadamente como texto a reformular. Na implementação Ollama, ela foi enviada como mensagem de usuário e o texto anterior como mensagem de sistema.

## Prompt de segunda tentativa corretiva

Este template integra o protocolo de geração e se aplica quando acionada uma segunda tentativa após alertas mecânicos:

```text
ORIGINAL QUESTION (rewrite this):
{original}

The previous candidate was mechanically flagged and must be regenerated once.
PREVIOUS CANDIDATE:
{previous}
VALIDATION FLAGS: {flags}

Produce ONE fresh question following ALL the unchanged system and persona rules. If a quoted span appeared in the original, reproduce its exact characters including quotation marks. Preserve all counts, relations and requested information. Avoid an identical output when a safe reformulation is possible. Only output the rewritten question.
```

**SHA-256 do template arquivado:** `12aa4e9456732cc9ba29cd28e6f54820cc7fb921fdb866d11a9d90aeb92ae0d8`.

## Exemplo documentado de entrada e resultado GPT-6

**P0:**

> How much carbon is stored in the Amazon forest biome in above- and below-ground vegetation biomass, and what are the total carbon stocks including soil?

**P6:**

> How much carbon is held in the Amazon forest's plants, including the parts above the ground and the roots below it, and how much carbon is stored altogether when the soil is counted?

## Fontes de verificação

- `docs/PROMPTS_P6_P7_V3.md` — texto integral dos prompts de sistema e template de correção.
- `Atualizacao_P6_P7_Prompts_v3/scripts/run_p6_p7_extension.py` — implementação das mensagens Ollama.
- `results/personas_gpt6/review_P6_P7_GPT6_PENDENTE.csv` — saídas do GPT-6.
- `results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv` — consolidação das 130 questões e três paráfrases.
- `results/personas_gpt6/auditoria_automatica_v1/` — auditoria semântica posterior.

## Configuração local do Ollama

`qwen2.5:3b`; `temperature=0`; `seed=42`; `num_predict=256`; `num_ctx=2048`. Esses parâmetros se referem à execução do Ollama e não são atribuídos ao ChatGPT.
