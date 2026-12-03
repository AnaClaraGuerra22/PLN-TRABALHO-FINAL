# P7 — paráfrase de pesquisador GPT-6 — registro metodológico retrospectivo

> **Natureza da evidência:** este arquivo documenta a variante P7 e a procedência das saídas. **Não é uma transcrição literal do prompt enviado ao GPT-6.** O texto integral da interação de geração não foi localizado nos artefatos preservados.

## Procedência comprovada pelos artefatos

- **Corpus de entrada:** 130 perguntas em inglês do `SPAmazon-QA.json`.
- **Modelo e meio de geração:** GPT-6 em conversa interativa no ChatGPT, em 24/10/2026.
- **Resultado:** 130 propostas de reformulação P7 (uma para cada questão).
- **Persona:** pesquisador/cientista com familiaridade com linguagem de estudos ambientais.
- **Objetivo experimental:** modificar o registro linguístico da pergunta, sem mudar a necessidade de informação, para comparar a recuperação no índice P0 fixo.

## Diretrizes de estilo conhecidas (síntese, não prompt literal)

A condição P7 corresponde à reformulação em **inglês de registro científico, com vocabulário técnico e formulação precisa**. O objetivo científico era conservar os componentes informacionais da pergunta original, diferenciando o estilo da condição leiga P6, sem introduzir fatos ou subperguntas novos.

Essas características descrevem a **intenção da variante e o resultado observado**. Não há evidência suficiente para afirmar a redação exata, a ordem ou a integralidade das regras apresentadas ao GPT-6.

## Exemplo registrado — questão 1

**Original (P0):**

> How much carbon is stored in the Amazon forest biome in above- and below-ground vegetation biomass, and what are the total carbon stocks including soil?

**Saída P7 arquivada:**

> What is the estimated carbon stock in aboveground and belowground vegetation biomass across the Amazon forest biome, and what is the total carbon stock including soils?

A saída acima é um **dado do experimento**, não uma instrução enviada ao modelo.

## Evidências e arquivos

- `results/personas_gpt6/review_P6_P7_GPT6_PENDENTE.csv` — perguntas originais, saídas P6/P7, estado inicial de revisão e registro “Gerada por GPT-6 no ChatGPT”.
- `results/personas_gpt6/P0_P5_P6_P7_GPT6_130.csv` — 130 perguntas P0 e suas três variantes finais.
- `results/personas_gpt6/auditoria_automatica_v1/` — auditoria semântica **parcial** de P5/P6/P7.
- `results/personas_gpt6/analise_consolidada/resultados_pln_130.csv` — métricas de recuperação consolidadas.
- `GUIA_AUDITORIA_P5_P6_P7.md` — limites e protocolo da avaliação semântica automática.
- `docs/EXPERIMENTO_II_FINAL.md` — identificação dos resultados do experimento final.

## Limitações de reprodutibilidade

1. **Não foi recuperado o prompt literal completo** (mensagens de sistema/usuário) utilizado na geração P7 com GPT-6.
2. A etapa não corresponde a uma chamada controlada à API; **não atribuir temperatura, seed, hash de prompt ou parâmetros de geração não registrados**.
3. Os prompts completos em `docs/PROMPTS_P6_P7_V3.md` pertencem a **Qwen2.5:3B/Ollama** e **não podem ser apresentados como prompts do GPT-6**.
4. A auditoria semântica posterior não equivale a validação humana; a seleção de 20 questões com pareceres automáticos favoráveis não comprova equivalência de todas as 130 paráfrases P7.

Se a transcrição original do ChatGPT for recuperada, anexá-la com data e procedência, mantendo este registro e diferenciando prompt literal de descrição retrospectiva.
