# Experimento II — Paráfrases P5/P6/P7 e avaliação RAG (versão final)

Os artefatos desta pasta documentam o experimento final de reformulação de consultas (P5 neutra, P6 leiga, P7 pesquisador), comparado com a condição original P0, em um índice vetorial P0 fixo. **Não confundir com a implementação histórica P5 por Qwen/Ollama** preservada em `results/p5/`.

## Estrutura e procedência

- `auditoria_automatica_v1/`: auditoria semântica parcial das 390 reformulações, julgamentos automáticos, resultados agregados e 20 IDs com três pareceres favoráveis (sem validação humana).
- `recuperacao_exploratoria/todos_130/`: rankings e métricas Top-10 de P0, P6 e P7; `recuperacao_exploratoria_p5/todos_130/`: resultados P0/P5. A análise consolidada de 130 questões está em `analise_consolidada/resultados_pln_130.csv`.
- `geracao_rag_colab_cuda_final/`: 80 respostas originais e manifesto da execução ClimateChat em Colab/Tesla T4.
- `avaliacao_juiz_final/`: 80 avaliações, notas brutas e manifesto do juiz automático `openai/gpt-oss-120b` via Groq.
- `figuras_artigo/`: duas figuras PDF revisadas para o artigo (sem títulos e notas internas) e CSV de sobreposição Top-5.
- `../../docs/ANALISE_EXPERIMENTO_A.txt`: análise interpretativa consolidada, incluindo limitações.

## Validade e cautelas

Os 20 casos não são amostra aleatória, foram selecionados por parecer automático parcial favorável e não foram validados por especialistas. O capítulo de origem é uma proxy de recuperação da fonte, não um rótulo de relevância factual de cada chunk. Há um único julgamento automático por resposta. As diferenças globais de nota não atingiram significância a 5% após Holm. A formulação da pergunta pode alterar também o Top-5, de modo que não isola efeitos exclusivamente no gerador.

## Regenerar as figuras (somente CPU)

A partir da raiz deste repositório, com `matplotlib`, `numpy` e `pandas` instalados:

```bash
python scripts/gerar_graficos_experimento_A_artigo.py \
  --avaliacao results/personas_gpt6/avaliacao_juiz_final/avaliacao_80.csv \
  --answers results/personas_gpt6/geracao_rag_colab_cuda_final/answers.jsonl \
  --out results/personas_gpt6/figuras_artigo
```

O script gera nove figuras PNG/PDF; apenas as Figuras 01 e 05 são utilizadas no artigo atual. A geração dos gráficos não reexecuta o ClimateChat nem o juiz LLM. Os PDFs incluídos são as versões compactas conferidas com as figuras finais submetidas para revisão.

**Nota de divulgação:** o pacote deliberadamente não inclui os prompts completos com transcrições extensas do corpus SPA nem arquivos GGUF e bancos vetoriais. Conferir permissões de distribuição antes de publicar artefatos adicionais em um repositório público.
