# Protocolo experimental — robustez linguística e personas no AmazoniaExpert.IA

## Objetivo

Investigar se o recuperador denso empregado no AmazoniaExpert.IA mantém desempenho e estabilidade quando perguntas científicas sobre a Amazônia são submetidas a pré-processamentos clássicos ou expressas em estilos linguísticos simulados de usuários com diferentes níveis de familiaridade científica.

**RQ4 (nova):** Em que medida paráfrases condicionadas por duas personas sintéticas — pessoa leiga e pesquisador — alteram a eficácia e a estabilidade da recuperação de chunks de documentos do Science Panel for the Amazon, em comparação com a pergunta original e a paráfrase genérica?

## Variáveis

- **Unidade pareada:** `id_questao` do SPAmazon-QA (130 itens).
- **Dependentes:** Chapter Hit@1/@3/@5/@10, MRR@10, primeira posição do capítulo de origem, sobreposição de IDs Top-10, tokenização e distância entre embeddings de consultas.
- **Independente 1:** estratégia de pré-processamento P0–P4 no índice e na consulta.
- **Independente 2:** estratégia de reformulação da consulta P5 (genérica), P6 (leigo), P7 (pesquisador), com P0 como índice fixo.
- **Controles:** corpus e IDs imutáveis; mesmo `all-mpnet-base-v2`; top_k=10; mesmo idioma; mesmo Qwen2.5 3B, seed, temperatura e estrutura de prompt; mesmas regras de validação; mesmas métricas para todas as condições.

## Pergunta versus evidência

O campo `capitulo_alvo` fornece o **capítulo de origem**, não um conjunto exaustivo de chunks relevantes. Consequentemente, capítulo presente no Top-k é um **indicador de recuperação do capítulo original**, não uma medida definitiva de relevância documental. A inspeção manual de casos extremos é parte da interpretação.

## Validade das paráfrases

O gerador não deve acessar respostas, capítulos-alvo ou trechos recuperados. As saídas P5–P7 são propostas de linguagem sintética, NÃO dados de comportamento humano observado.

O revisor deve conferir equivalência da intenção original em: (a) entidades e relações; (b) condições explícitas; (c) números/unidades, intervalos e comparações; (d) subperguntas; (e) negações; (f) escopo temporal/geográfico. Se houver mudança de sentido ou resposta embutida, marcar `rejected`. Perguntas idênticas não contam como reformulação válida.

Não usar fallback para original como se fosse um resultado P5, P6 ou P7. Registrar taxa de sucesso da geração e número de exclusões. Se 130 pares completos não forem obtidos após regenerações documentadas, reportar amostra pareada e cobertura explicitamente.

## Plano de análise estatística

1. Fazer análise descritiva geral e por `tipo` e `dificuldade`.
2. Comparar P0 ↔ P5, P0 ↔ P6, P0 ↔ P7 (pares por ID) e P6 ↔ P7 (contraste principal de persona), sempre no subconjunto compartilhado.
3. Apresentar diferenças médias pareadas e intervalos de confiança por bootstrap de questões (indicativos, sem pressupor independência dos chunks).
4. Examinar casos em que P6 vence P7, em que P7 vence P6 e em que ambos perdem para P0; inspecionar trechos para verificar se a diferença no capítulo-alvo reflete mudança informacional substantiva.
5. Relatar tokens, comprimento, mudança lexical e distância vetorial **sem tratar cosseno alto como equivalência semântica comprovada**.

## Interpretação cuidadosa

- Não concluir que 'cientistas recuperam melhor' ou 'leigos recuperam pior' sem experimentos reais com participantes.
- Não confundir *técnica de pré-processamento* com *reformulação de consulta*: são fatores distintos.
- Evitar comparações diretas de distâncias vetoriais brutas entre índices P0–P4; comparar rankings e métricas.
- Tratar as perguntas geradas sinteticamente como condicionadas pelo prompt e pelo modelo específico usado.
- Sem anotações por chunk, não usar Precision@k/nDCG como métricas principais.
- A qualidade da resposta gerada pelo RAG não é medida aqui; RQ2 exigirá integração posterior com o gerador e um protocolo de avaliação específico.

## Reprodutibilidade

Conservar cópia imutável do JSON original, hashes, strings exatas enviadas ao encoder, snapshot de prompt, identificação do Qwen e do encoder, arquivos de revisão, configuração do Chroma e versões do ambiente (`pip freeze > requirements-lock.txt`).

## Formulação da contribuição científica

O estudo pode oferecer evidência sobre **robustez à variação linguística** de um recuperador denso científico e sobre **sensibilidade a consultas sintéticas com diferentes graus de tecnicidade**. Os resultados podem informar decisões futuras de expansão/reformulação de consultas em interfaces para públicos heterogêneos.
