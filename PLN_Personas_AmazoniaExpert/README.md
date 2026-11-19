# PLN / AmazoniaExpert.IA — Pré-processamento e consultas com personas (P0–P7)

Implementação do experimento da disciplina INF791 — Processamento de Linguagem Natural (UFV). Estudo vinculado ao projeto AmazoniaExpert.IA e ao benchmark **SPAmazon-QA**, contendo **130 perguntas científicas**. O código cria consultas alternativas, prepara índices densos com ChromaDB, recupera Top-10 e gera métricas rastreáveis **sem modificar o benchmark original**.

## O que exatamente estamos comparando?

| Condição | Modificação | Índice consultado |
|---|---|---|
| P0 | Pergunta + corpus originais (baseline) | P0: reconstruído ou Chroma original |
| P1 | Apenas lowercase, na consulta e no corpus | P1 |
| P2 | P1 + stopwords em inglês, preservando negações | P2 |
| P3 | P1 + lematização spaCy em inglês | P3 |
| P4 | P1 + Porter stemming em inglês | P4 |
| P5 | Paráfrase genérica, gerada por Qwen | P0 |
| P6 | Paráfrase como pessoa leiga, gerada por Qwen | P0 |
| P7 | Paráfrase como pesquisador, gerada por Qwen | P0 |

**P5–P7 NÃO reindexam os documentos.** Isso é necessário para isolar o efeito da consulta. P0–P4 são uma frente independente de pré-processamento, e P5–P7 uma frente de *query reformulation* orientada por personas. Não se trata de um experimento com participantes humanos reais.

O relatório original propunha P0–P4; o relatório intermediário acrescentou P5 com Qwen2.5 3B via Ollama; esta versão implementa a ampliação por personas (P6 e P7).

## Estado real dos dados

- ✅ `data/input/SPAmazon-QA.json` está incluído no pacote e é a cópia do benchmark enviado.
- ⛔ **Não recebemos os chunks nem o ChromaDB persistente do TCC.** Portanto, não existem scores reais de recuperação no pacote. É necessário fornecer `data/input/chunks.jsonl` ou exportar a coleção original.
- ⛔ **As 390 paráfrases não estão pré-geradas.** Serão criadas localmente pelo Ollama e revisadas antes da avaliação. Nenhum resultado foi fabricado.
- ✅ Testes unitários e validação do benchmark podem ser executados sem ChromaDB, internet ou Ollama.

## 1. Instalação no Windows / PowerShell

Na pasta raiz deste projeto:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[retrieval,test]"
python -m spacy download en_core_web_sm
python -m pln_experiment.cli validate
pytest -q
```

O encoder `sentence-transformers/all-mpnet-base-v2` será baixado pelo SentenceTransformers na primeira utilização; mantenha o encoder fixo durante todo o experimento.

## 2. Gerar P5, P6, P7 no Ollama

Instale o [Ollama](https://ollama.com/) e execute:

```powershell
ollama pull qwen2.5:3b
ollama serve
```

Se o Ollama já estiver ativo, não é necessário iniciar uma segunda instância. Em outro terminal, com o ambiente Python ativo:

```powershell
# Piloto com 3 perguntas (gera até 9 paráfrases)
python -m pln_experiment.cli generate --limit 3
python -m pln_experiment.cli review-export

# Depois do piloto, processamento completo — retomada automática
python -m pln_experiment.cli generate
python -m pln_experiment.cli review-export
```

O prompt preserva intenção, subperguntas, condições, negações, números e escopo; muda apenas o estilo linguístico. O gerador recebe **somente a pergunta original**, nunca a resposta esperada nem o capítulo-alvo. A temperatura e o seed são fixos, e o prompt/modelo são registrados. Mesmo com seed fixa, plataformas/modelos podem apresentar alguma variação de execução, por isso **congelamos as saídas textuais**.

### Revisão obrigatória

Abra `data/generated/review_paraphrases.csv` no Excel/VS Code. Leia as colunas `original`, `paraphrase` e `risk_flags`. Preencha `review_status` como `approved`, `rejected` ou `pending`, e opcionalmente `review_notes`. Na revisão, verifique o **sentido completo**: entidades, relações, todos os itens solicitados, unidades, números, escopo temporal/espacial, condições e negações. As flags são apenas alertas: **ausência de flag não é prova de equivalência**.

Depois:

```powershell
python -m pln_experiment.cli review-import
```

Rejeições não são substituídas pela pergunta original. Para regenerar **somente** uma paráfrase rejeitada (exemplo: P6 da questão 57), use:

```powershell
python -m pln_experiment.cli generate --ids 57 --variants P6 --force
python -m pln_experiment.cli review-export
```

Isso preserva as outras questões/variantes e reinicia apenas a revisão da paráfrase escolhida. **Não** edite o texto da paráfrase no CSV de revisão: o importador protege a rastreabilidade das saídas congeladas.

Para ensaio parcial, adicione `--allow-partial` à recuperação (cobertura registrada). A análise final completa exige 130 paráfrases **aprovadas por variante**. Para uma amostra de auditoria humana menor, você pode registrar decisão automática como estratégia exploratória adicional, mas o pipeline fornecido exige aprovação explícita antes de usar cada paráfrase.

## 3. Conectar o corpus original

**Opção A — Você tem a pasta persistida do ChromaDB do TCC.** Confirme caminho e nome da coleção original (não invente os nomes):

```powershell
python -m pln_experiment.cli export-chroma --db "C:\caminho\para\chromadb_original" --collection "NOME_REAL_COLECAO"
python -m pln_experiment.cli validate --chunks
```

O exportador cria `data/input/chunks.jsonl` preservando IDs, textos armazenados e metadados. Se o ChromaDB original tem os metadados de capítulo em um campo não reconhecido, adapte o mapeamento em `src/pln_experiment/core.py` na função `load_chunks`, e documente o esquema real.

Para usar P0 **diretamente no índice original**, configure em `configs/experiment.json`:

```json
"p0_source": "original",
"original_chroma_path": "C:/caminho/para/chromadb_original",
"original_chroma_collection": "NOME_REAL_COLECAO"
```

**Opção B — Você possui apenas os chunks.** Forneça um arquivo JSONL com os campos mínimos:

```json
{"chunk_id":"ID_REAL_DO_CHUNK","texto_original":"Texto exatamente como foi submetido ao encoder no TCC","capitulo_original":"Capítulo 6"}
```

NÃO use esse exemplo fictício como dado real. IDs únicos e metadados de capítulo são obrigatórios. O projeto também aceita JSON em lista e CSV com esses campos. Ao reconstruir P0, documente que é uma baseline **reproduzida**, não a coleção histórica idêntica.

**CRÍTICO:** o encoder, política de embeddings, injeção de macrocontexto, métrica de distância e textos devem corresponder à configuração original. A configuração inicial usa `all-mpnet-base-v2`, similaridade cosseno e `normalize_embeddings=false` como **parâmetros configuráveis que precisam ser conferidos no TCC**. Se o original adotou outros valores, corrija antes de rodar. Os resultados não devem ser interpretados como reprodução exata do TCC sem essa confirmação.

## 4. Indexar e recuperar

Com os chunks validados:

```powershell
python -m pln_experiment.cli build
# Para executar apenas a baseline primeiro:
python -m pln_experiment.cli retrieve --variants P0
python -m pln_experiment.cli analyze
# Após validar todas as paráfrases:
python -m pln_experiment.cli retrieve
python -m pln_experiment.cli analyze
# Diagnóstico adicional de subwords/truncamento e deslocamento do embedding da consulta:
python -m pln_experiment.cli vector-diagnostics
```

Se `p0_source=original`, `build` pula P0 e constrói P1–P4. `--replace` remove **apenas coleções derivadas no diretório do experimento**; não remove o Chroma histórico configurado separadamente.

Após rodar `retrieve`, pode-se calcular as métricas repetidamente com `analyze`, sem reconstruir o índice.

## 5. Saídas científicas

- `data/generated/paraphrases.jsonl`: texto congelado, prompt/modelo, flags e validação das 3 personas.
- `results/runs/validation.json`: tamanho/estrutura/hash do SPAmazon-QA e opcionalmente chunks.
- `results/runs/index_build.json`: encoder, variantes, tempo, hashes e dimensões da indexação reconstruída.
- `results/runs/coverage.json`: número de consultas feitas por variante (fundamental para ensaios parciais).
- `results/raw/rankings.csv`: Top-10 bruto por consulta, com ID, capítulo, distância, variante e rank.
- `results/metrics/question_metrics.csv`: Hit@1/@3/@5/@10, MRR@10, rank do primeiro acerto.
- `results/metrics/summary.csv`: agregação geral, por Direct/Indirect e dificuldade.
- `results/metrics/paired_deltas.csv`: diferenças pareadas versus P0 e P7 versus P6, com IC bootstrap descritivo.
- `results/metrics/top10_overlap.csv`: sobreposição de chunks recuperados em relação a P0 (Jaccard).
- `results/metrics/persona_cases.csv`: questões com ganhos/perdas entre leigo e pesquisador.
- `results/metrics/linguistic_stats.csv`: comprimento, tokens lexicais, diversidade lexical superficial e flags.
- `results/metrics/query_embedding_drift.csv`: tokens do tokenizer do all-mpnet-base-v2, truncamento, cosseno e distância L2 da consulta em relação a P0 (comando separado `vector-diagnostics`).
- `results/figures/`: gráficos de Hit@5 e MRR@10, quando matplotlib está instalado.

**Interpretação das métricas**: Chapter Hit@k verifica se apareceu algum chunk do capítulo de origem. Isso **não é recall clássico de todos os chunks relevantes**. Um outro capítulo pode ser adequado para responder à questão. Sem anotação de relevância por chunk, não afirmar que a variação melhora a resposta factual. A avaliação da qualidade das respostas geradas (RQ2) é um estudo complementar, não executado por este módulo de recuperação.

## 6. Perguntas de pesquisa

- **RQ1:** Como técnicas clássicas P1–P4 afetam a recuperação semântica em relação à baseline P0?
- **RQ2 (etapa posterior):** Alterações no contexto recuperado se propagam para a qualidade das respostas geradas em casos críticos?
- **RQ3:** Como as transformações linguísticas afetam tokenização, representações vetoriais e estabilidade dos rankings? O comando `vector-diagnostics` calcula contagem de tokens do tokenizer e deslocamento vetorial, enquanto `analyze` calcula estabilidade do Top-10.
- **RQ4:** Reformulações semanticamente equivalentes, produzidas sob personas leiga e científica, alteram a eficácia e a estabilidade da recuperação?

As condições P5–P7 respondem à RQ4; a comparação P7–P6 tem pareamento por `question_id`. São **personas sintéticas**, não usuários reais. É proibido atribuir diferenças exclusivamente ao nível educacional dos usuários; o efeito observado resulta das regras linguísticas e do gerador usado.

## Limitações e checklist antes de escrever o artigo

1. Confirmar configuração exata do índice e do encoder do TCC, inclusive texto indexado e distância.
2. Conferir se o dataset curado está em inglês e preservar idioma em todas as versões.
3. Executar piloto de geração, inspecionar a qualidade e CONGELAR o prompt antes de gerar tudo.
4. Validar equivalência de P5–P7; reportar rejeições, regenerações e casos idênticos.
5. Garantir que todas as 130 questões têm os mesmos 4 grupos P0/P5/P6/P7 para comparação integral.
6. Tratar métricas por capítulo apenas como proxy operacional; examinar casos críticos manualmente.
7. Registrar `pip freeze > requirements-lock.txt` e o hash da entrada para reprodutibilidade.
8. Não atribuir diferenças ao humano real: somente a *persona* solicitada ao modelo.

## Licenças, ética e proveniência

O SPAmazon-QA é a cópia entregue para esta pesquisa, não um recurso público novo. A disponibilização do benchmark e dos chunks deve seguir a política de uso dos relatórios do SPA e o eventual licenciamento do projeto original. A saída sintética do Qwen deve ser descrita como conteúdo gerado por IA e revisado para equivalência; o modelo não foi treinado nem ajustado com os documentos neste experimento.
