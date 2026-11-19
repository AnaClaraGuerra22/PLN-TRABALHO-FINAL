# Integração P6 e P7 ao projeto ORIGINAL — INF 791 / PLN

**Esta extensão não substitui o projeto anterior, não recria P0–P5 e não altera o ChromaDB.** Foi construída após inspeção direta de `src.zip` e `scripts.zip` enviados. O experimento de P5 existente está em `scripts/run_p5_query_rewriting.py`.

## 1. Instalar por cima do projeto ORIGINAL (sem sobrescrever)

Na pasta já existente `TRAB FINAL` (que contém `scripts/`, `src/`, `tests/`, `.venv/`, `results/`), descompacte **apenas estes novos arquivos** do ZIP:

```text
TRAB FINAL/
├─ scripts/
│  ├─ run_p5_query_rewriting.py      # EXISTENTE — NÃO ALTERAR
│  ├─ run_controlled_retrieval.py    # EXISTENTE — NÃO ALTERAR
│  └─ run_p6_p7_extension.py         # NOVO
├─ tests/
│  └─ test_p6_p7_extension.py        # NOVO
├─ src/                              # EXISTENTE — NÃO ALTERAR
└─ GUIA_INTEGRACAO_P6_P7.md          # NOVO
```

Não misture com `PLN_Personas_AmazoniaExpert` do primeiro ZIP, que era uma implementação separada. Você pode deixar essa pasta de lado. **Os novos scripts foram projetados para a raiz `TRAB FINAL`.**

## 2. Primeiro piloto (3 perguntas, só P6 e P7)

No PowerShell, **na raiz de `TRAB FINAL`**, com `.venv` já ativado:

```powershell
python -m unittest discover -s tests -p 'test_p6_p7_extension.py' -v
python scripts/run_p6_p7_extension.py generate --ids 1,2,3
python scripts/run_p6_p7_extension.py review
```

O Ollama e `qwen2.5:3b` já foram instalados anteriormente; não é necessário baixar o modelo novamente.

Abra: `results/personas_p6_p7/review.csv`.

**Revisão cega, antes de qualquer recuperação**: para cada pergunta P6/P7, confira todos os subitens, escopo, entidades, números, relações e significado. A linguagem leiga deve ser mais acessível **sem perder o sentido**. A linguagem científica não pode acrescentar pedidos, métodos ou contexto.

Editar os campos:

| status_auditoria | approved | Interpretação |
|---|---|---|
| `EQUIVALENTE` | `1` | Paráfrase não idêntica, com sentido preservado |
| `SEM_ALTERACAO` | `1` | Texto idêntico ao original, sem ganho de reformulação |
| `REJEITAR` | `0` | Alterou, omitiu ou adicionou informações |
| `REVISAR` | `0` | Ainda não auditada; impede avaliar aquele ID |

O campo `notes` registra a justificativa. Não modifique as colunas `original`, `paraphrase`, `prompt_sha256` ou os IDs. O script recusa divergência entre cache e revisão. **Não existe fallback silencioso**; uma pergunta rejeitada não será trocada pela original no resultado principal.

**Importante:** o piloto anterior criado em `PLN_Personas_AmazoniaExpert/data/generated` foi produzido por outro prompt e não entra na nova rodada. Aquele piloto mostrou problemas de conteúdo (por exemplo, mudar um *outcome* em *finding* ou adicionar uma segunda solicitação). As instruções novas procuram reduzir esses problemas, mas ainda exigem auditoria humana.

## 3. Recuperar no banco controlado da P5, sem reexecutar P0–P5

Depois de concluir a revisão dos 6 registros (sem pendentes):

```powershell
python scripts/run_p6_p7_extension.py evaluate --ids 1,2,3 --output results/personas_p6_p7/pilot_01
```

O script utiliza, por padrão, **exatamente** os mesmos parâmetros codificados na P5 existente:

```text
Banco:     C:\PLN_EXPERIMENTOS\VECTOR_DB_CONTROLLED\P0
Coleção:   langchain
Chunks:    6900 (esperados no experimento controlado)
Encoder:   sentence-transformers/all-mpnet-base-v2
Ranking P0 histórico: results/raw/controlled_rankings.csv
```

O script NÃO usa `TRAB FINAL/VECTOR_DB`, cuja cópia apresentou erro de HNSW. Caso o índice controlado esteja em outro local, forneça **o caminho do índice P0 controlado realmente utilizado na P5**, por exemplo:

```powershell
python scripts/run_p6_p7_extension.py evaluate --ids 1,2,3 --db 'CAMINHO_DO_SEU_INDICE_CONTROLADO_P0' --output results/personas_p6_p7/pilot_01
```

Saídas da extensão (novas, sem sobrescrever os arquivos existentes): `metrics.csv`, `rankings.csv`, `coverage.csv`, `manifest.json`.

## 4. Analisar as duas personas com a baseline P0 histórica

```powershell
python scripts/run_p6_p7_extension.py analyze --evaluation results/personas_p6_p7/pilot_01
```

Esse comando extrai as métricas P0 do `controlled_rankings.csv` já existente e combina com as novas avaliações P6/P7. **Não faz novas consultas P0**. Gera `analysis/paired_comparisons.csv`, `summary.csv`, `lexical_diagnostics.csv` e `analysis_manifest.json`.

### Incorporar a P5 JÁ AUDITADA, sem executá-la de novo

Primeiro localize o arquivo final `paired_metrics.csv` da rodada auditada da P5:

```powershell
Get-ChildItem .\results, .\P5_v3_Fallback_Auditado -Recurse -Filter 'paired_metrics.csv' -ErrorAction SilentlyContinue | Select-Object FullName
```

Inspecione o `manifest.json` da mesma pasta e use o arquivo da rodada final escolhida. Então execute:

```powershell
python scripts/run_p6_p7_extension.py analyze --evaluation results/personas_p6_p7/pilot_01 --p5-metrics 'CAMINHO_REAL\paired_metrics.csv' --output results/personas_p6_p7/pilot_01/analysis_with_p5
```

Ele verifica se as métricas P0 existentes no arquivo da P5 coincidem com a baseline histórica para as mesmas questões. Caso não coincidam, a comparação é bloqueada (não misturar índices ou protocolos).

**Atenção científica:** o P5 auditado com fallback contém, para questões rejeitadas, a consulta original. Isso deve ser explicitado ao interpretar o resultado P5. O script o identifica na análise como a *política já publicada da P5*, e não como uma coleção de 130 paráfrases necessariamente efetivas.

## 5. Rodada completa, depois do piloto

```powershell
python scripts/run_p6_p7_extension.py generate --ids all
python scripts/run_p6_p7_extension.py review
# Abrir e auditar 260 registros (130 × 2)
python scripts/run_p6_p7_extension.py evaluate --ids all --output results/personas_p6_p7/full_01
python scripts/run_p6_p7_extension.py analyze --evaluation results/personas_p6_p7/full_01
```

O gerador retoma apenas registros ausentes do cache e interrompe se o protocolo mudar. A avaliação exige que nenhum item solicitado esteja `REVISAR`. Ela mede individualmente as reformulações aprovadas e compara as personas **somente no subconjunto comum aprovado**, evitando confundir diferenças de aprovação com diferenças de ranking. A cobertura é reportada; o tamanho dessa amostra pode ser inferior a 130.

## 6. Cuidados de interpretação

- Medidas: Chapter Hit@1/3/5/10 e MRR@10, **com rótulo operacional de capítulo de origem**, não relevância anotada de cada chunk.
- Todas as consultas e o corpus permanecem em inglês.
- P6/P7 usam o mesmo índice **controlado P0**, não dois índices novos.
- P0–P5 anteriores e seus resultados não são modificados.
- A validação automática identifica alterações óbvias (quantidades numéricas, palavras numéricas, negações, formato), mas **não comprova equivalência semântica**.
- `SEM_ALTERACAO` pode ser contado para cobertura, mas deve ser analisado separadamente de reformulações efetivas.
- O Qwen simula formas linguísticas de duas personas; isso não mede usuários reais sem estudo com participantes.
- `Q11` foi caso de desenvolvimento no protocolo anterior; a análise oferece também o recorte excluindo Q11.

## 7. Arquivos novos e testes

O ZIP contém APENAS os dois scripts novos e este guia. Não inclui os scripts antigos nem os dados originais. **Não delete a pasta `PLN_Personas_AmazoniaExpert` antiga durante a integração**, e não apague/copie arquivos do ChromaDB.

Teste de unidade executado com cópia dos scripts anteriores, sem bancos e sem geração real. A geração efetiva via Ollama e a recuperação dependem do seu computador e do banco controlado existente; não foram executadas aqui.
