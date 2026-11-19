# Auditoria semântica automática das 390 paráfrases GPT-6 — INF 791

## Objetivo e limites

Verificar as 130 paráfrases **P5 (neutra)**, 130 **P6 (leigo)** e 130 **P7 (pesquisador)** geradas pelo GPT-6. O script **não modifica** as 390 perguntas, as planilhas originais, o ChromaDB, a P5 antiga ou as métricas de recuperação. Ele **não gera respostas do AmazoniaExpert.IA** e **não atribui notas a respostas**: audita exclusivamente **se as reformulações das PERGUNTAS mantêm a mesma necessidade de informação e respeitam a persona**.

Há duas camadas: (1) regras de integridade para texto citado, números, negações, texto idêntico e personas idênticas; (2) um modelo *juiz distinto do gerador*, preferencialmente `openai/gpt-oss-120b` por Groq, que verifica equivalência bidirecional e a persona. Por padrão há **dois julgamentos por paráfrase**, com rubricas complementares, ou **780 chamadas** à API (podem existir limites e custos conforme sua conta). São dois julgamentos do **mesmo modelo**, não dois juízes independentes. É uma **avaliação automatizada independente do gerador**, não uma validação humana independente. Por isso a coluna `approved` nunca é definida como 1.

## 1. Instalação

Já no PowerShell, na raiz `TRAB FINAL`:

```powershell
.\.venv\Scripts\Activate.ps1
Expand-Archive -LiteralPath ".\Auditoria_Semantica_GPT6_390.zip" -DestinationPath "." -Force
python -m unittest discover -s tests -p "test_audit_gpt6_paraphrases.py" -v
```

O ZIP contém **apenas três arquivos novos**:

```
scripts/audit_gpt6_paraphrases.py
tests/test_audit_gpt6_paraphrases.py
GUIA_AUDITORIA_P5_P6_P7.md
```

O script espera os arquivos já existentes (não mova nem renomeie):

```
TRAB FINAL/SPAmazon-QA.json
TRAB FINAL/results/personas_gpt6/review_P5_GPT6_PENDENTE.csv
TRAB FINAL/results/personas_gpt6/review_P6_P7_GPT6_PENDENTE.csv
```

## 2. Pré-auditoria sem API e sem modelo

```powershell
python scripts/audit_gpt6_paraphrases.py preflight
```

Essa etapa valida exatamente 390 pares únicos com base nos 130 originais, gera `preflight.csv` e aponta alertas mecânicos. Alertas como `NUMEROS_DIFERENTES_REVISAR` e `NEGACOES_DIFERENTES_REVISAR` são **heurísticas** e podem ter falsos positivos. NÃO equivalem a um julgamento de significado.

## 3. Configurar juiz Groq

O script original `scripts/evaluate_downstream_judge.py` do seu projeto usa `GROQ_API_KEY` do arquivo `C:\TCCII\UNSTRUCTURED\.env`. Se esse arquivo ainda existir com a chave válida, reutilize-o pelo parâmetro `--env-file`. **Não copie a chave no chat, no código nem no Git.** Como alternativa, configure `GROQ_API_KEY` no ambiente ou em `TRAB FINAL/.env` não versionado.

A avaliação exige conexão à API Groq, **não usa sua GPU para executar o juiz localmente**. O modelo sugerido é o `openai/gpt-oss-120b` já usado no projeto original. Ele não é o GPT-6 que escreveu as perguntas.

Teste de **apenas 9 paráfrases** (Q1–Q3 × P5/P6/P7), com duas passagens cada:

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids 1,2,3 --passes 2
```

Se `C:\TCCII\UNSTRUCTURED\.env` não existir, retire `--env-file ...` e configure `GROQ_API_KEY` no ambiente. O script informará se não encontrar a chave.

## 4. Auditar as 390 paráfrases

Após o piloto:

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids all --passes 2
```

**Se cair a conexão, a bateria acabar, ou ocorrer limite da API:** execute o mesmo comando novamente. Cada julgamento válido é salvo imediatamente em JSONL e não será refeito. Os erros de API são registrados em `erros_julgamento.jsonl` e continuam **pendentes**, nunca tratados como equivalentes.

Para refazer somente relatórios, sem chamada a nenhum LLM:

```powershell
python scripts/audit_gpt6_paraphrases.py report --passes 2
```

Se a API for limitada e você desejar reduzir o número de chamadas, pode usar `--passes 1`, mas para a pesquisa recomendamos manter as duas passagens. **Não misture `--passes 1` e `--passes 2` ao interpretar o relatório sem declarar qual critério foi usado.**

## 5. Local dos arquivos produzidos

`TRAB FINAL/results/personas_gpt6/auditoria_automatica_v1/`

| Arquivo | Conteúdo |
|---|---|
| `preflight.csv` | 390 perguntas e alertas determinísticos, sem juiz |
| `julgamentos.jsonl` | Cache completo, um registro por tentativa bem-sucedida do juiz, com hash e versão |
| `auditoria_390.csv` | 390 linhas com parecer, evidências, justificativa, confiabilidade e flags |
| `prioritarios.csv` | Casos sem parecer favorável automático; priorizar revisão |
| `trios_favoraveis_auto.csv` | IDs nos quais P5, P6 e P7 receberam parecer favorável automatizado (análise de sensibilidade, não aprovação humana) |
| `resumo.json` | Quantidades por condição e andamento |
| `erros_julgamento.jsonl` | Falhas de rede/modelo e casos pendentes, se ocorrerem |

### Como interpretar `parecer_automatico`

- `FAVORAVEL_AUTO`: dois pareceres convergentes (se `--passes 2`), ambos equivalentes, persona adequada (P6/P7), confiança ≥0,80 e sem alertas mecânicos pendentes. **Não é aprovação humana.**
- `DESFAVORAVEL_AUTO`: o juiz indicou perda de equivalência, gravidade crítica ou houve alteração literal de trechos entre aspas.
- `REVISAR_AUTO`: discordância, incerteza, estilo insuficiente, confiança baixa, pergunta idêntica ou alertas mecânicos a examinar.
- `PENDENTE_JUIZ`: julgamentos ausentes ou falharam.

Para auditoria final por especialista, abrir `prioritarios.csv` e examinar uma amostra aleatória dos `FAVORAVEL_AUTO`. Somente após validação responsável definir `status_auditoria=EQUIVALENTE` e `approved=1` no **arquivo de revisão específico**, com o protocolo documentado. O script **não faz essa conversão**.

## 6. Protocolo e relatório

Descrever como *auditoria semântica automatizada com juiz LLM distinto do gerador, duas passagens com rubricas complementares e verificações determinísticas*. **Não** declarar "390 paráfrases validadas por especialista" ou "juiz humano independente". Para inferência sobre efeito de persona, examinar taxa de equivalência por P5/P6/P7 e refazer a análise de sensibilidade sobre os IDs `trios_favoraveis_auto.csv`, rotulando claramente como filtro automatizado.

Os prompts são versionados no script (`PROMPT_VERSION`), e os registros armazenam `hash_entrada`, provedor, modelo e data. Se modificar originais ou saídas, o script recusa reutilizar os julgamentos antigos para aquela entrada. Para usar outro modelo juiz, crie **outro `--out-dir`**, evitando misturar resultados.
