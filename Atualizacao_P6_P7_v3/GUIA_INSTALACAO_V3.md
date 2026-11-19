# Atualização P6/P7 — Versão 3 (personas e preservação literal de aspas)

**Local de instalação:** raiz do projeto já existente `TRAB FINAL` (a pasta que contém `scripts`, `src`, `tests`, `results` e `.venv`).

**Escopo:** atualiza exclusivamente `scripts/run_p6_p7_extension.py` e `tests/test_p6_p7_extension.py`. Os arquivos e resultados de P0–P5, o ChromaDB e as versões anteriores de P6/P7 não são modificados.

## 1. Copiar a atualização com backup

Baixe `Atualizacao_P6_P7_Prompts_v3.zip` e salve na raiz `TRAB FINAL` ou na pasta Downloads. No PowerShell já aberto na raiz `TRAB FINAL`, com `.venv` ativado:

```powershell
$zip = ".\Atualizacao_P6_P7_Prompts_v3.zip"
if (-not (Test-Path $zip)) { $zip = "$HOME\Downloads\Atualizacao_P6_P7_Prompts_v3.zip" }
if (-not (Test-Path $zip)) { throw "ZIP não encontrado; baixe-o e salve em TRAB FINAL ou Downloads." }
Expand-Archive -LiteralPath $zip -DestinationPath ".\Atualizacao_P6_P7_v3" -Force

New-Item -ItemType Directory -Force ".\docs\backups" | Out-Null
Copy-Item ".\scripts\run_p6_p7_extension.py" ".\docs\backups\run_p6_p7_extension_v2.py" -Force
Copy-Item ".\tests\test_p6_p7_extension.py" ".\docs\backups\test_p6_p7_extension_v2.py" -Force

Copy-Item ".\Atualizacao_P6_P7_v3\scripts\run_p6_p7_extension.py" ".\scripts\run_p6_p7_extension.py" -Force
Copy-Item ".\Atualizacao_P6_P7_v3\tests\test_p6_p7_extension.py" ".\tests\test_p6_p7_extension.py" -Force
Copy-Item ".\Atualizacao_P6_P7_v3\PROMPTS_P6_P7_V3.md" ".\docs\PROMPTS_P6_P7_V3.md" -Force
```

**Atenção:** caso já tenha alterado localmente qualquer um dos arquivos novos depois da v2, faça backup dessas alterações antes de substituí-los.

## 2. Verificar a versão e executar os testes

```powershell
python -c "from scripts.run_p6_p7_extension import PROMPT_VERSION, OUT; print(PROMPT_VERSION); print(OUT)"
python -m unittest discover -s tests -p "test_p6_p7_extension.py" -v
```

A versão deve ser `persona-query-paraphrase-v3-literal-quotes-retry1`, e a pasta terminar em `results\personas_p6_p7_v3`. Os 22 testes passaram no ambiente de desenvolvimento, sem exigir Ollama, GPU ou ChromaDB.

## 3. Gerar e revisar um piloto com Qwen2.5 3B

```powershell
python scripts/run_p6_p7_extension.py generate --ids 1,2,3
python scripts/run_p6_p7_extension.py review
Import-Csv ".\results\personas_p6_p7_v3\review.csv" |
    Select-Object id_questao,variant,original,paraphrase,flags,n_tentativas,status_auditoria |
    Format-List
```

A v3 **não reutiliza** nem reescreve o cache da v2. O arquivo bruto `results/personas_p6_p7_v3/paraphrases.jsonl` registra `attempts` de cada pergunta/persona, inclusive a primeira tentativa quando houver regeneração corretiva. `review.csv` contém a **última candidata**, os alertas e o número de tentativas.

A geração faz **no máximo 2 tentativas**: uma geração inicial; uma segunda tentativa apenas se houver alerta mecânico/heurístico previsto no código. Sempre é registrada a segunda candidata quando ela ocorre, mesmo que continue ruim. **Nenhuma tentativa é aprovada automaticamente ou substituída por P0.**

## 4. Regras para auditoria manual

Edite `results/personas_p6_p7_v3/review.csv` (mantendo todas as outras colunas):

| `status_auditoria` | `approved` | Quando usar |
|---|---:|---|
| `EQUIVALENTE` | `1` | Preserva todas as informações e atende ao registro linguístico da persona, além de não ser idêntica. |
| `SEM_ALTERACAO` | `0` | Repetiu a pergunta original. |
| `REJEITAR` | `0` | Mudou significado, omitiu componente, alterou aspas ou não atende à persona. |
| `REVISAR` | `0` | Revisão ainda pendente. |

A validação bloqueia automaticamente `EQUIVALENTE` se detectar `QUOTED_SPANS_ALTERADOS`, `NUMEROS_DIFERENTES`, `NEGACOES_DIFERENTES`, `FORMATO_PERGUNTA`, `QUEBRA_DE_LINHA` ou `VAZIA_OU_IDENTICA`. **Ausência de alertas NÃO garante equivalência.** Mudanças sutis de sentido ou de adequação da persona exigem auditoria humana. Trechos protegidos são comparados literalmente incluindo os delimitadores de aspas.

A análise principal é pareada somente nas perguntas com **P6 e P7 aprovadas**. Consulte o guia anterior para os comandos `evaluate` e `analyze` depois da auditoria, mantendo a conexão com o índice P0 controlado usado em P5.

## 5. Procedimento científico

- Os prompts finais são versionados e registrados com SHA-256; `PROMPTS_P6_P7_V3.md` inclui os textos exatos.
- Os exemplos few-shot são de assuntos diferentes do benchmark e não são dados de referência.
- As personas são **simuladas** por LLM, não participantes humanos reais.
- Os IDs 1–3 orientaram o desenvolvimento dos prompts. Na avaliação, sinalize a característica e faça uma análise de sensibilidade excluindo-os (além de qualquer piloto exploratório anterior pertinente).
- A P5 continua com seu protocolo e auditoria originais. Qualquer comparação deve descrever o uso anterior de fallback, se existente.
- Evite selecionar frases pelo resultado da busca. A revisão ocorre *antes* da recuperação.
- Se refizer o piloto da v3, **não apague o JSONL antigo**. Salve outra execução com `--cache` e `--review` em caminhos alternativos para preservar a rastreabilidade.
