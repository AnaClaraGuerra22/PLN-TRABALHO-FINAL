# Correção de HTTP 403 / Cloudflare 1010 — auditoria semântica P5/P6/P7

## Diagnóstico

A validação local identificou 390 consultas completas, e 10 testes antigos passaram. As requisições ao juiz `openai/gpt-oss-120b` retornaram `HTTP 403, error code: 1010` em todos os casos e **nenhum julgamento foi produzido**. A documentação da Cloudflare identifica o código 1010 como bloqueio do cliente baseado na assinatura de acesso, não como um erro das paráfrases. A causa exata do bloqueio no seu ambiente ainda não foi determinada.

A versão inicial usava `urllib.request` (Python-urllib). Esta correção usa o **SDK oficial `groq`**, que é um cliente de API suportado pelo provedor, e **interrompe imediatamente** diante de 403, 401, 404, 422 ou 429 persistentes. Ela não desativa proteção nem garante que o provedor aceitará a requisição.

## Segurança dos dados

- Não substitui P0, P5, P6, P7, SPAmazon-QA, ChromaDB ou resultados de recuperação.
- Mantém o mesmo protocolo `spamazon-paraphrase-semantic-audit-v1`, prompts, modelo, temperatura e esquema de relatório.
- Cache positivo `julgamentos.jsonl` é preservado; erros são registrados em `erros_julgamento.jsonl`.
- Parecer LLM não é aprovação por especialista: `approved=0` permanece.
- Não compartilhe seu `GROQ_API_KEY`; mantenha `.env` fora do Git.

## Instalar (PowerShell, dentro de TRAB FINAL)

```powershell
$zip = ".\Correcao_Groq_403_Auditoria.zip"
if (-not (Test-Path $zip)) { $zip = "$HOME\Downloads\Correcao_Groq_403_Auditoria.zip" }
if (-not (Test-Path $zip)) { throw "ZIP não encontrado. Baixe o arquivo." }
Expand-Archive -LiteralPath $zip -DestinationPath ".\Correcao_Groq_403_Auditoria" -Force

.\.venv\Scripts\Activate.ps1
python -m pip install groq

New-Item -ItemType Directory -Path ".\docs\backups" -Force | Out-Null
Copy-Item ".\scripts\audit_gpt6_paraphrases.py" ".\docs\backups\audit_gpt6_paraphrases_urllib_v1.py" -Force
Copy-Item ".\Correcao_Groq_403_Auditoria\scripts\audit_gpt6_paraphrases.py" ".\scripts\audit_gpt6_paraphrases.py" -Force
Copy-Item ".\Correcao_Groq_403_Auditoria\tests\test_audit_gpt6_paraphrases.py" ".\tests\test_audit_gpt6_paraphrases.py" -Force
```

## Testar sem API

```powershell
python -m unittest discover -s tests -p "test_audit_gpt6_paraphrases.py" -v
python scripts/audit_gpt6_paraphrases.py preflight
```

## Primeiro teste com API: somente UMA chamada

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids 1 --variants P5 --passes 1
```

Se obtiver `Q1/P5 V1: ...; persistido`, a conexão está funcional. Depois prossiga com o piloto completo:

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids 1,2,3 --passes 2
```

E, somente se esse piloto funcionar:

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids all --passes 2
```

## Se ainda receber HTTP 403 / 1010

Não repita em loop. Verifique se acessa o console do Groq normalmente e contate suporte do Groq com o horário, endpoint, status HTTP, código 1010 e eventual Cloudflare Ray ID (se presente). **Não envie a chave da API**. Problemas de permissão/bloqueio na borda só podem ser resolvidos pelo provedor. Se não houver acesso à API, mantenha `preflight.csv` e reporte a auditoria LLM como não executada; não apresente os 390 pares como aprovados.

Documentação: https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-1xxx-errors/error-1010/ e https://console.groq.com/docs/quickstart
