# Correção 2 — auditoria grátis Groq (P5 neutra)

**Diagnóstico:** o cliente oficial conseguiu resposta do modelo, mas a validação
rejeitou `adequacao_persona=ADEQUADA` para a P5 neutra, exigindo `NAO_APLICAVEL`.
A correção normaliza esse CAMPO de persona apenas para P5. **Não altera o
julgamento de equivalência semântica.** Guarda a resposta original em
`adequacao_persona_bruta` no arquivo de cache e em
`adequacao_persona_bruta_juiz` no CSV. Se o modelo responder PARCIAL ou
INADEQUADA para P5, o item vai para `REVISAR_AUTO`, não aprovação automática.

## Sem cobrança

Groq tem plano gratuito e bloqueia por limite (429) sem faturar o uso Free.
Não altere a conta para Developer/pago. Confira a sua conta em:
https://console.groq.com/settings/billing
Limites atualizados: https://console.groq.com/docs/rate-limits
O modelo openai/gpt-oss-120b possui limites que incluem tokens por dia.
A auditoria completa pode consumir mais do que o limite diário gratuito e
precisar ser retomada em outros dias. O cache persistente evita duplicação.

## Instalação (no PowerShell da pasta TRAB FINAL)

```powershell
$zip = ".\Correcao_Auditoria_Groq_Free_P5.zip"
if (-not (Test-Path $zip)) { $zip = "$HOME\Downloads\Correcao_Auditoria_Groq_Free_P5.zip" }
Expand-Archive -LiteralPath $zip -DestinationPath ".\Correcao_Auditoria_Groq_Free_P5" -Force
New-Item -ItemType Directory -Path ".\docs\backups" -Force | Out-Null
Copy-Item ".\scripts\audit_gpt6_paraphrases.py" ".\docs\backups\audit_gpt6_paraphrases_anterior.py" -Force
Copy-Item ".\Correcao_Auditoria_Groq_Free_P5\scripts\audit_gpt6_paraphrases.py" ".\scripts\audit_gpt6_paraphrases.py" -Force
Copy-Item ".\Correcao_Auditoria_Groq_Free_P5\tests\test_audit_gpt6_paraphrases.py" ".\tests\test_audit_gpt6_paraphrases.py" -Force
python -m unittest discover -s tests -p "test_audit_gpt6_paraphrases.py" -v
```

## Testar APENAS 1 pergunta

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids 1 --variants P5 --passes 1
```

## Se a primeira pergunta funcionar

Teste as três condições da mesma pergunta com 1 julgamento:

```powershell
python scripts/audit_gpt6_paraphrases.py audit --provider groq --model openai/gpt-oss-120b --env-file "C:\TCCII\UNSTRUCTURED\.env" --ids 1 --passes 1
```

Depois use amostras pequenas ou execute `--ids all --passes 2` somente quando
os testes passarem. Se ocorrer HTTP 429, **não faça upgrade**: aguarde a
renovação da cota e repita o comando (o cache evita reenvio das concluídas).

Auditoria por um juiz LLM continua não equivalente à revisão humana especialista.
