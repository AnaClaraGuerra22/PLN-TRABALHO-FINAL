# Correção dos prompts P6 e P7 — versão 2

Esta atualização foi elaborada depois da auditoria do piloto Q1–Q3, em que as seis paráfrases apresentaram problemas de adequação à persona e/ou fidelidade semântica. **Não altera P0–P5, o ChromaDB, o Qwen instalado, nem os resultados já obtidos.**

## O que muda

- Prompt P6: foco mais nítido em vocabulário de pessoa não especialista, sem introduzir conteúdo novo.
- Prompt P7: registro técnico-científico, sem aumentar a complexidade da informação solicitada.
- Exemplos few-shot em outros assuntos para preservar: (a) duas quantidades separadas, (b) quantidade exata de fatores, (c) um resultado principal.
- Novos alertas heurísticos: `POSSIVEL_FUSAO_DE_QUANTIDADES`, `RESULTADO_SINGULAR_VIROU_PLURAL`, `SOLICITACAO_EXTRA_SOBRE_COMO`, `PERSONAS_INDISTINTAS`.
- Questionários **idênticos** à pergunta original podem ser classificados como `SEM_ALTERACAO`, com `approved=0` (não contam como paráfrase efetiva na comparação principal).
- Par P6/P7 idêntico não pode ser aprovado simultaneamente.
- **Novo cache, separado:** `results/personas_p6_p7_v2/`. A versão anterior em `results/personas_p6_p7/` é preservada.
- A versão do prompt passa a `persona-query-paraphrase-v2-controlled-examples` e é registrada por hash no cache.

## Instalação no projeto existente (PowerShell)

Execute na raiz da pasta `TRAB FINAL`, com `.venv` já ativado, **depois de extrair** o pacote para a subpasta `Correcao_P6_P7_v2`.

```powershell
New-Item -ItemType Directory -Force .\docs\backups | Out-Null
Copy-Item .\scripts\run_p6_p7_extension.py .\docs\backups\run_p6_p7_extension_v1.py
Copy-Item .\tests\test_p6_p7_extension.py .\docs\backups\test_p6_p7_extension_v1.py
Copy-Item .\Correcao_P6_P7_v2\scripts\run_p6_p7_extension.py .\scripts\run_p6_p7_extension.py -Force
Copy-Item .\Correcao_P6_P7_v2\tests\test_p6_p7_extension.py .\tests\test_p6_p7_extension.py -Force
```

Confira **antes de gerar**:

```powershell
python -m unittest discover -s tests -p "test_p6_p7_extension.py" -v
python -c "from scripts.run_p6_p7_extension import PROMPT_VERSION,OUT; print(PROMPT_VERSION,OUT)"
```

Esperado: `persona-query-paraphrase-v2-controlled-examples` e pasta terminando em `personas_p6_p7_v2`.

Novo piloto com Qwen já instalado:

```powershell
python scripts/run_p6_p7_extension.py generate --ids 1,2,3
python scripts/run_p6_p7_extension.py review
Import-Csv .\results\personas_p6_p7_v2\review.csv | Select-Object id_questao,variant,original,paraphrase,flags | Format-List
```

**Pare antes da execução integral** e confira: preservação de componentes numéricos, quantidades, resultado principal singular, nomes próprios, diversidade linguística P6/P7.

## Auditoria

O novo `results/personas_p6_p7_v2/review.csv` é o arquivo para auditoria humana. Valores permitidos:

| status_auditoria | approved | Interpretação |
|---|---:|---|
| `EQUIVALENTE` | `1` | Paráfrase semanticamente fiel e não idêntica |
| `SEM_ALTERACAO` | `0` | Pergunta original sem mudança; registrada, mas não conta para comparação principal |
| `REJEITAR` | `0` | Perda/acréscimo de intenção ou persona inadequada |
| `REVISAR` | `0` | Ainda pendente |

Os avisos automáticos são **heurísticos**; ausência de alerta não significa equivalência. Marcar a auditoria antes de realizar novas buscas evita contaminação por resultados da recuperação.

## Observação científica

As personas são **simuladas**, não grupos reais de participantes humanos. O estudo mede sensibilidade da recuperação a reformulações linguísticas sintéticas, condicionadas pelos prompts do Qwen2.5 3B.

A versão v2 altera os prompts após a avaliação do piloto. Registre explicitamente que os IDs 1–3 foram usados no desenvolvimento dos prompts e, na análise principal, apresente uma análise de sensibilidade sem esses IDs, especialmente se optar por incluir as três perguntas na execução final.

Não execute P0–P5 novamente. A conexão com o índice P0 controlado só será usada depois da auditoria, na etapa `evaluate`, como já descrito no guia anterior.
