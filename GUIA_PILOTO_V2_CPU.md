# Piloto RAG por persona — V2 para CPU limitada (INF791)

## Objetivo

Esta versão é uma **nova condição de execução**, não uma continuação de `geracao_rag_piloto_v1`.
Preserva o ClimateChat GGUF, os cinco chunks por variante, os rankings congelados P0/P5/P6/P7, o SPAmazon-QA e a seed 42.
As alterações são declaradas e versionadas:

| Parâmetro | V1 | V2 |
|---|---|---|
| n_ctx | 8192 | 4096 (padrão) |
| max_tokens | 2048 | 384 (padrão) |
| n_gpu_layers | 0 | 0 |
| execução | LangChain LlamaCpp, sem streaming | `llama_cpp.Llama` diretamente, com streaming e progresso |
| início do prompt | `<s>[INST]` | `[INST]` (BOS acrescentado pelo runtime) |
| n_threads / n_batch | implícitos | 8 / 128 |
| saída | `.../geracao_rag_piloto_v1` | `.../geracao_rag_piloto_v2_cpu` |

**As duas respostas do V1 não são usadas pelo V2.** Não misture ou compare resultados de versões diferentes sem explicitar as mudanças.

## Instalação

Baixe `PLN_Piloto_CPU_V2_Instalacao.zip` e coloque-o em Downloads, sem mover as pastas existentes. Na raiz de `TRAB FINAL`:

```powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\PLN_Piloto_CPU_V2_Instalacao.zip'
if (-not (Test-Path -LiteralPath $zip)) { throw 'ZIP ausente em Downloads' }
Expand-Archive -LiteralPath $zip -DestinationPath '.' -Force
```

Arquivos novos: `scripts/run_persona_rag_pilot_v2.py`, `scripts/run_persona_rag_v2_with_timeout.py`, `tests/test_persona_rag_pilot_v2.py` e `GUIA_PILOTO_V2_CPU.md`. Não sobrescrevem os arquivos V1.

## Teste e pré-validação (sem inferência)

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m unittest discover -s tests -p 'test_persona_rag_pilot_v2.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Testes V2 falharam' }
& $python scripts/run_persona_rag_pilot_v2.py preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight V2 falhou' }
```

Antes de qualquer inferência, feche aplicações pesadas e confira RAM livre:

```powershell
$os = Get-CimInstance Win32_OperatingSystem
'{0:N2} GB RAM livre' -f ($os.FreePhysicalMemory / 1MB)
```

Com menos de aproximadamente 2 GB livres, não recomendamos forçar inferência neste computador. O modelo pesa 4,24 GB e pode gerar uso intenso de paginação. O limite não é uma garantia de desempenho.

## Uma única inferência com limite de 10 minutos

```powershell
& $python scripts/run_persona_rag_v2_with_timeout.py `
    --timeout-seconds 600 `
    generate --max-new 1 --ack-automatic-only

if ($LASTEXITCODE -eq 124) {
    Write-Host 'A inferencia excedeu 10 minutos. Pare e revise a estrategia; nao repita automaticamente.'
} elseif ($LASTEXITCODE -ne 0) {
    throw 'Falha no piloto V2: confira traceback acima'
}
```

O primeiro caso é Q1/P0, agora **na configuração V2**. O modelo informa quantos tokens o prompt consome e o progresso do streaming. A pergunta atual e cada texto recuperado são os mesmos da recuperação; a configuração do gerador foi modificada de modo explícito.

O script rejeita prompts que não couberem em `n_ctx=4096` considerando também os 384 tokens de resposta. Nesse caso, **não remova chunks nem aumente parâmetros na mesma pasta**; escolha um novo `--outdir` e `--n-ctx` e registre outra condição.

## Dados preservados

- V1: `results/personas_gpt6/geracao_rag_piloto_v1/answers.jsonl` com Q1/P0 e Q1/P5.
- V2: `results/personas_gpt6/geracao_rag_piloto_v2_cpu/answers.jsonl` e `manifest.json`.
- Auditoria: `results/personas_gpt6/auditoria_automatica_v1/` — não modificada.

As verificações de qualidade ainda serão necessárias: aderência ao gabarito, fidelidade aos chunks, completude e eventuais fragmentos de OCR indevidos. A geração é exploratória: os 20 trios possuem apenas parecer favorável de juiz automatizado.
