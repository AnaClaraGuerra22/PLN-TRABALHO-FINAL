# PLN / INF791 — Piloto de respostas do AmazoniaExpert.IA com paráfrases P0/P5/P6/P7

**Versão:** `spamazon-persona-rag-pilot-v1` • **Finalidade:** gerar respostas localmente para um piloto exploratório de **20 questões × 4 formulações = 80 respostas**, sem mexer no experimento histórico P0–P4.

## O que foi verificado no pacote de origem

- `P0_P5_P6_P7_GPT6_130.csv` reúne 130 perguntas × quatro formulações (P0, P5, P6, P7).
- `auditoria_390.csv` e `trios_favoraveis_auto.csv` identificam **20 questões** com três paráfrases favoráveis automaticamente e **zero aprovações humanas**. Os IDs são: `1,2,3,4,5,10,13,15,16,17,18,21,22,23,25,26,27,28,29,30`.
- Os resultados de recuperação P5 e P6/P7 disponibilizados contêm **Top-10** por questão. O script usa os cinco primeiros chunks de cada condição.
- O gerador antigo `generate_downstream_responses.py` usa ClimateChat com seed por completion, porém está restrito a 32 questões e P0–P4, e enviava a pergunta original para todas essas variantes. **Não o execute com os novos dados.**

## Dependências locais NÃO presentes no ZIP

Os arquivos abaixo são **obrigatórios** e já existiam, segundo o histórico do projeto, na raiz `TRAB FINAL`:

- `SPAmazon-QA.json` (gabaritos e perguntas originais),
- `data/reference/p0_chunks.jsonl` (**6.900 textos originais** do corpus),
- `results/raw/controlled_rankings.csv` (ranking P0 histórico),
- `C:\TCCII\MODELO\ClimateChat.i1-Q4_K_M.gguf` (modelo local GGUF).

O ZIP do piloto **não contém**, não altera e não reconstrói esses recursos, nem modifica o ChromaDB. Se algum caminho estiver diferente, passe `--qa`, `--p0-chunks`, `--p0-ranks` ou `--model` conforme necessário. Para geração, o ambiente precisa ter `langchain-community` e sua instalação funcional de `llama-cpp-python`, a mesma usada no experimento anterior.

## Instalação sem sobrescrever resultados anteriores

Na raiz `TRAB FINAL`, extraia o ZIP (contém apenas o script, os testes e este guia):

```powershell
Expand-Archive -LiteralPath ".\PLN_Piloto_RAG_Parafrases_v1.zip" -DestinationPath "." -Force

$python = "python"
if (Test-Path ".\.venv\Scripts\python.exe") { $python = ".\.venv\Scripts\python.exe" }

& $python -m unittest discover -s tests -p "test_persona_rag_pilot.py" -v
if ($LASTEXITCODE -ne 0) { throw "Testes falharam" }
```

Os testes **não acessam Groq** e usam chunks fictícios exclusivamente em diretórios temporários, que são descartados ao terminar. Não geram resultados científicos.

## Etapa 1 — Validação completa dos dados sem carregar o modelo

```powershell
& $python scripts/run_persona_rag_pilot.py preflight
if ($LASTEXITCODE -ne 0) { throw "Preflight falhou — nao iniciar a geracao" }
```

Resultado esperado: `PREFLIGHT OK: 20 questões, 80 condições` (se os arquivos locais corresponderem ao protocolo). O preflight verifica: equivalência P0–QA, associação de cada P5/P6/P7 com a auditoria correta, dois julgamentos por paráfrase candidata, rankings Top-10 completos em cada condição, IDs dos cinco primeiros chunks e seus textos originais no corpus P0, sem gerar respostas nem consumir API.

**Se algum arquivo estiver ausente, NÃO copie dados sintéticos nem substitua por índices diferentes.** Informe o erro e investigue o caminho.

## Etapa 2 — Piloto controlado de apenas quatro respostas

```powershell
& $python scripts/run_persona_rag_pilot.py generate --max-new 4 --ack-automatic-only
if ($LASTEXITCODE -ne 0) { throw "Geracao do piloto interrompida; verifique a mensagem" }
```

- Gera as quatro formulações da primeira questão da lista (Q1), sempre com o **Top-5 específico da variante** e **texto original do chunk P0**.
- P0 recebe a pergunta original; P5 a pergunta neutra; P6 a leiga; P7 a científica.
- Mantém **literalmente** o prompt da implementação histórica, `temperature=0.1`, `seed=42` reinicializada por completion, `n_ctx=8192`, `max_tokens=2048`, `top_p=0.9`, `top_k=40`, `repeat_penalty=1.15`, `n_gpu_layers=0` e os mesmos tokens de parada.
- Confere tamanho do prompt quando o tokenizer estiver disponível. Se exceder o contexto disponível, interrompe sem truncar silenciosamente.

## Etapa 3 — Continuar a partir do checkpoint

Depois de inspecionar o piloto, execute **o mesmo comando**, agora sem `--max-new`. Não mude o conjunto de IDs, caminhos, parâmetros ou dados dentro da mesma pasta de resultados:

```powershell
& $python scripts/run_persona_rag_pilot.py generate --ack-automatic-only
```

Se uma geração falhar, as respostas válidas anteriores permanecem em `answers.jsonl`. Reexecutar usa os hashes do prompt/contexto e o manifesto congelado, pulando respostas concluídas. **Os IDs são congelados automaticamente no primeiro manifesto**: se a auditoria posteriormente aprovar novas questões e o arquivo de trios crescer, a retomada continua com a coorte original. O hash da auditoria protege especificamente os registros selecionados, sem bloquear a retomada por avaliações de outras questões. Os arquivos são gravados somente em:

`results/personas_gpt6/geracao_rag_piloto_v1/`

- `manifest.json`: parâmetros, arquivos de entrada, hashes, IDs, identidade do GGUF.
- `answers.jsonl`: checkpoint append-only (cada conclusão salva imediatamente).
- `answers.csv`: cópia tabular atualizada após cada conclusão.

Se precisar de uma bateria totalmente diferente, use `--outdir` novo. Nunca sobrescreva os resultados históricos `results/raw/downstream_responses_rag.*`.

## Etapa 4 — Preparar insumos para avaliação FUTURA, sem chamar o juiz

```powershell
& $python scripts/run_persona_rag_pilot.py export-judge
```

Produz `results/personas_gpt6/geracao_rag_piloto_v1/judge_inputs_PENDENTE.csv`, com pergunta, gabarito, resposta, variante e identificadores. **Isso NÃO atribui notas nem chama Groq.** Será necessário desenhar, testar e executar o avaliador de respostas P0/P5/P6/P7 separadamente, preservando a mesma rubrica para todas as condições. A auditoria de equivalência das perguntas não deve ser confundida com a avaliação da qualidade das respostas.

## Restrições e interpretação dos resultados

1. Os 20 trios foram escolhidos pela **ordem em que a auditoria automática chegou a parecer favorável**, não por amostragem aleatória. São uma **amostra de conveniência para validação técnica**, não uma estimativa da população de 130 questões.
2. `FAVORAVEL_AUTO` não implica equivalência aprovada por especialista. Antes de análises confirmatórias, rever os casos do piloto e registrar decisões humanas em arquivo separado, sem editar a auditoria original.
3. O estudo da robustez requer comparação **pareada por ID**, entre respostas que vierem a ser avaliadas sob critérios idênticos. Não concluir qualidade de respostas apenas por Hit@k/MRR@10.
4. A extração do corpus, o índice Chroma, o modelo e as configurações de inferência devem permanecer congelados. A comparação depende dos rankings históricos de P0, P5, P6 e P7; esses rankings não são reexecutados por este script.
5. O script só faz **geração local com ClimateChat**. Não envia nada a Groq, nem usa GPT-6 para responder às questões.
6. Os testes usam um modelo **simulado**; os outputs de teste não constituem respostas reais do ClimateChat. A inferência real será testada no ambiente Windows com o GGUF.
