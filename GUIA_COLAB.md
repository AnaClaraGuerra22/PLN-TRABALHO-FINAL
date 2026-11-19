# Executar piloto P0/P5/P6/P7 no Colab (ClimateChat original)

## Por que
A CPU local levou quase 3 minutos sem concluir Q1/P0 na V2, com ~0,75 GB livres de RAM. Esta rota **não muda o modelo**, a recuperação, os cinco trechos, os textos, o gabarito ou os parâmetros de geração; muda o backend para CUDA em ambiente remoto e mantém o experimento como `v2-colab-cuda`.

## Etapa A — Windows / PowerShell
No diretório `TRAB FINAL`, extraia o ZIP entregue pelo ChatGPT **sem substituir** os scripts históricos. Ele contém `scripts/export_persona_colab_bundle.py`.

```
& ".\.venv\Scripts\python.exe" scripts/export_persona_colab_bundle.py
```

Ele produzirá `results\personas_gpt6\pln_persona_colab_inputs.zip`, contendo somente os 80 prompts preparados com seus chunks e as evidências de hash. **Não contém pesos do modelo.** Caso queira apenas Q1, use `--ids 1` (gera outro pacote, não sobrescreva o anterior).

## Etapa B — Google Drive
Crie `Meu Drive/PLN_ClimateChat/` e envie:
- `C:\TCCII\MODELO\ClimateChat.i1-Q4_K_M.gguf` (~4,24 GiB)
- `results\personas_gpt6\pln_persona_colab_inputs.zip`

Os prompts incluem trechos do corpus SPA e respostas esperadas. Revise as permissões de compartilhamento dos arquivos; não inclua `.env`, chaves, dados pessoais ou tokens.

## Etapa C — Google Colab
Abra **https://colab.research.google.com/**, carregue `PLN_ClimateChat_Colab.ipynb` e escolha *Ambiente de execução → Alterar tipo de ambiente de execução → GPU*. Execute as células na ordem.

- Acesso à GPU não é garantido pelo Colab gratuito e pode exigir uma conta/planos compatíveis.
- Wheels CUDA oficiais de `llama-cpp-python` exigem Python 3.10–3.12; se o Colab fornecer outra versão, pare e relate o resultado, em vez de compilar às cegas.
- O notebook instala a wheel CUDA e verifica suporte efetivo ao offload; não aceita silenciosamente execução CPU.
- Comece com `MAX_NEW = 1`. Para continuar posteriormente, `MAX_NEW = 3` e execute a mesma célula novamente.
- Resultados incrementais em `Meu Drive/PLN_ClimateChat/resultados_v2_colab_cuda/answers.jsonl`.
- Respostas interrompidas **não** são salvas como completas.

## Comparabilidade e ética
Paráfrases foram classificadas como `FAVORAVEL_AUTO`, não validadas por humanos. Uma troca de backend e de versão de `llama-cpp-python` pode mudar resultados numéricos, embora modelo/prompts/seed sejam mantidos; registre isto no artigo. As duas respostas V1 continuam intocadas. Evite enviar o GGUF a terceiros sem verificar a licença do modelo.
