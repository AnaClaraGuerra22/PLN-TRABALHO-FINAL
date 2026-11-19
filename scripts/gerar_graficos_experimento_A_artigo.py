#!/usr/bin/env python3
"""Figuras reproduzíveis do Experimento A — INF791 / SPAmazon-QA.

Entrada: avaliacao_80.csv (obrigatório), answers.jsonl (opcional para fig. 07).
Saída: PNG e PDF por figura, resumo_graficos.csv e metadados_graficos.json.
Sem GPU, sem Groq e sem alteração das 80 respostas ou notas.

No Colab:
    python gerar_graficos_experimento_A.py \
      --avaliacao /content/drive/MyDrive/PLN_ClimateChat/avaliacao_juiz_experimento_A_v1/avaliacao_80.csv \
      --answers /content/drive/MyDrive/PLN_ClimateChat/resultados_v2_colab_cuda/answers.jsonl \
      --out /content/drive/MyDrive/PLN_ClimateChat/graficos_experimento_A_v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # funciona tanto no Colab quanto em execução sem interface
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

VARIANTS = ['P0', 'P5', 'P6', 'P7']
LABELS = {'P0':'Original', 'P5':'Neutra', 'P6':'Leigo', 'P7':'Pesquisador'}
COLORS = {'P0':'#365b84', 'P5':'#c88240', 'P6':'#298f79', 'P7':'#885a9e'}
CRITERIA = {'correcao_factual': 'Correção factual', 'completude': 'Completude', 'coerencia': 'Coerência'}
SEED = 20261106

# Percentuais do experimento de recuperação de 130 questões, já auditados e
# registrados no relatório ANALISE_EXPERIMENTO_A.md. NÃO vêm da avaliação de 80.
RETRIEVAL_130 = {
    'P0': [79.2308, 90.0000, 93.0769, 95.3846],
    'P5': [79.2308, 89.2308, 94.6154, 95.3846],
    'P6': [75.3846, 86.9231, 90.7692, 92.3077],
    'P7': [78.4615, 88.4615, 94.6154, 95.3846],
}


def setup_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.titlesize': 15,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 135,
        'savefig.dpi': 230,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#8a96a7',
        'text.color': '#273343',
        'axes.labelcolor': '#273343',
        'xtick.color': '#4a5565',
        'ytick.color': '#4a5565',
        'grid.color': '#c9d3df',
    })


def save(fig, directory: Path, stem: str, note: str = '') -> None:
    if note:
        fig.text(0.025, 0.025, note, va='bottom', ha='left', fontsize=8.4, color='#536071', wrap=True)
    fig.savefig(directory / (stem + '.png'), dpi=230, bbox_inches='tight', pad_inches=.22)
    fig.savefig(directory / (stem + '.pdf'), bbox_inches='tight', pad_inches=.22)
    plt.close(fig)


def save_clean(fig, directory: Path, stem: str) -> None:
    """Salva versão compacta para artigo, sem título ou nota de rodapé."""
    fig.savefig(directory / (stem + '.png'), dpi=230, bbox_inches='tight', pad_inches=.08)
    fig.savefig(directory / (stem + '.pdf'), bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def load_and_verify(evaluation_path: Path, answers_path: Path | None):
    if not evaluation_path.is_file():
        raise FileNotFoundError('CSV não encontrado: ' + str(evaluation_path))
    df = pd.read_csv(evaluation_path, encoding='utf-8-sig')
    needed = {'id_questao', 'variant', 'pergunta', 'gabarito', 'resposta_rag',
              'correcao_factual', 'completude', 'coerencia', 'finish_reason',
              'duration_seconds', 'response_sha256'}
    missing = needed - set(df)
    if missing:
        raise ValueError('CSV sem colunas esperadas: ' + ', '.join(sorted(missing)))
    if len(df) != 80:
        raise ValueError('Esperadas 80 respostas; recebidas ' + str(len(df)))
    df['id_questao'] = pd.to_numeric(df['id_questao'], errors='raise').astype(int)
    if set(df['variant']) != set(VARIANTS) or df['variant'].value_counts().to_dict() != {v:20 for v in VARIANTS}:
        raise ValueError('Distribuição de variantes inesperada; esperado 20 para cada P0/P5/P6/P7.')
    if df[['id_questao','variant']].duplicated().any() or df['id_questao'].nunique()!=20:
        raise ValueError('Questões/variantes duplicadas ou 20 IDs não encontrados.')
    for criterion in CRITERIA:
        df[criterion] = pd.to_numeric(df[criterion], errors='raise').astype(int)
        if not df[criterion].between(1,5).all():
            raise ValueError('Escala inválida em ' + criterion)
    if not df['finish_reason'].isin(['stop','length']).all():
        raise ValueError('Encontrados motivos de parada além de stop/length.')
    if df[list(needed)].isna().any().any():
        raise ValueError('Há valores ausentes em colunas essenciais.')
    # Independente do campo declarado: confere o hash da string registrada.
    for r in df.itertuples(index=False):
        digest=hashlib.sha256(r.resposta_rag.encode('utf-8')).hexdigest()
        if digest != r.response_sha256:
            raise ValueError(f'Hash da resposta inválido: Q{r.id_questao}/{r.variant}')
    ids = sorted(df['id_questao'].unique().tolist())
    pairs = {(int(r.id_questao),r.variant) for r in df.itertuples(index=False)}
    if pairs != {(q,v) for q in ids for v in VARIANTS}:
        raise ValueError('Uma ou mais questões não têm as quatro versões.')
    answers=None
    if answers_path is not None:
        if not answers_path.is_file():
            print('AVISO: answers.jsonl não encontrado; gráfico 07 será omitido:', answers_path)
        else:
            answers=[json.loads(line) for line in answers_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            by = {(int(r['id_questao']),r['variant']):r for r in answers}
            if len(answers)!=80 or len(by)!=80 or set(by)!=pairs:
                raise ValueError('JSONL não corresponde às 80 combinações do CSV.')
            for r in df.itertuples(index=False):
                if by[(r.id_questao,r.variant)]['response_sha256'] != r.response_sha256:
                    raise ValueError('Divergência entre CSV e JSONL em Q' + str(r.id_questao))
            answers=by
    return df, ids, answers


def ordered_pivot(df, criterion, ids):
    return df.pivot(index='id_questao',columns='variant',values=criterion).loc[ids, VARIANTS]


def bootstrap_mean_intervals(df, criterion, ids, B=12000):
    # Reamostragem por questão mantém o pareamento entre as quatro condições.
    mat=ordered_pivot(df, criterion, ids).to_numpy(float)
    rng=np.random.default_rng(SEED + list(CRITERIA).index(criterion))
    samples=mat[rng.integers(0,len(ids),size=(B,len(ids)))].mean(axis=1)
    return np.quantile(samples,[.025,.975],axis=0)


def fig01_means_with_ci(df, ids, out):
    fig, ax=plt.subplots(figsize=(10.6,5.4))
    for j,(col,name) in enumerate(CRITERIA.items()):
        v=df.groupby('variant')[col].mean().reindex(VARIANTS)
        lo,hi=bootstrap_mean_intervals(df,col,ids)
        for k,variant in enumerate(VARIANTS):
            x=j+(k-1.5)*.17
            ax.errorbar(x, v[variant], yerr=[[v[variant]-lo[k]],[hi[k]-v[variant]]],
                        fmt='o', color=COLORS[variant], markersize=8, linewidth=1.6, capsize=3.5)
            ax.text(x,v[variant]+.11,f'{v[variant]:.2f}'.replace('.',','),ha='center',fontsize=8.5,color=COLORS[variant])
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],marker='o',ls='',color=COLORS[v],label=f'{v} · {LABELS[v]}') for v in VARIANTS]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=4,frameon=False)
    ax.set_xticks(range(3),list(CRITERIA.values()))
    ax.set_xlim(-.52,2.52);ax.set_ylim(1,5.35);ax.set_yticks([1,2,3,4,5]);ax.set_ylabel('Nota média do juiz (1–5)')
    ax.grid(axis='y',alpha=.55);ax.set_axisbelow(True)
    fig.subplots_adjust(bottom=.14,top=.80)
    save_clean(fig,out,'fig01_medias_e_ic_bootstrap')


def fig02_factual_distribution(df,out):
    fig,ax=plt.subplots(figsize=(10.7,5.7))
    likert_colors=['#c75a54','#e3a38d','#d9dce2','#82bba8','#2b826e']
    for j,v in enumerate(VARIANTS):
        counts=df.loc[df.variant==v,'correcao_factual'].value_counts().reindex(range(1,6),fill_value=0)
        left=0
        for score,count in counts.items():
            if count:
                ax.barh(j,count*5,left=left,height=.56,color=likert_colors[score-1],edgecolor='white',linewidth=1)
                if count>=2: ax.text(left+count*2.5,j,str(count),ha='center',va='center',fontsize=10,
                                     color='#25313f' if score==3 else 'white',fontweight='bold')
            left+=count*5
    ax.set_yticks(range(4),[f'{v} · {LABELS[v]}' for v in VARIANTS]);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.set_xticks([0,20,40,60,80,100]);ax.set_xlabel('Percentual das 20 respostas de cada variante')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c,label=f'Nota {j}') for j,c in enumerate(likert_colors,1)],
              ncol=5,loc='upper center',bbox_to_anchor=(.5,1.12),frameon=False)
    ax.set_title('02 · Distribuição das notas de correção factual',pad=35)
    ax.spines['left'].set_visible(False);ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True)
    fig.subplots_adjust(left=.22,right=.98,top=.76,bottom=.18)
    save(fig,out,'fig02_distribuicao_factual_likert',
         'Os números dentro das barras são contagens de respostas (n=20 por variante), não médias; escala Likert de 1 a 5.')


def fig03_paired_heatmap(df,ids,out):
    b=ordered_pivot(df,'correcao_factual',ids)
    mat=np.vstack([(b[v]-b['P0']).to_numpy() for v in VARIANTS[1:]])
    fig,ax=plt.subplots(figsize=(14.3,4.5))
    cmap=plt.colormaps['PuOr'].reversed()
    im=ax.imshow(mat,cmap=cmap,norm=TwoSlopeNorm(vmin=-4,vcenter=0,vmax=4),aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(ids)),[f'Q{x}' for x in ids]);ax.set_yticks(range(3),['P5 − P0','P6 − P0','P7 − P0'])
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val=int(mat[r,c]);ax.text(c,r,f'{val:+d}' if val else '0',va='center',ha='center',fontsize=9,
                                  color='white' if abs(val)>=3 else '#192a3c',fontweight='bold' if val else 'normal')
    for x in np.arange(-.5,len(ids),1):ax.axvline(x,color='white',linewidth=.7)
    for y in np.arange(-.5,3,1):ax.axhline(y,color='white',linewidth=.7)
    cb=fig.colorbar(im,ax=ax,shrink=.84,pad=.012);cb.set_label('Diferença na nota factual (−4 a +4)')
    ax.set_title('03 · Onde cada reformulação melhora ou piora a correção factual',pad=15)
    fig.subplots_adjust(left=.085,right=.965,top=.79,bottom=.29)
    save(fig,out,'fig03_delta_factual_por_questao',
         'Cada coluna é a mesma questão. Valores positivos favorecem a reformulação; negativos favorecem P0. Branco/centro indica empate.')


def fig04_win_tie_loss(df,ids,out):
    rows=[]
    for metric,label in CRITERIA.items():
        piv=ordered_pivot(df,metric,ids)
        for v in VARIANTS[1:]:
            delta=piv[v]-piv['P0']
            rows.append((f'{label} · {v}',int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())))
    fig,ax=plt.subplots(figsize=(11.4,7.0))
    colors=['#365b84','#cdd4dd','#2e997f']
    for i,(label,loss,tie,win) in enumerate(rows):
        left=0
        for count,color in zip([loss,tie,win],colors):
            if count:
                ax.barh(i,count,left=left,height=.62,color=color,edgecolor='white',linewidth=1.2)
                if count>=2:ax.text(left+count/2,i,str(count),ha='center',va='center',fontsize=10,
                                    color='#243242' if color==colors[1] else 'white',fontweight='bold')
            left+=count
    ax.set_yticks(range(len(rows)),[r[0] for r in rows]);ax.invert_yaxis()
    ax.set_xlim(0,20);ax.set_xticks([0,5,10,15,20]);ax.set_xlabel('Número de questões (20 por comparação)')
    ax.set_title('04 · Ganhos, empates e perdas em relação à pergunta original',pad=17)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c,label=t) for c,t in zip(colors,['P0 melhor','Empate','Reformulação melhor'])],
              loc='lower center',bbox_to_anchor=(.5,-.19),ncol=3,frameon=False)
    for sep in [2.5,5.5]:ax.axhline(sep,color='#cbd3dc',linewidth=1.5)
    fig.subplots_adjust(left=.29,right=.97,top=.89,bottom=.22)
    save(fig,out,'fig04_ganhos_empates_perdas',
         'Comparações pareadas pela questão. Cada barra soma 20; os resultados são descritivos, sem inferência causal.')


def fig05_coherence_vs_truth(df,out):
    tab=pd.crosstab(df['coerencia'],df['correcao_factual']).reindex(index=range(1,6),columns=range(1,6),fill_value=0)
    mat=tab.to_numpy()
    fig,ax=plt.subplots(figsize=(7.4,5.9))
    im=ax.imshow(mat,origin='lower',cmap='Blues',vmin=0,vmax=max(1,int(mat.max())),interpolation='nearest')
    for i in range(5):
        for j in range(5):
            n=int(mat[i,j]);ax.text(j,i,str(n) if n else '–',ha='center',va='center',
                                    fontsize=12,color='white' if n>mat.max()*.6 else '#263545',
                                    fontweight='bold' if n else 'normal')
    ax.add_patch(Rectangle((-.49,2.51),1.98,1.98,fill=False,color='#ae5c25',lw=2.6,ls='--'))
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
    ax.set_xlabel('Nota de correção factual (1–5)');ax.set_ylabel('Nota de coerência (1–5)')
    cb=fig.colorbar(im,ax=ax,pad=.03,shrink=.80);cb.set_label('Número de respostas')
    fig.subplots_adjust(left=.14,right=.87,bottom=.14,top=.96)
    save_clean(fig,out,'fig05_coerencia_vs_factualidade')


def fig06_truncation(df,out):
    counts=df.assign(truncated=df.finish_reason.eq('length')).groupby('variant')['truncated'].sum().reindex(VARIANTS)
    fig,ax=plt.subplots(figsize=(9,5.8))
    bars=ax.bar(range(4),counts/20*100,color=[COLORS[v] for v in VARIANTS],width=.6)
    for i,bar in enumerate(bars):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1.5,f'{int(counts.iloc[i])}/20 · {counts.iloc[i]*5:.0f}%',
                ha='center',va='bottom',fontsize=11,fontweight='bold')
    ax.set_ylim(0,45);ax.set_yticks([0,10,20,30,40]);ax.set_ylabel('Respostas que atingiram limite de tokens (%)')
    ax.set_xticks(range(4),[f'{v}\n{LABELS[v]}' for v in VARIANTS]);ax.grid(axis='y',alpha=.4);ax.set_axisbelow(True)
    ax.set_title('06 · Truncamento por variante (limite de 384 tokens)',pad=18)
    fig.subplots_adjust(left=.15,right=.96,top=.88,bottom=.21)
    save(fig,out,'fig06_truncamentos_384_tokens',
         'finish_reason=length é um indicador técnico de parada, não prova de resposta factualmente errada. n=20 por variante.')


def fig07_overlap_and_factual(df,ids,answers,out):
    points=[]
    base = ordered_pivot(df,'correcao_factual',ids)
    for q in ids:
        b=set(answers[(q,'P0')]['chunk_ids_top5'])
        for v in VARIANTS[1:]:
            current=set(answers[(q,v)]['chunk_ids_top5'])
            if len(b)!=5 or len(current)!=5:
                raise ValueError('Algum Top-5 não tem 5 IDs únicos: Q'+str(q))
            points.append({'questao':q,'variant':v,'overlap_top5':len(b & current),
                           'delta_factual':int(base.loc[q,v]-base.loc[q,'P0'])})
    dots=pd.DataFrame(points)
    fig,ax=plt.subplots(figsize=(10,6))
    marker={'P5':'o','P6':'s','P7':'^'}
    for v in VARIANTS[1:]:
        d=dots[dots.variant==v]
        # pequeno offset FIXO apenas para distinguir a variante (não altera o valor registrado)
        offset={'P5':-.13,'P6':0.,'P7':.13}[v]
        ax.scatter(d.overlap_top5+offset,d.delta_factual,marker=marker[v],
                   facecolors='none',edgecolors=COLORS[v],s=83,lw=1.7,alpha=.9,label=f'{v} (n=20)')
    ax.axhline(0,color='#485467',lw=1.2,ls='--')
    ax.set_xlim(-.5,5.5);ax.set_ylim(-4.5,4.5);ax.set_xticks(range(6));ax.set_yticks(range(-4,5))
    ax.set_xlabel('Quantidade de chunks compartilhados com P0 no Top-5')
    ax.set_ylabel('Δ correção factual vs P0 (pontos)')
    ax.set_title('07 · Mudança no contexto recuperado × efeito na resposta',pad=19)
    ax.grid(alpha=.28);ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.02))
    fig.subplots_adjust(left=.15,right=.96,top=.84,bottom=.20)
    save(fig,out,'fig07_overlap_top5_vs_delta_factual',
         '60 pares: 20 questões × 3 reformulações. Deslocamento horizontal de ±0,13 apenas visual; dados reais são inteiros. Associação descritiva, sem causalidade.')
    return dots


def fig08_case_studies(df,out):
    qids=[1,3,29,30]
    title={1:'Q1 · Carbono',3:'Q3 · Caquetá',29:'Q29 · Solos',30:'Q30 · Cidades'}
    pv=df.pivot(index='id_questao',columns='variant',values='correcao_factual').loc[qids,VARIANTS]
    vals=pv.to_numpy();fig,ax=plt.subplots(figsize=(8.2,5.2))
    cmap=plt.colormaps['YlGnBu']
    im=ax.imshow(vals,cmap=cmap,vmin=1,vmax=5,interpolation='nearest')
    ax.set_xticks(range(4),[f'{v}\n{LABELS[v]}' for v in VARIANTS])
    ax.set_yticks(range(4),[title[q] for q in qids])
    for i in range(4):
        for j in range(4):
            ax.text(j,i,str(int(vals[i,j])),ha='center',va='center',fontsize=15,
                    fontweight='bold',color='white' if vals[i,j]>=4 else '#203443')
    for x in np.arange(-.5,4,1):ax.axvline(x,color='white',linewidth=2)
    for y in np.arange(-.5,4,1):ax.axhline(y,color='white',linewidth=2)
    cb=fig.colorbar(im,ax=ax,ticks=[1,2,3,4,5],shrink=.83);cb.set_label('Nota de correção factual')
    ax.set_title('08 · Quatro questões sentinela: diferenças localizadas',pad=18)
    fig.subplots_adjust(left=.22,right=.91,top=.84,bottom=.19)
    save(fig,out,'fig08_casos_criticos_factualidade',
         'Casos selecionados para discussão, não amostra aleatória. Inclui falha grave (Q3/P7), piora (Q29) e melhora (Q30/P6).')


def fig09_retrieval_130(out):
    fig,ax=plt.subplots(figsize=(9.8,5.7))
    xs=[1,3,5,10]
    for v in VARIANTS:
        ys=RETRIEVAL_130[v]
        ax.plot(xs,ys,color=COLORS[v],marker='o',linewidth=2.25,markersize=6,
                label=f'{v} · {LABELS[v]}')
    # Três variantes terminam com o mesmo Hit@10; anotar o valor uma única vez
    # evita impressão de três resultados distintos por sobreposição de textos.
    ax.annotate('95,4% (P0/P5/P7)', (10, RETRIEVAL_130['P0'][-1]), xytext=(-4,11),
                textcoords='offset points', ha='right',fontsize=9,color='#36485f')
    ax.annotate('92,3% (P6)', (10, RETRIEVAL_130['P6'][-1]), xytext=(-4,-14),
                textcoords='offset points', ha='right',fontsize=9,color=COLORS['P6'])
    ax.set_xticks(xs,['Hit@1','Hit@3','Hit@5','Hit@10']);ax.set_xlim(.7,10.5)
    ax.set_ylim(70,101);ax.set_yticks([70,75,80,85,90,95,100]);ax.set_ylabel('Chapter Hit@k (%)')
    ax.set_xlabel('Profundidade do ranking k')
    ax.set_title('09 · Recuperação de capítulos — 130 questões por variante',pad=18)
    ax.legend(loc='lower right',frameon=False,ncol=2);ax.grid(alpha=.34)
    fig.subplots_adjust(left=.13,right=.96,top=.85,bottom=.19)
    save(fig,out,'fig09_retrieval_hitk_130_questoes',
         'Agregados auditados no relatório de recuperação (130 perguntas por variante); estes valores NÃO vêm das 80 respostas avaliadas. Eixo vertical começa em 70%.')


def build_figures(evaluation_path, answers_path=None, output_dir=None) -> dict:
    evaluation_path=Path(evaluation_path)
    answers_path=Path(answers_path) if answers_path else None
    output_dir=Path(output_dir) if output_dir else evaluation_path.parent/'graficos_experimento_A_v1'
    output_dir.mkdir(parents=True,exist_ok=True)
    setup_style()
    df,ids,answers=load_and_verify(evaluation_path,answers_path)
    fig01_means_with_ci(df,ids,output_dir)
    fig02_factual_distribution(df,output_dir)
    fig03_paired_heatmap(df,ids,output_dir)
    fig04_win_tie_loss(df,ids,output_dir)
    fig05_coherence_vs_truth(df,output_dir)
    fig06_truncation(df,output_dir)
    overlaps=None
    if answers:
        overlaps=fig07_overlap_and_factual(df,ids,answers,output_dir)
        overlaps.to_csv(output_dir/'overlap_top5_e_delta_factual.csv',index=False,encoding='utf-8-sig')
    fig08_case_studies(df,output_dir)
    fig09_retrieval_130(output_dir)
    summary=df.groupby('variant').agg(
        n=('id_questao','size'),media_factual=('correcao_factual','mean'),
        media_completude=('completude','mean'),media_coerencia=('coerencia','mean'),
        truncamentos=('finish_reason',lambda s:int((s=='length').sum()))).reindex(VARIANTS)
    summary.to_csv(output_dir/'resumo_graficos.csv',encoding='utf-8-sig',float_format='%.4f')
    output = {
        'status':'OK', 'input_csv':str(evaluation_path),'input_csv_sha256':hashlib.sha256(evaluation_path.read_bytes()).hexdigest(),
        'input_jsonl':str(answers_path) if answers else None,
        'n_respostas':int(len(df)), 'n_questoes':int(len(ids)),
        'n_truncamentos':int((df.finish_reason=='length').sum()),
        'n_coerencia_alta_factual_baixa':int(((df.coerencia>=4)&(df.correcao_factual<=2)).sum()),
        'variantes':VARIANTS, 'criterios':list(CRITERIA),
        'recovery_source':'ANALISE_EXPERIMENTO_A.md — Hit@k para 130 questões, dados agregados históricos',
        'caveats':'Seleção automática não aleatória, um juiz LLM, escala Likert ordinal, sem validação humana; associação não é causalidade.',
        'figures':[p.name for p in sorted(output_dir.glob('fig*.png'))]
    }
    (output_dir/'metadados_graficos.json').write_text(json.dumps(output,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nVALIDAÇÃO: OK —',len(df),'respostas e',len(ids),'questões')
    print('Saída:',output_dir)
    for name in output['figures']:print('  ',name)
    if overlaps is None: print('AVISO: sem answers.jsonl → gráfico 07 não gerado.')
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--avaliacao',required=True)
    p.add_argument('--answers',default=None)
    p.add_argument('--out',default=None)
    args=p.parse_args()
    build_figures(args.avaliacao,args.answers,args.out)


if __name__=='__main__':
    main()
