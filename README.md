# Pluma de chaminé em vídeo: YOLO + SAM 2, vento ERA5 e equação de difusão

Projeto final de Modelagem Computacional (UNIFESP, Profa. Raquel Lobosco). Detecta e segmenta a pluma de uma chaminé de caldeira em vídeo, mede como ela muda no tempo, compara a direção observada com o vento do Copernicus ERA5 e, **quando há escala calibrada**, estima uma difusividade turbulenta efetiva pelo modelo de advecção-difusão.

> **Escopo:** chaminés de caldeira (poluente/vapor). Sem chama, sem refinaria, sem incêndio.

## Como rodar com o MEU vídeo (5 passos)

1. Copie o vídeo para `data/` (ex.: `data/meu_video.mp4`). `data/` não é versionado.
2. Abra `config/meu_video.yaml` e preencha o **mínimo**: `video.arquivo`, `camera.lat`/`camera.lon` e `camera.azimute_graus` (+ `azimute_referencia`: `magnetico` para bússola, `verdadeiro` para mapa). **Recomendado:** `metadados.data_hora_local` + `fuso` (vento ERA5), `chamine.lat`/`lon` (escala em metros e direção em graus) e `chamine.topo_m` (altura da chaminé). O cabeçalho do arquivo explica cada campo.
3. Confira as chaves: `ROBOFLOW_API_KEY` no `.env` (detector) e a chave do CDS em `config/chaves.py` (ERA5).
4. Rode **um** comando, da raiz: `.venv/bin/python -m pluma.rodar config/meu_video.yaml`, ou o notebook `notebooks/00_projeto_completo.ipynb`. Ele mede os trechos de câmera parada, estima o topo da chaminé, decide a super-resolução, roda o pipeline (SAM 2 em vídeo + semente automática), gera o vídeo com sobreposição, o mapa e `results/execucao-<data>/relatorio.md`. O que faltar sai "não calculado: falta X".
5. **Valide (guia §3.1):** confira `topo_estimado.png` (se a estimativa falhar ou sair INCERTA, o comando abre uma janela para você clicar onde a fumaça sai; o ponto fica em `data/sementes/<vídeo>/topo.json`); revise as referências PROPOSTAS (`folha_revisao.png`; corrija com `pluma.anotacao.abrir`) e recalcule o IoU com o comando indicado no relatório (`python -m pluma.referencias ...`).

Trocar de método é uma linha da config (`segmentacao.modo`, `deteccao.detector`, `segmentacao.sementes`, `superres.modo`); ver `docs/metodologia.md`, "Escolha do pipeline".

## Perguntas e onde são respondidas

| Pergunta do guia | Onde |
|---|---|
| 1. O detector funciona em condições diferentes? Confunde com nuvem/vapor? | `notebooks/05` (detectores em Moorburg × Joinville + negativos), `docs/RELATORIO_NOITE.md` |
| 2. A segmentação é consistente? | `notebooks/02` (IoU contra referências; IoU entre quadros), `python -m pluma.referencias` |
| 3. Como área, orientação e centroide variam entre quadros? | `notebooks/02`, parte A |
| 4. A direção observada é compatível com o vento? | `notebooks/02`, partes B/B2 (lado por trecho, ERA5, estações, azimute em graus) |
| 5. A super-resolução ajuda sem criar erro? | `notebooks/03` + `experimentos/f3_superres*.py` (SwinIR × Real-ESRGAN × bicúbico) |

## Pipeline

```mermaid
flowchart LR
  V[vídeo + metadados] --> Y[YOLO: caixa]
  Y --> S[SAM 2: máscara a revisar]
  S --> A[A. atributos aparentes e rastreio, em px]
  E[ERA5 u,v,T + azimute da câmera] --> B[B. vento e compatibilidade de direção]
  A --> C[C. física: área, L, K - só com escala]
  B --> C
  S -. SR .-> R[03: com e sem super-resolução]
```

## Estrutura

```
notebooks/
  01_segmentacao_sam2_imagem.ipynb   estudo de prompts do SAM 2 em uma imagem (base do relatório)
  00_projeto_completo.ipynb          UM COMANDO: roda o projeto inteiro para a config (= python -m pluma.rodar)
  02_pipeline_video_pluma.ipynb      pipeline: vídeo -> sementes/SAM 2 -> atributos -> movimento -> vento -> direção -> modelo
  03_super_resolucao.ipynb           SR com vs sem (SwinIR; gancho para o código da professora), vórtices, rastreabilidade
  04_treino_yolo.ipynb               treino do detector (local feito na CPU: experimentos/f8_treino_yolo.py), teste independente
  05_comparacao_segmentacao.ipynb    comparação de segmentação e de detectores (referências, negativos)
experimentos/                        scripts dos testes da noite (SR, detectores, Beer-Lambert, treino, K, direção)
  (00) notebook do Copernicus da professora: coloque aqui; ele gera o netCDF lido pelo 02
src/pluma/                           pacote (vento, geometria, segmentação, métricas, difusão, fluxo, SR, registro)
config/                              entradas de cada análise (demo.yaml, meu_video.yaml)
tests/                               testes automatizados (pytest)
docs/                                metodologia, checklist de campo, registro de experimentos
```

## Como usar

**Configuração:** cada análise é um arquivo `config/*.yaml` com todas as entradas (vídeo, data/hora e fuso, câmera, chaminé, vento, detector, segmentação). `config/demo.yaml` (padrão) roda o **modo DEMO** com vídeo sintético; `config/meu_video.yaml` é o modelo comentado para os seus dados. Se a config apontar para um vídeo que não existe, o notebook para com erro (não cai em DEMO sozinho). Caminhos relativos partem da raiz do projeto, rode o notebook de onde for.

**Colab (sem editar código):** envie `pluma-chamine.zip` para `/content` pelo painel de arquivos **ou** informe a URL do repositório no campo `REPO_URL` da 1ª célula (ou no Secret `PLUMA_REPO_URL`). A config é escolhida no campo `CONFIG` (ou na variável `PLUMA_CONFIG`).

**Local:**
```bash
pip install -e ".[ml,era5,dev]"
pytest
PLUMA_CONFIG=config/demo.yaml jupyter nbconvert --to notebook --execute notebooks/02_pipeline_video_pluma.ipynb
```

**Chaves:** `ROBOFLOW_API_KEY` vai nos *Secrets* do Colab ou em variável de ambiente. Nunca no código nem no repositório (`.gitignore` já ignora `.env`, `config/chaves.py`, vídeos, `.nc` e pesos).

## Dados de campo

Veja `docs/checklist_campo.md`. O mínimo: vídeo de tripé, horário local com fuso, azimute da câmera e da pluma na bússola, declinação magnética, uma referência de escala (altura da chaminé) e o vento (ERA5 ou anemômetro).

## O que foi validado (e o que não foi)

- **Testes automatizados** (`pytest`): conversões de vento e geometria, UR, elevação de Briggs, ERA5, divisão por grupo, rastreio, registro, e o pipeline completo em **vídeo sintético com verdade conhecida** (K = 2 m²/s).
- No sintético, o ajuste do perfil recupera K com erro ≤ 4% (com e sem turbulência); os estimadores por pico e por área ficam ~5-15% acima quando a cauda tênue é cortada pelo detector. Isso valida o **código**, não o modelo físico em plumas reais.
- **Não validado aqui:** YOLO/SAM 2 em fumaça real em vídeo, treino do YOLO, código de SR da professora e dados de campo.
- **Gravação mínima para afirmar tendência da área:** ≥ 5·L/U (ex.: ~3 min para L≈120 m e U≈3 m/s). Em simulação, 60 s deu falso positivo em 5 de 6 casos; 300 s, em 0 de 6.

## Resultados (preencher com o vídeo de campo)

| Medida | Valor | Incerteza |
|---|---|---|
| Detecção (recall / FP em negativos) | | |
| IoU da máscara vs manual | | |
| Variação da área (%/min) | | |
| Compatibilidade de direção | | |
| K efetivo (m²/s) | | |

Resultado do notebook 01 (uma imagem, referência manual): IoU 0,83-0,85 para as variantes do SAM 2.

## Referências

Veja `docs/metodologia.md` (conferir a formatação conforme a norma exigida).

## Autores

[nomes] · Licença: [definir]
