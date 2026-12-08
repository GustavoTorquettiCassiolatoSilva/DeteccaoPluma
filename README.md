# DeteccaoPluma: para onde vai a fumaça de uma chaminé?

Projeto final de Modelagem Computacional (UNIFESP, Profa. Raquel Lobosco), por Gustavo Torquetti Cassiolato Silva.

A partir de um vídeo de uma chaminé, o programa **encontra a fumaça em cada quadro**, **mede a forma e o movimento
dela**, **estima para onde ela vai no mapa** e **confere com o vento real daquele dia** (dados do ERA5 e da estação do
aeroporto). Tudo roda com **um comando** e termina num relatório com mapa.

## Assista à apresentação (5 min)

[![Vídeo de apresentação do projeto](https://img.youtube.com/vi/iOVXXDm06Ys/maxresdefault.jpg)](https://www.youtube.com/watch?v=iOVXXDm06Ys)

**[Assistir no YouTube](https://www.youtube.com/watch?v=iOVXXDm06Ys)**: as 11 etapas do projeto em ordem, com as provas
de cada uma, e como cheguei a cada escolha.

## Em resumo

- **O que entra:** um vídeo, a posição da câmera e da chaminé, para onde a câmera apontava, e a data e a hora.
- **O que sai:** o vídeo com a fumaça marcada, um mapa com a direção da fumaça e do vento, e um relatório.
- **Como acha a fumaça:** com o SAM 3, uma inteligência artificial da Meta que encontra a fumaça só pela palavra
  "smoke", ou com o SAM 2, que acompanha a fumaça pelo vídeo a partir de um ponto de partida.
- **Honesto quando não dá:** se os dados não bastam para uma resposta, o programa diz "inconclusivo" e explica o
  motivo, em vez de inventar um número.

## Resultados nos quatro vídeos testados

| Vídeo | Condição | Resultado principal |
|---|---|---|
| DEMO (sintético) | resposta conhecida | direção 176° ± 35° contra vento para 150°: **compatível**; **K = 1,96 m²/s** (verdade 2,0; ±31%) |
| Joinville | fumaça cinza em céu nublado, câmera na mão | máscara **IoU 0,806** contra referências; direção **inconclusiva** (vento ERA5 de 0,92 m/s, variável) |
| Moorburg | vapor branco em céu azul | detector YOLO (workflow) **IoU 0,935**; máscara SAM 2 IoU 0,910 (provisório); direção **106° ± 22° (ESE)**; sem data, então sem ERA5 |
| Revap (vídeo final) | flare com fumaça preta, câmera a 6,5 km, zoom forte | SAM 3 achou a pluma em **100% dos quadros**; fumaça vai para **ENE (~69°), ~5,9 m/s** pelo vento (ERA5 e METAR; igual na altura da fumaça), quase para longe da câmera. O código responde **inconclusivo** (vento na linha de visada); a inclinação vista no vídeo indica ~59° se a fumaça avançou ~1 km, dentro da incerteza |

*IoU = quanto a área de fumaça encontrada coincide com a área certa, de 0 (nada) a 1 (perfeito).*

**Quer rodar com o seu próprio vídeo?** Veja a [Instalação](#instalação) e o
[Tutorial rápido](#tutorial-rápido-rodar-com-o-seu-vídeo).

**Relatório completo**, que responde ao guia da disciplina item por item:
**[docs/RELATORIO_FINAL.pdf](docs/RELATORIO_FINAL.pdf)** (fonte em [docs/RELATORIO_FINAL.md](docs/RELATORIO_FINAL.md);
figuras, tabelas e vídeos em `docs/relatorio_final/`).

## Estrutura de pastas

```
config/               uma config YAML por vídeo (demo, exemplo = Joinville, teste_moorburg, revap_2021-07-19, meu_video = modelo)
data/                 vídeos de entrada e dados em cache para rodar sem internet (ERA5, METAR, INMET, sementes, referências, negativos)
docs/                 relatório final, metodologia (hipóteses), requisitos do guia, registro de experimentos
docs/relatorio_final/ figuras, tabelas, mapas e vídeos de saída citados no relatório
experimentos/         scripts dos testes de método (SR, detectores, Beer-Lambert, treino do YOLO, direção, ERA5 por níveis)
modelos/              pesos (só yolo_fumaca_best.pt é versionado; os outros são baixados, ver Instalação)
notebooks/            00 = comando único; 02 = pipeline; 01, 03, 04, 05 = estudos (SAM 2 em imagem, SR, treino, comparação)
results/              saídas de cada execução (não versionado)
src/pluma/            o pacote: toda a lógica (os notebooks só orquestram)
tests/                testes automáticos (pytest)
```

## Instalação

Testado com **Python 3.13** (Debian 13), só CPU. Da raiz do projeto:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # torch de CPU (evita ~2 GB de CUDA)
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

Esses comandos foram rodados num ambiente novo em 06/12/2026 (torch 2.15.0+cpu, ultralytics 8.4.216) e o `pytest`
passou inteiro nele.

**Pesos** (pasta `modelos/`; nenhum vem com o repositório, exceto o YOLO treinado aqui):

| Arquivo em `modelos/` | Para quê | De onde |
|---|---|---|
| `sam2.1_b.pt` | SAM 2 (Joinville, Moorburg) | https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt |
| `sam3.pt` | SAM 3 por texto (Revap; semente de reserva) | https://huggingface.co/facebook/sam3 — **acesso controlado**: peça acesso na página (licença SAM) e baixe `sam3.pt` com a sua conta (3,4 GB) |
| `yolo11n.pt` | base do treino do YOLO (notebook 04) | https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n.pt |
| `001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth` | super-resolução (só pluma < 64 px) | https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth |
| `RealESRGAN_x4plus.pth` | só a comparação de SR (descartado) | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth |
| `yolo_fumaca_best.pt` | YOLO treinado no projeto (versionado; não generaliza, ver Escolhas) | `results/treino/treino-20261124T042151Z` |

**Chaves** (nunca versionadas):

```bash
cp config/chaves_exemplo.py config/chaves.py   # CDS_KEY = token do Copernicus CDS (ERA5)
cp .env.exemplo .env                           # ROBOFLOW_API_KEY = chave da Roboflow (detector YOLO hospedado)
```

- Sem a chave do CDS, os exemplos usam o ERA5 já baixado em `data/era5/`.
- Sem a chave da Roboflow, Joinville usa os cliques salvos em `data/sementes/`. Moorburg precisa dela, porque a
  semente vem da detecção.

**Memória:** o SAM 3 precisa de ~7,1 GB entre RAM e swap. Para não travar a máquina, rode-o sob um limite (sem sudo):

```bash
systemd-run --user --scope -p MemoryMax=5200M -p MemorySwapMax=4G \
  env YOLO_AUTOINSTALL=false .venv/bin/python -m pluma.rodar config/revap_2021-07-19.yaml
```

Use como `MemoryMax` a RAM disponível menos 1 GB, e como `MemorySwapMax` o swap livre. Se não couber, o comando para
com "SAM 3 sem memória" em vez de travar.

## Como usar

**Um comando**, da raiz do projeto (ou o notebook `notebooks/00_projeto_completo.ipynb`):

```bash
.venv/bin/python -m pluma.rodar config/<vídeo>.yaml
```

Opções: `--saida <pasta>`, `--sem-referencias` (não propõe máscaras de referência), `--sem-janela` (não abre a janela
do topo) e `--tempo-max-celula <s>` (limite de cada célula do notebook; padrão 7200 s).

**Config do seu vídeo:** copie `config/meu_video.yaml`. O cabeçalho explica cada campo.

- **Obrigatório:** `video.arquivo`.
- **Recomendados:**
  - `camera.azimute_graus` + `azimute_referencia` (`magnetico` para bússola: a declinação sai do WMM; `verdadeiro` para
    mapa; ou `rumo_chamine`);
  - `camera.lat/lon`;
  - `metadados.data_hora_local` + `fuso` (vento ERA5);
  - `chamine.lat/lon` (escala em metros, alcance);
  - `camera.hfov_graus` ou `focal_equiv_mm`.
- **Úteis:** `chamine.topo_m`, `camera.inclinacao_graus`, as incertezas (`incerteza_posicao_m`, `sigma_*`).
- **Estimados sozinhos** (deixe `null`): trechos de câmera parada, fps de análise, topo e base da chaminé, declinação,
  super-resolução e parâmetros em pixels (escalados pela resolução).

Antes de rodar, `pluma.conferir` confere todas as entradas e mostra numa mensagem só o que falta ou é inconsistente.
O que não puder ser calculado sai como "não calculado: falta X", com o campo a preencher.

**Topo da chaminé:** o comando estima onde a fumaça sai. Se a estimativa falhar ou sair INCERTA e houver tela, abre uma
janela com o 1º quadro:
- clique onde a fumaça SAI; a roda do mouse ou a lupa dão zoom;
- os candidatos automáticos aparecem em azul;
- Enter mostra o ponto ampliado, e um 2º Enter confirma; Esc cancela.

O ponto fica em `data/sementes/<vídeo>/topo.json`, e as próximas execuções não perguntam. No notebook 00, o mesmo
acontece num widget (ipympl). Sem tela, o comando para e diz o que preencher (`chamine.topo_xy_px`).

**O que sai:**
- `results/execucao-<data>/`:
  - `relatorio.md`, que responde ao guia e traz a lista dos arquivos;
  - `mapa.html`;
  - `config_efetiva.yaml` e `decisoes.json` (tudo o que foi decidido sozinho);
  - figuras do topo e da base;
  - o notebook executado e `nbconvert.log`.
- `results/pluma-<data>/`:
  - `saida_sobreposicao.mp4` e `.gif` (caixa, máscara, ID e estado de cada quadro);
  - CSVs por quadro (detecções, atributos, fluxo óptico, movimento por trecho, vento observado × ERA5);
  - figuras.
- `results/registro.jsonl`: uma linha por execução (commit, versões, config com hash, SHA-256 do vídeo).

**Reproduzir os quatro casos:**

```bash
.venv/bin/python -m pluma.rodar config/demo.yaml                  # DEMO (sintético, ~1–2 min)
.venv/bin/python -m pluma.rodar config/exemplo.yaml               # Joinville (SAM 2 + cliques salvos)
.venv/bin/python -m pluma.rodar config/teste_moorburg.yaml        # Moorburg (precisa da ROBOFLOW_API_KEY)
systemd-run --user --scope -p MemoryMax=5200M -p MemorySwapMax=4G \
  env YOLO_AUTOINSTALL=false .venv/bin/python -m pluma.rodar config/revap_2021-07-19.yaml   # Revap (SAM 3)
```

**Testes:**

```bash
.venv/bin/pytest -q
```

Em 06/12/2026, **253 testes passam** (~3–5 min na CPU). Eles incluem o teste C da direção (26 cenas 3D com a resposta
conhecida) e uma regressão que roda o comando inteiro duas vezes: DEMO e depois uma config de campo.

## Tutorial rápido: rodar com o seu vídeo

1. **Coloque o vídeo e crie a sua config.** Abra o terminal **dentro da pasta do projeto** e rode:
   ```bash
   # Copia o SEU vídeo para a pasta data/ (é onde o programa procura os vídeos).
   # Troque "~/Downloads/SEU_VIDEO.mp4" pelo caminho e nome do seu arquivo.
   # Sem terminal: basta arrastar o vídeo para dentro da pasta data/.
   cp ~/Downloads/SEU_VIDEO.mp4 data/

   # Cria a SUA configuração copiando o modelo (o modelo original fica intacto).
   # Troque "SEU_CASO" pelo nome que quiser. Sem terminal: copie e cole o
   # config/meu_video.yaml e renomeie a cópia.
   cp config/meu_video.yaml config/SEU_CASO.yaml
   ```

2. **Preencha a config.** Abra o `config/SEU_CASO.yaml` num editor de texto (por exemplo, o VS Code) e
   preencha pelo menos estes campos:
   ```yaml
   video:
     arquivo: data/SEU_VIDEO.mp4        # o mesmo nome do vídeo que você copiou no passo 1
   metadados:
     data_hora_local: "2026-12-07 10:00:00"   # data e hora em que o vídeo foi filmado (horário local)
     fuso: America/Sao_Paulo            # fuso horário do local
   camera:
     lat: -23.2220                      # latitude de onde você estava filmando
     lon: -45.8940                      # longitude de onde você estava filmando
     azimute_graus: 68                  # para onde a câmera apontava, em graus (0 = norte, 90 = leste)
     azimute_referencia: verdadeiro     # "verdadeiro" se mediu no mapa; "magnetico" se foi pela bússola do celular
   chamine:
     lat: -23.1995                      # latitude da chaminé
     lon: -45.8347                      # longitude da chaminé
   ```
   - **Coordenadas:** no Google Maps, clique com o botão direito no ponto e clique nos números para copiá-los.
   - **Opcionais que melhoram o resultado:** `camera.hfov_graus` ou `focal_equiv_mm` (zoom da câmera),
     `chamine.topo_m` (altura da chaminé) e `vento.metar_estacao` (código do aeroporto próximo, para
     conferir o vento).
   - O que ficar em branco sai no relatório como "não calculado: falta X", sem travar o programa.

3. **Rode** (use o nome da sua config):
   ```bash
   .venv/bin/python -m pluma.rodar config/SEU_CASO.yaml
   ```
   - Se o programa não achar de onde a fumaça sai, abre uma janela: clique no topo da chaminé, confira o
     ponto ampliado e aperte Enter. O ponto fica salvo e não é pedido de novo.
   - A config modelo usa o **SAM 3** (precisa dos pesos e de ~7 GB de memória; veja Instalação). Com pouca
     memória, rode com o `systemd-run` mostrado em Instalação.

4. **Veja o resultado.** Cada execução cria pastas novas, com a data e a hora no nome:
   - `results/execucao-<data>/relatorio.md`: o relatório, com todas as respostas;
   - `results/execucao-<data>/mapa.html`: o mapa (abra no navegador);
   - `results/pluma-<data>/saida_sobreposicao.mp4`: o vídeo com a fumaça marcada.

**Vento:** o ERA5 só publica os dados uns 5 dias depois da data. Para vídeos recentes, rode de novo
depois desse prazo para ter a comparação com o vento. Para datas que ainda não estão em `data/era5/`,
é preciso a chave do Copernicus em `config/chaves.py`.

## Como funciona

```mermaid
flowchart TD
  A[Conferência da entrada] --> B[Trechos de câmera parada]
  B --> C[Detecção / segmentação]
  C --> D{Pluma < 64 px?}
  D -- sim --> SR[Super-resolução SwinIR] --> C
  D -- não --> E[Atributos por quadro]
  E --> F[Rastreio e fluxo óptico]
  F --> G[Direção 3D - Monte Carlo]
  H[Vento: ERA5, METAR, INMET] --> G
  G --> I[Mapa]
  E --> J[Beer-Lambert e difusão K]
  H --> J
  I --> K[Relatório]
  J --> K
```

- **Conferência da entrada** (`conferir.py`): formatos, lat/lon trocadas, rumo magnético × verdadeiro, fuso,
  metadados × vídeo real e tamanhos implícitos (altura da chaminé plausível).
- **Trechos de câmera parada** (`camera.py`): movimento medido no fundo fixo (SIFT + RANSAC). Só entram trechos parados,
  cada um como janela independente; os outros ficam marcados como descartados.
- **Detecção / segmentação** (`segmentation.py`, `sementes.py`, `metodos_seg.py`): SAM 2 em modo vídeo a partir de uma
  semente (detecção → cliques → SAM 3 → opacidade), ou SAM 3 por texto em cada quadro (Revap). Cada semente automática é
  validada.
- **Super-resolução condicional** (`superres.py`): SwinIR antes da detecção, só se o lado menor da pluma tiver menos de
  64 px.
- **Atributos** (`plume_metrics.py`): área, largura, altura, razão, centroide, orientação e IoU entre quadros, em pixels
  (em metros só com escala).
- **Rastreio e fluxo óptico** (`plumas.py`, `tracking.py`, `flow.py`): identidade pela chaminé de origem; Farnebäck e
  Lucas-Kanade, com o movimento da câmera descontado pelo topo da chaminé.
- **Direção 3D** (`direcao.py`): câmera pinhole e Monte Carlo de 4000 sorteios. Saem (a) imagem, (b) câmera, (c) azimute
  e (d) alcance, cada um com margem de erro ou "inconclusivo".
- **Vento** (`era5.py`, `wind.py`, `observado.py`): ERA5 a 100 m, bilinear no espaço e linear no tempo, horas vizinhas
  como incerteza; METAR (IEM) e INMET para conferir.
- **Mapa** (`mapa.py`): câmera, cone de visão, chaminé, vento, setor a favor do vento ("estimativa de modelo").
- **Beer-Lambert e K** (`opacidade.py`, `diffusion.py`, `k_opacidade.py`): opacidade τ = −ln(I/I_céu) para fumaça escura;
  K pelo modelo de advecção-difusão só quando ele se aplica.
- **Relatório** (`rodar.py`): responde ao guia, lista arquivos e o que faltou, e confere que o notebook usou a config e
  o vídeo certos.

## Escolhas e por quê

| Decisão | Alternativa descartada | Motivo | Prova |
|---|---|---|---|
| SAM 2 em vídeo com semente (Joinville, Moorburg) | YOLO + SAM 2 em cada quadro; limiar de escurecimento | o detector em cada quadro ganhou no desenvolvimento (Moorburg: 0,935 × 0,910), mas caiu no teste (Joinville: 0,142 × 0,806); o limiar pega só o núcleo escuro (0,360) | `docs/relatorio_final/comparacao_metodos_joinville.png`, `comparacao_metodos_iou.csv`; `notebooks/05_comparacao_segmentacao.ipynb`; relatório, seção 6.4 |
| SAM 3 por texto em cada quadro na Revap | SAM 2 em vídeo + YOLO | o YOLO detectou 1 vez em 10 quadros; o SAM 3 achou a pluma em 100% (confiança 0,96–0,97) | `docs/RELATORIO_FINAL.md`, seções 6.1 e 10; `config/revap_2021-07-19.yaml` |
| YOLO treinado no projeto **não** adotado como detector | usar o `yolo_fumaca_best.pt` | treinado com 40 imagens de uma cena (mais 9 recortes de nuvem): mAP50 0,645 na validação e 0,143 no teste (Joinville); 19 falsos positivos em 28 negativos | `docs/relatorio_final/yolo_resumo.txt`, `yolo_results.csv`; `experimentos/f8_treino_yolo.py` |
| SwinIR só com pluma < 64 px | SR sempre; Real-ESRGAN | pluma grande: sem ganho (+0,006 ± 0,007); pluma pequena: IoU 0,716 → 0,859. O Real-ESRGAN cria 36% mais alta frequência que o original (inventa detalhe) | `docs/relatorio_final/sr_fidelidade.csv`, `sr_pluma_pequena_x16.csv`; `experimentos/f3_superres*.py` |
| "Inconclusivo" na direção quando a evidência não basta | sempre dar um número | teste C: 26 cenas 3D, nenhuma resposta confiante e errada; na linha de visada, os dois candidatos | `docs/relatorio_final/direcao_teste_c_resumo.csv`; `tests/test_direcao_3d.py` |
| Vento do ERA5 a 100 m | nível de 10 m; supor giro com a altura | na Revap, de 925 a 850 hPa a direção fica a ≤ 1,3° da de 100 m (o vento não gira) | `docs/relatorio_final/revap_era5_niveis.csv`, `revap_era5_giro.csv`; `experimentos/era5_niveis_revap.py` |
| Topo marcado pelo usuário quando a estimativa falha | parar; ou seguir com o topo INCERTO | na Revap a estimativa automática dá "região persistente vazia"; um clique resolve e fica salvo | `src/pluma/topo_interativo.py`; `docs/relatorio_final/revap_topo_marcado.png` |
| Inclinação da câmera pelo terreno (SRTM) | hipótese 0° ± 5° | com campo de visão de 7,5°, 5° são ~1280 px: a chaminé saía com −83 m. Pelo SRTM + prédio: 1,55° ± 0,3° e chaminé com 133 m | comentários em `config/revap_2021-07-19.yaml` |
| K só com escala calibrada e modelo aplicável | calcular K sempre | sem escala, ou com vento fraco ou na linha de visada, o número não teria sentido físico (Joinville, Revap: "não se aplica") | `docs/metodologia.md` §2c; `diffusion.model_applicability` |
| Rótulos medido / dado / modelo | misturar tudo numa tabela | o guia (§8) pede separar o observado no vídeo, o vento e o modelo | relatório de cada execução; `src/pluma/rodar.py`; `mapa.py` |
| SAM 3 sob limite de memória (`systemd-run`) | carregar direto | o SAM 3 precisa de ~7,1 GB; com 3–4 GB livres e sem limite, a máquina travaria (risco achado em 24/11/2026). A regra conta RAM + swap − 1 GB | `src/pluma/sam3_reserva.py`; `metodos_seg.Sam3TextDetector` |

**Comparação lado a lado dos métodos de segmentação** (Joinville, contra as minhas anotações; detalhes na seção 6.4
do relatório):

![Comparação dos métodos em Joinville](docs/relatorio_final/comparacao_metodos_joinville.png)

Decisões menores e o histórico completo: `docs/metodologia.md`, `docs/registro_experimentos.md`, `docs/RELATORIO_NOITE.md`.

## Limitações

Resumo da seção 13 do relatório:

1. **Vídeo final** público (Revap), com autorização da professora; não há referências anotadas para ele.
2. **Referências:** as de Moorburg são propostas não revisadas, e as de Joinville vêm do SAM a partir de cliques. As
   duas favorecem métodos baseados no SAM.
3. **YOLO:** o treinado aqui não generaliza (uma cena, pseudo-rótulos); o workflow do Roboflow foi treinado fora do projeto.
4. **Direção:** uma câmera não separa "subir" de "vir na direção da câmera". Vento na linha de visada (Revap) não pode
   ser medido pelo vídeo. Plumas oblíquas têm viés para a perpendicular.
5. **ERA5:** grade de ~28 km e 1 h; não descreve o vento local. Na Revap, conferido nos níveis de pressão.
6. **Revap:**
   - posição da câmera estimada (5–8 km da tocha);
   - trecho curto (12,5 s) e muito comprimido: o fluxo óptico falhou (~0);
   - marcas d'água sobre a imagem.
7. **Tendências** no tempo exigem gravações de pelo menos 5 vezes o tempo de travessia; os vídeos reais são curtos.
8. **Joinville:** câmera na mão com zoom; rumo e posições estimados no mapa, não medidos no local.

## Créditos e licenças

**Vídeos** (em `data/`):
- **Moorburg:** Cvoelker, Wikimedia Commons (`File:Moorburg.webm`), CC BY 4.0.
- **Joinville:** NSC Total (YouTube).
- **Revap:** Diego Rhamon (YouTube).

Vídeos de terceiros, incluídos só para fins acadêmicos neste repositório privado.

**Dados:**
- **ERA5:** Copernicus Climate Change Service (C3S), sob a licença de uso dos produtos Copernicus. Contém informação
  modificada do C3S.
- **METAR:** Iowa Environmental Mesonet (Iowa State University).
- **Estação automática:** INMET (Instituto Nacional de Meteorologia).
- **Elevação do terreno:** SRTM 30 m, via OpenTopoData.
- **Fundo dos mapas:** Esri (atribuição no próprio mapa).

**Modelos e bibliotecas**, com a licença conferida na fonte oficial ou nos metadados do pacote instalado:

| Componente | Licença | Fonte conferida |
|---|---|---|
| SAM 2 (código e pesos) | Apache 2.0 | `LICENSE` em github.com/facebookresearch/sam2 |
| SAM 3 (pesos) | SAM License (Meta, 19/11/2025), acesso controlado | `LICENSE` em github.com/facebookresearch/sam3; huggingface.co/facebook/sam3 ("gated") |
| Ultralytics (YOLO, e a implementação de SAM 2/3 usada) | AGPL-3.0 | metadados do pacote `ultralytics` 8.4.216 |
| YOLO11n (pesos) e `yolo_fumaca_best.pt` (derivado dele) | AGPL-3.0 | huggingface.co/Ultralytics/YOLO11 |
| SwinIR (pesos) | Apache 2.0 | `LICENSE` em github.com/JingyunLiang/SwinIR |
| Real-ESRGAN (só na comparação) | BSD 3-Clause | `LICENSE` em github.com/xinntao/Real-ESRGAN |
| spandrel (carrega SwinIR e Real-ESRGAN) | MIT | metadados do pacote |
| folium (mapa) | MIT | metadados do pacote |

**Sem arquivo LICENSE:** o repositório é privado e contém material de terceiros (vídeos e pesos sob licenças próprias).
O código do projeto não é distribuído sob licença aberta.
