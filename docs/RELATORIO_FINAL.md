# Projeto de detecção e análise de pluma — Relatório final

**Modelagem Computacional — Profa. Raquel Lobosco (UNIFESP)**\
Aluno: **Gustavo Torquetti Cassiolato Silva** · Data: 06/12/2026 · Código: [github.com/GustavoTorquettiCassiolatoSilva/DeteccaoPluma](https://github.com/GustavoTorquettiCassiolatoSilva/DeteccaoPluma) (repositório privado; commit `a014b25`)

Este relatório responde, item por item, ao guia *Projeto de detecção e análise de pluma* (§1 a §10 e as perguntas 1 a 5).
Cada resposta aponta para a prova: figura, GIF, tabela ou arquivo do projeto. As figuras e tabelas citadas estão em
`docs/relatorio_final/`; o resto está no código (`src/pluma/`), nos notebooks (`notebooks/`) e nos documentos
(`docs/metodologia.md`, `docs/RELATORIO_NOITE.md`, `docs/requisitos_guia.md`).

Rótulos usados em todo o texto, como pede o §8: **medido** (sai do vídeo), **dado** (ERA5, estação ou configuração) e
**modelo** (depende de hipóteses).

---

## Resumo

- **Fluxo completo com um comando:** `python -m pluma.rodar config/<vídeo>.yaml`. Ele confere as entradas, acha os
  trechos de câmera parada, detecta e segmenta a pluma, mede atributos e movimento, baixa o vento do ERA5, estima a
  direção da fumaça, gera o vídeo com a sobreposição, o mapa e um relatório que responde ao guia.
- **Quatro vídeos:**
  - **DEMO**, sintético, com a resposta conhecida;
  - **Joinville**, fumaça cinza contra céu nublado, câmera na mão;
  - **Moorburg**, vapor branco contra céu azul com nuvens;
  - **Revap**, flare com fumaça preta, câmera fixa a 6,5 km com zoom forte.
- **Detecção:**
  - o detector YOLO funciona com bom contraste (Moorburg, IoU 0,935) e falha com fumaça cinza contra céu cinza
    (Joinville, ≤ 0,33);
  - o SAM 2 em modo vídeo, a partir de uma semente, chega a IoU 0,806 em Joinville;
  - o SAM 3 por texto ("smoke") achou a pluma da Revap em 100% dos quadros.
- **Super-resolução:** o SwinIR só ajuda quando a pluma tem poucos pixels; o Real-ESRGAN inventa detalhe e foi descartado.
- **Direção × vento (pergunta 4):**
  - DEMO: compatível;
  - Joinville: inconclusiva (vento < 1 m/s e variável);
  - Moorburg: sem data, então sem ERA5;
  - Revap: o vento (ERA5 e aeroporto, concordando; o ERA5 também na altura real da fumaça) leva a fumaça para ENE
    (~69°), quase exatamente para longe da câmera. No vídeo ela parece ir bem para a esquerda porque o avanço para
    longe não aparece na imagem; com ~1 km à frente, a inclinação vista equivale a só ~8° (seção 9.4).
  - O método foi validado em 26 cenas 3D com a resposta conhecida, sem nenhuma resposta confiante e errada.

---

## 1. Objetivo, escopo e definição de pluma (§1)

| Exigência do §1 | Como o projeto atende | Prova |
|---|---|---|
| Detectar a região da pluma | YOLO (workflow Roboflow), 2 modelos públicos do Roboflow Universe, SAM 3 por texto, detector de fundo (DEMO) | seção 10 deste relatório; `src/pluma/segmentation.py`, `metodos_seg.py` |
| Segmentar e estimar atributos | SAM 2 (vídeo e imagem) e SAM 3; área, largura, altura, razão, centroide, orientação, fração da imagem | `src/pluma/plume_metrics.py` (`apparent_attributes`); `atributos_aparentes.csv` de cada execução |
| Acompanhar no tempo | rastreio entre quadros (IoU + centroide, algoritmo húngaro), fluxo óptico | `src/pluma/tracking.py`, `plumas.py`, `flow.py` |
| Associar a coordenadas, horários e meteorologia | config por vídeo (câmera, chaminé, data/hora, fuso), ERA5, METAR, INMET | `config/*.yaml`, `src/pluma/era5.py`, `wind.py`, `observado.py` |
| Comparar com o vento | lado esperado na imagem e azimute da fumaça × vento | `src/pluma/direcao.py`; seção 9 deste relatório |
| Avaliar limites em cenários diferentes | 4 vídeos de condições opostas + 34 recortes negativos | seções 2 e 10 |

**O que é considerado pluma** (`docs/metodologia.md` §0): a região de fumaça ou vapor **visível e contínua a partir da
saída de uma fonte conhecida** (chaminé, torre ou tocha), enquanto se distingue do fundo.
- **Entra:** fumaça escura e vapor branco; o núcleo denso e a parte difusa ainda distinguível do céu; pluma deitada pelo
  vento ou subindo na vertical; pluma parcialmente encoberta.
- **Não entra:** nuvens, neblina, céu, reflexos, sombras, vapor de outra fonte e pedaços soltos separados do corpo da
  pluma (registrados como "fragmento").
- **Variações visuais incluídas:** céu nublado e ensolarado, distâncias de 63 m a 6,5 km, contraste baixo (cinza sobre
  cinza), fundo com nuvens cúmulos.
- **Na Revap**, a fumaça começa acima do fogo da tocha: o ponto de origem marcado é o topo da chama, não a ponta da haste.

---

## 2. Dados e metadados (§3)

### 2.1 Vídeos

| | DEMO | Joinville | Moorburg | Revap |
|---|---|---|---|---|
| Fonte | gerado pelo projeto (`pluma.synthetic`) | NSC Total, YouTube (YtEJyJgVzCc), autor não identificado | Wikimedia Commons, `File:Moorburg.webm`, Cvoelker, CC BY 4.0 | YouTube, Diego Rhamon (86pHcrmJo7w), trecho de 12,5 s |
| Local | — | URE Joinville Ambiental, Joinville-SC | Kraftwerk Moorburg, Hamburgo, Alemanha | Refinaria Henrique Lage (Revap), São José dos Campos-SP |
| Data e hora local | — (vento manual) | 24/11/2025 ~08:00 (America/Sao_Paulo) | **desconhecida** (enviado em 22/12/2017) | 19/07/2021 15:08–15:45 (texto na própria imagem) |
| UTC | — | 11:00 ± 1 h | — | 18:08, incerteza de 2220 s |
| Câmera (lat, lon) | — | −26,2439; −48,8972 (±25 m) | 53,49243; 9,946017 (±50 m) | −23,222; −45,894 (±1500 m ao longo da visada) |
| Rumo da câmera | — | rumo câmera→chaminé (~28°) | 150,7° ± 8° (ressecção por uma torre do OpenStreetMap) | 68° ± 4° verdadeiro (razões de distância entre 3 marcos) |
| Fonte (lat, lon) | — | −26,2434; −48,8969 (±20 m; a 63 m) | não medida (faixa 230–1000 m) | Flare #1: −23,19953; −45,83467 (a 6558 m) |
| Câmera e resolução | 640×360, 2 fps, 300 s | celular, 480×848 vertical, 30 fps, 14,1 s | 1920×1080, 29,92 fps, 91,6 s | Panasonic HDC-SD5 ou Nikon D800, 1920×1080, 59,94 fps, 12,5 s |
| Condições | pluma sintética, vento de 3 m/s | céu nublado, chuva fraca, câmera na mão com zoom e panorâmica | céu azul com cúmulos, câmera quase parada | céu cinza enevoado, câmera fixa, zoom forte (campo de visão ≈ 7,5°) |

Tudo isso fica na seção `metadados` de cada config (`config/exemplo.yaml`, `config/teste_moorburg.yaml`,
`config/revap_2021-07-19.yaml`) e é repetido na seção 1 do relatório de cada execução.

- **Horários:** guardados em UTC, com o fuso original mantido (`wind.local_to_utc`).
- **Incerteza da localização:** cada posição tem `incerteza_posicao_m`, que entra no Monte Carlo da direção.
- **Moorburg:** a data não foi descoberta, e não foi inferida pelo vento, porque isso tornaria a comparação com o ERA5
  circular.
- **Revap:** a posição de quem filmou foi estimada por geometria, com as coordenadas das tochas e da unidade de coque
  (documento `Geolocalização_da_gravação_do_flare_da_Revap_19_07_2021.docx`).

### 2.2 Exemplos de estruturas parecidas que não são pluma (§3.1)

34 recortes sem pluma em `data/negativos/`: 13 de nuvem, 10 de céu e 11 de estruturas (18 de Moorburg e 16 de Joinville).
Eles medem os falsos positivos dos detectores (seção 10).

### 2.3 Validação com o vídeo final (§3.1)

**Atendido.** A professora autorizou usar um vídeo da internet no lugar de um gravado pelo aluno. O vídeo final é o
da Revap, com origem, data, hora e local documentados (seção 2.1).
- O comando gera, para qualquer vídeo, máscaras de referência **propostas** com uma folha de revisão e um comando de
  recálculo do IoU (`python -m pluma.referencias`).
- A validação com referências anotadas existe para Joinville (5 quadros anotados por mim, figura na seção 6.3).
- Para a Revap não há referências anotadas; a máscara foi conferida visualmente no vídeo de saída.

---

## 3. Divisão dos dados (§4)

- **Treino do YOLO** (`docs/relatorio_final/yolo_split.json`): a divisão foi gravada **antes** do treino, por blocos de
  tempo e por local.
  - treino: Moorburg 0–40 s (40 imagens) mais 9 recortes de nuvem do mesmo período;
  - validação: Moorburg 50–91 s (41 imagens); o intervalo de 40–50 s ficou de fora;
  - teste: Joinville (30 imagens), outro local, outra data, outro céu.
  - A menor distância entre uma imagem de treino e qualquer outra é 11 s, conferida automaticamente
    (`dataset_yolo.conferir_vazamento`).
- **Escolha dos métodos:**
  - Moorburg foi usado como desenvolvimento e Joinville como teste.
  - **Ressalva:** o pipeline SAM 2 em vídeo já tinha sido escolhido em 23/11 olhando para Joinville, então Joinville
    não é totalmente independente para ele.

---

## 4. Pré-processamento e super-resolução (§5) — pergunta 5

**Transformações registradas** em `results/registro.jsonl`, campo `transformacoes`: amostragem de quadros, BGR→RGB,
JPEG enviado ao Roboflow e ampliação. Os vídeos originais em `data/` nunca são alterados; cópias derivadas ficam em `results/`.

**Protocolo da super-resolução (SR):**
1. O quadro original de Moorburg (1920×1080) é degradado: desfoque, redução ×4 e compressão H.264.
2. Ele é ampliado de volta com cada método.
3. O resultado é comparado com o original, que é a "resposta certa".

Original e ampliada ficam ligadas: recortes com `.json` contendo quadro, região, fator e pesos
(`results/superres-*/recortes/`). Os pesos vêm dos repositórios oficiais e foram conferidos por SHA-256.

**Fidelidade** (`docs/relatorio_final/sr_fidelidade.csv`; 4 quadros, recorte da pluma):

| Método | PSNR | SSIM | Alta frequência / original |
|---|---|---|---|
| bicúbico | 30,76 dB | 0,923 | 0,05 |
| **SwinIR ×4** | **31,86 dB** | **0,927** | 0,69 |
| Real-ESRGAN ×4 | 30,35 dB | 0,923 | **1,36** (inventa detalhe) |

**Segmentação com e sem SR nas mesmas imagens** (YOLO + SAM 2; IoU contra a referência em alta resolução;
`sr_pluma_pequena_x16.csv`):

| Entrada | pluma grande (redução ×4) | pluma pequena (redução ×16, 23–35 px) |
|---|---|---|
| original | 0,940 | — |
| baixa resolução | 0,936 | 0,677 (detectou 5 de 6) |
| bicúbico | 0,936 | 0,716 (1 quadro com IoU 0) |
| **SwinIR** | 0,942 | **0,859** (mín. 0,80) |
| Real-ESRGAN | 0,945 | — |

**Resposta à pergunta 5:**
- **Com pluma grande, a SR não muda nada.** A diferença entre SwinIR e bicúbico é +0,006 ± 0,007, dentro do ruído.
- **Com pluma pequena, o SwinIR evitou falhas**, mas a evidência é fraca: +0,14 ± 0,36 em 6 quadros, ganho vindo
  sobretudo de um quadro.
- **O Real-ESRGAN cria detalhe artificial**: 36% mais alta frequência que o original. Foi descartado para medição.
- **Teste independente (Joinville):** resultado misto, em poucos quadros, e sem evidência de ganho consistente (a
  pluma já é grande):
  - o YOLO do workflow foi de 0,142 (5 quadros) para 0,240 (3 quadros);
  - o modelo público caiu de 0,326 para 0,212;
  - com o SAM 3, o SwinIR piorou (0,791 → 0,729; no quadro 420, 0,766 contra 0,947).
- **Bordas e detalhes artificiais** foram inspecionados de três formas:
  - pela razão de alta frequência;
  - por mapas de diferença;
  - pela conservação da opacidade total (seção 11): o SwinIR conserva Σ τ (0,996–1,002), ou seja, não inventa fumaça.

**Regra adotada:** `superres.modo: auto` aplica o SwinIR **antes da detecção** só quando o lado menor da pluma tem
menos de 64 px. Esse limiar fica entre os casos testados (ajudou com 23–35 px; não mudou com ≥ 110 px); a fronteira
exata não foi medida. Nos quatro vídeos a pluma é grande, então a SR não foi aplicada.

![Notebook 03 no DEMO: segmentação com e sem SR](relatorio_final/sr_segmentacao.png)
*Notebook 03, no vídeo sintético: IoU, precisão e revocação em alta resolução, baixa, baixa + bicúbico e baixa + SR.*

---

## 5. Treinamento do detector YOLO (§6)

**Implementação no código:** `experimentos/f8_treino_yolo.py`, `src/pluma/dataset_yolo.py` e `notebooks/04_treino_yolo.ipynb`.

| Item exigido no §6 | Valor registrado |
|---|---|
| Modelo e versão | `yolo11n.pt` (Hugging Face Ultralytics/YOLO11, SHA-256 `0ebbc80d…` conferido), ultralytics 8.4.216 |
| Versão do código | commit do git gravado em `results/registro.jsonl` (execução `treino-20261124T042151Z`) |
| Resolução de entrada | 640 px |
| Épocas | 15 (batch 8, CPU) |
| Semente | 0, modo determinístico |
| Aumentos de dados | hsv_h 0,01; hsv_s 0,3; hsv_v 0,3; translate 0,1; scale 0,2; fliplr 0,5. **Sem** inversão vertical, mosaico ou mixup, porque criariam cenas impossíveis (fumaça descendo, céu embaixo) |
| Rótulos | **pseudo-rótulos**: caixas tiradas das máscaras do pipeline em Moorburg (`dataset_indice.csv`) |
| Pesos | `results/treino/treino-20261124T042151Z/yolo/weights/best.pt`, com SHA-256 no registro |

Arquivos de prova: `yolo_args.yaml` (parâmetros completos), `yolo_results.csv` (métricas por época),
`yolo_split.json` (divisão) e `yolo_resumo.txt`.

**Resultado:**

| Conjunto | mAP50 | mAP50-95 | Precisão | Revocação |
|---|---|---|---|---|
| Validação (Moorburg 50–91 s) | 0,645 | 0,374 | 0,59 | 0,75 |
| **Teste (Joinville, outro local)** | **0,143** | 0,044 | 0,15 | 0,67 |

- Falsos positivos nos negativos fora do treino: 19 de 28.
- **Conclusão:** o YOLO treinado com 40 imagens de uma única cena (mais 9 recortes de nuvem) **não generaliza** para outro local, céu e tipo de
  fumaça. Por isso não foi adotado como detector. Um detector útil precisa de vários vídeos com rótulos revisados.
- O detector usado na comparação (seção 10) é um workflow YOLO hospedado no Roboflow, treinado **fora** deste projeto e sem
  registro de treino aqui.

**Imagens com anotações e predições** (exigência do §6):

![YOLO: pseudo-rótulos × predições](relatorio_final/yolo_anotacoes_x_predicoes.png)
*Verde: rótulo; vermelho: predição. Em cima, teste em Joinville: caixas grandes no céu e no chão (falha). Embaixo,
validação em Moorburg: acerta o vapor e confunde as estruturas da usina.*

---

## 6. Segmentação e caracterização visual (§7) — pergunta 2

### 6.1 Como a máscara é feita

- **Padrão (Joinville, Moorburg):** SAM 2 em **modo vídeo**.
  - Uma **semente** (máscara num quadro) é propagada para frente e para trás em cada trecho de câmera parada.
  - A semente vem, nesta ordem: da caixa do detector, de cliques do usuário, do SAM 3 por texto e da opacidade.
  - A caixa do YOLO é usada como região candidata para o SAM, como sugere o §7 (`segment_in_box`).
- **Revap:** SAM 3 com o texto "smoke" em cada quadro, sem SAM 2, porque o YOLO quase não detecta nada nesse vídeo
  (1 detecção em 10 quadros).
- **Validação automática de cada semente:**
  - precisa estar ligada ao topo da chaminé;
  - não pode cobrir mais de 35% do quadro (isso seria céu);
  - precisa cobrir 30% de um disco logo acima do topo.
- **As máscaras são tratadas como propostas a revisar.** Cada execução gera uma grade com os piores quadros
  (`revisao_qualidade.png`) e o vídeo com a sobreposição.

### 6.2 Atributos extraídos (§7)

`atributos_aparentes.csv` (uma linha por quadro e por pluma): área em pixels e fração da imagem, largura, altura, razão
largura/altura, centroide (u, v), orientação principal (PCA), deslocamento do centroide e IoU com o quadro anterior.
- **Em metros**, só quando há escala (distância e campo de visão, ou altura da chaminé). Sem calibração, o resultado
  fica em pixels, como manda o §7.

### 6.3 Pergunta 2 — a segmentação representa a forma visível de modo consistente?

**Referências anotadas por mim em Joinville** (5 quadros: cliques de fumaça em verde, de céu em vermelho; o SAM 2
desenha a máscara a partir deles):

![Referências manuais de Joinville](relatorio_final/joinville_referencias_usuario.png)

| Vídeo | Comparação | Resultado |
|---|---|---|
| Joinville | SAM 2 vídeo × referências do aluno, quadros 48, 96 e 420 (não usados como semente) | **IoU 0,806** (precisão 0,95; revocação 0,84) |
| Joinville | mesma coisa, sem nenhum clique (semente automática pela opacidade) | IoU 0,516; com SAM 3 como semente, 0,79 |
| Moorburg | SAM 2 vídeo × 12 referências **propostas e não revisadas** | IoU 0,910 (mín. 0,812). **Provisório** |
| Moorburg | consistência entre quadros vizinhos | IoU com o anterior: mediana 0,93 |
| DEMO de duas plumas | máscara de cada pluma × a sua pluma verdadeira | IoU 0,74–0,95 (0,00 com a outra pluma: as identidades não se trocam) |

**Resposta:**
- **Sim, com bom contraste, ou quando a semente é boa.** A forma se mantém de quadro a quadro, e não houve nenhum quadro
  catastrófico nas folhas de piores quadros.
- **A qualidade cai em contornos difusos de baixo contraste.** No 1º trecho de Joinville (sem zoom) fica em ~0,77; no
  trecho com zoom, em ~0,95.
- **Viés a declarar:** as referências também são desenhadas pelo SAM a partir de cliques, o que favorece métodos
  baseados no SAM.

**Vídeos com a pluma detectada:**

DEMO (sintético):
![DEMO](relatorio_final/demo_saida.gif)

Joinville (SAM 2 em vídeo com as sementes dos meus cliques):
![Joinville](relatorio_final/joinville_saida.gif)

Moorburg (semente pela detecção do YOLO, propagada pelo SAM 2):
![Moorburg](relatorio_final/moorburg_saida.gif)

Revap (SAM 3 quadro a quadro; o "+" marca o topo do fogo, onde a fumaça começa):
![Revap](relatorio_final/revap_saida.gif)

### 6.4 Como o método de segmentação foi escolhido

**Candidatos comparados:**
- **YOLO + SAM 2 em cada quadro:** o detector acha a caixa em cada quadro, e o SAM 2 desenha a máscara dentro dela.
- **SAM 2 em vídeo:** uma semente (máscara num quadro) é propagada pelo vídeo; o detector só é usado para a semente.
- **Limiar de escurecimento**, sem IA: os pixels mais escuros que o céu ao redor.
- **SAM 3 por texto** ("smoke"), testado depois (seção 10).

**Comparação lado a lado em Joinville** (notebook `05_comparacao_segmentacao.ipynb`), contra as minhas 5 anotações:

![Comparação dos métodos em Joinville](relatorio_final/comparacao_metodos_joinville.png)

| Método | IoU nos quadros 48, 96 e 420 | IoU nos 5 quadros | O que a figura mostra |
|---|---|---|---|
| **SAM 2 em vídeo** (semente nos quadros 0 e 378) | **0,806** (0,69–0,96) | — (2 quadros são semente) | segue a forma da pluma nos dois trechos |
| Limiar de escurecimento | 0,360 | 0,395 | no 1º trecho pega só o núcleo escuro (0,07–0,18); no trecho com zoom vai bem (0,81–0,82) |
| YOLO + SAM 2 em cada quadro | 0,237 | 0,142 | não detecta em 3 dos 5 quadros; quando detecta, a máscara invade o céu (quadros 48 e 420) |

Os quadros 48, 96 e 420 são a comparação justa: nenhum método os usou como semente. Prova:
`docs/relatorio_final/comparacao_metodos_iou.csv`.

**Critério de escolha, declarado antes do resultado final** (`docs/metodologia.md`, "Escolha do pipeline"):
1. sem artefato relevante (o Real-ESRGAN caiu aqui);
2. maior IoU médio no desenvolvimento (Moorburg), com intervalo de confiança por bootstrap;
3. desempate por falsos positivos e tempo de CPU;
4. confirmação no teste (Joinville).

**Resultado:**
- **Desenvolvimento (Moorburg, vapor branco em céu azul):** YOLO + SAM 2 em cada quadro ganhou por pouco. Teve 0,935
  contra 0,910 do SAM 2 em vídeo; a diferença foi de −0,025 (IC95 de −0,047 a −0,008).
- **Teste (Joinville, fumaça cinza em céu cinza):** o mesmo método caiu para 0,142, porque o detector falha. O SAM 2 em
  vídeo ficou com 0,806.
- **Escolhido: SAM 2 em vídeo.** O vencedor do desenvolvimento não se confirmou no teste. O SAM 2 em vídeo depende do
  detector só para a semente; se a detecção falha, a semente vem dos cliques, do SAM 3 ou da opacidade.
- **Ressalva:** o SAM 2 em vídeo já tinha sido escolhido em 23/11 olhando para Joinville. Por isso os 0,806 não são uma
  estimativa totalmente independente.

**Depois, no vídeo final (Revap):** o YOLO detectou a pluma em só 1 de 10 quadros, e o SAM 3 por texto achou a pluma em
todos (seção 10). Na Revap, a máscara passou a ser feita pelo SAM 3 em cada quadro, sem SAM 2. É mais simples e não
depende do detector. Nos testes, o SAM 3 também foi bem em Joinville (0,791 nos quadros 48, 96 e 420).

---

## 7. Análise temporal e deslocamento aparente (§8) — pergunta 3

- **Associação entre quadros:** distância entre centroides mais sobreposição das máscaras (custo 1 − IoU + distância),
  com algoritmo húngaro e sem atravessar lacunas maiores que `max_gap_s` (`src/pluma/plumas.py`, `tracking.py`).
- **Períodos sem detecção** são registrados (`tracking.detection_gaps`) e aparecem no vídeo de saída como "sem máscara"
  ou "descartado". Nada é interpolado.
- **Trechos de câmera em movimento** são descartados. Cada trecho parado é uma janela independente: entre dois trechos
  só se comparam dois momentos, nunca uma reta (`src/pluma/janelas.py`).
  ![Trechos de câmera parada em Joinville](relatorio_final/joinville_trechos_camera.png)
- **Δc = c(t+1) − c(t)** em pixels: colunas `dcx_px`, `dcy_px` e `desloc_px` do `atributos_aparentes.csv`.
- **Velocidade em m/s** só com o intervalo de tempo e a escala calibrada.
  - O movimento da fumaça é medido por **fluxo óptico**, com dois estimadores (Farnebäck e Lucas-Kanade).
  - O movimento da câmera é descontado usando o topo da chaminé, um ponto fixo.
  - Validação no DEMO contra a verdade: Farnebäck −9,2% e Lucas-Kanade −6,9% (`docs/registro_experimentos.md`).

**Pergunta 3 — como variam área, orientação e centroide?**

| Vídeo | Resultado (medido) | Prova |
|---|---|---|
| DEMO | lateral +6,3 ± 0,1 px/s (verdade: 6,93 px/s, ou 2,6 m/s); área diminuindo, como na verdade sintética (o comprimento cai 25%) | `demo_movimento.png` |
| Joinville | subida de 6,5 ± 0,5 px/s (trecho 0) e 2,6 ± 0,4 px/s (trecho 1); lateral +1,7 ± 0,6 e −0,5 ± 0,4 px/s. Os trechos discordam entre si (p < 0,05), então a combinação é só indicativa. Tendência da área: amostra insuficiente (trecho 0) e inconclusiva (trecho 1, 2 s gravados contra 331 s necessários) | `joinville_atributos.png`, `joinville_movimento.png` |
| Moorburg | lateral −11,2 ± 0,5 px/s (esquerda) e vertical −7,7 ± 0,3 px/s; os dois estimadores concordam. Tendência da área: amostra insuficiente | `moorburg_atributos.png` |
| Revap | atributos estáveis (máscara em 100% dos quadros), mas o fluxo óptico mediu ~0 (lateral 0,06 ± 0,02 px/s; subida 0,04 ± 0,02 px/s). É incompatível com a fumaça visivelmente se movendo: provável efeito da compressão forte da cópia (2 MB para 12,5 s em 1080p) e da distância de 6,5 km | `revap_atributos.png` |

**Regra para afirmar tendência:** a gravação precisa durar pelo menos 5 vezes o tempo que a fumaça leva para atravessar
a pluma. Os vídeos reais são curtos demais, e o código diz "inconclusivo" em vez de inventar uma tendência. Antes dessa
regra, Joinville dava "aumentando +336%/min", um artefato.

**Separação exigida no §8:** o relatório de cada execução tem três seções separadas:
- **(i)** deslocamento aparente medido (seção 3);
- **(ii)** vento do ERA5 e das estações (seção 4);
- **(iii)** modelo físico (seção 6), com as hipóteses.

A área "afetada" no mapa é rotulada **"estimativa de modelo"**.

---

## 8. Integração com o ERA5 (§9)

**O que foi baixado** (`src/pluma/era5.py`):
- **Produto:** ERA5 *reanalysis-era5-single-levels*, horário.
- **Variáveis:**
  - vento u e v a 10 m e a 100 m (m/s);
  - temperatura a 2 m (K) e ponto de orvalho a 2 m (K), de onde sai a umidade (Magnus);
  - pressão de superfície;
  - altura da camada limite;
  - cobertura de nuvens;
  - precipitação total (pedido separado).
- **Resolução:** grade de 0,25° (~28 km) e 1 hora. Cada pedido e o arquivo baixado ficam registrados.

**Como foi associado a cada vídeo:**
- **Espaço:** interpolação bilinear entre as 4 células vizinhas.
- **Tempo:** interpolação linear entre as horas cheias.
- **Hora:** a do meio do trecho analisado, em UTC. As horas vizinhas (±1 h) entram como incerteza.
- **Nível:** 100 m, perto da altura da pluma; o de 10 m também é registrado.
- **Escala:** a dispersão entre as células vizinhas mostra que o ERA5 representa a grade, não o microambiente.
- **Convenções conferidas** com um teste no notebook: u > 0 com v = 0 é vento **para** leste (90°), vindo de 270°.
  Azimutes em norte verdadeiro; o rumo da bússola é convertido pela declinação magnética (modelo WMM2025).
- **Perspectiva:** Δ = direção do vento − rumo da câmera. Só a componente U·|sen Δ| aparece como movimento lateral.

| Vídeo | ERA5 a 100 m | Estações | Leitura |
|---|---|---|---|
| Joinville (11 UTC) | 0,92 m/s **para** 359°; dispersão de 126° entre células; chuva de 6,7–8,3 mm/h | METAR SBJV: calmo / 1,5 m/s; INMET A851 Itapoá: 0,0–1,2 m/s | vento fraco e variável: a direção não é bem definida |
| Revap (18 UTC) | **5,9 m/s para 69° (ENE)**; horas vizinhas 5,3–5,7 m/s com 1° de dispersão; células vizinhas 61°–71°; sem chuva | METAR SBSJ (4,3 km): de 250° a 4,1–5,1 m/s (17 e 18 UTC) e de 270° às 19 UTC. O ERA5 a 10 m no local da estação dá de 250°, 250° e 248° | **as duas fontes concordam** (diferença de 0,2–0,3° às 17 e 18 UTC; 22° às 19 UTC) |
| Moorburg | — (sem data) | — | não calculado |

Prova da Revap: `docs/relatorio_final/revap_vento_metar_x_era5.csv`.

**Vento na altura da fumaça (Revap).** A fumaça sai a ~725 m de altitude e sobe algumas centenas de metros, acima
dos 100 m do ERA5. Por isso foi baixado também o ERA5 em níveis de pressão (950–850 hPa, 17–19 UTC), interpolado no
ponto da tocha (`experimentos/era5_niveis_revap.py`):

| Nível (18 UTC) | Altitude | Velocidade | Para |
|---|---|---|---|
| 100 m acima do solo | ~690 m | 5,7 m/s | 69,2° |
| 925 hPa | 838 m | 5,4 m/s | 69,9° |
| 900 hPa | 1069 m | 6,2 m/s | 69,8° |
| 875 hPa | 1305 m | 6,9 m/s | 69,0° |
| 850 hPa | 1546 m | 7,2 m/s | 68,9° |

- **O vento não gira com a altura:** em todos os níveis e nas três horas, a direção fica a no máximo 1,3° da de 100 m.
- A velocidade cresce com a altura (5,4 → 7,2 m/s). A pluma fica toda dentro da camada limite (~1360 m acima do solo).
- O nível de 950 hPa (611 m) fica abaixo da saída da fumaça, praticamente no terreno, e não representa a pluma.
- Prova: `docs/relatorio_final/revap_era5_niveis.csv` e `revap_era5_giro.csv`.

---

## 9. Para onde vai a fumaça e mapa — pergunta 4

### 9.1 Método (`src/pluma/direcao.py`; `docs/metodologia.md` §2d)

Para cada quadro, a fumaça é colocada num modelo 3D com:
- a posição da câmera e da chaminé;
- o rumo da câmera e o campo de visão;
- a inclinação da câmera, tirada da base da chaminé ou da sua altura.

Um Monte Carlo com 4000 sorteios varia rumo, campo de visão, distância, inclinação, subida da pluma (0–30°) e quadro.

A saída tem quatro partes, cada uma com margem de erro ou "inconclusivo" (com o motivo):
- **(a)** na imagem: esquerda ou direita, subindo ou descendo;
- **(b)** em relação à câmera: lado da visada e afastando ou aproximando;
- **(c)** azimute em graus e direção cardeal;
- **(d)** alcance em metros.

**Limite físico declarado:** com uma câmera só, "subir" e "vir na direção da câmera" aparecem iguais na imagem. Por isso
afastando × aproximando costuma ser inconclusivo, e uma pluma que vai exatamente para longe da câmera não tem azimute
mensurável pelo vídeo.

### 9.2 Validação com a resposta conhecida

- **Teste C** (`docs/relatorio_final/direcao_teste_c_resumo.csv`; `tests/test_direcao_3d.py`): 10 cenas 3D
  sintéticas, mais 16 perto da linha de visada, com o vento conhecido.
  - **Nenhuma resposta confiante e errada.** Nos casos decididos, a verdade ficou sempre dentro do intervalo de 95%.
  - Na linha de visada, a resposta foi "inconclusivo" com os dois candidatos.
  - O rumo magnético foi convertido certo (declinação de −21,9°).
- **Teste B (Moorburg real):** **106° ± 22° (ESE)**, coerente com a imagem: a câmera olha para SSE e a fumaça vai para a
  esquerda, ou seja, para leste. O azimute não depende da distância desconhecida da chaminé.
  ![Base da chaminé estimada em Moorburg](relatorio_final/moorburg_base_estimada.png)
- **Limitação conhecida:** plumas oblíquas saem puxadas 20–40° para a perpendicular à visada, ainda dentro da margem.
  A causa está documentada (metodologia §2d).

### 9.3 Pergunta 4 — a direção observada é compatível com o vento?

| Vídeo | Observado no vídeo | Esperado pelo vento | Veredito |
|---|---|---|---|
| DEMO | 176° ± 35° (S); lado direito | vento manual para 150° | **compatível** (diferença +26°; limite 2σ = 71°) |
| Joinville | lado direito no trecho 0 (Farnebäck +1,7; Lucas-Kanade +3,0: concordam); trecho 1 inconclusivo | ERA5 0,92 m/s, Δ = −25° ± 2×128° | **inconclusivo**: vento fraco e variável, quase na linha de visada. Não é falha do método |
| Moorburg | 106° ± 22° (ESE) | sem data, sem vento | **não testável** |
| Revap | fluxo óptico ≈ 0; a forma da máscara indica **esquerda** | 5,9 m/s para 69° (igual na altura da fumaça); câmera em 67,6° → **Δ = +1°**, vento na linha de visada | **inconclusivo pelo código**; compatível pela geometria, com desvio residual de ~10° (ver 9.4) |

### 9.4 Revap: para onde a fumaça foi

**Resposta: para ENE (~69°), principalmente para longe da câmera, a ~6 m/s (21 km/h).** No vídeo ela parece ir
muito para a esquerda, mas isso é, em boa parte, efeito da imagem (abaixo).

**Vento (dado):**
- O ERA5 a 100 m e o METAR do aeroporto concordam: para ENE (~69°), a cerca de 5,9 m/s.
- Na altura real da fumaça (ERA5 de 925 a 875 hPa, ~840–1300 m de altitude), o vento vai para 69–70°, a 5,4–6,9 m/s.
  Ele não gira com a altura (seção 8). Essa hipótese foi testada e **descartada**.

**Vídeo (medido):**
- O alcance visível é de ~1,0 km a partir da tocha (16–84%: 0,56–2,76 km).
- A geometria fecha: a altura implícita da fonte é 133 m, contra 100 m da tocha mais cerca de 36 m de chama.
- O centro da fumaça fica ~330 px à esquerda e ~330 px acima do topo do fogo. Na distância da tocha (0,447 m/px),
  isso dá **cerca de 150 m para a esquerda e 150 m para cima**.

**Por que parece ir tanto para a esquerda:**
- O vento sopra quase exatamente para longe da câmera (Δ ≈ +1°). Esse avanço para longe não aparece na imagem; só
  aparecem a subida e o deslocamento lateral. Por isso, um desvio lateral pequeno parece grande no vídeo.
- Conta: 150 m para a esquerda correspondem a um desvio de rumo de atan(150 m / d), onde d é quanto o centro da
  fumaça avançou para longe da câmera. O rumo da câmera até a tocha é 67,6°.

| d (avanço para longe) | Desvio para a esquerda | Rumo da fumaça |
|---|---|---|
| 0,5 km | 16° | 51° |
| 1,0 km (≈ alcance medido) | 8° | 59° |
| 2,0 km | 4° | 63° |

- Com d da ordem do alcance medido, a fumaça ia para ~59°, uns 10° à esquerda do vento.
- Essa diferença cabe na incerteza:
  - a posição da câmera tem ±1,5 km, o que muda o rumo da linha de visada em até ~13°;
  - as células vizinhas do ERA5 vão de 61° a 71°;
  - a média horária do ERA5, numa grade de ~28 km, não vê rajadas nem turbilhões locais.
- **Causa exata do desvio residual: não confirmada.**

**Saída do código:** "inconclusivo: conflito". O fluxo óptico mede ~0 (vídeo muito comprimido, seção 7) e por isso
discorda da forma da máscara. A conta acima usa o vento e a forma da máscara, medida à parte; não é saída do
`pluma.rodar`.

**No mapa:** o setor a favor do vento a partir da tocha (61–71°, ~1 km), rotulado "estimativa de modelo"
(`docs/relatorio_final/revap_mapa.html`). O mapa de referência (seção 9.5) mostra também o rumo de ~59° visto no vídeo.

### 9.5 Mapas

**Mapa de referência da Revap** (em escala, com as coordenadas reais):

![Mapa de referência da Revap](relatorio_final/revap_mapa_referencia.png)

- **Visão geral:** câmera (com a faixa possível de 5 a 8 km), linha câmera→tocha (67,6°, 6,56 km), campo de visão e
  aeroporto SBSJ.
- **Zoom na tocha:** fumaça visível (~1,0 km), faixa de alcance, continuação se o vento se mantém (modelo), as setas
  do vento do ERA5 e do METAR e, em roxo, o rumo de ~59° indicado pelo vídeo (se o centro da fumaça está ~1 km à frente).
- **Ângulo da câmera, conferido no vídeo:** a tocha aparece 0,3° à direita do centro do quadro e a Flare #2 1,6° à
  esquerda. Pelas coordenadas, as duas ficam a 1,90° uma da outra, contra 1,94° medidos na imagem.
- Versão interativa com satélite: `relatorio_final/revap_mapa_referencia.html`.
- Esses dois arquivos foram feitos à parte, com os resultados do projeto, e não pelo `pluma.rodar`.

Mapas gerados pelo comando (HTML; abrir no navegador): `relatorio_final/revap_mapa.html`, `relatorio_final/joinville_mapa.html` e
`relatorio_final/moorburg_mapa.html`.

Conteúdo:
- câmera e cone de visão;
- chaminé e anéis de 100, 250, 500 e 1000 m;
- seta do vento do ERA5 (dado) e das 4 células vizinhas;
- setor a favor do vento rotulado "estimativa de modelo";
- círculo de calmaria quando o vento é < 0,5 m/s;
- seta da direção medida no vídeo, quando calculada.

Fundo de satélite Esri, com atribuição.

---

## 10. Pergunta 1 — o detector funciona em condições diferentes?

**Comparação de detectores** (`docs/relatorio_final/detectores_iou.csv`, `detectores_falsos_positivos.csv`). A detecção
é seguida do SAM 2 na caixa e medida pelo IoU contra as referências:

| Detector | Moorburg (12) | Joinville (5) | Joinville + SwinIR (3) | Falsos positivos: nuvens Moorburg · nuvens Joinville; céu; estrutura |
|---|---|---|---|---|
| Workflow YOLO (Roboflow) | **0,935** (detecta 100%) | 0,142 (40%) | 0,240 (67%) | 9/18 · 2/13; 0/10; 2/11 |
| smoke-detection-cp8ei/2 (Universe) | 0,657 (100%) | 0,326 (80%) | 0,212 (100%) | 13/18 · 1/13; 4/10; 5/11 |
| chimney-pgkuy/1 (Universe) | 0,559 (67%) | 0 (0%) | 0 (0%) | 0/18 · 0/13; 0/10; 1/11 |
| SAM 3 texto (detector quadro a quadro) | 0,643 (8 quadros) | 0,791 (quadros 48, 96 e 420) | 0,729 (48, 96 e 420) | nuvens: 3/5 em Moorburg, 0/5 em Joinville |
| *Pipeline SAM 2 em vídeo + semente* | *0,910 (provisório)* | *0,806 (cliques)* | — | — |

**Na Revap:** o YOLO detectou 1 vez em 10 quadros; o SAM 3 achou a pluma em 100% dos quadros, com confiança de 0,96–0,97
nos quadros conferidos.

**Resposta à pergunta 1:**
- **Depende muito do contraste e do fundo.**
  - vapor branco contra céu azul: o YOLO acerta;
  - fumaça cinza contra céu cinza: todos os detectores falham;
  - fumaça preta contra céu enevoado, a 6,5 km: só o SAM 3 encontrou.
- **Distância:** de 63 m (Joinville) a 6,5 km (Revap). Com zoom, a pluma distante ainda ocupa centenas de pixels.
- **Os detectores confundem nuvens cúmulos com pluma:** o YOLO em 9 de 18 recortes; o SAM 3 em 3 de 5 (texto "steam").

**Teste do SAM 3** (grades de quadros testados):

![SAM 3 em Joinville](relatorio_final/sam3_grade_joinville.png)
![SAM 3 em Moorburg](relatorio_final/sam3_grade_moorburg.png)

---

## 11. Beer-Lambert e coeficiente de difusão (extras, além do guia)

- **Opacidade:** τ = −ln(I/I_céu) em luminância linear.
  - Vale para fumaça escura (em Joinville, só 6% da pluma é mais clara que o céu).
  - Não vale para vapor branco (em Moorburg, 74% é mais clara) — o código detecta isso sozinho.
- **Conservação com SR:** Σ τ fica em 0,996–1,002 com o SwinIR, ou seja, a SR não inventa fumaça
  (`opacidade_conservacao.csv`).
- **Opacidade como semente sem cliques:** IoU 0,61 em Joinville (`opacidade_semente.csv`). O limiar foi escolhido no
  próprio Joinville, então o número é otimista.
- **K (modelo de advecção-difusão):**
  - DEMO: **K = 1,96 m²/s** contra 2,0 verdadeiro (incerteza ±31%).
  - Joinville e Revap: **não se aplica**, com o motivo físico registrado. Em Joinville a pluma sobe por empuxo com vento
    fraco; na Revap o vento está na linha de visada e a pluma sobe inclinada.
  ![DEMO: perfil de difusão](relatorio_final/demo_perfil_difusao.png)

---

## 12. Reprodutibilidade (§10)

- **Registro:** cada execução grava uma linha em `results/registro.jsonl` com:
  - identificador da execução, data em UTC e commit do git;
  - versões das bibliotecas e semente;
  - config efetiva com hash e SHA-256 do vídeo;
  - divisões, transformações, métricas, decisões e avisos.
  - Decisões de método: `docs/registro_experimentos.md` e `docs/RELATORIO_NOITE.md`.
- **Pesos e previsões:** pesos do SwinIR, do Real-ESRGAN, do yolo11n e do YOLO treinado com SHA-256. Máscaras em cache
  por hash do vídeo e dos parâmetros.
- **Repetir:** mesmo commit, mesma config, mesmo vídeo (o hash é conferido) e o mesmo comando:
  ```
  .venv/bin/python -m pluma.rodar config/revap_2021-07-19.yaml
  ```
  O comando confere, depois de rodar, que usou a config e o vídeo certos numa pasta nova. Senão, para com erro.
- **Testes automáticos:** 253 testes no `pytest` (incluindo o teste C da direção), além do DEMO com a resposta conhecida.

---

## 13. Limitações

1. **Vídeo final:** é público (Revap), com autorização da professora. Não há referências anotadas para ele.
2. **Referências:** as de Moorburg são propostas não revisadas. As de Joinville vêm do SAM a partir dos meus cliques.
   Os dois casos favorecem métodos baseados no SAM.
3. **YOLO:** o treinado no projeto não generaliza (uma cena só, pseudo-rótulos). O workflow do Roboflow foi treinado
   fora do projeto.
4. **Direção:** uma câmera não separa "subir" de "vir na direção da câmera". Vento na linha de visada (Revap) não pode
   ser medido pelo vídeo. Plumas oblíquas têm viés para a perpendicular.
5. **ERA5:** grade de ~28 km e 1 hora; não descreve o vento local. Na Revap, o vento na altura real da fumaça foi
   conferido nos níveis de pressão e é igual ao de 100 m.
6. **Revap:**
   - a posição da câmera é estimada (5–8 km da tocha);
   - o trecho é curto (12,5 s) e muito comprimido, e o fluxo óptico falhou;
   - há marcas d'água sobre a imagem.
7. **Tendências** no tempo exigem gravações longas (≥ 5 vezes o tempo de travessia). Os vídeos reais são curtos.
8. **Joinville:** câmera na mão com zoom; o rumo e as posições foram estimados no mapa, não medidos no local.

---

## 14. Conferência final com o guia

| Seção do guia | Status |
|---|---|
| §1 Objetivo e escopo (6 itens + definição de pluma) | atendido (detecção depende do contraste) |
| §2 Perguntas 1–5 | 1, 3 e 4 respondidas; 2 respondida com referências de Joinville (Moorburg provisório); 5 respondida no desenvolvimento, sem ganho no teste |
| §3.1 Vídeo documentado, exemplos variados e negativos | atendido |
| §3.1 Validação com o vídeo final | atendido (vídeo da internet, autorizado pela professora) |
| §3.2 Coordenadas, horário, UTC, incerteza | atendido |
| §4 Divisão antes do ajuste, por sequência/local | atendido |
| §5 Pré-processamento e SR (4 itens) | atendido |
| §6 Treino do YOLO com registro e figuras | atendido (não generaliza) |
| §7 Segmentação e atributos | atendido |
| §8 Análise temporal e separação (i)/(ii)/(iii) | atendido |
| §9 ERA5 (variáveis, extração, convenções, perspectiva, níveis) | atendido |
| §10 Reprodutibilidade | atendido |

Tabela detalhada por item: `docs/requisitos_guia.md`.

---

## Créditos dos vídeos

- **Moorburg:** Cvoelker, Wikimedia Commons, CC BY 4.0.
- **Joinville:** NSC Total (YouTube).
- **Revap:** Diego Rhamon (YouTube).

Os vídeos de Joinville e da Revap são de terceiros e foram usados só para fins acadêmicos. Os vídeos originais estão
no repositório, que é privado, com estes créditos.
