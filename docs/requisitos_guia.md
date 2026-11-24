# Requisitos do guia → onde o projeto atende

Fonte: `../modelagem_computacional-5.pdf` (Profa Raquel Lobosco, 5 páginas). Cada linha é uma exigência (ou sugestão
explícita) do guia. **Status**: OK = atendido e verificado; PARCIAL = existe mas falta parte (dita na coluna); FALTA =
não existe. A coluna "Fase" diz em que fase da noite (`docs/tarefa_noturna.md`) o item foi ou será tratado.
Estado inicial: 23/11/2026, 23:40 (antes da F1). **Estado final da noite: 24/11/2026, 02:10** (todas as linhas com status).

## §1 Objetivo e escopo

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Detectar a região ocupada pela pluma | workflow YOLO + 2 modelos públicos (`roboflow_modelo`) comparados (F4); SAM 3 = semente de RESERVA (detecção → cliques → SAM 3 → opacidade; processo separado com limite de memória RAM + swap, textos smoke/steam; 24/11) | PARCIAL: bom em Moorburg (0,935), todos falham em Joinville (≤ 0,33) → semente por opacidade (F5) | F4, F5 |
| Segmentar a forma e estimar atributos (área, largura, altura, orientação, centroide) | SAM 2 vídeo (`metodos_seg.process_segments_sam2video`), `plume_metrics.apparent_attributes`, notebook 02 parte A | OK | — |
| Acompanhar posição e forma no tempo | `tracking.consecutive_table`, `plumas` (IDs), `flow.movimento` (E4) | OK | — |
| Associar a coordenadas, horários e meteorologia | `geometry`, `wind`, `era5`, `observado`, config | OK (Joinville); Moorburg sem data | F1 |
| Comparar a evolução visual com o vento | notebook 02 B/B2 + `pluma.direcao`: lado por trecho (significância + 2 estimadores), lado esperado (calmaria, Δ ± 2σ), estações, azimute em graus por projeção | OK | F7 |
| Avaliar desempenho e limites em cenários diferentes | Joinville (fumaça escura, céu nublado, câmera na mão) + Moorburg (vapor branco, céu azul com cúmulos, full HD) + DEMO; comparação de detectores, SR, sementes e pipeline (F1–F6, `docs/RELATORIO_NOITE.md`) | OK | F1–F6 |
| Definir o que é pluma e quais variações visuais entram | `docs/metodologia.md` §0 | OK | F0 |

## §2 Perguntas de pesquisa (respondidas com dados independentes)

| Pergunta | Onde | Status | Fase |
|---|---|---|---|
| 1. Detector em diferentes iluminação, distância, contraste e fundo | F4 (`experimentos/f4_detectores.py`, notebook 05, relatório): vapor branco/céu azul (Moorburg) × fumaça cinza/céu cinza (Joinville) + 52 negativos | OK (respondida: depende muito do contraste; confunde cúmulos) | F4 |
| 2. Segmentação consistente com a forma visível | IoU contra referências: Joinville 0,806 (cliques do usuário); Moorburg 0,910 (12 propostas, provisório) | PARCIAL: referências de Moorburg a revisar | F2, F4 |
| 3. Variação de área, orientação e centroide entre quadros consecutivos | notebook 02 parte A (`atributos_aparentes.csv`, IoU com o anterior) | OK | — |
| 4. Direção observada compatível com o vento | notebook 02 B/B2, `pluma.direcao`, metodologia §2a | OK (respondida: inconclusiva em Joinville por vento calmo/variável e na linha de visada; Moorburg sem data) | F7 |
| 5. SR melhora detecção/segmentação sem erros relevantes | F3 (`experimentos/f3_superres*.py`, notebook 03, metodologia §10): sem ganho com pluma grande; SwinIR evita falhas com pluma de 23–35 px; Real-ESRGAN inventa detalhe | PARCIAL: respondida em Moorburg (desenvolvimento, ref. provisória); teste em Joinville na F4 | F3, F4 |
| Avaliação em dados independentes (sem separar quadros semelhantes) | escolhas em Moorburg (desenvolvimento), teste em Joinville; sementes fora das médias; treino com blocos de tempo e intervalo | PARCIAL: o pipeline escolhido já tinha sido decidido olhando Joinville (23/11), então Joinville não é totalmente independente para ele; falta o vídeo do aluno | F2, F6, F8 |

## §3 Dados e metadados

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Fonte, data, horário, local, câmera, resolução, condições de captura | `metadados` da config: Joinville completo; Moorburg completo exceto data/hora (desconhecida: registrada como pendente, sem inferir) | OK | F1 |
| Exemplos variados da pluma | Joinville (fumaça escura, 2 trechos, zoom) + Moorburg (vapor branco, 91 s) + DEMO (1 e 2 plumas) | OK | F1 |
| Exemplos de estruturas parecidas que não são pluma (nuvens, vapor, neblina) | `data/negativos/` (34 recortes: 13 nuvem, 10 céu, 11 estrutura; `pluma.negativos`) | OK (medição de falsos positivos na F4) | F2 |
| Validar com o vídeo capturado pelo aluno | `python -m pluma.rodar config/meu_video.yaml`: referências propostas + folha de revisão + comando de recálculo (`python -m pluma.referencias`) | PARCIAL: pronto; falta o vídeo do aluno | F9 |
| Coordenadas da câmera/área, horário e referência temporal | config (`camera`, `chamine`, `metadados.data_hora_local`, `fuso`) | OK | — |
| Horários em UTC mantendo o fuso original | `wind.local_to_utc`, registro guarda os dois | OK | — |
| Precisão/incerteza da localização | `incerteza_posicao_m`, Monte Carlo (`geometry.position_monte_carlo`) | OK | — |
| Conferir as entradas antes de rodar (formatos, lat/lon trocadas, fuso, rumo, vídeo ilegível, metadados × vídeo real, tamanhos implícitos) | `pluma.conferir` (mensagem única antes de rodar; seção "Conferência das entradas" no relatório) | OK | direção 24/11 |

## §4 Divisão dos dados

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Treino/validação/teste definidos ANTES de ajustar | `split.json` gravado antes do treino (`experimentos/f8_treino_yolo.py`); escolhas de método em Moorburg (desenv.) e teste em Joinville | OK | F8 |
| Agrupar por sequência, local, data | blocos de tempo com intervalo excluído + vídeo/local diferente no teste; `dataset_yolo.conferir_vazamento` | OK | F8 |

## §5 Pré-processamento e super-resolução

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Registrar cada transformação | registro (`transformacoes`: amostragem, BGR→RGB, JPEG do Roboflow) | OK | — |
| Manter cópia dos dados originais | `data/` intocado; cache derivado em `results/` | OK | — |
| SR: original e ampliada vinculadas | `results/superres-*/recortes/` (.png + .json com quadro, região, fator, pesos); `DetectorComSR.ultimo` | OK | F3 |
| Comparar com e sem SR nas mesmas imagens | `experimentos/f3_superres.py` (original, BR nativa, bicúbico, SwinIR, Real-ESRGAN nos mesmos quadros) | OK | F3 |
| Avaliar detecção e segmentação em teste independente | Joinville com SwinIR (F4): sem ganho (pluma já grande) | OK | F4 |
| SR com qualquer detector (inclusive o `fundo` do DEMO) | `BackgroundDiffDetector`: compara na resolução do fundo e amplia a máscara (antes: erro de forma com a SR ligada); conferido ponta a ponta (`results/fundo_sr_teste/`) | OK | 24/11 |
| Inspecionar bordas/detalhes artificiais | razão de alta frequência, mapas de diferença (`comparacao_sr.png`); Real-ESRGAN rejeitado (1,36); conservação de τ: SwinIR 0,996–1,002 (F5) | OK | F3, F5 |

## §6 Treinamento do YOLO

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Treinar um YOLO para a classe pluma | treino local yolo11n (pseudo-rótulos) em results/treino/; workflow Roboflow do usuário (sem registro de treino no projeto) | OK (o local não generaliza: não adotado) | F8 |
| Registrar versão do modelo e do código, resolução, épocas, sementes, aumentos | `results/registro.jsonl` (run treino-20261124T042151Z): base + sha256, ultralytics, commit, hiperparâmetros, pesos + sha256 | OK | F8 |
| Aumentos plausíveis | brilho/saturação moderados, translação, escala, espelho horizontal; sem inversão vertical nem mosaico | OK | F8 |
| Examinar imagens com anotações e predições | `anotacoes_x_predicoes.png` (teste e validação) | OK | F8 |

## §7 Segmentação e caracterização visual

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Caixas do YOLO como regiões candidatas para o SAM | `segment_in_box`; semente por detecção | OK | — |
| Revisar máscaras (contorno difuso, baixo contraste); máscara = proposta | revisão de qualidade (E3), `anotacao` | OK | — |
| Área em px, largura, altura, razão, centroide, orientação, proporção da imagem | `plume_metrics.apparent_attributes`; `atributos_aparentes.csv` | OK | — |
| Sem calibração: medidas aparentes em px/proporção | notebook 02 (CALIBRATED=False → só px) | OK | — |

## §8 Análise temporal

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Associação entre quadros (centroide, sobreposição, consistência) | `plumas.rastrear` (húngaro), IoU com o anterior | OK | — |
| Registrar períodos sem detecção; não interpolar | `tracking.detection_gaps`, estado "descartado"/"sem máscara" no vídeo | OK | — |
| Δc em pixels | `atributos_aparentes.csv` (`dcx_px`, `dcy_px`, `desloc_px`) | OK | — |
| Velocidade só com intervalo e calibração | `flow.movimento` (px/s e m/s com escala) | OK | — |
| Distinguir (i) deslocamento aparente, (ii) vento, (iii) trajetória por modelo | `relatorio.md` (seções 3, 4 e 6 separadas e rotuladas medido/dado/modelo); mapa com 'estimativa de modelo' | OK | F9, F11 |
| Para onde vai a fumaça: (a) na imagem, (b) em relação à câmera, (c) azimute verdadeiro ± σ e direção cardeal, (d) alcance em m | `direcao.estimar_direcao` (Monte Carlo 3D; metodologia §2d); `relatorio.md` seção 5, linha na faixa do vídeo de saída, seta + leque no mapa | OK | direção 24/11 |
| "Inconclusivo" só com motivo e o que fazer no próximo vídeo | `direcao` (motivo + sugestão em cada parte); dicas no cabeçalho de `config/meu_video.yaml` | OK | direção 24/11 |
| Validação com verdade conhecida | teste C: `tests/test_direcao_3d.py` (estimador: 10 cenas 3D + 16 perto da linha de visada, 10°–45°, curtas e longas, com máscara verdadeira e estreita) e `experimentos/direcao_teste_c.py` (vídeo → `pluma.rodar`; `DIRECAO_C_CASOS=visada`); RELATORIO_NOITE "Validação da direção" | OK | direção 24/11 |
| Incerteza das hipóteses explícita (subida da pluma não observável) | `direcao`: azimute também com a direção uniforme a priori ("sensibilidade à hipótese sobre a subida"); causa do viés para a perpendicular documentada (metodologia §2d) | OK (limitação documentada) | direção 24/11 |

## §9 ERA5

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| u, v, temperatura, umidade, precipitação | `era5.VARIAVEIS` (u/v 10 e 100 m, t2m, d2m, sp, blh, tcc) + precipitação (`era5.fetch_extra`, `precipitacao_mm_h`) | OK | F7 |
| Produto, variáveis, unidades, nível, resoluções, período, extração | `era5.fetch` (.json do pedido), `load_era5_point` (meta) | OK | — |
| Horários comuns | UTC em tudo | OK | — |
| Vizinho mais próximo ou interpolação descrita | interpolação bilinear + linear no tempo (metodologia §1) | OK | — |
| Escala de grade ≠ microambiente | dispersão entre células; comparação com estações (E5) | OK | — |
| Convenções, sinais e unidades conferidos | `wind.speed_direction` + assert no notebook | OK | — |
| Perspectiva da câmera | Δ, \|sen Δ\| (`geometry.view_factor`) | OK | — |
| Direção observada no vídeo × vento ERA5 (saída 6 do projeto) | `direcao.comparar_com_vento`: compatível se a diferença ≤ 2σ combinado; inconclusivo com vento calmo ou direção do vídeo inconclusiva | OK | direção 24/11 |
| Rumo magnético × verdadeiro | declinação WMM automática no `pluma.rodar`; `conferir.rumo` avisa referência provavelmente trocada (chaminé fora do campo de visão) | OK | direção 24/11 |
| Vento de superfície × nível da pluma | 10 m e 100 m, lei de potência | OK | — |
| Compatibilidade ≠ causalidade | texto do notebook e metodologia | OK | — |

## §10 Reprodutibilidade

| Exigência | Onde | Status | Fase |
|---|---|---|---|
| Registro de experimentos (dados, divisão, transformações, config, métricas, figuras, decisões) | `registry.log_run` → `results/registro.jsonl`; `docs/registro_experimentos.md` | OK | — |
| Pesos e previsões com identificador de versão | cache por hash (máscaras); sha256 dos pesos (SR, YOLO base e treinado) no registro | OK | F8 |
| Repetir preparação, inferência e análise com os mesmos parâmetros | config + hash + commit no registro | OK | — |
