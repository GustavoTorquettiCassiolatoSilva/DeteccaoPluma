# Revisão do código beta e plano de trabalho

Criado em 2026-11-23 a partir de uma revisão completa de `../modelagem_computacional-5.pdf`,
`src/pluma`, `tests/` e `notebooks/`. **Este arquivo é a memória do projeto entre sessões:**
atualize a seção "Estado" ao fim de cada etapa.

## Estado
- [x] E0 Base corrigida (23/11/2026)
- [x] E1 Caso de exemplo + entradas geográficas (23/11/2026; coordenadas estimadas no Google Maps/Street View (mar/2025), não medidas no local; segmentação resolvida na E2)
- [x] E2 Várias plumas e rastreio (23/11/2026; SAM 2 em vídeo como padrão, IDs por chaminé; sem vídeo real com 2+ plumas, verificado no DEMO de duas plumas)
- [x] E3 Vídeo de saída com sobreposição (23/11/2026; MP4 H.264 + GIF no notebook)
- [x] E4 Movimento por trecho (23/11/2026; fluxo por textura, câmera descontada, subida, seta no vídeo, trechos como janelas)
- [x] E5 Vento ERA5 das horas vizinhas + INMET (A851 Itapoá: não há estação "Joinville" em 2025) + METAR SBJV (23/11/2026)
- [x] E3b Comparação de detectores (noite 24/11: F4) (YOLO atual, 1-2 modelos públicos do Roboflow Universe, SAM 3)
- [x] E5b Super-resolução antes da detecção (noite 24/11: F3; SwinIR, auto) (avaliada no notebook 03)
- [x] E5c Opacidade por Beer-Lambert (noite 24/11: F5) (teste de conservação; opacidade como semente do SAM 2)
- [~] E6 K pelos perfis de opacidade (noite 24/11: F10; validado em sintético, não aplicável aos 2 vídeos)
- [x] E7 Mapa folium (noite 24/11: F11)
- [~] E8 Documentação (noite 24/11: F12; README com 5 passos; falta o vídeo do aluno)

### Decisões com a professora (23/11/2026)
1. O projeto RECOMENDA câmera parada ou com pouco movimento. O código detecta sozinho os trechos estáveis e descarta só
   os movimentos bruscos (como já faz: `camera.stable_segments` + registro por quadro do topo da chaminé e do zoom).
   NÃO implementar estabilização nem correção de zoom além do que já existe.
2. Joinville é o caso principal. Não cortar o vídeo (ele é analisado inteiro, com os trechos de câmera em movimento
   marcados como descartados).
3. Ordem das etapas: E4+E5 -> E3b -> E5b -> E5c -> E6 -> E7 -> E8 (detalhes em "Plano").

**Decisão do usuário (24/11/2026, manhã): o SAM 3 NÃO entra em nenhuma etapa sem aprovação.** `sam3_texto` foi tirado de
`segmentacao.sementes` em todas as configs e do padrão (`config.py`); o SAM 3 só roda nos testes da tarefa "Teste do SAM 3"
(`experimentos/`, configs temporárias) até o usuário aprovar. Tarefas do dia: (1) corrigir a decisão automática da SR no
`pluma.rodar`; (2) testar o SAM 3 (só teste, sem mudar o padrão); (3) melhorar o relatório do `pluma.rodar`.
- Tarefa 1 FEITA (24/11): a SR `auto` só media a pluma quando o topo era estimado (com `topo_xy_px` preenchido nunca
  aplicava e dizia "sem detecção inicial"). Agora `fonte_auto.medir_pluma` mede SEMPRE (6 quadros do 1º trecho, detecção +
  SAM 2 ou opacidade, só a parte ligada ao topo) e o motivo traz o tamanho. Confirmado: `exemplo.yaml` → não aplicada (lado
  menor 322 px); Joinville ×4 (120x212) → não aplicada (76 px); Joinville ×8 (60x106) → APLICADA (32 px; medida frágil:
  1 de 6 quadros com máscara ligada ao topo), pipeline com SwinIR roda sem erro (results/sr_auto_teste/).
- Tarefa 2 (teste do SAM 3) PARADA no passo (a): com 6,1 GB disponíveis e limite de 5,1 GB o processo morreu ao carregar;
  pico medido para só carregar = 6,9 GB (faltaram ~1,8 GB). Nada processado; pipeline inalterado (docs/RELATORIO_NOITE.md,
  "Teste do SAM 3").
- Tarefa 2 RETOMADA pelo caminho do swap e FEITA (24/11, passos b–e): coube com MemoryMax ~5,7 GB + 4 GB de swap (pico
  7,1–7,4 GB; 12–16 s/quadro). (i)/(iii)/(iv) piores que o atual (nuvens na união das instâncias); (ii) semente SAM 3 +
  SAM 2 = atual em Moorburg e, em Joinville SEM cliques, IoU 0,51 → 0,79 (máscara ~58% maior). Recomendação e tabelas em
  docs/RELATORIO_NOITE.md ("Teste do SAM 3"); vídeos em results/sam3_teste/. **SAM 3 NÃO adotado: aguarda decisão do usuário.**
- Tarefa 3 FEITA (24/11): `relatorio.md` do `pluma.rodar` com (a) lista dos arquivos principais com caminho no topo,
  (b) tabela "o que não foi calculado e o que preencher" (motivo + campo da config; azimute em graus sempre com motivo),
  (c) pergunta 5 com a decisão corrigida da SR e o tamanho medido; `rodar.refazer_relatorio(pasta)` regenera o relatório de
  uma execução já feita. Nova execução de Joinville: results/execucao-20261124T110501Z.

**Tarefa "direção da fumaça correta no comando único" (24/11/2026, tarde e noite; Joinville de lado) — FEITA.**
- [x] 1 Saída (a)–(d) com margem de erro em relatório, vídeo e mapa (`pluma.direcao.estimar_direcao`, metodologia §2d);
  altura e inclinação pela base detectada sozinha (`chamine.base_xy_px` opcional), por topo_m ou pela hipótese 0° ± 5°.
- [x] 2 Teste A (`config/teste_direcao_moorburg_em_joinville.yaml`): roda inteiro; avisa a INCONSISTÊNCIA metadados × vídeo.
- [x] 3 Teste B (Moorburg, faixa 230–1000 m): 106° ± 22°, ESE, igual em todas as distâncias; coerente com a imagem.
- [x] 4 Teste C (10 cenas 3D com verdade; inclui deriva + ruído e rumo magnético): 0 respostas confiantes e erradas
  no ponta a ponta e no pytest; linha de visada = inconclusivo com os dois candidatos.
- [x] 5 Conferência de todas as entradas antes de rodar (`pluma.conferir`); `config/meu_video.yaml` com os campos e as 4 dicas.
- [x] 6 docs/RELATORIO_NOITE.md "Validação da direção", requisitos_guia, metodologia §2d.
- Ajustes finais (24/11/2026, noite) — FEITOS:
  - [x] `fundo` + SR corrigido;
  - [x] SAM 3 = semente de reserva ([deteccao, cliques, sam3_texto, opacidade]; processo separado com limite RAM + swap;
    texto smoke/steam automático; YOLO_AUTOINSTALL=false);
  - [x] 16 casos perto da linha de visada no teste C: pytest sem resposta confiante e errada; ponta a ponta só 5 de 16
    (a rodada morreu; os 11 restantes aguardam o comando systemd-run do usuário, junto com o alerta "baixa confiança");
  - [x] desvio dos oblíquos: causa = prior implícito na direção; a alternativa física só troca o lado do erro -> padrão
    mantido, sensibilidade no relatório, limitação documentada;
  - [x] RELATORIO_NOITE e requisitos_guia atualizados.
- [x] Topo da chaminé MARCADO PELO USUÁRIO (05/12/2026; `pluma.topo_interativo`): se a estimativa falha ou sai INCERTA,
  `pluma.rodar` abre uma janela (PyQt6/QtAgg; zoom pela roda ou pela lupa; candidatos automáticos em azul; Enter, confirma,
  Enter) e grava `data/sementes/<vídeo>/topo.json`; as próximas execuções usam o arquivo e não perguntam. Notebook 00:
  widget ipympl. Sem tela, `--sem-janela` ou cancelado: para como antes, com o motivo. Revap: 2ª execução com topo.json
  não pergunta; o clique na janela real ainda precisa ser feito pelo usuário.
  topo.json gravado por teste leva o rótulo SIMULADO (`salvar(..., simulado=True)`), que vai para a decisão e um aviso.
- [x] Revap (05/12/2026), corrigido só pela config: sementes recusadas = detecção (Roboflow nada em 9 de 10 quadros), opacidade
  (céu do envelope inflado pela chama: 69% do quadro com τ ≥ 0,25) e SAM 3 (sem memória porque havia 2 execuções ao mesmo
  tempo; sozinho: 'smoke' 0,97, 17% do quadro, aceito). Parâmetros em px passam a ser escalados (estavam fixos em 848 px);
  inclinação 1,55° ± 0,3° e altura 40 m pelo SRTM + prédio; topo_m 136 m (topo da chama). Altura implícita 133 m (sem aviso).
- [x] BUG CRÍTICO corrigido (05/12/2026): no Revap uma célula do notebook 02 passou de 7200 s, o nbconvert abortou sem
  regravar a cópia e o `pluma.rodar` leu as saídas do DEMO de 23/11 salvas em notebooks/02 ("erros: nenhum", pasta
  results/pluma-20261123T173714Z). Não era cache nem a config: o notebook recebeu a efetiva (pasta real
  results/pluma-20261205T173041Z, parada depois das sementes). Agora: a cópia é limpa antes; falha do nbconvert PARA
  (tempo esgotado/kernel morto, com nbconvert.log); a execução registrada é conferida (config e hash, sha256 do vídeo,
  pasta nova); `--tempo-max-celula` (padrão 7200 s). Regressão: tests/test_rodar_execucao.py (DEMO e depois campo).
- [x] Revap e meu_video com SAM 3 quadro a quadro (06/12/2026): detector `sam3_texto`, sem SAM 2, 2 fps, sem SR; a
  proteção de memória do detector conta RAM + swap (como a reserva). Teste com 3 quadros: 359 s, sem erros.
- [x] ERA5 em níveis de pressão na Revap (06/12/2026; `experimentos/era5_niveis_revap.py`): 925–850 hPa a ≤ 1,3° dos
  100 m (o vento não gira); velocidade 5,4 → 7,2 m/s.
- [x] Repositório preparado para o GitHub privado DeteccaoPluma (06/12/2026; só commit local, o usuário faz o push):
  vídeos de entrada e dados dos exemplos versionados, YOLO treinado em modelos/, relatório final com vídeos de saída,
  README novo, chaves de exemplo; instalação conferida num ambiente novo (faltavam nbconvert/ipykernel no
  requirements; ultralytics fixado em 8.4.216); varredura de segredos no stage e no histórico: nada encontrado.
- [ ] PENDENTE: teste C perto da linha de visada, ponta a ponta, 11 de 16 casos (aguarda o usuário rodar o
  systemd-run) e, depois, o alerta "baixa confiança" (< 35° da visada ou sensibilidade > 0,5σ).

**Noite 23→24/11/2026: execução autônoma de `docs/tarefa_noturna.md` (aprovada pelo usuário).** Andamento fase a fase em
`docs/RELATORIO_NOITE.md`; requisitos do guia em `docs/requisitos_guia.md`. F0 feita (23:45). F1 feita (00:10): Moorburg em `config/teste_moorburg.yaml`. F2 feita (00:55): referências propostas de Moorburg e negativos. F3 feita (00:30 pelo relógio da máquina): SR antes da detecção (`superres`). F4 feita (00:50): detectores comparados; SAM 3 inviável. F5 feita (01:00): opacidade (Beer-Lambert). F6 feita (01:15): pipeline = SAM 2 vídeo + semente (detecção → cliques → opacidade), SR auto. F7 feita (01:20): direção com "inconclusivo", ressecção, azimute por projeção, precipitação. F8 feita (01:45): treino local do YOLO registrado (não adotado). F9 feita (02:05): `python -m pluma.rodar` + notebook 00. F10 e F11 (extras) feitas. F12 feita (02:15): relatório final, README, requisitos com status. **Noite concluída; nenhum push.**

Antes da noite — próximo passo era: AGUARDAR instruções do usuário (projeto pausado em 23/11/2026; ver "Decisões pendentes (23/11/2026)" abaixo;
a E3b só começa quando o usuário mandar). E4 e E5 feitas e commitadas (plano aprovado em 23/11/2026; commit ao fim de cada
parte, E4 e depois E5, porque o computador do usuário está instável).

### Decisões pendentes (23/11/2026)
Registradas a pedido do usuário para analisar depois; NADA disso foi implementado. Motivo da pausa: o vídeo principal pode
ser trocado, e várias decisões dependem disso.
1. **Possível troca do vídeo principal.** O de Joinville tem câmera na mão, calmaria e vento quase na linha de visada.
2. **Verificação de direção.** Avaliar:
   - regra de calmaria também para o ERA5 (hoje só as estações têm o limiar de 0,5 m/s);
   - resposta "inconclusivo" quando a incerteza de Δ (azimute da câmera ± incerteza da direção do vento) não define o
     lado esperado na imagem;
   - [FEITO na noite, F7] rever a frase "o ERA5 erra a direção em 90°–166°": nesses horários o ERA5 dava só 0,3–0,4 m/s (quase calmo), e aí a
     direção não tem sentido. A frase aparece em docs/metodologia.md (vento, E5), docs/registro_experimentos.md (decisão
     da E5), no "Estado da E5" abaixo e na mensagem do commit ccb3b79.
3. **Referência de vento.** Avaliar usar o ERA5 como única referência (como no §9 do guia), com METAR/INMET só como
   informação complementar.
4. **Teste "semi-real".** ERA5 real de uma hora com vento + vídeo sintético gerado com esse vento, para validar o caminho
   completo com ERA5 (download, geometria, Δ, K).
5. **Ideias para o mapa da E7.**
   - fundo de satélite gratuito (ex.: Esri; não Google);
   - origem na chaminé;
   - seta observada e seta do ERA5;
   - setas do ERA5 nas células vizinhas;
   - anéis de distância;
   - áreas coloridas de influência relativa, rotuladas "estimativa de modelo";
   - área circular em calmaria.
6. **Pendentes, sem decisão:**
   - estimador principal de velocidade (Farnebäck × Lucas-Kanade; no DEMO, −6,2% × −1,6%). Não trocar agora;
   - lista de modelos de fumaça do Roboflow Universe para a E3b: não pesquisar até o usuário pedir.

### Estado da E5 (23/11/2026)
- `pluma.observado`: INMET (arquivo anual; `obter_inmet` guarda só a estação e apaga o ZIP; `ler_inmet`), METAR do IEM
  (`obter_metar`, `ler_metar`), `comparar_com_era5` (ERA5 a 10 m no local da estação), `dif_angular`, `distancia_km`.
  `wind.era5_horas` (tabela das horas vizinhas + faixa/dispersão). Config: `vento.inmet_estacao`, `inmet_dir`,
  `metar_estacao`, `metar_dir` (Joinville: A851 e SBJV). Dados em data/inmet/ (só o CSV da A851) e data/metar/.
- Notebook 02: nova célula B2 (ERA5 10/11/12 UTC; vento observado × ERA5; direção observada no vídeo por trecho ×
  vento das estações; calmo < 0,5 m/s); registro com `vento_horas` e `vento_observado`. Saída vento_observado_x_era5.csv.
- **Não há estação do INMET "Joinville" no arquivo de 2025** (o código A851 é Itapoá). A851 é a mais próxima com dados
  (31 km, litoral); as seguintes estão a 67-95 km (Rio Negrinho, Itajaí, Morretes, Indaial, Curitiba).
- Joinville, 24/11/2025: ERA5 100 m 2,09 / 0,92 / 1,10 m/s de 165° / 179° / 220° (10/11/12 UTC). INMET A851: 0,0 / 0,1 /
  1,2 m/s (calmo às 10 e 11). SBJV: calmo / 1,5 m/s de 220° / 1,5 m/s de 150°, chuva fraca e névoa, teto 400 pés. O ERA5 a
  10 m no local das estações difere em até ~1,5 m/s; direção comparável em só 1 de 6 pares (calmaria em uma das fontes nos outros;
  frase antiga "erra a direção em 90°–166°" corrigida na noite de 24/11): vento fraco e variável; a
  direção do ERA5 não representa o local (confirma a "direção mal definida" e a parte C não se aplica).
  Direção no vídeo × SBJV (11 UTC, esperado "direita", |sen Δ| = 0,27): trecho 0 compatível, trecho 1 oposto.
- Verificação: 136 testes (tests/test_vento_e5.py: 5, sem rede); DEMO K = 1,96 e 1,97 (iguais; B2 pulada: vento manual);
  Joinville IoU 0,806 (igual). Execuções: pluma-20261123T223934Z (DEMO), -224043Z (duas plumas), -224230Z (Joinville).

### Estado da E4 (23/11/2026)
- `pluma.flow`: `passa_alta` (σ 12 px), `pixels_validos` (textura + variação temporal + ida e volta), `fluxo_textura`
  (Farnebäck, menos o deslocamento da câmera), `fluxo_lk` (2º estimador), `subida_por_altura`, `k_do_par`, `movimento`
  (pares a partir de cada quadro analisado), `extensao_ao_longo` + `tempo_renovacao` (τ = extensão ÷ velocidade).
- `pluma.janelas`: `n_efetivo`, `resumo_por_trecho`, `tendencia_por_trecho` (exige n efetivo >= 8 e duração >= 5 τ),
  `comparar_momentos`, `combinar` (inverso da variância + qui-quadrado), `resultado_geral`, `relatorio`, `concordancia`.
  `camera.ruido_registro` (limite superior pelo 2º diferença da trajetória do topo da chaminé).
- Notebook 02: nova seção A2 "Movimento por trecho" (tabela por trecho, diagnóstico Farnebäck × LK, câmera descontada,
  ruído do registro, figura, tendência da área com τ); célula 10 só com a comparação de dois momentos da área; parte B
  verifica a direção por trecho; parte C com tendência por trecho; vídeo com uma seta por pluma e a linha "fluxo".
  Config: seção `fluxo`. Saídas: fluxo_optico.csv, subida_por_altura.csv, movimento_por_trecho.csv, movimento.png.
- Experimento do par (decisão 2; `experimentos/e4_intervalo_par.py`), DEMO contra a verdade EXATA de cada par: Farnebäck
  −6,2% (par da análise) × −6,4% (curto); LK −1,6% × −2,3%. Escolhido `par: analise`, mas a diferença é menor que o erro da
  média (~1,4%). Um "+0,7%" relatado antes estava ERRADO (mediana de distribuição bimodal: no sintético a textura anda
  um número inteiro de px por quadro); está corrigido aqui, na metodologia e no registro de experimentos.
- Verificação:
  - Testes: 131 passaram (tests/test_movimento_e4.py: 11; test_saida_video: +1).
  - DEMO uma pluma (pluma-20261123T222755Z): lateral 2,36 ± 0,03 m/s contra 2,60 (−9,2%; LK −6,9%; antes 0,13 m/s);
    τ pelo fluxo 29 s contra L/U 32 s; K = 1,96 e IoU 0,89/0,86/0,85 (iguais).
  - DEMO duas plumas (pluma-20261123T222910Z): 2,36 e ~2,3 m/s (as duas plumas); K = 1,97 (igual).
  - Joinville (pluma-20261123T223055Z): câmera descontada ~24 px/s (trecho 0) e ~13 px/s (trecho 1), MAIOR que a
    fumaça; sem o desconto a subida no trecho 0 seria 18 ± 15 px/s, com ele 6,5 ± 2,3 por par. Subida (px/s na escala do
    1º trecho): trecho 0 = 6,5 ± 0,5 (LK 7,7: concordam); trecho 1 = 2,6 ± 0,4 (LK 1,0: DISCORDAM, z = −3, aviso no
    notebook). Combinação 4,3 ± 0,3 px/s ≈ 0,46 m/s ± 0,04 (estat.) ± 0,22 (escala 49%), marcada como só indicativa
    (trechos incompatíveis). Área: 394 ± 3 m² e 361 ± 7 m² (dois momentos, 11 s e zoom ×1,72 depois). Tendência da área:
    trecho 0 "amostra insuficiente", trecho 1 "inconclusivo" (2 s < 5 τ = 331 s); antes da regra o trecho 1 saía
    "aumentando +336%/min" (artefato). IoU fora das sementes 0,806 (igual).
- Limitações: os dois estimadores subestimam alguns % no DEMO; em Joinville o resultado depende do registro (ruído
  <= 1 px por quadro, já dentro da dispersão); só a translação no topo da chaminé é descontada (zoom e rotação no trecho
  desprezados); o trecho 1 tem 9 quadros e os estimadores discordam.

### Decisões do usuário para a E4 + E5 (23/11/2026)
1. Descontar o deslizamento da câmera subtraindo do vetor de fluxo o deslocamento do topo da chaminé já medido pelo
   registro (não é estabilização: a imagem não é deformada).
2. Testar no DEMO os dois intervalos de par do fluxo (pares curtos ~0,1 s a partir de cada quadro analisado x quadros
   analisados consecutivos) e ficar com o que acertar melhor U·|sen Δ| = 2,6 m/s; registrar a comparação.
3. Entre trechos: média ponderada pelo inverso da variância + teste de compatibilidade.
4. Vento observado: arquivo anual do INMET (guardar só a estação de Joinville em data/inmet/) e METAR do aeroporto SBJV
   como complemento.
5. Vídeo de saída: uma seta por pluma.
Restante do plano (aprovado): trechos como janelas independentes (sem reta nem interpolação entre trechos; só comparação
de dois momentos); fluxo só em pixels com textura e com teste ida e volta; 2º estimador por Lucas-Kanade; subida por
faixa de altura; ERA5 das horas 10, 11 e 12 UTC; verificação de direção por trecho. Critério de aceite: DEMO com erro
< 20% em relação a 2,6 m/s.
 Pendente fora das etapas: pesos do SAM 3 (`modelos/sam3.pt`,
com o usuário); código de super-resolução da professora (E5b).

### Fechamento da E3 (23/11/2026)
Teste do usuário no VS Code: o MP4 toca ao abrir o arquivo, mas o player de vídeo embutido no notebook NÃO toca (nem
o WebM VP9). Decisão: o notebook mostra um **GIF animado** dos quadros analisados (320 px de largura; acima de 150
quadros, 1 a cada k com a duração ajustada ao tempo real) e o caminho do MP4. O WebM deixou de ser gerado. Config:
`saida.gif_largura`, `saida.gif_max_quadros`; `saida.max_mb_notebook` vale para o GIF.

### Estado da E3 (23/11/2026)
Decisões do usuário (plano aprovado em 23/11/2026): (1) vídeo na taxa da análise (5 fps em Joinville); (2) `imageio-ffmpeg`
como alternativa ao ffmpeg do sistema (incluído em requirements.txt e pyproject); (3) detector (YOLO) em cada quadro
analisado no modo vídeo, com cache; (4) revisão de qualidade nesta etapa.
- `pluma.saida_video` (novo): `Sobreposicao` (plano e desenho de cada quadro; estados semente/propagado/quadro a quadro/
  sem máscara/descartado; caixa do detector ligada à pluma com >= 30% da máscara dentro dela, senão retângulo da máscara
  tracejado; caixa do detector sem pluma em cinza tracejado; cor fixa por ID; topo da chaminé; faixa de legenda ABAIXO da
  imagem; texto com PIL/DejaVu por causa dos acentos), `GravadorVideo` (ffmpeg, MP4 H.264 yuv420p +faststart),
  `caixas_por_quadro` (cache `caixas_detector.jsonl`), `caixas_modo_quadro`, `info_video`, `exibir_gif` (GIF como imagem,
  até `saida.max_mb_notebook`), `revisao_qualidade`, `escolher_quadros_revisao` e `figura_revisao`.
- Modo quadro: `frames_multi.jsonl` guarda `caixas` (todas as detecções); linhas antigas sem esse campo são refeitas.
- Config: seção `saida` (video, max_mb_notebook, frac_caixa_min, revisao_n, revisao_iou_anterior_min 0,5,
  revisao_salto_area_pct 30, revisao_iou_ref_min 0,6).
- Notebook 02: seção "Vídeo de saída e revisão de qualidade" (2 células) antes do registro; o registro guarda `saida_video`
  e `revisao_qualidade`. Saídas: saida_sobreposicao.mp4/.gif, estado_por_quadro.csv, revisao_qualidade.csv/.png.
- **O player de vídeo embutido no notebook não toca no VS Code** (testado pelo usuário com WebM VP9; H.264 também não, o
  Electron não tem esse codec): por isso o notebook mostra o GIF.
- Verificação (23/11/2026):
  - Testes: 119 passaram (tests/test_saida_video.py: 8; conferem h264/yuv420p, nº de quadros, moov antes de mdat e o
    GIF: nº de quadros, largura, duração e subamostragem).
  - Execuções após o travamento do computador (23/11/2026, noite): repo íntegro (git fsck), notebooks e configs válidos;
    suíte e os 3 casos rodados de novo com os mesmos números.
  - DEMO uma pluma (pluma-20261123T213846Z): 300 quadros a 1 fps, 640x546; K = 1,96; IoU 0,89/0,86/0,85 (igual);
    GIF 1,8 MB (1 a cada 2 quadros).
  - DEMO duas plumas (pluma-20261123T214013Z): 300 quadros, as duas com caixa do detector; K = 1,97 (igual); GIF 2,6 MB.
  - Joinville (pluma-20261123T214155Z): 71 quadros a 5 fps, 480x978 (faixa de 130 px); 2 semente, 28 propagado,
    41 descartado (4,0-12,3 s, câmera em movimento). Caixa do YOLO ligada à pluma em 7 de 30 quadros (as do 1º trecho
    cobrem o céu, como na E1, e aparecem com a confiança); nos outros 23, retângulo da máscara. IoU fora das sementes 0,806
    (igual). Revisão: nenhum quadro abaixo dos limites (IoU com o anterior >= 0,5; sem salto > 30%); grade com os 8 de
    menor IoU com o anterior. MP4 1,5 MB; GIF 6,0 MB (320x652, 71 quadros, 200 ms cada).
  - Quadros extraídos do MP4 conferidos a olho (cada estado, duas plumas, texto cabendo em 480 px).
- Fica para a E4: vetor de fluxo óptico no vídeo.

### Estado da E2 (23/11/2026, fechamento)
Decisões do usuário (plano aprovado em 23/11/2026): (1) config com lista `chamines` (a forma antiga `chamine` continua
aceita, como lista de um item; a 1ª é a principal); (2) partes B (vento/direção) e C (K) só na pluma principal nesta
etapa; (3) semente no MEIO do trecho por padrão (`segmentacao.semente_quadro: meio|inicio`).
- `pluma.plumas` (novo): identidade = chaminé de origem (máscara -> chaminé mais próxima até `raio_assoc_px` × zoom; topo de
  cada chaminé levado a cada quadro por `camera.register_frames(..., pontos=)`). Plumas sem chaminé (modo quadro): rastreio
  húngaro (1 − IoU + d/`dist_max_px`, sem atravessar lacunas > `max_gap_s`); fragmentos a ≤ `dist_fragmento_px` de uma
  pluma ficam fora da máscara; trilhas vistas em < `min_obs` quadros são "transitórias". Eventos (`eventos_plumas.csv`):
  fusao_na_saida, fragmento, transitoria, contato. IDs nunca são trocados. Parâmetros na seção `plumas` da config.
- Modo vídeo: uma semente por chaminé (`sementes.escolher_multi`), propagação multiobjeto do SAM 2 com ordem refeita pelo
  índice do objeto (o ultralytics descarta objetos vazios). Cliques por pluma: `f<quadro>_<id>.json`.
- Modo quadro: `detect_all` nos detectores; `video.process_segments` devolve (df, pastas, eventos); máscaras em
  `<cache>/plumas/f{q}_{id}.png`.
- DEMO de duas plumas: `config/demo_duas_plumas.yaml` (`demo.plumas_extras`; com uma pluma o vídeo é idêntico ao de antes).
- Notebook 02: tabela por pluma, eventos, partes B/C na principal. Notebook 05 adaptado à nova API.
- Verificação (23/11/2026):
  - Testes: 111 passaram (tests/test_plumas.py: 6; tests/test_sementes.py: 8).
  - DEMO uma pluma (pluma-20261123T175017Z): só C1, 300/300 quadros; K = 1,96; IoU 0,89/0,86/0,85 (igual a antes).
  - DEMO duas plumas (pluma-20261123T175105Z): principal e secundaria em 300/300 quadros; IoU de cada ID com a sua pluma
    verdadeira 0,74–0,95 e ~0 com a outra; K da principal 1,97; eventos: só fragmentos (49 e 19 quadros) e 7 transitórias
    de 1–2 quadros (nenhuma pluma espúria reportada).
  - Joinville, modo vídeo (pluma-20261123T175202Z): sementes automáticas no meio dos trechos (quadros 60 e 396) rejeitadas
    (SAM 3 sem pesos; detecção no 60 cobre 38% do quadro = céu; nada no 396) -> cliques nos quadros 0 e 378. C1 em todos os
    quadros; IoU fora das sementes 0,806 (48: 0,77; 96: 0,69; 420: 0,96), igual a antes. Notebook 05
    (seg-20261123T175808Z): SAM 2 vídeo 0,806, limiar 0,36, YOLO + SAM 2 0,237 (iguais). Cópias executadas dos notebooks
    nas pastas de resultados.
- Limitações: não há vídeo real com mais de uma pluma; o modo vídeo não descobre plumas novas (só as das chaminés da config);
  a semente no meio só ajuda quando há semente automática válida nesse quadro (em Joinville caiu nos cliques do início).

### Estado em 23/11/2026 (fim do dia)
- **Segmentação padrão = SAM 2 em modo vídeo** (`segmentacao.modo: video`), semente por trecho propagada para trás e
  para frente (`metodos_seg.process_segments_sam2video`). Semente (`pluma.sementes`): SAM 3 texto -> detecção no 1º quadro
  analisado do trecho -> cliques (`data/sementes/<vídeo>/f<quadro>.json`). Sementes automáticas validadas por área máxima e
  cobertura logo acima da chaminé, ambas na config (`semente_area_max` 0,35; `semente_cobertura_min` 0,3; `semente_raio_px` 8).
  Cada tentativa vai para o registro. 1 a 3 cliques não bastam em fumaça difusa (IoU 0,13-0,42); usuário manteve as cópias dos
  seus cliques completos dos quadros 0 e 378 em data/sementes/joinville_ure_2025-11-24/.
- **IoU × distância à semente**: results/comparacao_segmentacao/distancia-20261123T160744Z (tabela em docs/metodologia.md).
  Recomendação: semear no MEIO do trecho (média 0,80 contra 0,73 no início, sem clique a mais); re-semear em intervalo fixo
  não se justifica para trechos de poucos segundos (ganho de 0,09 num quadro, custo de cliques); para trechos longos,
  re-semear quando houver semente automática válida ou alarme de qualidade (dados insuficientes para fixar o intervalo).
  O experimento levou 57 min na CPU (~8 a 44 s por quadro, conforme a carga da máquina); agora grava cada semente ao terminar.
- **Coordenadas de Joinville** (estimadas no Google Maps/Street View (mar/2025), não medidas no local): chaminé -26,2434/-48,8969 ±20 m;
  câmera -26,2439/-48,8972 ±25 m; 63 m, rumo 28°. Incerteza por Monte Carlo (`geometry.position_monte_carlo`, ±r = erro
  radial de 1σ): eixo da câmera 24° ± 23°; escala 0,108 m/px, σ(log) 49%, IC95 0,037-0,25.
- Notebook 02 com Joinville em modo vídeo (pluma-20261123T171454Z; cópia executada em results/pluma-20261123T171454Z/
  02_joinville_executado.ipynb): máscara em 30/30 quadros (antes 23%); sementes = cliques (SAM 3 sem pesos, detecção vazia
  nos quadros 0 e 372); IoU fora das sementes 0,806 (48: 0,77; 96: 0,69; 420: 0,96); área ~390 m² (ordem de grandeza);
  U = 0,92 m/s, direção do vento mal definida (126°): K não calculado. A validação do notebook 02 agora exclui os
  quadros-semente da média.
- Testes: 103 passaram. DEMO igual (K = 1,96; IoU 0,89/0,86/0,85).
- Pendente: SAM 3 (pesos), vídeo de saída (E3), movimento com câmera na mão (E4).

**Decisão (23/11/2026, usuário): SAM 2 em modo vídeo é o padrão.** Notebook 05 (seg-20261123T154058Z), IoU médio
nos quadros 48/96/420: SAM 2 vídeo 0,806 (48: 0,77; 96: 0,69; 420: 0,96); limiar 0,36; YOLO + SAM 2 0,237.
Precisão do SAM 2 vídeo ~0,94 e recall 0,73-0,82: a máscara propagada ENCOLHE com o tempo, não vaza.

### Comparação de segmentação (adiantada da E2, 23/11/2026; decisão do usuário: opção (b) leve)
- `pluma.anotacao`: anotação por cliques (ipympl + ipywidgets; SAM 2 com a imagem codificada uma vez, ~0,07 s
  por clique). Testado com cliques simulados. Referências em data/referencia/joinville_ure_2025-11-24/.
- `pluma.metodos_seg`: SAM 2 vídeo (semente = referência; passo 3; ~6,5 s/quadro na CPU), SAM 3 texto
  (ultralytics 8.4.216 tem SAM3SemanticPredictor; faltam os pesos; exige também timm e o CLIP do ultralytics,
  instalados sozinhos na 1ª vez), limiar de escurecimento (referência).
- `pluma.comparacao`: IoU/precisão/recall; quadro-semente fora da média; falha de detecção = IoU 0.
- Notebook 05 testado de ponta a ponta com referências SUBSTITUTAS (descartadas). Diagnóstico da E1 copiado
  para results/comparacao_segmentacao/diagnostico_E1/ (results/ não é versionado).
- Testes: tests/test_segmentacao_e2.py (6).


### Estado da E1 (23/11/2026)
Feito (não commitado ainda):
- `config/exemplo.yaml` (Joinville) com fonte, horário 08:00 ± 1 h, trechos 0–4,0 s e 12,3–14,1 s (zoom 1,718
  medido), topo da chaminé (282, 450) no quadro 0, hipóteses (inclui recorte pela emissora). Coordenadas da
  chaminé PROVISÓRIAS (Rua dos Bororós, CEP 89239-290, OSM/Nominatim, ±1 km); câmera em branco.
  Endereço da URE: Rua dos Bororós, 890, Zona Industrial Norte (Parque Bororós/aterro). OSM tem polígonos de
  aterro em (-26,2441; -48,9009) e (-26,2474; -48,8955); o Overpass estava sobrecarregado, prédio da URE não achado.
- `geometry`: azimute em texto, declinação WMM2025 (pygeomag), eixo da câmera pelo rumo da chaminé,
  `camera_geometry` (cada número com a fonte). `camera.py`: movimento, trechos estáveis, zoom entre trechos,
  registro por quadro. `era5.py`: download com cache (chave de config/chaves.py); ERA5 de 24/11/2025 09–14 UTC
  em data/era5. `wind`: incerteza do horário. `diffusion.model_applicability`. `paths.load_dotenv`.
  Pesos do SAM em modelos/. Notebook 02 com trechos, registro por quadro, ERA5 automático e parte C condicionada.
- Testes: tests/test_entradas_e1.py (37). Suíte: 90 passaram. DEMO igual (K = 1,96; IoU 0,89/0,86/0,85).
- ERA5 em Joinville 11 UTC: 0,99 m/s a 100 m (0,42 a 10 m), de ~180°, direção mal definida (dispersão 126°
  entre células), tcc = 1, UR ~96%, camada limite ~290 m. Confirma pluma vertical: modelo de K não se aplica.

Bloqueios:
1. **Segmentação no vídeo de Joinville está errada**: YOLO (workflow Roboflow) detecta 7/30 quadros (23%) com caixas
   que cobrem quase toda a parte de cima; nos 5 quadros do 1º trecho o SAM 2 segmenta o CÉU (pluma vira
   buraco), com qualquer prompt testado (interior, centro, ponto acima da chaminé, + negativos). Medidas aparentes
   desses quadros não valem. O workflow não aceita mudar o limiar de confiança.
2. ~~Coordenadas da chaminé e da câmera~~ resolvido: estimadas no Google Maps/Street View (mar/2025), não medidas no local (ver "Estado em 23/11/2026").


### O que a E0 fez (23/11/2026)
- `src/pluma/paths.py`: raiz do projeto (PLUMA_ROOT > pacote editável > subir a partir do cwd). Notebooks 02, 03
  e 04 usam caminhos a partir da raiz; saídas agora em `results/` da raiz. `notebooks/results/` é resto do bug 2
  (pode ser apagado).
- `src/pluma/config.py` + `config/demo.yaml` + `config/meu_video.yaml` (modelo comentado com TODAS as entradas).
  Chave desconhecida ou opção inválida = erro. `modo: demo` explícito; vídeo ausente em `modo: video` = erro
  (não cai mais em DEMO sozinho). Hash da config no registro, calculado antes de resolver caminhos.
- Notebook escolhe a config pelo campo `CONFIG` (formulário do Colab) ou `PLUMA_CONFIG`. Colab sem editar código:
  `pluma-chamine.zip` em /content ou `REPO_URL`/Secret `PLUMA_REPO_URL`; se o import falhar após o pip, usa src/.
- Bug 1: cache em `results/cache/mascaras-<hash>`; hash de sha256 do vídeo + detector/pesos/prompt/fps/trecho;
  `identidade.json` conferido ao retomar; resume sem identidade = erro; máscaras órfãs apagadas; linha truncada
  do frames.jsonl tolerada.
- Bug 5: prompt `interior` (padrão) em `segmentation.segment_in_box`. Notebook 03 também usa.
- Bug 6: `flow.advection_series` em todos os pares (DEMO: 299 de 299). Usa a máscara do quadro ANTERIOR
  (o fluxo de Farnebäck está nas posições de g0; antes usava a do seguinte).
- Bug 7: incerteza do vento pela faixa do nível usado (`wind.wind_from_config`); `consistente` = <NA> no 1º
  quadro; figura do modelo usa o quadro da máscara (`video.read_frame`).
- Fábricas `segmentation.build_detector/build_segmenter`, `synthetic.from_config`. `config/chaves.py` no .gitignore.
- Testes: `tests/test_base_e0.py` (14). Suíte: 53 passaram. Notebook 02 em DEMO: K = 1,96 (verdade 2,0),
  IoU modelo 0,89/0,86/0,85, iguais a antes. Notebook 03 em DEMO roda. Notebook 04: só a preparação foi testada.

### Achados da E0 para etapas seguintes
- **E4:** velocidade aparente pelo fluxo no DEMO = 0,13 m/s contra U·|sen Δ| = 2,6 m/s. O núcleo da pluma
  sintética é saturado e sem textura (só a turbulência de 8% nas bordas se move), então a mediana na máscara
  dá ~0. Já era assim antes (o código antigo não guardava a saída). Na E4: medir o fluxo só em pixels com
  textura/gradiente (ou nas bordas) e validar contra U·|sen Δ| no sintético.

### Decisões do usuário (23/11/2026, após a E0)
- Chave do CDS fica em `config/chaves.py` (regra do CLAUDE.md), arquivo no .gitignore. ROBOFLOW_API_KEY por variável.
- Colab é OPCIONAL: manter o que funciona, não investir mais (E8 = só docs + teste local; Colab só se precisar de GPU).
- `notebooks/results/` apagada. Repositório git criado; commit d678f2c = E0.

## Situação do usuário
Ainda NÃO há vídeo próprio, coordenadas da câmera/chaminé, azimute nem data/hora.
Por isso o projeto precisa de um **caso de exemplo** (E1) que rode de ponta a ponta e possa
ser trocado pelos dados reais só mudando a configuração.

## O que está bom (manter)
- Física conferida à mão: `diffusion.py` (h(x)=sqrt((2K/U) x ln(L/x)), pico em L/e, constante da
  área, K = e U w²/(8L)) e `uncertainty.py` (K ∝ U·mpp·|sen Δ| para os três estimadores).
- Segue o guia: medidas aparentes x físicas (§7), sem deslocamento através de lacunas (§8),
  compatibilidade de direção não é causa (§9), divisão por grupo (§4), registro (§10).
- Tendência: Theil-Sen + bootstrap em blocos + exigência de duração >= 5 L/U.
- Avaliação do detector com negativos (nb 04) e da SR contra bicúbico (nb 03).
- Convenções u/v e "para/de onde" testadas; local -> UTC; chave só por Secrets/variável.
- DEMO recupera K = 1,96 (verdade 2,0), IoU modelo x observado 0,85-0,89.

## Bugs encontrados
1. **Cache de máscaras sem identidade do vídeo** (`results/masks_cache`, `resume=True`, chave = nº
   do quadro): ao trocar de vídeo, reaproveita máscaras do DEMO. O mais grave.
2. **Caminhos relativos ao diretório de execução**: localmente o notebook roda em `notebooks/`, então
   `data/pluma.mp4` vira `notebooks/data/pluma.mp4` e cai em DEMO sem avisar; no Colab o cwd é a raiz.
3. **Colab exige editar código**: clone com `SEU_USUARIO/SEU_REPO`; parâmetros em célula de código.
4. **Só uma pluma por quadro** (`segmentation.py:56` e `:73`, detecção de maior confiança).
5. **Ponto positivo no centro da caixa** (`video.py:57`): em pluma inclinada/curva cai no céu.
6. **Fluxo óptico só nos 41 primeiros quadros amostrados** (nb 02, célula 11).
7. Menores: `REL_U` usa a faixa de 10 m mesmo com nível de 100 m; `consistente` = False no 1º quadro
   (NaN >= 0,3); figura do modelo sobrepõe máscara do quadro do meio ao 1º quadro.
8. **Incerteza de K incompleta**: só ± sistemático; `K_se` do ajuste descartado; dispersão entre
   quadros não combinada.

## O que falta (saídas do CLAUDE.md)
- 1 Vídeo com caixa + máscara: não existe.
- 3 Movimento: fluxo óptico só no início.
- 4 K: incerteza incompleta.
- 5 Mapa folium: não existe (`folium` nem está nas dependências).
- 6 Direção x ERA5: existe em tabela; falta no mapa e ao longo do tempo.
- Entradas: ERA5 só lê netCDF já baixado (cdsapi instalado, não usado); declinação manual;
  azimute só numérico; sem arquivo de configuração.

Atenção ao guia: K e mapa não estão no PDF; o §8 exige que trajetória/área prevista seja rotulada
como **estimativa de modelo**. A câmera mede só a abertura VERTICAL: a largura horizontal no mapa
exige hipótese extra (K_h = K_v, ou σy de Briggs), documentada em `docs/metodologia.md`.

## Plano
Cada etapa termina com `pytest` e o notebook 02 em DEMO (regra do CLAUDE.md).

- **E0 Base.** Cache identificado por hash do vídeo + configuração; caminhos a partir da raiz do
  projeto (local e Colab); `config/*.yaml` com TODAS as entradas (vídeo, lat/lon, azimute, data/hora,
  fuso, vento, escala, opcionais) e notebooks só lendo a config; corrigir bugs 5-7; aviso claro
  quando cair em DEMO.
- **E1 Caso de exemplo + entradas geográficas.**
  - `config/exemplo.yaml`: caso público usado até existirem os dados próprios. Critérios: licença
    livre (preferir Wikimedia Commons), data e HORA conhecidas, chaminé identificável no mapa
    (coordenadas), posição da câmera dedutível. Com câmera e chaminé conhecidas, o azimute sai do
    rumo câmera->chaminé (`geometry.initial_bearing`), sem bússola.
  - **Candidato escolhido (a confirmar):** URE Joinville Ambiental (usina de recuperação energética,
    Joinville-SC). Vídeo de redes sociais com fumaça escura na chaminé, gravado por volta das 8h de
    segunda-feira 24/11/2025 (hora local, UTC-3) segundo NSC Total:
    https://www.nsctotal.com.br/?p=7735245 . Fazer: obter o vídeo (redes sociais/NSC), achar o
    endereço e as coordenadas da chaminé (mapa/Street View), deduzir a posição da câmera pelos
    marcos visíveis (se não der, registrar como hipótese com incerteza), ERA5 de 24/11/2025 10-12 UTC
    (interpolar; o horário 'por volta das 8h' entra como incerteza de ±1 h).
    Obter o vídeo: o usuário baixa manualmente e salva em `data/` (não versionado). Download
    automático de redes sociais (ex.: yt-dlp) só se o usuário pedir. A config aceita caminho local;
    para URL direta de arquivo, baixar e guardar com hash no registro.
    Direitos: vídeo de terceiros, uso só acadêmico e privado; NÃO versionar no repositório público.
  - **Vídeo obtido (23/11/2026):** `data/joinville_ure_2025-11-24.mp4` (desde a E0 o nome não importa:
    o vídeo é escolhido em `video.arquivo` da config). Origem: YouTube do NSC Total
    (https://www.youtube.com/watch?v=YtEJyJgVzCc, publicado em 25/11/2025). 14,1 s, 30 fps,
    480x848 VERTICAL. Amostra de quadros em `data/_amostra_quadros.jpg`. Observado:
    - câmera NA MÃO, com panorâmica e ZOOM no meio do vídeo -> escala (m/px) muda por quadro;
      subtração de fundo não serve; o fluxo óptico mistura movimento da câmera com o da fumaça.
      Resolvido analisando só os trechos sem zoom (detecção automática) com registro por quadro do topo da
      chaminé e do zoom; quadros descartados registrados. Estabilização completa NÃO será feita (decisão com a
      professora, 23/11/2026: o projeto recomenda câmera parada).
    - fumaça cinza-escura contra céu NUBLADO cinza: bordas de baixo contraste.
    - pluma sobe quase VERTICAL e se espalha (vento fraco): o modelo de pluma esbelta (U >= 1 m/s,
      vento perpendicular à visada) provavelmente NÃO se aplica; K será no máximo ordem de
      grandeza, e 14 s << 5 L/U deixa a tendência 'inconclusiva'. Dizer isso no relatório.
    - pistas para localizar a câmera: estrada de cascalho subindo até o portão, cerca, placa da URE.
    - serve bem para: detecção, segmentação, vídeo com sobreposição, medidas aparentes.
  - Plano B se não houver vídeo adequado: **cenário semi-real** = coordenadas reais de uma chaminé
    conhecida + ERA5 real de uma data/hora escolhida + vídeo sintético gerado COM esse vento. Testa a
    cadeia inteira (ERA5, geometria, K, mapa) com verdade conhecida.
  - `config/meu_video.yaml`: modelo vazio para os dados do usuário.
  - Azimute em texto ("36° a partir do norte", magnético ou verdadeiro); declinação automática (WMM)
    com opção manual; data/hora local -> UTC.
- **E2 Várias plumas.** Todas as detecções; rastreio com ID (IoU + centroide,
  `scipy.optimize.linear_sum_assignment`). Comparar SAM 2 quadro a quadro x modo vídeo do SAM 2
  pelo IoU nas máscaras manuais e justificar a escolha.
- **E3 Vídeo de saída** com caixa, máscara, ID e vetor de fluxo (H.264, toca no navegador/Colab). FEITA (o vetor de
  fluxo ficou para a E4).
  - Exibir DENTRO do notebook: GIF animado (o player de vídeo embutido não toca no VS Code).
  - Revisão de qualidade: grade com os piores quadros (sem detecção, IoU baixo com o anterior,
    salto de área) e, se houver máscaras manuais, IoU por quadro. A máscara é proposta a revisar (§7).
  - Se a detecção falhar no vídeo de exemplo (YOLO treinado em outras imagens), registrar a taxa
    de falha e anotar quadros para re-treinar no notebook 04; não esconder quadros ruins.
- **E4 + E5 Movimento por trecho e vento** (plano a apresentar e aprovar). Sem estabilização nem correção de zoom além do
  que existe (decisão com a professora). Pontos pedidos pelo usuário (23/11/2026):
  - Trechos como JANELAS INDEPENDENTES: tendência, velocidade, fluxo e K calculados DENTRO de cada trecho; entre trechos,
    só comparação de dois momentos (diferença com incerteza, intervalo de tempo e diferença de zoom), nunca reta nem
    interpolação (§8). Hoje `dif.trend_summary` (células 10 e 16 do notebook 02) ajusta UMA reta sobre os dois trechos.
    Resultado geral: valores por trecho + uma combinação declarada.
  - Corrigir a velocidade do fluxo óptico (a mediana dentro da máscara dá ~0); em Joinville, priorizar a velocidade
    VERTICAL aparente de subida, por trecho.
  - Vetor de fluxo no vídeo de saída.
  - E5: vento ERA5 das horas vizinhas (10, 11, 12 UTC) para a incerteza do ±1 h e, se possível, comparação com a estação
    do INMET mais próxima de Joinville naquele dia. (Download ERA5 com cache já existe desde a E1: `pluma.era5`.)
- **E3b Detector.** Comparar no notebook 05: YOLO atual, 1 ou 2 modelos públicos de fumaça do Roboflow Universe
  (escolhidos com o usuário) e o SAM 3 (se a memória permitir).
- **E5b Super-resolução.** Integrar ao pipeline (código da professora, que o usuário vai passar, ou modelo público a
  combinar), aplicada à região em volta da pluma; avaliar no notebook 03 com Joinville.
- **E5c Opacidade (Beer-Lambert).** Mapa τ = −ln T, com T = I/I_céu e o fundo de céu estimado em volta da pluma, no
  original, no bicúbico e na super-resolução. Teste de conservação: a soma de τ sobre a pluma (em área física) deve ser
  a mesma nas três versões; se a SR a alterar, ela está inventando e não vale. Avaliar a opacidade como semente
  automática do SAM 2.
- **E6 K pelos perfis de opacidade** (largura σ por altura) em vez da borda visível; para pluma vertical, a velocidade de
  subida da E4 converte altura em tempo (hipótese documentada). Monte Carlo sobre U, escala, Δ, ajuste e dispersão entre
  quadros -> IC por pluma. Limitações a registrar: gama da câmera, exposição automática, compressão do vídeo, céu não
  uniforme e plumas brancas (espalhamento).
- **E7 Mapa folium**: câmera, cone de visão, chaminé (dada ou estimada no raio da visada com faixa
  de incerteza), seta do vento ERA5, direção observada, área afetada rotulada como modelo.
- **E8** `docs/metodologia.md`, README. Teste no Colab é opcional (o usuário trabalha no VS Code).

## Notas de ambiente
- `.venv` usa Python 3.13 (Debian). Rodar sempre `.venv/bin/python -m pytest` e
  `.venv/bin/python -m jupyter nbconvert --execute` a partir de `pluma-chamine/`.
- Saídas do DEMO atual estão em `notebooks/results/` (consequência do bug 2).
