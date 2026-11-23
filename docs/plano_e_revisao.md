# Revisão do código beta e plano de trabalho

Criado em 2026-11-23 a partir de uma revisão completa de `../modelagem_computacional-5.pdf`,
`src/pluma`, `tests/` e `notebooks/`. **Este arquivo é a memória do projeto entre sessões:**
atualize a seção "Estado" ao fim de cada etapa.

## Estado
- [x] E0 Base corrigida (23/11/2026)
- [x] E1 Caso de exemplo + entradas geográficas (23/11/2026; coordenadas estimadas no Google Maps/Street View (mar/2025), não medidas no local; segmentação resolvida na E2)
- [x] E2 Várias plumas e rastreio (23/11/2026; SAM 2 em vídeo como padrão, IDs por chaminé; sem vídeo real com 2+ plumas, verificado no DEMO de duas plumas)
- [ ] E3 Vídeo de saída com sobreposição
- [ ] E4 Movimento
- [ ] E5 ERA5 via cdsapi
- [ ] E6 K com incerteza completa
- [ ] E7 Mapa folium
- [ ] E8 Documentação (Colab opcional)

Próximo passo: E3 (vídeo de saída com caixa, máscara e ID de cada pluma). Pendente fora das etapas: pesos do SAM 3
(`modelos/sam3.pt`, com o usuário).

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
      Precisa: estabilização (ORB/SIFT + homografia RANSAC fora da máscara da pluma, usando o
      prédio) e escala por quadro a partir de uma referência fixa (topo da chaminé/prédio), ou
      analisar só trechos sem zoom. Registrar os quadros descartados.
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
- **E3 Vídeo de saída** com caixa, máscara, ID e vetor de fluxo (H.264, toca no navegador/Colab).
  - Exibir o vídeo DENTRO do notebook (player HTML5), localmente no VS Code e no Colab.
  - Revisão de qualidade: grade com os piores quadros (sem detecção, IoU baixo com o anterior,
    salto de área) e, se houver máscaras manuais, IoU por quadro. A máscara é proposta a revisar (§7).
  - Se a detecção falhar no vídeo de exemplo (YOLO treinado em outras imagens), registrar a taxa
    de falha e anotar quadros para re-treinar no notebook 04; não esconder quadros ruins.
- **E4 Movimento** (descontar o movimento da câmera; ver vídeo de Joinville): fluxo óptico no vídeo inteiro, velocidade aparente, tendência da área; CSV por pluma.
- **E5 ERA5 via cdsapi** (o código atual NÃO usa a conta: só lê um netCDF baixado à mão;
  o usuário JÁ TEM conta e chave): download e cache (u10, v10, u100, v100, t2m, d2m, sp, blh) no ponto e
  hora; vento manual como alternativa. ERA5 tem ~5 dias de atraso. Precisa de conta gratuita no
  Copernicus CDS e aceite da licença do conjunto. Chave em `config/chaves.py` (decisão do usuário,
  ver CLAUDE.md), com `~/.cdsapirc` ou variável de ambiente como alternativas.
- **E6 K**: Monte Carlo sobre U, escala, Δ, erro do ajuste e dispersão entre quadros -> IC por pluma.
- **E7 Mapa folium**: câmera, cone de visão, chaminé (dada ou estimada no raio da visada com faixa
  de incerteza), seta do vento ERA5, direção observada, área afetada rotulada como modelo.
- **E8** `docs/metodologia.md`, README. Teste no Colab é opcional (o usuário trabalha no VS Code).

## Notas de ambiente
- `.venv` usa Python 3.13 (Debian). Rodar sempre `.venv/bin/python -m pytest` e
  `.venv/bin/python -m jupyter nbconvert --execute` a partir de `pluma-chamine/`.
- Saídas do DEMO atual estão em `notebooks/results/` (consequência do bug 2).
