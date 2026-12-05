# Metodologia

Tudo o que depende de metros usa uma escala calibrada (m/px). Sem ela, o projeto reporta **medidas aparentes** (pixels e proporção da imagem), como pede o guia.

## 0. O que é considerado pluma (guia §1)

**Pluma** = a região de fumaça ou vapor **visível e contínua a partir da saída de uma fonte conhecida** (chaminé ou torre), enquanto se distingue do fundo no quadro.
- **Entra:** fumaça escura (combustão, Joinville) e vapor branco condensado (Moorburg, se vier da torre ou de gases úmidos); o núcleo denso e a parte difusa cinza ainda distinguível do céu; a pluma deitada pelo vento e a que sobe na vertical; a pluma parcialmente encoberta.
- **Não entra:** pedaços soltos que o limiar separou do corpo da pluma (registrados como "fragmento", fora da máscara); nuvens, neblina, névoa, céu claro/escuro, vapor de outra fonte não declarada, reflexos e sombras. Nuvens e neblina são os **exemplos negativos** do §3.1, usados para medir falsos positivos.
- **Variações visuais incluídas:** iluminação (céu nublado e ensolarado), distância e zoom (pluma de dezenas a milhares de pixels), contraste baixo (fumaça cinza sobre céu cinza), fundo de céu com nuvens cúmulos.
- **Limite da definição:** a borda é um limiar de visibilidade, não de concentração; plumas brancas (vapor) são mais claras que o céu, e nelas a opacidade por Beer-Lambert não vale (ver E5c). Cada pluma pertence à chaminé de onde sai (identidade, E2); várias plumas da mesma fonte que se tocam contam como uma.

## 1. Vento

$u$ (leste) e $v$ (norte), em m/s:

$$U=\sqrt{u^2+v^2},\qquad \theta_{\text{para}}=\operatorname{atan2}(u,v)\bmod 360^\circ,\qquad \theta_{\text{de}}=\theta_{\text{para}}+180^\circ$$

Conferência: $u>0,v=0$ → sopra **para leste** (90°), vem de 270°. O ERA5 fornece o vento a 10 m e a 100 m; para a altura do topo da chaminé usa-se lei de potência $U(z)=U_{ref}(z/z_{ref})^p$ (expoentes EPA ISC3 por classe de estabilidade) ou o nível de 100 m. O ERA5 é uma média de grade (~28 km, horária): não descreve o microambiente. O notebook 02 reporta a dispersão do vento entre as 4 células vizinhas e a usa na incerteza. Horários: o vídeo é local, o ERA5 é UTC (`wind.local_to_utc`).

**Horas vizinhas e vento observado (E5).**
- **ERA5 nas horas cheias vizinhas** (hora do vídeo ± 1 h; Joinville: 10, 11 e 12 UTC, `wind.era5_horas`). A faixa de velocidade e a dispersão de direção entre as horas representam a incerteza do horário ("por volta das 8h"). Em Joinville, a 100 m: 2,09 → 0,92 → 1,10 m/s, vindo de 165° → 179° → 220°.
- **Estações** (`pluma.observado`):
  - estação automática do INMET, pelo arquivo anual de dados históricos (só a estação é guardada em `data/inmet/`; o ZIP é apagado);
  - METAR do aeroporto, pelo Iowa Environmental Mesonet (`data/metar/`).
  - Joinville: **não há estação do INMET chamada "Joinville" no arquivo de 2025**. A mais próxima com dados é a A851 Itapoá (31 km, litoral, 6 m); as outras ficam a 67 km ou mais, na serra ou em outra bacia. O METAR é do SBJV (aeroporto de Joinville, 10 km da URE).
- **Comparação equivalente**: o observado (10 m) é comparado com o ERA5 a 10 m **no local da estação**, não no da chaminé.
- **Calmo**: abaixo de 0,5 m/s (~1 kt, limiar de anemômetro) a direção medida não tem sentido e é ignorada. O METAR também arredonda em nós (1 kt ≈ 0,5 m/s).
- **Resultado em Joinville (24/11/2025, 10–12 UTC)**:
  - vento fraco e variável nas duas estações (INMET 0,0–1,2 m/s; SBJV calmo, depois 1,5 m/s de 220° e de 150°);
  - chuva fraca, névoa e teto de 400 pés no METAR, coerente com tcc = 1 e umidade de 97%;
  - correção (noite de 24/11/2026): a regra de calmaria vale para as DUAS fontes. Dos 6 pares estação × hora, só **1** tem vento ≥ 0,5 m/s na estação E no ERA5 a 10 m (INMET, 12 UTC: diferença de direção −166°); nos outros, uma das duas está em calmaria (o ERA5 dava 0,3–0,4 m/s em várias horas). Não dá para dizer que o ERA5 "erra a direção": os dados mostram que o vento estava fraco e variável demais para comparar direções. Diferença de velocidade: até ~1,5 m/s.
  - Com vento tão fraco, a direção do ERA5 não representa o local. Isso confirma o aviso de "direção mal definida" (dispersão de 126° entre células) e reforça que a parte C não se aplica nesse caso.
- **Direção observada no vídeo × estações**: o lado esperado na imagem é calculado pelo vento de cada estação na hora do vídeo e comparado com o fluxo lateral de cada trecho. Com o SBJV às 11 UTC (de 220°) o esperado é "direita": o trecho 0 bate e o trecho 1 sai oposto. Mas |sen Δ| = 0,27, quase na linha de visada, então o lado esperado é pouco definido, e o vento observado varia de hora em hora.

## 2. Geometria câmera-vento

- **Declinação magnética:** a bússola dá norte magnético; o ERA5 usa norte verdadeiro. $\theta_{verd}=\theta_{mag}+D$ (leste positivo). No Sudeste do Brasil $D$ é da ordem de −20°: ignorar isso erra Δ em ~20°. Calcule o valor exato (NOAA WMM ou Observatório Nacional).
- **Ângulo vento-visada:** $\Delta=\theta_{vento}-\theta_{câmera}$. O deslocamento horizontal visível é $U|\sin\Delta|$; a componente $U\cos\Delta$ (ao longo da visada) não aparece. Comprimento real $=$ comprimento na imagem $/|\sin\Delta|$. Se $|\sin\Delta|<0{,}26$ (Δ < 15° da visada) o código avisa.
- **Escala:** $m/px = H_{chaminé}/h_{px}$ (preferida), ou $2d\tan(\mathrm{HFOV}/2)/W_{px}$ com a focal equivalente 35 mm. Vale no plano da pluma; se ela se afasta da câmera, a escala varia (`geometry.scale_drift`).
- **Consistência:** o lado para onde a pluma vai na imagem deve concordar com o sinal de Δ; se não, revisar azimute, declinação ou $u,v$.

## 2a. Direção: quando afirmar e quando dizer "inconclusivo" (F7 da noite; `pluma.direcao`)

- **Lado observado** (fluxo lateral por trecho, E4): só é afirmado se |v| > 2 × erro padrão **e** Farnebäck e Lucas-Kanade concordam no sinal (e o LK também é significativo); senão "inconclusivo". Joinville: trecho 0 "direita" (+1,7 ± 0,6 px/s; LK +3,0); trecho 1 inconclusivo. Moorburg: "esquerda" (−11,0 ± 0,5; LK −12,1).
- **Lado esperado** pelo vento (ERA5 ou estação): "inconclusivo" se o vento é **calmo** (< 0,5 m/s, também para o ERA5) ou se o intervalo Δ ± 2σ (σ² = σ²_direção do vento + σ²_rumo da câmera) cruza 0° ou 180°, isto é, vento quase na linha de visada. Joinville com ERA5: Δ = −25° ± 2×128° → inconclusivo. Com o METAR SBJV às 11 UTC (de 220°, σ 15°): também inconclusivo.
- **Comparação**: "compatível", "oposto" ou "inconclusivo" (se um dos dois lados é inconclusivo).
- **Rumo da câmera por ressecção** (`ressecao_rumo`): eixo = rumo câmera→marco − atan((x − cx)/f), com Monte Carlo em pixel, HFOV e **posição da câmera**. Moorburg (1 marco, a torre 490 a 260 m): **150,6° ± 8,0°**; sem a incerteza da posição (±50 m) seriam ±1°, um número enganoso.
- **Direção da pluma em graus a partir do vídeo** (`azimute_pluma`, SUBSTITUÍDO em 24/11/2026 pela estimativa 3D da seção 2d, que não exige `topo_m` e trata a subida da pluma): os pixels da parte distante da pluma são projetados num plano horizontal na altura do topo da chaminé, com a câmera na origem e a fonte na distância e no rumo do seu pixel. O azimute é fonte → centroide projetado, com Monte Carlo em rumo, HFOV, inclinação (±2°) e altura (±30%).
  - **Hipótese:** pluma deitada (plano horizontal). Em pluma vertical ou indo na linha de visada a dispersão passa de 60° e o resultado sai "inconclusivo".
  - **Moorburg** (distância da chaminé NÃO medida, altura 137 m suposta): **~129–138° ± 10–14° se a chaminé está a 230–330 m; ~74–124° ± 18–33° se a 1 km**. A distância desconhecida domina; sem data não há vento para comparar.
  - **Joinville:** não calculado, porque falta a altura do topo da chaminé (`chamine.topo_m`) e a pluma sobe quase na vertical.
- **ERA5 (§9):** nível de 100 m para a pluma (o 10 m também é registrado), temperatura, umidade (do ponto de orvalho) e **precipitação** (pedido separado, `era5.fetch_extra`; Joinville 10/11/12 UTC: 7,1 / 8,3 / 6,7 mm/h na célula; INMET Itapoá 2 mm às 11 UTC; METAR "chuva fraca"). O CDS devolve ZIP quando o pedido mistura variáveis instantâneas e acumuladas; o leitor trata isso.

## 2b. Entradas geográficas, câmera na mão e escala (E1)

- **Azimute em texto** (`geometry.parse_azimuth`): "36° a partir do norte", "36 graus magnético", pontos cardeais ("NE", "SSO") e rumos de quadrante ("N36E"). **Declinação** automática pelo WMM2025 (`geometry.magnetic_declination`, pacote `pygeomag`; conferida com os valores oficiais de teste da NOAA; em Joinville, nov/2025: D ≈ −20,3°).
- **Sem bússola** (`azimute_graus: rumo_chamine`): com as coordenadas da câmera e da chaminé, o eixo da câmera é o rumo câmera→chaminé corrigido pela coluna da chaminé no quadro (câmera pinhole: $\theta_{eixo}=\theta_{alvo}-\arctan[(x-W/2)/(W/2)\cdot\tan(\mathrm{HFOV}/2)]$). Dá norte verdadeiro direto; σ do azimute ≈ arctan(σ_posição/distância).
- **Câmera na mão** (`pluma.camera`): o movimento é medido no fundo fixo (SIFT + RANSAC, similaridade = escala, rotação e translação, na parte de baixo do quadro, longe da fumaça). Só entram **trechos sem zoom**. O zoom de cada trecho em relação ao 1º corrige a escala (m/px do trecho = m/px do 1º ÷ zoom). Mesmo nos trechos "parados" a câmera escorrega: **cada quadro** é registrado no 1º para saber onde está o topo da chaminé (em Joinville a chaminé anda até 63 px em 4 s). Quadros fora dos trechos ficam registrados como descartados.
- **Topo da chaminé marcado pelo usuário** (`pluma.topo_interativo`, 05/12/2026): o topo é estimado sozinho (região persistente da fumaça, conferida pelo movimento); se a estimativa falha ou os dois métodos discordam (INCERTO), `pluma.rodar` abre o 1º quadro do 1º trecho numa janela (ou um widget no notebook 00) e o usuário clica onde a fumaça SAI. O ponto vai para `data/sementes/<vídeo>/topo.json` (data, "marcado pelo usuário", sha256 do vídeo, resolução e quadro) e para a config EFETIVA; o arquivo do usuário não muda. Ele só é reaproveitado se o vídeo, a resolução e o 1º quadro do 1º trecho forem os mesmos (trechos recalculados de outro jeito invalidam o ponto). Hipótese: o ponto marcado é exato até ~1 px no quadro de referência; o erro do clique não entra no Monte Carlo da direção (é pequeno perto do erro do rumo e do HFOV).
- **Opacidade com fonte luminosa (tocha):** o céu da semente por opacidade é o envelope superior do brilho numa janela de 35% da largura; uma chama no quadro infla esse céu e o τ fica alto no céu limpo (Revap: τ ≈ 0,35 no céu, 69% do quadro acima de 0,25). Para tocha, a semente vem do SAM 3 ou de cliques, não da opacidade.
- **Recomendação do projeto** (decisão com a professora, 23/11/2026): gravar com a câmera parada ou com pouco movimento. O código detecta sozinho os trechos estáveis e descarta só os movimentos bruscos. **Não** há estabilização do vídeo nem correção de zoom além do registro acima. Por isso, o que se mede dentro de um trecho supõe câmera parada nele. O vídeo de Joinville é analisado inteiro, sem corte.
- **Escala por campo de visão:** m/px = 2·d·tan(HFOV/2)/W, com d = distância câmera→chaminé (horizontal) e HFOV da focal equivalente. Vale no plano vertical da chaminé. Incerteza = campo de visão/recorte (config, 30% no exemplo) ⊕ σ_posição/d.
- **Incerteza das posições por Monte Carlo** (`geometry.position_monte_carlo`, usada por `camera_geometry`): quando câmera e chaminé estão próximas, o erro de posição é da ordem da distância e a linearização (σ_rumo ≈ σ/d) falha. A distância não pode ficar negativa, e o ruído a puxa para cima. Sorteiam-se as duas posições ("±r m" lido como erro radial de 1σ, r/√2 por eixo). Saem a mediana, o σ (circular para ângulos; do logaritmo para distância e escala) e o IC95 do rumo, do eixo da câmera, da distância e da escala; o fator de campo de visão/recorte entra como lognormal. Joinville (câmera ±25 m, chaminé ±20 m, 63 m): rumo 28° ± 23°, eixo da câmera 24° ± 23°, distância σ(log) 38%, escala 0,108 m/px com σ(log) 49% e IC95 0,037–0,25 m/px.
- **Hipótese de recorte (vídeo de emissora):** se o vídeo foi recortado por um fator c ≥ 1, o HFOV real é ~HFOV/c e a escala real é m/px/c: o erro é **assimétrico** (a escala só pode estar superestimada). Registrado em `metadados.hipoteses`.
- **Horário incerto:** o vento ERA5 é lido em t e em t ± incerteza; a meia-faixa de velocidade e direção entra nas incertezas (`wind.wind_from_config`).

## 2c. Quando o modelo de difusão NÃO se aplica

`diffusion.model_applicability`: o K do modelo de pluma esbelta só é calculado se U ≥ 1 m/s, |sen Δ| ≥ 0,26 e o eixo da pluma na imagem estiver a ≤ 30° da horizontal. Fora disso (vento fraco, pluma subindo pelo empuxo) o K não é calculado: um número sem sentido físico seria pior que nenhum. Ficam as medidas aparentes e as dimensões projetadas no plano da chaminé.

## 2d. Direção da fumaça em 3D: (a) imagem, (b) câmera, (c) azimute, (d) alcance (24/11/2026; `pluma.direcao.estimar_direcao`)

Saída sempre na forma **melhor estimativa ± margem** (ex.: "135° ± 12°, SE"). "Inconclusivo" só quando os dados não
permitem decidir, com o motivo e o que fazer no próximo vídeo. Tudo vai para o `relatorio.md` (seção 5), para a faixa do
vídeo de saída (uma linha) e para o mapa (seta a partir da chaminé, com o comprimento do alcance observado e um leque de ±1σ).

**Convenções (conferidas pelo teste C com verdade conhecida):**
- Azimutes em graus a partir do norte VERDADEIRO, sentido horário, "para onde vai". O rumo da bússola é magnético: $\theta_{verd}=\theta_{mag}+D$, D leste positivo. Se a declinação falta, o comando a calcula pelo WMM2025 com a posição da câmera.
- Eixos do mundo: E (leste), N (norte), Z (para cima), câmera na origem. Câmera pinhole sem rolagem; imagem com x para a direita e y para baixo; $f=(W/2)/\tan(\mathrm{HFOV}/2)$.
- Raio do pixel (x, y) para eixo α e inclinação p: $d = F + r_x R + u_y U_p$, com $r_x=(x-W/2)/f$, $u_y=(H/2-y)/f$, $F=(\sin\alpha\cos p,\cos\alpha\cos p,\sin p)$, $R=(\cos\alpha,-\sin\alpha,0)$ e $U_p=(-\sin\alpha\sin p,-\cos\alpha\sin p,\cos p)$.
- ψ = direção da fumaça − rumo câmera→chaminé. ψ > 0 significa para a direita da visada; |ψ| < 90° significa afastando-se. "Direita na imagem" equivale a "direita da linha câmera→chaminé" (sen ψ > 0), sem depender da geometria.

**Modelo:**
1. **Topo da chaminé S fixo no mundo.** O rumo de S é o eixo mais a coluna do topo no quadro de referência. A distância horizontal D vem das coordenadas, de `distancia_camera_m` ou de `distancia_faixa_m` (log-uniforme); sem nenhuma delas, usa-se 50–2000 m só para os ângulos. A altura é $S_z = D\tan(\text{elevação do topo})$.
2. **Inclinação da câmera** (método informado no relatório), em ordem de preferência:
   - pela **base** da chaminé: a linha do chão sob ela fica a −`altura_solo_m` da câmera (±max(3 m, 3% D) de desnível). Topo e base juntos: a inclinação se cancela na altura da chaminé.
   - por `chamine.topo_m`;
   - por `camera.inclinacao_graus`;
   - só sem nenhum desses, pela hipótese **0° ± 5°**.
   A base é estimada sozinha (`fonte_auto.estimar_base`) quando aparece. Ela é aceita só se a cor da chaminé continua do topo até a linha do chão (≥ 60% das linhas), se a faixa acima dessa linha não parece chão e se 4 dos 6 quadros concordam. Chaminé escondida atrás de prédio (Joinville) é recusada: melhor sem base que com base errada.
3. **Deriva e zoom.** Em cada quadro, o eixo e a inclinação são os que põem S no pixel registrado do topo, com f × zoom.
4. **Ponto da pluma.** Usa-se a mediana dos 25% de pixels da máscara mais longe do topo na imagem. A incerteza desse ponto é 0,5 × a largura da parte distante, perpendicular à direção: uma pluma larga e curta tem direção mal definida.
5. **Subida da pluma.** O ponto P = raio ∩ cone de subida $P_z-S_z=\tan\beta\,|P_{xy}-S_{xy}|$, com β uniforme em [`direcao.subida_min_graus`, `subida_max_graus`] = [0°, 30°]. Uma câmera só **não separa "subir" de "vir na direção da câmera"**: os dois fazem a fumaça subir na imagem, e a faixa de β vira incerteza.
   - Sorteios sem solução (β incompatível com o raio observado) são descartados, como numa amostragem por rejeição.
   - Se menos de 5% dos sorteios fecham, é **inconsistência** das entradas: por exemplo, fumaça abaixo do horizonte com o topo acima da câmera.
   - Com duas soluções (o raio corta o cone na frente e atrás), uma é sorteada.
6. **Monte Carlo** (4000 sorteios) em rumo, HFOV, distância, inclinação (ou base/topo_m), altura da câmera, β e quadro. O quadro é sorteado entre até 15 quadros com máscara espalhados pelos trechos: a variação do vento entre quadros entra na margem.

**Decisões:**
- **(a) Na imagem** (esquerda/direita, subindo/descendo): pelo fluxo óptico (Farnebäck e Lucas-Kanade precisam concordar, |v| > 2σ), conferido pela forma da máscara. Se o fluxo e a forma estão decididos e discordam, é inconclusivo, e o lado da visada e o azimute também ficam inconclusivos.
- **(b) Em relação à câmera.** Lado: ≥ 95% dos sorteios de um lado. Se ≥ 90% têm |sen ψ| < sen 20°, a resposta é "na linha de visada". Profundidade: afastando/aproximando com ≥ 95%; "transversal à visada" se ≥ 90% têm |cos ψ| < sen 20°; senão inconclusivo, com o motivo "subir × vir na direção da câmera".
- **(c) Azimute.** Média circular ± σ circular (1σ), IC95 e direção cardeal de 16 pontos (N, NNE, …, SSO, SO, OSO, O, ONO, NO, NNO). Inconclusivo se σ > 45°, se há conflito de lado, se falta o azimute da câmera, se a geometria é inconsistente ou se a pluma está na linha de visada (abaixo). O limite caiu de 60° para 45° no teste C: "140° ± 57°" com verdade 41° não ajuda ninguém.
- **Pluma na linha de visada.** Se o comprimento aparente da parte distante (distância do topo, na imagem) é menor que 4,5× a largura dela (mediana dos quadros), a pluma está sendo vista de frente ou de costas. Nesse caso o "ponto mais distante" é a largura, não o eixo.
  - (b) lado: "na linha de visada";
  - (c) inconclusivo, com os dois candidatos (rumo da chaminé, se afastando, e o oposto, se vindo na direção da câmera, ± ~20°);
  - (d) sem alcance.
  No teste C o alongamento foi 2,1–2,3 nos casos de linha de visada com a máscara verdadeira e 2,2–3,7 com a do SAM 2; nos demais, ≥ 5,4 (Moorburg real: 9,5). O limite de 4,5 foi calibrado nessas cenas e a folga é pequena (3,7 × 5,4): uma pluma oblíqua muito larga pode cair como "linha de visada", e a resposta passa a ser inconclusiva (nunca errada). Sem esta regra, "visada_afasta" saía 120° ± 40° (IC95 46°–185°) com verdade 41°: confiante e errado.
- **Perto da linha de visada** (10°, 20°, 30° e 45°; afastando e aproximando; plumas curtas e longas, também com a
  máscara mais estreita, como a do SAM 2): a 10° afastando, a resposta é "na linha de visada". Nos demais casos, a verdade
  fica dentro de 2σ e do IC95, ou a resposta é inconclusiva. O critério não precisou mudar.
  - A pluma longa e fina passa do limite de alongamento já a 20° da visada. Ela dá número, e certo (erro −18° ± 18°),
    porque o comprimento visível prende a direção.
  - O pior caso é a pluma curta a 30° afastando-se: 125° ± 33° com verdade 68° (1,7σ). É o viés para a perpendicular,
    descrito em Limitações.
- **(d) Alcance.** Distância horizontal do topo até a parte mais distante visível (5% dos pixels mais longe na imagem): mediana e faixa de 16–84%. Em metros só com distância; com `distancia_faixa_m`, o relatório traz uma tabela por distância (5 valores log-espaçados), que mostra quanto o azimute depende dela.
- **Verificação com o vento:** "compatível" se |azimute do vídeo − vento| ≤ 2·√(σ²_vídeo + σ²_vento); inconclusiva com vento calmo (< 0,5 m/s) ou azimute inconclusivo.

**Limitações:**
- A subida da pluma (β) é suposta. Se ela subir mais que 30° em média na parte distante, a direção sai desviada para "aproximando".
- A projeção usa um ponto representativo por quadro, não a forma inteira.
- **Viés para a perpendicular** (teste C): plumas oblíquas afastando-se saem puxadas 20–40° para a perpendicular, ainda dentro de 2σ. O lado (b) não é afetado.
  - **Causa** (investigada em 24/11/2026). Com β fixo, cada β dá um único ψ, e ψ cai quando β sobe. Acima de um β máximo
    (o raio do ponto distante tangencia o cone de subida) não há solução. A verdade fica perto dessa tangência: é ali que
    muitos ψ diferentes (os de afastar-se) têm quase o mesmo β. Sortear β uniforme dá à direção um prior ∝ |dβ/dψ|, que
    quase zera essas direções. Ou seja, o desvio vem do método, mas a faixa de β (0–30°) não muda nada: com 0–15° ou 0–45° sai o mesmo.
  - **Alternativa com justificativa física** (`prior="direcao"`): direção uniforme (nenhuma direção do vento é preferida a
    priori, independente da câmera) e β só como restrição física.
    - Ela só **troca o lado do erro**. Nos 42 casos (máscaras verdadeiras), o erro médio dos que se afastam cai de 17° para
      10,5°, e o dos que se aproximam sobe de 15° para 38°. Decididos: 35 → 25.
    - Por isso não foi adotada como padrão. Calibrar a faixa de β no gerador sintético seria circular (o gerador usa
      Δz ∝ s^(2/3)) e não foi feito.
    - A subida β não é observável com uma câmera só: é limitação do método.
  - **O que o relatório faz:** mostra o azimute nas duas hipóteses ("sensibilidade à hipótese sobre a subida"). Se a
    diferença passa de 1σ, diz que a resposta depende da hipótese, não só dos dados.
  - **O que reduziria o desvio** é informação sobre a subida, por exemplo uma 2ª câmera ou a altura da pluma medida.
- **Distância e azimute.** Com topo e base no quadro, a cena inteira escala com D, e o azimute não depende da distância (teste B: 106° de 230 a 1000 m). Só o alcance e a altura implícita escalam.
- Chão plano entre a câmera e a chaminé: o desnível entra só como incerteza.
- Câmera sem rolagem: um celular torto de alguns graus gira a imagem e é pouco relevante para o lado, mas não é corrigido.
- A base estimada é a linha do chão sob a chaminé: se um dique ou um muro esconde o pé verdadeiro (Moorburg), a altura sai um pouco menor e a inclinação um pouco errada (até ~1–2°).

**Conferência das entradas** (`pluma.conferir`, antes de rodar; uma mensagem só):
- formatos da config;
- vídeo legível;
- lat/lon trocadas ou com o sinal errado (pela região do fuso);
- câmera a mais de 50 km da chaminé;
- fuso, data no futuro e período do ERA5;
- rumo magnético × verdadeiro: com coordenadas, topo no quadro e campo de visão, o eixo dado precisa pôr a chaminé dentro do campo de visão; se só a outra referência põe, avisa "provável referência trocada";
- pixels dentro do quadro;
- HFOV e focal plausíveis;
- trechos dentro da duração;
- chaves e pesos (sem mostrar as chaves);
- metadados declarados × vídeo real (resolução, orientação, fps);
- tamanhos implícitos: altura da chaminé 5–350 m e diâmetro do topo 0,3–30 m pela largura em pixels × D/f.

## 3. Segmentação

YOLO localiza a pluma (caixa); o SAM 2 recebe a caixa e 1 ponto positivo e devolve a máscara; pós-processamento = maior componente conexo.

**Onde vai o ponto positivo (prompt `interior`, padrão desde a E0).** A variante A do notebook 01 punha o ponto no centro da caixa. Numa pluma inclinada ou curva o centro da caixa cai no céu, e um ponto positivo fora da fumaça é desastroso: no notebook 01, o 2º ponto mal colocado (variante B) derrubou o IoU de 0,83 para 0,51. Agora: 1ª passada do SAM 2 só com a caixa; o ponto vai no ponto mais interno dessa máscara (máximo da distância à borda); 2ª passada com caixa + ponto. Custa 2 chamadas por quadro. As opções `centro` e `caixa` continuam na config para comparação. Ainda não comparado em máscaras manuais do vídeo de campo (etapa E2).

**Falha observada no vídeo de Joinville (E1):** o YOLO devolve caixas que cobrem quase toda a parte de cima da imagem, e nos quadros do 1º trecho (zoom 1×, fumaça cinza contra céu nublado cinza) o SAM 2 segmenta o **céu** com a pluma como buraco. Isso acontece com os prompts `interior` e `centro`, com ponto logo acima da chaminé e com pontos negativos. No trecho com zoom 1,7× a fumaça foi isolada num dos dois quadros. Essas máscaras não servem para medir; a correção é tema da E2.

**Referências por cliques e comparação (notebook 05).** Cinco quadros de Joinville (0, 48 e 96 no 1º trecho; 378 e 420 no 2º; 0 e 96 sem detecção do YOLO) são anotados com pontos positivos e negativos, e o SAM 2 desenha a máscara (`pluma.anotacao`; cliques salvos em `.json` para refazer). **Viés:** a referência vem do SAM, o que tende a favorecer os métodos baseados no SAM. Quem anota corrige as bordas com mais cliques; a conclusão deve citar esse viés. Definição de pluma usada na anotação: toda a fumaça visível ligada à chaminé, inclusive a cinza difusa enquanto distinguível do céu.

Métodos comparados pelo IoU nos mesmos quadros (`pluma.comparacao`, `pluma.metodos_seg`):
- YOLO + SAM 2 quadro a quadro (pipeline atual). Quadro sem detecção conta como IoU 0: a falha não some da média.
- SAM 2 em modo vídeo, iniciado com a referência do 1º quadro anotado de cada trecho e propagado (passo de 3 quadros). O quadro-semente **não** entra na média; o resumo principal usa só os quadros que nenhum método usou como semente.
- SAM 3 com texto "smoke" (sem cliques e sem YOLO; também disponível como detector `sam3_texto`). Precisa dos pesos `modelos/sam3.pt` (Hugging Face, acesso sob licença).
- Limiar de escurecimento (Otsu acima do topo da chaminé, componente ligado a ela): só referência. Supõe fumaça mais escura que o céu, o que falha em pluma branca de vapor. **A máscara é uma proposta a revisar**: validar com máscaras manuais (`data/referencia/`). O SAM 2 não é re-treinado; o YOLO é treinado no notebook 04.

No notebook 01 (uma imagem) as variantes simples e elaboradas ficaram entre IoU 0,83 e 0,85, e a limpeza por brilho/morfologia piorou as boas. Ela supõe fumaça mais escura que o céu, o que falha em plumas brancas; por isso não foi portada.

### Segmentação padrão: SAM 2 em modo vídeo com semente (decisão de 23/11/2026)

Em cada trecho com a câmera parada, uma **semente** (máscara num quadro analisado) é propagada para trás e para frente pelo SAM 2 com memória temporal (`metodos_seg.process_segments_sam2video`). O SAM 2 do ultralytics só anda para frente; a propagação para trás usa o clipe em ordem reversa. Passo de 3 quadros (10 fps), que divide o passo da análise (6 quadros a 5 fps).

**Fonte da semente**, na ordem padrão `[deteccao, cliques, sam3_texto, opacidade]` (decisão do usuário, 24/11/2026;
`pluma.sementes`). Cada tentativa fica no registro com o motivo; a semente é tentada no quadro do meio do trecho.
1. **Detecção:** detector da config (YOLO) + SAM 2.
2. **Cliques salvos** (`data/sementes/<vídeo>/f<quadro>.json`), em qualquer quadro analisado do trecho.
3. **SAM 3 de RESERVA** (`pluma.sam3_reserva`), só se as duas anteriores falharem:
   - roda num processo separado, sob `systemd-run --user --scope` com MemoryMax = RAM disponível − 1 GB e MemorySwapMax = swap livre;
   - antes, a proteção de memória conta RAM disponível + swap livre contra o pico estimado (2,2 × os pesos ≈ 7,1 GB, com 1 GB de folga);
   - sem memória, sem pesos ou com o processo morto, pula para a opacidade, com aviso no relatório;
   - textos "smoke" e "steam" no mesmo quadro: fica a máscara aceita (ligada ao topo e validada como as outras) de maior confiança;
   - tudo vai para `sam3_reserva.json` e `decisoes.json` ("sam3_reserva");
   - `YOLO_AUTOINSTALL=false` sempre.
   Nesta máquina (10 GB de RAM + 4 GB de swap), dentro do pipeline completo o SAM 3 normalmente não cabe, porque o
   notebook já segura o SAM 2. Em Joinville sem cliques a reserva pulou para a opacidade (3,1 + 3,4 GB livres).
4. **Opacidade** (fumaça mais escura que o céu).

**Validação das sementes automáticas.** Fica só o componente ligado à chaminé. A semente é rejeitada se cobrir mais de 35% do quadro (céu) ou se não cobrir ao menos 30% de um disco logo acima do topo da chaminé (raio 8 px × zoom). Os dois critérios são independentes. Nas máscaras "céu" do YOLO + SAM 2 em Joinville, a área foi de 38–41% e a cobertura da chaminé de 0% no 1º trecho (a pluma era o buraco). As 5 referências anotadas passam nos dois.

**Cliques:** com 1 a 3 cliques positivos a semente ficou fraca no 1º trecho de Joinville (IoU 0,13–0,42 contra a referência anotada com 5–8 cliques). Só no trecho com zoom 3 cliques bastaram (0,97). Recomendação: começar com 1 a 3 e acrescentar até a máscara cobrir a fumaça. A semente por cliques é aceita mesmo se a validação reclamar (é decisão humana), mas o motivo fica registrado.

**Distância à semente e re-semear** (Joinville, `comparacao.curva_distancia`, distancia-20261123T160744Z). Cada quadro anotado serviu de semente e foi avaliado nos outros do mesmo trecho (8 pares, propagação para trás e para frente, passo de 3 quadros):

| semente → alvo | distância | IoU |
|---|---|---|
| 0 → 48 / 0 → 96 | +1,6 s / +3,2 s | 0,77 / 0,69 |
| 48 → 0 / 48 → 96 | −1,6 s / +1,6 s | 0,81 / 0,78 |
| 96 → 0 / 96 → 48 | −3,2 s / −1,6 s | 0,83 / 0,72 |
| 378 → 420 / 420 → 378 | ±1,4 s | 0,96 / 0,95 |

No 1º trecho a média cai pouco entre 1,6 s e 3,2 s (0,77 → 0,76). O que domina é a **dificuldade do trecho**: zoom 1× e fumaça difusa dão ~0,77; zoom 1,7× dá ~0,95. A queda maior aparece já no 1º 1,6 s. Mesma distância, sentido oposto: 0 → 96 = 0,69 e 96 → 0 = 0,83. A qualidade depende do quadro-semente e do quadro-alvo, não só da distância. A propagação para trás (clipe reverso) funciona tão bem quanto para frente. Re-semear no quadro 48 subiu o quadro 96 de 0,69 para 0,78. Semear no **meio** do trecho deu a melhor média (0,80, contra 0,73 semeando no início), sem clique a mais. Limites: 8 pares, 1 vídeo, trechos ≤ 4 s, referências também do SAM 2.

### Várias plumas e identidade (E2)

- **Identidade = chaminé de origem** (config `chamines`, a 1ª é a principal). Uma máscara pertence à chaminé cujo topo está mais perto dela, até `plumas.raio_assoc_px` (20 px × zoom). O critério de distância (e não o disco acima do topo) serve tanto à pluma que sobe (Joinville) quanto à deitada pelo vento (DEMO). O topo de cada chaminé é levado a cada quadro pelo registro da câmera, então o ID se mantém entre trechos e com a câmera na mão.
- **Modo vídeo:** uma semente por chaminé, no quadro do meio do trecho. As instâncias do SAM 3 ou as detecções vão para a chaminé mais próxima e cada semente é validada. Plumas com semente no mesmo quadro são propagadas juntas pelo SAM 2 (multiobjeto, sem sobreposição). O ultralytics descarta objetos vazios na saída; a ordem é refeita pelo índice do objeto, senão os IDs trocariam no quadro em que uma pluma some. O modo vídeo não descobre plumas novas: detecções longe de toda chaminé só são contadas.
- **Modo quadro:** todas as detecções de cada quadro (`detect_all`). Pedaços da mesma chaminé são unidos. Máscara solta a até `dist_fragmento_px` de uma pluma é **fragmento** dela, ou seja, cauda cortada pelo limiar: fica nos eventos e fora da máscara, pois a pluma é a região contínua a partir da chaminé. As demais viram plumas sem chaminé (P1, P2…), com rastreio húngaro (custo 1 − IoU + distância entre centroides / `dist_max_px`, sem atravessar lacunas > `max_gap_s`). Só são reportadas as vistas em ≥ `min_obs` quadros; as demais são "transitórias".
- **Fusão:** máscaras de IDs diferentes que se tocam geram evento "contato", e uma máscara perto de duas chaminés gera "fusao_na_saida". Os IDs não são trocados. Tudo vai para `eventos_plumas.csv`.
- **Partes B e C só na pluma principal** nesta etapa (decisão de 23/11/2026).
- **Verificação:** DEMO de duas plumas (`config/demo_duas_plumas.yaml`). A máscara de cada ID tem IoU 0,74–0,95 com a sua pluma verdadeira (o detector corta a cauda) e 0,00 com a outra, em todos os quadros. O K da principal é 1,97, contra 1,96 com uma pluma só. Não há vídeo real com mais de uma pluma; Joinville serve como teste de que nada piorou.

### Vídeo de saída e revisão de qualidade (E3)

- **Só quadros analisados**, na taxa da análise (5 fps em Joinville), cobrindo o vídeo inteiro. Nada é interpolado (§8): entre dois quadros analisados não se desenha máscara.
- **Estado de cada quadro** (faixa abaixo da imagem e `estado_por_quadro.csv`):
  - SEMENTE: máscara inicial, com a fonte (cliques, detecção ou SAM 3);
  - PROPAGADO: o SAM 2 levou a máscara da semente até ali; mostra ± quadros e segundos até a semente;
  - QUADRO A QUADRO: modo quadro;
  - SEM MÁSCARA: quadro de trecho válido em que a chaminé ficou sem pluma;
  - DESCARTADO: câmera em movimento, fora dos trechos. O quadro aparece sem sobreposição, para a lacuna ficar visível.
  - Com várias plumas, o estado do quadro é o de maior prioridade (semente > propagado > quadro a quadro > sem máscara); cada pluma tem a sua linha.
- **Caixa:**
  - A caixa do detector (YOLO) é ligada à pluma com a maior fração da máscara dentro dela, desde que seja ≥ `saida.frac_caixa_min` (30%). Cada caixa vale para uma pluma só.
  - Pluma sem caixa do detector: retângulo envolvente da máscara, tracejado.
  - Caixa do detector que não contém pluma nenhuma: cinza tracejado. É a falha do detector (céu em Joinville) ou um fragmento de cauda deixado fora da máscara.
  - No modo vídeo, o detector roda em cada quadro analisado só para isso. Ele não muda a máscara do SAM 2.
- **Cores:** fixas por ID, na ordem das chaminés. Da 9ª pluma em diante, cinza: as cores não se repetem. O ID também vai escrito, então ele não depende só da cor.
- **Formatos:**
  - MP4 H.264 (`yuv420p`, `+faststart`), que toca em qualquer player, inclusive abrindo o arquivo no VS Code;
  - GIF animado reduzido (320 px; acima de 150 quadros, 1 a cada k, com a duração ajustada ao tempo real), exibido no notebook. O player de vídeo embutido no notebook não tocou no VS Code (teste com WebM VP9; H.264 também não é decodificado ali). O GIF é uma imagem e aparece em qualquer visualizador. Ele tem só 256 cores por quadro: serve para ver o resultado, e a análise visual cuidadosa deve usar o MP4.
  - Codificação: ffmpeg do sistema ou, na falta dele, `imageio-ffmpeg`.
  - Texto desenhado com PIL, porque o `cv2.putText` não tem acentos.
- **Revisão de qualidade** (§7: a máscara é proposta a revisar), da mais grave à menos grave:
  - chaminé sem máscara;
  - IoU com a referência manual < 0,6 (fora das sementes);
  - IoU com o quadro anterior < 0,5;
  - salto de área > 30%.
  - A grade mostra até 8 desses quadros, com a mesma sobreposição do vídeo. Sem nenhum suspeito, mostra os de menor IoU com o anterior e diz isso. Os limites ficam na seção `saida` da config.

### Escolha do pipeline (F6 da noite de 23→24/11/2026)

**Critério, declarado antes do ranking final:**
1. passa na conservação de τ e não tem artefato relevante;
2. maior IoU médio, com IC95 por bootstrap, no **desenvolvimento** (Moorburg);
3. desempate por falsos positivos e tempo de CPU;
4. confirmação no **teste** (Joinville).

**Candidatos:**
- **A** = SAM 2 em vídeo com semente (padrão desde 23/11);
- **C** = detector quadro a quadro + SAM 2 na caixa (`segmentacao.modo: quadro`);
- com e sem SR. O Real-ESRGAN cai no critério 1.

**Resultado:**
- **Desenvolvimento (Moorburg, 12 quadros, referência provisória):** A 0,910 [0,883; 0,933] × C 0,935 [0,913; 0,951]; A − C = −0,025 [−0,047; −0,008]. C ganha.
- **Teste (Joinville, 5 quadros, referência do usuário):** C 0,142 (o detector falha com fumaça cinza contra céu cinza) × A 0,806 com os cliques do usuário, ou 0,516 só com sementes automáticas.
- **O vencedor do desenvolvimento não se confirma no teste** (colapsa quando o detector falha). Fica **A**, que só depende do detector para a semente: se a detecção é recusada (céu), a semente vem da opacidade e, por último, de cliques.
- **Ressalva:** A já tinha sido escolhido em 23/11 olhando para Joinville, então os 0,806 não são uma estimativa totalmente independente. A validação final é no vídeo do aluno (§3.1).
- **SR:** `superres.modo: auto` (SwinIR só com pluma de lado menor < 64 px); nos dois vídeos a pluma é grande e a SR não é aplicada.

**Joinville só com sementes automáticas** (`config/teste_joinville_sem_cliques.yaml`; results/pluma-20261124T040211Z):
- a detecção é recusada nos dois trechos e a opacidade é aceita;
- IoU por quadro: 0 → 0,71; 48 → 0,68; 96 → 0,82 (1º trecho, no nível dos cliques); 378 → 0,18; 420 → 0,21. No 2º trecho (zoom 1,72×) a opacidade pegou só o núcleo escuro (3,9% do quadro, contra 21,7% da semente do usuário) e a propagação ficou pequena demais (recall ~0,2).
- Média 0,516. Com os cliques, nos mesmos quadros sem semente, 0,806.

**Como trocar de método (uma linha da config cada):**

| Linha | Valores | Efeito |
|---|---|---|
| `segmentacao.modo` | `video` (padrão) \| `quadro` | propagação do SAM 2 × detector + SAM 2 em cada quadro |
| `deteccao.detector` | `roboflow` (workflow do usuário) \| `roboflow_modelo` (+ `roboflow_modelo: "chimney-pgkuy/1"`) \| `ultralytics` (+ `pesos_yolo`) \| `sam3_texto` \| `fundo` | detector usado na semente (modo vídeo) ou em cada quadro |
| `segmentacao.sementes` | lista ordenada de `deteccao`, `cliques`, `sam3_texto`, `opacidade` (padrão nesta ordem) | de onde vem a semente; a 1ª aceita vence; `sam3_texto` = reserva com limite de memória e textos `segmentacao.textos_sam3` |
| `superres.modo` | `auto` \| `sempre` \| `nunca` | SR antes da detecção; `superres.metodo`: `swinir` \| `bicubico` |

## 4. Medidas aparentes (parte A)

Por quadro: área (px e fração da imagem), largura, altura, razão, centroide, orientação (PCA). Entre quadros: deslocamento do centroide, IoU das máscaras e variação de área. Lacunas sem detecção maiores que 3× o passo não geram deslocamento (nada é interpolado).

O centroide de uma pluma contínua presa à chaminé oscila em torno de uma posição média: mede **balanço/meandro**, não vento. A advecção aparece no **fluxo óptico** (Farnebäck), que o notebook 02 compara com $U|\sin\Delta|$.

## 5. Modelo de difusão (parte C: condicional a hipóteses)

Advecção-difusão: $\partial_t C+\mathbf u\cdot\nabla C=\nabla\cdot(K\nabla C)+S$. Para uma fonte contínua, vento $U$ constante e difusão só na vertical (pluma esbelta, $U\gg$ difusão ao longo do vento):

$$U\,\partial_x C=K\,\partial_{zz}C\ \Rightarrow\ C(x,z)=\frac{Q}{\sqrt{4\pi K U x}}\,e^{-Uz^2/(4Kx)}$$

Em vista lateral (visada perpendicular ao vento) a câmera integra a concentração ao longo da visada, que é exatamente essa solução 2D. A borda visível é onde $C=C_{lim}$. Definindo o comprimento visível $L=Q^2/(4\pi K U C_{lim}^2)$:

$$h(x)=\sqrt{\frac{2K}{U}\,x\,\ln\frac{L}{x}},\quad 0<x<L$$

Consequências (testáveis com o vídeo):
- a espessura é máxima em $x=L/e$ e **vai a zero em $x=L$**: a pluma visível "encolhe" porque a concentração cai abaixo do limiar, mesmo com a massa conservada ($\int C\,dz=Q/U$ constante). Encolher na imagem não significa menos poluente;
- a forma é universal: $w/w_{max}=\sqrt{e\,\xi\ln(1/\xi)}$, com $\xi=x/L$ (curva do "teste da forma");
- $L=Q^2/(4\pi K U C_{lim}^2)$: a pluma visível fica mais curta se a emissão $Q$ cai, se $U$ ou $K$ aumentam ou se o contraste cai (iluminação, umidade).

**Estimadores de K** (todos $\propto U$):

| Estimador | Fórmula |
|---|---|
| ajuste do perfil | mínimos quadrados de $w(x)$ com $(K,L)$ livres (**mais robusto**) |
| pico | $K=\dfrac{e\,U\,w_{max}^2}{8L}$ |
| área | $K=\dfrac{U\,A^2}{8I^2L^3},\ I=\int_0^1\!\sqrt{\xi\ln(1/\xi)}\,d\xi=0{,}4824$ |

**O que K é:** difusividade turbulenta efetiva na vertical (vista lateral), da ordem de 0,1-10 m²/s perto da superfície; a molecular é ~10⁻⁵ m²/s (Péclet $UL/K\gg 1$). Inclui entranhamento por empuxo perto da chaminé (use `X_MIN_M` para excluir ~5-10 diâmetros). Valores absolutos são incertos; comparações relativas são mais confiáveis. A comparação com Briggs (campo aberto, 100-10 000 m) é só ordem de grandeza.

## 6. Incerteza

$K\propto U\cdot(m/px)\cdot|\sin\Delta|$, então

$$\left(\frac{\sigma_K}{K}\right)^2=\left(\frac{\sigma_U}{U}\right)^2+\left(\frac{\sigma_{mpp}}{mpp}\right)^2+(\cot\Delta\,\sigma_\Delta)^2$$

com $\sigma_\Delta^2=\sigma_{bússola}^2+\sigma_{decl}^2+\sigma_{dir\,ERA5}^2$ (padrão 5°, 1° e a dispersão entre células vizinhas). Padrões: 30% no vento, 5% na escala. A dispersão entre quadros é reportada à parte.

## 7. Tendência e duração mínima

"A pluma está diminuindo?" usa Theil-Sen com IC por bootstrap em blocos (a série é autocorrelacionada). Estruturas turbulentas levam $\sim L/U$ para atravessar a pluma; com gravação curta há poucas amostras independentes. **Só se afirma tendência com duração ≥ 5·L/U.** Em simulação sintética (6 réplicas): 60 s = 1,5 L/U → falso positivo em 5/6; 300 s = 7,5 L/U → 0/6 e detecção da queda em 6/6. Limitação: a cauda tênue é intermitente e o detector a corta, o que **atenua** a tendência medida (no sintético de 60 s: −27%/min medido vs −43%/min real).

**Trechos como janelas independentes (E4).** Tendência, velocidade, fluxo e K são calculados **dentro** de cada trecho de câmera parada (`pluma.janelas`). Uma reta única sobre dois trechos mede quase só a diferença entre eles, confundida com o zoom e com a mudança de posição da câmera. Entre os trechos nada foi observado (câmera em movimento), então:
- entre trechos, só **comparação de dois momentos**: diferença das médias com incerteza ($\sigma = \sqrt{ep_a^2+ep_b^2}$), intervalo entre os centros dos trechos e razão de zoom. Nunca reta nem interpolação (§8 do guia);
- erro padrão dentro do trecho com o **número efetivo** de amostras ($n/\tau_{int}$, escala integral pela autocorrelação somada até o 1º valor negativo): quadros vizinhos não são independentes;
- **combinação declarada**: média ponderada pelo inverso da variância, com teste qui-quadrado de compatibilidade ($n-1$ graus de liberdade). Se $p < 0{,}05$ os trechos discordam e a combinação é só indicativa;
- **duração mínima dentro do trecho**: a regra ≥ 5 τ vale para cada trecho, com τ = extensão da pluma na direção do movimento ÷ velocidade, medidos pelo fluxo da E4 (em px e px/s, sem depender da escala). Na pluma deitada pelo vento τ equivale a L/U (DEMO: 29 s pelo fluxo, contra L/U = 32 s da parte C). Na pluma vertical, τ = altura visível ÷ subida. Além disso, com menos de 8 amostras independentes o veredito é "amostra insuficiente". Em Joinville, antes dessa regra, o 2º trecho (9 quadros em 1,6 s) saía "aumentando +336%/min", um artefato de janela curta;
- a incerteza da **escala** (m/px) é sistemática e comum aos trechos: as médias são combinadas em px/s na escala do 1º trecho, e a incerteza da escala entra uma vez no fim, sem diminuir com a média.

## 8. Temperatura e umidade

- Umidade relativa por Magnus (T e ponto de orvalho do ERA5 ou medidos). Pluma branca é vapor condensado: o comprimento visível também depende da umidade, não só da difusão.
- Empuxo $F=g\,v\,d^2\,(T_s-T_a)/(4T_s)$ e elevação de Briggs (neutra/instável): $\Delta h=21{,}4F^{3/4}/U$ ($F<55$) ou $38{,}7F^{3/5}/U$. Precisa de dados da chaminé (velocidade, diâmetro, temperatura de saída). Não cobre atmosfera estável.
- Difusividade molecular $\propto T^{1{,}75}/p$ (só para comparar ordens de grandeza).

## 9. Fluxo óptico e vórtices

**Movimento aparente (E4, `flow.movimento`).** Em cada trecho, um par de quadros a partir de cada quadro analisado $q$ (máscara de $q$; nada interpolado):
- **par**: `fluxo.par = analise` (o quadro analisado seguinte; 0,2 s em Joinville, 1 s no DEMO) ou `curto` (~0,1 s). Escolha pelo DEMO (`experimentos/e4_intervalo_par.py`), comparando cada par com a sua velocidade verdadeira exata. No sintético a textura anda um número inteiro de pixels por quadro, e a verdade de cada par é 6 ou 8 px/s, média 6,93 px/s = 2,6 m/s. A mediana dos pares contra 6,93 engana, porque a distribuição é bimodal, e foi isso que produziu um "+0,7%" errado numa 1ª rodada. Resultado com σ = 12 px: Farnebäck −6,2% (par da análise) contra −6,4% (curto); Lucas-Kanade −1,6% contra −2,3%. O par da análise ganhou, mas por menos que o erro da média (~1,4%): a escolha é fraca;
- **passa-alta** (σ = 12 px): $g-G_\sigma * g$ tira a escala do contorno e do céu e deixa a textura. Sem ele, o Farnebäck (janela de 25 px) é dominado pelo gradiente do contorno da pluma, que fica **parado** enquanto só a textura anda: −92% no DEMO. Com σ entre 12 e 20 px o resultado quase não muda (−6,2% e −5,8%);
- **pixels válidos**: gradiente e variação temporal acima da mediana da máscara, e consistência ida e volta $|f(p)+b(p+f(p))| \le 1$ px;
- **desconto da câmera**: do vetor subtrai-se o deslocamento do topo da chaminé entre os dois quadros, medido pelo registro (SIFT + RANSAC no fundo). A imagem **não** é deformada: não é estabilização (decisão com a professora). O registro só desconta a translação perto da chaminé; rotação e zoom dentro do trecho (~1,00) são desprezados;
- **componentes**: subida $w=-v_y$ (positiva para cima; prioridade numa pluma vertical) e lateral $v_x$, em px/s na escala do 1º trecho (dividindo pelo zoom) e em m/s com a escala do trecho. Subida também por faixas de altura acima do topo da chaminé (para a E6);
- **2º estimador**: Lucas-Kanade em pontos de canto (Shi-Tomasi) com teste ida e volta, na mesma imagem passa-alta;
- **validação no pipeline** (DEMO, máscaras do pipeline, 299 pares): Farnebäck 2,36 ± 0,03 m/s (−9,2%), Lucas-Kanade −6,9%, contra 0,13 m/s (−95%) do método antigo. O critério de aceite era < 20%. Os dois estimadores **subestimam** alguns por cento: a textura se deforma entre os quadros, e parte dos pixels válidos fica na borda, onde o movimento aparente é menor.

Vorticidade $\omega=\partial_x v-\partial_y u$ (1/s) a partir do fluxo de Farnebäck. É um indicador de estrutura, não uma medida calibrada: fumaça tem pouca textura (problema de abertura). Para comparar vídeos use o mesmo limiar absoluto.

## 10. Super-resolução

Pode criar bordas e textura falsas. Avaliação (notebook 03): mesmos quadros em alta, baixa, baixa+bicúbico e baixa+SR; IoU contra referência; diferença da máscara em relação ao bicúbico; vorticidade que deve **se aproximar** da alta resolução, não ultrapassá-la. Teste com "SR" que injeta textura: IoU caiu 0,988 → 0,944 e a contagem de vórtices subiu de 3,1 para 8,1 (acima da alta resolução). Original e ampliada ficam ligadas em `indice_sr.csv`.

**Testes da noite de 23→24/11/2026 (F3, `experimentos/f3_superres*.py`; Moorburg = desenvolvimento, referências PROPOSTAS = provisório).**
- **Protocolo (§5):** o original 1920×1080 é degradado (desfoque σ 0,8 + redução ×4 por área = 480×270, a resolução de Joinville + H.264 crf 28) e ampliado ×4 de volta. O quadro todo vai em bicúbico; a região em volta da pluma vai em cada método. Original e ampliada ficam ligadas (recortes + .json com quadro, região, fator e pesos em `results/superres-*/recortes/`).
- **Métodos:** bicúbico; **SwinIR clássico ×4** (`001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`, sha256 4e78e33f…); **Real-ESRGAN ×4plus** (`RealESRGAN_x4plus.pth`, sha256 4fa0d389…). Os pesos vêm dos releases oficiais, são lidos com `torch.load(weights_only=True)` e montados pelo `spandrel` (PyPI): nenhum código baixado é executado. O OpenCV `dnn_superres` ficou fora porque exige `opencv-contrib-python`, em conflito com o `opencv-python` instalado.
- **Fidelidade** (recorte da pluma, 4 quadros):

  | Método | PSNR | SSIM | Alta frequência / original |
  |---|---|---|---|
  | bicúbico | 30,76 dB | 0,923 | 0,05 |
  | SwinIR | **31,86 dB** | **0,927** | 0,69 |
  | Real-ESRGAN | 30,35 dB | 0,923 | **1,36** |

  O Real-ESRGAN fica abaixo do bicúbico e tem 36% a mais de alta frequência que o original: **inventa detalhe** e foi rejeitado para medição. O SwinIR recupera parte do detalhe sem passar do original.
- **Segmentação com e sem SR nas mesmas imagens** (YOLO + SAM 2 na caixa; IoU contra a referência em alta):
  - **Pluma grande** (lado menor ≥ ~110 px na baixa resolução): ~0,94 em todas as entradas (original 0,940; baixa resolução nativa 0,936; bicúbico 0,936; SwinIR 0,942; Real-ESRGAN 0,945). As diferenças estão dentro do ruído (SwinIR − bicúbico +0,006 ± 0,007; n = 4). **A SR não muda nada.**
  - **Pluma pequena** (degradação ×16, lado menor 23–35 px): baixa resolução nativa 0,677 (detectou 5/6), bicúbico 0,716 (um quadro com IoU 0), **SwinIR 0,859** (mín. 0,80, 6/6). A diferença média é +0,14 ± 0,36, dominada pelo quadro em que o bicúbico falhou: o ganho é de **robustez**, com evidência fraca (n = 6).
- **Falsos positivos em nuvens** (10 recortes de cúmulos de Moorburg, 192 px): o YOLO atual acha "pluma" em 5/10 no original e em 3–4/10 após degradar e ampliar. A SR não piora; o problema é do detector (ver F4).
- **Regra adotada (`superres`):** `modo: auto` aplica o **SwinIR só quando o lado menor da pluma (1ª detecção) < 64 px**. O limiar fica entre o regime em que a SR ajudou (23–35 px) e aquele em que não mudou nada (≥ 110 px); a fronteira exata não foi medida. `sempre` e `nunca` forçam. A SR entra **antes da detecção** como `superres.DetectorComSR`: acha a região num bicúbico barato, aplica a SR só ali, detecta e segmenta na imagem ampliada e devolve caixa e máscara na resolução original. Assim a semente e o modo quadro usam a SR; a propagação do SAM 2 em vídeo segue no original, porque SR quadro a quadro na CPU custaria ~30–40 s por quadro.

## 10b. Opacidade por Beer-Lambert (E5c; F5 da noite, `pluma.opacidade`, `experimentos/f5_beer_lambert.py`)

- $\tau=-\ln T$, com $T=I/I_{céu}$ em luminância **linear** (gama sRGB desfeito). O céu atrás da pluma é uma superfície quadrática ajustada a um anel em volta da máscara, com pesos de Tukey que tiram prédios e árvores do anel. Para a semente automática, sem máscara prévia, o céu é o envelope superior local (dilatação numa janela de 35% da largura, depois suavizada).
- **Validade:** Beer-Lambert por transmitância só vale para pluma que escurece o céu. Se mais da metade da pluma é **mais clara** que o céu (vapor branco, espalhamento), o código diz que não vale e reporta só o contraste. Joinville: 6% mais clara, **vale**. Moorburg: 74% mais clara, **não vale**.
- **Conservação** (Joinville, quadros 48/96/420, máscara do usuário): a razão $\sum\tau\,A_{px}$ contra o original fica em 0,996–1,002 no bicúbico ×4 e em 0,996–1,002 no **SwinIR ×4**. O SwinIR passa (tolerância de 5%): não inventa nem apaga opacidade.
- **Semente automática pela opacidade** (τ ≥ limiar, ligada ao topo da chaminé, abaixo do topo excluído), IoU contra a referência do usuário, 5 quadros:

  | Limiar de τ | Semente sozinha | Refinada pelo SAM 2 (caixa + cliques) |
  |---|---|---|
  | 0,10 | 0,37 | 0,30 |
  | 0,15 | 0,42 | 0,40 |
  | **0,25** | **0,58** | **0,61** |

  No 2º trecho (zoom 1,72) chega a 0,84; no 1º, 0,24–0,62. É melhor que qualquer detector em Joinville (≤ 0,33) e pior que os cliques. **Viés:** o limiar foi escolhido entre três valores no próprio Joinville, o único vídeo de fumaça escura (em Moorburg a opacidade não vale), então o número está otimista.
- **Limitações:** gama e exposição automática da câmera, compressão do vídeo, céu não uniforme (nuvens atrás da pluma), espalhamento e luz do sol na face da pluma, plumas brancas.

## 10c. K pelos perfis de opacidade (E6, extra da noite; `pluma.k_opacidade`, `experimentos/f10_k_opacidade.py`)

- **Método:**
  - Em faixas ao longo do eixo da pluma (direção do fluxo medido, E4), σ² é o segundo momento transversal do perfil.
  - O peso é τ (Beer-Lambert) ou, na pluma clara, o contraste |I − I_céu|/I_céu (aproximação: só vale para pluma opticamente fina).
  - O limiar de peso é relativo a cada faixa; um limiar global cortaria as caudas longe da fonte e subestimaria σ² pela metade (erro encontrado e corrigido no teste).
  - t = x / v, com a velocidade aparente medida. Ajuste σ² = σ0² + 2Kt (Theil-Sen), K = inclinação/2 × (m/px)².
  - Monte Carlo em escala (log-normal), velocidade e inclinação (bootstrap sobre os quadros).
- **Validação:** pluma gaussiana sintética com K conhecido, recuperado com erro < 10% (`tests/test_k_opacidade_f10.py`).
- **O DEMO não serve para validar este método:** o sintético desenha a opacidade como uma sigmoide íngreme em torno da borda visível (α = A_MAX / (1 + e^(−6(razão − 1)))). O perfil é um platô que segue a borda h(x), não uma gaussiana, e o K dá ≈ 0 (−0,06 m²/s, IC95 [−0,33; 0,19]; verdade 2).
- **Joinville (trecho 0, τ):** K = −0,26 m²/s (IC95 [−1,78; −0,04]): a largura não cresce ao longo da subida. A pluma sobe com empuxo (não é advecção-difusão passiva) e é cortada pela máscara e pelo fundo variável → **não aplicável**.
- **Conclusão:** o método está implementado e validado em pluma gaussiana, mas não se aplica aos dois vídeos disponíveis. Não entra no pipeline padrão. Para usá-lo, é preciso uma pluma deitada pelo vento, escura (Beer-Lambert válido) e com escala calibrada.
- **Limitações:** gama e exposição automática da câmera, compressão, céu não uniforme, plumas brancas (espalhamento), empuxo perto da chaminé (`x_min`), perspectiva ignorada.

## 10d. Mapa (E7, extra da noite; `pluma.mapa`, gerado por `pluma.rodar`)

- **Formato:** HTML estático (`results/execucao-*/mapa.html`), sem servidor, com fundo de satélite gratuito da **Esri** (World Imagery, com atribuição), não Google; OpenStreetMap como camada alternativa.
- **Conteúdo:**
  - câmera e cone de visão (eixo e HFOV da geometria);
  - chaminé, com anéis de 100/250/500/1000 m;
  - seta do vento ERA5 (dado), comprimento ∝ U;
  - setor a favor do vento (± dispersão da direção, 1 km), rotulado **"estimativa de modelo"**: é área de influência relativa, não concentração;
  - em calmaria (< 0,5 m/s), um círculo de 300 m (dispersão sem direção preferencial);
  - seta da direção medida no vídeo (verde), quando calculada;
  - setas do ERA5 nas 4 células vizinhas, ~28 km entre si: aparecem ao afastar o zoom.

## 11. Impacto de cada variável

| Variável | Efeito | Cuidado |
|---|---|---|
| Resolução / escala | menor estrutura resolvida ≈ 8-10 px; m/px entra linear em K | calibrar com objeto conhecido |
| fps | área varia devagar (1-2 fps bastam); fluxo óptico precisa de deslocamentos de poucos px/quadro | $U|\sin\Delta|/(mpp\cdot fps)\lesssim 10$ px |
| Duração | tendência exige ≥ 5·L/U | gravar vários minutos |
| Vento $U$ | define $x=Ut$; K ∝ U; vento < 1 m/s → pluma vertical, modelo inválido | usar vento no local se possível |
| Área | $A\propto\sqrt{K/U}\,L^{3/2}$ no modelo | depende do limiar visível |
| Difusão K | controla espessura e comprimento visível | efetiva, não molecular |
| Temperatura | empuxo, elevação, umidade relativa | precisa de dados da chaminé |

## 12. Limitações

Vista lateral e vento perpendicular à visada; vento e K constantes; pluma esbelta; um único limiar de visibilidade; escala única (sem perspectiva); câmera nivelada; ERA5 não é o vento local; cauda intermitente subestima L (K por pico/área enviesado para cima ~5-15% no sintético).

## Referências

- Taylor, G. I. (1921). Diffusion by continuous movements. *Proc. London Math. Soc.* 20, 196-212.
- Pasquill, F. (1961). The estimation of the dispersion of windborne material. *Meteorol. Mag.* 90, 33-49.
- Briggs, G. A. (1969). *Plume Rise*. USAEC Critical Review Series TID-25075.
- Briggs, G. A. (1973). *Diffusion estimation for small emissions*. ATDL Contribution File 79.
- Hanna, S. R.; Briggs, G. A.; Hosker, R. P. (1982). *Handbook on Atmospheric Diffusion*. DOE/TIC-11223.
- Arya, S. P. (1999). *Air Pollution Meteorology and Dispersion*. Oxford University Press.
- Alduchov, O. A.; Eskridge, R. E. (1996). Improved Magnus form approximation of saturation vapor pressure. *J. Appl. Meteorol.* 35, 601-609.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Q. J. R. Meteorol. Soc.* 146, 1999-2049.
- Kirillov, A. et al. (2023). Segment Anything. *ICCV*.
- Ravi, N. et al. (2024). SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714.
- Farnebäck, G. (2003). Two-frame motion estimation based on polynomial expansion. *SCIA*, LNCS 2749, 363-370.
