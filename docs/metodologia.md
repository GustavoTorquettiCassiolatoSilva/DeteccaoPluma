# Metodologia

Tudo o que depende de metros usa uma escala calibrada (m/px). Sem ela, o projeto reporta **medidas aparentes** (pixels e proporção da imagem), como pede o guia.

## 1. Vento

$u$ (leste) e $v$ (norte), em m/s:

$$U=\sqrt{u^2+v^2},\qquad \theta_{\text{para}}=\operatorname{atan2}(u,v)\bmod 360^\circ,\qquad \theta_{\text{de}}=\theta_{\text{para}}+180^\circ$$

Conferência: $u>0,v=0$ → sopra **para leste** (90°), vem de 270°. O ERA5 fornece o vento a 10 m e a 100 m; para a altura do topo da chaminé usa-se lei de potência $U(z)=U_{ref}(z/z_{ref})^p$ (expoentes EPA ISC3 por classe de estabilidade) ou o nível de 100 m. O ERA5 é uma média de grade (~28 km, horária): não descreve o microambiente. O notebook 02 reporta a dispersão do vento entre as 4 células vizinhas e a usa na incerteza. Horários: o vídeo é local, o ERA5 é UTC (`wind.local_to_utc`).

## 2. Geometria câmera-vento

- **Declinação magnética:** a bússola dá norte magnético; o ERA5 usa norte verdadeiro. $\theta_{verd}=\theta_{mag}+D$ (leste positivo). No Sudeste do Brasil $D$ é da ordem de −20°: ignorar isso erra Δ em ~20°. Calcule o valor exato (NOAA WMM ou Observatório Nacional).
- **Ângulo vento-visada:** $\Delta=\theta_{vento}-\theta_{câmera}$. O deslocamento horizontal visível é $U|\sin\Delta|$; a componente $U\cos\Delta$ (ao longo da visada) não aparece. Comprimento real $=$ comprimento na imagem $/|\sin\Delta|$. Se $|\sin\Delta|<0{,}26$ (Δ < 15° da visada) o código avisa.
- **Escala:** $m/px = H_{chaminé}/h_{px}$ (preferida), ou $2d\tan(\mathrm{HFOV}/2)/W_{px}$ com a focal equivalente 35 mm. Vale no plano da pluma; se ela se afasta da câmera, a escala varia (`geometry.scale_drift`).
- **Consistência:** o lado para onde a pluma vai na imagem deve concordar com o sinal de Δ; se não, revisar azimute, declinação ou $u,v$.

## 2b. Entradas geográficas, câmera na mão e escala (E1)

- **Azimute em texto** (`geometry.parse_azimuth`): "36° a partir do norte", "36 graus magnético", pontos cardeais ("NE", "SSO") e rumos de quadrante ("N36E"). **Declinação** automática pelo WMM2025 (`geometry.magnetic_declination`, pacote `pygeomag`; conferida com os valores oficiais de teste da NOAA; em Joinville, nov/2025: D ≈ −20,3°).
- **Sem bússola** (`azimute_graus: rumo_chamine`): com as coordenadas da câmera e da chaminé, o eixo da câmera é o rumo câmera→chaminé corrigido pela coluna da chaminé no quadro (câmera pinhole: $\theta_{eixo}=\theta_{alvo}-\arctan[(x-W/2)/(W/2)\cdot\tan(\mathrm{HFOV}/2)]$). Dá norte verdadeiro direto; σ do azimute ≈ arctan(σ_posição/distância).
- **Câmera na mão** (`pluma.camera`): o movimento é medido no fundo fixo (SIFT + RANSAC, similaridade = escala, rotação e translação, na parte de baixo do quadro, longe da fumaça). Só entram **trechos sem zoom**. O zoom de cada trecho em relação ao 1º corrige a escala (m/px do trecho = m/px do 1º ÷ zoom). Mesmo nos trechos "parados" a câmera escorrega: **cada quadro** é registrado no 1º para saber onde está o topo da chaminé (em Joinville a chaminé anda até 63 px em 4 s). Quadros fora dos trechos ficam registrados como descartados.
- **Escala por campo de visão:** m/px = 2·d·tan(HFOV/2)/W, com d = distância câmera→chaminé (horizontal) e HFOV da focal equivalente. Vale no plano vertical da chaminé. Incerteza = campo de visão/recorte (config, 30% no exemplo) ⊕ σ_posição/d.
- **Hipótese de recorte (vídeo de emissora):** se o vídeo foi recortado por um fator c ≥ 1, o HFOV real é ~HFOV/c e a escala real é m/px/c: o erro é **assimétrico** (a escala só pode estar superestimada). Registrado em `metadados.hipoteses`.
- **Horário incerto:** o vento ERA5 é lido em t e em t ± incerteza; a meia-faixa de velocidade e direção entra nas incertezas (`wind.wind_from_config`).

## 2c. Quando o modelo de difusão NÃO se aplica

`diffusion.model_applicability`: o K do modelo de pluma esbelta só é calculado se U ≥ 1 m/s, |sen Δ| ≥ 0,26 e o eixo da pluma na imagem estiver a ≤ 30° da horizontal. Fora disso (vento fraco, pluma subindo pelo empuxo) o K não é calculado: um número sem sentido físico seria pior que nenhum. Ficam as medidas aparentes e as dimensões projetadas no plano da chaminé.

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

## 8. Temperatura e umidade

- Umidade relativa por Magnus (T e ponto de orvalho do ERA5 ou medidos). Pluma branca é vapor condensado: o comprimento visível também depende da umidade, não só da difusão.
- Empuxo $F=g\,v\,d^2\,(T_s-T_a)/(4T_s)$ e elevação de Briggs (neutra/instável): $\Delta h=21{,}4F^{3/4}/U$ ($F<55$) ou $38{,}7F^{3/5}/U$. Precisa de dados da chaminé (velocidade, diâmetro, temperatura de saída). Não cobre atmosfera estável.
- Difusividade molecular $\propto T^{1{,}75}/p$ (só para comparar ordens de grandeza).

## 9. Fluxo óptico e vórtices

Advecção aparente: mediana do fluxo de Farnebäck dentro da máscara, em **todos** os pares consecutivos de quadros amostrados (`flow.advection_series`; antes só os 41 primeiros). O fluxo $g_0\to g_1$ está nas posições do quadro anterior, então usa-se a máscara do quadro anterior; pares cujo 1º quadro não tem detecção ficam de fora (§8 do guia). **Limitação conhecida:** num núcleo de pluma sem textura o fluxo é ~0 e a mediana subestima a advecção. No DEMO a velocidade aparente sai 0,13 m/s contra $U|\sin\Delta|=2{,}6$ m/s, porque só a turbulência das bordas se move. Também não se desconta o movimento da câmera (câmera na mão). As duas coisas são tratadas na etapa E4.

Vorticidade $\omega=\partial_x v-\partial_y u$ (1/s) a partir do fluxo de Farnebäck. É um indicador de estrutura, não uma medida calibrada: fumaça tem pouca textura (problema de abertura). Para comparar vídeos use o mesmo limiar absoluto.

## 10. Super-resolução

Pode criar bordas e textura falsas. Avaliação (notebook 03): mesmos quadros em alta, baixa, baixa+bicúbico e baixa+SR; IoU contra referência; diferença da máscara em relação ao bicúbico; vorticidade que deve **se aproximar** da alta resolução, não ultrapassá-la. Teste com "SR" que injeta textura: IoU caiu 0,988 → 0,944 e a contagem de vórtices subiu de 3,1 para 8,1 (acima da alta resolução). Original e ampliada ficam ligadas em `indice_sr.csv`.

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
