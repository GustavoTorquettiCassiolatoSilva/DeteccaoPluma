# Registro de experimentos

Cada notebook grava uma linha em `results/registro.jsonl` (`pluma.registry.log_run`) com: `run_id`, data UTC, arquivo e hash da config usada (e a config efetiva completa), sha256 do vídeo, commit do git, versões das bibliotecas, semente, metadados da campanha, parâmetros, versão dos dados (hash de nomes e tamanhos), divisões, transformações, métricas, avisos e decisões. Figuras, tabelas e previsões ficam em `results/<run_id>/`; pesos em `results/treino/<run_id>/weights/` (com sha256 no registro).

Para repetir um experimento: mesmo commit, mesmas versões, mesma semente, mesmos dados (conferir o hash) e os parâmetros do registro.

## Decisões (preencher conforme o projeto avança)

| Data | Decisão | Motivo | Evidência (run_id) |
|---|---|---|---|
| | O que é "pluma": região de fumaça/vapor visível contínua a partir da chaminé | | |
| | Variante A do SAM 2 (caixa + 1 ponto) | IoU 0,83 sem custo extra (notebook 01) | |
| 2026-11-23 | Ponto positivo no ponto mais interno da máscara só-caixa (prompt `interior`), em vez do centro da caixa | centro cai no céu em pluma inclinada; ponto mal colocado: IoU 0,83 → 0,51 (notebook 01, variante B) | a validar na E2 |
| 2026-11-23 | Entradas em `config/*.yaml`; DEMO só quando a config pede (`modo: demo`) | antes, vídeo ausente caía em DEMO sem avisar | |
| 2026-11-23 | Cache de máscaras em `results/cache/mascaras-<hash>`: hash do conteúdo do vídeo + config de detecção/segmentação | antes, trocar de vídeo reaproveitava máscaras do DEMO | |
| 2026-11-23 | **SAM 2 em modo vídeo é o método de segmentação padrão** (semente + propagação no trecho), no lugar de YOLO + SAM 2 quadro a quadro | Joinville, IoU médio nos quadros 48/96/420 contra referências por cliques: SAM 2 vídeo 0,806 (precisão 0,95, recall 0,84); limiar de escurecimento 0,36; YOLO + SAM 2 0,237 (YOLO detecta 2 dos 5 quadros e o SAM segmenta o céu). Viés: referências também vêm do SAM 2 | seg-20261123T154058Z |
| 2026-11-23 | **Fluxo óptico (E4)**: Farnebäck numa imagem passa-alta (σ = 12 px), só em pixels com textura, movimento e consistência ida e volta; câmera descontada pelo deslocamento do topo da chaminé; par = quadro analisado seguinte (`fluxo.par: analise`) | DEMO contra a verdade exata de cada par (299 pares, `experimentos/e4_intervalo_par.py`): sem passa-alta −92%; σ 12 px: Farnebäck −6,2% (análise) / −6,4% (curto); Lucas-Kanade −1,6% / −2,3%. Diferença entre os pares < erro da média (~1,4%): escolha fraca. No pipeline (máscaras do detector): Farnebäck −9,2%, Lucas-Kanade −6,9%. Correção: um "+0,7%" anterior vinha da mediana de uma distribuição bimodal e estava errado | pluma-20261123T221419Z |
| 2026-11-23 | Trechos como janelas independentes: tendência/velocidade por trecho; entre trechos só dois momentos; combinação = inverso da variância + qui-quadrado | uma reta sobre dois trechos mede a diferença entre eles (zoom e posição); decisão do usuário | |
| | Sem limpeza por brilho | piorou o IoU e supõe fumaça escura | |
| | Escala por altura da chaminé | | |
| | Fator e método de SR | | |
