# Dados

Versionado (repositório privado; créditos no README da raiz):

- `revap_flare_2021-07-19.mp4`, `joinville_ure_2025-11-24.mp4`, `moorburg_2017_commons.webm`: vídeos de entrada.
- `era5/`: cache do ERA5 (níveis únicos e de pressão), com um `.json` por arquivo contendo o pedido ao CDS.
- `metar/`, `inmet/`: observações de estações (aeroportos SBJV e SBSJ; INMET A851 Itapoá).
- `sementes/<vídeo>/`: cliques de semente (`f<quadro>.json`) e topo da chaminé marcado pelo usuário (`topo.json`).
- `referencia/`: máscaras de referência para o IoU.
- `negativos/`: recortes sem pluma (nuvem, céu, estruturas) para medir falsos positivos.

Para um vídeo novo: coloque-o aqui e aponte `video.arquivo` na config (`config/meu_video.yaml`).
Os demais arquivos desta pasta (quadros de amostra etc.) não são versionados.
