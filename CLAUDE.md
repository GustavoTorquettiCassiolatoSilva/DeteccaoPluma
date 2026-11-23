# Projeto: Pluma de chaminé em vídeo (Modelagem Computacional – UNIFESP)

## Objetivo
A partir de um VÍDEO, detectar a(s) pluma(s) com YOLO (caixa) + SAM 2 (máscara) e gerar
imagens, dados, estimativas de movimento, coeficiente de difusão e um mapa de origem/destino da fumaça.

## Fonte da verdade
- ../modelagem_computacional-5.pdf é o guia da disciplina: ler antes de decidir qualquer coisa.
- O código atual (src/pluma, notebooks/) é um BETA de referência. Pode ser reescrito
  se houver alternativa melhor; justificar a troca.

## Entradas
- Vídeo (mp4) com uma ou mais plumas.
- Coordenadas geográficas da câmera (lat, lon).
- Direção para onde a câmera aponta (azimute, ex.: "36° a partir do norte"; tratar declinação magnética).
- Data/hora local do vídeo (fuso America/Sao_Paulo).
- Vento do ERA5 (Copernicus, via cdsapi ou netCDF) no local e horário; alternativa: vento manual.
- Opcionais: coordenadas da chaminé, altura da chaminé (escala), campo de visão da câmera.

## Saídas obrigatórias
1. Vídeo de saída com a caixa do YOLO e a máscara do SAM sobrepostas, quadro a quadro.
2. Imagens/figuras e CSV por quadro: área, largura, altura, centroide, orientação, IoU entre quadros.
3. Estimativas de movimento: fluxo óptico, velocidade aparente, tendência da área.
4. Coeficiente de difusão K (modelo advecção-difusão), com incertezas.
5. Mapa HTML (folium) com câmera, cone de visão, origem estimada da pluma,
   direção da fumaça (vento ERA5) e área estimada afetada.
6. Verificação: direção observada no vídeo x vento ERA5.

## Ambiente
- Local: .venv (CPU). Rodar com .venv/bin/python e .venv/bin/pytest.
- Ambiente principal: VS Code local (CPU). O Colab é OPCIONAL (decisão do usuário, 23/11/2026):
  manter o que já funciona, mas não investir mais nele; usar só se algo precisar de GPU
  (ex.: re-treino do YOLO no notebook 04).
- Manter o modo DEMO (vídeo sintético) para testes.
- Chave do Copernicus CDS: por decisão do usuário fica NO CÓDIGO, num único lugar
  (`config/chaves.py`), porque o projeto só é compartilhado com a professora. Antes de publicar:
  apagar a chave desse arquivo E gerar uma nova no site do CDS (o histórico do git guarda a antiga).
  Nunca espalhar a chave por notebooks ou outros módulos.
- ROBOFLOW_API_KEY continua por variável de ambiente (ou Secrets, se usar o Colab).

## Decisões de projeto (com a professora, 23/11/2026)
- O projeto RECOMENDA câmera parada ou com pouco movimento. O código detecta sozinho os trechos estáveis e
  descarta só os movimentos bruscos (como já faz). NÃO implementar estabilização nem correção de zoom além do
  que já existe (trechos estáveis + registro por quadro do topo da chaminé e do zoom).
- Joinville (`config/exemplo.yaml`) é o caso principal. Não cortar o vídeo: ele é analisado inteiro, com os
  trechos de câmera em movimento marcados como descartados.

## Como trabalhar
- Antes de mudanças grandes, apresentar um plano e esperar aprovação.
- Depois de cada etapa, rodar pytest e o notebook em modo DEMO.
- Código e comentários em português; funções em src/pluma, notebooks só orquestram.
- Hipóteses físicas e limitações em docs/metodologia.md.

## Estado e plano
- Ler `docs/plano_e_revisao.md` no início de cada sessão: revisão do beta, bugs, plano por etapas
  e checklist de estado. Atualizar o checklist ao fim de cada etapa.
