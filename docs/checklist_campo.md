# Checklist de campo

**Antes:** autorização da empresa para filmar; respeitar áreas restritas e normas de segurança; escolher chaminé de **caldeira** (sem chama; não usar refinaria nem flare).

## Vídeo
- [ ] Tripé, câmera **nivelada** (horizonte reto), sem zoom nem troca de lente durante a gravação.
- [ ] Topo da chaminé e a pluma inteira no quadro, com céu ao fundo e margem à frente da pluma.
- [ ] Gravar **vários minutos** (≥ 5·L/U; ~3-10 min). Exposição e foco travados, 30 fps ou mais, maior resolução possível.
- [ ] Um objeto de **referência de escala** visível (a própria chaminé, com altura conhecida).
- [ ] Quadros de **negativos**: nuvens, vapor de outra origem, céu limpo (para medir falsos positivos).

## Posição e direções (bússola)
- [ ] GPS da câmera **e** da chaminé, com a incerteza do GPS.
- [ ] Azimute do eixo da câmera na bússola (anote se foi magnético ou verdadeiro).
- [ ] Azimute para onde a pluma vai (mesma bússola).
- [ ] Declinação magnética do local e da data (NOAA WMM ou Observatório Nacional).
- [ ] Distância câmera-chaminé (telêmetro, GPS ou mapa) e FOV/focal da câmera (EXIF).

## Tempo
- [ ] Horário de início do vídeo, **local, com fuso** (o código converte para UTC para o ERA5).

## Ambiente (se tiver)
- [ ] Temperatura do ar, umidade relativa, vento (anemômetro), nebulosidade/iluminação, cor da pluma (branca ou escura).

## Chaminé (peça ao técnico da planta)
- [ ] Altura do topo, diâmetro de saída, velocidade e temperatura dos gases (para empuxo e elevação).

## Metadados (guia §3) para o campo `META` do notebook 02
Fonte, data e horário, localização (+ incerteza), câmera, resolução, fps, condições de captura.

## Anotação para validação
- [ ] 15-30 quadros do **seu** vídeo, espalhados no tempo, com máscara manual (`data/referencia/f<quadro>.png`) e caixa (`data/teste_proprio/indice.csv`). Não usar para treinar.
- [ ] Exportar quadros: `pluma.video.export_frames(video, saida, every_s=...)` gera o índice com vídeo e tempo.
