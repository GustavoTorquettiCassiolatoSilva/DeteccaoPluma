"""Caracterização de plumas de chaminé em vídeo, com vento (ERA5) e equação de difusão."""
import os as _os

# nada é instalado em tempo de execução pelo ultralytics (YOLO, SAM 2, SAM 3): vale para o notebook aberto à mão,
# para o pluma.rodar e para os processos filhos (decisão do usuário, 24/11/2026). Precisa vir antes de importar o ultralytics.
_os.environ["YOLO_AUTOINSTALL"] = "false"

__version__ = "0.1.0"
