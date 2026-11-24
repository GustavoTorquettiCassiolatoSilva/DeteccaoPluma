"""Diagnóstico (24/11/2026): pico de memória (RAM + swap) para só CARREGAR o SAM 3 (nenhum quadro processado).
Uso: YOLO_AUTOINSTALL=false systemd-run --user --scope -p MemoryMax=5100M -p MemorySwapMax=3G .venv/bin/python experimentos/sam3_pico_memoria.py"""
import threading, time
pico = {"rss": 0, "swap": 0, "tot": 0}
def amostra():
    while True:
        d = {}
        for ln in open("/proc/self/status"):
            if ln.startswith(("VmRSS:", "VmSwap:")):
                k, v = ln.split(":"); d[k] = int(v.split()[0]) // 1024
        t = d.get("VmRSS", 0) + d.get("VmSwap", 0)
        if t > pico["tot"]:
            pico.update(rss=d.get("VmRSS", 0), swap=d.get("VmSwap", 0), tot=t)
        time.sleep(0.2)
threading.Thread(target=amostra, daemon=True).start()
t = time.time()
from ultralytics.models.sam import SAM3SemanticPredictor
import numpy as np
p = SAM3SemanticPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", model="modelos/sam3.pt", half=False, save=False, verbose=False))
p.setup_model(None)
time.sleep(1)
print(f"carregado em {time.time() - t:.0f} s | pico RAM+swap = {pico['tot']} MB (RAM {pico['rss']} MB, swap {pico['swap']} MB)", flush=True)
