"""F4: SAM 3 (texto) cabe na máquina? Roda com limite de memória (systemd-run ... MemoryMax). Se estourar, só este
processo morre. Imprime o tempo de carga e, se carregar, o tempo por quadro reduzido de Moorburg e Joinville."""
import resource
import time

import cv2

from pluma import metodos_seg as ms, paths, video as vid

root = paths.project_root()
t = time.time()
print("carregando modelos/sam3.pt (3,4 GB)...", flush=True)
d = ms.Sam3TextDetector(root / "modelos" / "sam3.pt", "smoke", conf=0.25)
for nome, video, q in (("Moorburg", "data/moorburg_2017_commons.webm", 1020), ("Joinville", "data/joinville_ure_2025-11-24.mp4", 48)):
    f = vid.read_frame(video, q)
    f = cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2)) if f.shape[1] > 1000 else f
    t = time.time()
    r = d.detect_all(f)
    print(nome, q, f.shape, f"{time.time() - t:.1f} s", [(tuple(int(v) for v in x.box), round(float(x.conf), 2)) for x in r], flush=True)
print("pico de memória (MB):", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
