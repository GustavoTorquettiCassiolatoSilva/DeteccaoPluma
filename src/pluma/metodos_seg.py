"""Métodos alternativos de segmentação, comparados com o pipeline YOLO + SAM 2 quadro a quadro (etapa E2).

- SAM 2 em modo VÍDEO: inicia com uma máscara de referência num quadro-semente e propaga pelo trecho
  (memória temporal do SAM 2). Não usa o YOLO depois da semente.
- SAM 3 com prompt de TEXTO ("smoke"): segmenta sem cliques e sem YOLO; também serve de detector (caixa
  = envoltória da máscara). Pesos sam3.pt vêm do Hugging Face (facebook/sam3, acesso sob licença).
- Limiar de escurecimento: fumaça ESCURA contra céu claro (Otsu acima do topo da chaminé, componente
  ligado à chaminé). Só REFERÊNCIA: falha em pluma branca de vapor (notebook 01) e com objetos escuros.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

from .segmentation import Detection, largest_component


def iou(a, b):
    """IoU entre máscaras; None (sem previsão) conta como máscara vazia."""
    a = np.zeros_like(b, bool) if a is None else a.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def dark_smoke_mask(frame_rgb, source_xy, raio_semente_px=12, margem_abaixo_px=0):
    """Fumaça mais escura que o céu: limiar de Otsu nas linhas acima do topo da chaminé.

    Fica só o componente escuro que encosta numa semente logo acima da chaminé (exclui árvores, prédios
    e outras regiões escuras desconexas). Devolve a máscara (pode ser vazia).
    """
    from skimage.filters import threshold_otsu

    g = cv2.GaussianBlur(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)
    H, W = g.shape
    sx, sy = (int(round(v)) for v in source_xy)
    y_lim = int(np.clip(sy + margem_abaixo_px, 1, H))
    acima = g[:y_lim]
    thr = float(threshold_otsu(acima))
    escuro = np.zeros((H, W), bool)
    escuro[:y_lim] = acima < thr
    semente = np.zeros((H, W), bool)
    yy, xx = np.ogrid[:H, :W]
    semente[((xx - sx) ** 2 + (yy - (sy - raio_semente_px)) ** 2) <= raio_semente_px**2] = True
    lab, n = ndi.label(escuro)
    ids = np.unique(lab[semente & escuro])
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros((H, W), bool)
    return largest_component(np.isin(lab, ids))


def _clip(video, quadros, destino, fps_saida=10.0):
    """Grava os `quadros` (lista de índices, em qualquer ordem, inclusive decrescente) num mp4 temporário."""
    cap = cv2.VideoCapture(str(video))
    lo, hi = min(quadros), max(quadros)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(lo))
    precisa, guardados = set(quadros), {}
    for i in range(int(lo), int(hi) + 1):
        ok, bgr = cap.read()
        if not ok:
            break
        if i in precisa:
            guardados[i] = bgr
    cap.release()
    gravados = [q for q in quadros if q in guardados]
    if gravados:
        out = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps_saida, guardados[gravados[0]].shape[1::-1])
        for q in gravados:
            out.write(guardados[q])
        out.release()
    return gravados


def sam2_video_propagate(video, quadro_semente, quadro_fim, mascara_semente, pesos, imgsz=1024, passo=3):
    """SAM 2 em modo vídeo: máscara no quadro-semente, propagada até `quadro_fim` (inclusive).

    quadro_fim < quadro_semente = propaga PARA TRÁS (clipe em ordem reversa: o SAM 2 do ultralytics só anda
    para frente). passo: 1 a cada `passo` quadros (3 = 10 fps num vídeo de 30 fps; ~6,5 s por quadro na CPU).
    mascara_semente: (H, W) = um objeto, ou (N, H, W) = N objetos (várias plumas, rastreadas juntas, sem sobreposição).
    Devolve {quadro: máscara (H, W) ou (N, H, W)}, incluindo a semente. Avaliar só nos OUTROS quadros.
    O ultralytics descarta objetos vazios na saída; a ordem é refeita pelo índice do objeto (boxes.cls).
    """
    from ultralytics.models.sam import SAM2VideoPredictor

    s, f = int(quadro_semente), int(quadro_fim)
    quadros = list(range(s, f + 1, passo)) if f >= s else list(range(s, f - 1, -passo))
    um = mascara_semente.ndim == 2
    sem = mascara_semente[None] if um else mascara_semente
    N, H, W = sem.shape
    if len(quadros) == 1:
        return {s: mascara_semente.astype(bool)}
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "trecho.mp4"
        idx = _clip(video, quadros, clip)
        pred = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz,
                                                 model=str(pesos), save=False, verbose=False))
        out = {}
        for k, r in enumerate(pred(source=str(clip), masks=list(sem.astype(np.uint8)), stream=True)):
            m = np.zeros((N, H, W), bool)
            if r.masks is not None and len(r.masks.data):
                objs = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.arange(len(r.masks.data))
                for o, mm in zip(objs, r.masks.data.cpu().numpy()):
                    if mm.shape != (H, W):
                        mm = cv2.resize(mm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                    m[o] = mm.astype(bool)
            out[idx[k]] = m[0] if um else m
        assert len(out) == len(idx), (len(out), len(idx))
    return out


def sam2_video_bidirectional(video, quadro_semente, quadro_ini, quadro_fim, mascara_semente, pesos, passo=3, imgsz=1024):
    """Propaga a semente para trás até `quadro_ini` e para frente até `quadro_fim` (a semente pode estar no meio)."""
    out = {}
    if quadro_ini < quadro_semente:
        out.update(sam2_video_propagate(video, quadro_semente, quadro_ini, mascara_semente, pesos, imgsz, passo))
    if quadro_fim > quadro_semente:
        out.update(sam2_video_propagate(video, quadro_semente, quadro_fim, mascara_semente, pesos, imgsz, passo))
    out[int(quadro_semente)] = mascara_semente.astype(bool)
    return out


def memoria_disponivel_mb():
    """MemAvailable do Linux em MB (None se não der para ler)."""
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1024
    except OSError:
        return None
    return None


class Sam3TextDetector:
    """SAM 3 com prompt de texto: devolve Detection(caixa envolvente, confiança máxima, união das máscaras).

    Substitui o YOLO (e o SAM 2) quando não há detector treinado para o caso. conf = limiar das instâncias.
    """

    def __init__(self, pesos, texto="smoke", conf=0.25, fator_memoria=None):
        if not Path(pesos).exists():
            raise FileNotFoundError(f"pesos do SAM 3 não encontrados: {pesos} (baixar de huggingface.co/facebook/sam3).")
        # mesma regra do SAM 3 de reserva (decisão do usuário, 24/11/2026): RAM disponível + swap livre − 1 GB >= 2,2 × pesos
        # (06/12/2026; antes contava só a RAM e recusava com 4,9 GB de RAM + 4 GB de swap livres)
        from .sam3_reserva import FATOR_MEMORIA, cabe, memoria_mb

        livre = memoria_disponivel_mb()
        if livre is not None:   # carregar sem memória trava a máquina (noite de 24/11/2026: morto com 3 GB)
            c = cabe(pesos, fator=FATOR_MEMORIA if fator_memoria is None else fator_memoria, mem=(livre, memoria_mb()[1]))
            if not c["ok"]:
                raise MemoryError(f"SAM 3 sem memória: {c['motivo']}. Rode sob systemd-run com MemorySwapMax (ver README).")
        from ultralytics.models.sam import SAM3SemanticPredictor

        self.texto, self.conf = texto, conf
        self.pred = SAM3SemanticPredictor(overrides=dict(conf=conf, task="segment", mode="predict", model=str(pesos),
                                                         half=False, save=False, verbose=False))

    def _instancias(self, frame_rgb):
        self.pred.set_image(np.ascontiguousarray(frame_rgb[..., ::-1]))
        r = self.pred(text=[self.texto])[0]
        if r.masks is None or len(r.masks.data) == 0:
            return [], []
        H, W = frame_rgb.shape[:2]
        ms = r.masks.data.cpu().numpy().astype(bool)
        if ms.shape[1:] != (H, W):
            ms = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in ms])
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) == len(ms) else np.full(len(ms), np.nan)
        return list(ms), [float(c) for c in conf]

    @staticmethod
    def _det(m, c):
        ys, xs = np.nonzero(m)
        return Detection((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), c, m)

    def __call__(self, frame_rgb):
        """União das instâncias (interface de uma pluma só)."""
        ms, cs = self._instancias(frame_rgb)
        ms = [m for m in ms if m.any()]
        return self._det(np.any(ms, axis=0), float(np.nanmax(cs))) if ms else None

    def detect_all(self, frame_rgb):
        """Uma Detection por instância (várias plumas), em ordem de confiança."""
        ms, cs = self._instancias(frame_rgb)
        return sorted((self._det(m, c) for m, c in zip(ms, cs) if m.any()), key=lambda d: -(d.conf if d.conf == d.conf else 0))


def process_segments_sam2video(path, trechos, sementes_por_trecho, results_dir, pesos, target_fps=5, passo=3,
                               ident_params=None, chamines=None, fontes_de=None, zoom_de=None):
    """Segmentação padrão: SAM 2 em modo vídeo, uma semente por pluma e trecho, propagada para trás e para frente.

    sementes_por_trecho: um item por trecho, saída de sementes.escolher_multi ({"sementes": {id: semente}}) ou,
    na forma antiga, uma semente só (dict com "mascara"; vira a chaminé principal). Plumas com semente no mesmo
    quadro são propagadas juntas (SAM 2 multiobjeto, sem sobreposição); sementes em quadros diferentes, em
    rodadas separadas (aí um contato entre elas fica só registrado). Máscaras propagadas ficam em cache
    (<pasta>/masks/f<quadro>_<id>.png). Devolve (df, pastas, eventos) como video.process_segments, com colunas
    extras origem ("semente"/"propagada"), fonte_semente e dist_semente (quadros, com sinal).
    """
    import hashlib
    import json

    import pandas as pd

    from .plumas import fusoes
    from .video import _extras, _salvar_plumas, cache_dir, cache_identity, load_mask_file, sampled_indices

    chamines = list(chamines or ["C1"])
    mascaras, extras, pastas, tempos, trecho_de = {}, {}, {}, {}, {}
    fps = cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0
    for i, (tr, sem) in enumerate(zip(trechos, sementes_por_trecho)):
        sems = sem["sementes"] if "sementes" in sem else {chamines[0]: sem}
        quadros, step = sampled_indices(path, target_fps, tr["t0_s"], tr["t1_s"])
        if step % passo:
            raise ValueError(f"passo do vídeo ({passo}) deve dividir o passo da análise ({step} quadros).")
        for cid, s in sems.items():
            if int(s["quadro"]) not in quadros:
                raise ValueError(f"semente de {cid} no quadro {s['quadro']}, fora dos quadros analisados do trecho {i}.")
        desc = {cid: dict(quadro=int(s["quadro"]), fonte=s["fonte"],
                          mascara=hashlib.sha256(np.packbits(s["mascara"]).tobytes()).hexdigest()[:12])
                for cid, s in sorted(sems.items())}
        ident = cache_identity(path, fps_analise=target_fps, t0_s=tr["t0_s"], t1_s=tr["t1_s"], modo="sam2_video",
                               passo=passo, pesos=Path(pesos).name, sementes=desc, **(ident_params or {}))
        d = cache_dir(results_dir, ident)
        mdir, idf, feito = d / "masks", d / "identidade.json", d / "video_multi.json"
        if not (feito.exists() and idf.exists() and json.loads(idf.read_text()) == ident):
            mdir.mkdir(parents=True, exist_ok=True)
            for f in mdir.glob("f*.png"):
                f.unlink()
            grupos = {}
            for cid, s in sems.items():
                grupos.setdefault(int(s["quadro"]), []).append(cid)
            for q0, cids in grupos.items():
                pilha = np.stack([sems[c]["mascara"].astype(bool) for c in cids])
                prop = sam2_video_bidirectional(path, q0, quadros[0], quadros[-1], pilha if len(cids) > 1 else pilha[0],
                                                pesos, passo=passo)
                for q in quadros:
                    m = prop.get(q)
                    if m is None:
                        continue
                    m = m if len(cids) > 1 else m[None]
                    for c, mm in zip(cids, m):
                        if mm.any():
                            cv2.imwrite(str(mdir / f"f{q:06d}_{c}.png"), mm.astype(np.uint8) * 255)
            idf.write_text(json.dumps(ident, indent=1, sort_keys=True))
            feito.write_text(json.dumps(dict(quadros=quadros, plumas=sorted(sems))))
        for q in quadros:
            pastas[q], tempos[q], trecho_de[q] = d, round(q / fps, 4), i
            for c, s in sems.items():
                m = load_mask_file(mdir / f"f{q:06d}_{c}.png")
                if m is not None:
                    mascaras[(q, c)] = m
                extras[(q, c)] = dict(origem="semente" if q == int(s["quadro"]) else "propagada", fonte_semente=s["fonte"],
                                      dist_semente=q - int(s["quadro"]))
    base = _extras(mascaras, pastas, chamines, trechos, trecho_de, fontes_de, zoom_de)
    for k, v in extras.items():
        base.setdefault(k, {}).update(v)
    eventos = []
    for q in sorted(pastas):
        por_id = {pid: m for (qq, pid), m in mascaras.items() if qq == q}
        for a, b in fusoes(por_id):
            eventos.append(dict(quadro=q, tipo="contato", ids=f"{a}+{b}", detalhe="máscaras se tocam; IDs mantidos"))
    df = _salvar_plumas(mascaras, pastas, chamines, tempos, trecho_de, base)
    return df, pastas, pd.DataFrame(eventos, columns=["quadro", "tipo", "ids", "detalhe"])
