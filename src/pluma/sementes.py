"""Semente do SAM 2 em modo vídeo: máscara inicial de cada trecho, obtida sem cliques sempre que possível.

Ordem (config `segmentacao.sementes`):
1. "sam3_texto": SAM 3 com prompt de texto no 1º quadro analisado do trecho (só se os pesos existirem);
2. "deteccao":   o detector da config (YOLO/Roboflow) + SAM 2 no 1º quadro analisado do trecho;
3. "cliques":    cliques salvos (comece com 1 a 3; em Joinville 3 cliques deram IoU 0,30-0,42 no 1º trecho) (data/sementes/<vídeo>/f<quadro>.json), em qualquer quadro do trecho.
Toda semente AUTOMÁTICA passa por `validar`: no vídeo de Joinville o YOLO + SAM 2 devolveu o céu (~40% do
quadro), e uma semente assim estragaria o trecho inteiro. Cada tentativa fica registrada (fonte, aceita?, motivo).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .segmentation import postprocess, segment_in_box


class SementeAusente(RuntimeError):
    def __init__(self, trecho, tentativas):
        self.trecho, self.tentativas = trecho, tentativas
        txt = "; ".join(f"{t['fonte']}: {t['motivo']}" for t in tentativas)
        super().__init__(f"trecho {trecho}: nenhuma semente ({txt}). Marque cliques no 1º quadro do trecho "
                         "(célula de sementes por cliques do notebook 02).")


def _disco_acima(shape, fonte_xy, raio):
    H, W = shape
    sx, sy = fonte_xy
    yy, xx = np.ogrid[:H, :W]
    return (xx - sx) ** 2 + (yy - (sy - 1.5 * raio)) ** 2 <= raio**2


def componente_da_chamine(mask, fonte_xy, raio=8.0):
    """Só os componentes que encostam no disco logo acima do topo da chaminé (a pluma sai dela)."""
    lab, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    ids = np.unique(lab[_disco_acima(mask.shape, fonte_xy, raio) & (lab > 0)])
    return np.isin(lab, ids) if len(ids) else mask.astype(bool)


def validar(mask, fonte_xy, zoom=1.0, area_max=0.35, area_min=0.001, cobertura_min=0.3, raio=8.0):
    """(aceita, motivo). Rejeita máscara vazia, grande demais (céu), pequena demais ou longe da chaminé.

    area_max: fração do quadro (vídeo feito de perto: a pluma pode passar de 35%; ajustar na config).
    cobertura_min: fração mínima coberta de um disco de raio `raio`*zoom px centrado 1,5 raio acima do topo
    da chaminé (cobertura_min = 0 desliga o critério).
    """
    if mask is None or not mask.any():
        return False, "máscara vazia"
    frac = float(mask.mean())
    if frac > area_max:
        return False, f"cobre {frac:.0%} do quadro (> {area_max:.0%}): provavelmente céu/nuvem"
    if frac < area_min:
        return False, f"cobre só {frac:.2%} do quadro"
    if fonte_xy is not None:
        d = _disco_acima(mask.shape, fonte_xy, raio * zoom)
        cob = float(mask[d].mean()) if d.any() else 0.0
        if cob < cobertura_min:
            return False, f"não sai da chaminé (cobre {cob:.0%} da região logo acima do topo)"
    return True, f"aceita ({frac:.1%} do quadro)"


def carregar_cliques(pasta, quadros):
    """Cliques salvos pela ferramenta de anotação para algum dos `quadros` (o mais cedo). None se não houver."""
    pasta = Path(pasta) if pasta else None
    if pasta is None or not pasta.exists():
        return None
    for q in sorted(int(x) for x in quadros):
        p = pasta / f"f{q:06d}.json"
        if p.exists():
            d = json.loads(p.read_text())
            return dict(quadro=q, pontos=[tuple(x) for x in d["pontos"]], rotulos=list(d["rotulos"]), arquivo=str(p))
    return None


def escolher(trecho, quadros, ler_quadro, fonte_de, ordem=("sam3_texto", "deteccao", "cliques"), sam3=None,
             detector=None, segmenter=None, prompt="interior", pasta_cliques=None, sam2_cliques=None, zoom_de=None,
             area_max=0.35, cobertura_min=0.3, raio_px=8.0):
    """Semente de um trecho seguindo `ordem`. Devolve dict(quadro, mascara, fonte, tentativas, ...).

    quadros: quadros analisados do trecho (o 1º recebe as tentativas automáticas); ler_quadro(q) -> RGB;
    fonte_de(q) -> (x, y) do topo da chaminé; zoom_de(q) -> zoom em relação ao 1º trecho.
    sam3: Sam3TextDetector ou None (pesos ausentes); sam2_cliques: Sam2Interativo (para os cliques).
    area_max, cobertura_min, raio_px: critérios de `validar` (config segmentacao.semente_*).
    """
    q0 = int(quadros[0])
    tentativas, frame0 = [], None

    def zoom(q):
        return zoom_de(q) if zoom_de else 1.0

    for fonte in ordem:
        if fonte in ("sam3_texto", "deteccao"):
            if fonte == "sam3_texto" and sam3 is None:
                tentativas.append(dict(fonte=fonte, quadro=q0, aceita=False, motivo="pesos do SAM 3 ausentes"))
                continue
            if fonte == "deteccao" and detector is None:
                tentativas.append(dict(fonte=fonte, quadro=q0, aceita=False, motivo="sem detector"))
                continue
            frame0 = ler_quadro(q0) if frame0 is None else frame0
            det = (sam3 if fonte == "sam3_texto" else detector)(frame0)
            if det is None:
                tentativas.append(dict(fonte=fonte, quadro=q0, aceita=False, motivo="nada detectado"))
                continue
            m = det.mask
            if m is None and segmenter is not None:
                m = segment_in_box(frame0, det.box, segmenter, prompt)
            m = None if m is None else componente_da_chamine(postprocess(m, "largest" if fonte == "deteccao" else "none"),
                                                             fonte_de(q0), raio_px * zoom(q0))
            ok, motivo = validar(m, fonte_de(q0), zoom(q0), area_max, cobertura_min=cobertura_min, raio=raio_px)
            tentativas.append(dict(fonte=fonte, quadro=q0, aceita=ok, motivo=motivo,
                                   conf=None if det.conf is None else float(det.conf)))
            if ok:
                return dict(trecho=trecho, quadro=q0, mascara=m, fonte=fonte, tentativas=tentativas)
        elif fonte == "cliques":
            c = carregar_cliques(pasta_cliques, quadros)
            if c is None:
                tentativas.append(dict(fonte=fonte, quadro=None, aceita=False, motivo=f"sem cliques salvos em {pasta_cliques}"))
                continue
            if sam2_cliques is None:
                tentativas.append(dict(fonte=fonte, quadro=c["quadro"], aceita=False, motivo="sem SAM 2 para os cliques"))
                continue
            fr = ler_quadro(c["quadro"])
            sam2_cliques.set_image(fr, ("semente", c["quadro"]))
            m = sam2_cliques(c["pontos"], c["rotulos"])
            ok, motivo = validar(m, fonte_de(c["quadro"]), zoom(c["quadro"]), area_max, cobertura_min=cobertura_min, raio=raio_px)
            # cliques são decisão humana: a semente é aceita mesmo se a validação reclamar (fica registrado)
            tentativas.append(dict(fonte=fonte, quadro=c["quadro"], aceita=m is not None and bool(m.any()),
                                   motivo=motivo, n_cliques=len(c["pontos"]), arquivo=c["arquivo"]))
            if m is not None and m.any():
                return dict(trecho=trecho, quadro=c["quadro"], mascara=m, fonte=fonte, tentativas=tentativas,
                            cliques=dict(pontos=c["pontos"], rotulos=c["rotulos"]))
        else:
            raise ValueError(f"fonte de semente desconhecida: {fonte}")
    raise SementeAusente(trecho, tentativas)
