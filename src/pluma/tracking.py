"""Associação entre quadros consecutivos: deslocamento do centroide, sobreposição de máscaras e lacunas.

O deslocamento está em PIXELS (aparente). Não é velocidade física nem trajetória prevista, e não
se calcula deslocamento através de lacunas longas sem detecção.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plume_metrics import apparent_attributes


def detection_gaps(df, min_gap_s):
    """Períodos entre detecções separadas por mais de `min_gap_s` (tabela de process_video)."""
    det = df[df.detected]
    dt = np.diff(det.t_s.values)
    i = np.nonzero(dt > min_gap_s)[0]
    out = pd.DataFrame(dict(ultima_deteccao_s=det.t_s.values[i], proxima_deteccao_s=det.t_s.values[i + 1]))
    out["lacuna_s"] = out.proxima_deteccao_s - out.ultima_deteccao_s
    return out


def consecutive_table(ok, load, max_gap_s=None, iou_min=0.3):
    """Atributos aparentes por quadro + deslocamento do centroide e IoU com o quadro anterior.

    `ok`: detecções (colunas frame, t_s); `load(frame)` devolve a máscara. Quando o intervalo
    até a detecção anterior excede `max_gap_s` (padrão: 3x a mediana), nada é calculado entre elas.
    """
    dts = np.diff(ok.t_s.values)
    if max_gap_s is None:
        max_gap_s = 3 * float(np.median(dts)) if dts.size else np.inf
    rows, prev = [], None
    for r in ok.itertuples():
        m = load(r.frame)
        a = apparent_attributes(m)
        row = dict(frame=r.frame, t_s=r.t_s, **a)
        if prev is not None:
            dt = r.t_s - prev["t_s"]
            row.update(dt_s=dt, apos_lacuna=dt > max_gap_s)
            if dt <= max_gap_s:
                union = (m | prev["m"]).sum()
                dx, dy = a["cx"] - prev["a"]["cx"], a["cy"] - prev["a"]["cy"]
                row.update(
                    dcx_px=dx, dcy_px=dy, desloc_px=float(np.hypot(dx, dy)),
                    iou_anterior=float((m & prev["m"]).sum() / union) if union else 1.0,
                    dangulo_deg=float((a["angle_deg"] - prev["a"]["angle_deg"] + 90) % 180 - 90),
                    dvar_area_pct=100 * (a["area_px"] / prev["a"]["area_px"] - 1),
                )
        rows.append(row)
        prev = dict(t_s=r.t_s, m=m, a=a)
    out = pd.DataFrame(rows)
    if "iou_anterior" in out:
        # sem quadro anterior comparável (1º quadro, após lacuna) = indefinido (<NA>), não False
        out["consistente"] = pd.array(np.where(out.iou_anterior.notna(), out.iou_anterior >= iou_min, pd.NA),
                                      dtype="boolean")
    return out
