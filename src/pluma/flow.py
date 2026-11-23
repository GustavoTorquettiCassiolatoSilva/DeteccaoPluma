"""Fluxo óptico (Farnebäck): velocidade de advecção da pluma e vorticidade (indicador de vórtices)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def farneback(prev_gray, next_gray):
    """Fluxo (H, W, 2) em px/quadro."""
    return cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 4, 25, 3, 7, 1.5, 0)


def advection(flow, mask, fps, mpp):
    """Mediana do fluxo dentro da máscara -> velocidade aparente (m/s) e direção na imagem (graus)."""
    u, v = np.median(flow[..., 0][mask]), np.median(flow[..., 1][mask])
    return dict(vx_px_frame=float(u), vy_px_frame=float(v), speed_m_s=float(np.hypot(u, v) * fps * mpp),
                dir_img_deg=float(np.degrees(np.arctan2(-v, u))))


def advection_series(frames, load_mask, mpp=None):
    """Advecção aparente em TODOS os pares consecutivos de `frames` (iterador de (índice, t, RGB)).

    O fluxo de Farnebäck g0 -> g1 está nas posições do quadro ANTERIOR; por isso usa-se a máscara
    do quadro anterior (`load_mask(índice)` -> máscara ou None). Pares sem máscara no quadro
    anterior ficam de fora (lacuna: não se infere movimento sem detecção, §8 do guia).
    Lê os quadros em fluxo contínuo (só 2 na memória). Velocidades em px/s; em m/s se `mpp`.
    Não desconta o movimento da câmera (câmera na mão: ver etapa E4).
    """
    import pandas as pd

    rows, prev = [], None
    for idx, t, frame in frames:
        g = to_gray(frame)
        if prev is not None:
            i0, t0, g0 = prev
            m = load_mask(i0)
            if m is not None and m.any():
                dt = float(t - t0)
                a = advection(farneback(g0, g), m, 1.0 / dt, mpp or 1.0)
                rows.append(dict(frame0=i0, frame1=idx, t_s=float(t0), dt_s=dt,
                                 vx_px_s=a["vx_px_frame"] / dt, vy_px_s=a["vy_px_frame"] / dt,
                                 dir_img_deg=a["dir_img_deg"], speed_m_s=a["speed_m_s"] if mpp else np.nan))
        prev = (idx, t, g)
    cols = ["frame0", "frame1", "t_s", "dt_s", "vx_px_s", "vy_px_s", "dir_img_deg", "speed_m_s"]
    return pd.DataFrame(rows, columns=cols)


def _amostra(campo, x, y):
    """Valor de `campo` (H, W, 2) nas posições (x, y) (mapas (H, W); bilinear)."""
    return np.stack([cv2.remap(campo[..., k].astype(np.float32), x.astype(np.float32), y.astype(np.float32),
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in (0, 1)], -1)


def pixels_validos(g0, g1, mask, fwd, bwd, grad_pct=50.0, dif_pct=50.0, fb_max_px=1.0):
    """Pixels da máscara em que o fluxo é confiável (E4):
    - textura: |gradiente| de g0 >= percentil grad_pct dentro da máscara (miolo liso não tem fluxo mensurável);
    - movimento: |g1 - g0| >= percentil dif_pct dentro da máscara (a borda de uma pluma estacionária tem gradiente,
      mas não se move: sem isso ela puxa a mediana para zero);
    - consistência ida e volta: |fwd(p) + bwd(p + fwd(p))| <= fb_max_px.
    """
    m = mask.astype(bool)
    if not m.any():
        return m
    gx, gy = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    dif = np.abs(cv2.GaussianBlur(g1.astype(np.float32) - g0.astype(np.float32), (5, 5), 0))
    ok = m & (grad >= np.percentile(grad[m], grad_pct)) & (dif >= np.percentile(dif[m], dif_pct))
    ys, xs = np.nonzero(ok)
    if xs.size:   # volta: bwd amostrado em p + fwd(p) (mapas do tamanho do quadro, como o cv2.remap exige)
        H, W = g0.shape
        xb = np.zeros((H, W), np.float32)
        yb = np.zeros((H, W), np.float32)
        xb[ys, xs], yb[ys, xs] = xs + fwd[ys, xs, 0], ys + fwd[ys, xs, 1]
        bb = _amostra(bwd, xb, yb)
        err = np.hypot(fwd[..., 0] + bb[..., 0], fwd[..., 1] + bb[..., 1])
        ok &= err <= fb_max_px
    return ok


def fluxo_textura(g0, g1, mask, cam_dxdy=(0.0, 0.0), grad_pct=50.0, dif_pct=50.0, fb_max_px=1.0):
    """Velocidade da fumaça entre g0 e g1 (px por par) só nos pixels confiáveis (`pixels_validos`), descontado o
    deslocamento da câmera `cam_dxdy` (topo da chaminé medido pelo registro; não é estabilização: a imagem não é
    deformada, só se subtrai o vetor). Devolve dict(vx, vy, n, frac, xs, ys, dx, dy) com dx, dy por pixel válido."""
    fwd, bwd = farneback(g0, g1), farneback(g1, g0)
    ok = pixels_validos(g0, g1, mask, fwd, bwd, grad_pct, dif_pct, fb_max_px)
    ys, xs = np.nonzero(ok)
    n_m = int(mask.sum())
    if xs.size == 0:
        return dict(vx=np.nan, vy=np.nan, n=0, frac=0.0, xs=xs, ys=ys, dx=np.array([]), dy=np.array([]))
    dx, dy = fwd[ys, xs, 0] - cam_dxdy[0], fwd[ys, xs, 1] - cam_dxdy[1]
    return dict(vx=float(np.median(dx)), vy=float(np.median(dy)), n=int(xs.size), frac=xs.size / max(n_m, 1),
                xs=xs, ys=ys, dx=dx, dy=dy)


def fluxo_lk(g0, g1, mask, cam_dxdy=(0.0, 0.0), max_pontos=300, fb_max_px=1.0):
    """2º estimador: pontos de canto (Shi-Tomasi) na máscara rastreados por Lucas-Kanade em pirâmide, com teste ida e
    volta; mediana do deslocamento menos a câmera. Devolve dict(vx, vy, n)."""
    p0 = cv2.goodFeaturesToTrack(g0, max_pontos, 0.01, 5, mask=mask.astype(np.uint8) * 255)
    if p0 is None or len(p0) < 3:
        return dict(vx=np.nan, vy=np.nan, n=0)
    par = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **par)
    pb, sb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **par)
    ok = (s1.ravel() == 1) & (sb.ravel() == 1) & (np.hypot(*(pb - p0).reshape(-1, 2).T) <= fb_max_px)
    if ok.sum() < 3:
        return dict(vx=np.nan, vy=np.nan, n=int(ok.sum()))
    d = (p1 - p0).reshape(-1, 2)[ok]
    return dict(vx=float(np.median(d[:, 0]) - cam_dxdy[0]), vy=float(np.median(d[:, 1]) - cam_dxdy[1]), n=int(ok.sum()))


def subida_por_altura(r, topo_y, faixa_px=40.0, zoom=1.0, min_px=20):
    """Velocidade vertical de subida (px por par, + = para cima) por faixa de altura acima do topo da chaminé.
    `r`: saída de fluxo_textura. Faixas de faixa_px × zoom (na escala do quadro). Devolve lista de dicts."""
    if not r["n"]:
        return []
    h = (topo_y - r["ys"]) / zoom                      # altura acima do topo, na escala do 1º trecho (px)
    w = -r["dy"]
    out = []
    for k in range(int(np.floor(h.min() / faixa_px)), int(np.floor(h.max() / faixa_px)) + 1):
        sel = (h >= k * faixa_px) & (h < (k + 1) * faixa_px)
        if sel.sum() >= min_px:
            out.append(dict(altura0_px=k * faixa_px, altura1_px=(k + 1) * faixa_px, w=float(np.median(w[sel])), n=int(sel.sum())))
    return out


def passa_alta(gray, sigma_px=12.0, ganho=4.0):
    """Tira a escala grande (contorno da pluma, céu) e deixa a textura: g − Gauss(g, σ), recentrado em 128.
    Sem isso, num núcleo/contorno estacionário o Farnebäck dá ~0 (DEMO: −92% sem passa-alta, −6% com σ = 12 px;
    experimentos/e4_intervalo_par.py)."""
    if not sigma_px:
        return gray
    g = gray.astype(np.float32)
    return np.clip(128 + ganho * (g - cv2.GaussianBlur(g, (0, 0), float(sigma_px))), 0, 255).astype(np.uint8)


def k_do_par(fps_video, fps_analise, par="curto", dt_curto_s=0.1):
    """Quadros entre os dois quadros do par: "curto" = ~dt_curto_s (mínimo 1 quadro); "analise" = passo da análise."""
    passo = max(1, int(round(fps_video / fps_analise)))
    if par == "analise":
        return passo
    if par != "curto":
        raise ValueError(f"fluxo.par deve ser 'curto' ou 'analise', não {par!r}.")
    return int(min(passo, max(1, round(dt_curto_s * fps_video))))


def movimento(path, quadros, plumas, carregar, fps_video, k, trecho_de, cam_xy=None, topo_y=None, zoom_de=None,
              mpp_de=None, sigma_pa=12.0, grad_pct=50.0, dif_pct=50.0, fb_max_px=1.0, faixa_px=40.0, lk=True):
    """Movimento aparente de cada pluma em pares (q, q + k) a partir de cada quadro analisado q (máscara de q; nada
    interpolado). cam_xy(q) -> (x, y) do topo da chaminé principal pelo registro (deslocamento da câmera entre q e
    q + k é subtraído; None = câmera fixa). topo_y(q, pluma) -> y do topo da chaminé da pluma (subida por altura).
    Devolve (pares, alturas): pares com vx/w (px/s; w > 0 = subindo), fração de pixels válidos, câmera, LK e m/s;
    alturas com a subida mediana por faixa de altura acima do topo."""
    from .video import read_frame

    rows, alt = [], []
    for q in quadros:
        q1 = q + k
        try:
            g0r, g1r = to_gray(read_frame(path, q)), to_gray(read_frame(path, q1))
        except (ValueError, IndexError, cv2.error):
            continue
        g0, g1 = passa_alta(g0r, sigma_pa), passa_alta(g1r, sigma_pa)
        cam = (0.0, 0.0)
        if cam_xy is not None:
            a, b = cam_xy(q), cam_xy(q1)
            cam = (b[0] - a[0], b[1] - a[1]) if None not in (a, b) and np.all(np.isfinite([*a, *b])) else (np.nan, np.nan)
        dt = k / fps_video
        z = zoom_de(q) if zoom_de else 1.0
        mpp = mpp_de(q) if mpp_de else np.nan
        for pid in plumas:
            m = carregar(q, pid)
            if m is None or not m.any():
                continue
            if not np.all(np.isfinite(cam)):
                rows.append(dict(frame0=q, frame1=q1, t_s=q / fps_video, dt_s=dt, trecho=trecho_de[q], pluma=pid,
                                 motivo="registro da câmera falhou no par"))
                continue
            r = fluxo_textura(g0, g1, m, cam, grad_pct, dif_pct, fb_max_px)
            row = dict(frame0=q, frame1=q1, t_s=q / fps_video, dt_s=dt, trecho=trecho_de[q], pluma=pid,
                       vx_px_s=r["vx"] / dt, w_px_s=-r["vy"] / dt, n_validos=r["n"], frac_validos=r["frac"],
                       cam_dx_px=cam[0], cam_dy_px=cam[1], zoom=z, mpp=mpp,
                       x_ancora=float(np.median(r["xs"])) if r["n"] else np.nan,
                       y_ancora=float(np.median(r["ys"])) if r["n"] else np.nan)
            if lk:
                l = fluxo_lk(g0, g1, m, cam, fb_max_px=fb_max_px)
                row.update(lk_vx_px_s=l["vx"] / dt, lk_w_px_s=-l["vy"] / dt, n_lk=l["n"])
            row.update(vx_m_s=row["vx_px_s"] * mpp, w_m_s=row["w_px_s"] * mpp)
            rows.append(row)
            if topo_y is not None:
                ty = topo_y(q, pid)
                if ty is not None and np.isfinite(ty):
                    for h in subida_por_altura(r, ty, faixa_px, z):
                        alt.append(dict(frame0=q, trecho=trecho_de[q], pluma=pid, t_s=q / fps_video,
                                        altura0_px=h["altura0_px"], altura1_px=h["altura1_px"], w_px_s=h["w"] / dt,
                                        n=h["n"], w_m_s=h["w"] / dt * mpp))
    cols = ["frame0", "frame1", "t_s", "dt_s", "trecho", "pluma", "vx_px_s", "w_px_s", "n_validos", "frac_validos",
            "cam_dx_px", "cam_dy_px", "zoom", "mpp", "x_ancora", "y_ancora", "lk_vx_px_s", "lk_w_px_s", "n_lk",
            "vx_m_s", "w_m_s", "motivo"]
    pares = pd.DataFrame(rows)
    for c in cols:
        if c not in pares:
            pares[c] = np.nan
    return pares[cols], pd.DataFrame(alt, columns=["frame0", "trecho", "pluma", "t_s", "altura0_px", "altura1_px",
                                                   "w_px_s", "n", "w_m_s"])


def extensao_ao_longo(mask, vx, w, pct=(5, 95)):
    """Extensão (px) da máscara ao longo da direção do movimento (vx, w; w > 0 = para cima), entre os percentis pct
    da projeção dos pixels. NaN se não houver direção."""
    n = float(np.hypot(vx, w))
    ys, xs = np.nonzero(mask)
    if not n or not np.isfinite(n) or xs.size == 0:
        return np.nan
    proj = (xs * vx - ys * w) / n            # y da imagem cresce para baixo: subir = −y
    lo, hi = np.percentile(proj, pct)
    return float(hi - lo)


def tempo_renovacao(extensao_px, vx, w):
    """τ (s) = extensão da pluma na direção do movimento ÷ velocidade (tudo em px e px/s: não depende da escala).
    Para a pluma deitada pelo vento equivale a L/U; para a vertical, altura visível / subida."""
    v = float(np.hypot(vx, w))
    return float(extensao_px / v) if v > 0 and np.isfinite(extensao_px) else np.nan


def vorticity(flow, fps):
    """dv/dx - du/dy em 1/s (y da imagem aponta para baixo: positivo = horário na tela)."""
    return (np.gradient(flow[..., 1], axis=1) - np.gradient(flow[..., 0], axis=0)) * fps


def vortex_stats(flow, mask, fps, omega_thr=None, min_px=30):
    """RMS da vorticidade na máscara e nº de regiões com |w| > omega_thr (1/s).

    Para comparar vídeos (ex.: original vs super-resolução), use o MESMO omega_thr em ambos
    e min_px proporcional à resolução.
    """
    w = vorticity(flow, fps)
    rms = float(np.sqrt(np.mean(w[mask] ** 2)))
    thr = 2 * rms if omega_thr is None else omega_thr
    lab, n = ndi.label((np.abs(w) > thr) & mask)
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)) if n else []
    return dict(omega_rms=rms, omega_thr=float(thr), n_vortices=int(np.sum(np.asarray(sizes) >= min_px)))
