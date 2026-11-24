"""Vídeo de saída com sobreposição (E3) e revisão de qualidade.

Cada quadro ANALISADO do vídeo inteiro (na taxa da análise; nada é interpolado) recebe:
- a máscara de cada pluma (cor fixa por ID, na ordem das chaminés) com contorno e rótulo do ID;
- uma caixa por pluma: a do detector (linha contínua, com a confiança) quando ele achou a pluma, senão o
  retângulo envolvente da máscara (tracejado). Caixa do detector que não contém nenhuma pluma = cinza tracejado;
- o topo de cada chaminé (+), levado pelo registro da câmera;
- uma faixa ABAIXO da imagem (não cobre a pluma) com o estado do quadro (semente, propagado, quadro a quadro,
  sem máscara ou descartado com a câmera em movimento), uma linha por pluma e a legenda.

Saídas: MP4 H.264 (yuv420p, +faststart: toca em qualquer player, inclusive abrindo o arquivo no VS Code) e um GIF
animado reduzido para exibir DENTRO do notebook (o player de vídeo embutido não tocou no VS Code, nem H.264 nem WebM;
GIF é imagem e aparece em qualquer visualizador). Codificação pelo ffmpeg do sistema ou, na falta dele, pelo do pacote
imageio-ffmpeg. Texto desenhado com PIL (DejaVu do matplotlib): cv2.putText não tem acentos.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .video import iter_frames, load_mask_file, read_frame, sampled_indices

# cores das plumas em ORDEM FIXA (a cor segue o ID, nunca a posição); da 9ª pluma em diante: cinza
CORES_IDS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COR_OUTRAS = "#9ca3af"
COR_SOLTA = (170, 170, 170)
ESTADOS = ["semente", "propagado", "quadro a quadro", "sem máscara", "descartado"]   # prioridade no quadro
ROTULO_ESTADO = {"semente": "SEMENTE", "propagado": "PROPAGADO", "quadro a quadro": "QUADRO A QUADRO",
                 "sem máscara": "SEM MÁSCARA", "descartado": "DESCARTADO"}
FUNDO_ESTADO = {"semente": (255, 255, 255), "propagado": (190, 190, 190), "quadro a quadro": (190, 190, 190),
                "sem máscara": (245, 190, 60), "descartado": (150, 30, 30)}


def cores_por_id(ids):
    """{id: (r, g, b)} na ordem dada; não reaproveita cores (9ª pluma em diante = cinza)."""
    hexes = [CORES_IDS[i] if i < len(CORES_IDS) else COR_OUTRAS for i in range(len(ids))]
    return {pid: tuple(int(h[k:k + 2], 16) for k in (1, 3, 5)) for pid, h in zip(ids, hexes)}


def _num(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------- caixas do detector

def caixas_por_quadro(path, quadros, detector, pasta, ident):
    """Caixas do detector em cada quadro (modo vídeo, em que o detector só serviu à semente). Cache em
    <pasta>/caixas_detector.jsonl com identidade conferida. Devolve {quadro: [dict(box, conf)]}."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    arq, idf = pasta / "caixas_detector.jsonl", pasta / "identidade.json"
    if idf.exists() and json.loads(idf.read_text()) != ident:
        raise ValueError(f"{pasta} contém caixas de outro vídeo/detector.")
    feitos = {}
    if arq.exists():
        for linha in arq.read_text().splitlines():
            try:
                r = json.loads(linha)
            except json.JSONDecodeError:   # última linha truncada (interrupção)
                continue
            feitos[int(r["frame"])] = r["caixas"]
    arq.write_text("".join(json.dumps(dict(frame=q, caixas=c)) + "\n" for q, c in feitos.items()))
    idf.write_text(json.dumps(ident, indent=1, sort_keys=True))
    with open(arq, "a") as fh:
        for q in (int(q) for q in quadros):
            if q in feitos:
                continue
            fr = read_frame(path, q)
            dets = detector.detect_all(fr) if hasattr(detector, "detect_all") else [d for d in [detector(fr)] if d is not None]
            feitos[q] = [dict(box=[float(v) for v in d.box], conf=None if d.conf is None else float(d.conf)) for d in dets]
            fh.write(json.dumps(dict(frame=q, caixas=feitos[q])) + "\n")
            fh.flush()
    return {int(q): feitos[int(q)] for q in quadros}


def caixas_modo_quadro(pastas):
    """{quadro: [dict(box, conf)]} das detecções guardadas pelo modo quadro (frames_multi.jsonl de cada trecho)."""
    out = {}
    for d in {Path(p) for p in pastas.values()}:
        arq = d / "frames_multi.jsonl"
        for linha in (arq.read_text().splitlines() if arq.exists() else []):
            try:
                r = json.loads(linha)
            except json.JSONDecodeError:
                continue
            out[int(r["frame"])] = r.get("caixas", [])
    return out


def _caixa_int(box, shape):
    H, W = shape[:2]
    x1, y1, x2, y2 = box
    return (int(np.clip(np.floor(x1), 0, W)), int(np.clip(np.floor(y1), 0, H)),
            int(np.clip(np.ceil(x2), 0, W)), int(np.clip(np.ceil(y2), 0, H)))


def associar_caixas(caixas, mascaras, frac_min=0.3):
    """Liga cada caixa do detector a no máximo uma pluma: a com a maior fração da máscara dentro da caixa
    (>= frac_min). Devolve ({id: caixa (com 'frac')}, [caixas sem pluma])."""
    cand = []
    for j, c in enumerate(caixas or []):
        for pid, m in mascaras.items():
            a = int(m.sum())
            if not a:
                continue
            x1, y1, x2, y2 = _caixa_int(c["box"], m.shape)
            f = float(m[y1:y2, x1:x2].sum()) / a
            if f >= frac_min:
                conf = c.get("conf")
                cand.append((f, conf if conf is not None and conf == conf else 0.0, j, pid))
    por_id, usadas = {}, set()
    for f, _, j, pid in sorted(cand, key=lambda x: (-x[0], -x[1], x[2])):
        if pid in por_id or j in usadas:
            continue
        por_id[pid] = dict(caixas[j], frac=f)
        usadas.add(j)
    return por_id, [c for j, c in enumerate(caixas or []) if j not in usadas]


def retangulo(m):
    """Retângulo envolvente (x1, y1, x2, y2) da máscara."""
    ys, xs = np.nonzero(m)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


# ---------------------------------------------------------------- estado de cada quadro

def estado_pluma(row):
    """Estado de uma linha (quadro, pluma) da tabela de detecções."""
    if not row.get("detected", False):
        return "sem máscara"
    origem = row.get("origem")
    if origem == "semente":
        return "semente"
    if origem == "propagada":
        return "propagado"
    return "quadro a quadro"


def estado_quadro(estados_plumas):
    """Estado do quadro: o de maior prioridade entre as plumas; sem linhas = descartado (fora dos trechos)."""
    for e in ESTADOS:
        if e in estados_plumas:
            return e
    return "descartado"


class Sobreposicao:
    """Monta e desenha a sobreposição de cada quadro.

    df: tabela por (quadro, pluma) do processamento (frame, t_s, trecho, pluma, detected, arquivo, fonte_x, fonte_y
    e, no modo vídeo, origem, fonte_semente, dist_semente). ids: ordem fixa das plumas (chaminés primeiro).
    caixas: {quadro: [dict(box, conf)]} do detector (None = sem caixas: só o retângulo da máscara).
    vetores: {(quadro, pluma): dict(vx_px_s, w_px_s, x, y[, vx_m_s, w_m_s])} do fluxo (E4): uma seta por pluma, com
    comprimento = deslocamento em `seta_s` segundos (None = escolhido para a seta típica ter ~12% da largura).
    """

    def __init__(self, df, ids, caixas=None, nome_detector="YOLO", fps_video=30.0, frac_min=0.3, carregar=load_mask_file,
                 vetores=None, seta_s=None, texto_direcao=None):
        self.df = df
        self.texto_direcao = texto_direcao                # linha da direção da fumaça (a)–(d) na faixa (None = sem)
        self.ids = list(ids) + sorted(set(df.pluma) - set(ids), key=lambda x: (len(str(x)), str(x)))
        self.cores = cores_por_id(self.ids)
        self.caixas = caixas or {}
        self.det = nome_detector
        self.fps_video = float(fps_video)
        self.frac_min = frac_min
        self.carregar = carregar
        self.por_q = {int(q): g for q, g in df.groupby("frame")}
        self._fontes = {}
        self.vetores = vetores or {}
        self.seta_s = seta_s
        self.linhas_pluma = 2 if self.vetores else 1      # 2ª linha por pluma: o fluxo

    def _escala_seta(self, W):
        """Segundos representados pela seta: valor 'redondo' que deixa a seta mediana com ~12% da largura."""
        if self.seta_s is None:
            v = [np.hypot(a["vx_px_s"], a["w_px_s"]) for a in self.vetores.values()]
            v = [x for x in v if np.isfinite(x) and x > 0]
            alvo = 0.12 * W / float(np.median(v)) if v else 1.0
            self.seta_s = min([0.5, 1, 2, 5, 10, 20, 30, 60], key=lambda n: abs(np.log(n / alvo)))
        return self.seta_s

    # ----- plano (dados) de um quadro
    def plano(self, q, t):
        q = int(q)
        g = self.por_q.get(q)
        if g is None:
            return dict(frame=q, t_s=float(t), trecho=None, estado="descartado", plumas=[], soltas=[])
        plumas, mascaras = [], {}
        for r in g.to_dict("records"):
            m = self.carregar(r["arquivo"]) if r.get("detected") and isinstance(r.get("arquivo"), str) else None
            if m is not None and not m.any():
                m = None
            if m is not None:
                mascaras[r["pluma"]] = m
            fx, fy = r.get("fonte_x", np.nan), r.get("fonte_y", np.nan)
            plumas.append(dict(id=r["pluma"], estado=estado_pluma(dict(r, detected=m is not None)), mascara=m,
                               fonte_xy=None if fx is None or fy is None or np.isnan(fx) or np.isnan(fy) else (fx, fy),
                               fonte_semente=r.get("fonte_semente"), dist_semente=r.get("dist_semente")))
        por_id, soltas = associar_caixas(self.caixas.get(q, []), mascaras, self.frac_min)
        for p in plumas:
            c = por_id.get(p["id"])
            if c is not None:
                p.update(caixa=tuple(c["box"]), caixa_origem="detector", conf=c.get("conf"))
            elif p["mascara"] is not None:
                p.update(caixa=retangulo(p["mascara"]), caixa_origem="mascara", conf=None)
            else:
                p.update(caixa=None, caixa_origem=None, conf=None)
        for p in plumas:
            p["vetor"] = self.vetores.get((q, p["id"])) if p["mascara"] is not None else None
        ordem = {pid: i for i, pid in enumerate(self.ids)}
        plumas.sort(key=lambda p: ordem.get(p["id"], len(ordem)))
        return dict(frame=q, t_s=float(t), trecho=int(g.trecho.iloc[0]) if "trecho" in g else None,
                    estado=estado_quadro({p["estado"] for p in plumas}), plumas=plumas, soltas=soltas)

    @staticmethod
    def linhas_tabela(plano):
        """Linhas do CSV estado_por_quadro (sem as máscaras)."""
        base = dict(frame=plano["frame"], t_s=plano["t_s"], trecho=plano["trecho"], estado_quadro=plano["estado"])
        if not plano["plumas"] and not plano["soltas"]:
            return [dict(base, pluma=None, estado_pluma=None, caixa_origem=None)]
        out = []
        for p in plano["plumas"]:
            cx = p["caixa"] or (np.nan,) * 4
            out.append(dict(base, pluma=p["id"], estado_pluma=p["estado"], fonte_semente=p["fonte_semente"],
                            dist_semente=p["dist_semente"], caixa_origem=p["caixa_origem"], conf=p["conf"],
                            x1=cx[0], y1=cx[1], x2=cx[2], y2=cx[3],
                            vx_px_s=(p.get("vetor") or {}).get("vx_px_s"), w_px_s=(p.get("vetor") or {}).get("w_px_s")))
        for c in plano["soltas"]:
            out.append(dict(base, pluma=None, estado_pluma=None, caixa_origem="detector_sem_pluma", conf=c.get("conf"),
                            x1=c["box"][0], y1=c["box"][1], x2=c["box"][2], y2=c["box"][3]))
        return out

    # ----- desenho
    def _fonte(self, tam, negrito=False):
        from PIL import ImageFont
        import matplotlib

        k = (tam, negrito)
        if k not in self._fontes:
            arq = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if negrito else "DejaVuSans.ttf")
            self._fontes[k] = ImageFont.truetype(str(arq), tam)
        return self._fontes[k]

    def _tam(self, W):
        return int(np.clip(round(W / 36), 11, 22))

    def _legenda(self):
        itens = [("solida", f"caixa do {self.det} (confiança)"), ("tracejada", f"retângulo da máscara ({self.det} não achou a pluma)"),
                 ("solta", f"{self.det} sem pluma"), ("cruz", "topo da chaminé"), ("mancha", "máscara (cor = ID)")]
        if self.vetores:
            itens.append(("seta", f"fluxo: seta = deslocamento em {_num(self.seta_s or 1, 1 if (self.seta_s or 1) % 1 else 0)} s"))
        return itens

    def _layout_legenda(self, draw, W, fs, y0):
        """Posições (x, y, tipo, texto) dos itens da legenda, quebrando linha; devolve (itens, y final)."""
        f, pad, amostra = self._fonte(fs), fs // 2, 2 * fs
        x, y, itens = pad, y0, []
        for tipo, txt in self._legenda():
            w = amostra + 4 + int(draw.textlength(txt, font=f)) + fs
            if x + w > W - pad and x > pad:
                x, y = pad, y + int(1.45 * fs)
            itens.append((x, y, tipo, txt))
            x += w
        return itens, y + int(1.45 * fs)

    def altura_faixa(self, W):
        from PIL import Image, ImageDraw

        fs = self._tam(W)
        d = ImageDraw.Draw(Image.new("RGB", (W, 10)))
        if self.vetores:
            self._escala_seta(W)
        y = fs // 2 + int(1.8 * fs) + self.linhas_pluma * len(self.ids) * int(1.45 * fs) + fs // 3
        _, yf = self._layout_legenda(d, W, fs, y)
        h = yf + fs // 2 + (int(1.45 * fs) if self.texto_direcao else 0)
        return h + (h + 0) % 2

    @staticmethod
    def _tracejado(draw, xy, cor, larg, traco=8, vao=5):
        x1, y1, x2, y2 = xy
        for (a, b), (c, d) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
            n = max(1.0, np.hypot(c - a, d - b))
            for s in np.arange(0, n, traco + vao):
                e = min(s + traco, n)
                draw.line([(a + (c - a) * s / n, b + (d - b) * s / n), (a + (c - a) * e / n, b + (d - b) * e / n)], fill=cor, width=larg)

    def _texto_pluma(self, p):
        t = f"{p['id']} · {p['estado']}"
        if p["estado"] == "propagado" and p["dist_semente"] is not None and p["dist_semente"] == p["dist_semente"]:
            dq = int(p["dist_semente"])
            t += f" {'+' if dq >= 0 else '−'}{_num(abs(dq) / self.fps_video, 1)} s da semente ({p['fonte_semente']})"
        elif p["estado"] == "semente" and p["fonte_semente"]:
            t += f" ({p['fonte_semente']})"
        if p["caixa_origem"] == "detector":
            t += f" · caixa: {self.det}" + (f" {_num(p['conf'])}" if p["conf"] is not None and p["conf"] == p["conf"] else "")
        elif p["caixa_origem"] == "mascara":
            t += " · caixa: máscara"
        return t

    def _texto_fluxo(self, p):
        v = p.get("vetor")
        if not v or not np.isfinite(v.get("w_px_s", np.nan)):
            return "fluxo: sem medida neste quadro"
        t = f"fluxo: sobe {_num(v['w_px_s'], 1)} px/s"
        if np.isfinite(v.get("w_m_s", np.nan)):
            t += f" ({_num(v['w_m_s'], 2)} m/s)"
        return t + f" · lateral {'+' if v['vx_px_s'] >= 0 else '−'}{_num(abs(v['vx_px_s']), 1)} px/s"

    @staticmethod
    def _seta(d, x0, y0, x1, y1, cor, larg):
        """Seta com contorno preto (visível em céu claro ou escuro)."""
        n = float(np.hypot(x1 - x0, y1 - y0))
        if n < 1:
            return
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        cab = max(6.0, 3.0 * larg)
        base = (x1 - ux * cab, y1 - uy * cab)
        tri = [(x1, y1), (base[0] - uy * cab * 0.6, base[1] + ux * cab * 0.6), (base[0] + uy * cab * 0.6, base[1] - ux * cab * 0.6)]
        d.line([(x0, y0), base], fill=(0, 0, 0), width=larg + 3)
        d.polygon(tri, fill=(0, 0, 0), outline=(0, 0, 0), width=3)
        d.line([(x0, y0), base], fill=cor, width=larg)
        d.polygon(tri, fill=cor)

    def _texto_que_cabe(self, d, xy, txt, largura, fs, cor):
        """Escreve txt reduzindo a fonte até caber em `largura` (mínimo 9 px; corta com reticências)."""
        for t in range(fs, 8, -1):
            f = self._fonte(t)
            if d.textlength(txt, font=f) <= largura:
                d.text(xy, txt, fill=cor, font=f)
                return
        while txt and d.textlength(txt + "…", font=f) > largura:
            txt = txt[:-1]
        d.text(xy, txt + "…", fill=cor, font=f)

    def desenhar(self, frame, plano, alfa=0.35):
        """Quadro RGB com a sobreposição e a faixa de legenda embaixo (dimensões pares). Não altera `frame`."""
        from PIL import Image, ImageDraw

        H, W = frame.shape[:2]
        img = frame.astype(np.float32).copy()
        for p in plano["plumas"]:
            if p["mascara"] is not None:
                img[p["mascara"]] = (1 - alfa) * img[p["mascara"]] + alfa * np.array(self.cores[p["id"]], np.float32)
        img = img.clip(0, 255).astype(np.uint8)
        for p in plano["plumas"]:
            if p["mascara"] is not None:
                cs, _ = cv2.findContours(p["mascara"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, self.cores[p["id"]], 2)
        hb = self.altura_faixa(W)
        Wp = W + W % 2
        tela = Image.new("RGB", (Wp, H + H % 2 + hb), (17, 17, 17))
        tela.paste(Image.fromarray(img), (0, 0))
        d = ImageDraw.Draw(tela)
        fs = self._tam(W)
        f, fb, fp = self._fonte(fs), self._fonte(fs, True), self._fonte(max(10, fs - 2), True)
        larg = max(2, W // 240)
        for c in plano["soltas"]:   # caixas do detector sem pluma: cinza tracejado
            x1, y1, x2, y2 = c["box"]
            self._tracejado(d, (x1, y1, x2 - 1, y2 - 1), COR_SOLTA, max(1, larg - 1))
            conf = c.get("conf")
            rot = f"{self.det} sem pluma" + (f" {_num(conf)}" if conf is not None and conf == conf else "")
            if d.textlength(rot, font=fp) + 6 <= x2 - x1 and y2 - y1 >= fs + 6:   # caixa pequena: só a borda (legenda explica)
                d.text((x1 + 3, y2 - fs - 4), rot, fill=COR_SOLTA, font=fp, stroke_width=2, stroke_fill=(0, 0, 0))
        for p in plano["plumas"]:
            cor = self.cores[p["id"]]
            if p["caixa"] is not None:
                x1, y1, x2, y2 = p["caixa"]
                if p["caixa_origem"] == "detector":
                    d.rectangle((x1, y1, x2 - 1, y2 - 1), outline=cor, width=larg)
                else:
                    self._tracejado(d, (x1, y1, x2 - 1, y2 - 1), cor, larg)
                rot = p["id"] + (f" · {self.det} {_num(p['conf'])}" if p["caixa_origem"] == "detector" and p["conf"] is not None
                                 and p["conf"] == p["conf"] else (" · máscara" if p["caixa_origem"] == "mascara" else ""))
                tw, th = int(d.textlength(rot, font=fp)) + 8, fs + 4
                ty = y1 - th if y1 - th >= 0 else y1
                d.rectangle((x1, ty, x1 + tw, ty + th), fill=cor)
                lum = 0.299 * cor[0] + 0.587 * cor[1] + 0.114 * cor[2]
                d.text((x1 + 4, ty + 1), rot, fill=(0, 0, 0) if lum > 140 else (255, 255, 255), font=fp)
            v = p.get("vetor")
            if v and np.isfinite(v.get("w_px_s", np.nan)) and np.isfinite(v.get("x", np.nan)):
                n = self._escala_seta(W)
                self._seta(d, v["x"], v["y"], v["x"] + v["vx_px_s"] * n, v["y"] - v["w_px_s"] * n, cor, larg + 1)
            if p["fonte_xy"] is not None:
                x, y = p["fonte_xy"]
                r = max(6, W // 60)
                for w_, c_ in ((larg + 2, (0, 0, 0)), (larg, cor)):
                    d.line([(x - r, y), (x + r, y)], fill=c_, width=w_)
                    d.line([(x, y - r), (x, y + r)], fill=c_, width=w_)
        # faixa: estado do quadro
        y = H + H % 2 + fs // 2
        e = plano["estado"]
        chip = ROTULO_ESTADO[e]
        cw = int(d.textlength(chip, font=fb)) + 12
        d.rectangle((fs // 2, y, fs // 2 + cw, y + int(1.4 * fs)), fill=FUNDO_ESTADO[e])
        d.text((fs // 2 + 6, y + 1), chip, fill=(255, 255, 255) if e == "descartado" else (0, 0, 0), font=fb)
        info = f"quadro {plano['frame']} · {_num(plano['t_s'])} s" + (f" · trecho {plano['trecho']}" if plano["trecho"] is not None else "")
        self._texto_que_cabe(d, (fs // 2 + cw + 10, y + 1), info, W - fs // 2 - cw - 10 - fs // 2, fs, (235, 235, 235))
        y += int(1.8 * fs)
        if e == "descartado":
            self._texto_que_cabe(d, (fs // 2, y), "câmera em movimento (fora dos trechos): sem análise",
                                 W - fs, fs, (235, 235, 235))
        else:
            for p in plano["plumas"]:
                d.rectangle((fs // 2, y + 2, fs // 2 + fs - 3, y + fs - 1), fill=self.cores[p["id"]])
                self._texto_que_cabe(d, (fs // 2 + fs + 3, y), self._texto_pluma(p), W - fs // 2 - fs - 3 - fs // 2, fs,
                                     (235, 235, 235))
                y += int(1.45 * fs)
                if self.vetores:
                    self._texto_que_cabe(d, (fs // 2 + fs + 3, y), self._texto_fluxo(p), W - fs // 2 - fs - 3 - fs // 2, fs,
                                         (200, 200, 200))
                    y += int(1.45 * fs)
        y = H + H % 2 + fs // 2 + int(1.8 * fs) + self.linhas_pluma * len(self.ids) * int(1.45 * fs) + fs // 3
        itens, _ = self._layout_legenda(d, W, fs, y)
        cor0, a = (235, 235, 235), 2 * fs
        for x, yy, tipo, txt in itens:
            ym = yy + fs // 2 + 1
            if tipo == "solida":
                d.rectangle((x, yy + 2, x + a, yy + fs - 1), outline=cor0, width=2)
            elif tipo in ("tracejada", "solta"):
                self._tracejado(d, (x, yy + 2, x + a, yy + fs - 1), cor0 if tipo == "tracejada" else COR_SOLTA, 2, 5, 3)
            elif tipo == "seta":
                self._seta(d, x, ym, x + a, ym, cor0, 2)
            elif tipo == "cruz":
                d.line([(x + a / 2 - fs / 2, ym), (x + a / 2 + fs / 2, ym)], fill=cor0, width=2)
                d.line([(x + a / 2, yy + 1), (x + a / 2, yy + fs)], fill=cor0, width=2)
            else:
                cores = list(self.cores.values())[:3] or [cor0]
                for k, c in enumerate(cores):
                    d.rectangle((x + k * a // len(cores), yy + 2, x + (k + 1) * a // len(cores), yy + fs - 1), fill=c)
            d.text((x + a + 4, yy), txt, fill=cor0, font=f)
        if self.texto_direcao:
            yy = (itens[-1][1] if itens else y) + int(1.45 * fs)
            self._texto_que_cabe(d, (fs // 2, yy), self.texto_direcao, W - fs, fs, (255, 230, 120))
        return np.asarray(tela)

    # ----- vídeo inteiro
    def gerar(self, path, fps_analise, pasta, nome="saida_sobreposicao", crf_h264=20, gif_largura=320, gif_max_quadros=150):
        """Desenha todos os quadros da análise (vídeo inteiro, inclusive os descartados) e grava <nome>.mp4 (H.264),
        <nome>.gif (reduzido a gif_largura px; se houver mais de gif_max_quadros quadros analisados, 1 a cada k, com a
        duração de cada quadro ajustada para manter o tempo real) e estado_por_quadro.csv.
        Devolve dict(mp4, gif, gif_passo, csv, tabela)."""
        from PIL import Image

        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(path))
        fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        step = max(1, int(round(fps_v / fps_analise)))
        n_total = len(sampled_indices(path, fps_analise)[0])
        k_gif = max(1, int(np.ceil(n_total / gif_max_quadros))) if gif_max_quadros else 1
        mp4, gif = pasta / f"{nome}.mp4", (pasta / f"{nome}.gif" if gif_largura else None)
        linhas, grav, quadros_gif = [], None, []
        try:
            for i, (q, t, fr) in enumerate(iter_frames(path, fps_analise)):
                pl = self.plano(q, t)
                img = self.desenhar(fr, pl)
                if grav is None:
                    grav = GravadorVideo(mp4, fps_v / step, img.shape[1], img.shape[0], crf_h264)
                grav.escrever(img)
                if gif is not None and i % k_gif == 0:
                    a = round(img.shape[0] * gif_largura / img.shape[1])
                    quadros_gif.append(Image.fromarray(cv2.resize(img, (int(gif_largura), a), interpolation=cv2.INTER_AREA)))
                linhas += self.linhas_tabela(pl)
        finally:
            if grav is not None:
                grav.fechar()
        if quadros_gif:
            quadros_gif[0].save(gif, save_all=True, append_images=quadros_gif[1:], loop=0,
                                duration=int(round(1000 * k_gif * step / fps_v)), disposal=1)
        tab = pd.DataFrame(linhas)
        tab.to_csv(pasta / "estado_por_quadro.csv", index=False)
        return dict(mp4=mp4, gif=gif, gif_passo=k_gif, csv=pasta / "estado_por_quadro.csv", tabela=tab)


# ---------------------------------------------------------------- codificação

def _encoders(exe):
    try:
        out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {ln.split()[1] for ln in out.splitlines() if len(ln.split()) > 1 and ln.startswith(" V")}


def ffmpeg_exe(precisa=("libx264",)):
    """ffmpeg com os codificadores pedidos: o do sistema; senão o do pacote imageio-ffmpeg."""
    cands = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg

        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError):
        pass
    for exe in [c for c in cands if c]:
        if set(precisa) <= _encoders(exe):
            return exe
    raise RuntimeError(f"nenhum ffmpeg com {precisa}. Instale o ffmpeg do sistema ou `pip install imageio-ffmpeg`.")


class GravadorVideo:
    """Recebe quadros RGB e grava MP4 H.264 (yuv420p, +faststart) pelo ffmpeg."""

    def __init__(self, mp4, fps, largura, altura, crf_h264=20):
        if largura % 2 or altura % 2:
            raise ValueError("H.264 yuv420p exige largura e altura pares.")
        self.tam = (altura, largura)
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{largura}x{altura}", "-r", f"{fps:.6g}", "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", str(crf_h264),
               "-movflags", "+faststart", str(mp4)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.n = 0

    def escrever(self, img):
        if img.shape[:2] != self.tam:
            raise ValueError(f"quadro {img.shape[:2]} diferente do 1º {self.tam}.")
        self.p.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        self.n += 1

    def fechar(self):
        self.p.stdin.close()
        err = self.p.stderr.read().decode(errors="replace")
        if self.p.wait():
            raise RuntimeError(f"ffmpeg falhou: {err}")


def info_video(caminho):
    """Codec, formato de pixel, tamanho, fps e número de quadros (decodificando), pelo ffmpeg."""
    exe = ffmpeg_exe(())
    r = subprocess.run([exe, "-hide_banner", "-i", str(caminho), "-map", "0:v:0", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=600).stderr
    m = re.search(r"Stream #0:0.*?Video: (\w+).*?, (\w+)(?:\([^)]*\))?, (\d+)x(\d+).*?, ([\d.]+) fps", r)
    n = re.findall(r"frame=\s*(\d+)", r)
    if not m:
        raise RuntimeError(f"não consegui ler {caminho}:\n{r[-800:]}")
    return dict(codec=m.group(1), pix_fmt=m.group(2), largura=int(m.group(3)), altura=int(m.group(4)),
                fps=float(m.group(5)), quadros=int(n[-1]) if n else None)


def exibir_gif(gif, max_mb=20.0):
    """GIF animado como imagem do notebook (mimetype image/gif: aparece no VS Code, Jupyter e Colab).
    Acima de max_mb devolve None (o notebook mostra só o caminho)."""
    from IPython.display import Image

    gif = Path(gif)
    if gif.stat().st_size / 2**20 > max_mb:
        return None
    return Image(data=gif.read_bytes(), format="gif")


# ---------------------------------------------------------------- revisão de qualidade

def revisao_qualidade(df, tab=None, val=None, principal=None, iou_anterior_min=0.5, salto_area_pct=30.0, iou_ref_min=0.6):
    """Quadros suspeitos (proposta a revisar, §7 do guia), do mais grave ao menos grave:
    sem máscara (chaminé sem pluma num quadro analisado) > IoU baixo com a referência manual (principal) >
    IoU baixo com o quadro anterior > salto de área. Devolve DataFrame frame, pluma, motivo, valor."""
    rows = []
    for r in df[~df.detected.astype(bool)].itertuples():
        rows.append(dict(frame=int(r.frame), pluma=r.pluma, motivo="sem máscara", valor=np.nan, _o=0, _v=0.0))
    if val is not None and len(val):
        v = val[~val.semente] if "semente" in val else val
        for r in v[v.IoU < iou_ref_min].itertuples():
            rows.append(dict(frame=int(r.frame), pluma=principal, motivo=f"IoU com a referência < {_num(iou_ref_min, 1)}",
                             valor=float(r.IoU), _o=1, _v=float(r.IoU)))
    if tab is not None and len(tab):
        if "iou_anterior" in tab:
            for r in tab[tab.iou_anterior < iou_anterior_min].itertuples():
                rows.append(dict(frame=int(r.frame), pluma=r.pluma, motivo=f"IoU com o anterior < {_num(iou_anterior_min, 1)}",
                                 valor=float(r.iou_anterior), _o=2, _v=float(r.iou_anterior)))
        if "dvar_area_pct" in tab:
            for r in tab[tab.dvar_area_pct.abs() > salto_area_pct].itertuples():
                rows.append(dict(frame=int(r.frame), pluma=r.pluma, motivo=f"salto de área > {salto_area_pct:g}%",
                                 valor=float(r.dvar_area_pct), _o=3, _v=-abs(float(r.dvar_area_pct))))
    cols = ["frame", "pluma", "motivo", "valor"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values(["_o", "_v", "frame"]).reset_index(drop=True)[cols]


def escolher_quadros_revisao(rev, tab=None, n=8):
    """Até n quadros distintos na ordem de gravidade. Sem suspeitos: os de menor IoU com o anterior (e diz isso)."""
    if len(rev):
        return list(dict.fromkeys(rev.frame.astype(int)))[:n], f"{rev.frame.nunique()} quadro(s) suspeito(s)"
    if tab is not None and "iou_anterior" in tab and tab.iou_anterior.notna().any():
        qs = tab.dropna(subset=["iou_anterior"]).sort_values("iou_anterior").frame.astype(int)
        return list(dict.fromkeys(qs))[:n], "nenhum quadro abaixo dos limites: os de menor IoU com o anterior"
    return [], "nenhum quadro suspeito"


def figura_revisao(path, sobre, quadros, rev, caminho, nota="", fps_video=None, colunas=4, tab=None):
    """Grade com os quadros escolhidos já desenhados (mesma sobreposição do vídeo) e o motivo de cada um."""
    import matplotlib.pyplot as plt

    if not quadros:
        return None
    fps_v = fps_video or (cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) or 30.0)
    imgs = [sobre.desenhar(read_frame(path, q), sobre.plano(q, q / fps_v)) for q in quadros]
    nl = int(np.ceil(len(quadros) / colunas))
    nc = min(colunas, len(quadros))
    lado = 3.6 if imgs[0].shape[0] > imgs[0].shape[1] else 4.6        # largura de cada painel (pol.)
    fig, axes = plt.subplots(nl, nc, figsize=(lado * nc, nl * (lado * imgs[0].shape[0] / imgs[0].shape[1] + 0.7) + 0.4),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, q, img in zip(axes.ravel(), quadros, imgs):
        ax.imshow(img)
        mot = rev[rev.frame == q] if len(rev) else rev
        txt = "\n".join(f"{r.pluma}: {r.motivo}" + ("" if r.valor != r.valor else f" ({_num(r.valor)})")
                        for r in mot.itertuples())
        if not txt:   # sem suspeitos: mostra o IoU com o anterior que levou o quadro à grade
            v = tab.loc[tab.frame == q, "iou_anterior"].min() if tab is not None and "iou_anterior" in tab else np.nan
            txt = "menor IoU com o anterior" + ("" if v != v else f" ({_num(v)})")
        ax.set_title(f"quadro {q}\n{txt}", fontsize=8)
    fig.suptitle(f"Revisão de qualidade: {nota}", fontsize=10)
    plt.tight_layout()
    fig.savefig(caminho, dpi=110, bbox_inches="tight")
    return fig
