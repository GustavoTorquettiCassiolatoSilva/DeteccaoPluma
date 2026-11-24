"""SAM 3 como semente de RESERVA (decisão do usuário, 24/11/2026): ordem padrão [deteccao, cliques, sam3_texto, opacidade].

O SAM 3 (3,4 GB de pesos, pico medido de 7,1–7,4 GB) só roda quando a detecção e os cliques falharam, e roda num
PROCESSO SEPARADO, limitado pelo systemd-run:
    systemd-run --user --scope -p MemoryMax=<RAM disponível − 1 GB> -p MemorySwapMax=<swap livre>
Antes de tentar, a proteção de memória conta RAM disponível + swap livre (MemAvailable + SwapFree): se não couber o pico
estimado (fator × tamanho dos pesos) mais 1 GB de folga, ou se o processo for morto, pula para a opacidade e o motivo
vai para o relatório (decisoes.json, "sam3_reserva"). YOLO_AUTOINSTALL=false sempre (nada é instalado em tempo de execução).

Texto escolhido sozinho entre TEXTOS ("smoke", "steam"): a máscara aceita (ligada ao topo da chaminé e validada como as
outras sementes) de maior confiança (`pluma.sementes.escolher_multi`).

Uso interno (o processo filho): python -m pluma.sam3_reserva --video V --quadro N --pesos P --conf C --saida X.npz
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TEXTOS = ("smoke", "steam")
FATOR_MEMORIA = 2.2         # pico ≈ 2,2 × pesos (medido na noite de 24/11: 7,1–7,4 GB com 3,45 GB de pesos)
FOLGA_MB = 1024             # 1 GB fica sempre livre para o sistema


class Sam3Indisponivel(RuntimeError):
    """SAM 3 não rodou (pesos, memória, processo morto): a semente segue para a próxima fonte."""


def memoria_mb():
    """(RAM disponível, swap livre) em MB pelo /proc/meminfo; (None, None) se não der para ler."""
    try:
        v = {ln.split(":")[0]: int(ln.split()[1]) / 1024 for ln in Path("/proc/meminfo").read_text().splitlines()}
        return v.get("MemAvailable"), v.get("SwapFree", 0.0)
    except (OSError, ValueError, IndexError):
        return None, None


def cabe(pesos, fator=FATOR_MEMORIA, folga_mb=FOLGA_MB, mem=None):
    """dict(ok, precisa_mb, ram_mb, swap_mb, motivo). Conta RAM disponível + swap livre."""
    precisa = fator * Path(pesos).stat().st_size / 2**20
    ram, swap = mem if mem is not None else memoria_mb()
    if ram is None:
        return dict(ok=False, precisa_mb=round(precisa), ram_mb=None, swap_mb=None,
                    motivo="memória livre não pôde ser lida (/proc/meminfo): SAM 3 não tentado")
    total = ram + (swap or 0.0) - folga_mb
    ok = total >= precisa
    mot = (f"precisa de ~{precisa / 1024:.1f} GB; há {ram / 1024:.1f} GB de RAM + {(swap or 0) / 1024:.1f} GB de swap livres "
           f"(− {folga_mb / 1024:.0f} GB de folga)")
    return dict(ok=ok, precisa_mb=round(precisa), ram_mb=round(ram), swap_mb=round(swap or 0), motivo=mot)


def comando(argv, mem=None, systemd=None):
    """Comando do processo filho: sob systemd-run (MemoryMax = RAM − 1 GB, MemorySwapMax = swap livre) se houver."""
    ram, swap = mem if mem is not None else memoria_mb()
    systemd = shutil.which("systemd-run") if systemd is None else systemd
    if systemd and ram is not None:
        lim = max(int(ram - FOLGA_MB), 256)
        return [systemd, "--user", "--scope", "-q", "-p", f"MemoryMax={lim}M", "-p", f"MemorySwapMax={int(swap or 0)}M",
                "-E", "YOLO_AUTOINSTALL=false", "env", "YOLO_AUTOINSTALL=false"] + list(argv), lim
    return list(argv), None


class Sam3Reserva:
    """Fonte de semente "sam3_texto" sob demanda (nada é carregado até ser preciso).

    candidatos(quadro) -> {texto: [(máscara bool HxW, confiança), ...]}; levanta Sam3Indisponivel com o motivo.
    `eventos` guarda o que aconteceu (memória, comando, tempo, textos) para o decisoes.json.
    """

    def __init__(self, pesos, video, conf=0.25, textos=TEXTOS, cache_dir=None, registro=None, timeout_s=1800):
        self.pesos, self.video, self.conf, self.textos = Path(pesos), Path(video), float(conf), tuple(textos)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.registro = Path(registro) if registro else None
        self.timeout_s = timeout_s
        self.eventos = []
        self._indisponivel = None

    def _log(self, **ev):
        self.eventos.append(ev)
        if self.registro:
            try:
                self.registro.write_text(json.dumps(self.eventos, indent=1, ensure_ascii=False, default=str))
            except OSError:
                pass

    def candidatos(self, quadro, frame=None):
        if self._indisponivel:                                   # não tenta de novo na mesma execução
            raise Sam3Indisponivel(self._indisponivel)
        if not self.pesos.exists():
            self._indisponivel = f"pesos do SAM 3 ausentes ({self.pesos.name}; huggingface.co/facebook/sam3)"
            self._log(quadro=int(quadro), rodou=False, motivo=self._indisponivel)
            raise Sam3Indisponivel(self._indisponivel)
        saida = None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            saida = self.cache_dir / f"sam3_q{int(quadro):06d}_{'-'.join(self.textos)}_c{self.conf:g}.npz"
            if saida.exists():
                r = _ler(saida)
                self._log(quadro=int(quadro), rodou=True, cache=str(saida), textos={t: [round(c, 3) for _, c in v] for t, v in r.items()})
                return r
        m = cabe(self.pesos)
        if not m["ok"]:
            self._indisponivel = "memória insuficiente para o SAM 3: " + m["motivo"]
            self._log(quadro=int(quadro), rodou=False, memoria=m, motivo=self._indisponivel)
            raise Sam3Indisponivel(self._indisponivel)
        if saida is None:
            import tempfile
            saida = Path(tempfile.mkstemp(suffix=".npz")[1])
        argv = [sys.executable, "-m", "pluma.sam3_reserva", "--video", str(self.video), "--quadro", str(int(quadro)),
                "--pesos", str(self.pesos), "--conf", str(self.conf), "--saida", str(saida), "--textos", *self.textos]
        cmd, lim = comando(argv)
        env = dict(os.environ, YOLO_AUTOINSTALL="false",
                   PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1])] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
        t = time.time()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            self._indisponivel = f"SAM 3 passou de {self.timeout_s} s e foi interrompido"
            self._log(quadro=int(quadro), rodou=False, memoria=m, limite_mb=lim, motivo=self._indisponivel)
            raise Sam3Indisponivel(self._indisponivel)
        dt = round(time.time() - t, 1)
        if p.returncode != 0 or not saida.exists() or saida.stat().st_size == 0:
            morto = p.returncode in (-9, 137) or "Killed" in (p.stderr or "") or "oom" in (p.stderr or "").lower()
            self._indisponivel = ("SAM 3 morto por falta de memória (limite do systemd-run)" if morto else
                                  f"SAM 3 falhou (código {p.returncode}): {(p.stderr or '').strip().splitlines()[-1:] or ''}")
            self._log(quadro=int(quadro), rodou=False, memoria=m, limite_mb=lim, segundos=dt, motivo=self._indisponivel)
            raise Sam3Indisponivel(self._indisponivel)
        r = _ler(saida)
        self._log(quadro=int(quadro), rodou=True, memoria=m, limite_mb=lim, segundos=dt,
                  textos={tx: [round(c, 3) for _, c in v] for tx, v in r.items()})
        return r

    def registrar_escolha(self, **kw):
        """Texto escolhido (ou nenhum aceito) por pluma/trecho, chamado por pluma.sementes."""
        self._log(escolha=kw)


def _ler(caminho):
    z = np.load(caminho, allow_pickle=False)
    textos = [str(t) for t in z["textos"]]
    out = {t: [] for t in textos}
    for i, t in enumerate(textos):
        ms, cs = z[f"m{i}"], z[f"c{i}"]
        out[t] = [(ms[k].astype(bool), float(cs[k])) for k in range(len(cs))]
    return out


def _rodar(video, quadro, pesos, conf, textos, saida):
    """Processo filho: carrega o SAM 3 uma vez e roda cada texto no mesmo quadro (a imagem é codificada uma vez)."""
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import cv2
    from ultralytics.models.sam import SAM3SemanticPredictor

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(quadro))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"quadro {quadro} ilegível em {video}")
    H, W = bgr.shape[:2]
    pred = SAM3SemanticPredictor(overrides=dict(conf=conf, task="segment", mode="predict", model=str(pesos), half=False,
                                                save=False, verbose=False))
    pred.set_image(np.ascontiguousarray(bgr))
    arr = dict(textos=np.array(textos))
    for i, t in enumerate(textos):
        r = pred(text=[t])[0]
        if r.masks is None or len(r.masks.data) == 0:
            arr[f"m{i}"], arr[f"c{i}"] = np.zeros((0, H, W), bool), np.zeros(0)
            continue
        ms = r.masks.data.cpu().numpy().astype(bool)
        if ms.shape[1:] != (H, W):
            ms = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in ms])
        cs = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) == len(ms) else np.full(len(ms), np.nan)
        arr[f"m{i}"], arr[f"c{i}"] = ms, cs.astype(float)
    tmp = Path(saida).with_suffix(".parcial.npz")
    np.savez_compressed(tmp, **arr)
    tmp.replace(saida)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pluma.sam3_reserva")
    ap.add_argument("--video", required=True)
    ap.add_argument("--quadro", type=int, required=True)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--textos", nargs="+", default=list(TEXTOS))
    ap.add_argument("--saida", required=True)
    a = ap.parse_args(argv)
    _rodar(a.video, a.quadro, a.pesos, a.conf, a.textos, a.saida)


if __name__ == "__main__":
    main()
