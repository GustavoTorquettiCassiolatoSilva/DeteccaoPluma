"""Semente do SAM 2 em modo vídeo: máscara inicial de cada trecho, obtida sem cliques sempre que possível.

Ordem padrão (config `segmentacao.sementes`; decisão do usuário de 24/11/2026: [deteccao, cliques, sam3_texto, opacidade]):
1. "deteccao":   o detector da config (YOLO/Roboflow) + SAM 2 no quadro da semente (meio do trecho, por padrão);
2. "cliques":    cliques salvos (comece com 1 a 3; em Joinville 3 cliques deram IoU 0,30-0,42 no 1º trecho)
                (data/sementes/<vídeo>/f<quadro>.json), em qualquer quadro do trecho;
3. "sam3_texto": RESERVA. SAM 3 com texto ("smoke" e "steam"; fica a máscara aceita de maior confiança) num processo
                separado com limite de memória (`pluma.sam3_reserva`); sem memória (RAM + swap) ou morto: pula, com aviso;
4. "opacidade":  τ = −ln(I/I_céu) >= tau_min ligado ao topo da chaminé (+ SAM 2 com caixa e cliques automáticos);
                só para fumaça mais ESCURA que o céu (Joinville: IoU 0,61 contra a referência; noite de 24/11/2026).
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


def carregar_cliques(pasta, quadros, cid=None, legado=True, preferir=None):
    """Cliques salvos para algum dos `quadros`: f<quadro>_<cid>.json (ou f<quadro>.json, forma antiga, se `legado`).

    Com vários arquivos, usa o do quadro mais perto de `preferir` (padrão: o mais cedo). None se não houver.
    """
    pasta = Path(pasta) if pasta else None
    if pasta is None or not pasta.exists():
        return None
    ordem = sorted((int(x) for x in quadros), key=lambda q: (abs(q - preferir), q) if preferir is not None else q)
    for q in ordem:
        nomes = ([f"f{q:06d}_{cid}.json"] if cid else []) + ([f"f{q:06d}.json"] if legado or not cid else [])
        for nome in nomes:
            p = pasta / nome
            if p.exists():
                d = json.loads(p.read_text())
                return dict(quadro=q, pontos=[tuple(x) for x in d["pontos"]], rotulos=list(d["rotulos"]), arquivo=str(p))
    return None


def quadro_da_semente(quadros, onde="meio"):
    """Quadro onde as sementes automáticas são tentadas: "meio" (padrão: metade da distância máxima à semente;
    em Joinville IoU médio 0,80 contra 0,73 semeando no início) ou "inicio"."""
    quadros = [int(q) for q in quadros]
    if onde == "meio":
        return quadros[len(quadros) // 2]
    if onde == "inicio":
        return quadros[0]
    raise ValueError(f"quadro da semente: {onde!r} (use meio ou inicio)")


def _candidatos(fonte, modelo, frame, segmenter, prompt):
    dets = modelo.detect_all(frame) if hasattr(modelo, "detect_all") else [d for d in [modelo(frame)] if d is not None]
    out = []
    for det in dets:
        m = det.mask
        if m is None and segmenter is not None:
            m = segment_in_box(frame, det.box, segmenter, prompt)
        if m is not None and m.any():
            out.append((postprocess(m, "largest" if fonte == "deteccao" else "none"), det.conf))
    return out


def escolher_multi(trecho, quadros, ler_quadro, fontes_de, ids, ordem=("sam3_texto", "deteccao", "cliques"), sam3=None,
                   detector=None, segmenter=None, prompt="interior", pasta_cliques=None, sam2_cliques=None, zoom_de=None,
                   area_max=0.35, cobertura_min=0.3, raio_px=8.0, raio_assoc_px=20.0, onde="meio", tau_min=0.25):
    """Uma semente por chaminé (várias plumas). fontes_de(q) -> {id: (x, y)}; ids: chaminés (a 1ª = principal).

    SAM 3 / detecção no quadro `quadro_da_semente(quadros, onde)`: cada instância vai para a chaminé mais
    próxima (até raio_assoc_px × zoom), fica só a parte ligada à chaminé e passa por `validar`.
    Cliques: f<quadro>_<id>.json (f<quadro>.json vale para a principal), no quadro mais perto do da semente.
    Devolve dict(trecho, sementes={id: dict(quadro, mascara, fonte, ...)}, tentativas=[...], sem_chamine=n).
    Levanta SementeAusente se alguma chaminé ficar sem semente (atributo `faltam`).
    """
    from .plumas import associar_chamines

    ids = list(ids)
    qs = quadro_da_semente(quadros, onde)
    z = zoom_de(qs) if zoom_de else 1.0
    sementes, tentativas, sem_chamine, frame = {}, [], 0, None

    def tenta(cid, **kw):
        tentativas.append(dict(pluma=cid, **kw))

    for fonte in ordem:
        faltam = [c for c in ids if c not in sementes]
        if not faltam:
            break
        if fonte == "sam3_texto" and sam3 is not None and hasattr(sam3, "candidatos"):
            # SAM 3 de reserva (pluma.sam3_reserva): processo separado, vários textos; fica a máscara ACEITA de maior confiança
            from .sam3_reserva import Sam3Indisponivel

            try:
                por_texto = sam3.candidatos(qs)
            except Sam3Indisponivel as e:
                for c in faltam:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo=str(e))
                continue
            from .plumas import associar_chamines

            fontes = fontes_de(qs)
            for c in faltam:
                melhor, avaliados = None, []
                for texto, cands in por_texto.items():
                    cands = [(m, cf) for m, cf in cands if m.any()]
                    if not cands:
                        avaliados.append(dict(texto=texto, aceita=False, motivo="nada detectado"))
                        continue
                    dono, _ = associar_chamines([m for m, _ in cands], fontes, raio_assoc_px * z)
                    meus = [(m, cf) for (m, cf), d in zip(cands, dono) if d == c]
                    if not meus:
                        avaliados.append(dict(texto=texto, aceita=False, motivo="nenhuma máscara perto da chaminé"))
                        continue
                    m = componente_da_chamine(np.any([x for x, _ in meus], axis=0), fontes[c], raio_px * z)
                    ok, motivo = validar(m, fontes[c], z, area_max, cobertura_min=cobertura_min, raio=raio_px)
                    cf = max((x for _, x in meus if x == x), default=float("nan"))
                    avaliados.append(dict(texto=texto, aceita=ok, motivo=motivo, conf=round(cf, 3) if cf == cf else None))
                    if ok and (melhor is None or (cf if cf == cf else -1) > melhor[2]):
                        melhor = (texto, m, cf if cf == cf else -1)
                res = (f"texto '{melhor[0]}' (maior confiança entre as aceitas)" if melhor else "nenhum texto aceito")
                tenta(c, fonte=fonte, quadro=qs, aceita=melhor is not None, motivo=res, textos=avaliados,
                      texto=melhor[0] if melhor else None)
                if hasattr(sam3, "registrar_escolha"):
                    sam3.registrar_escolha(trecho=trecho, pluma=c, quadro=qs, texto=melhor[0] if melhor else None, textos=avaliados)
                if melhor:
                    sementes[c] = dict(quadro=qs, mascara=melhor[1], fonte=fonte, texto=melhor[0])
            continue
        if fonte in ("sam3_texto", "deteccao"):
            modelo = sam3 if fonte == "sam3_texto" else detector
            if modelo is None:
                for c in faltam:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo="SAM 3 indisponível (pesos ausentes ou memória insuficiente)" if fonte == "sam3_texto" else "sem detector")
                continue
            frame = ler_quadro(qs) if frame is None else frame
            cands = _candidatos(fonte, modelo, frame, segmenter, prompt)
            if not cands:
                for c in faltam:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo="nada detectado")
                continue
            fontes = fontes_de(qs)
            dono, _ = associar_chamines([m for m, _ in cands], fontes, raio_assoc_px * z)
            sem_chamine += sum(d is None for d in dono)
            for c in faltam:
                meus = [(m, cf) for (m, cf), d in zip(cands, dono) if d == c]
                if not meus:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo="nenhuma detecção perto da chaminé")
                    continue
                m = componente_da_chamine(np.any([x for x, _ in meus], axis=0), fontes[c], raio_px * z)
                ok, motivo = validar(m, fontes[c], z, area_max, cobertura_min=cobertura_min, raio=raio_px)
                confs = [cf for _, cf in meus if cf is not None and cf == cf]
                tenta(c, fonte=fonte, quadro=qs, aceita=ok, motivo=motivo, conf=max(confs) if confs else None)
                if ok:
                    sementes[c] = dict(quadro=qs, mascara=m, fonte=fonte)
        elif fonte == "opacidade":
            # semente sem cliques pela opacidade (Beer-Lambert, E5c): só para pluma MAIS ESCURA que o céu
            from . import opacidade as op
            from .referencias import cliques_automaticos

            frame = ler_quadro(qs) if frame is None else frame
            lum = op.luminancia_linear(frame)
            ceu = op.ceu_envelope(lum)
            fontes = fontes_de(qs)
            for c in faltam:
                topo = fontes.get(c)
                if topo is None:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo="topo da chaminé desconhecido")
                    continue
                tau = op.mapa_tau(lum, ceu)
                tau[int(topo[1] + 15 * z):, :] = 0               # abaixo do topo da chaminé: prédio/chão, não pluma
                s = op.semente_opacidade(tau, topo, limiar=tau_min, raio_topo_px=15 * z)
                if s.sum() < 50:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo=f"nada com τ >= {tau_min} ligado à chaminé (pluma clara ou fraca)")
                    continue
                d = op.diagnostico(lum, ceu, s)
                if not d["beer_lambert_valido"]:
                    tenta(c, fonte=fonte, quadro=qs, aceita=False, motivo=d["motivo"])
                    continue
                m = s
                if sam2_cliques is not None:
                    pts, rot = cliques_automaticos(s, (0, 0, s.shape[1], s.shape[0]), n_pos=8, sep_px=max(10, int(25 * z)),
                                                   fundo_valido=tau < 0.03)
                    sam2_cliques.set_image(frame, ("opacidade", qs))
                    ys, xs = np.nonzero(s)
                    mm = sam2_cliques(pts, rot, caixa=(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
                    if mm is not None and mm.any():
                        m = mm
                m = componente_da_chamine(m, topo, raio_px * z)
                ok, motivo = validar(m, topo, z, area_max, cobertura_min=cobertura_min, raio=raio_px)
                tenta(c, fonte=fonte, quadro=qs, aceita=ok, motivo=motivo, tau_min=tau_min)
                if ok:
                    sementes[c] = dict(quadro=qs, mascara=m, fonte=fonte)
        elif fonte == "cliques":
            for c in faltam:
                cl = carregar_cliques(pasta_cliques, quadros, cid=c, legado=(c == ids[0]), preferir=qs)
                if cl is None:
                    tenta(c, fonte=fonte, quadro=None, aceita=False, motivo=f"sem cliques salvos em {pasta_cliques}")
                    continue
                if sam2_cliques is None:
                    tenta(c, fonte=fonte, quadro=cl["quadro"], aceita=False, motivo="sem SAM 2 para os cliques")
                    continue
                sam2_cliques.set_image(ler_quadro(cl["quadro"]), ("semente", cl["quadro"]))
                m = sam2_cliques(cl["pontos"], cl["rotulos"])
                zc = zoom_de(cl["quadro"]) if zoom_de else 1.0
                ok, motivo = validar(m, fontes_de(cl["quadro"]).get(c), zc, area_max, cobertura_min=cobertura_min, raio=raio_px)
                # cliques são decisão humana: aceitos mesmo se a validação reclamar (o motivo fica registrado)
                aceita = m is not None and bool(m.any())
                tenta(c, fonte=fonte, quadro=cl["quadro"], aceita=aceita, motivo=motivo, n_cliques=len(cl["pontos"]),
                      arquivo=cl["arquivo"])
                if aceita:
                    sementes[c] = dict(quadro=cl["quadro"], mascara=m, fonte=fonte,
                                       cliques=dict(pontos=cl["pontos"], rotulos=cl["rotulos"]))
        else:
            raise ValueError(f"fonte de semente desconhecida: {fonte}")
    faltam = [c for c in ids if c not in sementes]
    if faltam:
        e = SementeAusente(trecho, tentativas)
        e.faltam, e.quadro = faltam, qs
        raise e
    return dict(trecho=trecho, sementes=sementes, tentativas=tentativas, sem_chamine=sem_chamine, quadro_tentado=qs)


def escolher(trecho, quadros, ler_quadro, fonte_de, ordem=("sam3_texto", "deteccao", "cliques"), sam3=None,
             detector=None, segmenter=None, prompt="interior", pasta_cliques=None, sam2_cliques=None, zoom_de=None,
             area_max=0.35, cobertura_min=0.3, raio_px=8.0, onde="inicio"):
    """Semente de UMA pluma (forma antiga): escolher_multi com uma chaminé e sem raio de associação."""
    r = escolher_multi(trecho, quadros, ler_quadro, lambda q: {"C": fonte_de(q)}, ["C"], ordem, sam3, detector,
                       segmenter, prompt, pasta_cliques, sam2_cliques, zoom_de, area_max, cobertura_min, raio_px,
                       raio_assoc_px=np.inf, onde=onde)
    sem = r["sementes"]["C"]
    tent = [{k: v for k, v in t.items() if k != "pluma"} for t in r["tentativas"]]
    return dict(trecho=trecho, tentativas=tent, **sem)
