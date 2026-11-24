"""Configuração de uma análise (arquivo YAML em config/): TODAS as entradas ficam aqui, não no notebook.

- Chaves ausentes no YAML recebem o valor de PADRAO; chaves desconhecidas geram erro (pega erro de digitação).
- `null` = não medido. Caminhos relativos partem da raiz do projeto (ver paths.py).
- Nenhuma chave de API vai na config: elas vêm de variável de ambiente ou Secrets do Colab.
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import yaml

from .paths import project_root, resolve

# Valores padrão e documentação de cada entrada (o modelo comentado está em config/meu_video.yaml).
PADRAO = {
    "modo": "video",                       # "video" (dados reais) ou "demo" (vídeo sintético, só valida o código)
    "video": {
        "arquivo": None,                   # caminho do vídeo (relativo à raiz do projeto)
        "fps_analise": 1.0,                # amostragem para área/rastreio
        "t0_s": 0.0,                       # trecho analisado (s), se `trechos` for null
        "t1_s": None,
        "trechos": None,                   # lista [{t0_s, t1_s}] (câmera parada em cada um) ou "auto" (camera.stable_segments)
        "regiao_fixa_y0_frac": 0.4,        # medir movimento da câmera só abaixo desta fração da altura (prédios/chão, sem fumaça)
    },
    "metadados": {                         # §3 do guia: origem e condições documentadas
        "fonte": "", "local": "", "camera": "", "resolucao_fps": "", "condicoes_de_captura": "",
        "data_hora_local": None,           # início do vídeo, horário LOCAL: "2025-11-24 08:00:00"
        "fuso": "America/Sao_Paulo",
        "incerteza_horario_s": None,
        "hipoteses": [],                   # hipóteses do caso (vão para o registro)
    },
    "camera": {
        "lat": None, "lon": None,          # graus decimais (WGS84)
        "incerteza_posicao_m": None,
        "azimute_graus": None,             # eixo da câmera: número, texto ("36° a partir do norte", "NE", "N36E")
                                           # ou "rumo_chamine" (rumo câmera->chaminé pelas coordenadas, corrigido
                                           # pela posição da chaminé no quadro; dá norte verdadeiro)
        "azimute_referencia": "magnetico", # "magnetico" (bússola) ou "verdadeiro", se o texto não disser
        "declinacao_graus": None,          # leste positivo; "wmm" = calcular (WMM2025); Sudeste do Brasil ≈ -21
        "hfov_graus": None,                # campo de visão horizontal do vídeo
        "focal_equiv_mm": None,            # alternativa ao hfov: focal equivalente 35 mm (celular: ~24-26 mm)
        "sigma_azimute_graus": 5.0,
        "sigma_declinacao_graus": 1.0,
        "sigma_hfov_graus": 5.0,           # incerteza do campo de visão (entra na direção da fumaça)
        "inclinacao_graus": None,          # inclinação do eixo (+ = para cima); null = pela base/topo_m ou 0° ± sigma (hipótese)
        "sigma_inclinacao_graus": 5.0,
        "altura_solo_m": 1.5,              # câmera acima do chão na base da chaminé (pessoa em pé, mesmo nível)
    },
    "chamine": {
        "lat": None, "lon": None,
        "incerteza_posicao_m": None,
        "topo_xy_px": None,                # [x, y] do topo da chaminé no 1º quadro analisado
        "base_xy_px": None,                # [x, y] da base (pé) da chaminé no MESMO quadro; null = estimada se visível
        "distancia_faixa_m": None,         # [mín, máx] da distância câmera->chaminé quando a posição não foi medida
        "altura_m": None,                  # escala por referência (preferida): altura real...
        "altura_px": None,                 # ...e na imagem
        "distancia_camera_m": None,        # escala alternativa (com hfov_graus)
        "topo_m": None,                    # altura do topo acima do solo (corrige o vento pela lei de potência)
        "diametro_m": None, "velocidade_saida_m_s": None, "temperatura_saida_C": None,
    },
    "chamines": [],                        # VÁRIAS plumas: lista de chaminés, cada uma com "id" e as chaves de `chamine`.
                                           # Vazia = uma chaminé só (a seção `chamine`). A 1ª é a PRINCIPAL (escala,
                                           # geometria, vento e K). A identidade de cada pluma é a sua chaminé.
    "pluma": {
        "azimute_observado_graus": None,   # para onde a pluma vai, mesma referência de camera.azimute_referencia
    },
    "vento": {
        "fonte": "manual",                 # "era5" ou "manual"
        "era5_arquivo": None,              # netCDF já baixado; null com fonte era5 = baixar (cdsapi) para era5_dir
        "era5_dir": "data/era5",
        "u_m_s": None, "v_m_s": None,      # manual: u (leste) e v (norte), convenção "para onde vai"
        "altura_ref_m": 10.0,
        "incerteza_rel": 0.30,             # o ERA5 é média de ~28 km
        "inmet_estacao": None,             # código da estação automática do INMET para comparar (ex.: "A851"); null = não compara
        "inmet_dir": "data/inmet",         # guarda só o CSV da estação (o ZIP anual é apagado)
        "metar_estacao": None,             # aeroporto (ICAO) para comparar pelo METAR (ex.: "SBJV"); null = não compara
        "metar_dir": "data/metar",
    },
    "ambiente": {"temperatura_C": None, "orvalho_C": None},
    "deteccao": {
        "detector": "roboflow",            # "roboflow" (workflow do usuário), "roboflow_modelo" (público do Universe), "ultralytics", "sam3_texto" ou "fundo" (DEMO)
        "roboflow_url": "https://serverless.roboflow.com/gustavo-cassiolato-unifesp-br/workflows/smoke-plume-from-chimney-vsmoke-plume-from-chimney-tu9hz-2-yolo26s-t1-logic",
                                           # workflow YOLO do usuário (padrão); a chave vem de ROBOFLOW_API_KEY (variável ou Secrets)
        "roboflow_modelo": None,           # detector "roboflow_modelo": modelo público do Universe, ex.: "chimney-pgkuy/1"
        "pesos_yolo": None,                # .pt para "ultralytics"
        "conf_min": 0.25,
    },
    "segmentacao": {
        "segmentador": "sam2",             # "sam2" ou "nenhum" (usa a máscara do detector ou a caixa)
        "modo": "video",                   # "video" (PADRÃO: semente + propagação do SAM 2 no trecho) ou "quadro"
        "passo_video": 3,                  # SAM 2 vídeo usa 1 a cada N quadros (deve dividir o passo da análise)
        "sementes": ["deteccao", "cliques", "sam3_texto", "opacidade"],   # ordem das fontes (pluma.sementes); SAM 3 = reserva (usuário, 24/11/2026)
        "semente_tau_min": 0.25,           # fonte "opacidade": limiar de τ = −ln(I/I_céu) (fumaça escura; F5 da noite)
        "sementes_dir": None,              # cliques de semente (f<quadro>.json); null = data/sementes/<nome do vídeo>
        "semente_area_max": 0.35,          # semente automática maior que isso (fração do quadro) = céu: rejeitada
                                           # (vídeo de perto: a pluma pode passar de 35%; aumentar aqui)
        "semente_cobertura_min": 0.3,      # fração mínima coberta da região logo acima da chaminé (0 = desliga)
        "semente_raio_px": 8.0,            # raio dessa região (px no 1º trecho; escala com o zoom)
        "semente_quadro": "meio",          # onde tentar as sementes automáticas: "meio" (padrão) ou "inicio" do trecho
        "pesos_sam": "sam2.1_b.pt",
        "prompt": "interior",              # "interior", "centro" ou "caixa" (ver segmentation.segment_in_box)
        "pesos_sam3": "sam3.pt",           # SAM 3 (huggingface.co/facebook/sam3), em modelos/
        "texto_sam3": "smoke",             # prompt de texto do SAM 3 como DETECTOR (deteccao.detector = sam3_texto)
        "textos_sam3": ["smoke", "steam"], # semente de reserva: fica o texto com a máscara aceita de maior confiança
        "pos_processamento": "largest",    # "none", "largest" ou "full"
    },
    "plumas": {                            # identidade de várias plumas (pluma.plumas)
        "raio_assoc_px": 20.0,             # máscara a até isso (px × zoom) do topo de uma chaminé pertence a ela
        "area_min_frac": 0.002,            # plumas SEM chaminé menores que isso (fração do quadro) = ruído
        "iou_min": 0.1,                    # rastreio húngaro (plumas sem chaminé): aceita par com IoU >= isso...
        "dist_max_px": 80.0,               # ...ou centroides a menos disso
        "max_gap_s": 2.0,                  # sem observação por mais que isso, a trilha termina (não se interpola)
        "dist_fragmento_px": 15.0,         # pedaço solto a até isso (px × zoom) de uma pluma = fragmento dela (fora da máscara)
        "min_obs": 3,                      # pluma sem chaminé vista em menos quadros que isso = transitória (só contada)
    },
    "superres": {                          # super-resolução ANTES da detecção (pluma.superres; testes da F3 em docs/metodologia.md)
        "modo": "auto",                    # "auto" (só quando a pluma é pequena), "sempre" ou "nunca"
        "metodo": "swinir",                # "swinir" (fiel) ou "bicubico"; Real-ESRGAN foi rejeitado (inventa detalhe)
        "limiar_pluma_px": 64,             # auto: SR quando o lado menor da pluma (1ª detecção) < isto
        "fator": 4,
    },
    "direcao": {                           # direção da fumaça em 3D (pluma.direcao.estimar_direcao)
        "subida_min_graus": 0.0,           # inclinação da pluma acima da horizontal (a subida não se separa de
        "subida_max_graus": 30.0,          # "vir na direção da câmera": a faixa vira incerteza)
        "quadros": 15,                     # quadros com máscara usados (espalhados pelos trechos)
        "n_monte_carlo": 4000,
    },
    "fluxo": {                             # movimento aparente pelo fluxo óptico (pluma.flow.movimento), por trecho
        "par": "analise",                  # "analise" (quadros analisados consecutivos; escolhido no DEMO, experimentos/e4_intervalo_par.py) ou "curto" (~dt_curto_s)
        "dt_curto_s": 0.1,                 # intervalo do par curto (mínimo 1 quadro do vídeo)
        "passa_alta_px": 12.0,             # σ do passa-alta (tira contorno/céu, deixa a textura); 0 = desliga
        "grad_pct": 50.0,                  # pixels válidos: gradiente >= este percentil dentro da máscara...
        "dif_pct": 50.0,                   # ...e variação temporal >= este percentil (borda parada não entra)
        "fb_max_px": 1.0,                  # erro máximo no teste ida e volta (px)
        "faixa_altura_px": 40.0,           # subida por faixas de altura acima do topo da chaminé (px na escala do 1º trecho)
        "lk": True,                        # 2º estimador (Lucas-Kanade) para comparação
    },
    "saida": {                             # vídeo de saída com sobreposição e revisão de qualidade (pluma.saida_video)
        "video": True,                     # gerar MP4 H.264 + GIF (taxa da análise; quadros descartados aparecem marcados)
        "gif_largura": 320,                # largura (px) do GIF exibido no notebook
        "gif_max_quadros": 150,            # mais quadros analisados que isso: GIF com 1 a cada k (tempo real mantido)
        "max_mb_notebook": 20.0,           # GIF maior que isso não é embutido no notebook (só o caminho)
        "frac_caixa_min": 0.3,             # caixa do detector vale para a pluma com >= essa fração da máscara dentro dela
        "revisao_n": 8,                    # quadros na grade de revisão
        "revisao_iou_anterior_min": 0.5,   # suspeito: IoU com o quadro anterior abaixo disso
        "revisao_salto_area_pct": 30.0,    # suspeito: variação de área entre quadros acima disso (%)
        "revisao_iou_ref_min": 0.6,        # suspeito: IoU com a referência manual abaixo disso
    },
    "analise": {
        "incerteza_rel_escala": 0.05,
        "x_min_m": 0.0,                    # exclui a zona de empuxo perto da chaminé do ajuste
        "bin_px": 8,
        "referencia_dir": "data/referencia",   # máscaras de referência: f<quadro de 6 dígitos>.png (+ .json dos cliques)
        "quadros_referencia": [],          # quadros a anotar (notebook 05); espalhar pelos trechos
        "semente": 0,
    },
    "demo": {                              # só no modo demo: parâmetros do vídeo sintético
        "duracao_s": 300.0, "fps": 2.0, "largura_px": 640, "altura_px": 360, "m_por_px": 0.375,
        "fonte_xy_px": [50, 220], "delta_graus": 60.0, "tendencia": -0.25,
        "plumas_extras": [],               # outras plumas: [{fonte_xy_px: [x, y], L0_fator: 0.7}] (DEMO de várias plumas)
    },
}

_ESCOLHAS = {
    ("modo",): ("video", "demo"),
    ("camera", "azimute_referencia"): ("magnetico", "verdadeiro"),
    ("vento", "fonte"): ("era5", "manual"),
    ("deteccao", "detector"): ("roboflow", "roboflow_modelo", "ultralytics", "sam3_texto", "fundo"),
    ("segmentacao", "segmentador"): ("sam2", "nenhum"),
    ("segmentacao", "prompt"): ("interior", "centro", "caixa"),
    ("segmentacao", "pos_processamento"): ("none", "largest", "full"),
    ("segmentacao", "modo"): ("video", "quadro"),
    ("segmentacao", "semente_quadro"): ("meio", "inicio"),
    ("superres", "modo"): ("auto", "sempre", "nunca"),
    ("superres", "metodo"): ("swinir", "bicubico", "realesrgan"),
}
_CAMINHOS = (("video", "arquivo"), ("vento", "era5_arquivo"), ("vento", "era5_dir"), ("vento", "inmet_dir"), ("vento", "metar_dir"),
             ("analise", "referencia_dir"),
             ("segmentacao", "sementes_dir"),
             ("deteccao", "pesos_yolo"))


class ConfigError(ValueError):
    """Erro(s) de config. `erros`: lista de TODOS os problemas achados (a mensagem lista todos de uma vez)."""

    def __init__(self, msg):
        self.erros = list(msg) if isinstance(msg, (list, tuple)) else [str(msg)]
        super().__init__(self.erros[0] if len(self.erros) == 1 else
                         f"{len(self.erros)} problemas na config:\n" + "\n".join(f"- {e}" for e in self.erros))


def _mesclar(base, novo, onde="", erros=None):
    """Completa `novo` com `base`. Com `erros` (lista), chaves desconhecidas são anotadas e puladas (para listar todas)."""
    out = copy.deepcopy(base)
    for k, v in (novo or {}).items():
        if k not in base:
            msg = f"chave desconhecida na config: '{onde}{k}'. Válidas: {sorted(base)}"
            if erros is None:
                raise ConfigError(msg)
            erros.append(msg)
            continue
        if isinstance(base[k], dict):
            if v is not None and not isinstance(v, dict):
                msg = f"'{onde}{k}' deve ser uma seção (dicionário)."
                if erros is None:
                    raise ConfigError(msg)
                erros.append(msg)
                continue
            out[k] = _mesclar(base[k], v, f"{onde}{k}.", erros)
        else:
            out[k] = v
    return out


def _normalizar_chamines(cfg, bruto):
    """`chamines` (lista) e `chamine` (forma antiga, uma só) -> sempre uma lista com id; `chamine` = a principal."""
    lista = cfg["chamines"]
    if lista and "chamine" in bruto:
        raise ConfigError("use `chamines` (lista) OU `chamine` (uma só), não os dois.")
    if not isinstance(lista, list):
        raise ConfigError("`chamines` deve ser uma lista de chaminés.")
    if not lista:
        lista = [dict(id="C1", **cfg["chamine"])]
    norm = []
    for i, c in enumerate(lista):
        if not isinstance(c, dict):
            raise ConfigError(f"chamines[{i}] deve ser um dicionário.")
        c = dict(c)
        cid = str(c.pop("id", f"C{i + 1}"))
        if not cid or any(ch in cid for ch in "/\\ ."):
            raise ConfigError(f"chamines[{i}]: id inválido {cid!r} (sem espaço, ponto ou barra: vira nome de arquivo).")
        norm.append(dict(id=cid, **_mesclar(PADRAO["chamine"], c, f"chamines[{i}].")))
    ids = [c["id"] for c in norm]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"ids de chaminé repetidos: {ids}")
    cfg["chamines"] = norm
    cfg["chamine"] = dict(norm[0])          # a principal
    return cfg


def _data_hora(v):
    if v is None or isinstance(v, datetime):
        return v
    try:
        return datetime.fromisoformat(str(v))
    except ValueError as e:
        raise ConfigError(f"metadados.data_hora_local inválida: {v!r} (use 'AAAA-MM-DD HH:MM:SS', horário local).") from e


def validar(cfg):
    """Confere a config inteira e levanta UM ConfigError com TODOS os problemas."""
    erros = []
    for chave, ok in _ESCOLHAS.items():
        v = cfg
        for k in chave:
            v = v[k]
        if v not in ok:
            erros.append(f"{'.'.join(chave)} = {v!r}; opções: {ok}")
    v = cfg["vento"]
    if cfg["vento"]["fonte"] == "manual" and (v["u_m_s"] is None) != (v["v_m_s"] is None):
        erros.append("vento manual: informe u_m_s E v_m_s (ou nenhum dos dois).")
    for lado in ("camera", "chamine"):
        lat, lon = cfg[lado]["lat"], cfg[lado]["lon"]
        try:
            if lat is not None and not -90 <= float(lat) <= 90 or lon is not None and not -180 <= float(lon) <= 180:
                erros.append(f"{lado}: lat/lon fora da faixa (graus decimais: lat −90 a 90, lon −180 a 180).")
        except (TypeError, ValueError):
            erros.append(f"{lado}: lat/lon devem ser números em graus decimais (ex.: -26.2439), não {lat!r}/{lon!r}.")
    for c in cfg["chamines"]:
        for k in ("topo_xy_px", "base_xy_px"):
            xy = c[k]
            if xy is not None and (not isinstance(xy, (list, tuple)) or len(xy) != 2):
                erros.append(f"chaminé {c['id']}: {k} deve ser [x, y].")
        fx = c["distancia_faixa_m"]
        if fx is not None and (not isinstance(fx, (list, tuple)) or len(fx) != 2 or not all(isinstance(x, (int, float)) for x in fx)
                               or not 0 < float(fx[0]) < float(fx[1])):
            erros.append(f"chaminé {c['id']}: distancia_faixa_m deve ser [mín, máx] em metros, 0 < mín < máx.")
    d = cfg["direcao"]
    if not 0 <= float(d["subida_min_graus"]) < float(d["subida_max_graus"]) < 89:
        erros.append("direcao: 0 <= subida_min_graus < subida_max_graus < 89.")
    tr = cfg["video"]["trechos"]
    if tr is not None and tr != "auto":
        if not isinstance(tr, list) or not tr:
            erros.append("video.trechos deve ser null, \"auto\" ou uma lista de {t0_s, t1_s}.")
        for t in (tr if isinstance(tr, list) else []):
            if (not isinstance(t, dict) or set(t) - {"t0_s", "t1_s", "rotulo"} or not {"t0_s", "t1_s"} <= set(t)
                    or not all(isinstance(t[k], (int, float)) for k in ("t0_s", "t1_s")) or float(t["t0_s"]) >= float(t["t1_s"])):
                erros.append(f"trecho inválido: {t!r} (use {{t0_s: 0, t1_s: 4}}, com t0_s < t1_s).")
    az = cfg["camera"]["azimute_graus"]
    if az is not None and az != "rumo_chamine":
        from .geometry import parse_azimuth

        try:
            parse_azimuth(az)
        except ValueError as e:
            erros.append(f"camera.azimute_graus: {e}")
    dec = cfg["camera"]["declinacao_graus"]
    if isinstance(dec, str) and dec != "wmm":
        erros.append("camera.declinacao_graus: número (leste positivo), \"wmm\" ou null.")
    ruins = set(cfg["segmentacao"]["sementes"]) - {"sam3_texto", "deteccao", "opacidade", "cliques"}
    if ruins or not cfg["segmentacao"]["sementes"]:
        erros.append(f"segmentacao.sementes: fontes inválidas {sorted(ruins)}; use sam3_texto, deteccao, opacidade, cliques.")
    if not 0 < float(cfg["segmentacao"]["semente_area_max"]) <= 1 or not 0 <= float(cfg["segmentacao"]["semente_cobertura_min"]) <= 1:
        erros.append("segmentacao.semente_area_max deve estar em (0, 1] e semente_cobertura_min em [0, 1].")
    if float(cfg["segmentacao"]["semente_raio_px"]) <= 0:
        erros.append("segmentacao.semente_raio_px deve ser positivo.")
    if not isinstance(cfg["metadados"]["hipoteses"], list):
        erros.append("metadados.hipoteses deve ser uma lista de textos.")
    if cfg["modo"] == "video" and not cfg["video"]["arquivo"]:
        erros.append("modo 'video' exige video.arquivo (ou use modo: demo).")
    if erros:
        raise ConfigError(erros)
    return cfg


def conferir(caminho, root=None):
    """Como `carregar`, mas NÃO para no primeiro problema: devolve (cfg ou None, lista de TODOS os erros da config)."""
    root = Path(root) if root else project_root()
    p = resolve(caminho, root)
    if not p.is_file():
        return None, [f"config não encontrada: {p}"]
    try:
        bruto = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        return None, [f"{p.name}: YAML inválido ({str(e).splitlines()[0]}); confira a indentação e os dois-pontos."]
    if not isinstance(bruto, dict):
        return None, [f"{p.name}: o YAML deve ser um dicionário de seções."]
    erros = []
    cfg = _mesclar(PADRAO, bruto, erros=erros)
    try:
        cfg = _normalizar_chamines(cfg, bruto)
    except ConfigError as e:
        erros += e.erros
        return None, erros
    try:
        cfg["metadados"]["data_hora_local"] = _data_hora(cfg["metadados"]["data_hora_local"])
    except ConfigError as e:
        erros += e.erros
        cfg["metadados"]["data_hora_local"] = None
    try:
        validar(cfg)
    except ConfigError as e:
        erros += e.erros
    for sec, k in _CAMINHOS:
        cfg[sec][k] = resolve(cfg[sec][k], root)
    return cfg, erros


def carregar(caminho, root=None, **sobrepor):
    """Lê o YAML, completa com PADRAO, valida e resolve caminhos a partir da raiz do projeto.

    `sobrepor`: seções a sobrepor (ex.: video={"fps_analise": 2}), útil em testes.
    Devolve um dicionário; cfg["_origem"] guarda o arquivo e o hash do conteúdo efetivo (registro, §10).
    """
    root = Path(root) if root else project_root()
    p = resolve(caminho, root)
    if not p.is_file():
        raise FileNotFoundError(f"config não encontrada: {p}")
    bruto = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(bruto, dict):
        raise ConfigError(f"{p}: o YAML deve ser um dicionário de seções.")
    cfg = _mesclar(_mesclar(PADRAO, bruto), sobrepor)
    cfg = _normalizar_chamines(cfg, bruto)
    cfg["metadados"]["data_hora_local"] = _data_hora(cfg["metadados"]["data_hora_local"])
    validar(cfg)
    h = hash_config(cfg)  # antes de resolver os caminhos: o hash não depende da máquina
    for sec, k in _CAMINHOS:
        cfg[sec][k] = resolve(cfg[sec][k], root)
    cfg["_origem"] = dict(arquivo=str(p), raiz=str(root), sha256_12=h)
    return cfg


def hash_config(cfg):
    """Hash curto do conteúdo efetivo (sem a seção _origem)."""
    s = json.dumps({k: v for k, v in cfg.items() if k != "_origem"}, sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]
