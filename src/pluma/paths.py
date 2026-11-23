"""Raiz do projeto: todos os caminhos (config, data, results) partem dela, e não do diretório de execução.

Motivo: localmente o Jupyter roda em `notebooks/` e no Colab em `/content/pluma-chamine`;
caminhos relativos ao diretório de execução davam resultados diferentes nos dois casos.
"""
from __future__ import annotations

import os
from pathlib import Path

_MARCA = 'name = "pluma"'


def _e_raiz(p: Path) -> bool:
    f = p / "pyproject.toml"
    try:
        return f.is_file() and _MARCA in f.read_text(encoding="utf-8")
    except OSError:
        return False


def project_root(start=None) -> Path:
    """Raiz do projeto (pasta do pyproject.toml do pacote `pluma`).

    Ordem: variável PLUMA_ROOT; pasta do pacote instalado em modo editável (src/pluma -> raiz);
    subindo a partir de `start` (padrão: diretório atual).
    """
    env = os.environ.get("PLUMA_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if not _e_raiz(p):
            raise FileNotFoundError(f"PLUMA_ROOT={env} não contém o pyproject.toml do pacote pluma.")
        return p
    pkg = Path(__file__).resolve().parents[2]
    if _e_raiz(pkg):
        return pkg
    p = Path(start or Path.cwd()).resolve()
    for q in (p, *p.parents):
        if _e_raiz(q):
            return q
    raise FileNotFoundError("Raiz do projeto não encontrada: rode dentro de pluma-chamine/ ou defina PLUMA_ROOT.")


def resolve(path, root=None) -> Path | None:
    """Caminho relativo -> relativo à raiz do projeto; absoluto fica como está; None fica None."""
    if path is None or path == "":
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path(root) if root else project_root()) / p


def load_dotenv(root=None, override=False):
    """Lê <raiz>/.env (linhas NOME=valor) para os.environ. Devolve os NOMES lidos (nunca os valores).

    Usado para ROBOFLOW_API_KEY no VS Code/Jupyter local. O .env está no .gitignore.
    """
    p = (Path(root) if root else project_root()) / ".env"
    if not p.is_file():
        return []
    lidos = []
    for linha in p.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        k, v = linha.removeprefix("export ").split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if override or k not in os.environ:
            os.environ[k] = v
        lidos.append(k)
    return lidos
