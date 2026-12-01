"""Proveniência: o que é preciso para ligar um resultado ao código que o produziu."""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]


class DirtyTreeError(RuntimeError):
    """Há mudanças não commitadas em arquivos rastreados."""


# Dados e entregáveis, não código: mudar algo aqui não altera o que um run executa.
# Precisam ficar de fora porque os resultados v3 passaram a ser versionados (05480d5) e a
# própria campanha reescreve ``results/.../campaign_status.json`` ao começar.
DATA_DIRS = ("results", "outputs")


def git_state(root: Path = REPO_ROOT) -> Tuple[str, bool]:
    """``(commit, sujo)``.

    Sujo = arquivo rastreado modificado fora de ``DATA_DIRS``, ou arquivo novo dentro do
    pacote. Resultados e entregáveis (rastreados ou não) não contam.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()
    excludes = [f":(exclude){d}" for d in DATA_DIRS]
    dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", ".", *excludes)) or \
        bool(git("status", "--porcelain", "--", "seriguela"))
    return git("rev-parse", "HEAD") or "desconhecido", dirty


def config_hash(config: Dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def collect(config: Dict, data_hash: str, allow_dirty: bool = False) -> Dict:
    import numpy
    import peft
    import sympy
    import torch
    import transformers

    commit, dirty = git_state()
    if dirty and not allow_dirty:
        raise DirtyTreeError("árvore git suja: faça commit antes de um run de campanha "
                             "(ou use --allow_dirty em testes)")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "commit": commit, "dirty": dirty, "config_hash": config_hash(config), "data_hash": data_hash,
        "started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "platform": platform.platform(), "gpu": gpu,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "numpy": numpy.__version__, "sympy": sympy.__version__},
    }
