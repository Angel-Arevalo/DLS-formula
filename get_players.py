
import json
import re

import pandas as pd
import requests

campos_interes = [
    "rating", "position", "height", "speed", "acceleration", "stamina",
    "strength", "control", "passing", "shooting", "tackling",
    "gkHandling", "gkReactions",
]

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "Mozilla/5.0"

_MARCA = b"playersListData"
_PATRON = re.compile(rb"playersListData\s*=\s*(\[.*?\]);", re.DOTALL)

def _descargar_hasta_datos(url: str) -> bytes:
    buffer = bytearray()
    inicio = -1
    with _SESSION.get(url, timeout=10, stream=True) as r:
        r.raise_for_status()
        for chunk in r.iter_content(chunk_size=16384):
            buffer += chunk
            if inicio == -1:
                inicio = buffer.find(_MARCA)
            if inicio != -1 and buffer.find(b"];", inicio) != -1:
                break
    return bytes(buffer)

def _a_numero(v):
    if isinstance(v, str):
        v = v.strip()
        if not v:
            return 0
        try:
            return float(v) if "." in v else int(v)
        except ValueError:
            return v
    return 0 if v is None else v


def get_player(url: str) -> pd.Series:
    contenido = _descargar_hasta_datos(url)

    match = _PATRON.search(contenido)
    if not match:
        raise ValueError("No se encontró playersListData")

    data = json.loads(match.group(1))[1]

    return pd.Series({k: _a_numero(data.get(k)) for k in campos_interes})

