
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from get_players import get_player

DATA_DIR = Path("Data")
BASE_URL = "https://dlsinside.com/"
LIST_URL = "https://dlsinside.com/players/dls27/169-27040/p/{}"
MAX_WORKERS = 16

_local = threading.local()

def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    return _local.s

def hrefs_de_pagina(i: int) -> list[str]:
    resp = _session().get(LIST_URL.format(i), timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    hrefs = {a["href"] for c in soup.select("canvas.canvas-player")
             for a in c.find_parents("a", href=True)}
    return [urljoin(BASE_URL, h) for h in hrefs]

class Guardador:
    def __init__(self):
        self.vistas: dict[str, set[str]] = {}

    def _cargar(self, pos: str) -> set[str]:
        if pos not in self.vistas:
            ruta = DATA_DIR / f"{pos}.csv"
            self.vistas[pos] = (
                {l.rstrip("\r") for l in ruta.open(encoding="utf-8")}
                if ruta.exists() else set()
            )
        return self.vistas[pos]

    def guardar(self, player: pd.Series) -> bool:
        pos = player["position"]
        vistas = self._cargar(pos)
        fila = player.to_frame().T
        linea = fila.to_csv(header=False, index=False, lineterminator="")
        if linea in vistas:
            return False
        ruta = DATA_DIR / f"{pos}.csv"
        existe = ruta.exists()
        DATA_DIR.mkdir(exist_ok=True)
        with ruta.open("a", encoding="utf-8", newline="") as f:
            f.write(fila.to_csv(header=not existe, index=False, lineterminator=""))
        vistas.add(linea)
        return True

def save_players(inicio: int = 299, fin: int = 1296) -> None:
    urls: set[str] = set()
    paginas_fallidas = []

    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        futs = {pool.submit(hrefs_de_pagina, i): i for i in range(inicio, fin)}
        for f in as_completed(futs):
            try:
                urls.update(f.result())
            except Exception as e:
                paginas_fallidas.append(futs[f])
                print(f"Página {futs[f]} falló: {e}", flush=True)
        print(f"{len(urls)} jugadores por descargar", flush=True)

        g = Guardador()
        nuevos = 0
        futs = {pool.submit(get_player, u): u for u in urls}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                nuevos += g.guardar(f.result())
            except Exception as e:
                print(f"{futs[f]}: {e}", flush=True)
            if n % 200 == 0:
                print(f"{n}/{len(urls)} ({nuevos} nuevos)", flush=True)

    if paginas_fallidas:
        print("Páginas fallidas:", sorted(paginas_fallidas))

if __name__ == "__main__":
    save_players()

