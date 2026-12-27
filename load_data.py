
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Union
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from get_players import get_player

DATA_DIR = Path("Data")
BASE_URL = "https://dlsinside.com/"
LIST_URL = "https://dlsinside.com/players/dls27/169-27040/p/{}"
MAX_WORKERS = 8

def _ruta(pos: str) -> Path:
    return DATA_DIR / f"{pos}.csv"

def read_df_position(pos: str) -> pd.DataFrame:
    return pd.read_csv(_ruta(pos))

def save_player(player: Union[str, pd.Series]) -> bool:
    if isinstance(player, str):
        print("Saving player from " + player)
        player = get_player(player)

    ruta = _ruta(player["position"])
    fila = player.to_frame().T
    linea = fila.to_csv(header=False, index=False, lineterminator="")

    existe = ruta.exists()
    if existe:
        with ruta.open(encoding="utf-8") as f:
            if any(l.rstrip("\r") == linea.rstrip("") for l in f):
                return False

    DATA_DIR.mkdir(exist_ok=True)
    with ruta.open("a", encoding="utf-8", newline="") as f:
        f.write(fila.to_csv(header=not existe, index=False, lineterminator=""))
    return True

def procesar_pagina(i: int) -> tuple[int, list[pd.Series], list[str]]:
    url = LIST_URL.format(i)
    jugadores: list[pd.Series] = []
    errores: list[str] = []

    with requests.Session() as session:
        session.headers["User-Agent"] = "Mozilla/5.0"
        resp = session.get(url, timeout=30)
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    vistos = set()
    for canvas in soup.select("canvas.canvas-player"):
        for a in canvas.find_parents("a"):
            href = a.get("href")
            if href and href not in vistos:
                vistos.add(href)
                player_url = urljoin(BASE_URL, href)
                try:
                    jugadores.append(get_player(player_url))
                except Exception as e:
                    errores.append(f"{player_url}: {e}")

    return i, jugadores, errores

def save_players(inicio: int = 299, fin: int = 1296) -> None:
    paginas_fallidas: list[int] = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, max_tasks_per_child=1) as pool:
        futuros = {pool.submit(procesar_pagina, i): i for i in range(inicio, fin)}

        for fut in as_completed(futuros):
            i = futuros[fut]
            try:
                _, jugadores, errores = fut.result()
            except Exception as e:
                print(f"Página {i} falló: {e}", flush=True)
                paginas_fallidas.append(i)
                continue

            nuevos = sum(save_player(p) for p in jugadores)
            print(f"Página {i}: {len(jugadores)} jugadores, {nuevos} nuevos, "
                  f"{len(errores)} errores", flush=True)
            for err in errores:
                print("   ", err, flush=True)

    if paginas_fallidas:
        print("Páginas fallidas:", sorted(paginas_fallidas))

if __name__ == "__main__":
    save_players()

