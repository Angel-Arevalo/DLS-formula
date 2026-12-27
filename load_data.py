from pathlib import Path
from typing import Union

import pandas as pd

from get_players import get_player

DATA_DIR = Path("Data")

def _ruta(pos: str) -> Path:
    return DATA_DIR / f"{pos}.csv"

def read_df_position(pos: str) -> pd.DataFrame:
    return pd.read_csv(_ruta(pos))

def save_player(player: Union[str, pd.Series]) -> bool:
    if isinstance(player, str):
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

save_player("https://dlsinside.com/player/andy-dunn/5579/dls27/169-27040")

