import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def ensure_dirs(root: Path) -> Dict[str, Path]:
    figures = root / "figures"
    data = root / "data"
    logs = root / "logs"
    for p in (root, figures, data, logs):
        p.mkdir(parents=True, exist_ok=True)
    return {"root": root, "figures": figures, "data": data, "logs": logs}


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, cls=NumpyEncoder), encoding="utf-8")


def save_dataframe(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False)


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, **arrays)
