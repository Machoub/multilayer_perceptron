import pandas as pd
import numpy as np
from pathlib import Path
from utile.constants import COLUMNS

def read_pandas_csv(path: str):
    return pd.read_csv(path, header=None, names=COLUMNS)

def write_csv(data: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, header=False)
