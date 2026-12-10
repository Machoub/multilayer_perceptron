import pandas as pd
from utile.constants import COLUMNS

def read_pandas_csv(path: str):
    return pd.read_csv(path, header=None, names=COLUMNS)

