import pandas as pd
from utile.constants import FEATURES

def read_pandas_csv(path: str):
    data = pd.read_csv(path, header=None, names=FEATURES)
    return data

