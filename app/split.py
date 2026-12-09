import argparse
import pandas as pd
from utile.utiles import read_pandas_csv

def set_args():
    parser = argparse.ArgumentParser(  
        description='sum the integers at the command line')
    parser.add_argument("dataset", help="/Path dataset to split")
    parser.add_argument("--ratio", type=float,default=0.8,help="Train ratio")
    parser.add_argument("--seed", type=int, default=42, help="seed for same split")
    parser.add_argument("--out", type=str, default="data/", help="Path of train.csv validation.csv")

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = set_args()
    data = read_pandas_csv(args.dataset)
    print(data)
    
    
