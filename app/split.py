import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from utile.utiles import read_pandas_csv

def set_args():
    parser = argparse.ArgumentParser(  
        description='sum the integers at the command line')
    parser.add_argument("dataset", help="/Path dataset to split")
    parser.add_argument("--ratio", type=float,default=0.8,help="Train ratio")
    parser.add_argument("--seed", type=int, default=42, help="seed for same split")
    parser.add_argument("--out", type=str, default="data/", help="Path of train.csv validation.csv")

    return parser.parse_args()


if __name__ == "__main__":
    args = set_args()
    data = read_pandas_csv(args.dataset)
    X = data.drop(["id", "diagnosis"], axis=1)
    y = data["diagnosis"]
    X_train, X_val, y_train, y_val = train_test_split(X, y, train_size=args.ratio, random_state=args.seed, stratify=y)
    print(X_train)
    print("--------------")
    print(X_val)
    
    
