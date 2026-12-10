import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split
from utile.utiles import read_pandas_csv, write_csv
from utile.constants import DATA_DIR

def set_args():
    parser = argparse.ArgumentParser(  
        description='sum the integers at the command line')
    parser.add_argument("dataset", help="/Path dataset to split")
    parser.add_argument("--ratio", type=float, default=0.8, help="Train ratio")
    parser.add_argument("--seed", type=int, default=42, help="seed for same split")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="Path of train.csv validation.csv")

    return parser.parse_args()


if __name__ == "__main__":
    args = set_args()
    data = read_pandas_csv(args.dataset)

    data_train, data_val = train_test_split(data, train_size=args.ratio, random_state=args.seed, stratify=data["diagnosis"])

    write_csv(data_train, args.out / 'train.csv')
    write_csv(data_val, args.out / 'validation.csv')
    
