import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import argparse
from utile.constants import DATA_DIR
from utile.utiles import read_pandas_csv
from mlp.model import MLP

def parsing_data(data: pd.DataFrame, scaler=None):
    X = data.drop(columns=["id", "diagnosis"]).to_numpy()
    y = data["diagnosis"].map({"M":1,"B":0}).to_numpy()
 
    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        return X, y, scaler
    X = scaler.transform(X)
    return X, y, None


def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs=2, help="Paths to the training and validation CSV files, in that order")
    parser.add_argument("--layer",type=int, nargs="+",default=[24, 24, 24], help="Number of neurons in each hidden layer (e.g. --layer 24 24 24)")
    parser.add_argument("--epochs", type=int, required=True, help="Number of full passes over the training set")
    parser.add_argument("--activation", choices=["sigmoid", "relu", "softmax"], default=["relu","softmax"], help="Hidden activation")
    parser.add_argument("--loss", required=True, help="Loss function to minimize (e.g. categoricalCrossentropy)")
    parser.add_argument("--batch_size", type=int,default=None, help="Number of samples processed before each weight update")
    parser.add_argument("--learning_rate", type=float, required=True, help="Step size of each weight update (e.g. 0.0314)")
    return parser.parse_args()

if __name__ == "__main__":
    args = set_args()
    data_train = read_pandas_csv(args.dataset[0])
    data_val = read_pandas_csv(args.dataset[1])

    X_train, y_train, scaler = parsing_data(data_train)
    X_val, y_val, _ = parsing_data(data_val, scaler)
    
    model = MLP(args.learning_rate, args.batch_size, args.layer, args.loss, args.activation)
    network = model.createNetwork(X_train, y_train)
    params = model.init_params(network)
    model.forward_propagation(X_train, params, network)
    # print(network)
    # print(X_train.shape)
    # print(X_train.T.shape)
    
    # print(params['W1'].shape)
    # print(params['b1'].shape)
    # print(weight.shape, bias.shape)