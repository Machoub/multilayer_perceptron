import numpy as np

def categorical_Crossentropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 0.000001, 0.999999)
    m = y_true.shape[1]
    return - 1/m * np.sum(y_true * np.log(y_pred))