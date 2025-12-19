import numpy as np

def load_dataset(filepath):
    """ Load a numeric dataset from a text file.

        Assumes each row is a sample, the last column is the class label,
        and values are space- or tab-separated.

        Args:
            filepath (str): Path to the dataset file.

        Returns:
            tuple: (X, y, classes)
            X (np.ndarray): Feature matrix of shape (N, K) with float elements.
            y (np.ndarray): Integer label vector of shape (N,).
            classes (np.ndarray): Sorted unique class labels of shape (C,).
    """
    raw_data = np.loadtxt(filepath)  
    X = raw_data[:, :-1].astype(float)
    y = raw_data[:, -1].astype(int)
    classes = np.unique(y)
    return X, y, classes