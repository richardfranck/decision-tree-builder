import numpy as np


def calculate_entropy(y):
    """ Compute the Shannon entropy of a NumPy array of class labels.

    Args:
        y (numpy.ndarray): 1D array or list of class labels.

    Returns:
        entropy (float): The Shannon entropy (in bits), where 0.0 indicates a pure set
        (all labels the same) and higher values indicate greater disorder.
    """
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def split_dataset(X, y, attribute, value):
    """ Split the dataset (X, y) into left and right branches based on a given attribute and threshold value.

        The function creates two branches:
            - left branch:  X[:, attribute] <= value
            - right branch: X[:, attribute] > value

    Args:
        X (numpy.ndarray): Feature matrix of shape (N, K)
        y (numpy.ndarray): Label vector of shape (N,)
        attribute (int): Column index of the feature to split on
        value (float): Threshold to split by

    Returns:
        tuple: (X_left, y_left, X_right, y_right)
    """
    attribute_data_column = X[:, attribute]

    # left_branch_indicator is an array with True for elements with attribute_data_column <= value and False otherwise.
    # right_branch_indicator is an array with True for elements with attribute_data_column > value and False otherwise,
    left_branch_indicator = attribute_data_column <= value
    right_branch_indicator = attribute_data_column > value

    # Create subsets of data for the left and right branch depending consisting of the elements for which the specified condition is True. 
    X_left = X[left_branch_indicator]
    y_left = y[left_branch_indicator]
    X_right = X[right_branch_indicator]
    y_right = y[right_branch_indicator]

    return X_left, y_left, X_right, y_right


def compute_information_gain(X, y, attribute, value):
    """ Compute the information gain obtained by splitting the dataset (X, y)
        on a specified attribute and threshold value.

    Args:
        - X (numpy.ndarray): Feature matrix of shape (N, K), where N is the number
          of samples and K is the number of attributes.
        - y (numpy.ndarray): Label vector of shape (N,).
        - attribute (int): Index of the feature (column) used for the split.
        - value (float): Threshold value for the split.

    Returns:
        info_gain (float): The information gain value. Returns 0.0 if the split
        does not divide the dataset (i.e., one of the branches is empty).
    """
    # (1) Split the dataset according to attribute and value. 
    X_left, y_left, X_right, y_right = split_dataset(X, y, attribute, value)

    # (2) Return zero if any of the arrays are empty:
    if len(y_left) == 0 or len(y_right) == 0:
        return 0.0

    # (3) Compute the entropy of the parent and its two children. 
    parent_entropy = calculate_entropy(y)
    left_entropy = calculate_entropy(y_left)
    right_entropy = calculate_entropy(y_right)

    # (4) Compute the information gain.
    n = len(y)
    weighted_child_entropy = (len(y_left)/n) * left_entropy + (len(y_right)/n) * right_entropy
    info_gain = parent_entropy - weighted_child_entropy
    
    return info_gain


def best_split_for_feature(X, y, j):
    """Finds the best threshold for one specific feature.

    Args:
        - X: is a numpy array with shape (N, 7),
            where N is the number of instances
            K=7 is the number of features
        - y is a numpy array with shape (N, ) and each element should be 
            an integer from 1 to 4 (representing a class)
        - j ∈ {0, 1, 2, 3, 4, 5, 6} is one specific feature for which we
        are checking the best split value

    Returns:
        tuple: returns a tuple of (best_ig, best_threshold), each being an integer
            - best_ig: contains the information gain value for the best split 
            - best_threshold: contains the specific threshold we choose to split on
            
    """
    # 1) Sort the columns in X from smallest to largest.
    col = X[:, j]
    order = np.argsort(col)
    col_sorted = col[order]

    # 2) Build split thresholds as midpoints between DISTINCT adjacent values
    unique_vals = np.unique(col_sorted)
    split_values = (unique_vals[:-1] + unique_vals[1:]) / 2

    # 3) Evaluate the IG for dataset when split by each unique split value. Return best split and its IG.
    best_ig = -np.inf
    best_split = None

    for split in split_values:
        ig = compute_information_gain(X, y, attribute=j, value=split)
        if ig > best_ig:
            best_ig, best_split = ig, split

    return best_ig, best_split


def find_best_split(X, y):
    """Iterate all features, calc each feature's best threshold,
    then return the global best (attribute, value).
    
    Args:
        - X: is a numpy array with shape (N, 7),
            where N is the number of instances
            K=7 is the number of features
        - y is a numpy array with shape (N, ) and each element should be 
            an integer from 1 to 4 (representing a class)

    Returns:
        tuple: returns a tuple of (best_split_attribute, best_split_value), where:
            - best_split_attribute: is an integer ∈ {0, 1, 2, 3, 4, 5, 6}, corresponding 
            to the best attribute to split by,
            - best_split_value: is a float, corresponding to the value we should split 
            the attribute by for max info gain.
    
    """
    # Compute the number of features (we know it is 7)
    n_features = X.shape[1]
    # we will store the best split threshold and info gain for ALL features here
    feature_bests = {} #j -> {"threshold": t*, "info_gain": ig*}

    # The feature with the highest information gain will be stored in this dict
    best_overall = {
        "attribute": None,
        "value": None,
        "info_gain": -np.inf,
    }

    # Iterate through all features j ∈ {0, 1, 2, 3, 4, 5, 6}
    for j in range(n_features):
        ig_j, split_j = best_split_for_feature(X, y, j)
        feature_bests[j] = {"best_split": split_j, "info_gain": ig_j}

        # If ig_j is better than current best, update best_overall dict
        if ig_j > best_overall["info_gain"]:
            best_overall.update({"attribute": j, "value": split_j, "info_gain": ig_j})

    # Return our best split attribute and value
    best_split_attribute = best_overall["attribute"]
    best_split_value = best_overall["value"]

    return best_split_attribute, best_split_value
