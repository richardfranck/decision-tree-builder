import numpy as np
from dtree.decisiontree import DecisionTree
from dtree.pruning import Pruner
from dtree.data_utils import load_dataset
from dtree.tree_utils import max_depth_of_tree, predict



def evaluate(X, y, trained_tree):
    """ As explained in the spec, this function returns the accuracy of 
    a tree for a given test data set. This is specifically for pruning.

    Args:
        X (ndarray): Array of features from the test set (e.g. kth fold)
        y (ndarray): Array of labels from the test set.
        trained_tree (dict): Input tree - can be pruned or not.

    Returns:
        accuracy (float): Accuracy of the tree i.e. (#correct labels)/(#total labels).
    """
    # Generate predictions (ndarray of them)
    predicted = predict(trained_tree, X)

    # Compute the accuracy
    accuracy = np.sum(predicted == y) / len(y)

    return accuracy


def split_k_folds(X, y, k_folds=10, seed=42):
    """ Splits the indices of the data set into k folds (k=10 for the project). Each fold
        is later cycled through one at a time as the test data set.

    Args:
        X (ndarray): Feature matrix (N, K)
        y (ndarray): Labels (N,)
        k (int): Integer > 0 that indicates how many sub-data sets we test over.

    Returns: 
        folds (list[ndarray]): list of arrays of indices. Each array is a block for a fold.
    """
    k = k_folds
    total_rows = int(X.shape[0]) # Need the total number of datapoints for even splitting

    indices = np.arange(total_rows) # get original indices

    # Shuffle the indices in case the data set has grouped anything together
    np.random.seed(seed)  
    shuffled_i = np.random.permutation(indices)

    # Pre-prescribe the fold sizes as a list.
    fold_sizes = [total_rows // k]*k
    # Evenly distribute overflow if there is a remainder (likely not though since k=10 is almost definite).
    if total_rows % k != 0:
        for i in range(total_rows % k):
            fold_sizes[i] += 1 

    # Make list of lists of indices that represent folds.
    folds = []
    current_i = 0
    for size in fold_sizes:
        folds.append(shuffled_i[current_i:current_i + size])
        current_i += size

    return folds 


def generate_confusion_matrix(y_true, y_pred, classes):
    """ Generate the confusion matrix.

    Args:
        y_true (ndarray): Array of true class labels.
        y_pred (ndarray): Array of predicted class labels.
        classes (ndarray): Array of classes (room [1,2,3,4]).

    Returns:
        matrix (ndarray): len(class) x len(class) confusion matrix (will likely be 4x4).
    """
    # Initialise matrix of integer zeros
    matrix = np.zeros((len(classes), len(classes)), dtype = int)

    # Mapping classes (room numbers) to indices for the matrix. Just in case rooms do not start from 1 etc.
    mapping = {}
    for index, cl in enumerate(classes): 
        mapping[cl] = index 

    for i, j in zip(y_true, y_pred):
        matrix[mapping[i], mapping[j]] += 1

    return matrix 


def calculate_accuracy(confusion_matrix):
    """ Calculate the accuracy using the confusion matrix entries. Note this is different to the evaluate function.

    Args:
        confusion_matrix (ndarray): Confusion matrix generated from the generate_confusion_matrix func.
    
    Returns:
        accuracy (float): Accuracy of the tree performance (likely from averaging across 10 folds).
    """
    all_TP = np.sum(np.diag(confusion_matrix)) # Total true positives (i.e. sum of diagonals of matrix).
    total = np.sum(confusion_matrix) # Grand total of data points (sum of all entries in matrix).

    if total == 0: # 0 division case - return 0.0 accuracy.
        accuracy = 0.0
    else:
        accuracy = all_TP/total

    return accuracy


def calculate_recall(confusion_matrix):
    """ Calculate the recall = TP/(TP + FN). Note the denominator is actually the sum of a row (class)
    in the confusion matrix.

    Args: 
        confusion_matrix (ndarray): Confusion matrix generated from the generate_confusion_matrix func.

    Returns:
        recalls (list): List of the recall for every class (respective to the order of matrix rows from top to bottom).
    """
    recalls = []

    # Calculate recall for each class.
    for i in range(0,confusion_matrix.shape[0]):
        TP = confusion_matrix[i,i]
        TP_and_FN = np.sum(confusion_matrix[i,:])
        if TP_and_FN == 0: # Note: if denominator = 0 then return 0.0 as recall for that class.
            recall = 0.0
        else:
            recall = TP/TP_and_FN
        recalls.append(recall)

    return recalls # List of recalls in order of class (classes top to bottom of matrix).


def calculate_precision(confusion_matrix):
    """ Calculate the precision = TP/(TP + FP). Note the denominator is actually the sum of a column 
    (class prediction) in the confusion matrix.

    Args: 
        confusion_matrix (ndarray): Confusion matrix generated from the generate_confusion_matrix func.

    Returns:
        precisions (list): List of the precision for every class (respective to the order of matrix rows from top to bottom).
    """
    precisions = []

    # Calculate precision for each class.
    for i in range(0,confusion_matrix.shape[0]):
        TP = confusion_matrix[i,i]
        TP_and_FP = np.sum(confusion_matrix[:,i])
        if TP_and_FP == 0: # Note: if denominator = 0 then return 0.0 as precision for that class.
            precision = 0.0
        else:
            precision = TP/TP_and_FP
        precisions.append(precision)
    return precisions


def calculate_f1_measure(recall, precision):
    """ Calculate F1 measure = (2 * precision * recall)/(precision + recall).

    Args:
        recall (list): Output of calculate_recall function - list of recalls per class.
        precision (list): Output of calculate_precision_function - list of precisions per class.

    Returns:
        f1_measures (list): List of F1 measures per class.
    """
    f1_measures = []

    # Calucluate f1 measure for each class using precision and recall.
    for i, j in zip(precision,recall):
        denominator = i + j
        if i + j == 0: # Note: if denominator = 0, then return 0.0 f1-measure.
            f1 = 0.0
        else:
            numerator = 2*i*j
            f1 = numerator/denominator
        f1_measures.append(f1)

    return f1_measures
        

def cv_evaluate(filepath, k_folds=10):
    """Performs k-folds cross validation (and returns the desired overall metrics).

    Args:
        filepath (str): The FILEPATH (not array etc.) to the data set (clean or noisy etc.).
        k_folds (int): Number of folds (likely 10).

    Returns:
        matrix (ndarray): Overall confusion matrix after k-folds.
        accuracy (float): Overall accuracy (using the matrix).
        precision (ndarray): 1D array of precisions per class (e.g. 4 entries for rooms 1-4).
        recall (ndarray): 1D array of recalls per class (e.g. 4 entries for rooms 1-4).
        f1 (ndarray): 1D array of f1-measures for every class.
    """
    # Load dataset
    X, y, classes = load_dataset(filepath)

    # Load indices for folds
    folds = split_k_folds(X, y, k_folds, seed=42)

    # Initialise lists to contain ALL true and predicted labels ('all' i.e. after all k-folds).
    all_true_y = []
    all_pred_y = []

    # Initialise Decision Tree class.
    dt = DecisionTree()

    # Run the training and testing k times.
    for fold in folds:
        test_i = fold # Set the indices of the test fold.
        # Generate training fold indices.
        train_i_list = [] # Initialise a list to add the OTHER (training) folds to. Later make this an array.
        for other_fold in folds:
            if np.array_equal(fold, other_fold): # If same fold, move on (make sure test is not in training).
                continue
            else:
                train_i_list.append(other_fold)
        
        train_i = np.concatenate(train_i_list)

        X_train = X[train_i]
        y_train = y[train_i]
        X_test = X[test_i]
        y_test = y[test_i]

        # Train the tree based on the current fold.
        tree = dt.build_decision_tree(X_train, y_train) 

        y_pred = predict(tree, X_test)

        all_true_y.extend(y_test)
        all_pred_y.extend(y_pred)

    # Calculate all metrics using all the data from all k-folds.
    matrix = generate_confusion_matrix(all_true_y, all_pred_y, classes)
    accuracy = calculate_accuracy(matrix)
    precision = calculate_precision(matrix)
    recall = calculate_recall(matrix)
    f1 = calculate_f1_measure(recall, precision)

    return matrix, accuracy, precision, recall, f1 


def pruned_evaluation(filepath):
    """ Perform a nested 10-fold cross-validation to evaluate decision tree pruning performance.

        Args:
            filepath (str): A filepath to the dataset file .

        Returns:
            tuple:
                (
                matrix (ndarray): 4x4 confusion matrix aggregated across all folds,
                accuracy (float): Overall classification accuracy,
                precision (list[float]): Per-class precision values,
                recall (list[float]): Per-class recall values,
                f1 (list[float]): Per-class F1-measure values,
                avg_tree_depth (float): Average depth of trees before pruning,
                avg_pruned_tree_depth (float): Average depth of trees after pruning
                )
    """
    X, y, classes = load_dataset(filepath)
    outer_folds = 10
    seed = 42
    folds = split_k_folds(X, y, outer_folds, seed)

    all_true_y = []
    all_pred_y = []

    pre_pruning_depths = []
    post_pruning_depths = []

    dt = DecisionTree()

    for fold in folds:
        test_fold = fold
        not_test_folds_list = [f for f in folds if not np.array_equal(f, test_fold)]

        for not_test_fold in not_test_folds_list:
            validation_fold = not_test_fold
            training_fold_list = [f for f in not_test_folds_list if not np.array_equal(f, validation_fold)]
            training_fold = np.concatenate(training_fold_list)

            X_train = X[training_fold]
            y_train = y[training_fold]

            X_validation = X[validation_fold]
            y_validation = y[validation_fold]

            X_test = X[test_fold]
            y_test = y[test_fold]

            tree = dt.build_decision_tree(X_train, y_train)
            tree_depth = max_depth_of_tree(tree)
            pre_pruning_depths.append(tree_depth)

            pruner = Pruner(tree, X_train, y_train, X_validation, y_validation)
            pruned_tree = pruner.prune_until_converged()
            pruned_tree_depth = max_depth_of_tree(pruned_tree)
            post_pruning_depths.append(pruned_tree_depth)

            y_pred = predict(pruned_tree, X_test)
 
            all_true_y.extend(y_test)
            all_pred_y.extend(y_pred)

    matrix = generate_confusion_matrix(all_true_y, all_pred_y, classes)
    accuracy = calculate_accuracy(matrix)
    precision = calculate_precision(matrix)
    recall = calculate_recall(matrix)
    f1 = calculate_f1_measure(recall, precision)
    avg_tree_depth = sum(pre_pruning_depths)/len(pre_pruning_depths)
    ave_pruned_tree_depth = sum(post_pruning_depths)/len(post_pruning_depths)

    return matrix, accuracy, precision, recall, f1, avg_tree_depth, ave_pruned_tree_depth


def run_evaluation(filepath):
    """ Run a 10-fold cross-validation and present evaluation metrics. """
    matrix, accuracy, precision, recall, f1_measure = cv_evaluate(filepath, k_folds=10)

    print("Confusion matrix of the dataset:")
    print(f"{matrix} \n")
    print(f"Accuracy:                 {accuracy:.4f}")
    print(f"Precision (per class):   {np.round(precision, 4)}")
    print(f"Recall (per class):      {np.round(recall, 4)}")
    print(f"F1-measure (per class):  {np.round(f1_measure, 4)}")
    print()


def run_pruned_evaluation(filepath):
    """ Run a nested 10-fold cross-validation and evaluate performance after pruning. """
    (
    matrix_pruned,
    accuracy_pruned,
    precision_pruned,
    recall_pruned,
    f1_pruned,
    avg_tree_depth,
    avg_pruned_tree_depth) = pruned_evaluation(filepath)

    print("Confusion Matrix (4x4):")
    print(matrix_pruned)
    print()
    print("Metrics Summary:")
    print(f"Accuracy:                      {accuracy_pruned:.4f}")
    print(f"Precision (per class):        {np.round(precision_pruned, 4)}")
    print(f"Recall (per class):           {np.round(recall_pruned, 4)}")
    print(f"F1-Score (per class):         {np.round(f1_pruned, 4)}")
    print()
    print("Tree Depth Summary:")
    print(f"Average depth before pruning: {avg_tree_depth:.4f}")
    print(f"Average depth after pruning:  {avg_pruned_tree_depth:.4f}")
    print()



if __name__ == "__main__":

    clean_filepath = "wifi_db/clean_dataset.txt"
    noisy_filepath = "wifi_db/noisy_dataset.txt"

    print("\n--- Evaluating of the Clean Dataset ---")
    run_evaluation(clean_filepath)
    print("\n--- Evaluating of the Noisy Dataset ---")
    run_evaluation(noisy_filepath)

    print("\n--- Nested Cross-Validation Results (Clean Dataset, After Pruning) ---")
    run_pruned_evaluation(clean_filepath)

    print("\n--- Nested Cross-Validation Results (Noisy Dataset, After Pruning) ---")
    run_pruned_evaluation(noisy_filepath)
    print("\n\n")
