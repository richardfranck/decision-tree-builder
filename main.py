from dtree.data_utils import load_dataset
from dtree.decisiontree import DecisionTree
from dtree.evaluation import evaluate, run_evaluation, run_pruned_evaluation 


if __name__=="__main__":

    clean_filepath = "wifi_db/clean_dataset.txt"
    noisy_filepath = "wifi_db/noisy_dataset.txt"


    # Load the clean dataset (features X, labels y, and class names).
    X, y, classes = load_dataset(clean_filepath)
    dt = DecisionTree()
    
    # Train a decision tree on the clean dataset.
    trained_tree = dt.build_decision_tree(X, y)

    # Evaluate the trained tree on the training split (report training accuracy).
    accuracy = evaluate(X, y, trained_tree)
    print(f"The accuracy of the trained tree on the training data is {accuracy * 100:.2f}%")

    # Save a visualisation of the trained tree.
    dt.visualise_tree(save_path="decision_tree_visualisation.png")

    # ----- Evaluation using 10-fold cross validation -----
    # Clean dataset (unpruned).
    print("\n--- Evaluating of the Clean Dataset ---")
    run_evaluation(clean_filepath)
    # Noisy dataset (unpruned).
    print("\n--- Evaluating of the Noisy Dataset ---")
    run_evaluation(noisy_filepath)

    # ----- Nested cross-validation after pruning -----
    # Clean dataset 
    print("\n--- Nested Cross-Validation Results (Clean Dataset, After Pruning) ---")
    run_pruned_evaluation(clean_filepath)
    # Noisy dataset
    print("\n--- Nested Cross-Validation Results (Noisy Dataset, After Pruning) ---")
    run_pruned_evaluation(noisy_filepath)
    print("\n\n")
