# Building a Decision Tree, October 2025

# Setup & Code Execution

- The required packages to execute the code are listed in "requirements.txt". 
  To install these packages run: 
```
  pip install -r requirements.txt
```
- The code is organised as a package. To execute the code that produces 
  the results in the report run:  
```
  python -m main
```
- To run any other files individually (if desired for any reason) run the relevant line below:
```
  python -m dtree.evaluation
  python -m dtree.pruning
  python -m dtree.decisiontree
  python -m dtree.tree_utils
  python -m dtree.split_criteria
  python -m dtree.data_utils
```

# Code Structure

The code is structured as a package as follows:
```
decision-trees-project/
│
├── main.py                         # Entry point – runs all evaluations.
│
├── dtree/                          # Package containing all core logic.
│   ├── __init__.py                 
│   │
│   ├── evaluation.py               # Cross-validation & metric computation for Task 3 & 4.
│   ├── pruning.py                  # Pruner class for post-pruning trees using validation.
│   ├── decisiontree.py             # Node + DecisionTree classes to build & visualise decision trees.
│   ├── tree_utils.py               # Helper functions for prediction, tree depth, counting, etc.
│   ├── split_criteria.py           # Entropy, info gain & best split functions for decision tree building.
│   └── data_utils.py               # Dataset loading and splitting utilities
│
└── wifi_db/                        # Folder containing datasets
    ├── clean_dataset.txt
    └── noisy_dataset.txt
```

# Using a Test Dataset

- Running the code will automatically:
    1. Train a decision tree on the specified dataset.
    2. Visualize the resulting tree structure and save the image.
    3. Print the accuracy of the trained tree on the training data (for correctness verification).
    4. Execute the evaluation pipeline that reproduces the results for Step 3 and Step 4 of the coursework,
       including cross-validation and post-pruning evaluation.