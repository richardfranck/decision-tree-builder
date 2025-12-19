import numpy as np


def majority_label(y):
    """ Return the majority class label in y. """
    if len(y) == 0:
        return 0
    counts = np.bincount(y)
    return int(np.argmax(counts))


def is_leaf(node):
    """ Check if a node is a leaf. Leaves are stored as integers. """
    return isinstance(node, (int, np.integer))


def predict_one(tree, row):
    """ Predict the label for a single feature row. """
    # start at the root of the tree
    node = tree
    # if node is a leaf, we're done
    while not is_leaf(node):
        attr = node["attribute"]; thr = node["value"]
        node = node["left"] if row[attr] <= thr else node["right"]
    return int(node)


def predict(tree, X):
    """ Predict class labels for all rows in X. """
    return np.array([predict_one(tree, row) for row in X], dtype=int)


def count_nodes_and_leaves(node):
    """ Recursively count the number of internal nodes and leaves in a decision tree.

        The function traverses the nested dictionary structure of the tree to count:
        - Internal nodes: stored as dictionaries representing split points.
        - Leaves: stored as integers representing class labels.

        Args:
            node (dict(int)): Root or subtree node of the decision tree.

        Returns:
            tuple: (n_nodes, n_leaves)
                n_nodes (int): Number of internal nodes.
                n_leaves (int): Number of leaf nodes.
    """
    if is_leaf(node):
        return 0, 1
    ln, ll = count_nodes_and_leaves(node["left"])
    rn, rl = count_nodes_and_leaves(node["right"])
    return 1 + ln + rn, ll + rl


def max_depth_of_tree(node):
    """ Recursively compute the maximum depth of a decision tree.

        The function traverses the nested dictionary structure of the tree and 
        returns the maximum depth from the current node. A leaf node has a depth of 0.

        Args:
            node (dict(int)): Root or subtree node of the decision tree.

        Returns:
            int: Maximum depth of the tree starting from the given node.
    """
    if is_leaf(node):
        return 0
    return 1 + max(max_depth_of_tree(node["left"]), max_depth_of_tree(node["right"]))