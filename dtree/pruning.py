import numpy as np
import copy
from dtree.tree_utils import predict, majority_label, is_leaf


def compute_validation_error(tree, X_val, y_val):
    """
    Returns the number of misclassified validation samples for the given tree.
    """
    y_pred = predict(tree, X_val)
    return int(np.sum(y_pred != y_val))


class Pruner:
    """ Post-pruning using validation error on a hold-out validation set.

        Rules:
        - Only prune nodes whose two children are leaves.
        - Replace a candidate node with the majority-class leaf of TRAIN samples reaching that node.
        - Keep the change if validation error does not increase (<= current error).
        - Repeat passes until no change occurs.

        Note:
            The train/validation split should be provided by the caller.
    """
    def __init__(self, tree, X_train, y_train, X_val, y_val):
        
        # store the original tree we built
        self.original_tree = tree    
        # working copy of the tree       
        self.tree = copy.deepcopy(tree)     

        # Used to choose the label of a propose pruned leaf
        self.X_train = X_train              
        self.y_train = y_train
        
        # Used to decide whether a prune is kept (based on val error)
        self.X_val = X_val                  
        self.y_val = y_val


    def prune_until_converged(self):
        """ Run pruning passes until no further changes and return the pruned tree. """
        changed = True
        while changed:
            changed = self.prune_one_pass()

        pruned = self.tree
        return pruned


    def prune_one_pass(self):
        """ Perform one pruning pass over all candidate parents of two-leaf children.

            Returns:
                bool: True if any pruning occurred in this pass, else False.
        """
        pruning_occurred = False
        
        # 1.) compute the current validation error of the working tree
        base_err = compute_validation_error(self.tree, self.X_val, self.y_val)
        
        # 2.) find nodes with left and right children as leaves, store as pruning candidates
        candidates = self.find_pruning_candidates(self.tree)

        # 3.) Iterate through each candidate
        for candidate in candidates:
            # 3a.) Determine the replacement leaf "label" by majority on TRAIN samples reaching that node
            y_reach = self.labels_reaching_path(self.X_train, self.y_train, candidate)
            new_leaf = majority_label(y_reach) if len(y_reach) > 0 else majority_label(self.y_train)

            # 3b.) Initialise pruned_tree as a copy of original tree
            pruned_tree = copy.deepcopy(self.tree)
            # 3c.) Replace candidate node by proposed new leaf
            pruned_tree = self.replace_candidate_node_by_new_leaf(pruned_tree, candidate, int(new_leaf))
            # 3d.) compute val error of the pruned tree
            trial_err = compute_validation_error(pruned_tree, self.X_val, self.y_val)


            # 4.) Prune if val error of pruned tree is <= val error of non-pruned tree
            if trial_err <= base_err:
                self.tree = pruned_tree
                base_err = trial_err
                pruning_occurred = True

        return pruning_occurred


    def labels_reaching_path(self, X, y, path):
        """
        Get the TRAIN labels that would arrive at the node defined by "path".

        Intuition:
        We “send” all training samples through the current tree but only
        along the given path (e.g., ['L','R']). At each step we filter rows
        by the nodes split rule. The survivors are the samples that reach
        that node, we return their labels.

        Args:
            X (ndarray, shape (N, K)): Training features.
            y (ndarray, shape (N,)):  Training labels (ints).
            path (list[str]):         Sequence of 'L'/'R' from root to the node.

        Returns:
            ndarray: The labels y[mask] of samples that reach the node.
                    May be empty if no samples reach it.
        """
        # 0.) If no labels, return empty
        if len(y) == 0:
            return y
        
        # 1.) Initialise True bool array
        mask = np.ones(len(y), dtype=bool)
        
        # 2.) call the full tree structure
        node = self.tree
        
        # 3.) Iterate through every step in the path of focus
        for step in path:
            # Iif at leaf node, we exit
            if is_leaf(node):
                break
            
            # if not leaf node, store attribute and value of node split rule
            attr = node["attribute"]; thr = node["value"]
            
            # retain X subset that satisfies L split
            if step == 'L':
                # we take X col corresponding to attr we split on. cond is bool array depending on whether thr satisfied.
                # e.g. X[:,0] is [2.0, 4.1, 5.9, 1.8, 6.0], for thr 5.0,then cond = [ True,  True, False,  True, False]
                cond = (X[:, attr] <= thr)
                
                # descend to left child
                node = node["left"]
                
            # retain X subset that satisfies R split
            else:
                cond = (X[:, attr] > thr)
                # descend to right child
                node = node["right"]
            mask = np.logical_and(mask, cond)
        return y[mask]

    def find_pruning_candidates(self, tree):
        """
        Find all pruning candidates using an iterative search.

        A pruning candidate is any internal node whose left and right children are both
        leaves. This function stars from the root of the tree and returns the path to every
        such node. A path is represented as a list of 'L'/'R' decisions from the root to
        the node (e.g., ['L','R','L']).

        Args:
            tree (dict | int): The root of the tree to scan. Internal nodes are dicts
                with keys {"attribute","value","left","right","depth"}; leaves are ints.

        Returns:
            list[list[str]]: A list of paths. Each path is a list of 'L'/'R' steps from
            the root to a node whose two children are leaves. Returns an empty list if
            there are no such nodes (including the case where the entire tree is a leaf).
        """
        # 0.) We initiate empty list of paths that we will build
        paths = []
        
        # 1.) Check tree structure, if it is a single leaf tree, it has no candidates
        if is_leaf(tree):
            return paths 

        # 2.) Initialise a list called "stack" which will hold tuples of nodes and path to that node
        stack = [(tree, [])] # tree is root node, [] is empty path as we are at root

        # 3.) While stack is not empty...
        while stack:
            # we take the node in stack and also its path from parent node. we use pop to remove it from stack
            node, path = stack.pop()  # DFS: LIFO

            # if node is leaf, leaf has no children
            if is_leaf(node):
                continue  
            
            # We take left and right children of current node
            L, R = node["left"], node["right"]

            # If BOTH children are leaves, this node is a candidate
            if is_leaf(L) and is_leaf(R):
                paths.append(path[:])  # store a copy of the current path
                # Do NOT push children; we stop at candidate parents
                continue

            # Otherwise, descend into any non-leaf child.
            # Push RIGHT first, then LEFT, so LEFT is visited first.
            if not is_leaf(R):
                stack.append((R, path + ['R']))
            if not is_leaf(L):
                stack.append((L, path + ['L']))

        return paths


    def replace_candidate_node_by_new_leaf(self, tree, path, new_node):
        """
        Return a new tree with the node at 'path' replaced by new_node.
        Handles root replacement by returning 'new_node' directly.
        
        Args:
        tree (dict | int): Root (or subtree root) to modify. Internal nodes are dicts;
                           leaves are ints.
        path (list[str]):  Sequence of 'L'/'R' steps from the root to the target node.
                           Example: ['L','R'] means: from root go Left, then Right.
        new_node (dict | int): The replacement node. In pruning this is typically an
                               int class label (a leaf).

        Returns:
            dict | int: The updated tree. If "path" is empty, returns "new_node" as the
                        new root.
        """
        # 0.) if the target is the root (empty path), the entire tree becomes "new_node".
        if len(path) == 0:
            return new_node  

        # 1.) Walk down the tree to the PARENT of the candidate node by following all but the last step in "path".        
        parent = tree
        for step in path[:-1]:
            parent = parent["left"] if step == 'L' else parent["right"]

        # 2.) we use last step to decide whether the canidate is parents left or right child
        if path[-1] == 'L':
            # replace by class label
            parent["left"] = new_node
        else:
            # replace by class label
            parent["right"] = new_node
        return tree


