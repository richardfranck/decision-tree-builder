import numpy as np
import matplotlib.pyplot as plt
from dtree.data_utils import load_dataset
from dtree.tree_utils import majority_label, is_leaf
from dtree.split_criteria import split_dataset, find_best_split


class Node:
    """ This class creates a node object in dictionary form. """
    def __init__(self, attribute, value, left, right, depth):
        """
        Args:
            attribute (int): it's the index of the feature in the dataset
            value (int or float): it's the value on which the node is split on to create left and right branches of the tree
            left (dict or int): to save the left split of the node (could be a leaf or a dictionary itself)
            right (dict or int): to save the right split of the node (could be a leaf or a dictionary itself)
            depth (dict or string): to get info about the depth of each node (1 for root node currently)
        """

        self.node = {
            "attribute": attribute,
            "value": value,
            "left": left,
            "right": right,
            "depth": depth
        }


class DecisionTree:
    """ Class to build decision tree using features and target values. """
    def __init__(self):
        """ Sets four variables that will be used to store tree dictionary structure 
            and geometric locations of nodes and edges which can be used to visualise the tree
        """
        # final variable to set tree data
        self.tree = None
        
        # using instance variables to update them with positions of nodes and edges for visualising decision tree
        self.node_list = []
        self.edge_list = []
        self.next_leaf_x = 0

    def build_decision_tree(self, X, y, depth=0):
        """ Constructs a decision tree trained on features X and label y.

        Args:
            X (ndarray): features or attributes in the dataset
            y (ndarray): target values
            depth (int, optional): depth of the decision tree, starts with 0 for the root node. Defaults to 0.

        Returns:
            dict: dictionary object representing a decision tree
        """
        # Base case for recursion, if all y values are same then return unique elements of y 
        if len(np.unique(y)) == 1:
            leaf = int(np.unique(y)[0])
            self.tree = leaf
            return leaf
        else:
            # Finding the best attribute and value to split on based on X and y
            best_split_attribute, best_split_value = find_best_split(X, y)

            # Robust fallback: if no valid split exists, return majority class leaf
            if best_split_attribute is None or best_split_value is None:
                return majority_label(y)

            # Splitting the data (X, y) into left and right datasets based on the based attribute and value to split on
            X_left, y_left, X_right, y_right = split_dataset(X, y, best_split_attribute, best_split_value)

            # Increasing the depth of the decision tree on every split
            depth += 1
            # Recursively assigning left_node and right_node values using the decision tree for left and right split data
            left_node = self.build_decision_tree(X_left, y_left, depth)
            right_node = self.build_decision_tree(X_right, y_right, depth)
            # Creating a node object when the decision tree finishes recursion on left and right nodes
            node = Node(best_split_attribute, best_split_value, left_node, right_node, depth).node
        
        # returning the decision tree dictionary
        self.tree = node
        return node


    def get_node_positions(self, node, y_level):
        """ Fetches and stores all the positions of nodes and edges required to construct
            decision tree

        Args:
            node (dict): Dictionary data for the node
            y_level (int): Parameter to reduce y-coordinate after each split

        Returns:
            float: It is the calculated x-coordinate for a given node, returned value is used to
            calculate the position of parent node
        """
        # base case of encountering a leaf node, appends a leaf specific message for chart
        if is_leaf(node):
            x = self.next_leaf_x
            self.node_list.append((self.next_leaf_x, y_level, f"leaf:{int(node)}"))
            self.next_leaf_x += 1
            return x
        
        else:
            # Recursively traverses through graph and assigns positions to nodes
            x_left = self.get_node_positions(node["left"], y_level - 1)
            x_right = self.get_node_positions(node["right"], y_level - 1)
            x_parent = (x_left + x_right) / 2.0

            # For dict nodes, appends a node specific message for chart
            self.node_list.append((x_parent, y_level, f"[X{node['attribute']} <= {node['value']}]"))
            self.edge_list.append(([x_parent, x_left], [y_level, y_level - 1]))
            self.edge_list.append(([x_parent, x_right], [y_level, y_level - 1]))
            return x_parent


    def visualise_tree(self, save_path="test.png"):
        """ Method to visualise the decision tree using matplotlib. """
        # reset state so repeated visualisations called cleanly
        self.node_list = []
        self.edge_list = []
        self.next_leaf_x = 0

        # Included safeguard in case no tree available
        if self.tree is None:
            raise ValueError("No tree to visualize. Train the tree first.")

        # Population value of Global Variables node_list and edge_list using a class method using the node and root position
        self.get_node_positions(self.tree, y_level=0)

        # creating plot canvas for the figure
        fig, ax = plt.subplots(1, 1, figsize=(30, 20))
        
        # Plotting the nodes using node_list
        for x_coordinate, y_coordinate, label in self.node_list:
            ax.text(
                x_coordinate, y_coordinate, # x, y coordinates of nodes
                str(label), # text to fill in text box
                color='black', # color of text
                ha='center', # horizontal alignment of text
                va='center', # vertical alignment of text
                fontsize=8, # Font size of text in boxes
                bbox=dict(boxstyle='round', 
                          fc='white', # Box fill is white
                          ec='black') # Box edge is black
            )
        # Plotting the nodes using edge_list
        for coordinate_tuple in self.edge_list:
            x_coordinates = coordinate_tuple[0]
            y_coordinates = coordinate_tuple[1]
            ax.plot(x_coordinates, y_coordinates)
        
        # To turn off axis as it is not needed
        ax.axis('off')
        
        # saves the figure
        plt.savefig(save_path)
        plt.close(fig)


if __name__ == "__main__":
    clean_filepath = "wifi_db/clean_dataset.txt" 
    X, y, classes = load_dataset(clean_filepath)
    dt = DecisionTree()
    trained_tree = dt.build_decision_tree(X, y)
    dt.visualise_tree(save_path="test_visualisation.png")
