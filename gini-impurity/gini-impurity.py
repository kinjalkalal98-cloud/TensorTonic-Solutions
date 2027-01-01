import numpy as np

def gini(labels):
    if len(labels) == 0:                  # empty child has impurity 0
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()             # class proportions
    return 1 - np.sum(p ** 2)             # Gini formula

def gini_impurity(y_left: list, y_right: list) -> float:
    n_left, n_right = len(y_left), len(y_right)
    n = n_left + n_right
    if n == 0:                            # both children empty
        return 0.0
    result = n_left / n * gini(y_left) + n_right / n * gini(y_right)
    return float(result)