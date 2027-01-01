import numpy as np

def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))

def information_gain(y: list, split_mask: list) -> float:
    y = np.array(y)
    mask = np.array(split_mask, dtype=bool)

    left = y[mask]
    right = y[~mask]

    if len(left) == 0 or len(right) == 0:
        return 0.0

    n = len(y)
    child = len(left) / n * entropy(left) + len(right) / n * entropy(right)
    return float(entropy(y) - child)