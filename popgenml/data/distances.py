import numpy as np
import ot

def extract_tree_distribution(tree, normalize=True):
    """
    Extracts clades (patterns) and branch lengths (weights) from a tskit.Tree.
    
    Args:
        tree: A tskit.Tree object.
        normalize: If True, normalizes branch lengths to sum to 1.0, 
                   representing the probability distribution of site patterns.
    """
    patterns = []
    weights = []
    
    for u in tree.nodes():
        parent = tree.parent(u)
        
        if parent != -1:  
            branch_length = tree.time(parent) - tree.time(u)
            
            if branch_length > 0:
                clade = frozenset(tree.samples(u))
                
                patterns.append(clade)
                weights.append(branch_length)
                
    weights = np.array(weights)
    
    if normalize and np.sum(weights) > 0:
        weights = weights / np.sum(weights)
        
    return patterns, weights


def cost_hamming(s1, s2):
    """
    Symmetric Difference: Size of clades not shared.

    Args:
        s1 (set or frozenset): First clade (set of sample leaf IDs).
        s2 (set or frozenset): Second clade (set of sample leaf IDs).

    Returns:
        int: Number of elements in the symmetric difference of s1 and s2.
    """
    return len(s1.symmetric_difference(s2))

def cost_iou(s1, s2):
    """
    Jaccard Distance: 1.0 - (Intersection over Union).

    Args:
        s1 (set or frozenset): First clade (set of sample leaf IDs).
        s2 (set or frozenset): Second clade (set of sample leaf IDs).

    Returns:
        float: Jaccard distance between s1 and s2.
    """
    intersection = len(s1.intersection(s2))
    union = len(s1.union(s2))
    return 1.0 - (intersection / union)

def emd_dist(p1, w1, p2, w2, metric_func):
    """
    Computes Earth Mover's Distance using the provided ground metric.

    Args:
        p1 (Sequence[frozenset]): Clade patterns from the first distribution.
        w1 (np.ndarray): Normalized weights corresponding to p1.
        p2 (Sequence[frozenset]): Clade patterns from the second distribution.
        w2 (np.ndarray): Normalized weights corresponding to p2.
        metric_func (Callable): Pairwise ground distance function taking (s1, s2).

    Returns:
        float: Earth Mover's Distance between (p1, w1) and (p2, w2).
    """
    C = np.zeros((len(p1), len(p2)))
    for i, s1 in enumerate(p1):
        for j, s2 in enumerate(p2):
            C[i, j] = metric_func(s1, s2)
    return ot.emd2(w1, w2, C)

def kl_dist(p1, w1, p2, w2, epsilon=1e-9, symmetric=True):
    """
    Computes the (Symmetric) KL divergence between two site pattern distributions.

    Args:
        p1 (Sequence[frozenset]): Clade patterns from the first distribution.
        w1 (np.ndarray): Weights corresponding to p1.
        p2 (Sequence[frozenset]): Clade patterns from the second distribution.
        w2 (np.ndarray): Weights corresponding to p2.
        epsilon (float, optional): Additive smoothing constant to avoid log(0). Default is 1e-9.
        symmetric (bool, optional): If True, returns the average of KL(P||Q) and KL(Q||P); otherwise KL(P||Q). Default is True.

    Returns:
        float: (Symmetric) Kullback-Leibler divergence.
    """
    all_patterns = set(p1).union(set(p2))
    dict1 = dict(zip(p1, w1))
    dict2 = dict(zip(p2, w2))
    
    P = np.array([dict1.get(pat, 0.0) for pat in all_patterns])
    Q = np.array([dict2.get(pat, 0.0) for pat in all_patterns])
    
    P = P + epsilon
    Q = Q + epsilon
    
    P /= np.sum(P)
    Q /= np.sum(Q)
    
    kl_pq = np.sum(P * np.log(P / Q))
    
    if not symmetric:
        return kl_pq
        
    kl_qp = np.sum(Q * np.log(Q / P))
    return (kl_pq + kl_qp) / 2.0


def tree_emd(tree1, tree2, metric="hamming"):
    """
    Computes Earth Mover's Distance between two tskit trees.

    Args:
        tree1 (tskit.Tree): First genealogical tree.
        tree2 (tskit.Tree): Second genealogical tree.
        metric (str or Callable, optional): Ground metric between clades; 'iou', 'hamming', or a custom callable. Default is 'hamming'.

    Returns:
        float: Earth Mover's Distance between the normalized clade distributions of tree1 and tree2.
    """
    p1, w1 = extract_tree_distribution(tree1, normalize=True)
    p2, w2 = extract_tree_distribution(tree2, normalize=True)
    
    if metric == "iou":
        metric_func = cost_iou
    elif metric == "hamming":
        metric_func = cost_hamming
    else:
        metric_func = metric
        
    return emd_dist(p1, w1, p2, w2, metric_func)

def tree_kl(tree1, tree2, epsilon=1e-9, symmetric=True):
    """
    Computes Symmetric KL Divergence of site pattern distributions 
    between two tskit trees.

    Args:
        tree1 (tskit.Tree): First genealogical tree.
        tree2 (tskit.Tree): Second genealogical tree.
        epsilon (float, optional): Additive smoothing constant to avoid log(0). Default is 1e-9.
        symmetric (bool, optional): If True, computes the symmetric KL divergence. Default is True.

    Returns:
        float: (Symmetric) KL divergence between the clade distributions of tree1 and tree2.
    """
    p1, w1 = extract_tree_distribution(tree1, normalize=True)
    p2, w2 = extract_tree_distribution(tree2, normalize=True)
    
    return kl_dist(p1, w1, p2, w2, epsilon, symmetric)