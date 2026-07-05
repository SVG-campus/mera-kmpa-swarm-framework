import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Set

def mine_itemsets(df: pd.DataFrame, min_support: float = 0.05, max_k: int = 3) -> Dict[int, List[Tuple[Tuple[str, ...], float]]]:
    """
    Mines boolean itemsets up to depth max_k using an Apriori-like pruning search.
    Expects df to contain binary columns (0.0 or 1.0).
    Returns a dictionary mapping size k to a list of (itemset, support) tuples.
    """
    # Ensure binary columns only
    cols = [col for col in df.columns if set(df[col].unique()).issubset({0, 1, 0.0, 1.0})]
    n_samples = len(df)
    
    if n_samples == 0 or not cols:
        return {}
        
    results = {}
    
    # 1-Itemsets (k=1)
    k1_candidates = [((col,), float(df[col].mean())) for col in cols]
    frequent_k1 = [item for item in k1_candidates if item[1] >= min_support]
    results[1] = frequent_k1
    
    # Track frequent itemsets for joint checks
    active_sets: Set[Tuple[str, ...]] = {item[0] for item in frequent_k1}
    
    for k in range(2, max_k + 1):
        # Sort prev_sets lexicographically to enable prefix join pruning
        prev_sets = sorted(list(active_sets))
        candidates = set()
        
        # Build candidate k-itemsets by joining frequent (k-1)-itemsets
        for i in range(len(prev_sets)):
            s1 = prev_sets[i]
            for j in range(i + 1, len(prev_sets)):
                s2 = prev_sets[j]
                # Join condition: first k-2 elements must be identical
                if s1[:-1] == s2[:-1]:
                    union_set = tuple(sorted(set(s1).union(s2)))
                    # Verify all subsets of size k-1 are frequent (Apriori pruning property)
                    subsets_ok = True
                    for item in union_set:
                        subset = tuple(x for x in union_set if x != item)
                        if subset not in active_sets:
                            subsets_ok = False
                            break
                    if subsets_ok:
                        candidates.add(union_set)
                else:
                    # Since list is sorted lexicographically, once s1[:-1] != s2[:-1],
                    # no subsequent itemset can match prefix s1[:-1]. We can break early.
                    break
                        
        # Evaluate support for candidate k-itemsets using fast numpy operations
        frequent_k = []
        df_values = df.values
        col_to_idx = {col: i for i, col in enumerate(df.columns)}
        
        for candidate in candidates:
            idxs = [col_to_idx[col] for col in candidate]
            support = float(np.all(df_values[:, idxs] == 1.0, axis=1).mean())
            if support >= min_support:
                frequent_k.append((candidate, support))
                
        if not frequent_k:
            break
            
        results[k] = frequent_k
        active_sets = {item[0] for item in frequent_k}
        
    return results
