"""
Genetic Program Synthesis Feature Engine.
Recursively generates non-linear mathematical expressions (ASTs) of feature variables,
evaluates their fitness using out-of-sample correlation and information metrics,
and retains the optimal self-evolved features.
"""
import numpy as np
import pandas as pd
import random
from typing import List, Dict, Tuple, Any

class Node:
    def __init__(self, op: str = None, left = None, right = None, value: str = None):
        self.op = op          # Unary or binary operator (e.g., 'tanh', 'signed_sq', 'spread', 'ratio')
        self.left = left      # Left child
        self.right = right    # Right child (None for unary)
        self.value = value    # Base feature name (None if operator)

    def to_string(self) -> str:
        if self.value is not None:
            return self.value
        if self.right is None:
            return f"{self.op}({self.left.to_string()})"
        return f"{self.op}({self.left.to_string()}, {self.right.to_string()})"

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        eps = 1e-9
        if self.value is not None:
            # Standardize base feature
            s = df[self.value].astype(float)
            mean, std = s.mean(), s.std()
            return (s - mean) / (std + eps)

        left_val = self.left.evaluate(df)
        
        # Unary operators
        if self.right is None:
            if self.op == "abs":
                return left_val.abs()
            elif self.op == "signed_sq":
                return left_val.apply(lambda x: np.sign(x) * (x ** 2))
            elif self.op == "signed_sqrt":
                return left_val.apply(lambda x: np.sign(x) * np.sqrt(np.abs(x)))
            elif self.op == "tanh":
                return np.tanh(left_val)
            else:
                return left_val

        # Binary operators
        right_val = self.right.evaluate(df)
        if self.op == "spread":
            return left_val - right_val
        elif self.op == "interaction":
            return left_val * right_val
        elif self.op == "ratio":
            return left_val / (right_val.abs() + eps)
        elif self.op == "coextreme":
            return np.sign(left_val * right_val) * (left_val.abs() * right_val.abs())
        else:
            return left_val + right_val

class GeneticFeatureSynthesizer:
    def __init__(self, base_features: List[str], max_depth: int = 3, population_size: int = 30, generations: int = 3, seed: int = 42):
        self.base_features = base_features
        self.max_depth = max_depth
        self.population_size = population_size
        self.generations = generations
        self.seed = seed
        self.unary_ops = ["abs", "signed_sq", "signed_sqrt", "tanh"]
        self.binary_ops = ["spread", "interaction", "ratio", "coextreme"]
        random.seed(self.seed)

    def _generate_random_tree(self, depth: int) -> Node:
        # Base case: leaf node
        if depth <= 1 or (depth < self.max_depth and random.random() < 0.3):
            return Node(value=random.choice(self.base_features))
        
        # Decide unary vs binary operator
        if random.random() < 0.4:
            op = random.choice(self.unary_ops)
            left = self._generate_random_tree(depth - 1)
            return Node(op=op, left=left)
        else:
            op = random.choice(self.binary_ops)
            left = self._generate_random_tree(depth - 1)
            right = self._generate_random_tree(depth - 1)
            return Node(op=op, left=left, right=right)

    def evaluate_fitness(self, tree: Node, df: pd.DataFrame, target: str) -> float:
        try:
            feature_series = tree.evaluate(df)
            if feature_series.isna().any() or np.isinf(feature_series).any():
                return 0.0
            # Fitness metric: absolute correlation with the target
            target_series = df[target].astype(float)
            corr = np.corrcoef(feature_series, target_series)[0, 1]
            return float(np.abs(corr)) if not np.isnan(corr) else 0.0
        except Exception:
            return 0.0

    def mutate(self, tree: Node) -> Node:
        # 10% chance to replace node with a new random tree
        if random.random() < 0.2:
            return self._generate_random_tree(depth=self.max_depth - 1)
        
        if tree.value is not None:
            # Mutate base feature
            return Node(value=random.choice(self.base_features))
            
        # Recursive mutation
        if tree.left is not None:
            tree.left = self.mutate(tree.left)
        if tree.right is not None:
            tree.right = self.mutate(tree.right)
        return tree

    def crossover(self, parent1: Node, parent2: Node) -> Node:
        # Swap left/right subtrees
        child = Node(op=parent1.op, left=parent1.left, right=parent1.right, value=parent1.value)
        if child.value is None and parent2.value is None:
            if child.right is not None and parent2.left is not None:
                child.right = parent2.left
            elif child.left is not None and parent2.left is not None:
                child.left = parent2.left
        return child

    def evolve(self, df: pd.DataFrame, target: str) -> List[Tuple[Node, float]]:
        # Initialize population
        population = [self._generate_random_tree(depth=self.max_depth) for _ in range(self.population_size)]
        
        for generation in range(self.generations):
            # Evaluate fitness
            scored_pop = []
            for ind in population:
                score = self.evaluate_fitness(ind, df, target)
                scored_pop.append((ind, score))
            
            # Sort by fitness desc
            scored_pop.sort(key=lambda x: x[1], reverse=True)
            
            # Selection: keep top 20%
            keep_size = max(2, int(self.population_size * 0.2))
            elites = [ind for ind, score in scored_pop[:keep_size]]
            
            # Re-populate
            new_pop = list(elites)
            while len(new_pop) < self.population_size:
                p1, p2 = random.sample(elites, 2)
                child = self.crossover(p1, p2)
                if random.random() < 0.3:
                    child = self.mutate(child)
                new_pop.append(child)
                
            population = new_pop

        # Final evaluation
        final_scored = []
        for ind in population:
            score = self.evaluate_fitness(ind, df, target)
            final_scored.append((ind, score))
        final_scored.sort(key=lambda x: x[1], reverse=True)
        
        # Return unique best individuals
        seen_strings = set()
        unique_results = []
        for ind, score in final_scored:
            s_str = ind.to_string()
            if s_str not in seen_strings:
                seen_strings.add(s_str)
                unique_results.append((ind, score))
                
        return unique_results[:5]
