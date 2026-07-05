# MERA-KMPA Swarm & Causal Discovery Framework

A unified, self-contained mathematical framework for quantum-cognitive swarm consensus, causal discovery, and non-linear genetic feature synthesis. Designed for local 7.0B Quantized LLMs, Antigravity Swarms, and autonomous agent loops.

---

## 🌌 1. Core Mathematical Foundations

### A. MERA (Multiscale Entanglement Renormalization Ansatz)
The framework maps multi-dimensional belief vectors (e.g. 6D real attributes of portfolio metrics) into complex Hilbert spaces. It performs **Variational MERA Disentangling Contractions** layer-by-layer to minimize entanglement entropy:
$$S(p) = -p \log_2(p) - (1-p) \log_2(1-p)$$
This allows the bulk state to be projected down to a unified consensus vector without losing topological correlation.

### B. KMPA (Kähler Manifold Phase Alignment)
Resolves phase alignments on the complex projective space $\mathbb{CP}^n$ using the **Fubini-Study Geodesic Distance**:
$$d(\psi, \phi) = \arccos\left(\frac{|\langle\psi, \phi\rangle|}{\|\psi\|\|\phi\|}\right)$$
It flows tangent vectors iteratively toward the barycenter to establish a phase-aligned consensus state.

### C. CYCF (Calabi-Yau Cohomology Flow)
Deforms the Kähler metric by solving the complex **Monge-Ampère Equation**:
$$\det\left(g_{i\bar{j}} + \partial_i \bar{\partial}_j \phi\right) = e^F \det(g_{i\bar{j}})$$
It numeric-gradient-deforms the boundary states to match volume distributions of target weights, guaranteeing stable projective spaces.

### D. HPIV (Hamiltonian Path-Integral Verification)
Evaluates classical Lagrangian Action $S$ along candidate trajectories to estimate safety partition functions:
$$S = \int (T - V) \, dt$$
- **Kinetic Energy ($T$)**: Expected returns power.
- **Potential Energy ($V$)**: Risk factors (e.g. volatility, drawdown).
The safety ratio is calculated via the path-integral partition function:
$$P(\text{safe}) = \frac{e^{-S_{\text{nominal}} / \hbar}}{\sum e^{-S_i / \hbar}}$$

### E. Wasserstein DRO (Distributionally Robust Optimization)
Certifies out-of-distribution (OOD) robustness by evaluating returns under worst-case probability perturbations within a Wasserstein ball of radius $\epsilon$:
$$\min_{P: W(P, P_0) \le \epsilon} \mathbb{E}_P[f(X)]$$

---

## 🔍 2. Causal Discovery & Rule Mining

### A. Agentic Genetic Feature Synthesizer (AGFS)
Recursively evolves mathematical Abstract Syntax Trees (ASTs) composed of unary (`abs`, `signed_sq`, `signed_sqrt`, `tanh`) and binary (`spread`, `interaction`, `ratio`, `coextreme`) operators. Best features are selected based on out-of-sample correlation and information metrics.

### B. Apriori Boolean Miner
Extracts frequent conjunctions of binary indicators by utilizing the Apriori pruning property (all subsets of a frequent itemset must also be frequent) to prevent combinatorial explosion.

### C. Greedy Rule Stacking (GRS)
Sequentially adds logical `AND` constraints to form optimal rules that maximize target metric lift:
$$\text{Lift} = \text{Mean}(\text{Target} \mid \text{Rule}) - \text{Baseline Mean}$$

---

## 🛠️ 3. Installation & Usage

### Setup
```bash
# Clone the repository
git clone https://github.com/SVG-campus/mera-kmpa-swarm-framework.git
cd mera-kmpa-swarm-framework

# Install dependencies (only standard numeric stack required)
pip install numpy pandas
```

### Running Unit Tests
Confirm the math passes all assertions:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 🚀 4. Integration Recipes

### Swarm Consensus Resolution
```python
from quantum_swarm.quantum_swarm_consensus import QuantumSwarmConsensusEngine
import numpy as np

engine = QuantumSwarmConsensusEngine(target_safety_ratio=0.80)

# 6D belief vectors: [LTV/CAC, breakeven, Sortino, mean, std, cvar]
beliefs = np.array([
    [4.2, 5.0, 2.8, 1.2, 0.4, 0.1],
    [3.8, 4.0, 1.9, 0.8, 0.2, 0.05]
])
returns = np.array([1200.0, 850.0])

best_idx, confidence = engine.holographic_consensus(beliefs, returns)
print(f"Winner Index: {best_idx} | Overlap Confidence: {confidence:.4f}")
```

### Genetic Program Synthesis
```python
from causal_discovery.genetic_synthesizer import GeneticFeatureSynthesizer
import pandas as pd

df = pd.read_csv("market_indicators.csv")
synthesizer = GeneticFeatureSynthesizer(
    base_features=["VIX", "SENTIMENT", "VOLUME"],
    max_depth=2,
    population_size=20,
    generations=3
)
best_features = synthesizer.evolve(df, target="HIGH_CONVERSIONS")
for tree, corr in best_features:
    print(f"Evolved Feature: {tree.to_string()} | Correlation: {corr:.4f}")
```
