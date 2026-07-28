# A Linkage-Learning Mutation Operator for University Timetabling with Genetic Algorithms

## Abstract
This document describes the mutation strategy implemented in this project for the university timetabling problem. The core contribution is a linkage-learning mutation operator (`MutationLL`) that uses online pairwise epistasis probing to estimate dependencies between class blocks, then exploits this signal during search. The method is implemented in [model/pymoo_custom.py](model/pymoo_custom.py) and coordinated with a linkage graph module in [model/linkage_learning.py](model/linkage_learning.py). The resulting optimizer combines:

1. Block-encoded timetables.
2. Fitness-guided local probing around one or two class blocks.
3. Online linkage graph updates from measured interaction strength.
4. Community extraction from the learned graph for downstream recombination support.

The implementation is used for both lecture and lab scheduling in [main.py](main.py), with separate graphs and fitness namespaces.

## 1. Problem Setting and Encoding

### 1.1 Search Space
A timetable chromosome is a concatenation of fixed-size class blocks. The block size is defined by `CLASS_BLOCK_SIZE = 18` in [config.py](config.py). For each class block:

1. Gene 0: teaching day.
2. Gene 1: start session.
3. Genes 2..17: 16 binary week bits.

Therefore, if there are $C$ classes, the decision vector length is:

$$
 n_{var} = 18C
$$

This is configured in `TimetableProblem` in [model/pymoo_custom.py](model/pymoo_custom.py).

### 1.2 Objective (Single Objective)
The optimization minimizes a scalar fitness built from hard, population-level, and soft penalties. The fitness pipeline is implemented by:

1. `decode_solution(...)` in [model/decoder.py](model/decoder.py).
2. `evaluate_fitness_generic(...)` in [model/scheduler.py](model/scheduler.py).

In practice, lower fitness is better, and zero is an ideal target (used by `EarlyStoppingCallback` in [model/pymoo_custom.py](model/pymoo_custom.py)).

## 2. Baseline Mutation (Reference)
The baseline `TimetableMutation` (same file) mutates one random class block and one random component among:

1. Day replacement.
2. Session replacement.
3. A random week bit flip.

This is a simple unbiased local perturbation without explicit interaction modeling.

## 2.1 Conflict-based Mutation Baseline (Added)
To support the comparison protocol in the paper, this project now includes a dedicated domain-informed baseline, `ConflictBasedMutation`, implemented in [model/pymoo_custom.py](model/pymoo_custom.py).

For each individual:

1. Decode the chromosome into class-level individuals.
2. Evaluate constraints with `count_violations(..., verbose=False)` to populate per-class violation traces.
3. Build a candidate set of conflicting class blocks (classes with non-empty violation records).
4. Select a target block from this set with probability proportional to its violation count (severity-weighted sampling).
5. Apply the same block perturbation primitive used by other mutations (`day`, `session`, or one week-bit flip).
6. If no conflict is detected, fall back to uniform random block selection.

This baseline isolates the impact of conflict-aware targeting without introducing linkage estimation or pairwise epistasis updates.

## 3. Proposed Mutation: `MutationLL`

### 3.1 High-level Idea
The proposed operator extends random block mutation by explicitly probing interactions between two class blocks $(i, j)$. Instead of applying one random edit and keeping it blindly, it evaluates a mini set of neighboring solutions and keeps the best. At the same time, it estimates interaction strength and updates a global linkage graph.

### 3.2 Operator Configuration
`MutationLL` is defined in [model/pymoo_custom.py](model/pymoo_custom.py) with key hyperparameters:

1. `eps = 1e-6`: minimum interaction threshold.
2. `p_ll = 1.0` (default): probability of using linkage-learning mutation for each individual.

If a random draw is above `p_ll`, it falls back to `_standard_mutation(...)`.

### 3.3 Perturbation Primitive
A helper `_perturb_block(x, block_idx)` creates a neighbor by modifying one selected block with one random move type:

1. `day`: replace with another valid day.
2. `session`: replace with another valid session.
3. `week`: flip one of the 16 week bits.

This keeps the move local and block-structured.

### 3.4 Four-point Probe per Individual
For an individual $x$ with fitness $f(x)$:

1. Randomly choose two distinct block indices $i$ and $j$.
2. Build:
   1. $x_i$: perturb block $i$.
   2. $x_j$: perturb block $j$.
   3. $x_{ij}$: combine both edits (take block $j$ from $x_j$ and the rest from $x_i$).
3. Evaluate $f(x_i), f(x_j), f(x_{ij})$.
4. Select the best among $
\{x, x_i, x_j, x_{ij}\}$ by minimum fitness.

This means every linkage-learning mutation performs guided local search, not just random gene flipping.

### 3.5 Epistasis Estimate Used in Code
The interaction score used for graph update is:

$$
\Delta f_{ij} = \left| f(x_{ij}) - f(x_j) - f(x_i) + f(x) \right|
$$

In additive landscapes, this term is close to zero. Larger values indicate stronger non-additive dependency between blocks $i$ and $j$.

If $\Delta f_{ij} > \epsilon$, the graph is updated:

1. `weights[i, j] += \Delta f_{ij}` and symmetric entry.
2. `support[i, j] += 1` and symmetric entry.

This is implemented by `graph.update_from_probe(i, j, df)` in [model/linkage_learning.py](model/linkage_learning.py).

### 3.6 End-of-generation Community Refresh
After mutating all individuals, `MutationLL._do(...)` calls:

`update_community_cache(graph_key, min_weight=0.0, min_support=2)`

This computes graph communities from strong/supported edges and stores them in cache for reuse by linkage-guided operators. The graph-to-community logic lives in `LinkageGraph.community_blocks(...)` in [model/linkage_learning.py](model/linkage_learning.py).

## 4. Why This Mutation is Different
Compared with classic single-point mutation, the implemented operator has four important properties:

1. Selection inside mutation: mutation returns the best of four candidates, so expected mutation damage is reduced.
2. Online structure learning: each mutation step contributes evidence about class-block interactions.
3. Landscape-aware exploration: block pairs with stronger epistasis receive higher accumulated weight.
4. Operator interoperability: learned communities can support linkage-guided crossover (`LinkageGuidedCrossover`) in the same module.

## 5. Integration in the Full GA Pipeline
In [main.py](main.py), the pipeline is configured as follows:

1. Separate runs for lectures and labs.
2. A dedicated `LinkageGraph` per domain (`lec`, `lab`).
3. Shared fitness cache (`SharedFitnessCache`) to reduce repeated evaluation costs.
4. `MutationLL` used as mutation operator in both runs.
5. `DecupleCrossover` used for recombination, and graph statistics exported to HTML/CSV.

The code also exposes an easy baseline swap in [main.py](main.py):

1. `MutationLL` for the proposed method.
2. `TimetableMutation` for random single-block mutation.
3. `ConflictBasedMutation` for conflict-aware single-block mutation.

Current run settings in code:

1. Population size: 30 for lecture and lab.
2. Generations: 50 (lecture), 200 (lab).
3. `eliminate_duplicates=False`.
4. Early stop when best fitness reaches 0.

## 6. Computational Cost and Practical Notes

### 6.1 Per-mutation Evaluation Cost
A standard mutation typically evaluates one offspring externally in GA selection. Here, a linkage-learning mutation internally evaluates 3 additional probes ($x_i, x_j, x_{ij}$), plus the original if not already cached. This improves decision quality but increases fitness-query demand.

### 6.2 Mitigation via Shared Cache
The implementation includes `SharedFitnessCache` in [model/pymoo_custom.py](model/pymoo_custom.py), keyed by solution bytes plus namespace (`lec` or `lab`). This is essential because local probes often revisit similar neighbors.

### 6.3 Stability Controls
The code uses:

1. `eps` threshold to ignore numerical noise in interaction estimates.
2. `min_support=2` for communities to avoid overreacting to one-off probes.

## 7. Reproducible Method Description (Paper-ready)
A concise method statement for your paper:

"We encode each class as an 18-gene block (day, session, 16-week pattern) and introduce a linkage-learning mutation operator. For each mutated individual, the operator samples two class blocks and constructs three perturbed variants ($x_i, x_j, x_{ij}$). It then computes the pairwise epistasis magnitude $|f(x_{ij}) - f(x_j) - f(x_i) + f(x)|$, uses this value to update an online linkage graph, and returns the best candidate among $\{x, x_i, x_j, x_{ij}\}$. Communities extracted from the linkage graph provide structural information for compatible crossover operators."

## 8. Experimental Setup (Paper Version)
The paper setup can be reported as follows (matching your target description):

1. Dataset: CSE@HCMUT dataset.
2. Shared GA framework for all mutation variants: tournament selection, elitism, and uniform crossover with crossover rate $p_c = 0.8$.
3. Population size: $|P| = 60$.
4. Proposed operator parameters: $p_{LL} = 0.75$, $\varepsilon = 10^{-6}$.
5. Community extraction threshold for linkage: minimum support $\tau = 2$.
6. Runtime environment: MacBook M1 Pro (16GB RAM), Python 3.11.

Compared mutation variants in the same GA:

1. Random Mutation: single-block perturbation without linkage, equivalent to the fallback branch of `MutationLL` ($p_{LL} = 0$).
2. Conflict Mutation: conflict-aware single-block perturbation (`ConflictBasedMutation`) that prioritizes currently violated classes.
3. MutationLL: proposed linkage-learning mutation with online pairwise epistasis estimation.

Recommended reported metrics:

1. Best fitness over generations.
2. Time to first feasible solution (or to target fitness).
3. Final hard/soft constraint violations.
4. Number of fitness calls and cache hit rate.
5. Linkage graph statistics: active edges, max support, top-k edge weights.

## 9. Current Implementation Scope and Limitations

1. Pairwise-only interaction model: higher-order ($k > 2$) dependencies are not explicitly modeled.
2. Uniform random pair sampling: no adaptive prioritization of uncertain/high-value pairs yet.
3. Community update frequency: currently once per mutation call (effectively per generation); alternative schedules could be explored.
4. The current default script still uses `DecupleCrossover`; for strict paper parity with the stated setup, switch to uniform crossover in experiment scripts.

## 10. Conclusion
The implemented `MutationLL` turns mutation from a purely stochastic perturbation into a local-search plus online-structure-learning mechanism. This is particularly suitable for timetable optimization, where course assignments exhibit strong interactions due to hard and soft constraints. The codebase already contains the essential ingredients for a complete linkage-learning GA study: epistasis-aware mutation, graph accumulation, community extraction, crossover hooks, caching, and visualization outputs.
