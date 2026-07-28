import numpy as np
import config
from collections import OrderedDict

from pymoo.core.problem import Problem
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.sampling import Sampling
from pymoo.core.callback import Callback
from model.scheduler import evaluate_fitness_generic
from model.decoder import decode_solution
from model.linkage_learning import LinkageGraph, get_graph, update_community_cache, get_community_cache
from config import CLASS_BLOCK_SIZE, VALID_SESSIONS

class EarlyStoppingCallback(Callback):
    def __init__(self, target_fitness=0):
        super().__init__()
        self.best = float("inf")
        self.target_fitness = target_fitness

    def notify(self, algorithm):
        pop_f = algorithm.pop.get("F").flatten()
        best_f = float(np.min(pop_f))

        if best_f < self.best:
            self.best = best_f

        if best_f == self.target_fitness:
            algorithm.termination.force_termination = True

class TimetableProblem(Problem):
    def __init__(self, class_ids, is_lab=False, constraints_manager=None, lecture_pop=None, eval_fn=None):
        self._class_ids = class_ids
        self._is_lab = is_lab
        self.constraints_manager = constraints_manager
        self._lecture_pop = lecture_pop
        self._eval_fn = eval_fn
        n_var = len(class_ids) * CLASS_BLOCK_SIZE
        super().__init__(n_var=n_var, n_obj=1, xl=np.zeros(n_var, dtype=int), xu=np.full(n_var, 15, dtype=int))

    def _evaluate(self, X, out, *args, **kwargs):
        if self._eval_fn is not None:
            F = [self._eval_fn(sol) for sol in X]
        else:
            F = []
            for sol in X:
                inds = decode_solution(sol, self._class_ids, self._is_lab, config.lab_rooms if self._is_lab else None)
                f = evaluate_fitness_generic(inds, self.constraints_manager, self._is_lab, self._lecture_pop)
                F.append(f)
        out["F"] = np.array(F)


class SharedFitnessCache:
    def __init__(self, max_size: int = 50000):
        self.max_size = max_size
        self._store = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _make_key(self, namespace: str, sol: np.ndarray):
        key_bytes = np.ascontiguousarray(sol, dtype=np.int16).tobytes()
        return (namespace, key_bytes)

    def get(self, namespace: str, sol: np.ndarray):
        key = self._make_key(namespace, sol)
        value = self._store.get(key)
        if value is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def set(self, namespace: str, sol: np.ndarray, value: float):
        key = self._make_key(namespace, sol)
        self._store[key] = float(value)
        self._store.move_to_end(key)
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def stats(self):
        total = self.hits + self.misses
        hit_rate = (self.hits / total) if total > 0 else 0.0
        return {
            "size": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        }

class BlockUniformCrossover(Crossover):
    def __init__(self, class_count: int, prob: float = 0.9):
        super().__init__(n_parents=2, n_offsprings=1, prob=prob)
        self.class_count = class_count

    def _do(self, problem, X, **kwargs):
        n_matings, n_var = X.shape[1], X.shape[2]
        Y = np.empty((self.n_offsprings, n_matings, n_var), dtype=int)
        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
            child = p1.copy()
            for i in range(self.class_count):
                s = i * CLASS_BLOCK_SIZE
                if np.random.rand() < 0.5:
                    child[s : s + CLASS_BLOCK_SIZE] = p2[s : s + CLASS_BLOCK_SIZE]
            Y[0, k] = child
        return Y

class DecupleCrossover(Crossover):
    def __init__(self, class_count: int, valid_days, eval_fn):
        super().__init__(n_parents=2, n_offsprings=2)
        self.class_count = class_count
        self.valid_days = list(valid_days)
        self.eval_fn = eval_fn
 
    def _pair(self, a: np.ndarray, b: np.ndarray):
        child1, child2 = a.copy(), b.copy()
        for i in range(self.class_count):
            s = i * CLASS_BLOCK_SIZE
            if np.random.rand() < 0.5:
                child1[s : s + CLASS_BLOCK_SIZE] = b[s : s + CLASS_BLOCK_SIZE]
                child2[s : s + CLASS_BLOCK_SIZE] = a[s : s + CLASS_BLOCK_SIZE]
        return child1, child2
 
    def _perturb_block(self, x: np.ndarray, block_idx: int) -> np.ndarray:
        xp = x.copy()
        s = block_idx * CLASS_BLOCK_SIZE
        choice = np.random.choice(["day", "session", "week"])
 
        if choice == "day":
            current = xp[s]
            pool = [d for d in self.valid_days if d != current] or self.valid_days
            xp[s] = np.random.choice(pool)
        elif choice == "session":
            current = xp[s + 1]
            pool = [v for v in VALID_SESSIONS if v != current] or list(VALID_SESSIONS)
            xp[s + 1] = np.random.choice(pool)
        else:
            bit = np.random.randint(CLASS_BLOCK_SIZE - 2)
            xp[s + 2 + bit] ^= 1
 
        return xp
 
    def _dedupe_pool(self, pool):
        seen = set()
        unique_pool = []
        for cand in pool:
            key = cand.tobytes()
            if key not in seen:
                seen.add(key)
                unique_pool.append(cand)
        return unique_pool
 
    def _do(self, problem, X, **kwargs):
        n_matings, n_var = X.shape[1], X.shape[2]
        Y = np.empty((self.n_offsprings, n_matings, n_var), dtype=X.dtype)
 
        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
 
            ch1, ch2 = self._pair(p1, p2)
            pool = [ch1, ch2]
            for child in (ch1, ch2):
                a1, a2 = self._pair(child, p1)
                b1, b2 = self._pair(child, p2)
                pool.extend([a1, a2, b1, b2])
 
            unique_pool = self._dedupe_pool(pool)
 
            if len(unique_pool) >= 2:
                fitnesses = [self.eval_fn(c) for c in unique_pool]
                order = np.argsort(fitnesses)  
                Y[0, k] = unique_pool[order[0]]
                Y[1, k] = unique_pool[order[1]]
            else:
                base = unique_pool[0]
                Y[0, k] = base
                Y[1, k] = self._perturb_block(base, np.random.randint(self.class_count))
 
        return Y

class LinkageGuidedCrossover(Crossover):
    def __init__(self, class_count: int, graph_key: str, fallback_p: float = 0.5, min_weight: float = 0.0, min_support: int = 2):
        super().__init__(n_parents=2, n_offsprings=1)
        self.class_count = class_count
        self.graph_key = graph_key
        self.fallback_p = fallback_p
        self.min_weight = min_weight
        self.min_support = min_support

    def _get_community_map(self):
        blocks = get_community_cache(self.graph_key)
        if not blocks:
            return {i: i for i in range(self.class_count)}, self.class_count

        community_map = {}
        for comm_idx, block in enumerate(blocks):
            for node_idx in block:
                community_map[node_idx] = comm_idx
        return community_map, len(blocks)

    def _do(self, problem, X, **kwargs):
        n_matings, n_var = X.shape[1], X.shape[2]
        Y = np.empty((self.n_offsprings, n_matings, n_var), dtype=X.dtype)
        community_map, n_communities = self._get_community_map()
        community_swap = np.random.rand(n_matings, n_communities) < self.fallback_p

        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
            child  = p1.copy()

            for block_idx in range(self.class_count):
                comm_idx = community_map[block_idx]
                if community_swap[k, comm_idx]:
                    s = block_idx * CLASS_BLOCK_SIZE
                    child[s : s + CLASS_BLOCK_SIZE] = p2[s : s + CLASS_BLOCK_SIZE]

            Y[0, k] = child
        return Y

class TimetableMutation(Mutation):
    def __init__(self, class_count: int, valid_days, is_lab=False):
        super().__init__()
        self.class_count = class_count
        self.valid_days = valid_days
        self.is_lab = is_lab

    def _do(self, problem, X, **kwargs):
        for indiv in X:
            i = np.random.randint(self.class_count)
            block_start = i * CLASS_BLOCK_SIZE
            choice = np.random.choice(["day", "session", "week"])

            if choice == "day":
                indiv[block_start] = np.random.choice(self.valid_days)
            elif choice == "session":
                indiv[block_start + 1] = np.random.choice(VALID_SESSIONS)
            else:                              
                bit = np.random.randint(16)
                idx = block_start + 2 + bit
                indiv[idx] ^= 1
        return X
    
class MutationLL(Mutation):
    def __init__(self, class_count: int, valid_days, eval_fn, graph_key, eps: float = 1e-6, p_ll: float = 1.0):
        super().__init__()
        self.class_count = class_count
        self.valid_days = list(valid_days)
        self.eval_fn = eval_fn
        self.graph_key = graph_key
        self.eps = eps
        self.p_ll = p_ll

    def _perturb_block(self, x: np.ndarray, block_idx: int) -> np.ndarray:
        xp = x.copy()
        s = block_idx * CLASS_BLOCK_SIZE
        choice = np.random.choice(["day", "session", "week"])

        if choice == "day":
            current = xp[s]
            pool = [d for d in self.valid_days if d != current] or self.valid_days
            xp[s] = np.random.choice(pool)
        elif choice == "session":
            current = xp[s + 1]
            pool = [v for v in VALID_SESSIONS if v != current] or list(VALID_SESSIONS)
            xp[s + 1] = np.random.choice(pool)
        else:  
            bit = np.random.randint(CLASS_BLOCK_SIZE - 2)
            xp[s + 2 + bit] ^= 1

        return xp

    def _standard_mutation(self, x: np.ndarray) -> np.ndarray:
        xp = x.copy()
        i = np.random.randint(self.class_count)
        s = i * CLASS_BLOCK_SIZE
        choice = np.random.choice(["day", "session", "week"])
        if choice == "day":
            xp[s] = np.random.choice(self.valid_days)
        elif choice == "session":
            xp[s + 1] = np.random.choice(VALID_SESSIONS)
        else:
            bit = np.random.randint(CLASS_BLOCK_SIZE - 2)
            xp[s + 2 + bit] ^= 1
        return xp

    def _mutate_one_ll(self, x: np.ndarray, fx: float) -> np.ndarray:
        graph = get_graph(self.graph_key)
        i = np.random.randint(self.class_count)
        j = np.random.randint(self.class_count)
        while j == i:
            j = np.random.randint(self.class_count)

        x_i = self._perturb_block(x, i)         
        x_j = self._perturb_block(x, j)         
        x_ij = x_i.copy()                          
        s_j = j * CLASS_BLOCK_SIZE
        x_ij[s_j : s_j + CLASS_BLOCK_SIZE] = x_j[s_j : s_j + CLASS_BLOCK_SIZE]

        fx_i = self.eval_fn(x_i)
        fx_j = self.eval_fn(x_j)
        fx_ij = self.eval_fn(x_ij)

        df = abs(fx_ij - fx_j - fx_i + fx)
        if df > self.eps:
            graph.update_from_probe(i, j, df)

        best_x = min([(fx, x), (fx_i, x_i), (fx_j, x_j), (fx_ij, x_ij)], key=lambda t: t[0])[1]
        return best_x
    
    def _do(self, problem, X, **kwargs):
        for idx in range(len(X)):
            if np.random.rand() < self.p_ll:
                fx = self.eval_fn(X[idx])
                X[idx] = self._mutate_one_ll(X[idx], fx)
            else:
                X[idx] = self._standard_mutation(X[idx])
        update_community_cache(self.graph_key, min_weight=0.0, min_support=2)
        return X


class ConflictBasedMutation(Mutation):
    """
    Domain-informed mutation baseline.

    It biases block selection toward classes involved in current constraint
    violations. If no conflict can be inferred for an individual, it falls
    back to uniform random block selection.
    """

    def __init__(
        self,
        class_ids,
        valid_days,
        constraints_manager,
        is_lab=False,
        lecture_pop=None,
        conflict_bias: float = 1.0,
    ):
        super().__init__()
        self.class_ids = list(class_ids)
        self.class_count = len(self.class_ids)
        self.valid_days = list(valid_days)
        self.constraints_manager = constraints_manager
        self.is_lab = is_lab
        self.lecture_pop = lecture_pop
        self.conflict_bias = float(np.clip(conflict_bias, 0.0, 1.0))
        self._class_id_to_idx = {cid: i for i, cid in enumerate(self.class_ids)}

    def _decode(self, x: np.ndarray):
        room_list = config.lab_rooms if self.is_lab else None
        return decode_solution(x, self.class_ids, self.is_lab, room_list)

    def _get_conflicting_indices(self, x: np.ndarray):
        inds = self._decode(x)

        # Populate violation traces in decoded individuals.
        if self.is_lab:
            self.constraints_manager.count_violations(
                inds,
                lecture_population=self.lecture_pop,
                verbose=False,
            )
        else:
            self.constraints_manager.count_violations(inds, verbose=False)

        idxs = []
        weights = []
        for ind in inds:
            if not ind.violations:
                continue
            idx = self._class_id_to_idx.get(ind.name)
            if idx is None:
                continue

            # Weighted bias by number of reported violating links.
            severity = sum(v.get("count", 1) for v in ind.violations.values())
            idxs.append(idx)
            weights.append(max(1, int(severity)))

        if not idxs:
            return [], []

        return idxs, np.asarray(weights, dtype=float)

    def _mutate_block(self, x: np.ndarray, block_idx: int):
        xp = x.copy()
        s = block_idx * CLASS_BLOCK_SIZE
        choice = np.random.choice(["day", "session", "week"])

        if choice == "day":
            current = xp[s]
            pool = [d for d in self.valid_days if d != current] or self.valid_days
            xp[s] = np.random.choice(pool)
        elif choice == "session":
            current = xp[s + 1]
            pool = [v for v in VALID_SESSIONS if v != current] or list(VALID_SESSIONS)
            xp[s + 1] = np.random.choice(pool)
        else:
            bit = np.random.randint(CLASS_BLOCK_SIZE - 2)
            xp[s + 2 + bit] ^= 1

        return xp

    def _do(self, problem, X, **kwargs):
        for row in range(len(X)):
            conflicting_idxs, conflicting_weights = self._get_conflicting_indices(X[row])

            use_conflict_target = (
                len(conflicting_idxs) > 0 and np.random.rand() < self.conflict_bias
            )

            if use_conflict_target:
                prob = conflicting_weights / conflicting_weights.sum()
                block_idx = int(np.random.choice(conflicting_idxs, p=prob))
            else:
                block_idx = int(np.random.randint(self.class_count))

            X[row] = self._mutate_block(X[row], block_idx)

        return X

class FixedSampling(Sampling):
    def __init__(self, initial_pop):
        super().__init__()
        self.initial_pop = np.asarray(initial_pop, dtype=int)

    def _do(self, problem, n_samples, **kwargs):
        return self.initial_pop

def make_mutation_eval_fn(class_ids, is_lab, constraints_manager, lecture_pop=None, shared_cache: SharedFitnessCache = None, cache_namespace: str = None):
    lab_rooms = config.lab_rooms if is_lab else None
    namespace = cache_namespace or ("lab" if is_lab else "lec")

    def _eval(sol: np.ndarray) -> float:
        if shared_cache is not None:
            cached = shared_cache.get(namespace, sol)
            if cached is not None:
                return cached

        inds = decode_solution(sol, class_ids, is_lab, lab_rooms)
        value = evaluate_fitness_generic(inds, constraints_manager, is_lab, lecture_pop)

        if shared_cache is not None:
            shared_cache.set(namespace, sol, value)

        return value

    return _eval