import numpy as np
import config

from pymoo.core.problem import Problem
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.sampling import Sampling
from model.scheduler import evaluate_fitness_generic
from model.decoder import decode_solution
from config import CLASS_BLOCK_SIZE, VALID_SESSIONS


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------

class TimetableProblem(Problem):
    def __init__(self, class_ids, is_lab=False, constraints_manager=None, lecture_pop=None):
        self._class_ids = class_ids
        self._is_lab = is_lab
        self.constraints_manager = constraints_manager
        self._lecture_pop = lecture_pop
        n_var = len(class_ids) * CLASS_BLOCK_SIZE
        super().__init__(
            n_var=n_var, n_obj=1,
            xl=np.zeros(n_var, dtype=int),
            xu=np.full(n_var, 15, dtype=int),
        )

    def _evaluate(self, X, out, *args, **kwargs):
        F = []
        for sol in X:
            inds = decode_solution(
                sol, self._class_ids, self._is_lab,
                config.lab_rooms if self._is_lab else None,
            )
            f = evaluate_fitness_generic(inds, self.constraints_manager, self._is_lab, self._lecture_pop)
            F.append(f)
        out["F"] = np.array(F)


class MultiTimetableProblem(Problem):
    def __init__(self, class_ids, is_lab=False, constraints_manager=None, lecture_pop=None):
        self.class_ids = class_ids
        self.is_lab = is_lab
        self.constraints_manager = constraints_manager
        self.lecture_pop = lecture_pop
        n_var = len(class_ids) * CLASS_BLOCK_SIZE
        super().__init__(
            n_var=n_var, n_obj=2, n_constr=0,
            xl=np.zeros(n_var, int),
            xu=np.full(n_var, 15, int),
        )

    def _evaluate(self, X, out, *args, **kwargs):
        F = np.zeros((len(X), 2))
        for i, sol in enumerate(X):
            inds = decode_solution(
                sol, self.class_ids, self.is_lab,
                config.lab_rooms if self.is_lab else None,
            )
            hard_v, soft_v = self.constraints_manager.count_violations(
                inds, lecture_population=self.lecture_pop, verbose=False
            )
            F[i, 0] = sum(hard_v.values())
            F[i, 1] = np.mean(list(soft_v.values()) or [0])
        out["F"] = F


# ---------------------------------------------------------------------------
# Crossover operators
# ---------------------------------------------------------------------------

class BlockUniformCrossover(Crossover):
    """Standard block-granularity uniform crossover. No linkage guidance."""

    def __init__(self, class_count: int):
        super().__init__(n_parents=2, n_offsprings=1)
        self.class_count = class_count

    def _do(self, problem, X, **kwargs):
        # X shape: (n_parents=2, n_matings, n_var)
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


class AdaptiveBlockCrossover(Crossover):
    """
    Block-granularity crossover guided by LinkageLearningCallback blocks.

    Key fixes over original:
    - block_provider() is called ONCE per _do() call, not once per mating.
    - Parent indices are attached inside _do() where mating index k is
      unambiguous — no fragile post-hoc mapping in do().
    - do() override is removed entirely; parent tagging is self-contained.
    """

    def __init__(self, class_count: int, block_provider):
        super().__init__(n_parents=2, n_offsprings=1)
        self.class_count = class_count
        self.block_provider = block_provider

    def _do(self, problem, X, **kwargs):
        # X shape: (n_parents=2, n_matings, n_var)
        n_matings, n_var = X.shape[1], X.shape[2]
        Y = np.empty((self.n_offsprings, n_matings, n_var), dtype=int)

        # Fetch blocks ONCE for the entire batch — not once per mating
        blocks = self.block_provider() if callable(self.block_provider) else None

        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]
            child = p1.copy()

            if blocks:
                for block in blocks:
                    if len(block) <= 1:
                        continue
                    if np.random.rand() < 0.5:
                        for idx in block:
                            s = idx * CLASS_BLOCK_SIZE
                            child[s : s + CLASS_BLOCK_SIZE] = p2[s : s + CLASS_BLOCK_SIZE]
            else:
                # Fall back to uniform crossover when no blocks available yet
                for i in range(self.class_count):
                    s = i * CLASS_BLOCK_SIZE
                    if np.random.rand() < 0.5:
                        child[s : s + CLASS_BLOCK_SIZE] = p2[s : s + CLASS_BLOCK_SIZE]

            Y[0, k] = child
        return Y

    def do(self, problem, pop, parents=None, **kwargs):
        """
        Override do() solely to attach parent indices to offspring.

        The parent tagging is needed by LinkageLearningCallback's secondary
        crossover-observation signal. If use_crossover_signal=False in the
        callback, this overhead is harmless but unnecessary — you can remove
        this override in that case.
        """
        off = super().do(problem, pop, parents=parents, **kwargs)

        if parents is None:
            return off

        # parents shape: (n_matings, n_parents)
        # off is a list of Individual objects, one per mating (n_offsprings=1)
        for mating_idx, ind in enumerate(off):
            # With n_offsprings=1: off[mating_idx] corresponds to parents[mating_idx]
            # This mapping is correct and safe because n_offsprings == 1.
            # If n_offsprings were ever changed to 2, this would need:
            #   mating_idx = i // self.n_offsprings
            p_indices = parents[mating_idx]  # shape: (n_parents,) = (2,)

            if not hasattr(ind, "data") or ind.data is None:
                ind.data = {}

            ind.data["parents"] = (int(p_indices[0]), int(p_indices[1]))

        return off


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------

class TimetableMutation(Mutation):
    def __init__(self, class_count: int, valid_days, is_lab=False):
        super().__init__()
        self.class_count = class_count
        self.valid_days = valid_days
        self.is_lab = is_lab

    def _do(self, problem, X, **kwargs):
        # X shape: (n_individuals, n_var)
        for indiv in X:
            i = np.random.randint(self.class_count)
            block_start = i * CLASS_BLOCK_SIZE
            choice = np.random.choice(["day", "session", "week"])

            if choice == "day":
                indiv[block_start] = np.random.choice(self.valid_days)
            elif choice == "session":
                indiv[block_start + 1] = np.random.choice(VALID_SESSIONS)
            else:
                bit = np.random.randint(CLASS_BLOCK_SIZE - 2)
                indiv[block_start + 2 + bit] ^= 1

        return X


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

class FixedSampling(Sampling):
    def __init__(self, initial_pop):
        super().__init__()
        self.initial_pop = np.asarray(initial_pop, dtype=int)

    def _do(self, problem, n_samples, **kwargs):
        return self.initial_pop


# ---------------------------------------------------------------------------
# Convenience factory: build an eval_fn suitable for EpistasisProbe
# ---------------------------------------------------------------------------

def make_probe_eval_fn(class_ids, is_lab, constraints_manager, lecture_pop=None):
    """
    Wrap the existing fitness pipeline into a callable that accepts a single
    flat solution array and returns a scalar fitness value.

    Pass the returned function as `probe_eval_fn` when constructing
    LinkageLearningCallback.

    Example
    -------
        eval_fn = make_probe_eval_fn(class_ids, is_lab, constraints_manager, lecture_pop)
        callback = LinkageLearningCallback(
            class_ids=class_ids,
            probe_eval_fn=eval_fn,
            probe_valid_days=VALID_DAYS,
            probe_valid_sessions=VALID_SESSIONS,
            probe_n_per_gen=10,
            ...
        )
    """
    lab_rooms = config.lab_rooms if is_lab else None

    def _eval(sol: np.ndarray) -> float:
        inds = decode_solution(sol, class_ids, is_lab, lab_rooms)
        return evaluate_fitness_generic(inds, constraints_manager, is_lab, lecture_pop)

    return _eval