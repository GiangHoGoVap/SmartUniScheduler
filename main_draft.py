# ─── Standard Library ────────────────────────────────────────────────────────
import os
import time

# ─── Third-Party ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize

# ─── Local ───────────────────────────────────────────────────────────────────
import config
from config import SHEET_FILE_NAME, SHEET_NAMES, VALID_DAYS, VALID_DAYS_LAB
from model.encoder import read_excel, preprocess, encode
from model.decoder import decode_solution, decode_solution_to_dataframe, save_decoded_schedule
from model.scheduler import create_initial_population, create_initial_population_lab
from pymoo.core.callback import Callback
from model.pymoo_custom import (
    TimetableProblem,
    TimetableMutation,
    FixedSampling,
    AdaptiveBlockCrossover,
    BlockUniformCrossover,
)
from model.linkage_learning import LinkageLearningCallback
from model.constraints import (
    ValidDayConstraint, SessionStartConstraint, LunchBreakConstraint,
    MidtermBreakConstraint, CourseDurationConstraint,
    CourseSameSemesterConstraint, CourseSameSemesterLabConstraint,
    LectureBeforeLabConstraint, LabSessionSpacingConstraint,
    ConstraintsManager, SoftSlotPreferenceConstraint
)

# class EarlyStoppingCallback(Callback):
#     def __init__(self, target_fitness=None):
#         super().__init__()
#         self.target_fitness = target_fitness

#     def notify(self, algorithm):
#         if self.target_fitness is None:
#             return

#         pop_f = algorithm.pop.get("F").flatten()
#         best_f = float(np.min(pop_f))

#         if best_f <= self.target_fitness:
#             algorithm.termination.force_termination = True

class EarlyStoppingCallback(Callback):
    def __init__(self, patience=10, target_fitness=0):
        super().__init__()
        self.patience = patience
        self.best = float("inf")
        self.counter = 0
        self.target_fitness = target_fitness

    def notify(self, algorithm):
        pop_f = algorithm.pop.get("F").flatten()
        best_f = float(np.min(pop_f))

        if best_f < self.best:
            self.best = best_f
            self.counter = 0
        else:
            self.counter += 1

        if best_f == self.target_fitness:
            algorithm.termination.force_termination = True
        # elif self.counter >= self.patience:
        #     algorithm.termination.force_termination = True

# ─── Configuration & Setup ───────────────────────────────────────────────────

def load_and_preprocess_data():
    """Read all sheets from the input file, preprocess, and populate global config lookups."""
    file_path = os.path.join("data", SHEET_FILE_NAME)
    df, df_khmt, df_ktmt, df_pref = [read_excel(file_path, s) for s in SHEET_NAMES]

    df_main  = preprocess(df, 0)
    df_khmt  = preprocess(df_khmt, 1)
    df_ktmt  = preprocess(df_ktmt, 2)
    df_pref  = preprocess(df_pref, 3)

    # Global lookups used by constraints and other modules
    config.df_course_lookup = pd.concat([df_khmt, df_ktmt], ignore_index=True).drop_duplicates(subset="course_id")
    config.duration_lookup = (
        pd.concat([df_khmt[["course_id", "num_sessions"]], df_ktmt[["course_id", "num_sessions"]]], ignore_index=True)
        .drop_duplicates(subset="course_id")
        .set_index("course_id")["num_sessions"]
        .astype(int)
        .to_dict()
    )

    return df_main, df_khmt, df_ktmt, df_pref


def initialize_constraints(df1, df2, is_lab=False):
    """Build and return the full constraint manager for either lecture or lab scheduling."""
    cm = ConstraintsManager()
    cm.add_constraint(MidtermBreakConstraint())
    cm.add_constraint(SessionStartConstraint(df1, is_lab))
    cm.add_constraint(SessionStartConstraint(df2, is_lab))
    cm.add_constraint(CourseDurationConstraint(df1, is_lab))
    cm.add_constraint(CourseDurationConstraint(df2, is_lab))

    if is_lab:
        cm.add_constraint(ValidDayConstraint(VALID_DAYS_LAB, is_lab))
        cm.add_constraint(CourseSameSemesterLabConstraint(df1, config.df_course_lookup))
        cm.add_constraint(CourseSameSemesterLabConstraint(df2, config.df_course_lookup))
        cm.add_constraint(LectureBeforeLabConstraint())
        cm.add_constraint(LabSessionSpacingConstraint())
    else:
        cm.add_constraint(ValidDayConstraint(VALID_DAYS))
        cm.add_constraint(LunchBreakConstraint())
        cm.add_constraint(CourseSameSemesterConstraint(df1))
        cm.add_constraint(CourseSameSemesterConstraint(df2))
        cm.add_constraint(SoftSlotPreferenceConstraint(config.PREFS_slot, config.COURSE_TEACHER, config.duration_lookup))

    return cm


def collect_violating_nodes(individuals, class_ids):
    class_id_set = set(class_ids)
    violating = set()
    for ind in individuals:
        if ind.violations:
            violating.add(f"{ind.course_id}-{ind.group_id}")
        for v in ind.violations.values():
            for course in v.get("violating_courses", []):
                if course in class_id_set:
                    violating.add(course)
                else:
                    prefix = f"{course}-"
                    for cid in class_ids:
                        if cid.startswith(prefix):
                            violating.add(cid)
    return violating


class TimingCallback(Callback):
    def __init__(self, target_fitness=None):
        super().__init__()
        self.target_fitness = target_fitness
        self._start_time = None
        self._times = []
        self._best_fitness = []

    def notify(self, algorithm):
        if self._start_time is None:
            self._start_time = time.perf_counter()
        pop_f = algorithm.pop.get("F").flatten()
        self._times.append(time.perf_counter() - self._start_time)
        self._best_fitness.append(float(np.min(pop_f)))

    def summary(self):
        if not self._times:
            return {
                "total_time": 0.0,
                "time_to_best": 0.0,
                "best_fitness": None,
                "gen_reached": None,
            }

        total_time = self._times[-1]
        best_fitness = min(self._best_fitness)
        if self.target_fitness is None:
            idx = self._best_fitness.index(best_fitness)
            return {
                "total_time": total_time,
                "time_to_best": self._times[idx],
                "best_fitness": best_fitness,
                "gen_reached": idx + 1,
            }

        for i, f in enumerate(self._best_fitness):
            if f <= self.target_fitness:
                return {
                    "total_time": total_time,
                    "time_to_best": self._times[i],
                    "best_fitness": best_fitness,
                    "gen_reached": i + 1,
                }

        return {
            "total_time": total_time,
            "time_to_best": total_time,
            "best_fitness": best_fitness,
            "gen_reached": None,
        }


class CompositeCallback(Callback):
    def __init__(self, callbacks):
        super().__init__()
        self._callbacks = [cb for cb in callbacks if cb is not None]

    def notify(self, algorithm):
        for cb in self._callbacks:
            cb.notify(algorithm)


# ─── GA Rounds ───────────────────────────────────────────────────────────────

def run_lecture_ga(chromosomes_df, constraints_manager_lec, df_khmt, df_ktmt, seed, crossover_mode="adaptive", target_fitness=0.0):
    """Run the lecture-scheduling GA and return the best solution and decoded results."""
    prob = TimetableProblem(chromosomes_df, is_lab=False, constraints_manager=constraints_manager_lec)
    linkage_cb = None
    if crossover_mode == "adaptive":
        linkage_cb = LinkageLearningCallback(
            chromosomes_df,
            min_improvement=0.0,
            improvement_keep_quantile=0.8,
            per_gen_top_ratio=0.2,
            min_changed_blocks=2,
            max_changed_blocks=6,
            quality_keep_quantile=0.5,
            require_beats_both_parents=True,
            warmup_gens=15,
            edge_decay=0.98,
            block_update_interval=10,
            min_events_for_block_update=20,
            block_min_weight=0.0,
            block_min_support=3,
            block_top_k_edges=100,
            early_stop_f=None,
        )
        cx = AdaptiveBlockCrossover(len(chromosomes_df), linkage_cb.get_blocks)
    else:
        cx = BlockUniformCrossover(len(chromosomes_df))
    mut = TimetableMutation(len(chromosomes_df), valid_days=VALID_DAYS)
    init_pop = create_initial_population(30, chromosomes_df, df_khmt, df_ktmt)
    ga = GA(pop_size=30, sampling=FixedSampling(init_pop), crossover=cx, mutation=mut, eliminate_duplicates=True)

    timing_cb = TimingCallback(target_fitness=target_fitness)
    early_stop_cb = EarlyStoppingCallback()
    callback = CompositeCallback([linkage_cb, timing_cb, early_stop_cb])

    res = minimize(prob, ga, ("n_gen", 50), seed=seed, verbose=True, save_history=True, callback=callback)

    best_solution = res.X
    best_fitness = res.F[0]
    lecture_population = decode_solution(best_solution, chromosomes_df, is_lab=False)
    df_lecture = decode_solution_to_dataframe(best_solution, chromosomes_df, is_lab=False)
    fitness_per_gen = [algo.pop.get("F").min() for algo in res.history]
    for ind in lecture_population:
        ind.clear_violations()
    hard, soft = prob.constraints_manager.count_violations(lecture_population, verbose=True)

    return {
        "best_solution": best_solution, "best_fitness": best_fitness,
        "df_lecture": df_lecture, "lecture_population": lecture_population,
        "hard": hard, "soft": soft, "linkage_cb": linkage_cb, "fitness_per_gen": fitness_per_gen,
        "class_ids": chromosomes_df,
        "timing": timing_cb.summary(),
    }


def run_lab_ga(chromosomes_lab_df, constraints_manager_lab, lecture_population, best_inds_lecture, df_khmt, df_ktmt, seed, crossover_mode="adaptive", target_fitness=0.0):
    """Run the lab-scheduling GA, using the already-fixed lecture schedule as context."""
    prob = TimetableProblem(chromosomes_lab_df, is_lab=True, constraints_manager=constraints_manager_lab, lecture_pop=lecture_population)
    linkage_cb = None
    if crossover_mode == "adaptive":
        linkage_cb = LinkageLearningCallback(
            chromosomes_lab_df,
            min_improvement=0.0,
            improvement_keep_quantile=0.8,
            per_gen_top_ratio=0.2,
            min_changed_blocks=2,
            max_changed_blocks=6,
            quality_keep_quantile=0.5,
            require_beats_both_parents=True,
            warmup_gens=15,
            edge_decay=0.98,
            block_update_interval=10,
            min_events_for_block_update=20,
            block_min_weight=0.0,
            block_min_support=3,
            block_top_k_edges=100,
            early_stop_f=0.0,
        )
        cx = AdaptiveBlockCrossover(len(chromosomes_lab_df), linkage_cb.get_blocks)
    else:
        cx = BlockUniformCrossover(len(chromosomes_lab_df))
    mut = TimetableMutation(len(chromosomes_lab_df), valid_days=VALID_DAYS_LAB, is_lab=True)
    init_pop = create_initial_population_lab(30, chromosomes_lab_df, df_khmt, df_ktmt, lecture_population)
    ga = GA(pop_size=30, sampling=FixedSampling(init_pop), crossover=cx, mutation=mut, eliminate_duplicates=True)

    timing_cb = TimingCallback(target_fitness=target_fitness)
    early_stop_cb = EarlyStoppingCallback()
    callback = CompositeCallback([linkage_cb, timing_cb, early_stop_cb])

    res = minimize(prob, ga, ("n_gen", 200), seed=seed, verbose=True, save_history=True, callback=callback)

    best_solution = res.X
    best_fitness = res.F[0]
    best_inds_lab = decode_solution(best_solution, chromosomes_lab_df, is_lab=True, room_list=config.lab_rooms)
    df_lab = decode_solution_to_dataframe(best_solution, chromosomes_lab_df, is_lab=True, room_list=config.lab_rooms)
    fitness_per_gen = [algo.pop.get("F").min() for algo in res.history]
    for ind in best_inds_lab:
        ind.clear_violations()
    for ind in best_inds_lecture:
        ind.clear_violations()
    hard, soft = prob.constraints_manager.count_violations(best_inds_lab, lecture_population=best_inds_lecture, verbose=True)

    return {
        "best_solution": best_solution, "best_fitness": best_fitness,
        "df_lab": df_lab, "best_inds_lab": best_inds_lab,
        "hard": hard, "soft": soft, "linkage_cb": linkage_cb, "fitness_per_gen": fitness_per_gen,
        "class_ids": chromosomes_lab_df,
        "timing": timing_cb.summary(),
    }


def run_round(chromosomes_df, chromosomes_lab_df, constraints_manager_lec, constraints_manager_lab, df_khmt, df_ktmt, seed_offset, crossover_mode="adaptive", target_fitness=0.0):
    """Execute one full lecture + lab scheduling round and return combined results."""
    lec = run_lecture_ga(
        chromosomes_df,
        constraints_manager_lec,
        df_khmt,
        df_ktmt,
        seed=1 + seed_offset,
        crossover_mode=crossover_mode,
        target_fitness=target_fitness,
    )
    lab = run_lab_ga(
        chromosomes_lab_df,
        constraints_manager_lab,
        lec["lecture_population"],
        lec["lecture_population"],
        df_khmt,
        df_ktmt,
        seed=1 + seed_offset,
        crossover_mode=crossover_mode,
        target_fitness=target_fitness,
    )

    return {
        "lec": lec, "lab": lab,
        "hard_lab_total": sum(lab["hard"].values()),
    }


# ─── Output ──────────────────────────────────────────────────────────────────

def save_outputs(best):
    """Persist the schedule CSVs, linkage graphs, XAI reports, and fitness plot."""
    os.makedirs("output", exist_ok=True)
    lec, lab = best["lec"], best["lab"]

    # Decoded schedules
    save_decoded_schedule(df_lecture=lec["df_lecture"], df_lab=lab["df_lab"])

    # Linkage-learning artefacts
    if lec["linkage_cb"] is not None and lab["linkage_cb"] is not None:
        lec["linkage_cb"].graph.save_edges_csv(os.path.join("output", "linkage_lecture_edges.csv"), min_support=3)
        lab["linkage_cb"].graph.save_edges_csv(os.path.join("output", "linkage_lab_edges.csv"), min_support=3)
        violating_nodes_lec = collect_violating_nodes(lec["lecture_population"], lec["class_ids"])
        violating_nodes_lab = collect_violating_nodes(lab["best_inds_lab"], lab["class_ids"])
        lec["linkage_cb"].graph.plot_3d_interactive(
            os.path.join("output", "linkage_lecture_graph_3d.html"),
            top_k=60,
            min_support=3,
            highlight_nodes=violating_nodes_lec,
        )
        lab["linkage_cb"].graph.plot_3d_interactive(
            os.path.join("output", "linkage_lab_graph_3d.html"),
            top_k=60,
            min_support=3,
            highlight_nodes=violating_nodes_lab,
        )
        lec["linkage_cb"].save_xai_report(os.path.join("output", "linkage_lecture_xai.json"), top_k_edges=60, min_support=3)
        lab["linkage_cb"].save_xai_report(os.path.join("output", "linkage_lab_xai.json"), top_k_edges=60, min_support=3)

    # Fitness convergence plot
    plt.figure(figsize=(10, 6))
    plt.plot(lec["fitness_per_gen"], label="Lecture", marker='o')
    plt.plot(lab["fitness_per_gen"], label="Lab", marker='x')
    plt.title("Best Fitness Over Generations For First Semester 2024-2025")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ─── Main ────────────────────────────────────────────────────────────────────

MAX_ROUNDS = 1
RUN_EXPERIMENTS = True
EXPERIMENT_SEEDS = [0]
EXPERIMENT_TARGET_FITNESS = 0.0
RUN_LECTURE_ONLY = False

def main():
    # 1. Load & encode
    df_main, df_khmt, df_ktmt, df_pref = load_and_preprocess_data()
    chromosomes_df, chromosomes_lab_df = encode(df_main)

    # 2. Constraints
    constraints_manager_lec = initialize_constraints(df_khmt, df_ktmt, is_lab=False)
    constraints_manager_lab = initialize_constraints(df_khmt, df_ktmt, is_lab=True)

    if RUN_EXPERIMENTS and RUN_LECTURE_ONLY:
        os.makedirs("output", exist_ok=True)
        records = []

        for crossover_mode in ["normal", "adaptive"]:
            for seed in EXPERIMENT_SEEDS:

                lec = run_lecture_ga(
                    chromosomes_df,
                    constraints_manager_lec,
                    df_khmt,
                    df_ktmt,
                    seed=1 + seed,
                    crossover_mode=crossover_mode,
                    target_fitness=EXPERIMENT_TARGET_FITNESS,
                )

                lec_t = lec["timing"]

                records.append({
                    "crossover": crossover_mode,
                    "seed": seed,
                    "lecture_best_fitness": lec["best_fitness"],
                    "lecture_time_total": lec_t["total_time"],
                    "lecture_time_to_best": lec_t["time_to_best"],
                    "lecture_gen_reached": lec_t["gen_reached"],
                })

        df_exp = pd.DataFrame.from_records(records)
        df_exp.to_csv(os.path.join("output", "lecture_only_experiment.csv"), index=False)

        summary = (
            df_exp
            .groupby("crossover")
            .agg({
                "lecture_time_to_best": "mean",
                "lecture_time_total": "mean",
                "lecture_best_fitness": "mean",
            })
            .reset_index()
        )

        summary.to_csv(os.path.join("output", "lecture_only_summary.csv"), index=False)

        print("Saved lecture-only experiments to output/lecture_only_experiment.csv")
        return

    # 3. Optional experiments: compare crossover timing
    if RUN_EXPERIMENTS:
        os.makedirs("output", exist_ok=True)
        records = []
        for crossover_mode in ["normal", "adaptive"]:
            for seed in EXPERIMENT_SEEDS:
                result = run_round(
                    chromosomes_df,
                    chromosomes_lab_df,
                    constraints_manager_lec,
                    constraints_manager_lab,
                    df_khmt,
                    df_ktmt,
                    seed_offset=seed,
                    crossover_mode=crossover_mode,
                    target_fitness=EXPERIMENT_TARGET_FITNESS,
                )
                lec_t = result["lec"]["timing"]
                lab_t = result["lab"]["timing"]
                records.append({
                    "crossover": crossover_mode,
                    "seed": seed,
                    "lecture_best_fitness": result["lec"]["best_fitness"],
                    "lecture_time_total": lec_t["total_time"],
                    "lecture_time_to_best": lec_t["time_to_best"],
                    "lecture_gen_reached": lec_t["gen_reached"],
                    "lab_best_fitness": result["lab"]["best_fitness"],
                    "lab_time_total": lab_t["total_time"],
                    "lab_time_to_best": lab_t["time_to_best"],
                    "lab_gen_reached": lab_t["gen_reached"],
                    "hard_lab_total": result["hard_lab_total"],
                })

        df_exp = pd.DataFrame.from_records(records)
        df_exp.to_csv(os.path.join("output", "crossover_experiment.csv"), index=False)

        summary = (
            df_exp
            .groupby("crossover")
            .agg({
                "lecture_time_to_best": "mean",
                "lab_time_to_best": "mean",
                "lecture_time_total": "mean",
                "lab_time_total": "mean",
                "lecture_best_fitness": "mean",
                "lab_best_fitness": "mean",
                "hard_lab_total": "mean",
            })
            .reset_index()
        )
        summary.to_csv(os.path.join("output", "crossover_experiment_summary.csv"), index=False)

        print("Saved crossover timing experiments to output/crossover_experiment.csv")
        return

    # 4. Multi-round search — stop early if zero hard violations in lab
    best_result = None
    for r in range(MAX_ROUNDS):
        result = run_round(
            chromosomes_df,
            chromosomes_lab_df,
            constraints_manager_lec,
            constraints_manager_lab,
            df_khmt,
            df_ktmt,
            seed_offset=r,
            crossover_mode="adaptive",
            target_fitness=EXPERIMENT_TARGET_FITNESS,
        )
        if best_result is None or result["hard_lab_total"] < best_result["hard_lab_total"]:
            best_result = result
        if result["hard_lab_total"] == 0:
            break

    # 5. Report & save
    print("-" * 50)
    print("Best fitness (Lecture):", best_result["lec"]["best_fitness"])
    print("Best fitness (Lab)    :", best_result["lab"]["best_fitness"])
    save_outputs(best_result)


if __name__ == "__main__":
    main()