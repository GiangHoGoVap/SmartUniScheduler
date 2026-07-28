from model.scheduler import (create_initial_population, create_initial_population_lab)
from model.encoder import read_excel, preprocess, encode
from model.decoder import decode_solution, decode_solution_to_dataframe, save_decoded_schedule
from model.pymoo_custom import TimetableProblem, BlockUniformCrossover, DecupleCrossover, TimetableMutation, MutationLL, ConflictBasedMutation, FixedSampling, EarlyStoppingCallback, SharedFitnessCache, make_mutation_eval_fn
from model.linkage_learning import LinkageGraph, register_graph, get_graph
from model.constraints import (
    ValidDayConstraint, SessionStartConstraint, LunchBreakConstraint,
    MidtermBreakConstraint, CourseDurationConstraint,
    CourseSameSemesterConstraint, CourseSameSemesterLabConstraint,
    LectureBeforeLabConstraint, LabSessionSpacingConstraint,
    ConstraintsManager, SoftSlotPreferenceConstraint
)
from config import (SHEET_FILE_NAME, SHEET_NAMES, VALID_DAYS, VALID_DAYS_LAB)

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.optimize import minimize

import os
import pandas as pd
import numpy as np
import config
import matplotlib.pyplot as plt


def clip_round_solution(sol: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(sol, 0, 15)).astype(int)


def discretize_timetable_solution(sol: np.ndarray, valid_days) -> np.ndarray:
    """
    Repair/quantize an arbitrary real-valued candidate into timetable encoding.

    Layout per class block (size CLASS_BLOCK_SIZE=18):
    - idx 0: day (valid_days)
    - idx 1: session (VALID_SESSIONS)
    - idx 2..17: week bits (0/1)
    """
    x = clip_round_solution(sol).copy()
    valid_days_arr = np.asarray(list(valid_days), dtype=int)
    valid_sessions_arr = np.asarray(list(config.VALID_SESSIONS), dtype=int)

    class_count = len(x) // config.CLASS_BLOCK_SIZE
    for block_idx in range(class_count):
        s = block_idx * config.CLASS_BLOCK_SIZE

        # Map day/session to nearest valid discrete value.
        day_val = int(x[s])
        day_pos = int(np.argmin(np.abs(valid_days_arr - day_val)))
        x[s] = int(valid_days_arr[day_pos])

        sess_val = int(x[s + 1])
        sess_pos = int(np.argmin(np.abs(valid_sessions_arr - sess_val)))
        x[s + 1] = int(valid_sessions_arr[sess_pos])

        # Force week part to binary.
        week_slice = x[s + 2 : s + config.CLASS_BLOCK_SIZE]
        x[s + 2 : s + config.CLASS_BLOCK_SIZE] = (week_slice >= 8).astype(int)

    return x


def history_best_curve(history):
    return [float(np.min(algo.pop.get("F"))) for algo in history]


def build_mutation(mode, class_ids, valid_days, eval_fn, constraints_manager, graph_key, is_lab=False, lecture_pop=None):
    if mode == "ll":
        return MutationLL(len(class_ids), valid_days, eval_fn, graph_key=graph_key, eps=1e-6, p_ll=0.75)
    if mode == "conflict":
        return ConflictBasedMutation(class_ids, valid_days, constraints_manager, is_lab=is_lab, lecture_pop=lecture_pop, conflict_bias=1.0)
    if mode == "random":
        return TimetableMutation(len(class_ids), valid_days, is_lab=is_lab)
    raise ValueError(f"Unknown mutation mode: {mode}")


def benchmark_fitness_curves(chromosomes_df, chromosomes_lab_df, df_khmt, df_ktmt, constraints_manager_lec, constraints_manager_lab):
    algorithms = [
        {"key": "ga_random", "label": "GA-Random"},
        {"key": "ga_conflict", "label": "GA-Conflict"},
        {"key": "ga_ll", "label": "GA-MutationLL"},
        {"key": "pso", "label": "PSO"},
        {"key": "de", "label": "DE"},
    ]

    pop_size = 60
    n_gen = 120
    crossover_rate = 0.8
    results = {}

    def make_integer_eval(class_ids, is_lab, constraints_manager, lecture_pop=None, namespace="tmp"):
        base_eval = make_mutation_eval_fn(
            class_ids,
            is_lab,
            constraints_manager,
            lecture_pop=lecture_pop,
            shared_cache=SharedFitnessCache(max_size=50000),
            cache_namespace=namespace,
        )
        valid_days = VALID_DAYS_LAB if is_lab else VALID_DAYS

        def _eval(sol):
            return base_eval(discretize_timetable_solution(sol, valid_days))

        return _eval

    for spec in algorithms:
        algo_key = spec["key"]
        label = spec["label"]

        # ---------- Lecture run ----------
        init_pop_lec = create_initial_population(pop_size, chromosomes_df, df_khmt, df_ktmt)

        if algo_key.startswith("ga_"):
            mode = algo_key.replace("ga_", "")
            mode = "ll" if mode == "ll" else mode

            eval_fn_lec = make_mutation_eval_fn(
                chromosomes_df,
                False,
                constraints_manager_lec,
                shared_cache=SharedFitnessCache(max_size=50000),
                cache_namespace=f"curve_lec_{algo_key}",
            )
            prob_lec = TimetableProblem(chromosomes_df, is_lab=False, constraints_manager=constraints_manager_lec, eval_fn=eval_fn_lec)

            if mode == "ll":
                register_graph(f"curve_lec_{algo_key}", LinkageGraph(chromosomes_df))

            mut_lec = build_mutation(mode, chromosomes_df, VALID_DAYS, eval_fn_lec, constraints_manager_lec, graph_key=f"curve_lec_{algo_key}", is_lab=False)
            algo_lec = GA(
                pop_size=pop_size,
                sampling=FixedSampling(init_pop_lec.copy()),
                crossover=BlockUniformCrossover(len(chromosomes_df), prob=crossover_rate),
                mutation=mut_lec,
                eliminate_duplicates=False,
            )
        elif algo_key == "pso":
            eval_fn_lec = make_integer_eval(chromosomes_df, False, constraints_manager_lec, namespace=f"curve_lec_{algo_key}")
            prob_lec = TimetableProblem(chromosomes_df, is_lab=False, constraints_manager=constraints_manager_lec, eval_fn=eval_fn_lec)
            algo_lec = PSO(pop_size=pop_size)
        elif algo_key == "de":
            eval_fn_lec = make_integer_eval(chromosomes_df, False, constraints_manager_lec, namespace=f"curve_lec_{algo_key}")
            prob_lec = TimetableProblem(chromosomes_df, is_lab=False, constraints_manager=constraints_manager_lec, eval_fn=eval_fn_lec)
            algo_lec = DE(pop_size=pop_size, CR=crossover_rate, F=0.5)
        else:
            raise ValueError(f"Unsupported algorithm key: {algo_key}")

        res_lec = minimize(prob_lec, algo_lec, ("n_gen", n_gen), seed=1, verbose=True, save_history=True, callback=EarlyStoppingCallback())
        curve_lec = history_best_curve(res_lec.history)
        valid_days_lec = VALID_DAYS
        lec_sol = discretize_timetable_solution(np.asarray(res_lec.X), valid_days_lec)
        lec_pop = decode_solution(lec_sol, chromosomes_df, is_lab=False)

        # ---------- Lab run ----------
        init_pop_lab = create_initial_population_lab(pop_size, chromosomes_lab_df, df_khmt, df_ktmt, lec_pop)

        if algo_key.startswith("ga_"):
            mode = algo_key.replace("ga_", "")
            mode = "ll" if mode == "ll" else mode

            eval_fn_lab = make_mutation_eval_fn(
                chromosomes_lab_df,
                True,
                constraints_manager_lab,
                lecture_pop=lec_pop,
                shared_cache=SharedFitnessCache(max_size=50000),
                cache_namespace=f"curve_lab_{algo_key}",
            )
            prob_lab = TimetableProblem(chromosomes_lab_df, is_lab=True, constraints_manager=constraints_manager_lab, lecture_pop=lec_pop, eval_fn=eval_fn_lab)

            if mode == "ll":
                register_graph(f"curve_lab_{algo_key}", LinkageGraph(chromosomes_lab_df))

            mut_lab = build_mutation(mode, chromosomes_lab_df, VALID_DAYS_LAB, eval_fn_lab, constraints_manager_lab, graph_key=f"curve_lab_{algo_key}", is_lab=True, lecture_pop=lec_pop)
            algo_lab = GA(
                pop_size=pop_size,
                sampling=FixedSampling(init_pop_lab.copy()),
                crossover=BlockUniformCrossover(len(chromosomes_lab_df), prob=crossover_rate),
                mutation=mut_lab,
                eliminate_duplicates=False,
            )
        elif algo_key == "pso":
            eval_fn_lab = make_integer_eval(chromosomes_lab_df, True, constraints_manager_lab, lecture_pop=lec_pop, namespace=f"curve_lab_{algo_key}")
            prob_lab = TimetableProblem(chromosomes_lab_df, is_lab=True, constraints_manager=constraints_manager_lab, lecture_pop=lec_pop, eval_fn=eval_fn_lab)
            algo_lab = PSO(pop_size=pop_size)
        elif algo_key == "de":
            eval_fn_lab = make_integer_eval(chromosomes_lab_df, True, constraints_manager_lab, lecture_pop=lec_pop, namespace=f"curve_lab_{algo_key}")
            prob_lab = TimetableProblem(chromosomes_lab_df, is_lab=True, constraints_manager=constraints_manager_lab, lecture_pop=lec_pop, eval_fn=eval_fn_lab)
            algo_lab = DE(pop_size=pop_size, CR=crossover_rate, F=0.5)
        else:
            raise ValueError(f"Unsupported algorithm key: {algo_key}")

        res_lab = minimize(prob_lab, algo_lab, ("n_gen", n_gen), seed=1, verbose=True, save_history=True, callback=EarlyStoppingCallback())
        curve_lab = history_best_curve(res_lab.history)

        results[label] = {"lecture": curve_lec, "lab": curve_lab}

    gens = list(range(1, n_gen + 1))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for label, curves in results.items():
        axes[0].plot(gens, curves["lecture"], linewidth=1.8, label=label)
        axes[1].plot(gens, curves["lab"], linewidth=1.8, label=label)

    axes[0].set_title("Lecture Fitness vs Generations")
    axes[1].set_title("Lab Fitness vs Generations")
    axes[0].set_xlabel("Generation")
    axes[1].set_xlabel("Generation")
    axes[0].set_ylabel("Best Fitness")
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.suptitle("Fitness Curves by Mutation Variants and Metaheuristics", y=1.03)
    plt.tight_layout()

    output_path = "output/fitness_curves_mutation_and_metaheuristics.png"
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.show()
    print(f"Fitness curve plot saved to {output_path}")

    print("Final best fitness after benchmark:")
    for label, curves in results.items():
        print(f"- {label}: lecture={curves['lecture'][-1]:.6f}, lab={curves['lab'][-1]:.6f}")

def initialize_constraints(df1, df2, is_lab=False):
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

def main():
    file_path = os.path.join("data", SHEET_FILE_NAME)
    df, df_khmt, df_ktmt, df_pref = [read_excel(file_path, s) for s in SHEET_NAMES]

    df_main = preprocess(df, 0)
    df_khmt = preprocess(df_khmt, 1)
    df_ktmt = preprocess(df_ktmt, 2)

    config.df_course_lookup = pd.concat([df_khmt, df_ktmt], ignore_index=True).drop_duplicates(subset="course_id")

    config.duration_lookup = (
        pd.concat([df_khmt[["course_id", "num_sessions"]], df_ktmt[["course_id", "num_sessions"]]], ignore_index=True)
        .drop_duplicates(subset="course_id")
        .set_index("course_id")["num_sessions"]
        .astype(int)
        .to_dict()
    )

    df_pref = preprocess(df_pref, 3)          

    chromosomes_df, chromosomes_lab_df = encode(df_main)

    constraints_manager_lec = initialize_constraints(df_khmt, df_ktmt, is_lab=False)
    constraints_manager_lab = initialize_constraints(df_khmt, df_ktmt, is_lab=True)

    run_fitness_benchmark = False
    run_full_pipeline_after_benchmark = False

    if run_fitness_benchmark:
        benchmark_fitness_curves(chromosomes_df, chromosomes_lab_df, df_khmt, df_ktmt, constraints_manager_lec, constraints_manager_lab)
        if not run_full_pipeline_after_benchmark:
            return

    shared_cache = SharedFitnessCache(max_size=50000)

    eval_fn_lec = make_mutation_eval_fn(chromosomes_df, False, constraints_manager_lec, shared_cache=shared_cache, cache_namespace="lec")
    prob_lec = TimetableProblem(chromosomes_df, is_lab=False, constraints_manager=constraints_manager_lec, eval_fn=eval_fn_lec)
    # cx_lec = BlockUniformCrossover(len(chromosomes_df))
    graph_lec = LinkageGraph(chromosomes_df)
    register_graph("lec", graph_lec)
    # cx_lec = LinkageGuidedCrossover(len(chromosomes_df), graph_key="lec", min_support=2)
    cx_lec = DecupleCrossover(len(chromosomes_df), VALID_DAYS, eval_fn_lec)
    mut_lec = MutationLL(len(chromosomes_df), VALID_DAYS, eval_fn_lec, graph_key="lec")
    # Conflict-based baseline:
    # mut_lec = ConflictBasedMutation(chromosomes_df, VALID_DAYS, constraints_manager_lec, is_lab=False, conflict_bias=1.0)
    # mut_lec = TimetableMutation(len(chromosomes_df), VALID_DAYS, is_lab=False)

    init_pop_lec = create_initial_population(30, chromosomes_df, df_khmt, df_ktmt)
    ga_lec = GA(pop_size=30, sampling=FixedSampling(init_pop_lec), crossover=cx_lec, mutation=mut_lec, eliminate_duplicates=False)
    res_lec = minimize(prob_lec, ga_lec, ("n_gen", 50), seed=1, verbose=True, save_history=True, callback=EarlyStoppingCallback())
    graph_lec.debug()
    graph_lec.plot_2d_paper(path="output/linkage_lec_paper.png", top_k=50, min_support=2, label_top_hubs=12)
    graph_lec.save_top_edges_csv(path="output/linkage_lec_top_edges.csv", top_k=50, min_support=2)
    graph_lec.print_top_edges(title="Top linkage edges (Lecture)", top_k=15, min_support=2)

    best_fitness_per_gen_lec = [algo.pop.get("F").min() for algo in res_lec.history]

    best_solution_lec = res_lec.X
    best_fitness_lec = res_lec.F[0]          
    config.lecture_population = decode_solution(best_solution_lec, chromosomes_df, is_lab=False)
    df_lecture = decode_solution_to_dataframe(best_solution_lec, chromosomes_df, is_lab=False)
    best_inds_lecture = decode_solution(best_solution_lec, chromosomes_df, is_lab=False)
    
    eval_fn_lab = make_mutation_eval_fn(chromosomes_lab_df, True, constraints_manager_lab, config.lecture_population, shared_cache=shared_cache, cache_namespace="lab")
    prob_lab = TimetableProblem(chromosomes_lab_df, is_lab=True, constraints_manager=constraints_manager_lab, lecture_pop=config.lecture_population, eval_fn=eval_fn_lab)
    # cx_lab = BlockUniformCrossover(len(chromosomes_lab_df))
    graph_lab = LinkageGraph(chromosomes_lab_df)
    register_graph("lab", graph_lab)
    # cx_lab = LinkageGuidedCrossover(len(chromosomes_lab_df), graph_key="lab", min_support=2)
    cx_lab = DecupleCrossover(len(chromosomes_lab_df), VALID_DAYS_LAB, eval_fn_lab)
    mut_lab = MutationLL(len(chromosomes_lab_df), VALID_DAYS_LAB, eval_fn_lab, graph_key="lab")
    # Conflict-based baseline:
    # mut_lab = ConflictBasedMutation(chromosomes_lab_df, VALID_DAYS_LAB, constraints_manager_lab, is_lab=True, lecture_pop=config.lecture_population, conflict_bias=1.0)
    # mut_lab = TimetableMutation(len(chromosomes_lab_df), VALID_DAYS_LAB, is_lab=True)

    init_pop_lab = create_initial_population_lab(30, chromosomes_lab_df, df_khmt, df_ktmt, config.lecture_population)
    ga_lab = GA(pop_size=30, sampling=FixedSampling(init_pop_lab), crossover=cx_lab, mutation=mut_lab, eliminate_duplicates=False)
    res_lab = minimize(prob_lab, ga_lab, ("n_gen", 200), seed=1, verbose=True, save_history=True, callback=EarlyStoppingCallback())
    graph_lab.debug()
    graph_lab.plot_2d_paper(path="output/linkage_lab_paper.png", top_k=50, min_support=2, label_top_hubs=12)
    graph_lab.save_top_edges_csv(path="output/linkage_lab_top_edges.csv", top_k=50, min_support=2)
    graph_lab.print_top_edges(title="Top linkage edges (Lab)", top_k=15, min_support=2)

    best_solution_lab = res_lab.X
    best_fitness_lab = res_lab.F[0]
    df_lab = decode_solution_to_dataframe(best_solution_lab, chromosomes_lab_df, is_lab=True, room_list=config.lab_rooms)
    best_inds_lab = decode_solution(best_solution_lab, chromosomes_lab_df, is_lab=True, room_list=config.lab_rooms)

    hard_lec, soft_lec = prob_lec.constraints_manager.count_violations(best_inds_lecture, verbose=True)
    hard_lab, soft_lab = prob_lab.constraints_manager.count_violations(best_inds_lab, lecture_population=best_inds_lecture, verbose=True)

    print("-" * 50)
    print("Best fitness (Lecture):", best_fitness_lec)
    print("Best fitness (Lab)    :", best_fitness_lab)
    cache_stats = shared_cache.stats()
    print("Shared fitness cache  :", f"size={cache_stats['size']}, hits={cache_stats['hits']}, misses={cache_stats['misses']}, hit_rate={cache_stats['hit_rate']:.2%}")

    save_decoded_schedule(df_lecture=df_lecture, df_lab=df_lab)

    # Extract history of best fitness values
    best_fitness_per_gen_lab = [algo.pop.get("F").min() for algo in res_lab.history]

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(best_fitness_per_gen_lec, label="Lecture", marker='o')
    plt.plot(best_fitness_per_gen_lab, label="Lab", marker='x')

    plt.title("Best Fitness Over Generations For First Semester 2024-2025")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()