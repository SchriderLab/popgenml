# -*- coding: utf-8 -*-
"""
Benchmarking Relate on simulated data using popgenml.

This tutorial demonstrates how to:
  1. Define two simple demographic priors via .ini config files
     (constant population size and variable Chebyshev population size).
  2. Simulate ground-truth alignments and marginal tree sequences with MSPrimeSimulator.
  3. Run Relate on each simulated replicate via popgenml's `relate` wrapper.
  4. Compare the inferred PGTreeSequence against ground truth across six standard
     ARG benchmarking metrics (KC, RF, RMS log-coalescence time, symmetric KL divergence,
     breakpoint Chamfer distance, and absolute tree-count error) plus runtime.
  5. Save results to CSV and visualize the distributions with Matplotlib.

Prerequisites:
  - `Relate` must be installed and available on your PATH.
"""

import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from popgenml.data import PGTreeSequence, relate
from popgenml.data.simulators import MSPrimeSimulator


def watterson_estimate_N(S: int, n: int, mu: float, L: float) -> float:
    """Computes Watterson's estimate for the diploid effective population size (N)."""
    if S == 0 or n <= 1:
        return 10000.0
    a_n = sum(1.0 / i for i in range(1, n))
    return S / (4.0 * mu * L * a_n)


def evaluate_ts(ts_est: PGTreeSequence, ts_true: PGTreeSequence, n_samples: int, elapsed: float) -> dict:
    """Computes standard ARG accuracy metrics for an inferred PGTreeSequence."""
    max_rf = 2 * n_samples - 4
    kc_norm = n_samples * (n_samples - 1) / 2.0

    rf_raw = ts_est.rf_distance(ts_true)
    kc_raw = ts_est.kc_distance(ts_true)

    return {
        "time": round(elapsed, 4),
        "kc": kc_raw,
        "kc_norm": kc_raw / kc_norm,
        "rf": rf_raw,
        "rf_norm": rf_raw / max_rf,
        "rms_log_coal": ts_est.rms_log_coal_error(ts_true),
        "kl": ts_est.symmetric_kl_divergence(ts_true),
        "chamfer": ts_est.breakpoint_chamfer_distance(ts_true),
        "ntrees": abs(ts_est.num_trees - ts_true.num_trees),
    }


def benchmark_relate_scenario(
    name: str,
    config_path: str,
    n_replicates: int = 10,
    output_csv: str | None = None,
    diploid: bool = True,
) -> list[dict]:
    """Simulates `n_replicates` datasets from `config_path` and benchmarks Relate."""
    simulator = MSPrimeSimulator(config_path)
    results = []

    print(f"\n=== Benchmarking Relate: {name} ({config_path}, {n_replicates} replicates) ===")

    for rep in range(n_replicates):
        ret = simulator.simulate()
        x = ret["x"].astype(np.uint8)
        pos = ret["pos"]
        ts_raw = ret["ts"]

        n_samples = x.shape[0]
        mu = float(simulator.params.get("mu", simulator.mu))
        r = float(simulator.params.get("r", simulator.r))
        sim_L = float(simulator.params.get("L", simulator.L))

        ts_true = PGTreeSequence.from_tskit(ts_raw, positions=pos * sim_L)
        N_est = watterson_estimate_N(S=len(pos), n=n_samples, mu=mu, L=sim_L)

        t0 = time.time()
        ts_est = relate(x, pos, n_samples, mu, r, sim_L, None, diploid=diploid, verbose=False)
        metrics = evaluate_ts(ts_est, ts_true, n_samples, time.time() - t0)

        row = {
            "scenario": name,
            "replicate": rep,
            "n_snps": len(pos),
            "N_est": round(N_est, 2),
        }
        for k, v in metrics.items():
            row[f"relate_{k}"] = v

        results.append(row)
        print(
            f"  [Rep {rep + 1:02d}/{n_replicates:02d}] SNPs={len(pos):5d} | "
            f"RMS log-coal={metrics['rms_log_coal']:.3f} | "
            f"RF(norm)={metrics['rf_norm']:.3f} | "
            f"KC(norm)={metrics['kc_norm']:.3f} | "
            f"KL={metrics['kl']:.3f} | "
            f"Time={metrics['time']:.2f}s"
        )

    if output_csv and results:
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved results to {output_csv}")

    return results


def print_summary(all_results: dict[str, list[dict]]) -> None:
    """Prints mean and standard deviation for each metric per scenario."""
    metrics = [
        ("rms_log_coal", "RMS log-coal"),
        ("rf_norm", "RF (norm)"),
        ("kc_norm", "KC (norm)"),
        ("kl", "KL divergence"),
        ("chamfer", "Chamfer dist"),
        ("ntrees", "Abs. trees"),
        ("time", "Runtime (s)"),
    ]

    for scenario, rows in all_results.items():
        print(f"\n--- Relate Summary: {scenario} (n={len(rows)} replicates) ---")
        print(f"{'Metric':<18} | {'Mean':>12} | {'Std':>12}")
        print("-" * 48)
        for key, label in metrics:
            vals = [r[f"relate_{key}"] for r in rows]
            print(f"{label:<18} | {np.mean(vals):12.4f} | {np.std(vals):12.4f}")


def plot_results(all_results: dict[str, list[dict]], save_path: str = "relate_benchmark.png") -> None:
    """Generates a 6-panel comparison of Relate accuracy across scenarios."""
    metrics = [
        ("rms_log_coal", "RMS log-coal time"),
        ("rf_norm", "Robinson-Foulds (norm)"),
        ("kc_norm", "Kendall-Colijn (norm)"),
        ("kl", "Symmetric KL Divergence"),
        ("chamfer", "Breakpoint Chamfer"),
        ("ntrees", "Abs. Tree Count Error"),
    ]

    scenarios = list(all_results.keys())
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)

    for ax, (key, title) in zip(axes.flat, metrics):
        data = [[r[f"relate_{key}"] for r in all_results[s]] for s in scenarios]
        ax.boxplot(data, tick_labels=scenarios, patch_artist=True,
                   boxprops=dict(facecolor="tab:blue", alpha=0.45))
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.suptitle("Relate Benchmark across Demographic Priors (lower is better)", fontsize=14)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot to {save_path}")
    plt.show()


def main():
    n_replicates = 10
    here = os.path.dirname(os.path.abspath(__file__))

    scenarios = {
        "Constant N": os.path.join(here, "constant.ini"),
        "Chebyshev N(t)": os.path.join(here, "chebyshev.ini"),
    }

    all_results = {}
    for name, cfg in scenarios.items():
        csv_name = "relate_" + name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".csv"
        all_results[name] = benchmark_relate_scenario(
            name=name,
            config_path=cfg,
            n_replicates=n_replicates,
            output_csv=os.path.join(here, csv_name),
        )

    print_summary(all_results)
    plot_results(all_results, save_path=os.path.join(here, "relate_benchmark.png"))


if __name__ == "__main__":
    main()
