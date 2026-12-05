"""Time correlation_threshold before and after the #633 change.

Run from the repository root:

    uv run --with matplotlib python _benchmark/bench_correlation_threshold.py

Add --figures-only to redraw the figures from results.csv without timing again.

"Old" is the function as it is in the base commit, "new" is the working copy.
Data is synthetic and seeded. Results go to _benchmark/results.csv, figures to
_benchmark/runtime.png and _benchmark/rows_and_memory.png.

Memory is the peak allocated during one call, traced with tracemalloc. It covers
Python, NumPy and pandas allocations, not the input table (it exists already) and
not scratch space inside compiled libraries such as BLAS. It is measured apart
from the timing, because tracing slows the code down.
"""

import pathlib
import subprocess
import sys
import time
import tracemalloc
import types

import numpy as np
import pandas as pd

from pycytominer.cyto_utils import get_pairwise_correlation
from pycytominer.operations import correlation_threshold as new_function

BASE_COMMIT = "82901f2"  # main before the change
THRESHOLD = 0.9
REPEATS = 3
HERE = pathlib.Path(__file__).parent
# old is dashed and drawn on top, so both lines stay visible where they overlap
STYLES = {
    "new": {"color": "#257de0", "marker": "o", "linewidth": 2},
    "old": {"color": "#f47230", "marker": "s", "linewidth": 2, "linestyle": "--"},
}
FAMILIES = {1: "no correlated features", 10: "groups of 10", 200: "groups of 200"}


def load_old_function():
    """Build the old correlation_threshold from the base commit's source."""
    source = subprocess.run(
        [
            "git",
            "show",
            f"{BASE_COMMIT}:pycytominer/operations/correlation_threshold.py",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    module = types.ModuleType("old_correlation_threshold")
    exec(compile(source, module.__name__, "exec"), module.__dict__)  # noqa: S102
    return module.correlation_threshold


def make_profiles(n_rows: int, n_features: int, family_size: int) -> pd.DataFrame:
    """Features in the same family are correlated (r about 0.96) with each other.

    family_size=1 gives independent features.
    """
    rng = np.random.default_rng(0)
    family = np.arange(n_features) // family_size
    values = rng.normal(size=(n_rows, family.max() + 1))[:, family]
    values += 0.2 * rng.normal(size=(n_rows, n_features))
    return pd.DataFrame(values, columns=[f"Cells_f{i}" for i in range(n_features)])


def best_time(function, profiles: pd.DataFrame) -> tuple[float, set]:
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        excluded = function(profiles, threshold=THRESHOLD)
        times.append(time.perf_counter() - start)
    return min(times), set(excluded)


def peak_memory_mb(function, profiles: pd.DataFrame) -> float:
    tracemalloc.start()
    function(profiles, threshold=THRESHOLD)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def style_axis(axis, x_values, title: str) -> None:
    axis.set_title(title, fontsize=10)
    axis.set_xscale("log")
    axis.set_xticks(x_values, [f"{x:,}" for x in x_values], fontsize=8)
    axis.minorticks_off()
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def save_figures(table: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # figure 1: runtime against features, for each correlation structure and row count
    sweep = table[table["sweep"] == "features"]
    row_counts = sorted(sweep["rows"].unique())
    figure, axes = plt.subplots(
        len(row_counts), len(FAMILIES), figsize=(11, 6.5), sharex=True, sharey=True
    )
    for axis_row, n_rows in zip(axes, row_counts):
        for axis, (family_size, label) in zip(axis_row, FAMILIES.items()):
            part = sweep.query("rows == @n_rows and family_size == @family_size")
            for name, style in STYLES.items():
                axis.plot(
                    part["features"], part[f"{name}_seconds"], label=name, **style
                )
            # say which code is faster in the title, not next to either line
            low, high = part["speedup"].min(), part["speedup"].max()
            # one decimal below 10, so that 1.7x is not shown as 2x
            low_text, high_text = (
                f"{x:.1f}x" if x < 10 else f"{x:.0f}x" for x in (low, high)
            )
            verdict = (
                f"new code is {low_text} to {high_text} faster"
                if low >= 1.2
                else "no speed difference"
            )
            title = f"{n_rows:,} rows, {label}\n{verdict}"
            style_axis(axis, part["features"], title)
            axis.set_yscale("log")
    handles, _ = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        ["new code (this change)", "old code (main)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncols=2,
        frameon=False,
    )
    figure.supxlabel("features")
    figure.supylabel("seconds (log scale, lower is better)")
    figure.suptitle("correlation_threshold runtime: lower line is faster")
    figure.tight_layout(rect=(0, 0, 1, 0.94))  # leave room for the legend
    figure.savefig(HERE / "runtime.png", dpi=150)

    # figure 2: runtime against rows, and peak memory against features
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    by_rows = (
        table
        .query("features == 1000 and family_size == 200")
        .drop_duplicates("rows")
        .sort_values("rows")
    )
    memory = sweep.query("rows == 10_000 and family_size == 200")
    for name, style in STYLES.items():
        left.plot(by_rows["rows"], by_rows[f"{name}_seconds"], label=name, **style)
        right.plot(memory["features"], memory[f"{name}_peak_mb"], label=name, **style)
    right.plot(
        memory["features"],
        memory["input_mb"],
        label="input table",
        color="#666666",
        linewidth=1.5,
        linestyle=":",
    )
    style_axis(left, by_rows["rows"], "runtime: 1,000 features, groups of 200")
    left.set(xlabel="rows", ylabel="seconds (log scale)", yscale="log")
    left.set_xticks(
        by_rows["rows"], [f"{x:,}" for x in by_rows["rows"]], fontsize=8, rotation=45
    )
    style_axis(right, memory["features"], "peak memory: 10,000 rows, groups of 200")
    right.set(xlabel="features", ylabel="MB")
    right.set_xscale("linear")
    right.set_xticks(
        memory["features"], [f"{x:,}" for x in memory["features"]], fontsize=8
    )
    right.set_ylim(bottom=0)
    left.legend(frameon=False)
    right.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(HERE / "rows_and_memory.png", dpi=150)


def main() -> None:
    if "--figures-only" in sys.argv:
        save_figures(pd.read_csv(HERE / "results.csv"))
        return

    old_function = load_old_function()

    # (sweep, rows, features, family_size)
    cases = [
        ("features", n_rows, n_features, family_size)
        for n_rows in (384, 10_000)
        for family_size in (1, 10, 200)
        for n_features in (250, 500, 1000, 2000, 4000)
    ] + [("rows", n_rows, 1000, 200) for n_rows in (1_000, 2_500, 5_000)]

    results = []
    for sweep, n_rows, n_features, family_size in cases:
        profiles = make_profiles(n_rows, n_features, family_size)
        _, pairs = get_pairwise_correlation(profiles, method="pearson")
        n_pairs = int((pairs["correlation"] > THRESHOLD).sum())
        del pairs

        old_seconds, old_excluded = best_time(old_function, profiles)
        new_seconds, new_excluded = best_time(new_function, profiles)
        if old_excluded != new_excluded:
            raise AssertionError(f"different result: {sweep} {n_rows}x{n_features}")

        old_mb = peak_memory_mb(old_function, profiles)
        new_mb = peak_memory_mb(new_function, profiles)

        results.append({
            "sweep": sweep,
            "rows": n_rows,
            "features": n_features,
            "family_size": family_size,
            "pairs_over_threshold": n_pairs,
            "excluded": len(new_excluded),
            "old_seconds": round(old_seconds, 3),
            "new_seconds": round(new_seconds, 3),
            "speedup": round(old_seconds / new_seconds, 1),
            "input_mb": round(profiles.memory_usage(index=False).sum() / 1e6),
            "old_peak_mb": round(old_mb, 1),
            "new_peak_mb": round(new_mb, 1),
        })

    table = pd.DataFrame(results)
    out = HERE / "results.csv"
    table.to_csv(out, index=False)
    print("\n" + table.to_string(index=False))
    print(f"\nSame excluded features in all {len(table)} cases. Wrote {out}")
    save_figures(table)


if __name__ == "__main__":
    main()
