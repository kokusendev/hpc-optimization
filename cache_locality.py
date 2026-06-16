"""
cache_locality.py

Demonstrates cache/memory locality optimization as identified in:
  Azad et al. (2023) "An Empirical Study of High Performance Computing
  (HPC) Performance Bugs." IEEE MSR 2023.

The study found that 42 of 64 microarchitecture-specific commits (21%
of all 186 performance bugs) addressed data locality issues. A key
real-world example: CGAL-8855eb5 replaced linked lists with vectors,
improving spatial locality and reducing cache miss latency.

This prototype demonstrates the same principle using matrix traversal:
  - Cache-unfriendly: column-major access on a row-major stored matrix
  - Cache-friendly:   row-major access on a row-major stored matrix

Python stores 2D lists in row-major order. Accessing elements row by
row (row-major) keeps accesses within the same or adjacent cache lines.
Accessing column by column (column-major) causes a stride equal to the
row length, skipping over memory and causing cache misses on each step.

A NumPy demonstration is also included, showing how contiguous memory
layout (C-order) vs. non-contiguous layout (Fortran-order) affects
matrix-vector multiplication performance.

Usage:
    python cache_locality.py

Outputs:
    cache_locality_results.png

Reference:
    Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An
    empirical study of high performance computing (HPC) performance
    bugs. IEEE MSR 2023. https://foyzulhassan.github.io/files/MSR23_HPC.pdf
"""

import time
import random
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("NumPy not available. Skipping NumPy benchmark.")


# ---------------------------------------------------------------------------
# Part 1: Pure Python matrix traversal
# ---------------------------------------------------------------------------

def build_matrix(rows, cols):
    """Build a rows x cols matrix filled with random floats."""
    return [[random.random() for _ in range(cols)] for _ in range(rows)]


def sum_row_major(matrix):
    """
    Sum all elements by traversing row by row (cache-friendly).

    Each row of a Python list-of-lists is a separate list object stored
    contiguously in memory. Accessing elements within a row accesses
    adjacent memory locations, exploiting spatial locality.

    Time complexity: O(rows * cols)
    Cache behavior: Sequential memory access — low cache miss rate
    """
    total = 0.0
    rows = len(matrix)
    cols = len(matrix[0])
    for r in range(rows):
        for c in range(cols):
            total += matrix[r][c]
    return total


def sum_col_major(matrix):
    """
    Sum all elements by traversing column by column (cache-unfriendly).

    Each step in the inner loop jumps to a different row, which in Python
    means a different list object. This non-sequential access pattern
    cannot exploit spatial locality and incurs higher memory latency.

    Time complexity: O(rows * cols) -- same as row-major
    Cache behavior: Strided/non-sequential access -- higher cache miss rate
    """
    total = 0.0
    rows = len(matrix)
    cols = len(matrix[0])
    for c in range(cols):
        for r in range(rows):
            total += matrix[r][c]
    return total


def measure_ms(fn, *args):
    """Return elapsed time in milliseconds for one function call."""
    start = time.perf_counter()
    result = fn(*args)
    elapsed = (time.perf_counter() - start) * 1000
    return elapsed, result


# ---------------------------------------------------------------------------
# Part 2: NumPy memory layout demonstration
# ---------------------------------------------------------------------------

def numpy_locality_benchmark(n):
    """
    Compare matrix-vector multiplication on C-order vs Fortran-order arrays.

    NumPy's default C-order stores data row-by-row (row-major), matching
    how matrix operations typically access data. Fortran-order stores data
    column-by-column. When C-order operations are applied to Fortran-order
    arrays, the access pattern is non-contiguous, increasing cache misses.
    """
    if not NUMPY_AVAILABLE:
        return None, None, None, None

    # C-order (row-major) -- contiguous for row-wise operations
    A_c = np.random.rand(n, n)
    # Fortran-order (column-major) -- non-contiguous for row-wise ops
    A_f = np.asfortranarray(A_c)
    x = np.random.rand(n)

    # Warm up
    _ = A_c @ x
    _ = A_f @ x

    # Benchmark
    start = time.perf_counter()
    for _ in range(10):
        _ = A_c @ x
    t_c = (time.perf_counter() - start) * 100  # ms per call

    start = time.perf_counter()
    for _ in range(10):
        _ = A_f @ x
    t_f = (time.perf_counter() - start) * 100  # ms per call

    return t_c, t_f, A_c.flags['C_CONTIGUOUS'], A_f.flags['C_CONTIGUOUS']


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def run_benchmarks():
    sizes = [100, 250, 500, 750, 1000]
    row_times = []
    col_times  = []

    print(f"\n{'Size':>8}  {'Row-Major (ms)':>16}  {'Col-Major (ms)':>16}  {'Speedup':>8}")
    print("-" * 56)

    for n in sizes:
        matrix = build_matrix(n, n)

        t_row, _ = measure_ms(sum_row_major, matrix)
        t_col, _ = measure_ms(sum_col_major, matrix)

        speedup = t_col / t_row if t_row > 0 else float('inf')
        row_times.append(t_row)
        col_times.append(t_col)

        print(f"{n:>8}  {t_row:>16.3f}  {t_col:>16.3f}  {speedup:>8.2f}x")

    return sizes, row_times, col_times


def run_numpy_benchmarks():
    if not NUMPY_AVAILABLE:
        return [], [], []

    sizes = [500, 1000, 2000, 3000]
    c_times = []
    f_times = []

    print(f"\n{'n':>6}  {'C-order (ms)':>14}  {'F-order (ms)':>14}  {'Speedup':>8}")
    print("-" * 48)

    for n in sizes:
        t_c, t_f, _, _ = numpy_locality_benchmark(n)
        speedup = t_f / t_c if t_c > 0 else float('inf')
        c_times.append(t_c)
        f_times.append(t_f)
        print(f"{n:>6}  {t_c:>14.3f}  {t_f:>14.3f}  {speedup:>8.2f}x")

    return sizes, c_times, f_times


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def generate_chart(py_sizes, row_times, col_times,
                   np_sizes, c_times, f_times):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Chart 1: Python row-major vs col-major
    axes[0].plot(py_sizes, col_times, "o-", color="tomato",
                 label="Column-Major (cache-unfriendly)", linewidth=2)
    axes[0].plot(py_sizes, row_times, "s-", color="steelblue",
                 label="Row-Major (cache-friendly)", linewidth=2)
    axes[0].set_title("Matrix Traversal: Row-Major vs Column-Major\n(Pure Python)")
    axes[0].set_xlabel("Matrix Dimension (n x n)")
    axes[0].set_ylabel("Time (ms)")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Chart 2: NumPy C-order vs F-order
    if np_sizes and c_times and f_times:
        axes[1].plot(np_sizes, f_times, "o-", color="tomato",
                     label="Fortran-Order (non-contiguous)", linewidth=2)
        axes[1].plot(np_sizes, c_times, "s-", color="steelblue",
                     label="C-Order (contiguous)", linewidth=2)
        axes[1].set_title("Matrix-Vector Multiply: C-Order vs Fortran-Order\n(NumPy)")
        axes[1].set_xlabel("Matrix Dimension (n x n)")
        axes[1].set_ylabel("Time (ms)")
        axes[1].legend(fontsize=9)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        axes[1].text(0.5, 0.5, "NumPy not available",
                     ha="center", va="center", transform=axes[1].transAxes)

    plt.suptitle("Cache/Memory Locality Optimization — Performance Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("cache_locality_results.png", dpi=150, bbox_inches="tight")
    print("\nChart saved: cache_locality_results.png")


# ---------------------------------------------------------------------------
# Correctness verification
# ---------------------------------------------------------------------------

def verify_correctness():
    print("Correctness verification:")
    matrix = [[1.0, 2.0, 3.0],
               [4.0, 5.0, 6.0],
               [7.0, 8.0, 9.0]]
    expected = 45.0
    r = sum_row_major(matrix)
    c = sum_col_major(matrix)
    print(f"  Row-major sum: {r} -- {'PASS' if r == expected else 'FAIL'}")
    print(f"  Col-major sum: {c} -- {'PASS' if c == expected else 'FAIL'}")
    print(f"  Results match: {'PASS' if r == c else 'FAIL'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Cache/Memory Locality Optimization Prototype")
    print("MSCS 532: Algorithms and Data Structures")
    print("=" * 56)

    verify_correctness()

    print("\n--- Pure Python Matrix Traversal ---")
    py_sizes, row_times, col_times = run_benchmarks()

    print("\n--- NumPy Memory Layout (Matrix-Vector Multiply) ---")
    np_sizes, c_times, f_times = run_numpy_benchmarks()

    # Summary
    print("\n--- Summary ---")
    if row_times and col_times:
        avg_speedup = sum(c/r for r, c in zip(row_times, col_times) if r > 0) / len(row_times)
        print(f"  Average speedup (row-major over col-major): {avg_speedup:.2f}x")
    if np_sizes and c_times and f_times:
        avg_np = sum(f/c for c, f in zip(c_times, f_times) if c > 0) / len(c_times)
        print(f"  Average speedup (C-order over F-order):     {avg_np:.2f}x")

    generate_chart(py_sizes, row_times, col_times,
                   np_sizes, c_times, f_times)
