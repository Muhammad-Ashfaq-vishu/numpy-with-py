import math
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
import stats
import numpy_analysis as na


# ── Helpers ──────────────────────────────────────────────────────────────

PASS = "✅"
FAIL = "❌"
results: list[tuple[str, bool, str]] = []


def check(name: str, got, expected, tol: float = 1e-6):
    ok = math.isclose(got, expected, rel_tol=tol, abs_tol=tol)
    results.append((name, ok, f"got {got!r}, expected {expected!r}"))


def check_list(name: str, got, expected, tol: float = 1e-4):
    ok = all(math.isclose(a, b, rel_tol=tol, abs_tol=tol) for a, b in zip(got, expected))
    results.append((name, ok, f"got {got!r}, expected {expected!r}"))


def check_eq(name: str, got, expected):
    ok = got == expected
    results.append((name, ok, f"got {got!r}, expected {expected!r}"))


# ── stats.py tests ───────────────────────────────────────────────────────

data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]

check("mean",      stats.mean(data),              5.0)
check("median",    stats.median(data),             4.5)
check("variance",  stats.variance(data, ddof=0),   4.0)
check("std_dev",   stats.std_dev(data, ddof=0),    2.0)
check_eq("mode",   stats.mode([1,1,2,3]),          [1])
check_eq("mode multimodal", stats.mode([1,2,1,2]), [1, 2])
check("percentile p0",   stats.percentile(data, 0),   2.0)
check("percentile p100", stats.percentile(data, 100), 9.0)
check("percentile p50",  stats.percentile(data, 50),  4.5)
check("iqr",             stats.iqr(data),              1.5)

# z-scores should have approx mean 0 and std 1
z = stats.z_scores(data)
check("z_scores mean≈0", sum(z) / len(z), 0.0, tol=1e-9)

# ── numpy_analysis.py tests ──────────────────────────────────────────────

arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

norm = na.normalise(arr)
check("normalise min", float(norm.min()), 0.0)
check("normalise max", float(norm.max()), 1.0)

std_arr = na.standardise(arr)
check("standardise mean≈0", float(std_arr.mean()), 0.0, tol=1e-9)
check("standardise std≈1",  float(std_arr.std(ddof=1)), 1.0, tol=1e-9)

ma = na.moving_average(arr, window=3)
check_list("moving_average", ma.tolist(), [2.0, 3.0, 4.0])

pi_est = na.monte_carlo_pi(1_000_000)
check("monte_carlo_pi", pi_est, math.pi, tol=0.01)

x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = 2.5 * x + 1.0
slope, intercept = na.least_squares_fit(x, y)
check("ols_slope",     slope,     2.5)
check("ols_intercept", intercept, 1.0)

r2 = na.r_squared(y, slope * x + intercept)
check("r_squared perfect", r2, 1.0)

A = np.array([[3.0, 1.0], [1.0, 2.0]])
b = np.array([9.0, 8.0])
sol = na.solve_linear_system(A, b)
check("linear_system x0", float(sol[0]), 2.0)
check("linear_system x1", float(sol[1]), 3.0)

# ── Report ───────────────────────────────────────────────────────────────

passed = sum(1 for _, ok, _ in results if ok)
total  = len(results)

print("\n" + "=" * 50)
print(f"  TEST RESULTS  ({passed}/{total} passed)".center(50))
print("=" * 50)
for name, ok, detail in results:
    icon = PASS if ok else FAIL
    print(f"  {icon}  {name}")
    if not ok:
        print(f"       ↳ {detail}")
print("=" * 50)
sys.exit(0 if passed == total else 1)
