import numpy as np

import stats          # pure Python
import numpy_analysis as na
import report         # pure Python ASCII renderer


# ═══════════════════════════════════════════════════════════════════════════
#  1. Dataset: simulated exam scores for 5 subjects × 30 students
# ═══════════════════════════════════════════════════════════════════════════
SUBJECTS = ["Math", "Physics", "Chemistry", "Biology", "English"]
rng = np.random.default_rng(7)
scores_np = rng.integers(45, 100, size=(30, 5)).astype(float)


# ═══════════════════════════════════════════════════════════════════════════
#  2. Per-subject statistics (pure Python)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STUDENT SCORE ANALYSIS".center(60))
print("=" * 60)

rows = []
for i, subject in enumerate(SUBJECTS):
    col = scores_np[:, i].tolist()
    s = stats.summarise(col)
    rows.append((
        subject,
        s["mean"],
        s["median"],
        s["std_dev"],
        s["min"],
        s["max"],
    ))

print("\n📊 Per-Subject Summary Statistics\n")
print(report.table(
    rows,
    headers=["Subject", "Mean", "Median", "Std Dev", "Min", "Max"],
    col_width=12,
))


# ═══════════════════════════════════════════════════════════════════════════
#  3. Class averages bar chart (pure Python renderer, NumPy for mean)
# ═══════════════════════════════════════════════════════════════════════════
averages = scores_np.mean(axis=0).tolist()
print("\n📈 Subject Average Scores\n")
print(report.bar_chart(
    averages,
    labels=SUBJECTS,
    title="Average Score by Subject",
    width=35,
    char="▓",
))


# ═══════════════════════════════════════════════════════════════════════════
#  4. NumPy: normalise & correlation matrix
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n🔢 Correlation Matrix (Pearson)\n")
corr = na.correlation_matrix(scores_np)
header = [""] + SUBJECTS
corr_rows = [(SUBJECTS[i], *[f"{corr[i, j]:.2f}" for j in range(5)]) for i in range(5)]
print(report.table(corr_rows, headers=header, col_width=11))


# ═══════════════════════════════════════════════════════════════════════════
#  5. OLS regression: Math score → Physics score
# ═══════════════════════════════════════════════════════════════════════════
x_math    = scores_np[:, 0]
y_physics = scores_np[:, 1]
slope, intercept = na.least_squares_fit(x_math, y_physics)
y_pred = slope * x_math + intercept
r2 = na.r_squared(y_physics, y_pred)

print("\n📐 OLS Regression: Math → Physics\n")
print(report.box("Regression Results", {
    "Equation":   f"Physics ≈ {slope:.3f}·Math + {intercept:.3f}",
    "R² score":   f"{r2:.4f}",
    "Slope":      f"{slope:.4f}",
    "Intercept":  f"{intercept:.4f}",
    "Samples":    len(x_math),
}))

# ASCII scatter of actual vs predicted
print()
print(report.scatter(
    x_math.tolist(), y_physics.tolist(),
    width=50, height=15,
    title="Math vs Physics Scores",
))


# ═══════════════════════════════════════════════════════════════════════════
#  6. Monte Carlo π estimate (NumPy vectorised)
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n🎲 Monte Carlo π Estimation\n")
results = []
for n in [1_000, 10_000, 100_000, 1_000_000]:
    pi_est = na.monte_carlo_pi(n)
    error  = abs(pi_est - np.pi)
    results.append((f"{n:>10,}", f"{pi_est:.6f}", f"{error:.6f}"))
print(report.table(results, headers=["Samples", "Estimated π", "Error"], col_width=14))


# ═══════════════════════════════════════════════════════════════════════════
#  7. Moving average on a student's score trend (pure Python stats + NumPy)
# ═══════════════════════════════════════════════════════════════════════════
trend = rng.integers(50, 95, 20).astype(float).tolist()
z = stats.z_scores(trend)
ma5 = na.moving_average(np.array(trend), window=5).tolist()

print("\n\n📉 Student Score Trend (20 assessments)\n")
print(report.bar_chart(
    trend,
    labels=[f"T{i+1:02d}" for i in range(len(trend))],
    title="Raw Scores",
    width=30,
    char="░",
))

print("\n  5-Period Moving Average\n")
print(report.bar_chart(
    ma5,
    labels=[f"T{i+5:02d}" for i in range(len(ma5))],
    title="Smoothed Trend",
    width=30,
    char="▒",
))

print("\n" + "=" * 60)
print("  Analysis complete.".center(60))
print("=" * 60 + "\n")
