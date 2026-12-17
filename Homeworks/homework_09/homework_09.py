import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


# Вспомогательные функции
def least_squares_linear(x, y):
    n = len(x)
    a = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (
        n * np.sum(x**2) - np.sum(x) ** 2
    )
    b = (np.sum(y) - a * np.sum(x)) / n
    return a, b


def weighted_ls_linear(x, y, w):
    sw = np.sum(w)
    swx = np.sum(w * x)
    swy = np.sum(w * y)
    swxy = np.sum(w * x * y)
    swx2 = np.sum(w * x**2)
    a = (sw * swxy - swx * swy) / (sw * swx2 - swx**2)
    b = (swy - a * swx) / sw
    return a, b


def calc_metrics(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return r2, rmse


# ==========================================
# ЗАДАЧА 1. Взвешенный МНК
# ==========================================
rng1 = np.random.default_rng(3)
x1 = rng1.uniform(0, 10, 25)
eps1 = rng1.normal(0, 0.5, 10)
eps2 = rng1.normal(0, 3.0, 15)
y1 = 4 * x1 - 1 + np.concatenate([eps1, eps2])

# Обычный МНК и сравнение с polyfit / curve_fit
a_ols, b_ols = least_squares_linear(x1, y1)
a_pf, b_pf = np.polyfit(x1, y1, 1)
popt_ols, _ = curve_fit(lambda x, a, b: a * x + b, x1, y1)

# Взвешенный МНК
w = np.array([1 / (0.5**2)] * 10 + [1 / (3.0**2)] * 15)
a_wls, b_wls = weighted_ls_linear(x1, y1, w)
# Проверка через polyfit с весами (w в polyfit принимает 1/sigma)
a_wls_pf, b_wls_pf = np.polyfit(x1, y1, 1, w=np.sqrt(w))

y1_pred_ols = a_ols * x1 + b_ols
y1_pred_wls = a_wls * x1 + b_wls

r2_ols, rmse_ols = calc_metrics(y1, y1_pred_ols)
r2_wls, rmse_wls = calc_metrics(y1, y1_pred_wls)

print("--- Задача 1 ---")
print(
    f"Обычный МНК:    a={a_ols:.4f}, b={b_ols:.4f}, R2={r2_ols:.4f},"
    f" RMSE={rmse_ols:.4f}"
)
print(
    f"Взвешенный МНК: a={a_wls:.4f}, b={b_wls:.4f}, R2={r2_wls:.4f},"
    f" RMSE={rmse_wls:.4f}"
)
print(f"Проверка polyfit (ОМНК): a={a_pf:.4f}, b={b_pf:.4f}")
print(f"Проверка curve_fit (ОМНК): a={popt_ols[0]:.4f}, b={popt_ols[1]:.4f}")

# Графики для Задачи 1
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x_line = np.linspace(0, 10, 100)

axes[0].scatter(
    x1[:10],
    y1[:10],
    marker="o",
    color="blue",
    label="Точные измерения (σ=0.5)",
)
axes[0].scatter(
    x1[10:],
    y1[10:],
    marker="^",
    color="orange",
    label="Шумные измерения (σ=3.0)",
)
axes[0].plot(
    x_line,
    a_ols * x_line + b_ols,
    "--",
    color="red",
    label=f"Обычный МНК (y={a_ols:.2f}x{b_ols:+.2f})",
)
axes[0].plot(
    x_line,
    a_wls * x_line + b_wls,
    "-",
    color="green",
    label=f"Взвешенный МНК (y={a_wls:.2f}x{b_wls:+.2f})",
)
axes[0].plot(
    x_line, 4 * x_line - 1, ":", color="black", label="Истина (y=4x-1)"
)
axes[0].set_title("Задача 1: Аппроксимация")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend()
axes[0].grid(True)

axes[1].scatter(
    x1, y1 - y1_pred_ols, color="red", alpha=0.7, label="Остатки Обычный МНК"
)
axes[1].scatter(
    x1,
    y1 - y1_pred_wls,
    color="green",
    alpha=0.7,
    marker="x",
    label="Остатки Взвешенный МНК",
)
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title("Задача 1: График остатков")
axes[1].set_xlabel("x")
axes[1].set_ylabel("Остаток (y - y_pred)")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# ЗАДАЧА 2. Полиномиальная аппроксимация
# ==========================================
rng2 = np.random.default_rng(4)
x2 = rng2.uniform(-3, 3, 50)
eps_t2 = rng2.normal(0, 2, 50)
y2 = x2**3 - 2 * x2**2 + x2 + 5 + eps_t2

print("\n--- Задача 2 ---")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x2_grid = np.linspace(-3, 3, 200)
axes[0].scatter(x2, y2, color="black", alpha=0.6, label="Данные")

for deg in range(1, 6):
    coeffs = np.polyfit(x2, y2, deg)
    y2_pred = np.polyval(coeffs, x2)
    r2, rmse = calc_metrics(y2, y2_pred)
    print(
        f"Степень {deg}: R2={r2:.4f}, RMSE={rmse:.4f}, коэфф.={np.round(coeffs, 3)}"
    )
    axes[0].plot(x2_grid, np.polyval(coeffs, x2_grid), label=f"Степень {deg}")
    if deg in [1, 3, 5]:
        axes[1].scatter(x2, y2 - y2_pred, label=f"Остатки (deg={deg})", alpha=0.8)

axes[0].set_title("Задача 2: Полиномы степеней 1–5")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend()
axes[0].grid(True)

axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title("Задача 2: Остатки для степеней 1, 3, 5")
axes[1].set_xlabel("x")
axes[1].set_ylabel("Остаток")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# ЗАДАЧА 3. Многомерная линейная регрессия
# ==========================================
rng3 = np.random.default_rng(5)
x1_t3 = rng3.uniform(0, 5, 100)
x2_t3 = rng3.uniform(0, 5, 100)
eps_t3 = rng3.normal(0, 1, 100)
y3 = 2 * x1_t3 + 3 * x2_t3 + 4 + eps_t3

X = np.column_stack([np.ones(100), x1_t3, x2_t3])
beta_solve = np.linalg.solve(X.T @ X, X.T @ y3)
beta_lstsq = np.linalg.lstsq(X, y3, rcond=None)[0]
popt_multi, _ = curve_fit(
    lambda X_in, b0, b1, b2: b0 + b1 * X_in[0] + b2 * X_in[1],
    (x1_t3, x2_t3),
    y3,
)

y3_pred = X @ beta_solve
r2_t3, rmse_t3 = calc_metrics(y3, y3_pred)

print("\n--- Задача 3 ---")
print(f"beta (solve):  {beta_solve}")
print(f"beta (lstsq):  {beta_lstsq}")
print(f"beta (curve_fit): {popt_multi}")
print(f"R2={r2_t3:.4f}, RMSE={rmse_t3:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y3_pred, y3, alpha=0.7)
lims = [min(y3_pred.min(), y3.min()), max(y3_pred.max(), y3.max())]
axes[0].plot(lims, lims, "r--", label="Идеал (y = y_pred)")
axes[0].set_title("Задача 3: Прогноз vs Наблюдение")
axes[0].set_xlabel("Прогноз (y_pred)")
axes[0].set_ylabel("Наблюдение (y)")
axes[0].legend()
axes[0].grid(True)

axes[1].scatter(y3_pred, y3 - y3_pred, alpha=0.7, color="purple")
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_title("Задача 3: Остатки от прогноза")
axes[1].set_xlabel("Прогноз (y_pred)")
axes[1].set_ylabel("Остаток (y - y_pred)")
axes[1].grid(True)
plt.tight_layout()
plt.show()