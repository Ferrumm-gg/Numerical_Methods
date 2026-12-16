import numpy as np
import matplotlib.pyplot as plt
# ── 1. Синтетические шумные данные ─────────────────────────
# Истинная зависимость: y = 2.5x + 1.0, шум σ = 2.0
rng = np.random.default_rng(42)
n = 50
x = rng.uniform(0, 10, n)
y_true = 2.5 * x + 1.0
y = y_true + rng.normal(0, 2.0, n)
# ── 2. МНК для линейной модели (вручную) ───────────────────
def least_squares_linear(x, y):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам нормальных уравнений.
    """
    n = len(x)
    sum_x  = np.sum(x)
    sum_y  = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b
a, b = least_squares_linear(x, y)
print(f"МНК (вручную):  y = {a:.4f} x + {b:.4f}")
# ── 3. Проверка через numpy.polyfit ────────────────────────
coef = np.polyfit(x, y, deg=1)     # [наклон, сдвиг]
print(f"numpy.polyfit:  y = {coef[0]:.4f} x + {coef[1]:.4f}")
print(f"Совпадает:      {np.allclose([a, b], coef)}")
# ── 4. Прогноз, остатки, метрики ───────────────────────────
y_pred    = a * x + b
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2     = 1 - ss_res / ss_tot
rmse   = np.sqrt(ss_res / n)
print(f"\nR²    = {r2:.4f}")
print(f"RMSE  = {rmse:.4f}   (истинный шум σ = 2.0)")
print(f"max |остаток| = {np.max(np.abs(residuals)):.4f}")
# ── 5. Графики: данные + прямая, и остатки ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# левый: точки и прямая
axes[0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0].plot(x, y_pred, 'r-', lw=2, label=f'МНК: y = {a:.3f}x + {b:.3f}')
axes[0].plot(x, y_true, 'g--', lw=1, alpha=0.7, label='истина:y = 2.5x + 1')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title(f'Линейная аппроксимация, R² = {r2:.4f}')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
# правый: остатки от прогноза
axes[1].scatter(y_pred, residuals, alpha=0.6, color='crimson')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('прогноз ŷ')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()