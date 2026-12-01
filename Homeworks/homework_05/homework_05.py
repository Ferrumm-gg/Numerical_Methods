import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-6, max_iter=1000):
    """Метод половинного деления (бисекции) с ведением журнала итераций."""
    fa = f(a)
    fb = f(b)
    if fa * fb > 0:
        raise ValueError(f"На отрезке [{a}, {b}] нет смены знака: f(a)={fa}, f(b)={fb}")

    history = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)
        interval_len = b - a
        history.append((k, a, b, c, fc, interval_len))

        if abs(fc) == 0.0 or (interval_len / 2.0) < eps:
            return c, history

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return (a + b) / 2.0, history


# ==========================================
# Задача 1. Базовая бисекция с журналом
# ==========================================
print("=== ЗАДАЧА 1 ===")
f1 = lambda x: x**3 - 2 * x - 5
a1, b1 = 2.0, 3.0
eps1 = 1e-6

print(f"f(2) = {f1(a1)}, f(3) = {f1(b1)} -> смена знака есть")
root1, hist1 = bisection(f1, a1, b1, eps=eps1)

print(f"{'k':>3} | {'a':>10} | {'b':>10} | {'c':>10} | {'f(c)':>12} | {'b-a':>12}")
print("-" * 68)
for k, a, b, c, fc, length in hist1:
    print(f"{k:3d} | {a:10.6f} | {b:10.6f} | {c:10.6f} | {fc:12.3e} | {length:12.3e}")

print(f"\nНайденный корень: {root1:.6f}")
print(f"Проверка |f(root)| = {abs(f1(root1)):.3e} < {eps1}")
theor_1 = math.log2((b1 - a1) / eps1)
print(f"Теоретическая оценка log2(Δ0 / ε) = {theor_1:.2f} -> {math.ceil(theor_1)} итераций\n")


# ==========================================
# Задача 2. Все корни на отрезке
# ==========================================
print("=== ЗАДАЧА 2 ===")
f2 = lambda x: x**3 - 4 * x
eps2 = 1e-8

# Таблица значений с шагом 0.5 на [-3, 3]
print("Таблица значений f(x) с шагом 0.5:")
for x_val in np.arange(-3.0, 3.5, 0.5):
    print(f"x = {x_val:4.1f} | f(x) = {f2(x_val):6.2f}")

# Локализация интервалов со сменой знака по целым точкам
intervals = [(-3.0, -1.0), (-1.0, 1.0), (1.0, 3.0)]
exact_roots = [-2.0, 0.0, 2.0]

print(f"\n{'Интервал':>12} | {'Корень (числ.)':>15} | {'Корень (аналит.)':>16} | {'|Δ|':>10} | {'Итераций':>8}")
print("-" * 72)
for (a, b), exact in zip(intervals, exact_roots):
    r_num, h = bisection(f2, a, b, eps=eps2)
    print(f"[{a:4.1f}, {b:4.1f}] | {r_num:15.10f} | {exact:16.10f} | {abs(r_num - exact):10.2e} | {len(h):8d}")

# Проверка на всём отрезке [-3, 3] без локализации
root_full, hist_full = bisection(f2, -3.0, 3.0, eps=eps2)
print(f"\nБисекция на [-3, 3] без локализации: найден корень x = {root_full} за {len(hist_full)} итерацию(и)")

# График для Задачи 2
x_plot = np.linspace(-3, 3, 400)
plt.figure(figsize=(7, 4))
plt.plot(x_plot, f2(x_plot), label=r"$f(x) = x^3 - 4x$")
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.scatter(exact_roots, [0, 0, 0], color="red", zorder=5, label="Корни (-2, 0, 2)")
plt.title("Задача 2: График функции f(x) = x³ - 4x")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("task2_plot.png", dpi=150)
plt.close()


# ==========================================
# Задача 3. Влияние точности на число итераций
# ==========================================
print("\n=== ЗАДАЧА 3 ===")
f3 = lambda x: math.exp(x) - 3 * x
a3, b3 = 0.0, 1.0
eps_list = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
iters_actual = []
iters_theor = []

print(f"{'ε':>10} | {'Итераций (факт)':>15} | {'Теория log2(Δ0/ε)':>18} | {'Длина фин. инт.':>17} | {'|f(корень)|':>12}")
print("-" * 82)
for eps in eps_list:
    r3, h3 = bisection(f3, a3, b3, eps=eps)
    final_len = (h3[-1][2] - h3[-1][1]) / 2.0
    th = math.log2((b3 - a3) / eps)
    iters_actual.append(len(h3))
    iters_theor.append(th)
    print(f"{eps:10.0e} | {len(h3):15d} | {th:18.2f} | {final_len:17.3e} | {abs(f3(r3)):12.3e}")

# График зависимости числа итераций от ε (в полулогарифмических координатах)
plt.figure(figsize=(7, 4))
plt.semilogx(eps_list, iters_actual, "o-", label="Фактическое число итераций")
plt.semilogx(eps_list, iters_theor, "s--", label=r"Теория $\log_2(\Delta_0 / \varepsilon)$")
plt.gca().invert_xaxis()  # Уменьшение ε (рост точности) слева направо
plt.title("Задача 3: Зависимость числа итераций от точности ε")
plt.xlabel("Точность ε (лог. шкала)")
plt.ylabel("Число итераций n")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("task3_plot.png", dpi=150)
plt.close()