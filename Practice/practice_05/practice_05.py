import math
import numpy as np
import matplotlib.pyplot as plt


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"Нет смены знака на [{a}, {b}]: f(a)={fa}, f(b)={fb}")

    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })
        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, journal, "max_iter"


def print_journal_compact(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | {'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    rows = journal if len(journal) <= 10 else journal[:4] + [None] + journal[-3:]
    for row in rows:
        if row is None:
            print(f"{'...':>3} | {'...':>12} | {'...':>12} | {'...':>12} | {'...':>14} | {'...':>10}")
        else:
            print(
                f"{row['iter']:>3} | {row['a']:>12.8f} | {row['b']:>12.8f} | "
                f"{row['c']:>12.8f} | {row['f(c)']:>14.3e} | {row['length']:>10.2e}"
            )


def f(x):
    return x**3 - 6 * x**2 + 11 * x - 6

x_vals = np.linspace(0, 4, 400)
plt.figure(figsize=(8, 4))
plt.plot(x_vals, f(x_vals), label="f(x) = x³ - 6x² + 11x - 6")
plt.axhline(0, color="black", linewidth=1)
plt.scatter([1, 2, 3], [0, 0, 0], color="red", zorder=5, label="Корни (1, 2, 3)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.title("Локализация корней на [0, 4]")
plt.show()

# Поиск трёх корней
cases = [
    (0.2, 1.4, 1.0),
    (1.4, 2.4, 2.0),
    (2.4, 3.8, 3.0),
]

eps = 1e-9
for idx, (a, b, exact) in enumerate(cases, start=1):
    root, j, status = bisection(f, a, b, eps=eps)
    print_journal_compact(j, f"Корень {idx}: Интервал [{a}, {b}]")
    abs_err = abs(root - exact)
    rel_err = abs_err / abs(exact)
    theo_n = math.ceil(math.log2((b - a) / eps))
    print(
        f"Найденный корень: {root:.12f} | Итераций: {len(j)} (Оценка: {theo_n}) | "
        f"Дельта = {abs_err:.3e} | Точность = {rel_err:.3e} | Статус: {status}"
    )