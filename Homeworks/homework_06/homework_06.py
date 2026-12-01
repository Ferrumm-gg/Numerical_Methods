import math
import matplotlib.pyplot as plt
import numpy as np


def bisection(f, a, b, eps=1e-10, max_iter=1000):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Нет смены знака на отрезке")
    history = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)
        history.append((k, a, b, c, fc, b - a))
        if abs(fc) == 0.0 or (b - a) / 2.0 < eps:
            return c, history
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return (a + b) / 2.0, history


def newton(f, df, x0, eps=1e-10, max_iter=50):
    x = float(x0)
    history = []
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-15:
            history.append((k, x, fx, dfx, float("nan")))
            return None, history
        step = fx / dfx
        x_next = x - step
        history.append((k, x, fx, dfx, abs(step)))
        if abs(x_next - x) < eps:
            return x_next, history
        x = x_next
    return None, history  # Не сошёлся за max_iter


def secant(f, x0, x1, eps=1e-10, max_iter=100):
    x_prev, x_curr = float(x0), float(x1)
    f_prev, f_curr = f(x_prev), f(x_curr)
    history = []
    for k in range(1, max_iter + 1):
        denom = f_curr - f_prev
        if abs(denom) < 1e-15:
            return None, history
        step = f_curr * (x_curr - x_prev) / denom
        x_next = x_curr - step
        history.append((k, x_prev, x_curr, x_next, f(x_next), abs(step)))
        if abs(x_next - x_curr) < eps:
            return x_next, history
        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, f(x_next)
    return None, history


# ==========================================
# Задача 1. Найти корень полинома тремя методами
# ==========================================
print("=== ЗАДАЧА 1 ===")
f1 = lambda x: x**3 - 2 * x - 5
df1 = lambda x: 3 * x**2 - 2
eps1 = 1e-10

print(f"Локализация: f(2) = {f1(2)}, f(3) = {f1(3)} -> смена знака на [2, 3]")

r1_bis, h1_bis = bisection(f1, 2.0, 3.0, eps=eps1)
r1_new, h1_new = newton(f1, df1, 2.0, eps=eps1)
r1_sec, h1_sec = secant(f1, 2.0, 3.0, eps=eps1)

print("\nЖурнал Ньютона (x0 = 2.0):")
print(f"{'k':>3} | {'x_k':>15} | {'f(x_k)':>12} | {'f\'(x_k)':>12} | {'|шаг|':>12}")
for k, xk, fxk, dfxk, st in h1_new:
    print(f"{k:3d} | {xk:15.11f} | {fxk:12.3e} | {dfxk:12.4f} | {st:12.3e}")

print("\nЖурнал секущих (x0 = 2.0, x1 = 3.0):")
print(f"{'k':>3} | {'x_next':>15} | {'f(x_next)':>12} | {'|шаг|':>12}")
for k, _, _, xn, fxn, st in h1_sec:
    print(f"{k:3d} | {xn:15.11f} | {fxn:12.3e} | {st:12.3e}")

print("\nСводная таблица (Задача 1):")
print(f"{'Метод':<10} | {'Корень':<16} | {'Итераций':<8}")
print("-" * 40)
print(f"{'Бисекция':<10} | {r1_bis:<16.12f} | {len(h1_bis):<8d}")
print(f"{'Секущие':<10} | {r1_sec:<16.12f} | {len(h1_sec):<8d}")
print(f"{'Ньютон':<10} | {r1_new:<16.12f} | {len(h1_new):<8d}")


# ==========================================
# Задача 2. Сравнить на функции с плохим стартом
# ==========================================
print("\n=== ЗАДАЧА 2 ===")
f2 = lambda x: x**3 - 2 * x + 2
df2 = lambda x: 3 * x**2 - 2
eps2 = 1e-10

# График на [-3, 3]
x_vals = np.linspace(-3, 3, 400)
plt.figure(figsize=(7, 4))
plt.plot(x_vals, f2(x_vals), label=r"$f(x) = x^3 - 2x + 2$")
plt.axhline(0, color="black", linestyle="--", linewidth=0.8)
plt.title("Задача 2: График f(x) = x³ - 2x + 2 на [-3, 3]")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("task2_bad_start.png", dpi=150)
plt.close()

r2_new0, h2_new0 = newton(f2, df2, 0.0, eps=eps2, max_iter=12)
print("Журнал Ньютона с x0 = 0 (первые 10 шагов):")
print(f"{'k':>3} | {'x_k':>10} | {'f(x_k)':>10} | {'f\'(x_k)':>10} | {'|шаг|':>10}")
for k, xk, fxk, dfxk, st in h2_new0[:10]:
    print(f"{k:3d} | {xk:10.4f} | {fxk:10.4f} | {dfxk:10.4f} | {st:10.4f}")

r2_new2, h2_new2 = newton(f2, df2, -2.0, eps=eps2)
r2_sec, h2_sec = secant(f2, -2.0, -1.0, eps=eps2)
r2_bis, h2_bis = bisection(f2, -2.0, -1.0, eps=eps2)

print("\nСводная таблица (Задача 2):")
print(f"{'Метод':<10} | {'Старт':<10} | {'Корень':<16} | {'Итераций':<12}")
print("-" * 55)
print(f"{'Ньютон':<10} | {'0':<10} | {'Не сходится':<16} | {'∞ (цикл 0↔1)':<12}")
print(f"{'Ньютон':<10} | {'-2':<10} | {r2_new2:<16.12f} | {len(h2_new2):<12d}")
print(f"{'Секущие':<10} | {'-2, -1':<10} | {r2_sec:<16.12f} | {len(h2_sec):<12d}")
print(f"{'Бисекция':<10} | {'[-2, -1]':<10} | {r2_bis:<16.12f} | {len(h2_bis):<12d}")


# ==========================================
# Задача 3. Уравнение с параметром
# ==========================================
print("\n=== ЗАДАЧА 3 ===")
eps3 = 1e-10

# Пункт 1: k = 0.5 на [0, 2]
f3_05 = lambda x: math.cos(x) - 0.5 * x
df3_05 = lambda x: -math.sin(x) - 0.5
print(f"k = 0.5: f(0) = {f3_05(0):.4f}, f(2) = {f3_05(2):.4f} -> смена знака есть")
r3_bis, h3_bis = bisection(f3_05, 0.0, 2.0, eps=eps3)
r3_new, h3_new = newton(f3_05, df3_05, 0.0, eps=eps3)
r3_sec, h3_sec = secant(f3_05, 0.0, 2.0, eps=eps3)
print(f"k = 0.5 (ε=1e-10): Бисекция={len(h3_bis)} ит., Ньютон={len(h3_new)} ит., Секущие={len(h3_sec)} ит.")

# Пункт 2: k = 0.5, 1, 2, 5 методом Ньютона (старт x0 = 0.5)
print("\nЗависимость от параметра k (Ньютон, x0 = 0.5, ε = 1e-10):")
print(f"{'k':<6} | {'Корень':<16} | {'Итераций Ньютона':<16}")
print("-" * 44)
for k_val in [0.5, 1, 2, 5]:
    fk = lambda x, k=k_val: math.cos(x) - k * x
    dfk = lambda x, k=k_val: -math.sin(x) - k
    rk, hk = newton(fk, dfk, 0.5, eps=eps3)
    print(f"{k_val:<6} | {rk:<16.12f} | {len(hk):<16d}")

# Пункт 3: k = 0.5, разная точность ε
r_ref, _ = newton(f3_05, df3_05, 0.5, eps=1e-15)  # Эталонный корень
print("\nЗависимость от точности ε (k = 0.5, Ньютон, x0 = 0.5):")
print(f"{'ε':<8} | {'Итераций':<10} | {'Фактическая ошибка |x - x*|':<26}")
print("-" * 50)
for e_val in [1e-4, 1e-8, 1e-12]:
    re, he = newton(f3_05, df3_05, 0.5, eps=e_val)
    err = abs(re - r_ref)
    print(f"{e_val:<8.0e} | {len(he):<10d} | {err:<26.3e}")