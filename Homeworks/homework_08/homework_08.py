import numpy as np
import matplotlib.pyplot as plt

def check_diagonal_dominance(A, verbose=True):
    """
    Проверка диагонального преобладания по строкам.
    Возвращает: (is_strict, is_weak, details)
    """
    n = A.shape[0]
    strict = True
    weak = True
    details = []
    
    for i in range(n):
        diag = abs(A[i, i])
        off_diag = sum(abs(A[i, j]) for j in range(n) if j != i)
        is_row_strict = diag > off_diag
        is_row_weak = diag >= off_diag
        if not is_row_strict:
            strict = False
        if not is_row_weak:
            weak = False
        details.append((i + 1, diag, off_diag, is_row_strict))
        if verbose:
            status = "Строгое" if is_row_strict else ("Нестрогое" if is_row_weak else "НЕТ")
            print(f"  Строка {i+1}: |a_{i+1}{i+1}| = {diag:.4f}, сумма остальных = {off_diag:.4f} -> {status}")
            
    return strict, weak, details

def jacobi(A, b, eps=1e-8, max_iter=10000, x0=None, verbose=False):
    """
    Решение СЛАУ Ax = b итерационным методом Якоби.
    Возвращает словарь с решением, статусом, числом итераций и историей невязок/шагов.
    """
    n = len(b)
    x = np.zeros(n, dtype=float) if x0 is None else np.array(x0, dtype=float)
    
    D = np.diag(A)
    if np.any(np.isclose(D, 0.0)):
        raise ValueError("Нулевой элемент на главной диагонали!")
        
    R = A - np.diagflat(D)
    
    res_history = []
    step_history = []
    status = "Не сошёлся (достигнут max_iter)"
    
    for k in range(1, max_iter + 1):
        x_new = (b - np.dot(R, x)) / D
        
        step_norm = np.linalg.norm(x_new - x, ord=np.inf)
        res_norm = np.linalg.norm(np.dot(A, x_new) - b, ord=np.inf)
        
        step_history.append(step_norm)
        res_history.append(res_norm)
        
        if verbose and (k <= 5 or k % 100 == 0):
            print(f"  Итерация {k:4d}: невязка = {res_norm:.3e}, шаг = {step_norm:.3e}")
            
        x = x_new
        
        # Остановка при расходимости (переполнение)
        if np.isnan(res_norm) or res_norm > 1e100:
            status = f"Расходимость на итерации {k}"
            break
            
        # Критерий остановки по точности
        if step_norm < eps and res_norm < eps:
            status = f"Сошёлся за {k} итераций"
            break
            
    return {
        "x": x,
        "iters": len(res_history),
        "status": status,
        "residuals": res_history,
        "steps": step_history
    }

# ==========================================
# ЗАДАЧА 1. Уравнение Пуассона на сетке
# ==========================================
print("==================== ЗАДАЧА 1 ====================")

def build_poisson(n):
    h = 1.0 / (n + 1)
    main_diag = np.full(n, 2.0 / (h ** 2))
    off_diag = np.full(n - 1, -1.0 / (h ** 2))
    A = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    b = np.ones(n, dtype=float)
    x_grid = np.array([(i + 1) * h for i in range(n)])
    u_exact = x_grid * (1.0 - x_grid) / 2.0
    return A, b, x_grid, u_exact

results_task1 = {}
for n in (20, 50):
    print(f"\n--- Сетка n = {n} ---")
    A, b, x_grid, u_exact = build_poisson(n)
    strict, weak, _ = check_diagonal_dominance(A, verbose=False)
    print(f"Диагональное преобладание: строгое={strict}, нестрогое={weak}")
    
    res = jacobi(A, b, eps=1e-8, max_iter=50000)
    max_err = np.max(np.abs(res["x"] - u_exact))
    results_task1[n] = (x_grid, u_exact, res, max_err)
    print(f"Статус: {res['status']}, макс. ошибка |u_i - u_точн| = {max_err:.3e}")

# Построение графиков для Задачи 1 (n = 20)
x20, u_ex20, res20, _ = results_task1.get(20)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# (а) Точное решение и приближение Якоби
ax1.plot(x20, u_ex20, 'k-', linewidth=2, label='Точное решение u(x)')
ax1.plot(x20, res20["x"], 'ro--', markersize=5, label='Метод Якоби (n=20)')
ax1.set_title('а) Решение уравнения Пуассона (n=20)')
ax1.set_xlabel('x')
ax1.set_ylabel('u(x)')
ax1.grid(True)
ax1.legend()

# (б) Невязка и шаг по итерациям в log-масштабе
ax2.semilogy(res20["residuals"], label='Невязка ||Ax - b||')
ax2.semilogy(res20["steps"], '--', label='Шаг ||x^(k+1) - x^(k)||')
ax2.set_title('б) Сходимость метода Якоби (log-масштаб)')
ax2.set_xlabel('Итерация')
ax2.set_ylabel('Норма (log)')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()


# ==========================================
# ЗАДАЧА 2. Влияние x0 и перестановки строк
# ==========================================
print("\n==================== ЗАДАЧА 2 ====================")
A2 = np.array([
    1,  2, -3,  1,
    4, -1,  1,  2,
    2,  3,  1, -1,
    1, -2,  3,  5
], dtype=float).reshape(4, 4)
b2 = np.array([5, 0, 10, 3], dtype=float)

print("\n1. Проверка доминирования ДО перестановки:")
check_diagonal_dominance(A2, verbose=True)

print("\n2. Эксперимент 1: запуск как есть (x0 = zeros, eps = 1e-10, max_iter = 500):")
res_exp1 = jacobi(A2, b2, eps=1e-10, max_iter=500, x0=np.zeros(4))
print(f"Статус: {res_exp1['status']}, финальная невязка: {res_exp1['residuals'][-1]:.3e}")

# Перестановка строк: 1 <-> 2 (индексы 0 и 1), 3 <-> 4 (индексы 2 и 3)
perm = [1, 0, 3, 2]
A2_perm = A2[perm]
b2_perm = b2[perm]

print("\n3. Эксперимент 2: проверка доминирования ПОСЛЕ перестановки:")
check_diagonal_dominance(A2_perm, verbose=True)
res_exp2 = jacobi(A2_perm, b2_perm, eps=1e-10, max_iter=500, x0=np.zeros(4))
print(f"Статус после перестановки: {res_exp2['status']}, решение: {np.round(res_exp2['x'], 6)}")

print("\n4. Эксперимент 3: разные начальные приближения x0:")
rng = np.random.default_rng(0)
x0_variants = {
    "Нули (zeros)": np.zeros(4),
    "Единицы (ones)": np.ones(4),
    "Случайный вектор": rng.normal(size=4)
}
for name, x_init in x0_variants.items():
    r = jacobi(A2_perm, b2_perm, eps=1e-10, max_iter=500, x0=x_init)
    print(f"  {name:20s} -> итераций: {r['iters']}")

# Графики невязки для Экспериментов 1 и 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.semilogy(res_exp1["residuals"], 'r-', label='Невязка (до перестановки)')
ax1.set_title('Эксперимент 1: Расходимость без перестановки')
ax1.set_xlabel('Итерация')
ax1.set_ylabel('Невязка (log)')
ax1.grid(True)
ax1.legend()

ax2.semilogy(res_exp2["residuals"], 'g-', label='Невязка (после перестановки)')
ax2.semilogy(res_exp2["steps"], 'b--', label='Шаг (после перестановки)')
ax2.set_title('Эксперимент 2: Сходимость после перестановки')
ax2.set_xlabel('Итерация')
ax2.set_ylabel('Норма (log)')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()
