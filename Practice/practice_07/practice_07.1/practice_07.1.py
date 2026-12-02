import numpy as np
import matplotlib.pyplot as plt
def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.
    
    Возвращает: (x, journal, status)
      x       — найденное приближение
      journal — список записей {iter, residual, step}
      status  — 'ok' | 'max_iter' | 'diverged'
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)
    
    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули — метод Якоби неприменим")
    
    journal = []
    prev_residual = None
    
    for k in range(1, max_iter + 1):
        # ── Итерация Якоби ──────────────────────────────────
        x_new = (b - A @ x + diag * x) / diag
        
        # ── Контрольные величины ────────────────────────────
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        
        journal.append({
            "iter": k,
            "residual": residual,
            "step": step,
        })
        
        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, "
                  f"step = {step:.3e}")
        
        # ── Проверка расходимости ───────────────────────────
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual
        
        # ── Условия остановки ───────────────────────────────
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        
        x = x_new
    
    return x, journal, "max_iter"
def plot_convergence(journal, x_exact=None, A=None, b=None):
    """Строит графики невязки и шага по итерациям."""
    iters = [r["iter"] for r in journal]
    residuals = [r["residual"] for r in journal]
    steps = [r["step"] for r in journal]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    axes[0].semilogy(iters, residuals, 'o-', color='steelblue', lw=2)
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel(r"$\|Ax^{(k)} - b\|$")
    axes[0].set_title("Невязка")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].semilogy(iters, steps, 's-', color='crimson', lw=2)
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|$")
    axes[1].set_title("Шаг")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
# ── Пример: диагонально доминирующая система 4×4 ───────────
A = np.array([
    [ 10, -1,  2,  0],
    [ -1, 11, -1,  3],
    [  2, -1, 10, -1],
    [  0,  3, -1,  8],
], dtype=float)
b = np.array([6, 25, -11, 15], dtype=float)
# Точное решение (известно заранее): x = [1, 2, -1, 1]
x_exact = np.array([1.0, 2.0, -1.0, 1.0])
print("Матрица A:")
print(A)
print("\nПроверка диагонального преобладания:")
for i in range(len(A)):
    diag = abs(A[i, i])
    off = np.sum(np.abs(A[i])) - diag
    print(f"  строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, "
          f"сумма остальных = {off:.1f}, "
          f"{'OK' if diag > off else 'ПЛОХО'}")
# ── Запуск ─────────────────────────────────────────────────
x, journal, status = jacobi(A, b, eps=1e-10, max_iter=1000)
print(f"\nСтатус: {status}")
print(f"Итераций: {len(journal)}")
print(f"Решение: {np.round(x, 10)}")
print(f"Точное: {x_exact}")
print(f"Ошибка: {np.linalg.norm(x - x_exact):.3e}")
print(f"Невязка: {np.linalg.norm(A @ x - b):.3e}")
# ── Проверка через NumPy ───────────────────────────────────
x_np = np.linalg.solve(A, b)
print(f"Numpy: {np.round(x_np, 10)}")
print(f"Совпадает: {np.allclose(x, x_np, atol=1e-8)}")
# ── График ─────────────────────────────────────────────────
plot_convergence(journal)