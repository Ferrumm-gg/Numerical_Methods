import numpy as np
import matplotlib.pyplot as plt

def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    diag = np.diag(A)
    journal = []
    prev_residual = None

    for k in range(1, max_iter + 1):
        x_new = (b - A @ x + diag * x) / diag
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)
        journal.append({"iter": k, "residual": residual, "step": step})
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual
        if step < eps or residual < eps:
            return x_new, journal, "ok"
        x = x_new
    return x, journal, "max_iter"

b = np.array([6, 25, -11], dtype=float)
matrices = {
    "A1": np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float),
    "A2": np.array([[5, -1, 2], [-1, 6, -1], [2, -1, 5]], dtype=float),
    "A3": np.array([[3, -1, 2], [-1, 4, -1], [2, -1, 3]], dtype=float),
}

plt.figure(figsize=(9, 5))
for (name, A), color in zip(matrices.items(), ["steelblue", "darkorange", "crimson"]):
    # 1. Проверка диагонального преобладания
    dom = all(abs(A[i, i]) > np.sum(np.abs(A[i])) - abs(A[i, i]) for i in range(len(A)))
    
    # 2. Запуск метода Якоби
    x, journal, status = jacobi(A, b, eps=1e-10)
    
    # 4. Спектральный радиус и 5. Теоретическая оценка
    B_J = np.eye(len(A)) - np.linalg.inv(np.diag(np.diag(A))) @ A
    rho = np.max(np.abs(np.linalg.eigvals(B_J)))
    k_est = np.log(1e-10) / np.log(rho)
    
    print(f"{name}: доминирование={dom}, статус={status}, итераций={len(journal)}, "
          f"rho={rho:.4f}, оценка={k_est:.1f}")
    
    plt.semilogy([r["iter"] for r in journal], [r["residual"] for r in journal],
                 label=f"{name} (rho={rho:.3f})", color=color, lw=2)

plt.xlabel("Итерация")
plt.ylabel(r"$\|Ax^{(k)} - b\|$")
plt.title("Невязка метода Якоби для A1, A2, A3")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()