import numpy as np

def gauss_solve(A, b, pivoting=True, verbose=True):
    """
    Решение СЛАУ Ax = b методом Гаусса.
    pivoting: True - с частичным выбором ведущего элемента, False - без выбора.
    verbose: True - выводить этапы преобразования.
    """
    n = len(b)
    # Формируем расширенную матрицу [A | b]
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    swaps = 0
    
    if verbose:
        print(f"\n--- Метод Гаусса ({'с pivoting' if pivoting else 'без pivoting'}) ---")
        print("Начальная расширенная матрица [A | b]:")
        print(np.round(M, 4))
        
    # Прямой ход
    for k in range(n - 1):
        if pivoting:
            # Ищем индекс максимального по модулю элемента в k-м столбце (ниже диагонали)
            max_row = np.argmax(np.abs(M[k:, k])) + k
            if max_row != k:
                M[[k, max_row]] = M[[max_row, k]]
                swaps += 1
                if verbose:
                    print(f"\nШаг {k+1}: Перестановка строк {k+1} и {max_row+1} (ведущий элемент = {M[k, k]:.4f})")
                    print(np.round(M, 4))
                    
        if np.isclose(M[k, k], 0.0):
            raise ValueError(f"Нулевой ведущий элемент на шаге {k+1}!")
            
        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
            
        if verbose:
            print(f"\nШаг {k+1}: Обнуление элементов под главной диагональю в столбце {k+1}:")
            print(np.round(M, 4))
            
    # Обратный ход
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - np.dot(M[i, i+1:n], x[i+1:n])) / M[i, i]
        
    if verbose:
        print("\nНайденное решение x:", np.round(x, 6))
        print(f"Количество перестановок строк: {swaps}")
        
    return x, swaps

def check_diagonal_dominance(A):
    """Проверка строгого диагонального преобладания по строкам: |a_ii| > sum_{j!=i} |a_ij|"""
    n = A.shape[0]
    for i in range(n):
        diag = abs(A[i, i])
        off_diag = sum(abs(A[i, j]) for j in range(n) if j != i)
        if diag <= off_diag:
            return False
    return True

# ==========================================
# ЗАДАЧА 1
# ==========================================
print("==================== ЗАДАЧА 1 ====================")
A1 = np.array([2, 4, -2, 1, 3, 1, 3, 5, -3], dtype=float).reshape(3, 3)
b1 = np.array([2, 7, 1], dtype=float)

# Проверка свойств матрицы
det1 = np.linalg.det(A1)
rank1 = np.linalg.matrix_rank(A1)
cond1 = np.linalg.cond(A1)
print(f"det(A1) = {det1:.4f}, rank(A1) = {rank1}, cond(A1) = {cond1:.4f}")

# Решение обоими методами
x1_no_piv, swaps1_no = gauss_solve(A1, b1, pivoting=False, verbose=True)
x1_piv, swaps1_piv = gauss_solve(A1, b1, pivoting=True, verbose=True)

# Эталонное решение NumPy
x1_np = np.linalg.solve(A1, b1)
print("\nЭталонное решение numpy.linalg.solve:", x1_np)

# Проверка подстановкой (невязка Ax - b)
residual1 = np.dot(A1, x1_piv) - b1
print("Проверка подстановкой (A*x - b):", np.round(residual1, 10))


# ==========================================
# ЗАДАЧА 2
# ==========================================
print("\n==================== ЗАДАЧА 2 ====================")

A2_A = np.array([10, 2, 1, 1, 8, 2, 2, 1, 12], dtype=float).reshape(3, 3)
b2_A = np.array([13, 11, 15], dtype=float)

A2_B = np.array([1, 2, 10, 2, 8, 1, 12, 1, 2], dtype=float).reshape(3, 3)
b2_B = np.array([13, 11, 15], dtype=float)

for name, A, b in [("Система A", A2_A, b2_A), ("Система B", A2_B, b2_B)]:
    print(f"\n--- {name} ---")
    dom = check_diagonal_dominance(A)
    det = np.linalg.det(A)
    rank = np.linalg.matrix_rank(A)
    cond = np.linalg.cond(A)
    print(f"Диагональное преобладание: {'Да' if dom else 'Нет'}")
    print(f"det(A) = {det:.4f}, rank(A) = {rank}, cond(A) = {cond:.4f}")
    
    x_np = np.linalg.solve(A, b)
    x_no_piv, _ = gauss_solve(A, b, pivoting=False, verbose=(name=="Система B"))
    x_piv, _ = gauss_solve(A, b, pivoting=True, verbose=False)
    
    err_no_piv = np.linalg.norm(x_no_piv - x_np)
    err_piv = np.linalg.norm(x_piv - x_np)
    
    print(f"Эталон NumPy: {x_np}")
    print(f"Без pivoting: {x_no_piv} | Ошибка: {err_no_piv:.2e}")
    print(f"С pivoting:   {x_piv} | Ошибка: {err_piv:.2e}")