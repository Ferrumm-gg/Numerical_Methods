import numpy as np

def print_augmented(A, b, title=""):
    if title:
        print(f"\n{title}")
    for i in range(len(A)):
        row = " ".join(f"{A[i][j]:8.4f}" for j in range(len(A)))
        print(f"[ {row} | {b[i]:8.4f} ]")

def gauss_no_pivot(A, b, verbose=True, eps=1e-12):
    A = [list(map(float, row)) for row in A]
    b = list(map(float, b))
    n = len(A)
    if verbose:
        print_augmented(A, b, "Без выбора элемента")
    for k in range(n):
        if abs(A[k][k]) < eps:
            raise ValueError("Нулевой диагональный элемент")
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print_augmented(A, b, f"Шаг {k+1}: R{i+1} = R{i+1} - ({factor:.4f}) * R{k+1}")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
    return x

def gauss_pivot(A, b, verbose=True, eps=1e-12):
    A = [list(map(float, row)) for row in A]
    b = list(map(float, b))
    n = len(A)
    swaps = 0
    if verbose:
        print_augmented(A, b, "С выбором элемента")
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        if abs(A[pivot][k]) < eps:
            raise ValueError("Матрица вырождена")
        if pivot != k:
            A[k], A[pivot] = A[pivot], A[k]
            b[k], b[pivot] = b[pivot], b[k]
            swaps += 1
            if verbose:
                print_augmented(A, b, f"Шаг {k+1}: смена строки {k+1} и {pivot+1}")
        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print_augmented(A, b, f"Шаг {k+1}: R{i+1} = R{i+1} - ({factor:.4f}) * R{k+1}")
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
    return x, swaps

A = [
    [1, 2, 3, 4],
    [2, 3, 4, 1],
    [3, 4, 1, 2],
    [4, 1, 2, 3]
]
b = [30, 25, 24, 27]

x_no_piv = gauss_no_pivot(A, b, verbose=True)
x_piv, swaps = gauss_pivot(A, b, verbose=True)
x_np = np.linalg.solve(np.array(A, dtype=float), np.array(b, dtype=float))

print(f"\nКоличество перестановок строк (pivoting): {swaps}")