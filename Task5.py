import pandas as pd
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

#данные
x = np.array([0.1, 1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1, 9.1, 10.1])
u = np.array([0.41, 0.46, -0.74, -1.43, -2.4, -2.94, -2.96, -4.16, -4.87, -4.48, -5.78])
delta = np.array([0.13, 0.13, 0.33, 0.29, 0.31, 0.18, 0.33, 0.24, 0.32, 0.23, 0.14])

N = len(x)
h = np.diff(x)

def gauss(A, b, eps=1e-10):
    A = A.copy()
    b = b.copy()
    n = len(b)

    for i in range(n):
        max_row = i + np.argmax(np.abs(A[i:, i]))
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]

        if abs(A[i, i]) < 1e-12:
            raise ValueError("Матрица вырожденная или почти вырожденная")

        for j in range(i+1, n):
            c = A[j, i] / A[i, i]
            A[j, i:] -= c * A[i, i:]
            b[j] -= c * b[i]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]

    return x

#кубический сплайн
C = np.zeros((N, N))
rhs = np.zeros(N)
C[0, 0] = C[-1, -1] = 1.0

for i in range(1, N-1):
    C[i, i-1] = h[i-1]/6
    C[i, i] = (h[i-1] + h[i])/3
    C[i, i+1] = h[i]/6
    rhs[i] = (u[i+1]-u[i])/h[i] - (u[i]-u[i-1])/h[i-1]

M = gauss(C, rhs)

a = u[:-1]
b = (u[1:] - u[:-1])/h - h*(2*M[:-1] + M[1:])/6
c = M[:-1]/2
d = (M[1:] - M[:-1])/(6*h)

def spline(xx):
    xx = np.asarray(xx)
    S = np.zeros_like(xx)
    for i in range(N-1):
        mask = (xx >= x[i]) & (xx <= x[i+1])
        dx = xx[mask] - x[i]
        S[mask] = a[i] + b[i]*dx + c[i]*dx**2 + d[i]*dx**3
    return S

#полином Ньютона
def divided_diff(x, u):
    n = len(u)
    coef = np.zeros((n, n))
    coef[:,0] = u
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1])/(x[i+j] - x[i])
    return coef[0, :]

def newton_poly(coef, x_data, xx):
    xx = np.asarray(xx)
    result = np.zeros_like(xx) + coef[0]
    for i in range(1, len(coef)):
        term = coef[i]
        for j in range(i):
            term *= (xx - x_data[j])
        result += term
    return result

def vandermonde_loop(x, k):
    x = np.asarray(x, dtype=float)
    n = len(x)
    V = np.empty((n, k+1), dtype=float)
    V[:,0] = 1.0
    for j in range(1, k+1):
        V[:,j] = V[:,j-1] * x
    return V

def fit_poly(x, u, k, sigma=None):
    V = vandermonde_loop(x, k)
    if sigma is None:
        A = V.T @ V
        b = V.T @ u
    else:
        W = np.diag(1.0 / sigma**2)
        A = V.T @ W @ V
        b = V.T @ W @ u
    return gauss(A, b)

def poly_val(alpha, xx):
    p = np.zeros_like(xx)
    for c in reversed(alpha):
        p = p * xx + c
    return p

def mse(y, y_hat):
    return np.mean((y - y_hat)**2)

def chi2(y, y_hat, sigma):
    return np.sum(((y - y_hat)/sigma)**2)

def bic(n, k_params, rss):
    return k_params*np.log(n) + n*np.log(rss/n)

#поиск оптимального K
results = []
max_k = N - 1

for k in range(1, max_k + 1):
    alpha_k = fit_poly(x, u, k, sigma=delta)
    y_hat = poly_val(alpha_k, x)

    mse_k = mse(u, y_hat)
    chi2_k = chi2(u, y_hat, delta)
    chi2R_k = chi2_k / (N - k - 1) if (N - k -1) > 0 else np.nan
    bic_k = bic(N, k+1, chi2_k)

    results.append({
        'K': int(k),
        'MSE': mse_k,
        'chi2': chi2_k,
        'chi2 reduced': chi2R_k,
        'BIC': bic_k
    })

res = pd.DataFrame(results)
K_opt = int(res[res['chi2 reduced'] < 1].sort_values('K').iloc[0]['K'])
alpha_opt = fit_poly(x, u, K_opt, sigma=delta)

#вывод результатов
print("выражение для кубического сплайна на каждом интервале:")
for i in range(N-1):
    expr = f"S_{i+1}(x) = {a[i]:.4f} + ({b[i]:+.4f})(x - {x[i]:.1f}) + ({c[i]:+.4f})(x - {x[i]:.1f})² + ({d[i]:+.4f})(x - {x[i]:.1f})³"
    print(expr)

print("\nаппроксимирующий полином:")
coeffs = alpha_opt
poly_str = "P(x) = " + " + ".join([f"{coeff:+.4f}x^{i}" for i, coeff in enumerate(coeffs)])
print(poly_str)

mse_val = res[res['K'] == K_opt]['MSE'].values[0]
print(f"\nсреднеквадратичная ошибка: {mse_val:.4f}")

print("\nинтерполяционный полином Ньютона:")
print("P(x) = ", end="")

n = len(x)
F = np.zeros((n, n))
F[:, 0] = u

for j in range(1, n):
    for i in range(n - j):
        F[i, j] = (F[i+1, j-1] - F[i, j-1]) / (x[i+j] - x[i])
coef_newton = F[0, :]

for j in range(n):
    if j == 0:
        print(f"{F[0, j]:+.4f}", end="")
    else:
        print(f" + \n{F[0, j]:+.4f} * ", end="")
        for i in range(j):
            print(f"(x - {x[i]:.1f})", end="")
print()

# Построение графиков
xx = np.linspace(x.min(), x.max(), 1000)

plt.figure(figsize=(14, 8))
plt.errorbar(x, u, yerr=delta, fmt='ro', label='Заданные данные', markersize=6, capsize=4)
plt.plot(xx, spline(xx), 'b-', lw=2, label='Кубический сплайн')
plt.plot(xx, poly_val(alpha_opt, xx), 'g--', lw=2, label=f'Аппроксимация (K={K_opt})')
plt.plot(xx, newton_poly(coef_newton, x, xx), 'm-.', lw=2, label='Интерполяционный полином Ньютона')

plt.title('сравнение методов интерполяции и аппроксимации', fontsize=14)
plt.xlabel('x', fontsize=12)
plt.ylabel('u(x)', fontsize=12)
plt.grid(linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
