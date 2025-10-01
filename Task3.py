import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial


def f(x):  #исходная функция
    return 3 * (np.log(x) ** 2) - 3


def M(n): #максимум n-ой производной на отрезке [0.5, 10.5]
    for i in range(0, 11):
         sign = (-1) ** n
         chisl = 6 * factorial(n-1) * (1 - np.log(i + 0.5) - (n-1))
         znam = (i + 0.5) ** n
         if (chisl / znam) > abs(sign):
             sign *= (chisl / znam)
    return sign


def apriori_error(n, x_f, nodes):  #априорная оценка погрешности
    Max = M(n)
    product = np.prod([x_f - xi for xi in nodes])
    error = (Max / factorial(n + 1)) * abs(product)
    return error


#равномерная сетка с шагом 1
a, b = 0.5, 10.5
step = 1
x_koord = np.arange(a, b + step, step)
y_koord = f(x_koord)

#сортировка узлов по близости к x_f=3.1
x_f = 3.1
sorted_nodes = sorted(x_koord, key=lambda xi: abs(xi - x_f))


def diff(x, y):  #вычисление разделённых разностей
    n = len(x)
    coef = np.zeros((n, n))
    coef[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x[i+j] - x[i])
    return coef[0, :]


def newton_poly(coef, x_data, x):  #вычисление полинома Ньютона
    result = coef[0]
    for i in range(1, len(coef)):
        term = coef[i]
        for j in range(i):
            term *= (x - x_data[j])
        result += term
    return result


#определение оптимального числа узлов
error_est_1 = 10000000
optimal_n = 0

for n in range(1, len(sorted_nodes)):
    current_nodes = sorted_nodes[:n+1]
    error_est = abs(apriori_error(n, x_f, current_nodes))
    print(f"n={n}, оценка погрешности: {error_est:.5f}")

    if (error_est < error_est_1) and (error_est_1 > 0.1):
        optimal_n = n
        error_est_1 = error_est
    else: #для наглядности
        continue

selected_nodes = sorted_nodes[:optimal_n+1]
selected_y = f(selected_nodes)

#построение полинома и расчет ошибки
coef = diff(selected_nodes, selected_y)
y_interp = newton_poly(coef, selected_nodes, x_f)
y_f = f(x_f)
exact_error = abs(y_interp - y_f)

x_plot = np.linspace(a, b, 400)
y_poly = [newton_poly(coef, selected_nodes, x) for x in x_plot]
y_true = f(x_plot)

plt.figure(figsize=(10, 6))
plt.plot(x_plot, y_true, label='f(x) = 1.5 ln(x) - 3', color='blue')
plt.plot(x_plot, y_poly, '--', label=f'Полином Ньютона (n={optimal_n})', color='red')
plt.scatter(selected_nodes, selected_y, color='green', zorder=5, label='Использованные узлы')
plt.scatter([x_f], [y_f], color='purple', s=100, label='x=3.1', marker='x')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.title(f'Интерполяция в точке x=3.1 (n={optimal_n})')
plt.show()

print(f"\nоптимальное число узлов: {optimal_n + 1}")
print(f"значение функции в x = 3.1: {y_f:.5f}")
print(f"интерполированное значение: {y_interp:.5f}")
print(f"априорная оценка погрешности: {abs(apriori_error(optimal_n, x_f, selected_nodes)):.5f}")
print(f"точная ошибка: {exact_error:.5f}")
