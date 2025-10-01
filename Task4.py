import numpy as np
import matplotlib.pyplot as plt

def u(x): #заданная функция
    return -np.log10(-3 / x) + (2 * x)**3 + 8.5


def df(x): #производная функции в точке
    return (24 * x ** 2 - 1 / (x * np.log10(10)))


def e(x_min, x, x_plus): #функция оценки погрешности для классического метода Ньютона
    return abs((x_plus - x)/(1 - (x_plus - x)/(x - x_min)))


def newton(x, eps = 0.02): #функция решения методом Ньютона
    x_min = x
    fx = u(x_min)
    dfx = df(x_min)
    if dfx == 0:
        raise ValueError('Производная равна нулю')
    x = x_min - fx / dfx
    print(x)
    fx = u(x)
    dfx = df(x)
    if dfx == 0:
        raise ValueError('Производная равна нулю')
    x_plus = x - fx / dfx
    error = e(x_min, x, x_plus)
    print(x_plus, error)
    while error >= eps:
        x_min, x = x, x_plus
        fx = u(x)
        dfx = df(x)
        if dfx == 0:
            raise ValueError('Производная равна нулю')
            break
        x_plus = x - fx / dfx
        error = e(x_min, x, x_plus)
        print(x_plus, error)
        if error < eps:
            break
    else:
        print(x_plus, error)
    return x_plus


#создание равномерной сетки
a, b = -10, -0.5
step = 0.5
x_koord = np.arange(a, b + step, step)
u_koord = u(x_koord)

#сортировка узлов по близости u к 0
sorted_indices = np.argsort(np.abs(u_koord))
sorted_u = u_koord[sorted_indices]
sorted_x = x_koord[sorted_indices]


def divided_diff(u, x): #функция вычисления разностей
    n = len(u)
    coef = np.zeros((n, n))
    coef[:,0] = x
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (u[i+j] - u[i])
    return coef[0, :]


def newton_interpolation(coef, u_nodes, u_val): #функция вычисления полинома Ньютона
    result = coef[0]
    product = 1
    for i in range(1, len(coef)):
        product *= (u_val - u_nodes[i-1])
        result += coef[i] * product
    return result

#определение оптимального числа узлов на основе апостериорной оценки
optimal_n = 0
min_error = np.inf
best_estimate = None

for n in range(1, len(sorted_u)):
    current_u = sorted_u[:n+1]
    current_x = sorted_x[:n+1]
    if len(current_u) < 2:
        continue

    #вычисление коэффициентов полинома
    coef = divided_diff(current_u, current_x)
    #интерполяция в точке u=0
    x_interp = newton_interpolation(coef, current_u, 0)

    #апостериорная оценка погрешности
    error_estimate = abs(coef[-1] * np.prod([0 - u_i for u_i in current_u[:-1]]))
    print(f"n={n}, оценка погрешности: {error_estimate:.5f}")

    if (error_estimate < min_error) and (min_error >= 0.02):
        min_error = error_estimate
        optimal_n = n
        best_estimate = x_interp
    else:
        continue #для наглядности

#построение полинома с оптимальным числом узлов
selected_u = sorted_u[:optimal_n+1]
selected_x = sorted_x[:optimal_n+1]
coef = divided_diff(selected_u, selected_x)
x_zero = newton_interpolation(coef, selected_u, 0)
fig, (ax1) = plt.subplots(1, figsize=(18, 9))
x_plot = np.linspace(a, b, 400)
u_plot = u(x_plot)
ax1.plot(x_plot, u_plot, label='u(x) = -log₁₀(-3/x) + (2x)³ + 8.5', color='blue')
ax1.scatter(sorted_x[:optimal_n+1], sorted_u[:optimal_n+1], color='red', label='Исходные узлы')
ax1.scatter([x_zero], [0], color='green', s=100, label=f'Найденный корень: x={x_zero:.3f}', marker='x')
ax1.axhline(0, color='black', linestyle='--', linewidth=0.7)
ax1.set_xlabel('x')
ax1.set_ylabel('u(x)')
ax1.set_title('Исходная функция и найденный корень')
ax1.legend()
ax1.grid(True)
u_range = np.linspace(min(selected_u), max(selected_u), 100)
x_poly = [newton_interpolation(coef, selected_u, u_val) for u_val in u_range]
ax1.plot(x_poly, u_range, '--', color='yellow', label='Полином Ньютона')

plt.tight_layout()
plt.show()

#сравнение с классическим методом Ньютона, заданной в точке -5
exact_error = abs(newton(-5) - x_zero)

print(f"\nоптимальное число узлов: {optimal_n + 1}")
print(f"интерполированное значение x(0): {x_zero:.5f}")
print(f"апостериорная оценка погрешности: {min_error:.5f}")
print(f"оценка точной ошибки: {exact_error:.5f}")
