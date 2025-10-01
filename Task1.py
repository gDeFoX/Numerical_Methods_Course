import math


def f(x): #заданная функция в точке
    return math.cos(x) - x**3 + 2


def df(x): #производная функции в точке
    return -math.sin(x) - 3 * x**2
    
    
def e(x_min, x, x_plus): #функция оценки погрешности
    return abs((x_plus - x)/(1 - (x_plus - x)/(x - x_min)))



def newton(x, eps = 0.01): #функция решения методом Ньютона
    x_min = x
    fx = f(x_min)
    dfx = df(x_min)
    if dfx == 0:
        raise ValueError('Производная равна нулю')
    x = x_min - fx / dfx
    print(x)


    fx = f(x)
    dfx = df(x)
    if dfx == 0:
        raise ValueError('Производная равна нулю')
    x_plus = x - fx / dfx


    error = e(x_min, x, x_plus)
    print(x_plus, error)


    while error >= eps:
        x_min, x = x, x_plus
        fx = f(x)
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


def newton_easy(x, eps = 0.01): #функция решения урощённым методом Ньютона
    dfx = df(x)
    if dfx == 0:
        raise ValueError('Производная равна нулю')

    x_min = x
    x = x_min - f(x_min) / dfx
    print(x)
    x_plus = x - f(x) / dfx
    error = e(x_min, x, x_plus)
    print(x_plus, error)

    while (error >= eps):
        x_min, x = x, x_plus
        x_plus = x - f(x) / dfx
        error = e(x_min, x, x_plus)
        print(x_plus, error)
        if error < eps:
            break
    else:
        print(x_plus, error)


blisko = float(input('Задайте точку приближения\n'))
newton(blisko)
print('\n')
newton_easy(blisko)