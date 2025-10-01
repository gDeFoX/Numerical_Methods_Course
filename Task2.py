import numpy as np


def zeidel(A, b, predel=100):
    #проверка диагонального преобладания и поиск q
    q = 0
    for i in range(len(A)):
        stroka = A[i]
        diag = abs(stroka[i])
        summa = sum(abs(stroka[j]) for j in range(len(stroka)) if j != i)
        q = max(q, summa / diag)
        if (diag < summa) or (q > 1):
            return print('Метод не сходится')
    print('Проверка на сходимость пройдена')


    #исполнение метода Зейделя
    n = len(A)
    x = np.zeros(n)  #начальное приближение задаётся нулевой матрицей
    error = float(input('Задайте погрешность\n'))
        
    
    for iteratia in range(predel):
        x_new = np.copy(x)
        for i in range(n):
            sum1 = np.dot(A[i, :i], x_new[:i])
            sum2 = np.dot(A[i, i+1:], x_new[i+1:])
            x_new[i] = (b[i] - sum1 - sum2) / A[i, i]
        
        delta = np.max(np.abs(x_new - x))
        e = q / (1 - q) * delta if q < 1 else delta
        print(f'{iteratia + 1}: x = {x_new}, погрешность = {e}')
      
        if e < error:
            print(f'Точность {error} достигнура на {iteratia + 1} итерации')
            print(np.round(x_new, 2))
            return
        
        x = x_new
    
    print(f'Достигнуто максимальное число итераций ({predel})')
    print(x)

#исходная система уравнений
A = np.array([
    [7.0, 0.5, 15.2, -2.5],
    [1.6, -11.5, -2.1, 1.1],
    [-16.3, 3.8, -3.3, 5.4],
    [-2.0, -0.8, -8.2, 19.0]
], dtype=float)

b = np.array([200.49, -82.34, -29.93, 188.82], dtype=float)


#система уравнений с диагональным преобладанием
A = np.array([
    [-16.3, 3.8, -3.3, 5.4],
    [1.6, -11.5, -2.1, 1.1],
    [7.0, 0.5, 15.2, -2.5],
    [-2.0, -0.8, -8.2, 19.0]
], dtype=float)

b = np.array([-29.93, -82.34, 200.49, 188.82], dtype=float)


zeidel(A, b)
