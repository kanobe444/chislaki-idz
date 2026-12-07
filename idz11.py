import numpy as np

def student():
    print("\033[35m")
    print("Студент: Каримов")
    print("Номер задачи: 11")
    print("\033[0m")

student()

a, b, h = 1.0, 2.0, 0.1
n = round((b - a) / h)
x = a + h * np.arange(n + 1)

p = lambda x: -(2 * x + 1) / x
q = lambda x: (x + 1) / x
exact = lambda x: np.exp(x) * x ** 2

alpha = 3 * np.e  


A = np.zeros(n + 1)
B = np.zeros(n + 1)
C = np.zeros(n + 1)
D = np.zeros(n + 1)

for i in range(n + 1):
    A[i] = 1 / h ** 2 - p(x[i]) / (2 * h)
    B[i] = -2 / h ** 2 + q(x[i])
    C[i] = 1 / h ** 2 + p(x[i]) / (2 * h)

# левая граница
C[0] += A[0]
D[0] = 2 * h * alpha * A[0]
A[0] = 0

# правая
B[n] += 4 * h * C[n]
A[n] += C[n]
C[n] = 0


def tomas(a, b, c, d):
    m = len(d)
    al, be = np.zeros(m), np.zeros(m)
    al[0], be[0] = -c[0] / b[0], d[0] / b[0]
    for i in range(1, m):
        den = b[i] + a[i] * al[i - 1]
        al[i] = -c[i] / den
        be[i] = (d[i] - a[i] * be[i - 1]) / den
    y = np.zeros(m)
    y[-1] = be[-1]
    for i in range(m - 2, -1, -1):
        y[i] = al[i] * y[i + 1] + be[i]
    return y













y = tomas(A, B, C, D)
ye = exact(x)
print(f"{'x':>4} {'Точное':>12} {'Числ':>12} {'Погрешн':>10}")
for i in range(n + 1):
    print(f"{x[i]:4.1f} {ye[i]:12.6f} {y[i]:12.6f} {abs(y[i] - ye[i]):10.6f}")
print(f"\nМакс погрешность: {np.max(np.abs(y - ye)):.6f}")