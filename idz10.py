import numpy as np

def student():
    print("\033[35m")
    print("Студент: Каримов")
    print("Номер задачи: 10")
    print("\033[0m")

student()

f = lambda x, y: (y + x) ** 2
exact = lambda x: np.tan(x) - x

x0, y0, a, b, h = 0.0, 0.0, 0.0, 1.0, 0.1
n = round((b - a) / h)
x = a + h * np.arange(n + 1)
def euler(f, y0):
    y = [y0]
    for i in range(n):
        y.append(y[i] + h * f(x[i], y[i]))
    return np.array(y)






def euler_uluch(f, y0):
    y = [y0]
    for i in range(n):
        k = f(x[i], y[i])
        y.append(y[i] + h * f(x[i] + h / 2, y[i] + h / 2 * k))
    return np.array(y)


def rung4(f, y0):
    y = [y0]
    for i in range(n):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(x[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(x[i] + h, y[i] + h * k3)
        y.append(y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(y)


ye = exact(x)
y1, y2, y3 = euler(f, y0), euler_uluch(f, y0), rung4(f, y0)


print(f"{'x':>4} {'Точное':>10} {'Эйлер':>10} {'Эйлер ул.':>10} {'РК-4':>10}")
for i in range(n + 1):
    print(f"{x[i]:4.1f} {ye[i]:10.6f} {y1[i]:10.6f} {y2[i]:10.6f} {y3[i]:10.6f}")

print("\nМакс погрешноости:")
print(f"Эйлер:               {np.max(np.abs(y1 - ye)):.6f}")
print(f"Улучшенный Эйлер:    {np.max(np.abs(y2 - ye)):.6f}")
print(f"Рунге-Кутта 4:       {np.max(np.abs(y3 - ye)):.8f}")