import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Константы для преобразования единиц
nm_to_m = 1e-9  # Нанометр в метры
eV_to_J = 1.602e-19  # Электронвольт в джоули
ps_to_s = 1e-12  # Пикосекунда в секунды
global Shag

def main():
    global ani  # Добавьте это
    # Параметры системы
    N = 100
    r0 = 0.382 * nm_to_m  # Радиус атома в метрах
    L = r0 * 30
    Lx = L  # Ширина области в метрах
    Ly = L  # Высота области в метрах
    dt = 0.05 * ps_to_s  # Шаг по времени в секундах
    global Shag
    Shag = 0
    T = 300  # Температура в Кельвинах
    k = 1.38e-23  # постоянная Больцмана в Дж/К

    x, y, vx, vy = initial(N, Lx, Ly, dt, k, T)

    # Вывод начальных координат атомов
    print("Начальные координаты атомов:")
    for i in range(N):
        print(f"Атом {i + 1}: x = {x[i]/nm_to_m:.2f} нм, y = {y[i]/nm_to_m:.2f} нм")

    ax_acc = np.zeros(N)  # Массив ускорений
    ay_acc = np.zeros(N)  # Массив ускорений

    # Словарь для хранения энергий и давления
    energies = {
        'kinetic': [],
        'potential': [],
        'total': [],
        'temperature': [],  # Добавляем список для хранения температур
        'pressure': []  # Добавляем список для хранения давления
    }

    fig, (ax_plot, ax_energy) = plt.subplots(1, 2, figsize=(12, 5))  # Создаем график

    ax_plot.set_xlim(0, Lx / nm_to_m)  # Преобразуем в нм для графика
    ax_plot.set_ylim(0, Ly / nm_to_m)  # Преобразуем в нм для графика
    ax_plot.set_title('Анимация движения атомов')
    ax_plot.set_xlabel('Размер ячейки, нм')
    ax_plot.set_ylabel('Размер ячейки, нм')

    # Устанавливаем одинаковый масштаб для обоих осей
    ax_plot.set_aspect('equal', adjustable='box')

    # Создаем круги для атомов
    circles = [plt.Circle((x[i] / nm_to_m, y[i] / nm_to_m), r0 / (2 * nm_to_m), color='blue') for i in range(N)]
    for circle in circles:
        ax_plot.add_artist(circle)

    ani = FuncAnimation(fig, update, fargs=(x, y, vx, vy, ax_acc, ay_acc, N, Lx, Ly, dt, circles, energies, ax_energy, k, T), frames=200, interval=50)

    plt.tight_layout()
    plt.show()


def initial(N, Lx, Ly, dt, k, T):
    m = 6.7e-26  # Масса в кг
    vmax = np.sqrt(2 * k * T / m)  # Максимальная скорость в м/с
    pos_row = Ly / int(np.round(np.sqrt(N)))
    pos_col = Lx / int(np.round(np.sqrt(N)))
    x = np.zeros(N)
    y = np.zeros(N)
    vx = np.zeros(N)
    vy = np.zeros(N)

    i = 0
    for row in range(1, int(np.round(np.sqrt(N))) + 1):
        for col in range(1, int(np.round(np.sqrt(N + 1))) + 1):
            i += 1
            x[i - 1] = pos_col * (col - 0.5)
            y[i - 1] = pos_row * (row - 0.5)
            vx[i - 1] = vmax * (2 * np.random.rand() - 1)
            vy[i - 1] = vmax * (2 * np.random.rand() - 1)

    vxcum = np.sum(vx) / N
    vycum = np.sum(vy) / N

    vx -= vxcum
    vy -= vycum

    return x, y, vx, vy


def update(frame, x, y, vx, vy, ax, ay, N, Lx, Ly, dt, circles, energies, ax_energy, k, T):
    global Shag
    Shag += 1
    
    # Остановка анимации на 6000 шаге
    if Shag >= 6000:
        #plt.title('Расчет остановлен на шаге 6000')  # Изменяем заголовок графика
        ani.event_source.stop()  # Остановить анимацию
        return circles  # Вернуть круги, чтобы избежать ошибок

    xflux = 0  # Инициализация xflux в функции update
    yflux = 0  # Инициализация yflux в функции update
    ke, pe, xflux, yflux = Verlet(x, y, vx, vy, ax, ay, N, Lx, Ly, dt, Shag, k, T, xflux, yflux)
    ke = ke / eV_to_J  # Преобразуем в эВ для графика
    pe = pe / eV_to_J  # Преобразуем в эВ для графика
    total_energy = ke + pe

    # Сохраняем значения энергий
    energies['kinetic'].append(ke)
    energies['potential'].append(pe)
    energies['total'].append(total_energy)

    temperature = 0
    pressure = 0

    # Рассчитываем температуру и давление после m шага
    m = 2000
    k_ev = 8.617333262e-5  # постоянная Больцмана в эВ/К
    if len(energies['kinetic']) > m:
        temperature = (np.mean(energies['kinetic'][m:])) / (k_ev * N)  # Температура в Кельвинах
        energies['temperature'].append(temperature)

        # Рассчитываем давление
        DavlenV = Lx * Ly * ((xflux / (2 * Lx)) + (yflux / (2 * Ly))) / (dt)
        energies['pressure'].append(DavlenV)  # Сохраняем давление в список
        pressure = np.mean(energies['pressure'])

    # Обновляем круги атомов
    for i in range(N):
        circles[i].center = (x[i] / nm_to_m, y[i] / nm_to_m)  # Преобразуем в нм для графика

    # Обновляем график энергии
    ax_energy.clear()
    ax_energy.set_title('Энергия атомов')
    ax_energy.set_xlabel('Шаги')
    ax_energy.set_ylabel('Энергия (эВ)')

    steps = np.arange(len(energies['kinetic']))
    ax_energy.plot(steps, energies['kinetic'], label='Кинетическая энергия', color='blue')  # Добавлен маркер
    ax_energy.plot(steps, energies['potential'], label='Потенциальная энергия', color='orange')  # Добавлен маркер
    ax_energy.plot(steps, energies['total'], label='Полная энергия', color='green')  # Добавлен маркер

    ax_energy.legend()
    ax_energy.set_xlim(0, len(energies['kinetic']))

    # Установка пределов по оси Y в зависимости от энергии
    min_energy = min(min(energies['kinetic'], default=0), min(energies['potential'], default=0), min(energies['total'], default=0))
    max_energy = max(max(energies['kinetic'], default=0), max(energies['potential'], default=0), max(energies['total'], default=0))

    # Установка пределов с небольшим запасом
    ax_energy.set_ylim(min_energy - 0.25, max_energy + 0.25)

    # Вывод температуры и давления на график
    ax_energy.text(0.05, 0.95, f'Т = {temperature:.2f} K', transform=ax_energy.transAxes, fontsize=10, verticalalignment='top')
    ax_energy.text(0.05, 0.85, f'PV = {pressure:.2e} Па·м', transform=ax_energy.transAxes, fontsize=10, verticalalignment='top')

    return circles



def Verlet(x, y, vx, vy, ax, ay, N, Lx, Ly, dt, Shag, k, T, xflux, yflux):
    m = 6.7e-26  # Масса в кг
    dt2 = dt * dt

    for i in range(N):
        xnew = x[i] + vx[i] * dt + 0.5 * ax[i] * dt2
        ynew = y[i] + vy[i] * dt + 0.5 * ay[i] * dt2
        px = vx[i] * m
        py = vy[i] * m
        x[i], y[i], xflux, yflux = periodic(xnew, ynew, Lx, Ly, px, py, xflux, yflux)

    for i in range(N):
        vx[i] += 0.5 * ax[i] * dt
        vy[i] += 0.5 * ay[i] * dt

    ax, ay, pe = accel(x, y, N, Lx, Ly)

    for i in range(N):
        vx[i] += 0.5 * ax[i] * dt
        vy[i] += 0.5 * ay[i] * dt

    ke = 0.5 * np.sum(vx**2 + vy**2) * m  # Кинетическая энергия в Дж
    return ke, pe, xflux, yflux


def periodic(xtemp, ytemp, Lx, Ly, px, py, xflux, yflux):
    if xtemp < 0:
        xtemp += Lx
        xflux -= px
    if xtemp > Lx:
        xtemp -= Lx
        xflux += px
    if ytemp < 0:
        ytemp += Ly
        yflux -= py
    if ytemp > Ly:
        ytemp -= Ly
        yflux += py
    return xtemp, ytemp, xflux, yflux


def accel(x, y, N, Lx, Ly):
    ax = np.zeros(N)
    ay = np.zeros(N)
    pe = 0.0
    m = 6.7e-26  # Масса в кг
    for i in range(N - 1):
        for j in range(i + 1, N):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            dx, dy = separation(dx, dy, Lx, Ly)
            r = np.sqrt(dx**2 + dy**2)
            force, potential = f(r)
            ax[i] += force * dx / (r * m)
            ay[i] += force * dy / (r * m)
            ax[j] -= force * dx / (r * m)
            ay[j] -= force * dy / (r * m)
            pe += potential

    return ax, ay, pe


def separation(dx, dy, Lx, Ly):
    if abs(dx) > 0.5 * Lx:
        dx -= np.sign(dx) * Lx
    if abs(dy) > 0.5 * Ly:
        dy -= np.sign(dy) * Ly
    return dx, dy

def f(r):
    D = 0.0103 * eV_to_J  # Параметр эпсилон для потенциала Леннарда-Джонса в Дж
    r0 = 0.382 * nm_to_m  # Радиус атома в метрах
    ri = r0 / r
    ri3 = ri ** 3
    ri6 = ri3 ** 2
    g = D * 24 * ri * ri6 * (2 * ri6 - 1)
    force = g / r
    potential = D * 4 * ri6 * (ri6 - 1)

    return force, potential


if __name__ == "__main__":
    main()
