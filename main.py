import csv
import matplotlib.pyplot as plt
import math
import os


def data_load(filename):
    index=[]
    traffic=[]
    with open(filename, 'r', newline='', encoding='utf-8-sig') as file:
        reader=csv.DictReader(file)
        name_1, name_2 = reader.fieldnames
        for row in reader:
            index.append(int(row[name_1]))
            traffic.append(float(row[name_2]))
    return index, traffic


def fourier(traffic, k):
    N=len(traffic)
    a_0=2*sum(traffic)/N
    A=[0.0]*(k+1)
    a=[0.0]*(k+1)
    b=[0.0]*(k+1)
    A[0]=a_0
    a[0]=a_0
    for cur_k in range(1, k+1):
        sum_cos=0.0
        sum_sin=0.0
        for t in range(N):
            angle=2*math.pi*cur_k*t/N
            sum_cos+=traffic[t]*math.cos(angle)
            sum_sin+=traffic[t]*math.sin(angle)
        a[cur_k]=(2/N)*sum_cos
        b[cur_k]=(2/N)*sum_sin
        A[cur_k]=math.sqrt(a[cur_k]**2+b[cur_k]**2)
    return a_0, a, b, A


def find_anomalies(A, threshold_coefficient):
    amps=A[1:]
    average_amp=sum(amps)/len(amps)
    anomalies=[]
    for cur_k in range(1, len(A)):
        if A[cur_k]>average_amp*threshold_coefficient:
            anomalies.append((cur_k, A[cur_k]))
    return anomalies, average_amp


def complex_coefficients(a, b, k):
    c={}
    c[0]=complex(a[0]/2, 0.0)
    for cur_k in range(1, k+1):
        c[cur_k]=complex(a[cur_k]/2, -b[cur_k]/2)
        c[-cur_k]=complex(a[cur_k]/2, b[cur_k]/2)
    return c


def format_complex(value):
    if value.imag>=0:
        return f'{value.real} + {value.imag}i'
    return f'{value.real} - {abs(value.imag)}i'


def print_loran(c, k):
    print('\nРяд Лорана для первых пяти гармоник:')
    print(f'T(z) = {c[0].real}', end='')
    for cur_k in range(1, k+1):
        print(f' + ({format_complex(c[cur_k])}) * z^{cur_k}', end='')
        print(f' + ({format_complex(c[-cur_k])}) * z^(-{cur_k})', end='')
    print('\n')


def save_coefficients(c, a, b, A, filename, k):
    with open(filename, 'w', newline='', encoding='utf-8-sig') as file:
        writer=csv.writer(file)
        writer.writerow(['k', 'a_k', 'b_k', 'A_k', 'c_k', 'c_-k', '|c_k|', 'A_k / 2'])
        for cur_k in range(0, k+1):
            writer.writerow([
                cur_k,
                f'{a[cur_k]}',
                f'{b[cur_k]}',
                f'{A[cur_k]}',
                format_complex(c[cur_k]),
                format_complex(c[-cur_k]),
                f'{abs(c[cur_k])}',
                f'{A[cur_k]/2}'
            ])


def filter_parameters(N, k_anomaly, r):
    omega=2*math.pi*k_anomaly/N
    z0=complex(math.cos(omega), math.sin(omega))
    z0_conj=complex(math.cos(omega), -math.sin(omega))
    p0=r*z0
    p0_conj=r*complex(math.cos(omega), -math.sin(omega))
    return omega, z0, z0_conj, p0, p0_conj


def filter_transfer(z, z0, z0_conj, p0, p0_conj):
    numerator=(z-z0)*(z-z0_conj)
    denominator=(z-p0)*(z-p0_conj)
    return numerator/denominator


def dpf(signal):
    N=len(signal)
    result=[]
    for cur_k in range(N):
        sum_value=0j
        for t in range(N):
            angle=2*math.pi*cur_k*t/N
            sum_value+=signal[t]*complex(math.cos(angle), -math.sin(angle))
        result.append(sum_value)
    return result


def inverse_dpf(spectrum):
    N=len(spectrum)
    result=[]
    for t in range(N):
        sum_value=0j
        for cur_k in range(N):
            angle=2*math.pi*cur_k*t/N
            sum_value+=spectrum[cur_k]*complex(math.cos(angle), math.sin(angle))
        result.append((sum_value/N).real)
    return result


def plot_source(index, traffic, output_dir):
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(index, traffic, color='blue')
    ax.set_title('Исходный сетевой трафик')
    ax.set_xlabel('index')
    ax.set_ylabel('traffic (пакетов/с)')
    ax.grid(True)
    plt.savefig(os.path.join(output_dir, '01_source_traffic.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_roots(z0, z0_conj, p0, p0_conj, output_dir):
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    circle_x=[]
    circle_y=[]
    for t in range(361):
        angle=2*math.pi*t/360
        circle_x.append(math.cos(angle))
        circle_y.append(math.sin(angle))
    ax.plot(circle_x, circle_y, color='black', label='Единичная окружность')
    ax.scatter([z0.real, z0_conj.real], [z0.imag, z0_conj.imag],
               color='red', marker='o', s=80, label='Нули')
    ax.scatter([p0.real, p0_conj.real], [p0.imag, p0_conj.imag],
               color='blue', marker='x', s=90, label='Полюса')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set_title('Нули и полюса фильтра на комплексной плоскости')
    ax.set_xlabel('Re(z)')
    ax.set_ylabel('Im(z)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)
    ax.legend()
    plt.savefig(os.path.join(output_dir, '02_filter_roots.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_filter_response(A, H, output_dir):
    k_max=min(50, len(A)-1)
    response=[abs(H[cur_k]) for cur_k in range(k_max+1)]
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(range(1, k_max+1), A[1:k_max+1], label='До фильтрации')
    ax.plot(range(1, k_max+1), [A[cur_k]*response[cur_k] for cur_k in range(1, k_max+1)],
            label='После фильтрации')
    ax.set_title('Амплитуды гармоник до и после фильтрации')
    ax.set_xlabel('k (номер гармоники)')
    ax.set_ylabel('Амплитуда')
    ax.grid(True)
    ax.legend()
    plt.savefig(os.path.join(output_dir, '03_spectrum_before_after.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def comparison_source_and_filtered(index, traffic, filtered, output_dir):
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.plot(index, traffic, label='Исходный трафик')
    ax.plot(index, filtered, label='Трафик после фильтрации', linestyle='--')
    ax.set_title('Сравнение исходного и фильтрованного трафика')
    ax.set_xlabel('index')
    ax.set_ylabel('traffic (пакетов/с)')
    ax.legend()
    ax.grid(True)
    plt.savefig(os.path.join(output_dir, '04_traffic_comparison.png'), dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


def save_filtered_data(index, traffic, filtered, filename):
    with open(filename, 'w', newline='', encoding='utf-8-sig') as file:
        writer=csv.writer(file)
        writer.writerow(['index', 'traffic', 'filtered_traffic'])
        for t in range(len(index)):
            writer.writerow([index[t], f'{traffic[t]}', f'{filtered[t]}'])


def main():
    output_dir='results_task2'
    os.makedirs(output_dir, exist_ok=True)

    index, traffic=data_load('variant_08.csv')
    N=len(traffic)
    K=50
    r=0.989

    plot_source(index, traffic, output_dir)

    # Результаты первой компьютерной задачи.
    a_0, a, b, A=fourier(traffic, K)
    anomalies, average_amp=find_anomalies(A, 3)
    c=complex_coefficients(a, b, K)

    print(f'Количество измерений: N = {N}')
    print(f'Среднее значение трафика: {a_0/2} пакетов/с')
    print(f'Средняя амплитуда гармоник: {average_amp}')
    print(f'Порог аномалии: {3*average_amp}')
    print('\nАномальные гармоники из первой работы:')
    if anomalies:
        for cur_k, amp in anomalies:
            print(f'k = {cur_k}, A_k = {amp}')
    else:
        print('Аномальные пики не найдены')

    print('\nКомплексные коэффициенты для k = 0...5:')
    for cur_k in range(0, 6):
        print(f'c_{cur_k} = {format_complex(c[cur_k])}; |c_{cur_k}| = {abs(c[cur_k])}; A_{cur_k}/2 = {A[cur_k]/2}')
    print_loran(c, 5)

    save_coefficients(c, a, b, A, os.path.join(output_dir, 'task2_coefficients.csv'), K)

    # Для фильтра выбирается самая сильная аномальная гармоника.
    k_anomaly=max(anomalies, key=lambda item: item[1])[0]

    omega, z0, z0_conj, p0, p0_conj=filter_parameters(N, k_anomaly, r)

    print('\nПараметры фильтра:')
    print(f'Выбранная аномальная частота: k = {k_anomaly}')
    print(f'omega_0 = {omega} рад/отсчёт')
    print(f'z_0 = {format_complex(z0)}; z_0* = {format_complex(z0_conj)}')
    print(f'p_0 = {format_complex(p0)}; p_0* = {format_complex(p0_conj)}')
    print(f'r = {r}; |p_0| = {abs(p0)} < 1')
    print('H(z) = G * (z^2 - 2*cos(omega_0)*z + 1) / (z^2 - 2*r*cos(omega_0)*z + r^2)')
    print('Нули находятся на единичной окружности, полюса находятся внутри неё.')

    plot_roots(z0, z0_conj, p0, p0_conj, output_dir)

    # Дополнительная часть: ДПФ, умножение на H(z) и обратное ДПФ.
    X=dpf(traffic)
    H=[]
    for cur_k in range(N):
        angle=2*math.pi*cur_k/N
        z=complex(math.cos(angle), math.sin(angle))
        H.append(filter_transfer(z, z0, z0_conj, p0, p0_conj))

    Y=[]
    for cur_k in range(N):
        Y.append(H[cur_k]*X[cur_k])

    filtered=inverse_dpf(Y)

    print('\nПроверка амплитуд выбранных гармоник:')
    for cur_k in (k_anomaly, 4, 6):
        if cur_k<N//2:
            before=2*abs(X[cur_k])/N
            after=2*abs(Y[cur_k])/N
            print(f'k = {cur_k}: до фильтрации A = {before}; после фильтрации A = {after}')

    plot_filter_response(A, H, output_dir)
    comparison_source_and_filtered(index, traffic, filtered, output_dir)
    save_filtered_data(index, traffic, filtered, os.path.join(output_dir, 'task2_filtered_traffic.csv'))

    print('\nФайлы с результатами сохранены в папке results_task2.')
    print('Фильтр подавляет выбранную гармонику k =', k_anomaly)
    print('Другие аномальные гармоники (если они есть) одиночный фильтр не удаляет.')


if __name__=='__main__':
    main()
