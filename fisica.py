import numpy as np


def calcular_velocidades(b, matrizes, params):
    contrib = matrizes['deficit'] * b[None, :]
    delta_total = np.sqrt(np.sum(contrib ** 2, axis=1))
    vel = params['U0'] * (1.0 - delta_total)
    return np.clip(vel, 0.0, None)


def calcular_energia(b, matrizes, params):
    vel = calcular_velocidades(b, matrizes, params)
    power = params['CP'] * vel ** 3
    return float(np.sum(power * b))


def calcular_num_turbinas(b):
    return int(np.sum(b))


def avaliar_layout(b, matrizes, params):
    return calcular_energia(b, matrizes, params), calcular_num_turbinas(b)


def avaliar_populacao(pop, matrizes, params):
    pop_bin = (pop > 0).astype(int)
    objs = np.zeros((pop_bin.shape[0], 2))
    for i in range(pop_bin.shape[0]):
        objs[i] = avaliar_layout(pop_bin[i], matrizes, params)
    return objs