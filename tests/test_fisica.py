import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from main import carregar_instancia, precalcular_matrizes, CONFIG
from fisica import avaliar_layout, calcular_velocidades


BASE = Path(__file__).resolve().parent.parent   # raiz do projeto


def setup():
    posicoes = carregar_instancia(BASE / 'instancia_mosetti_10x10.csv')
    return precalcular_matrizes(posicoes, CONFIG)


def test_uma_turbina():
    m = setup()
    b = np.zeros(100, dtype=int); b[0] = 1
    E, N = avaliar_layout(b, m, CONFIG)
    print(f"[1] 1 turbina: E={E:.4f} kW, N={N}")
    assert abs(E - 518.4) < 0.01
    assert N == 1


def test_duas_alinhadas_200m():
    m = setup()
    b = np.zeros(100, dtype=int); b[0] = 1; b[10] = 1
    E, N = avaliar_layout(b, m, CONFIG)
    vel = calcular_velocidades(b, m, CONFIG)
    print(f"[2] 2 alinhadas: E={E:.4f} kW, vel[10]={vel[10]:.4f} m/s")
    assert abs(vel[10] - 9.2156) < 0.01
    assert abs(E - 753.156) < 0.5
    assert N == 2


def test_duas_mesma_linha():
    m = setup()
    b = np.zeros(100, dtype=int); b[0] = 1; b[1] = 1
    E, N = avaliar_layout(b, m, CONFIG)
    print(f"[3] 2 mesma linha: E={E:.4f} kW, N={N}")
    assert abs(E - 1036.8) < 0.01
    assert N == 2


def test_duas_far():
    m = setup()
    b = np.zeros(100, dtype=int); b[0] = 1; b[99] = 1
    E, N = avaliar_layout(b, m, CONFIG)
    print(f"[4] 2 distantes: E={E:.4f} kW, N={N}")
    assert abs(E - 1036.8) < 0.01


def test_tres_em_coluna():
    m = setup()
    b = np.zeros(100, dtype=int); b[0] = 1; b[10] = 1; b[20] = 1
    E, N = avaliar_layout(b, m, CONFIG)
    vel = calcular_velocidades(b, m, CONFIG)
    print(f"[5] 3 em coluna: E={E:.4f} kW, vel[20]={vel[20]:.4f} m/s")
    assert abs(vel[20] - 8.8762) < 0.01
    assert abs(E - 962.97) < 1.0
    assert N == 3


if __name__ == '__main__':
    test_uma_turbina()
    test_duas_alinhadas_200m()
    test_duas_mesma_linha()
    test_duas_far()
    test_tres_em_coluna()
    print("\nTodos os testes passaram.")