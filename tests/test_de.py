import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from de import mutacao_DE, crossover_binomial, gerar_pop_trial


def test_mutacao_shapes():
    rng = np.random.default_rng(0)
    pop = rng.uniform(-1, 1, (10, 5))
    v = mutacao_DE(pop, 3, 0.5, rng)
    assert v.shape == (5,)


def test_crossover_CR_zero():
    rng = np.random.default_rng(0)
    x = np.full(5, 10.0)
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    u = crossover_binomial(x, v, 0.0, rng)
    assert np.sum(u != x) == 1


def test_crossover_CR_um():
    rng = np.random.default_rng(0)
    x = np.full(5, 10.0)
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    u = crossover_binomial(x, v, 1.0, rng)
    assert np.allclose(u, v)


def test_gerar_pop_trial_shapes():
    rng = np.random.default_rng(0)
    pop = rng.uniform(-1, 1, (20, 100))
    trial = gerar_pop_trial(pop, 0.5, 0.9, rng)
    assert trial.shape == pop.shape


def test_reprodutibilidade():
    pop = np.random.default_rng(0).uniform(-1, 1, (20, 100))
    t1 = gerar_pop_trial(pop, 0.5, 0.9, np.random.default_rng(42))
    t2 = gerar_pop_trial(pop, 0.5, 0.9, np.random.default_rng(42))
    assert np.allclose(t1, t2)


if __name__ == '__main__':
    test_mutacao_shapes()
    test_crossover_CR_zero()
    test_crossover_CR_um()
    test_gerar_pop_trial_shapes()
    test_reprodutibilidade()
    print("DE: todos os testes passaram.")