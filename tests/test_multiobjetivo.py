import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from multiobjetivo import (
    domina, non_dominated_sort, crowding_distance,
    truncar_populacao, selecao_gde3,
)


DIR = (+1, -1)


def test_domina_casos_basicos():
    assert domina(np.array([10.0, 5.0]), np.array([8.0, 5.0]), DIR)
    assert domina(np.array([8.0, 3.0]), np.array([8.0, 5.0]), DIR)
    assert not domina(np.array([10.0, 7.0]), np.array([8.0, 5.0]), DIR)
    assert not domina(np.array([8.0, 5.0]), np.array([8.0, 5.0]), DIR)
    assert not domina(np.array([5.0, 8.0]), np.array([8.0, 5.0]), DIR)


def test_nds_fronteiras():
    objs = np.array([
        [10.0, 5.0],
        [8.0, 3.0],
        [6.0, 1.0],
        [7.0, 6.0],
        [5.0, 4.0],
    ])
    fronts = non_dominated_sort(objs, DIR)
    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3, 4}


def test_nds_vazio():
    assert non_dominated_sort(np.empty((0, 2)), DIR) == []


def test_crowding_extremos():
    objs = np.array([
        [10.0, 5.0],
        [8.0, 3.0],
        [6.0, 1.0],
    ])
    dists = crowding_distance([0, 1, 2], objs, DIR)
    assert dists[0] == np.inf
    assert dists[2] == np.inf
    assert 0 < dists[1] < np.inf


def test_truncar_mantem_np():
    rng = np.random.default_rng(0)
    pop = rng.uniform(-1, 1, (20, 10))
    objs = np.column_stack([rng.uniform(0, 10, 20), rng.integers(1, 20, 20)])
    pop_t, objs_t = truncar_populacao(pop, objs, 5, DIR)
    assert len(pop_t) == 5
    assert len(objs_t) == 5


def test_selecao_cresce_quando_nao_domina():
    pop = np.array([[0.1, 0.2]])
    pop_trial = np.array([[0.3, 0.4]])
    objs = np.array([[10.0, 5.0]])
    objs_trial = np.array([[8.0, 3.0]])
    pop_exp, objs_exp = selecao_gde3(pop, pop_trial, objs, objs_trial, DIR)
    assert len(pop_exp) == 2


def test_selecao_trial_domina():
    pop = np.array([[0.1, 0.2]])
    pop_trial = np.array([[0.3, 0.4]])
    objs = np.array([[10.0, 5.0]])
    objs_trial = np.array([[12.0, 4.0]])
    pop_exp, objs_exp = selecao_gde3(pop, pop_trial, objs, objs_trial, DIR)
    assert len(pop_exp) == 1
    assert np.allclose(pop_exp[0], [0.3, 0.4])


if __name__ == '__main__':
    test_domina_casos_basicos()
    test_nds_fronteiras()
    test_nds_vazio()
    test_crowding_extremos()
    test_truncar_mantem_np()
    test_selecao_cresce_quando_nao_domina()
    test_selecao_trial_domina()
    print("Multiobjetivo: todos os testes passaram.")