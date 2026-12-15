import numpy as np


def mutacao_DE(pop, i, F, rng):
    NP = pop.shape[0]
    idxs = [j for j in range(NP) if j != i]
    a, b, c = rng.choice(idxs, 3, replace=False)
    return pop[a] + F * (pop[b] - pop[c])


def crossover_binomial(x_i, v_mut, CR, rng):
    dim = x_i.shape[0]
    u = x_i.copy()
    j_rand = rng.integers(0, dim)
    mask = rng.random(dim) < CR
    u[mask] = v_mut[mask]
    u[j_rand] = v_mut[j_rand]
    return u


def gerar_pop_trial(pop, F, CR, rng):
    NP = pop.shape[0]
    pop_trial = np.zeros_like(pop)
    for i in range(NP):
        v_mut = mutacao_DE(pop, i, F, rng)
        pop_trial[i] = crossover_binomial(pop[i], v_mut, CR, rng)
    return pop_trial