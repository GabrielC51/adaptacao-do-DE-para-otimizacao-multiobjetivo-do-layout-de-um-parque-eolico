import numpy as np

def domina(a, b, direcoes):
    ga0 = -direcoes[0] * a[0]
    ga1 = -direcoes[1] * a[1]
    gb0 = -direcoes[0] * b[0]
    gb1 = -direcoes[1] * b[1]
    not_worse = (ga0 <= gb0) and (ga1 <= gb1)
    better = (ga0 < gb0) or (ga1 < gb1)
    return not_worse and better


def non_dominated_sort(objs, direcoes):
    N = len(objs)
    if N == 0:
        return []
    S = [[] for _ in range(N)]
    n = [0] * N
    fronts = [[]]
    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if domina(objs[p], objs[q], direcoes):
                S[p].append(q)
            elif domina(objs[q], objs[p], direcoes):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    fronts.pop()
    return fronts


def crowding_distance(front, objs, direcoes):
    dists = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dists[i] = np.inf
        return dists
    for m in range(2):
        sorted_front = sorted(front, key=lambda i: -direcoes[m] * objs[i][m])
        dists[sorted_front[0]] = np.inf
        dists[sorted_front[-1]] = np.inf
        g_min = -direcoes[m] * objs[sorted_front[0]][m]
        g_max = -direcoes[m] * objs[sorted_front[-1]][m]
        span = g_max - g_min
        if span == 0:
            continue
        for k in range(1, len(sorted_front) - 1):
            i = sorted_front[k]
            prev = -direcoes[m] * objs[sorted_front[k - 1]][m]
            nxt = -direcoes[m] * objs[sorted_front[k + 1]][m]
            dists[i] += (nxt - prev) / span
    return dists


def truncar_populacao(pop, objs, NP, direcoes):
    if len(pop) <= NP:
        return pop, objs
    fronts = non_dominated_sort(objs, direcoes)
    selected = []
    for front in fronts:
        if len(selected) + len(front) <= NP:
            selected.extend(front)
        else:
            remaining = NP - len(selected)
            dists = crowding_distance(front, objs, direcoes)
            sorted_by_dist = sorted(front, key=lambda i: -dists[i])
            selected.extend(sorted_by_dist[:remaining])
            break
    idx = np.array(selected)
    return pop[idx], objs[idx]


def selecao_gde3(pop, pop_trial, objs, objs_trial, direcoes):
    survivors = []
    for i in range(len(pop)):
        if domina(objs_trial[i], objs[i], direcoes):
            survivors.append(('trial', i))
        elif domina(objs[i], objs_trial[i], direcoes):
            survivors.append(('parent', i))
        else:
            survivors.append(('parent', i))
            survivors.append(('trial', i))
    pop_exp = np.zeros((len(survivors), pop.shape[1]))
    objs_exp = np.zeros((len(survivors), 2))
    for k, (t, i) in enumerate(survivors):
        if t == 'parent':
            pop_exp[k] = pop[i]
            objs_exp[k] = objs[i]
        else:
            pop_exp[k] = pop_trial[i]
            objs_exp[k] = objs_trial[i]
    return pop_exp, objs_exp