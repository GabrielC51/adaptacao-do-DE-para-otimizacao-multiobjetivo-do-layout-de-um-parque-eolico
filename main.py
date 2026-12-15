import numpy as np
import csv
import matplotlib.pyplot as plt
from pathlib import Path

from fisica import avaliar_populacao
from de import gerar_pop_trial
from multiobjetivo import selecao_gde3, truncar_populacao, domina


CONFIG = {
    "NP": 100, "F": 0.5, "CR": 0.9, "G": 500, "SEED": 42,
    "U0": 12.0, "A": 0.326, "K": 0.094, "R1": 27.8, "CP": 0.3,
    "DIM": 100, "N_LINHAS": 10, "N_COLUNAS": 10, "CELULA_M": 200.0,
    "DIRECOES": (+1, -1),
    "REF_POINT_HV": (0.0, 100.0),
}


def carregar_instancia(csv_path):
    posicoes = np.zeros((100, 2))
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            i = int(row['id']) - 1
            posicoes[i, 0] = float(row['x_m'])
            posicoes[i, 1] = float(row['y_m'])
    return posicoes


def calcular_matrizes_distancia(posicoes, params):
    x = posicoes[:, 0]
    y = posicoes[:, 1]
    matriz_x = y[None, :] - y[:, None]
    matriz_d = np.abs(x[None, :] - x[:, None])
    return matriz_x, matriz_d


def calcular_matrizes_esteira(matriz_x, matriz_d, params):
    matriz_x_pos = np.maximum(matriz_x, 0.0)
    r = params['R1'] + params['K'] * matriz_x_pos
    afeta = (matriz_x > 0) & (matriz_d < r)
    denom = 1.0 + params['K'] * matriz_x_pos / params['R1']
    deficit = np.where(afeta, 2.0 * params['A'] / denom**2, 0.0)
    return {'x': matriz_x, 'd': matriz_d, 'afeta': afeta, 'deficit': deficit}


def precalcular_matrizes(posicoes, params):
    mx, md = calcular_matrizes_distancia(posicoes, params)
    return calcular_matrizes_esteira(mx, md, params)


def inicializar_populacao(NP, DIM, rng):
    return rng.uniform(-1.0, 1.0, size=(NP, DIM))


def mapear_binario(v):
    return (v > 0).astype(int)


def mapear_binario_pop(pop):
    return (pop > 0).astype(int)


def inicializar_arquivo():
    return []


def arquivo_para_objs(arquivo):
    if len(arquivo) == 0:
        return np.empty((0, 2))
    return np.array([a['obj'] for a in arquivo])


def atualizar_arquivo(arquivo, novos_objs, novos_layouts, direcoes):
    def _key(o):
        return (round(float(o[0]), 4), round(float(o[1]), 4))
    existentes = {_key(a['obj']) for a in arquivo}
    for obj, layout in zip(novos_objs, novos_layouts):
        k = _key(obj)
        if k in existentes:
            continue
        if any(domina(a['obj'], obj, direcoes) for a in arquivo):
            continue
        arquivo[:] = [a for a in arquivo if not domina(obj, a['obj'], direcoes)]
        arquivo.append({'obj': np.array(obj, dtype=float),
                        'layout': np.array(layout, dtype=int)})
        existentes = {_key(a['obj']) for a in arquivo}
    return arquivo


def exportar_fronteira(arquivo, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'energia_kw', 'num_turbinas', 'posicoes'])
        for i, a in enumerate(arquivo, start=1):
            ativos = ';'.join(str(j + 1) for j in range(len(a['layout'])) if a['layout'][j] == 1)
            w.writerow([i, f"{a['obj'][0]:.4f}", int(a['obj'][1]), ativos])


def hipervolume(objs, ref_point, direcoes):
    if len(objs) == 0:
        return 0.0
    g = objs * np.array([-direcoes[0], -direcoes[1]], dtype=float)
    ref = np.array([ref_point[j] * (-direcoes[j]) for j in range(2)], dtype=float)
    mask = (g[:, 0] < ref[0]) & (g[:, 1] < ref[1])
    g = g[mask]
    if len(g) == 0:
        return 0.0
    g = g[np.argsort(g[:, 0])]
    hv = 0.0
    y_min = np.inf
    for i in range(len(g)):
        y_min = min(y_min, g[i, 1])
        x_next = g[i + 1, 0] if i < len(g) - 1 else ref[0]
        if x_next > g[i, 0]:
            hv += (x_next - g[i, 0]) * (ref[1] - y_min)
    return float(hv)


def cobertura(objs_a, objs_b, direcoes):
    if len(objs_b) == 0:
        return 0.0
    count = sum(1 for b in objs_b if any(domina(a, b, direcoes) for a in objs_a))
    return count / len(objs_b)


def encontrar_extremos(arquivo):
    objs = arquivo_para_objs(arquivo)
    if len(objs) == 0:
        return None, None
    idx_min_n = int(np.argmin(objs[:, 1]))
    idx_max_e = int(np.argmax(objs[:, 0]))
    return idx_min_n, idx_max_e


def encontrar_joelho(arquivo):
    objs = arquivo_para_objs(arquivo)
    if len(objs) < 3:
        return None
    E = objs[:, 0]
    N = objs[:, 1]
    E_min, E_max = E.min(), E.max()
    N_min, N_max = N.min(), N.max()
    span_E = E_max - E_min if E_max > E_min else 1.0
    span_N = N_max - N_min if N_max > N_min else 1.0
    E_norm = (E - E_min) / span_E
    N_norm = (N - N_min) / span_N
    idx_min_n = int(np.argmin(N))
    idx_max_e = int(np.argmax(E))
    if idx_min_n == idx_max_e:
        return None
    x1, y1 = N_norm[idx_min_n], E_norm[idx_min_n]
    x2, y2 = N_norm[idx_max_e], E_norm[idx_max_e]
    if x1 > x2:
        x1, y1, x2, y2 = x2, y2, x1, y1
        idx_min_n, idx_max_e = idx_max_e, idx_min_n
    if x2 == x1:
        return None
    slope = (y2 - y1) / (x2 - x1)
    residuos = E_norm - (y1 + slope * (N_norm - x1))
    mask = np.ones(len(objs), dtype=bool)
    mask[idx_min_n] = False
    mask[idx_max_e] = False
    if not mask.any():
        return None
    residuos_masked = np.where(mask, residuos, -np.inf)
    return int(np.argmax(residuos_masked))


def plotar_fronteira(arquivo, path=None):
    objs = arquivo_para_objs(arquivo)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(objs[:, 1], objs[:, 0], c='royalblue', s=55,
               edgecolors='k', label='Fronteira', zorder=3)
    idx_min_n, idx_max_e = encontrar_extremos(arquivo)
    if idx_min_n is not None:
        ax.scatter([objs[idx_min_n, 1]], [objs[idx_min_n, 0]],
                   c='seagreen', s=180, marker='s', edgecolors='k',
                   zorder=5, label='Mín. turbinas')
    if idx_max_e is not None:
        ax.scatter([objs[idx_max_e, 1]], [objs[idx_max_e, 0]],
                   c='firebrick', s=220, marker='*', edgecolors='k',
                   zorder=5, label='Máx. energia')
    idx_joelho = encontrar_joelho(arquivo)
    if idx_joelho is not None:
        ax.scatter([objs[idx_joelho, 1]], [objs[idx_joelho, 0]],
                   c='gold', s=220, marker='D', edgecolors='k',
                   zorder=6, label='Joelho')
    ax.set_xlabel('Número de turbinas')
    ax.set_ylabel('Energia total (kW)')
    ax.set_title('Fronteira de Pareto')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    if path:
        fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plotar_convergencia(historico_hv, path=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(historico_hv, color='royalblue', linewidth=2)
    ax.set_xlabel('Geração')
    ax.set_ylabel('Hipervolume')
    ax.set_title('Convergência do Hipervolume')
    ax.grid(alpha=0.3)
    if path:
        fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plotar_layout(b, posicoes, titulo='Layout', path=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    ativos = b == 1
    ax.scatter(posicoes[~ativos, 0], posicoes[~ativos, 1],
               c='lightgray', s=30)
    ax.scatter(posicoes[ativos, 0], posicoes[ativos, 1],
               c='royalblue', s=80, edgecolors='k', zorder=5)
    ax.set_xlim(-50, 2050)
    ax.set_ylim(-50, 2050)
    ax.set_aspect('equal')
    ax.set_title(f'{titulo} ({int(ativos.sum())} turbinas)')
    ax.grid(alpha=0.2)
    if path:
        fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def gde3_layout_eolico(pop, objs, arquivo, params, matrizes, rng):
    direcoes = params['DIRECOES']
    atualizar_arquivo(arquivo, objs, mapear_binario_pop(pop), direcoes)
    historico_hv = []
    for _ in range(params['G']):
        pop_trial = gerar_pop_trial(pop, params['F'], params['CR'], rng)
        objs_trial = avaliar_populacao(pop_trial, matrizes, params)
        atualizar_arquivo(arquivo, objs_trial, mapear_binario_pop(pop_trial), direcoes)
        pop, objs = selecao_gde3(pop, pop_trial, objs, objs_trial, direcoes)
        pop, objs = truncar_populacao(pop, objs, params['NP'], direcoes)
        historico_hv.append(
            hipervolume(arquivo_para_objs(arquivo), params['REF_POINT_HV'], direcoes)
        )
    return arquivo, historico_hv


def main():
    base = Path(__file__).parent
    out = base / 'output'
    out.mkdir(exist_ok=True)

    posicoes = carregar_instancia(base / 'instancia_mosetti_10x10.csv')
    matrizes = precalcular_matrizes(posicoes, CONFIG)
    rng = np.random.default_rng(CONFIG['SEED'])
    pop = inicializar_populacao(CONFIG['NP'], CONFIG['DIM'], rng)
    objs = avaliar_populacao(pop, matrizes, CONFIG)
    arquivo = inicializar_arquivo()
    arquivo, historico_hv = gde3_layout_eolico(
        pop, objs, arquivo, CONFIG, matrizes, rng
    )
    exportar_fronteira(arquivo, out / 'fronteira_pareto.csv')
    plotar_fronteira(arquivo, out / 'fronteira_pareto.png')
    plotar_convergencia(historico_hv, out / 'convergencia_hv.png')

    if arquivo:
        idx_min_n, idx_max_e = encontrar_extremos(arquivo)
        idx_joelho = encontrar_joelho(arquivo)

        plotar_layout(arquivo[idx_max_e]['layout'], posicoes,
                      'Máx. energia', out / 'layout_max_energia.png')
        plotar_layout(arquivo[idx_min_n]['layout'], posicoes,
                      'Mín. turbinas', out / 'layout_min_turbinas.png')
        if idx_joelho is not None:
            plotar_layout(arquivo[idx_joelho]['layout'], posicoes,
                          'Joelho', out / 'layout_joelho.png')

    print(f"Soluções na fronteira: {len(arquivo)}")
    print(f"HV final: {historico_hv[-1] if historico_hv else 0.0:.4f}")
    if arquivo:
        idx_min_n, idx_max_e = encontrar_extremos(arquivo)
        print(f"Mín. turbinas: N={int(arquivo[idx_min_n]['obj'][1])}, "
              f"E={arquivo[idx_min_n]['obj'][0]:.2f} kW")
        print(f"Máx. energia:  N={int(arquivo[idx_max_e]['obj'][1])}, "
              f"E={arquivo[idx_max_e]['obj'][0]:.2f} kW")
        idx_joelho = encontrar_joelho(arquivo)
        if idx_joelho is not None:
            print(f"Joelho:        N={int(arquivo[idx_joelho]['obj'][1])}, "
                  f"E={arquivo[idx_joelho]['obj'][0]:.2f} kW")


if __name__ == "__main__":
    main()