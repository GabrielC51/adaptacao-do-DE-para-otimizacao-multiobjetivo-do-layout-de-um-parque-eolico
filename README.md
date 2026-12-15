# Adaptação do DE para Otimização Multiobjetivo do Layout de um Parque Eólico

Implementação do projeto final do núcleo de otimização da **LIAO - Liga Acadêmica de Inteligência Artificial e Otimização (UFBA)**.

Adaptação do algoritmo **Differential Evolution (DE)** para o problema de layout de parque eólico (instância de Mosetti et al., 1994, com parâmetros de Grady et al., 2005), com extensão multiobjetivo via **GDE3** e **arquivo externo** para a Fronteira de Pareto.

---

## Sumário

- [Contexto](#contexto)
- [Metodologia](#metodologia)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Instalação](#instalação)
- [Como executar](#como-executar)
- [Como rodar os testes](#como-rodar-os-testes)
- [Saídas geradas](#saídas-geradas)
- [Referências](#referências)

---

## Contexto

O problema consiste em posicionar turbinas em um grid 10×10 (células de 200 m, área de 2 km × 2 km) com vento constante de 12 m/s vindo do norte. Cada célula pode conter no máximo uma turbina. O efeito esteira (modelo de Jensen) reduz a velocidade do vento que chega às turbinas a jusante.

Dois objetivos conflitantes são otimizados simultaneamente:

- **Maximizar** a energia total produzida pelo parque;
- **Minimizar** o número de turbinas instaladas.

Como não existe uma única solução ótima, o resultado é um conjunto de layouts de compromisso - a **Fronteira de Pareto**.

---

## Metodologia

A adaptação do DE foi organizada em camadas:

| Camada | Descrição |
|--------|-----------|
| **1 - DE puro** | Evolução Diferencial clássica (Storn & Price, 1997), contínua e mono-objetivo |
| **2 - DE discreto** | Representação binária via threshold (`b_i = 1 se v_i > 0`), fitness escalar normalizado, cálculo de energia com efeito esteira |
| **3 - GDE3** | Seleção por dominância de Pareto (Kukkonen & Lampinen, 2005) + non-dominated sort e crowding distance (Deb et al., 2002) |
| **Arquivo externo** | Memória de longo prazo com todos os não-dominados de todas as gerações |

### Representação

- Genótipo: vetor contínuo `v ∈ R^100`
- Fenótipo: vetor binário `b ∈ {0,1}^100` (threshold em 0)
- Restrição de posição garantida pela codificação

### Física

- Efeito esteira modelado por Jensen: `u = u0 · (1 − δ_total)`
- Combinação de múltiplas esteiras por soma de quadrados dos déficits
- Potência: `P = 0,3 · u³` (kW)
- Matrizes 100×100 pré-calculadas para `x`, `d`, `afeta` e `deficit`

### Hiperparâmetros

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `NP` | 100 | Tamanho da população |
| `F` | 0.5 | Fator de diferenciação |
| `CR` | 0.9 | Taxa de crossover |
| `G` | 500 | Número de gerações |
| `SEED` | 42 | Semente aleatória (reprodutibilidade) |
| `U0` | 12.0 m/s | Velocidade do vento |
| `A` | 0.326 | Coeficiente de indução |
| `K` | 0.094 | Taxa de abertura do cone de esteira |
| `R1` | 27.8 m | Raio da esteira logo atrás da turbina |
| `CP` | 0.3 | Coeficiente de potência |

Todos os parâmetros estão centralizados em `CONFIG` no `main.py`.

---

## Estrutura do projeto

```
projeto/
├── main.py # Configuração, I/O, representação, arquivo, métricas, orquestração
├── fisica.py # Cálculo de velocidades, energia e objetivos
├── de.py # Operadores do DE (mutação, crossover, geração de trials)
├── multiobjetivo.py # Dominância, NDS, crowding distance, seleção GDE3, truncamento
├── instancia_mosetti_10x10.csv # Instância do problema (100 posições)
├── conftest.py # Configuração do pytest
├── .gitignore
├── README.md
├── output/ # Saídas geradas (ignorado pelo git)
│ ├── fronteira_pareto.csv
│ ├── fronteira_pareto.png
│ ├── convergencia_hv.png
│ ├── layout_max_energia.png
│ ├── layout_min_turbinas.png
│ └── layout_joelho.png
└── tests/
├── test_fisica.py # Validação da física (1 turbina, 2 alinhadas, etc.)
├── test_de.py # Operadores do DE
└── test_multiobjetivo.py # Dominância, NDS, crowding, seleção
```

### Dependências entre módulos
```
main.py -> fisica.py
main.py -> de.py
main.py -> multiobjetivo.py
fisica.py, de.py, multiobjetivo.py -> (sem dependências internas)
```

---

## Instalação

### Requisitos

- Python 3.9+
- NumPy
- Matplotlib

### Ambiente virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# ou
venv\Scripts\activate           # Windows
```

### Dependências

```bash
pip install numpy matplotlib
```

Para rodar os testes com pytest:

```bash
pip install pytest
```

## Como executar

```bash
python3 main.py
```

O script:

1. Carrega a instância do CSV.

2. Pré-calcula as matrizes de distância e déficit.

3. Inicializa a população e o arquivo externo.

4. Executa o GDE3 por G gerações.

5. Exporta a fronteira e gera as imagens em output/.

6. Imprime um resumo no terminal (tamanho da fronteira, HV final, extremos e joelho).

Tempo estimado

- Instância 10×10, NP=100, G=500: ~30–60 segundos em máquina comum.

## Reprodutibilidade

O gerador aleatório é explicitamente semeado (`SEED = 42`). Para rodar com outra seed, altere `CONFIG["SEED"]` em `main.py`. Execuções com a mesma seed produzem resultados idênticos.

Para análise estatística, rode múltiplas seeds:

```python
for seed in range(10):
    CONFIG["SEED"] = seed
    # ... executar
```

## Como rodar os testes

Os testes validam cada módulo isoladamente, antes de qualquer execução completa do algoritmo.

### Com pytest (recomendado)

```bash
pytest tests/ -v
```

### Sem pytest

```bash
python tests/test_de.py
python tests/test_multiobjetivo.py
python tests/test_fisica.py
```

**Ordem sugerida:** `test_de` -> `test_multiobjetivo` -> `test_fisica`. Os dois primeiros não dependem do CSV nem do `main` e falham rápido em caso de erro nos módulos evolutivos.
O que os testes cobrem

- `test_fisica.py`:

    * 1 turbina isolada -> 518,4 kW

    * 2 turbinas alinhadas a 200 m -> velocidade prevista pela fórmula de Jensen

    * 2 turbinas na mesma linha -> sem efeito esteira

    * 2 turbinas distantes -> sem efeito esteira

    * 3 turbinas em coluna -> combinação de múltiplas esteiras

- `test_de.py`:

    * Shape das saídas de mutação e crossover

    * Comportamento com CR = 0 e CR = 1

    * Reprodutibilidade com seed fixa

- `test_multiobjetivo.py`:

    * Casos básicos de dominância

    * Non-dominated sort com fronteiras conhecidas

    * Crowding distance (extremos recebem infinito)

    * Seleção GDE3 (cresce quando não domina, mantém quando domina)

## Saídas Geradas

Todos os arquivos são gerados em `output/` (pasta criada automaticamente na primeira execução):

| Arquivo | Conteúdo |
|---------|----------|
| fronteira_pareto.csv | Fronteira de Pareto: id, energia_kw, num_turbinas, posicoes |
| fronteira_pareto.png | Scatter E×N com destaque para mín. turbinas, máx. energia e joelho |
| convergencia_hv.png | Hipervolume por geração
| layout_max_energia.png | Grid 10×10 do layout de maior energia
| layout_min_turbinas.png | Grid 10×10 do layout de menor número de turbinas |
| layout_joelho.png | Grid 10×10 do layout do joelho (maior resíduo em relação à reta dos extremos) |

O joelho é calculado como o ponto de maior resíduo vertical em relação à reta que conecta os extremos `(N_min, E)` e `(N_max, E)` no espaço normalizado. Representa o trade-off mais eficiente da fronteira.

## Referências

- **Mosetti, G., Poloni, C., & Diviacco, B. (1994).** Optimization of wind turbine positioning in large windfarms by means of a genetic algorithm. Journal of Wind Engineering and Industrial Aerodynamics, 51(1), 105–116.

- **Grady, S. A., Hussaini, M. Y., & Abdullah, M. M. (2005).** Placement of wind turbines using genetic algorithms. Renewable Energy, 30(2), 259–270.

- **Cazzaro, D., & Pisinger, D. (2022).** Variable reduction for quadratic unconstrained binary optimization. arXiv preprint arXiv:2205.05281.

- **Storn, R., & Price, K. (1997).** Differential evolution — a simple and efficient heuristic for global optimization over continuous spaces. Journal of Global Optimization, 11(4), 341–359.

- **Kukkonen, S., & Lampinen, J. (2005).** GDE3: The third evolution step of generalized differential evolution. IEEE Congress on Evolutionary Computation, 443–450.

- **Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002).** A fast and elitist multiobjective genetic algorithm: NSGA-II. IEEE Transactions on Evolutionary Computation, 6(2), 182–197.

## Ferramentas de IA

**DeepSeek** - utilizado como agregador de informações e referências ao longo do desenvolvimento (levantamento bibliográfico, revisão conceitual e suporte à implementação).

## Licença

Este projeto está licenciado sob a [MIT License](LICENSE).