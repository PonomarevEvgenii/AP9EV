from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / 'U5_results'
OUTPUT.mkdir(exist_ok=True)
RUNS = 10
D = 10
MAXFES = 100000
NP = 20
PATH_LENGTH = 3.0
STEP = 0.11
PRT = 0.3
FUNCTIONS = {'Sphere': 5.12, 'Rosenbrock': 2.048, 'Schwefel': 500.0}
VARIANTS = ['All-To-Random', 'All-To-Best', 'All-To-All']


def fitness(x, name):
    if name == 'Sphere':
        return float(np.sum(x ** 2))
    if name == 'Rosenbrock':
        return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    return float(418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def soma(name, variant, seed=0):
    rng = np.random.default_rng(seed)
    bound = FUNCTIONS[name]
    pop = rng.uniform(-bound, bound, (NP, D))
    scores = np.array([fitness(x, name) for x in pop])
    history = np.empty(MAXFES)
    best = np.inf
    for i in range(NP):
        best = min(best, scores[i])
        history[i] = best
    fes = NP
    steps = np.arange(STEP, PATH_LENGTH + 1e-9, STEP)
    while fes < MAXFES:
        new_pop = pop.copy()
        new_scores = scores.copy()
        best_id = np.argmin(scores)
        for i in range(NP):
            if variant == 'All-To-Best':
                if i == best_id:
                    continue
                leaders = [best_id]
            elif variant == 'All-To-Random':
                leaders = [rng.choice([j for j in range(NP) if j != i])]
            else:
                leaders = [j for j in range(NP) if j != i]
            for leader in leaders:
                prt = rng.random(D) < PRT
                if not prt.any():
                    prt[rng.integers(D)] = True
                for t in steps:
                    if fes >= MAXFES:
                        break
                    x = pop[i] + (pop[leader] - pop[i]) * t * prt
                    outside = np.abs(x) > bound
                    x[outside] = rng.uniform(-bound, bound, outside.sum())
                    value = fitness(x, name)
                    if value < new_scores[i]:
                        new_pop[i] = x
                        new_scores[i] = value
                    best = min(best, value)
                    history[fes] = best
                    fes += 1
        pop = new_pop
        scores = new_scores
    return history, best


def main():
    rows, histories, individual = [], {}, []
    for name in FUNCTIONS:
        for variant in VARIANTS:
            curves, finals = [], []
            for seed in range(RUNS):
                curve, final = soma(name, variant, seed=seed)
                curves.append(curve)
                finals.append(final)
                individual.append(dict(function=name, variant=variant, run=seed + 1, result=final))
            values = np.array(finals)
            histories[(name, variant)] = np.mean(curves, axis=0)
            rows.append(dict(function=name, variant=variant, best=values.min(), worst=values.max(),
                             mean=values.mean(), median=np.median(values), std=values.std()))
            print(f'{name} {variant}: {values.mean():.6g}', flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / 'statistiky.csv', index=False)
    pd.DataFrame(individual).to_csv(OUTPUT / 'jednotlive_behy.csv', index=False)
    for name in FUNCTIONS:
        fig, ax = plt.subplots(figsize=(9, 5))
        for variant in VARIANTS:
            ax.plot(np.arange(1, MAXFES + 1), np.maximum(histories[(name, variant)], 1e-100), label=variant)
        ax.set(title=f'{name} – {D}D, průměr z {RUNS} běhů', xlabel='Počet evaluací', ylabel='Průměrná nejlepší hodnota účelové funkce', yscale='log')
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT / f'konvergence_{name}.png', dpi=150)
        plt.close(fig)
    print('Hotovo:', OUTPUT)


if __name__ == '__main__':
    main()
