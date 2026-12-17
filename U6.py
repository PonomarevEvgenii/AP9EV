from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / 'U6_results'
RUNS_DIR = OUTPUT / 'behy'
OUTPUT.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)
RUNS = 31
FUNCTIONS = [7, 21, 3]
ALGORITHMS = ['GA', 'DE Rand/1', 'DE Best/1', 'jDE', 'PSO w 0.8→0.3', 'PSO w 0.7 hvězda', 'PSO w 0.7 kruh',
              'SOMA All-To-Random', 'SOMA All-To-Best', 'SOMA All-To-All']
STEP_HISTORY = 1000


def load_problem(number):
    g = loadmat(BASE_DIR / 'gnbg' / f'f{number}.mat')['GNBG']
    value = lambda name: np.array([item[0] for item in g[name].flatten()])[0, 0]
    rotation = np.array(g['RotationMatrix'][0, 0], dtype=float)
    if rotation.ndim == 2:
        rotation = rotation[:, :, None]
    return dict(number=number, max_evals=int(value('MaxEvals')), threshold=float(value('AcceptanceThreshold')),
                D=int(value('Dimension')), lb=float(value('MinCoordinate')), ub=float(value('MaxCoordinate')),
                comp_num=int(value('o')), min_pos=np.array(g['Component_MinimumPosition'][0, 0], dtype=float),
                sigma=np.array(g['ComponentSigma'][0, 0], dtype=float).ravel(),
                H=np.array(g['Component_H'][0, 0], dtype=float), mu=np.array(g['Mu'][0, 0], dtype=float),
                omega=np.array(g['Omega'][0, 0], dtype=float), lam=np.array(g['lambda'][0, 0], dtype=float).ravel(),
                rotation=rotation, optimum=float(value('OptimumValue')))


def transform(z, mu, omega):
    y = np.zeros_like(z)
    pos = z > 0
    neg = z < 0
    log_pos = np.log(z[pos])
    log_neg = np.log(-z[neg])
    y[pos] = np.exp(log_pos + mu[0] * (np.sin(omega[0] * log_pos) + np.sin(omega[1] * log_pos)))
    y[neg] = -np.exp(log_neg + mu[1] * (np.sin(omega[2] * log_neg) + np.sin(omega[3] * log_neg)))
    return y


def gnbg(X, p):
    X = np.atleast_2d(X)
    values = np.full((X.shape[0], p['comp_num']), np.inf)
    for k in range(p['comp_num']):
        z = (X - p['min_pos'][k]) @ p['rotation'][:, :, k].T
        t = transform(z, p['mu'][k], p['omega'][k])
        values[:, k] = p['sigma'][k] + np.sum(p['H'][k] * t * t, axis=1) ** p['lam'][k]
    return values.min(axis=1) - p['optimum']


class Counter:
    def __init__(self, p):
        self.p = p
        self.fes = 0
        self.best = np.inf
        self.history = np.empty(p['max_evals'] // STEP_HISTORY)

    def done(self):
        return self.fes >= self.p['max_evals'] or self.best < self.p['threshold']

    def evaluate(self, X):
        X = np.atleast_2d(X)
        size = len(X)
        errors = gnbg(X[:self.p['max_evals'] - self.fes], self.p)
        running = np.minimum.accumulate(np.r_[self.best, errors])[1:]
        hit = np.where(running < self.p['threshold'])[0]
        if hit.size:
            running = running[:hit[0] + 1]
        numbers = self.fes + np.arange(1, len(running) + 1)
        marks = numbers % STEP_HISTORY == 0
        self.history[numbers[marks] // STEP_HISTORY - 1] = running[marks]
        if len(running):
            self.fes += len(running)
            self.best = running[-1]
        if len(errors) < size:
            errors = np.r_[errors, np.full(size - len(errors), np.inf)]
        return errors

    def finish(self):
        filled = self.fes // STEP_HISTORY
        self.history[filled:] = self.best
        return self.history


def ga(p, rng, c):
    n, D, lb, ub = 50, p['D'], p['lb'], p['ub']
    pop = rng.uniform(lb, ub, (n, D))
    scores = c.evaluate(pop)
    elite_n = int(n * 0.1)
    m = n - elite_n
    cumulative = np.cumsum(np.arange(n, 0, -1) / (n * (n + 1) / 2))
    while not c.done():
        order = np.argsort(scores)
        a = pop[order[np.minimum(np.searchsorted(cumulative, rng.random(m)), n - 1)]]
        b = pop[order[np.minimum(np.searchsorted(cumulative, rng.random(m)), n - 1)]]
        points = rng.integers(1, D, m)
        cross = (np.arange(D) >= points[:, None]) & (rng.random(m) < 0.9)[:, None]
        children = np.where(cross, b, a)
        mask = rng.random((m, D)) < 0.1
        children = np.clip(children + mask * rng.normal(0, 0.01 * (ub - lb), (m, D)), lb, ub)
        pop = np.r_[pop[order[:elite_n]], children]
        scores = np.r_[scores[order[:elite_n]], c.evaluate(children)]


def de(p, rng, c, variant):
    n, D, lb, ub = 30, p['D'], p['lb'], p['ub']
    pop = rng.uniform(lb, ub, (n, D))
    scores = c.evaluate(pop)
    F = np.full(n, 0.5)
    CR = np.full(n, 0.9 if variant == 'jDE' else 0.8)
    while not c.done():
        f_new, cr_new = F.copy(), CR.copy()
        if variant == 'jDE':
            change = rng.random(n) < 0.1
            f_new[change] = 0.1 + rng.random(change.sum()) * 0.8
            change = rng.random(n) < 0.1
            cr_new[change] = rng.random(change.sum())
        r = rng.random((n, n))
        r[np.arange(n), np.arange(n)] = 2
        r1, r2, r3 = np.argsort(r, axis=1)[:, :3].T
        if variant == 'Best/1':
            v = pop[np.argmin(scores)] + f_new[:, None] * (pop[r1] - pop[r2])
        else:
            v = pop[r1] + f_new[:, None] * (pop[r2] - pop[r3])
        mask = rng.random((n, D)) < cr_new[:, None]
        mask[np.arange(n), rng.integers(D, size=n)] = True
        trials = np.where(mask, np.clip(v, lb, ub), pop)
        values = c.evaluate(trials)
        better = values <= scores
        pop[better] = trials[better]
        scores[better] = values[better]
        F[better], CR[better] = f_new[better], cr_new[better]


def pso(p, rng, c, w, coef, topology):
    n, D, lb, ub = 30, p['D'], p['lb'], p['ub']
    vmax = 0.2 * (ub - lb)
    x = rng.uniform(lb, ub, (n, D))
    v = rng.uniform(-vmax, vmax, (n, D))
    pbest = x.copy()
    pbest_scores = c.evaluate(x)
    neighbours = np.array([[(i - 1) % n, i, (i + 1) % n] for i in range(n)])
    while not c.done():
        inertia = 0.8 - 0.5 * c.fes / p['max_evals'] if w is None else w
        if topology == 'star':
            leader = pbest[np.argmin(pbest_scores)]
        else:
            leader = pbest[neighbours[np.arange(n), np.argmin(pbest_scores[neighbours], axis=1)]]
        v = inertia * v + coef * rng.random((n, D)) * (pbest - x) + coef * rng.random((n, D)) * (leader - x)
        v = np.clip(v, -vmax, vmax)
        x = x + v
        inside = np.all((x >= lb) & (x <= ub), axis=1)
        if not inside.any():
            continue
        ids = np.where(inside)[0]
        values = c.evaluate(x[ids])
        better = values < pbest_scores[ids]
        pbest[ids[better]] = x[ids[better]]
        pbest_scores[ids[better]] = values[better]


def soma(p, rng, c, variant):
    n, D, lb, ub = 20, p['D'], p['lb'], p['ub']
    steps = np.arange(0.11, 3.0, 0.11)
    pop = rng.uniform(lb, ub, (n, D))
    scores = c.evaluate(pop)
    while not c.done():
        new_pop, new_scores = pop.copy(), scores.copy()
        best_id = np.argmin(scores)
        for i in range(n):
            if c.done():
                break
            if variant == 'All-To-Best':
                if i == best_id:
                    continue
                leaders = [best_id]
            elif variant == 'All-To-Random':
                leaders = [rng.choice([j for j in range(n) if j != i])]
            else:
                leaders = [j for j in range(n) if j != i]
            paths = []
            for leader in leaders:
                prt = rng.random(D) < 0.3
                if not prt.any():
                    prt[rng.integers(D)] = True
                paths.append(pop[i] + (pop[leader] - pop[i]) * steps[:, None] * prt)
            paths = np.vstack(paths)
            outside = (paths < lb) | (paths > ub)
            paths[outside] = rng.uniform(lb, ub, outside.sum())
            values = c.evaluate(paths)
            j = np.argmin(values)
            if values[j] < new_scores[i]:
                new_pop[i], new_scores[i] = paths[j], values[j]
        pop, scores = new_pop, new_scores


def run(p, algorithm, seed):
    rng = np.random.default_rng(seed)
    c = Counter(p)
    if algorithm == 'GA':
        ga(p, rng, c)
    elif algorithm.startswith('DE') or algorithm == 'jDE':
        de(p, rng, c, algorithm.replace('DE ', ''))
    elif algorithm == 'PSO w 0.8→0.3':
        pso(p, rng, c, None, 2.0, 'star')
    elif algorithm == 'PSO w 0.7 hvězda':
        pso(p, rng, c, 0.7, 1.49618, 'star')
    elif algorithm == 'PSO w 0.7 kruh':
        pso(p, rng, c, 0.7, 1.49618, 'ring')
    else:
        soma(p, rng, c, algorithm.replace('SOMA ', ''))
    return c.best, c.fes, c.finish()


def file_name(number, algorithm):
    return RUNS_DIR / f"f{number}_{algorithm.replace('/', '').replace(' ', '_').replace('→', '-')}.npz"


def task(args):
    number, algorithm = args
    path = file_name(number, algorithm)
    if path.exists():
        return
    p = load_problem(number)
    results = [run(p, algorithm, seed) for seed in range(RUNS)]
    np.savez(path, best=[r[0] for r in results], fes=[r[1] for r in results], history=np.array([r[2] for r in results]))
    print(f'f{number} {algorithm}: průměr {np.mean([r[0] for r in results]):.4g}', flush=True)


def main():
    tasks = [(number, algorithm) for number in FUNCTIONS for algorithm in ALGORITHMS]
    with Pool() as pool:
        pool.map(task, tasks, chunksize=1)
    rows = []
    for number, algorithm in tasks:
        data = np.load(file_name(number, algorithm))
        best = data['best']
        rows.append(dict(funkce=f'f{number}', algoritmus=algorithm, prumer=best.mean(), std=best.std(),
                         median=np.median(best), min=best.min(), max=best.max(),
                         uspesnost=np.mean(best < 1e-8), prumer_fes=data['fes'].mean()))
    pd.DataFrame(rows).to_csv(OUTPUT / 'statistiky.csv', index=False)
    for number in FUNCTIONS:
        fig, ax = plt.subplots(figsize=(10, 6))
        for algorithm in ALGORITHMS:
            history = np.load(file_name(number, algorithm))['history'].mean(axis=0)
            ax.plot(np.arange(1, len(history) + 1) * STEP_HISTORY, np.maximum(history, 1e-9), label=algorithm)
        ax.set(title=f'GNBG f{number} – průměrná chyba nejlepšího řešení ({RUNS} běhů)', xlabel='Počet ohodnocení účelové funkce',
               ylabel='Chyba f(x) − f*', yscale='log')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUTPUT / f'konvergence_f{number}.png', dpi=150)
        plt.close(fig)
    print('Hotovo:', OUTPUT)


if __name__ == '__main__':
    main()
