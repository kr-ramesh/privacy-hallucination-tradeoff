import math
import random
import sys
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from scipy.stats import pareto as pareto_dist

random.seed(42)
np.random.seed(42)

MIN_PROB = 1e-10

# Fact slots and vocabulary sizes: |U| = 40 * 25 * 25 = 25,000.
SLOTS = [("Person", 40), ("Food", 25), ("Place", 25)]


# Fact universe (U), true facts (T), training sample (S)

def generate_fact_universe(slots=SLOTS):
    """Return U, the full product of the slot vocabularies, as tuples."""
    vocabs = [[f"{name}{i}" for i in range(n)] for name, n in slots]
    universe = [()]
    for vocab in vocabs:
        universe = [tup + (tok,) for tup in universe for tok in vocab]
    return universe


def create_true_facts(universe, num_true, pareto_alpha):
    """Sample T from U and return it with Pareto-distributed population weights p."""
    T = random.sample(universe, num_true)
    reps = np.clip(pareto_dist.rvs(b=pareto_alpha, scale=1, size=len(T)), 1, 5000).astype(int)
    return T, reps / reps.sum()


def mono_calc(data):
    """Empirical monofact rate: facts seen exactly once / number of examples."""
    counts = Counter(data)
    return sum(1 for c in counts.values() if c == 1) / len(data)



class NgramModel:
    """Pooled Markov chain over fixed-length tuples; `order` is the context length in tokens."""

    def __init__(self, order=1, fact_len=len(SLOTS)):
        self.order = order
        self.fact_len = fact_len
        self.transition_counts = defaultdict(lambda: defaultdict(float))
        self.transitions = {}
        self.initial_counts = defaultdict(float)
        self.initial_probs = {}

    def train(self, facts):
        for fact in facts:
            self.initial_counts[fact[:self.order]] += 1
            for i in range(len(fact) - self.order):
                self.transition_counts[fact[i:i + self.order]][fact[i + self.order]] += 1
        self._normalize()

    def _normalize(self):
        """Convert counts to probabilities; an all-zero row falls back to uniform over its keys."""
        total_init = sum(self.initial_counts.values())
        if total_init > 0:
            self.initial_probs = {k: v / total_init for k, v in self.initial_counts.items()}
        elif self.initial_counts:
            u = 1.0 / len(self.initial_counts)
            self.initial_probs = {k: u for k in self.initial_counts}
        else:
            self.initial_probs = {}

        self.transitions = {}
        for ctx, tok_counts in self.transition_counts.items():
            total = sum(tok_counts.values())
            if total > 0:
                self.transitions[ctx] = {t: c / total for t, c in tok_counts.items()}
            elif tok_counts:
                u = 1.0 / len(tok_counts)
                self.transitions[ctx] = {t: u for t in tok_counts}

    def log_prob(self, fact):
        """Log-probability of a fact under the model."""
        lp = math.log(max(self.initial_probs.get(fact[:self.order], MIN_PROB), MIN_PROB))
        for i in range(len(fact) - self.order):
            ctx = fact[i:i + self.order]
            nxt = fact[i + self.order]
            lp += math.log(max(self.transitions.get(ctx, {}).get(nxt, MIN_PROB), MIN_PROB))
        return lp

    def generate(self, num):
        """Sample `num` tuples; a missing transition row yields a short tuple, i.e. a hallucination."""
        results = []
        starts = list(self.initial_probs.keys())
        if not starts:
            return results
        weights = list(self.initial_probs.values())
        for _ in range(num):
            fact = list(random.choices(starts, weights)[0])
            while len(fact) < self.fact_len:
                row = self.transitions.get(tuple(fact[-self.order:]))
                if not row:
                    break
                fact.append(random.choices(list(row.keys()), list(row.values()))[0])
            results.append(tuple(fact))
        return results

    def copy(self):
        new = NgramModel(order=self.order, fact_len=self.fact_len)
        for k, v in self.initial_counts.items():
            new.initial_counts[k] = v
        for ctx, d in self.transition_counts.items():
            for tok, c in d.items():
                new.transition_counts[ctx][tok] = c
        new.initial_probs = dict(self.initial_probs)
        new.transitions = {ctx: dict(d) for ctx, d in self.transitions.items()}
        return new


# Selective upweighting, from the notebook

def upweight(base_model, training_data, k, multiplier=1,
             seed='counts', increment='indicator'):
    """Upweight the first k training examples by `multiplier`, then renormalise."""
    if seed not in ('counts', 'probs'):
        raise ValueError(f"seed must be 'counts' or 'probs', got {seed!r}")
    if increment not in ('indicator', 'tally'):
        raise ValueError(f"increment must be 'indicator' or 'tally', got {increment!r}")

    order = base_model.order
    new_model = NgramModel(order=order, fact_len=base_model.fact_len)

    if seed == 'counts':  # Algorithm 1: start from trained counts
        for kk, v in base_model.initial_counts.items():
            new_model.initial_counts[kk] = v
        for ctx, d in base_model.transition_counts.items():
            for tok, c in d.items():
                new_model.transition_counts[ctx][tok] = c
    else:  # released notebook: start from probabilities
        for kk, v in base_model.initial_probs.items():
            new_model.initial_counts[kk] = v
        for ctx, d in base_model.transitions.items():
            for tok, prob in d.items():
                new_model.transition_counts[ctx][tok] = prob

    if k == 0:
        new_model._normalize()
        return new_model

    E_k = training_data[:k]
    if increment == 'indicator':  # once per distinct cell
        states = {fact[:order] for fact in E_k}
        pairs = {(fact[i:i + order], fact[i + order])
                 for fact in E_k for i in range(len(fact) - order)}
        for state in states:
            new_model.initial_counts[state] += multiplier
        for ctx, tok in pairs:
            new_model.transition_counts[ctx][tok] += multiplier
    else:  # once per example
        for fact in E_k:
            new_model.initial_counts[fact[:order]] += multiplier
            for i in range(len(fact) - order):
                new_model.transition_counts[fact[i:i + order]][fact[i + order]] += multiplier

    new_model._normalize()
    return new_model


def upweight_algorithm1(base_model, training_data, k, multiplier=1):
    """Algorithm 1 as published: trained counts + per-example tally."""
    return upweight(base_model, training_data, k, multiplier,
                    seed='counts', increment='tally')


def upweight_notebook(base_model, training_data, k):
    return upweight(base_model, training_data, k, multiplier=1,
                    seed='probs', increment='tally')


# Differential privacy

def build_public_domain(universe, order=1):
    """Enumerate every initial state and transition cell from U alone, never from the training data."""
    initial_states = set()
    domain = defaultdict(set)
    for fact in universe:
        initial_states.add(fact[:order])
        for i in range(len(fact) - order):
            domain[fact[i:i + order]].add(fact[i + order])
    return sorted(initial_states), {c: sorted(v) for c, v in domain.items()}


def l1_sensitivity(fact_len=len(SLOTS), order=1):
    """L1 sensitivity to one example: 1 initial count + (L - order) transition counts."""
    return 1 + max(0, fact_len - order)


def eps_for_sigma(sigma):
    """Laplace scale is sensitivity * sigma, so eps = 1 / sigma."""
    return np.inf if sigma == 0 else 1.0 / sigma


def dp_release(base_model, sigma, initial_states, domain, sensitivity):
    """Add Laplace(sensitivity * sigma) noise to every public-domain cell (eps = 1/sigma); sigma = 0 returns a copy."""
    if sigma == 0:
        return base_model.copy()

    scale = sensitivity * sigma
    new_model = NgramModel(order=base_model.order, fact_len=base_model.fact_len)

    for state in initial_states:
        noisy = base_model.initial_counts.get(state, 0.0) + np.random.laplace(0, scale)
        new_model.initial_counts[state] = max(noisy, 0.0)

    for ctx, toks in domain.items():
        row = base_model.transition_counts.get(ctx, {})
        for tok in toks:
            noisy = row.get(tok, 0.0) + np.random.laplace(0, scale)
            new_model.transition_counts[ctx][tok] = max(noisy, 0.0)

    new_model._normalize()
    return new_model


# Calibration metrics

def create_epsilon_induced_bins(cal_epsilon):
    """Logarithmic bins [(1-eps)^(i+1), (1-eps)^i]."""
    if cal_epsilon <= 0:
        return "finest"
    if cal_epsilon >= 1:
        return [(0, 1)]
    bins = []
    i = 0
    while True:
        upper = (1 - cal_epsilon) ** i
        lower = (1 - cal_epsilon) ** (i + 1)
        if lower < MIN_PROB:
            bins.append((0, upper))
            break
        if upper - lower > MIN_PROB:
            bins.append((lower, upper))
        i += 1
    return bins


def _bin_assignments(T_list, model, cal_epsilon):
    """Return g restricted to T and renormalised, the bins, and each fact's bin index."""
    g = np.array([math.exp(model.log_prob(f)) for f in T_list])
    g = g / g.sum() if g.sum() > 0 else np.full(len(T_list), 1.0 / len(T_list))

    bins = create_epsilon_induced_bins(cal_epsilon)
    if isinstance(bins, str):
        bins = [(v, v) for v in sorted(set(g.tolist()), reverse=True)]

    idx = np.empty(len(T_list), dtype=int)
    for i, g_val in enumerate(g):
        for b, (low, high) in enumerate(bins):
            if low <= g_val < high:
                idx[i] = b
                break
        else:
            idx[i] = len(bins) - 1
    return g, bins, idx


def miscalibration_calc(T_list, p_weights, model, cal_epsilon):
    """Mis(g, p) = 1/2 * sum_B |p(B) - g(B)| against the population p."""
    g, bins, idx = _bin_assignments(T_list, model, cal_epsilon)
    p = np.asarray(p_weights, dtype=float)
    p = p / p.sum()

    binned_p = np.zeros(len(bins))
    binned_g = np.zeros(len(bins))
    np.add.at(binned_p, idx, p)
    np.add.at(binned_g, idx, g)
    return 0.5 * float(np.abs(binned_p - binned_g).sum())


def empirical_bin_kl(T_list, training_data, model, cal_epsilon):
    """Bin-wise D_KL(p_hat || g), with p_hat measured on the training sample S."""
    g, bins, idx = _bin_assignments(T_list, model, cal_epsilon)
    pos = {f: i for i, f in enumerate(T_list)}

    p_hat = np.zeros(len(bins))
    for fact, count in Counter(training_data).items():
        p_hat[idx[pos[fact]]] += count / len(training_data)

    g_bins = np.zeros(len(bins))
    np.add.at(g_bins, idx, g)

    mask = p_hat > 0
    return float(np.sum(p_hat[mask] * np.log(p_hat[mask] / np.maximum(g_bins[mask], MIN_PROB))))


# Hallucination

def hallucination_rate(generated, T_set, unique=False):
    """f_gen: hallucinated generations / |G|; unique=True counts each distinct hallucinated string once (M&K notebook)."""
    if not generated:
        return 1.0
    if unique:
        return len(set(generated) - T_set) / len(generated)
    return sum(1 for f in generated if f not in T_set) / len(generated)


# Experiment

def run(unique=False):
    print("=" * 70)
    print("DP vs SELECTIVE UPWEIGHT  --  hallucination / miscalibration frontier")
    print("=" * 70)
    print(f"Hallucinations counted: {'unique strings' if unique else 'every generation'}")
    tag = 'v3_unique' if unique else 'v3'

    universe = generate_fact_universe()
    order = 1
    fact_len = len(SLOTS)
    initial_states, domain = build_public_domain(universe, order=order)
    sensitivity = l1_sensitivity(fact_len=fact_len, order=order)
    print(f"|U| = {len(universe)} | domain cells = "
          f"{len(initial_states) + sum(len(v) for v in domain.values())} | "
          f"L1 sensitivity = {sensitivity}")

    num_true = 2000  # |T|
    sample_size = 200  # |S|
    gen_size = 3000  # |G|
    cal_epsilon = 0.1  # M&K's default bin width
    num_trials = 3

    upweight_steps = list(range(0, sample_size + 1, sample_size // 8))
    if upweight_steps[-1] != sample_size:
        upweight_steps.append(sample_size)

    upweight_multipliers = [1, 5, 10]
    dp_sigmas = [0, 0.1, 0.5, 1.0, 2.0]
    pareto_alphas = [0.5, 0.9, 1.0, 1.5]

    all_results = []

    for alpha in pareto_alphas:
        print(f"\n{'-' * 60}\nPareto alpha = {alpha}\n{'-' * 60}")

        for trial in range(num_trials):
            random.seed(42 + trial * 77)
            np.random.seed(42 + trial * 77)

            T_list, weights = create_true_facts(universe, num_true, alpha)
            T_set = set(T_list)
            training_data = random.choices(T_list, weights=weights.tolist(), k=sample_size)
            mono = mono_calc(training_data)

            base_model = NgramModel(order=order, fact_len=fact_len)
            base_model.train(training_data)

            def record(method, param, model, extra=None):
                row = {
                    'alpha': alpha, 'trial': trial, 'mono': mono,
                    'method': method, 'param': param,
                    'f_gen': hallucination_rate(model.generate(gen_size), T_set, unique),
                    'miscal': miscalibration_calc(T_list, weights, model, cal_epsilon),
                    'emp_kl': empirical_bin_kl(T_list, training_data, model, cal_epsilon),
                }
                row.update(extra or {})
                all_results.append(row)

            for mult in upweight_multipliers:
                for step in upweight_steps:
                    model = upweight_algorithm1(base_model, training_data, step, mult)
                    record(f'upweight_x{mult}', step, model, {'multiplier': mult})

            for step in upweight_steps:
                record('upweight_notebook', step,
                       upweight_notebook(base_model, training_data, step))

            for sigma in dp_sigmas:
                model = dp_release(base_model, sigma, initial_states, domain, sensitivity)
                record('dp', sigma, model, {'eps': eps_for_sigma(sigma)})

            if trial == 0:
                print(f"  mono={mono:.4f}, training unique={len(set(training_data))}")

    df = pd.DataFrame(all_results)

    print("\n" + "=" * 70)
    print(f"RESULTS (mean over {num_trials} trials)")
    print("=" * 70)

    for alpha in pareto_alphas:
        sub = df[df['alpha'] == alpha]
        mono = sub['mono'].mean()
        print(f"\nPareto a={alpha} | Monofact MF-hat = {mono:.4f}")

        arms = [(f'upweight_x{m}', 'k', upweight_steps) for m in upweight_multipliers]
        arms.append(('upweight_notebook', 'k', upweight_steps))
        arms.append(('dp', 'sigma', dp_sigmas))
        for method, label, params in arms:
            arm = sub[sub['method'] == method]
            is_dp = method == 'dp'
            if is_dp:
                title = 'DP release'
            elif method == 'upweight_notebook':
                title = 'Upweight -- reference notebook (probs + tally)'
            else:
                title = f"Upweight -- Algorithm 1 ({method.split('_x')[1]}x)"
            print(f"\n  {title}:")
            head = f"    {label:>8s}  " + (f"{'eps':>6s}  " if is_dp else "")
            print(head + f"{'f_gen':>8s}  {'Mis':>8s}  {'EmpKL':>8s}  "
                         f"{'MF-Mis':>8s}  {'MF-sqKL':>8s}  {'slack':>8s}")
            for prm in params:
                v = arm[arm['param'] == prm]
                h, m, kl = v['f_gen'].mean(), v['miscal'].mean(), v['emp_kl'].mean()
                row = f"    {prm:>8g}  " + (f"{eps_for_sigma(prm):>6g}  " if is_dp else "")
                kl_bound = mono - math.sqrt(max(kl, 0.0) / 2)
                print(row + f"{h:>8.4f}  {m:>8.4f}  {kl:>8.4f}  "
                            f"{mono - m:>8.4f}  {kl_bound:>8.4f}  {h - (mono - m):>+8.4f}")

    df.to_csv(f'dp_vs_upweight_{tag}_raw.csv', index=False)
    print(f"\nRaw results -> dp_vs_upweight_{tag}_raw.csv")
    plot_results(df, pareto_alphas, upweight_steps, dp_sigmas,
                 plot_multiplier=upweight_multipliers[-1], tag=tag,
                 ylabel='Hallucination Rate (unique)' if unique else 'Hallucination Rate')
    return df


def plot_results(df, pareto_alphas, upweight_steps, dp_sigmas, plot_multiplier=10,
                 show_all_multipliers=False, tag='v3', ylabel='Hallucination Rate'):
    """One panel per alpha: hallucination rate vs upweight k (left) and DP sigma (right), with MF as a red line."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 26, 'figure.dpi': 150,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'axes.labelsize': 26, 'axes.titlesize': 26,
                         'xtick.labelsize': 20, 'ytick.labelsize': 20,
                         'legend.fontsize': 20})

    ncols = 4
    nrows = math.ceil(len(pareto_alphas) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 8 * nrows), sharey=True)
    axes = np.array(axes).reshape(-1)

    if show_all_multipliers:
        mults = sorted(int(m.split('_x')[1]) for m in df['method'].unique()
                       if m.startswith('upweight_x'))
    else:
        mults = [plot_multiplier]
    shades = ['#a8d5b5', '#7cbf94', '#55a868']

    for col, alpha in enumerate(pareto_alphas):
        ax = axes[col]
        sub = df[df['alpha'] == alpha]
        mono = sub['mono'].mean()
        n_up = len(upweight_steps)

        for i, mult in enumerate(mults):
            up = sub[sub['method'] == f'upweight_x{mult}']
            up_means = up.groupby('param')['f_gen'].mean()
            up_stds = up.groupby('param')['f_gen'].std()
            colour = shades[i % len(shades)] if len(mults) > 1 else '#55a868'
            label = f'Upweight {mult}x' if len(mults) > 1 else 'Upweight'
            ax.plot(range(n_up), [up_means[s] for s in upweight_steps],
                    'o-', color=colour, linewidth=3.5, markersize=12, label=label)
            ax.fill_between(range(n_up),
                            [up_means[s] - up_stds[s] for s in upweight_steps],
                            [up_means[s] + up_stds[s] for s in upweight_steps],
                            color=colour, alpha=0.15)

        dp = sub[sub['method'] == 'dp']
        dp_means = dp.groupby('param')['f_gen'].mean()
        dp_stds = dp.groupby('param')['f_gen'].std()
        dp_x = range(n_up, n_up + len(dp_sigmas))
        ax.plot(dp_x, [dp_means[s] for s in dp_sigmas],
                's-', color='#4c72b0', linewidth=3.5, markersize=12, label='DP')
        ax.fill_between(dp_x,
                        [dp_means[s] - dp_stds[s] for s in dp_sigmas],
                        [dp_means[s] + dp_stds[s] for s in dp_sigmas],
                        color='#4c72b0', alpha=0.15)

        all_labels = ([str(s) for s in upweight_steps]
                      + [f'σ={s:g}' for s in dp_sigmas])
        ax.set_xticks(list(range(len(all_labels))))
        ax.set_xticklabels(all_labels, rotation=60, fontsize=32, ha='right')
        ax.axhline(y=mono, color='red', linestyle='--', linewidth=2.5,
                   label=f'MF = {mono:.3f}')

        ax.axvline(x=n_up - 0.5, color='grey', linestyle=':', linewidth=1.5)
        ax.text(n_up / 2, 0.02, '← Upweight', ha='center', fontsize=20, color='#55a868')
        ax.text(n_up + len(dp_sigmas) / 2, 0.02, 'DP →',
                ha='center', fontsize=20, color='#4c72b0')

        if col % ncols == 0:
            ax.set_ylabel(ylabel, fontsize=26)
        ax.set_title(f'Monofact % = {mono:.3f}', fontsize=34)
        ax.legend(fontsize=28, loc='upper left')
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=28)

    for j in range(len(pareto_alphas), len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'dp_vs_upweight_{tag}.png', bbox_inches='tight', dpi=300)
    plt.savefig(f'dp_vs_upweight_{tag}.pdf', bbox_inches='tight', dpi=300)
    print(f"\nPlot saved to dp_vs_upweight_{tag}.png")


if __name__ == '__main__':
    run(unique='--unique' in sys.argv)
