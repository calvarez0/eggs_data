"""Model comparison for the egg optimal-stopping game.

Five models of the keep/pass decision:

1. base       Bayesian updating that starts from the prior ("sign") samples and keeps
              learning from the park's eggs. Threshold from backward induction.
2. selection  Two hypotheses about the park: "same world as the prior" vs "new world,
              start from scratch". Uses whichever hypothesis is more probable.
3. averaging  Same two hypotheses, beliefs weighted by their probabilities.
4. ltm        Linear threshold model (Baumann et al., 2020): threshold t0 + delta*(position-1),
              ignores the prior samples.
5. online     Bayesian updating from a flat prior, learning only from the park's eggs
              (does not carry over the prior samples; cf. van de Wouw et al., 2024).

Every model turns a threshold t into a choice with a softmax:
    P(keep) = 1 / (1 + exp(-beta * (egg - t)))
The Bayesian models (1, 2, 3, 5) also have a bias gamma added to their threshold.

The generative model matches the game: an egg is worth 1 + Binomial(9, p) points.
The belief about p lives on a grid of 101 values, as in my_world_v5.py.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, xlogy, gammaln, digamma
from scipy.stats import binom, gamma as gamma_dist, norm as norm_dist

# ----------------------------------------------------------------------------------------
# Generative model (same as my_world_v5.py)
# ----------------------------------------------------------------------------------------
HYPOTHESES = np.linspace(0, 1, 101)
REWARDS = np.arange(1, 11)
N_BINOM = 9
HORIZON = 6                      # eggs per park; the 6th must be kept
LOG_UNIFORM = np.full(len(HYPOTHESES), -np.log(len(HYPOTHESES)))
# LIK[x-1, j] = P(egg = x | p = HYPOTHESES[j])
LIK = np.array([binom.pmf(x - 1, N_BINOM, HYPOTHESES) for x in REWARDS])
with np.errstate(divide='ignore'):
    LOG_LIK = np.log(LIK)

MODELS = ['base', 'selection', 'averaging', 'ltm', 'online']
MODEL_LABELS = {
    'base': '1. Base (prior carried over)',
    'selection': '2. Model selection',
    'averaging': '3. Model averaging',
    'ltm': '4. Linear threshold',
    'online': '5. Online only (no prior)',
}
BAYESIAN = ['base', 'selection', 'averaging', 'online']


def normalize_log(logp):
    return np.exp(logp - logsumexp(logp))


def prior_log_belief(prior_samples):
    """Log belief over p after seeing the prior samples, starting from a flat belief."""
    return LOG_UNIFORM + LOG_LIK[np.asarray(prior_samples) - 1].sum(axis=0)


def park_log_lik(S, n):
    """Log likelihood of n park eggs whose (value - 1) sum to S (binomial coefficients dropped:
    they are the same for every hypothesis and every model, so they cancel)."""
    return xlogy(S, HYPOTHESES) + xlogy(N_BINOM * n - S, 1 - HYPOTHESES)


def belief(model, log_sign, S, n, p_same_prior=0.5):
    """Belief over p (sums to 1) after n park eggs with success count S.
    Also returns P(same world as the prior) for the selection/averaging models (else None)."""
    ll = park_log_lik(S, n)
    if model == 'online':
        return normalize_log(LOG_UNIFORM + ll), None
    if model == 'base':
        return normalize_log(log_sign + ll), None
    # selection / averaging: two hypotheses about where the park's eggs come from
    log_sign_n = log_sign - logsumexp(log_sign)
    ev_same = logsumexp(log_sign_n + ll)          # marginal likelihood, "same world as the prior"
    ev_new = logsumexp(LOG_UNIFORM + ll)          # marginal likelihood, "new world"
    w_same = expit(ev_same - ev_new + np.log(p_same_prior) - np.log1p(-p_same_prior))
    post_same, post_new = normalize_log(log_sign + ll), normalize_log(LOG_UNIFORM + ll)
    if model == 'selection':
        return (post_same if w_same >= 0.5 else post_new), w_same
    if model == 'averaging':
        return w_same * post_same + (1 - w_same) * post_new, w_same
    raise ValueError(model)


def predictive(b):
    """Distribution over the next egg's points (1..10) under belief b."""
    return LIK @ b


def threshold_fixed(b, horizon):
    """Your compute_threshold: value of continuing with `horizon` eggs left, assuming the
    belief stays as it is now (backward induction on the posterior predictive)."""
    q = predictive(b)
    t = q @ REWARDS
    for _ in range(horizon - 1):
        t = q @ np.maximum(REWARDS, t)
    return t


def make_threshold_lookahead(model, log_sign):
    """Your compute_threshold_future: like threshold_fixed, but the agent anticipates that its
    belief will change after each future egg. Memoised on (S, n, horizon)."""
    @lru_cache(maxsize=None)
    def value(S, n, horizon):
        q = predictive(belief(model, log_sign, S, n)[0])
        if horizon == 1:
            return float(q @ REWARDS)
        return float(sum(q[x - 1] * max(x, value(S + x - 1, n + 1, horizon - 1)) for x in REWARDS))
    return value


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
LEVEL = {'good': 'high', 'bad': 'low'}


@dataclass
class Park:
    round: int
    prior_samples: list           # the 6 eggs shown before the park (the "sign"/prior)
    sequence: list                # all 6 eggs of the park, in order
    prior: str                    # 'high' / 'low' (what the prior samples looked like)
    park: str                     # 'high' / 'low' (what the park really was)
    eggs_opened: int = None
    points_kept: int = None

    @property
    def condition(self):
        return f'prior {self.prior}, park {self.park}'


@dataclass
class Participant:
    pid: str
    group: str
    parks: list
    # one row per voluntary decision (positions 1-5)
    park_idx: np.ndarray = field(default=None)
    position: np.ndarray = field(default=None)
    value: np.ndarray = field(default=None)
    keep: np.ndarray = field(default=None)

    @property
    def n(self):
        return len(self.keep)


PROLIFIC_ID = re.compile(r'[0-9a-f]{24}')


def exclusion_reason(session, events):
    """None if the session is a finished Prolific session, else why it is left out.
    Included sessions have a recorded Prolific participant ID, a real Prolific study ID (not a
    test or an unsaved Prolific preview), and a completed game."""
    if not PROLIFIC_ID.fullmatch(session.get('pid') or ''):
        return 'no Prolific participant ID (pilot or test run)'
    if not PROLIFIC_ID.fullmatch(session.get('prolificStudyId') or ''):
        return 'no real Prolific study ID (test or Prolific preview)'
    if not any(e['event'] == 'session_complete' for e in events):
        return "didn't finish the game"
    return None


def load_participants(data_dir, excluded=None):
    """Every finished Prolific session, with the full egg sequences of each park.
    Pass a list as `excluded` to collect (session, reason) for every session left out."""
    out = []
    for sess_file in sorted(Path(data_dir).glob('*/session.json')):
        sess = json.load(open(sess_file))
        events = [json.loads(l) for l in open(sess_file.parent / 'events.jsonl') if l.strip()]
        reason = exclusion_reason(sess, events)
        if reason:
            if excluded is not None:
                excluded.append((sess['sessionId'][-5:], reason))
            continue
        previews = {e['round']: e for e in events if e['event'] == 'preview_view'}
        decisions = [e for e in events if e['event'] == 'decision']
        parks = []
        for r in sorted(previews):
            pv = previews[r]
            parks.append(Park(round=r, prior_samples=list(pv['values']), sequence=list(sess['sequences'][r - 1]),
                              prior=LEVEL[pv['shown']], park=LEVEL[pv['world']]))
        rows = []
        for d in decisions:
            k = d['round'] - 1
            assert parks[k].sequence[d['position'] - 1] == d['value'], 'decision does not match stored sequence'
            if d['forced']:
                continue
            rows.append((k, d['position'], d['value'], d['response'] == 'accept'))
        for k, p in enumerate(parks):
            ds = [d for d in decisions if d['round'] - 1 == k]
            p.eggs_opened = ds[-1]['position']
            p.points_kept = ds[-1]['value']
        rows = np.array(rows)
        out.append(Participant(pid=sess["sessionId"][-5:], group="Prolific", parks=parks,
                               park_idx=rows[:, 0].astype(int), position=rows[:, 1].astype(int),
                               value=rows[:, 2].astype(float), keep=rows[:, 3].astype(bool)))
    return out


# ----------------------------------------------------------------------------------------
# Thresholds for every (park, position): they depend only on the eggs seen, not on choices
# ----------------------------------------------------------------------------------------
def park_thresholds(model, park, lookahead=False):
    """Threshold at positions 1..5 of a park (the current egg is included in the belief)."""
    log_sign = prior_log_belief(park.prior_samples)
    seq = np.asarray(park.sequence)
    value = make_threshold_lookahead(model, log_sign) if lookahead else None
    out = np.zeros(HORIZON - 1)
    for i in range(1, HORIZON):
        S, n, h = int((seq[:i] - 1).sum()), i, HORIZON - i
        out[i - 1] = value(S, n, h) if lookahead else threshold_fixed(belief(model, log_sign, S, n)[0], h)
    return out


def threshold_table(participant, lookahead=False):
    """{model: array (n_parks, 5)} of thresholds for the Bayesian models."""
    return {m: np.array([park_thresholds(m, p, lookahead) for p in participant.parks]) for m in BAYESIAN}


# ----------------------------------------------------------------------------------------
# Likelihood and fitting
# ----------------------------------------------------------------------------------------
PARAMS = {m: ['beta', 'gamma'] for m in BAYESIAN}
PARAMS['ltm'] = ['t0', 'delta', 'beta']
BOUNDS = {'beta': (1e-3, 30.0), 'gamma': (-6.0, 6.0), 't0': (-2.0, 12.0), 'delta': (-4.0, 4.0)}
STARTS = {'beta': [0.5, 2.0, 8.0], 'gamma': [-1.0, 0.0, 1.0], 't0': [3.0, 6.0], 'delta': [-1.0, 0.0]}


def thresholds_for(model, params, park_idx, position, T):
    if model == 'ltm':
        return params['t0'] + params['delta'] * (position - 1)
    return T[model][park_idx, position - 1] + params.get('gamma', 0.0)


def p_keep(model, params, value, park_idx, position, T):
    t = thresholds_for(model, params, park_idx, position, T)
    return expit(params['beta'] * (value - t))


def nll(model, params, value, park_idx, position, keep, T):
    p = np.clip(p_keep(model, params, value, park_idx, position, T), 1e-9, 1 - 1e-9)
    return -np.sum(np.where(keep, np.log(p), np.log1p(-p)))


# Weak priors on the parameters (MAP estimation). Without them, a participant whose choices are
# perfectly separable pushes beta to its bound, the model becomes certain, and a single
# unexpected choice on held-out data costs a huge penalty (cross-validation breaks down).
# The priors are the same for every model and deliberately broad.
LOG_PRIOR = {
    'beta': lambda b: gamma_dist.logpdf(b, a=2, scale=2),      # mode 2, mean 4
    'gamma': lambda g: norm_dist.logpdf(g, 0, 2),
    't0': lambda t: norm_dist.logpdf(t, 5.5, 3),
    'delta': lambda d: norm_dist.logpdf(d, 0, 2),
}


def fit(model, value, park_idx, position, keep, T, fixed=None, regularize=True):
    """Fit with several starting points: MAP with the weak priors above (default) or plain maximum
    likelihood (regularize=False). `fixed` pins parameters (e.g. {'gamma': 0}).
    Returns (params, negative log-likelihood at those params, number of free parameters)."""
    fixed = fixed or {}
    names = [p for p in PARAMS[model] if p not in fixed]
    bounds = [BOUNDS[p] for p in names]
    grids = np.array(np.meshgrid(*[STARTS[p] for p in names])).reshape(len(names), -1).T
    best = None

    def objective(x):
        params = {**fixed, **dict(zip(names, x))}
        penalty = -sum(LOG_PRIOR[n](params[n]) for n in names) if regularize else 0.0
        return nll(model, params, value, park_idx, position, keep, T) + penalty

    for x0 in grids:
        r = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    params = {**fixed, **dict(zip(names, best.x))}
    return params, nll(model, params, value, park_idx, position, keep, T), len(names)


def fit_participant(participant, T, model, fixed=None, mask=None):
    m = np.ones(participant.n, bool) if mask is None else mask
    return fit(model, participant.value[m], participant.park_idx[m], participant.position[m],
               participant.keep[m], T, fixed)


def leave_one_park_out(participant, T, model, fixed=None):
    """Held-out negative log-likelihood: fit on 11 parks, score the 12th, for every park."""
    total = 0.0
    for k in np.unique(participant.park_idx):
        test = participant.park_idx == k
        params, _, _ = fit_participant(participant, T, model, fixed, mask=~test)
        total += nll(model, params, participant.value[test], participant.park_idx[test],
                     participant.position[test], participant.keep[test], T)
    return total


# ----------------------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------------------
def simulate(participant, T, model, params, rng, n_sims=1):
    """Play the participant's 12 parks (same prior samples and egg sequences) with a model.
    Returns a list of dicts, one per simulated park, plus every simulated decision."""
    parks_out, decisions = [], []
    for s in range(n_sims):
        for k, park in enumerate(participant.parks):
            for i in range(1, HORIZON + 1):
                x = park.sequence[i - 1]
                if i == HORIZON:
                    parks_out.append({'sim': s, 'park_idx': k, 'condition': park.condition, 'prior': park.prior,
                                      'park': park.park, 'eggs_opened': i, 'points_kept': x})
                    break
                pk = float(p_keep(model, params, np.array([x]), np.array([k]), np.array([i]), T)[0])
                keep = rng.random() < pk
                decisions.append({'sim': s, 'park_idx': k, 'position': i, 'value': x, 'keep': keep,
                                  'p_keep': pk, 'condition': park.condition, 'prior': park.prior, 'park': park.park})
                if keep:
                    parks_out.append({'sim': s, 'park_idx': k, 'condition': park.condition, 'prior': park.prior,
                                      'park': park.park, 'eggs_opened': i, 'points_kept': x})
                    break
    return parks_out, decisions


def as_simulated_participant(participant, decisions):
    """A copy of a participant whose choices are a model's simulated choices (for recovery)."""
    d = decisions
    return Participant(pid=participant.pid, group='simulated', parks=participant.parks,
                       park_idx=np.array([r['park_idx'] for r in d]), position=np.array([r['position'] for r in d]),
                       value=np.array([r['value'] for r in d], float), keep=np.array([r['keep'] for r in d]))


# ----------------------------------------------------------------------------------------
# Group-level Bayesian model selection (Stephan et al., 2009; Rigoux et al., 2014)
# ----------------------------------------------------------------------------------------
def bms(lme, n_samples=100_000, seed=0, max_iter=1000, tol=1e-8):
    """Random-effects Bayesian model selection.
    lme: (n_participants, n_models) log model evidence, e.g. -BIC/2.
    Returns expected model frequencies, exceedance probabilities (xp), Bayesian omnibus
    risk (bor) and protected exceedance probabilities (pxp)."""
    lme = np.asarray(lme, float)
    n, K = lme.shape
    alpha0 = np.ones(K)
    alpha = alpha0.copy()
    for _ in range(max_iter):
        log_u = lme + digamma(alpha) - digamma(alpha.sum())
        g = np.exp(log_u - logsumexp(log_u, axis=1, keepdims=True))
        new = alpha0 + g.sum(axis=0)
        if np.max(np.abs(new - alpha)) < tol:
            alpha = new
            break
        alpha = new
    freq = alpha / alpha.sum()
    rng = np.random.default_rng(seed)
    r = rng.dirichlet(alpha, n_samples)
    xp = np.bincount(r.argmax(axis=1), minlength=K) / n_samples
    # free energy of the random-effects model vs the null (all models equally frequent)
    elog_r = digamma(alpha) - digamma(alpha.sum())
    log_u = lme + elog_r
    g = np.exp(log_u - logsumexp(log_u, axis=1, keepdims=True))
    F1 = (np.sum(g * (lme + elog_r - np.log(np.clip(g, 1e-300, None))))
          + gammaln(alpha0.sum()) - gammaln(alpha0).sum() + np.sum((alpha0 - 1) * elog_r)
          - (gammaln(alpha.sum()) - gammaln(alpha).sum() + np.sum((alpha - 1) * elog_r)))
    F0 = np.sum(logsumexp(lme, axis=1) - np.log(K))
    bor = expit(F0 - F1)
    pxp = (1 - bor) * xp + bor / K
    return {'freq': freq, 'xp': xp, 'bor': bor, 'pxp': pxp}
