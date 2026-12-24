#!/usr/bin/env python3
"""Round 14 (registered 25 Dec 2026, committed before any run).  THE THIRD LABEL: ONE NUMBER.

Model: tokens x_i on the unit sphere in dimension d, dx_i/dt = P_i xbar_i, xbar_i = sum_j A_ij x_j,
A_ij = softmax_j(beta x_i.x_j), P_i = I - x_i x_i^T (value map = identity, gain = 1). Pinned tokens enter the sums and
do not move. Three labels: pinned positions at 120 degrees on a great circle, m pinned tokens on each. N free tokens
start uniform on the sphere.

Known before this run (rounds 12b and 13 of the paper's checks):
  two-label law      beta2(d,N,m) = 1.2563 * d**0.40316 * N**0.14058 * m**(-0.71274)   (a fit)
  three labels, m=1, N=24: half the runs keep ALL THREE labels at beta = 6.43 (d=8) and 7.5 (d=16); at d=32 the
  half-point was above the largest beta run (9 of 20 at 11.5).

REGISTERED PREDICTION.  beta3 = sharpness at which half of 20 runs end with all three labels holding tokens (linear
interpolation of the count through 10).  For each of the five configurations below,
        beta3  is within 20 %  of  1.40 * beta2(d, N, m).
  A (d,N,m) = (32,24,1)   betas  9.5, 11, 12.5, 14, 16        prediction 11.12
  B          (64,24,2)    betas  6.5,  8,  9, 10.5, 12        prediction  8.97
  C          (64,24,4)    betas  3.5, 4.5, 5.5, 6.5, 8        prediction  5.47
  D          (16,24,2)    betas  3.5, 4.3, 5.1, 6, 7.2        prediction  5.13
  E          (16,12,1)    betas  5.5, 6.5, 7.6, 8.8, 10.5     prediction  7.63
If the count does not cross 10 on a grid, the rule is NOT MET for that configuration.
Also reported, no rule: the half-point of "at least two labels hold tokens" where it falls on the grid.

END OF A RUN (changed from round 13, where a cut of 0.05 wrongly left resting states as unsettled): a run ends when
every free token is within chord 0.25 of a pinned position; it is then continued for 200 time units and each token
is assigned to its nearest pinned position. A run that has not ended at t = 1e7 is UNSETTLED.
Seeds: numpy default_rng(2000 + s), s = 0..19, initial tokens = normalised standard normal vectors.

Usage:   python3 three_labels_factor.py            (all five configurations, all cores)
         python3 three_labels_factor.py --smoke    (a 1-minute test: one configuration, 2 seeds, one beta)
Output:  three_labels_factor_result.json in the current folder; progress on the screen.
"""
import json, sys, time, platform, os
import numpy as np
from scipy.integrate import solve_ivp
from multiprocessing import Pool, cpu_count

CONFIGS = {'A': (32, 24, 1, (9.5, 11, 12.5, 14, 16)),
           'B': (64, 24, 2, (6.5, 8, 9, 10.5, 12)),
           'C': (64, 24, 4, (3.5, 4.5, 5.5, 6.5, 8)),
           'D': (16, 24, 2, (3.5, 4.3, 5.1, 6, 7.2)),
           'E': (16, 12, 1, (5.5, 6.5, 7.6, 8.8, 10.5))}
SEEDS = 20
FACTOR = 1.40

def law2(d, N, m):
    return 1.2562804716 * d**0.40316 * N**0.14058 * m**(-0.71274)

def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)

def one_run(job):
    key, d, N, m, beta, seed = job
    P = np.zeros((3 * m, d))
    for k in range(3):
        P[k * m:(k + 1) * m, 0] = np.cos(2 * np.pi * k / 3)
        P[k * m:(k + 1) * m, 1] = np.sin(2 * np.pi * k / 3)
    L = P[::m]                                   # the three label positions
    def F(X):
        A = np.vstack([X, P]); S = beta * X @ A.T
        W = np.exp(S - S.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
        M = W @ A
        return M - (M * X).sum(1, keepdims=True) * X
    rhs = lambda t, y: F(unit(y.reshape(-1, d))).ravel()
    def ev(t, y):
        X = unit(y.reshape(-1, d))
        return np.linalg.norm(X[:, None] - L[None], axis=2).min(1).max() - 0.25
    ev.terminal = True; ev.direction = -1
    X0 = unit(np.random.default_rng(2000 + seed).standard_normal((N, d)))
    so = solve_ivp(rhs, [0, 1e7], X0.ravel(), events=ev, rtol=1e-8, atol=1e-10, method='LSODA')
    t_end = float(so.t[-1]); settled = len(so.t_events[0]) > 0
    X = unit(so.y[:, -1].reshape(-1, d))
    if settled:
        so2 = solve_ivp(rhs, [0, 200.0], X.ravel(), rtol=1e-8, atol=1e-10, method='LSODA')
        X = unit(so2.y[:, -1].reshape(-1, d))
    D = np.linalg.norm(X[:, None] - L[None], axis=2); near = D.argmin(1)
    split = sorted([int((near == j).sum()) for j in range(3)], reverse=True)
    return dict(key=key, beta=beta, seed=seed, settled=bool(settled), t_end=t_end,
                labels_holding=int(sum(1 for s in split if s > 0)) if settled else None,
                split=split, max_chord_to_label=float(D.min(1).max()))

def half_point(betas, counts):
    for i in range(len(betas) - 1):
        if counts[i] < 10 <= counts[i + 1]:
            return float(betas[i] + (10 - counts[i]) / (counts[i + 1] - counts[i]) * (betas[i + 1] - betas[i]))
    return None

def main():
    smoke = '--smoke' in sys.argv
    jobs = []
    for key, (d, N, m, betas) in CONFIGS.items():
        if smoke and key != 'D': continue
        for beta in (betas[2:3] if smoke else betas):
            for seed in range(2 if smoke else SEEDS):
                jobs.append((key, d, N, m, beta, seed))
    jobs.sort(key=lambda j: -j[4] * (1 + 0.01 * j[1]))        # longest first
    t0 = time.time(); res = []
    with Pool(cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
            res.append(r)
            print(f"[{i}/{len(jobs)}] {r['key']} beta={r['beta']} seed={r['seed']} labels={r['labels_holding']} "
                  f"t_end={r['t_end']:.3g}  ({time.time() - t0:.0f} s)", flush=True)
    out = dict(script='three_labels_factor.py', round=14, smoke=smoke, seconds=time.time() - t0,
               machine=dict(platform=platform.platform(), cores=cpu_count(), python=sys.version.split()[0],
                            numpy=np.__version__, scipy=__import__('scipy').__version__),
               factor=FACTOR, configs={}, runs=res)
    for key, (d, N, m, betas) in CONFIGS.items():
        rr = [r for r in res if r['key'] == key]
        if not rr: continue
        bs = sorted({r['beta'] for r in rr}); table = []
        for b in bs:
            c = [r['labels_holding'] for r in rr if r['beta'] == b]
            table.append(dict(beta=b, three=c.count(3), two=c.count(2), one=c.count(1), unsettled=c.count(None)))
        h3 = half_point(bs, [t['three'] for t in table]); h2 = half_point(bs, [t['three'] + t['two'] for t in table])
        pred = FACTOR * law2(d, N, m)
        out['configs'][key] = dict(d=d, N=N, m=m, table=table, half_all_three=h3, half_at_least_two=h2,
                                   two_label_law=law2(d, N, m), prediction=pred,
                                   met=bool(h3 is not None and abs(h3 / pred - 1) <= 0.20))
        print(key, (d, N, m), 'half(all three) =', h3, ' prediction =', round(pred, 2), ' met =', out['configs'][key]['met'])
        for t in table: print('    ', t)
    fn = 'three_labels_factor_smoke.json' if smoke else 'three_labels_factor_result.json'
    json.dump(out, open(fn, 'w'), indent=1); print('written', fn, f'in {time.time() - t0:.0f} s')

if __name__ == '__main__':
    main()
