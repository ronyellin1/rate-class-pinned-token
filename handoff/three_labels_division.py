#!/usr/bin/env python3
"""Round 15 (registered 25 Dec 2026, committed before any run).  THREE LABELS FROM A PREPARED DIVISION.

Model: as in round 14. Tokens x_i on the unit sphere in dimension d, dx_i/dt = P_i xbar_i, xbar_i = sum_j A_ij x_j,
A_ij = softmax_j(beta x_i.x_j), P_i = I - x_i x_i^T (value map = identity, gain = 1). Pinned tokens enter the sums and
do not move. Three labels: pinned positions at 120 degrees on a great circle, one pinned token on each (m = 1).
N = 24 free tokens.

WHAT IS NEW: THE START. In round 14 the free tokens started uniform on the sphere, and the third label showed no single
factor (ratio to the two-label law 1.10 to 1.51; 14 to 18 of 20 runs keeping all three at the largest beta). The
reading to be tested: what decides is how the free tokens divide among the three labels at the start, and the label
whose share is smallest is the one that is lost.
Here the division is set. A token "belongs" to the label it has the largest inner product with. The start is uniform
on the sphere CONDITIONED on the division (n0, n1, n2): normalised standard normal vectors are drawn one by one and
kept while the quota of their label is not full. Nothing else is prepared.
  divisions:   (8, 8, 8)   (4, 10, 10)   (2, 11, 11)        (label 0 has the small share)
  dimensions:  d = 8 and d = 16
  betas:       3, 4, 5, 6, 7, 8.5, 10, 12                   (same grid for every case)
  seeds:       numpy default_rng(3000 + s), s = 0..19

beta3 = sharpness at which half of 20 runs end with all three labels holding tokens (linear interpolation of the
count through 10). Known from random starts (round 13): beta3 = 6.43 at d = 8 and 7.5 at d = 16.

REGISTERED PREDICTIONS, each for d = 8 and for d = 16 separately.
  P1 (the smallest share sets the sharpness needed).  beta3(2,11,11) >= 1.15 * beta3(8,8,8), and beta3(4,10,10) lies
     between the two, with 10 % allowed at each end. If the count for (2,11,11) or (4,10,10) never reaches 10 on the
     grid while that of (8,8,8) does, the half-point is taken as above 12 and the comparison is made with 12.
     If the count for (8,8,8) does not cross 10 on the grid, P1 is NOT MET.
  P2 (the levelling-off comes from unequal division).  With (8,8,8), at beta = 12, at least 18 of 20 runs keep all three.
  P3 (an equal division is easier than a random one).  beta3(8,8,8) <= 6.43 at d = 8 and <= 7.5 at d = 16.
Reported, no rule: for each case the number of runs in which label 0 ends with exactly its starting share.

END OF A RUN (as in round 14): a run ends when every free token is within chord 0.25 of a pinned position; it is then
continued for 200 time units and each token is assigned to its nearest pinned position. Not ended at t = 1e7: UNSETTLED.

Usage:   python3 three_labels_division.py            (all cases, all cores)
         python3 three_labels_division.py --smoke    (a short test: one case, 2 seeds, one beta)
Output:  three_labels_division_result.json in the current folder; progress on the screen.
"""
import json, sys, time, platform, os
import numpy as np
from scipy.integrate import solve_ivp
from multiprocessing import Pool, cpu_count

DIVISIONS = ((8, 8, 8), (4, 10, 10), (2, 11, 11))
DIMS = (8, 16)
BETAS = (3, 4, 5, 6, 7, 8.5, 10, 12)
SEEDS = 20
RANDOM_START = {8: 6.43, 16: 7.5}

def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)

def labels(d):
    L = np.zeros((3, d))
    for k in range(3):
        L[k, 0] = np.cos(2 * np.pi * k / 3); L[k, 1] = np.sin(2 * np.pi * k / 3)
    return L

def prepared_start(d, div, seed):
    rng = np.random.default_rng(3000 + seed); L = labels(d)
    quota = list(div); rows = []; owner = []
    while sum(quota) > 0:
        x = rng.standard_normal(d); x /= np.linalg.norm(x)
        k = int(np.argmax(L @ x))
        if quota[k] > 0:
            quota[k] -= 1; rows.append(x); owner.append(k)
    return np.array(rows), owner

def one_run(job):
    key, d, div, beta, seed = job
    L = labels(d); P = L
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
    X0, owner = prepared_start(d, div, seed)
    so = solve_ivp(rhs, [0, 1e7], X0.ravel(), events=ev, rtol=1e-8, atol=1e-10, method='LSODA')
    t_end = float(so.t[-1]); settled = len(so.t_events[0]) > 0
    X = unit(so.y[:, -1].reshape(-1, d))
    if settled:
        so2 = solve_ivp(rhs, [0, 200.0], X.ravel(), rtol=1e-8, atol=1e-10, method='LSODA')
        X = unit(so2.y[:, -1].reshape(-1, d))
    D = np.linalg.norm(X[:, None] - L[None], axis=2); near = D.argmin(1)
    final = [int((near == j).sum()) for j in range(3)]
    stayed = int(sum(1 for i in range(len(owner)) if near[i] == owner[i]))
    return dict(key=key, d=d, division=list(div), beta=beta, seed=seed, settled=bool(settled), t_end=t_end,
                labels_holding=int(sum(1 for c in final if c > 0)) if settled else None,
                final=final, tokens_on_starting_label=stayed, max_chord_to_label=float(D.min(1).max()))

def half_point(betas, counts):
    for i in range(len(betas) - 1):
        if counts[i] < 10 <= counts[i + 1]:
            return float(betas[i] + (10 - counts[i]) / (counts[i + 1] - counts[i]) * (betas[i + 1] - betas[i]))
    return None

def main():
    smoke = '--smoke' in sys.argv
    jobs = []
    for d in DIMS:
        for div in DIVISIONS:
            key = f"d{d}-{div[0]}-{div[1]}-{div[2]}"
            if smoke and key != 'd8-4-10-10': continue
            for beta in ((6,) if smoke else BETAS):
                for seed in range(2 if smoke else SEEDS):
                    jobs.append((key, d, div, beta, seed))
    jobs.sort(key=lambda j: -j[3] * (1 + 0.01 * j[1]))        # longest first
    t0 = time.time(); res = []
    with Pool(cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
            res.append(r)
            print(f"[{i}/{len(jobs)}] {r['key']} beta={r['beta']} seed={r['seed']} labels={r['labels_holding']} "
                  f"final={r['final']} t_end={r['t_end']:.3g}  ({time.time() - t0:.0f} s)", flush=True)
    out = dict(script='three_labels_division.py', round=15, smoke=smoke, seconds=time.time() - t0,
               machine=dict(platform=platform.platform(), cores=cpu_count(), python=sys.version.split()[0],
                            numpy=np.__version__, scipy=__import__('scipy').__version__),
               cases={}, verdicts={}, runs=res)
    for d in DIMS:
        half = {}
        for div in DIVISIONS:
            key = f"d{d}-{div[0]}-{div[1]}-{div[2]}"
            rr = [r for r in res if r['key'] == key]
            if not rr: continue
            bs = sorted({r['beta'] for r in rr}); table = []
            for b in bs:
                sel = [r for r in rr if r['beta'] == b]; c = [r['labels_holding'] for r in sel]
                table.append(dict(beta=b, three=c.count(3), two=c.count(2), one=c.count(1), unsettled=c.count(None),
                                  label0_keeps_its_share=sum(1 for r in sel if r['settled'] and r['final'][0] == div[0])))
            h3 = half_point(bs, [t['three'] for t in table])
            if h3 is None and table[0]['three'] >= 10: h3 = float(bs[0])      # already at half on the lowest beta
            half[div] = h3
            out['cases'][key] = dict(d=d, division=list(div), table=table, half_all_three=h3)
            print(key, 'half(all three) =', h3)
            for t in table: print('    ', t)
        if smoke or len(half) < 3: continue
        he, hm, hs = half[DIVISIONS[0]], half[DIVISIONS[1]], half[DIVISIONS[2]]
        top = float(BETAS[-1])
        if he is None:
            p1 = False
        else:
            hm_, hs_ = (hm if hm is not None else top), (hs if hs is not None else top)
            p1 = bool(hs_ >= 1.15 * he and hm_ >= 0.90 * he and hm_ <= 1.10 * hs_)
        top_row = [t for t in out['cases'][f"d{d}-8-8-8"]['table'] if t['beta'] == BETAS[-1]][0]
        p2 = bool(top_row['three'] >= 18)
        p3 = bool(he is not None and he <= RANDOM_START[d])
        out['verdicts'][f"d{d}"] = dict(beta3_equal=he, beta3_middle=hm, beta3_small=hs, P1_met=p1,
                                        equal_division_at_top_beta=top_row['three'], P2_met=p2,
                                        random_start_beta3=RANDOM_START[d], P3_met=p3)
        print(f"d={d}:", out['verdicts'][f"d{d}"])
    fn = 'three_labels_division_smoke.json' if smoke else 'three_labels_division_result.json'
    json.dump(out, open(fn, 'w'), indent=1); print('written', fn, f'in {time.time() - t0:.0f} s')

if __name__ == '__main__':
    main()
