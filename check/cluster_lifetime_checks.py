"""The reduced flow of k clusters and its checks (asked by the paper-1 chat, note of 17 Dec 2026).

Tokens at the same point move together, so k clusters (sizes n_i, unit centres c_i) obey exactly
    dc_i/dt = g P_i V m_i,   m_i = sum_j w_ij c_j,   w_ij = n_j e^{beta c_i.c_j} / sum_l n_l e^{beta c_i.c_l},
P_i = I - c_i c_i^T.  Its Jacobian on the tangent spaces, in closed form:
    dF_i/dc_i = g [ P_i V (w_ii I + beta C_i) - (c_i.V m_i) I ],   C_i = sum_l w_il c_l c_l^T - m_i m_i^T
    dF_i/dc_j = g w_ij P_i V [ I + beta (c_j - m_i) c_i^T ]        (j != i)
A pinned cluster is one whose rows are frozen (not used below).  g = 1.  Writes cluster_lifetime_checks.json."""
import numpy as np, json
from scipy.integrate import solve_ivp, quad
out = {}
def weights(c, n, beta):
    S = beta * c @ c.T + np.log(n)[None, :]
    W = np.exp(S - S.max(1, keepdims=True)); return W / W.sum(1, keepdims=True)
def F(c, n, beta, V):
    Y = (weights(c, n, beta) @ c) @ V.T
    return Y - (Y * c).sum(1, keepdims=True) * c
def tangent_basis(c):
    k, d = c.shape; T = np.zeros((k*d, k*(d-1)))
    for i in range(k):
        Q, _ = np.linalg.qr(np.c_[c[i], np.eye(d)]); T[i*d:(i+1)*d, i*(d-1):(i+1)*(d-1)] = Q[:, 1:d]
    return T
def J_formula(c, n, beta, V):
    k, d = c.shape; W = weights(c, n, beta); M = W @ c; J = np.zeros((k*d, k*d)); I = np.eye(d)
    for i in range(k):
        P = I - np.outer(c[i], c[i]); C = (c.T * W[i]) @ c - np.outer(M[i], M[i])
        for j in range(k):
            if i == j: B = P @ V @ (W[i, i]*I + beta*C) - (c[i] @ V @ M[i]) * I
            else:      B = W[i, j] * P @ V @ (I + beta*np.outer(c[j] - M[i], c[i]))
            J[i*d:(i+1)*d, j*d:(j+1)*d] = B
    T = tangent_basis(c); return T.T @ J @ T
def J_numeric(c, n, beta, V, h=1e-6):
    k, d = c.shape; x0 = c.ravel(); J = np.zeros((k*d, k*d))
    for a in range(k*d):
        e = np.zeros(k*d); e[a] = h
        J[:, a] = (F((x0+e).reshape(k, d), n, beta, V) - F((x0-e).reshape(k, d), n, beta, V)).ravel()/(2*h)
    T = tangent_basis(c); return T.T @ J @ T
sig = lambda z: 1/(1+np.exp(-z))
rng = np.random.default_rng(1)

# 0. the closed-form Jacobian against finite differences, at random (non-equilibrium) cluster states
worst = 0
for trial in range(12):
    k = int(rng.integers(2, 6)); d = int(rng.integers(2, 6)); beta = float(rng.uniform(0.3, 4))
    c = rng.standard_normal((k, d)); c /= np.linalg.norm(c, axis=1, keepdims=True)
    n = rng.integers(1, 9, k).astype(float); lam = np.sort(rng.uniform(0.2, 1.0, d))[::-1]; V = np.diag(lam)
    worst = max(worst, np.abs(J_formula(c, n, beta, V) - J_numeric(c, n, beta, V)).max())
print(f"0. Jacobian formula vs finite differences, 12 random states, any sizes, diagonal V: max diff {worst:.1e}")
out['jacobian_formula_max_diff'] = worst

# 1. k = 2, antipodal, V = I  ->  2 sigma(-2 beta), multiplicity d - 1
w1 = 0
for beta in [0.3, 1.0, 2.5, 6.0]:
    for d in [2, 3, 8]:
        c = np.zeros((2, d)); c[0, 0] = 1; c[1, 0] = -1
        ev = np.sort(np.linalg.eigvals(J_formula(c, np.ones(2), beta, np.eye(d))).real)[::-1]
        top = ev[:d-1]; w1 = max(w1, np.abs(top - 2*sig(-2*beta)).max(), np.abs(ev[d-1:]).max())
print(f"1. antipodal pair, V = I: top d-1 eigenvalues = 2 sigma(-2 beta), the rest zero (rotations): max diff {w1:.1e}   PASS" if w1 < 1e-9 else f"1. FAIL {w1}")
out['check1_max_diff'] = w1

# 2. k = 2, n1 != n2, diagonal V  ->  Altafini's Lemma 10 (the 2x2 block per transverse direction)
def lemma10_block(n1, n2, beta, lk, lj):
    a1, a2 = np.exp(beta*lk*0+beta), np.exp(-beta)
    b1 = n1*a1 + n2*a2; b2 = n1*a2 + n2*a1; d1 = (n1*a1 - n2*a2)/b1; d2 = (n2*a1 - n1*a2)/b2
    # reduced (cluster-centre) block: the collective modes of Lemma 10
    a = -d1*lk + lj*n1*a1/b1; b = lj*n2*a2/b1; cc = lj*n1*a2/b2; dd = -d2*lk + lj*n2*a1/b2
    r = np.sqrt((a-dd)**2 + 4*b*cc); return (a+dd+r)/2, (a+dd-r)/2
w2 = 0
for (n1, n2, beta, v) in [(5,5,0.7,0.8),(8,3,0.9,1.0),(8,3,0.9,0.7),(12,2,0.6,0.9),(12,2,1.5,0.9),(7,1,2.0,0.5),(3,2,0.4,1.0)]:
    c = np.array([[1.0,0,0],[-1.0,0,0]]); V = np.diag([1.0, v, v])
    ev = np.sort(np.linalg.eigvals(J_formula(c, np.array([n1, n2], float), beta, V)).real)[::-1]
    gp, gm = lemma10_block(n1, n2, beta, 1.0, v); pred = np.sort([gp, gp, gm, gm])[::-1]
    w2 = max(w2, np.abs(ev - pred).max())
    if v == 1.0:
        closed = n2/(n1*np.exp(2*beta)+n2) + n1/(n2*np.exp(2*beta)+n1); w2 = max(w2, abs(ev[0]-closed))
print(f"2. two clusters, unequal sizes, diagonal V: reduced spectrum = Lemma 10 collective eigenvalues; V = I gives n2/(n1 e^(2b)+n2) + n1/(n2 e^(2b)+n1): max diff {w2:.1e}   PASS" if w2 < 1e-9 else f"2. FAIL {w2}")
out['check2_max_diff'] = w2

# 3. two clusters at a general angle are NOT at rest: exact reduced equation for the angle, V = I
#    d theta/dt = - sin(theta) [ n2 e^{b cos}/(n1 e^b + n2 e^{b cos}) + n1 e^{b cos}/(n2 e^b + n1 e^{b cos}) ]
def rate(th, n1, n2, beta):
    e = np.exp(beta*(np.cos(th)-1)); return np.sin(th)*(n2*e/(n1+n2*e) + n1*e/(n2+n1*e))
def T_exact(th0, th1, n1, n2, beta): return quad(lambda th: 1/rate(th, n1, n2, beta), th1, th0, limit=200)[0]
def T_full(th0, th1, n1, n2, beta, d=3):
    c = np.zeros((2, d)); c[0, 0] = 1; c[1, 0] = np.cos(th0); c[1, 1] = np.sin(th0); n = np.array([n1, n2], float)
    def f(t, x):
        cc = x.reshape(2, d); cc = cc/np.linalg.norm(cc, axis=1, keepdims=True); return F(cc, n, beta, np.eye(d)).ravel()
    ev = lambda t, x: np.arccos(np.clip(x[:d] @ x[d:]/np.linalg.norm(x[:d])/np.linalg.norm(x[d:]), -1, 1)) - th1
    ev.terminal = True
    s = solve_ivp(f, (0, 1e12), c.ravel(), events=ev, method='LSODA', rtol=1e-10, atol=1e-12); return s.t_events[0][0]
print("3. lifetime of two clusters at inner product alpha (time to come within 0.2 rad), V = I")
print("     alpha   n1 n2  beta    simulated      exact integral   e^{b(1-a)}/(b(1-a^2)(n1/n2+n2/n1))   ratio sim/law   bound (eps/n)e^{(1-a)b}, eps=0.1")
rows = []
for alpha, n1, n2 in [(0.0, 4, 4), (-0.5, 4, 4), (-0.5, 6, 2), (0.3, 5, 5)]:
    th0 = np.arccos(alpha); Ts = []
    for beta in [4.0, 6.0, 8.0, 10.0]:
        ts = T_full(th0, 0.2, n1, n2, beta); te = T_exact(th0, 0.2, n1, n2, beta)
        law = np.exp(beta*(1-alpha))/(beta*(1-alpha**2)*(n1/n2+n2/n1)); bound = 0.1/(n1+n2)*np.exp((1-alpha)*beta)
        Ts.append(ts); rows.append(dict(alpha=alpha, n1=n1, n2=n2, beta=beta, sim=ts, exact=te, law=law, bound=bound))
        print(f"     {alpha:+.1f}    {n1}  {n2}   {beta:4.1f}   {ts:12.4e}   {te:12.4e}        {law:12.4e}                     {ts/law:6.3f}          {bound:10.3e}")
    slope = np.polyfit([4.0, 6.0, 8.0, 10.0], np.log(Ts), 1)[0]
    print(f"       slope of ln(lifetime) against beta: {slope:.3f}   (1 - alpha = {1-alpha:.3f})")
    rows.append(dict(alpha=alpha, n1=n1, n2=n2, slope=slope, one_minus_alpha=1-alpha))
out['check3'] = rows

# 4. k equal clusters on a regular simplex, V = I: closed forms (found from k = 3, 4, 5; tested here to k = 7)
def simplex(k, d):
    E = np.eye(k); C = E - E.mean(0); C /= np.linalg.norm(C, axis=1, keepdims=True)
    B = np.linalg.svd(C)[2][:k-1]; X = np.zeros((k, d)); X[:, :k-1] = C @ B.T; return X
w4 = 0; bad = 0
for k in [3, 4, 5, 6, 7]:
    for beta in [0.5, 1.0, 2.0, 3.5, 6.0]:
        for d in [k-1, k, k+2]:
            wo = 1/(np.exp(beta*k/(k-1)) + k - 1)
            pred = [k*wo]*(d-k+1) + [k*wo*((k-2)/(k-1) + beta*k/(k-1)**2)]*(k-1) + [2*beta*k*wo/(k-1)]*(k*(k-3)//2)
            ev = np.sort(np.linalg.eigvals(J_formula(simplex(k, d), np.ones(k), beta, np.eye(d))).real)[::-1]
            pred = np.sort(np.array(pred + [0.0]*(len(ev)-len(pred))))[::-1]
            if len(pred) != len(ev): bad += 1; continue
            w4 = max(w4, np.abs(ev - pred).max())
print(f"4. regular simplex, k = 3..7, five beta, three dimensions each (75 cases): out-of-span k w, in-span k w[(k-2)/(k-1) + beta k/(k-1)^2] (x k-1) and 2 beta k w/(k-1) (x k(k-3)/2), w = 1/(e^(beta k/(k-1)) + k - 1): max diff {w4:.1e}, count mismatches {bad}")
out['simplex_max_diff'] = w4; out['simplex_count_mismatch'] = bad
json.dump(out, open('cluster_lifetime_checks.json', 'w'), indent=1, default=float)
