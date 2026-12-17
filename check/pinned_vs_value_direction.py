"""Pinned tokens against a dominant value direction.
Value map V = diag(1, v, v): on its own it sends everything to +-e0 (Altafini; Nguyen et al.).
Pins sit at positions NOT on that axis.  Question: down to which v do the labels stay with
their pins, and how far are they pulled off?  Idealised sketch, g = 1, d = 3, no mask."""
import numpy as np
g = 1.0
def rhs(X, mobile, beta, V):
    S = beta * X @ X.T
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    Y = (A @ X) @ V.T
    Y = Y - (Y * X).sum(axis=1, keepdims=True) * X
    Y[~mobile] = 0.0
    return g * Y
def run(pins, n, beta, v, T=600.0, dt=0.05, tilt=0.05, seed=0):
    rng = np.random.default_rng(seed)
    K = len(pins); V = np.diag([1.0, v, v])
    X = [p for p in pins]; own = [-1]*K
    for k, p in enumerate(pins):
        for _ in range(n):
            x = p + tilt * rng.standard_normal(3); X.append(x/np.linalg.norm(x)); own.append(k)
    X = np.array(X); own = np.array(own); mobile = own >= 0
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta, V); k2 = rhs(X + 0.5*dt*k1, mobile, beta, V)
        X = X + dt*k2; X /= np.linalg.norm(X, axis=1, keepdims=True)
    P = np.array(pins); near = np.argmax(X[mobile] @ P.T, axis=1)
    kept = (near == own[mobile]).mean()
    ang = np.degrees(np.arccos(np.clip((X[mobile] * P[own[mobile]]).sum(1), -1, 1)))
    onaxis = (np.abs(X[mobile][:, 0]) > 0.999).mean()
    return kept, ang.mean(), ang.max(), onaxis
def circ(deg):
    a = np.radians(deg); return np.array([np.cos(a), np.sin(a), 0.0])
n = 4
print("A. two pins at +-e1 (at right angles to the dominant direction e0), n = 4 free per pin")
print("   beta    v     kept   mean angle off pin   max   on +-e0")
for beta in [1.5, 2.5, 4.0]:
    for v in [1.0, 0.9, 0.7, 0.5, 0.3, 0.1]:
        k, a, m, o = run([circ(90), circ(270)], n, beta, v)
        print(f"   {beta:4.1f}  {v:4.2f}   {k:4.2f}      {a:6.2f}         {m:6.2f}   {o:4.2f}")
print("B. three pins at 30, 150, 270 degrees from e0, n = 4 free per pin")
print("   beta    v     kept   mean angle off pin   max   on +-e0")
for beta in [3.0, 4.0, 6.0]:
    for v in [1.0, 0.9, 0.7, 0.5, 0.3, 0.1]:
        k, a, m, o = run([circ(30), circ(150), circ(270)], n, beta, v)
        print(f"   {beta:4.1f}  {v:4.2f}   {k:4.2f}      {a:6.2f}         {m:6.2f}   {o:4.2f}")

# C. threshold in v for pins at +-e1 (an eigen-direction of V with eigenvalue v < 1)
def top_rate(n, m, beta, v):
    V = np.diag([1.0, v, v]); e1 = np.array([0, 1.0, 0])
    X = np.array([e1]*m + [-e1]*m + [e1]*n + [-e1]*n); N = len(X)
    mobile = np.array([False]*(2*m) + [True]*(2*n)); idx = np.where(mobile)[0]
    def f(z):
        Y = X.copy(); Y[idx] = z.reshape(-1, 3); return rhs(Y, mobile, beta, V)[idx].ravel()
    z0 = X[idx].ravel(); h = 1e-6; J = np.zeros((z0.size, z0.size))
    for k in range(z0.size):
        e = np.zeros(z0.size); e[k] = h; J[:, k] = (f(z0+e) - f(z0-e))/(2*h)
    return np.linalg.eigvals(J).real.max()
def v_crit(n, m, beta):
    lo, hi = 0.0, 1.0          # unstable at lo, stable at hi (checked below)
    if top_rate(n, m, beta, hi) > 0: return float('nan')
    for _ in range(40):
        mid = 0.5*(lo+hi)
        if top_rate(n, m, beta, mid) > 0: lo = mid
        else: hi = mid
    return hi
print("C. pins at +-e1: lowest v at which the labels stay on their pins;  n/(n+m) for comparison")
print("    n   m   beta    v_crit    n/(n+m)")
for n_, m_ in [(2,1),(4,1),(9,1),(15,1),(4,2),(9,3)]:
    for beta in [2.0, 3.0, 6.0]:
        print(f"   {n_:2d}  {m_:2d}   {beta:3.1f}   {v_crit(n_, m_, beta):7.4f}   {n_/(n_+m_):7.4f}")
