"""Sketch check, part 4: the pinned-token toy for (a) two labels at a general angle, (b) labels in random position,
(c) a finite number of layers. Same flow as before; no mask."""
import numpy as np
from pinned_tokens_extend import rhs, build, max_eig
rng = np.random.default_rng(13)

def settle(X, mobile, beta, T=400.0, dt=0.05):
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
        X = X + dt*rhs(Xm, mobile, beta); X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

def kept(anchors, counts, beta, T=600.0):
    """start on the anchors (tiny kick), run, and ask: is every free token still nearest its own anchor, and has it stopped moving?"""
    X, mobile, lab = build(anchors, counts)
    X[mobile] += 1e-3*rng.standard_normal((mobile.sum(), X.shape[1])); X /= np.linalg.norm(X, axis=1, keepdims=True)
    X = settle(X, mobile, beta, T)
    near = np.argmax(X[mobile] @ anchors.T, axis=1)
    speed = np.abs(rhs(X, mobile, beta)).max()
    return bool((near == lab[mobile]).all() and speed < 1e-6), X, mobile

def beta_c_dyn(anchors, counts, lo=0.05, hi=400.0, it=22):
    if not kept(anchors, counts, hi)[0]: return np.nan
    for _ in range(it):
        mid = np.sqrt(lo*hi)
        if kept(anchors, counts, mid)[0]: hi = mid
        else: lo = mid
    return hi

print("a) two labels at angle theta, n = 15 free tokens each: threshold from the dynamics vs  e^{beta(1-c)} = (2n+1)(beta(1-c^2) - c)")
n = 15
def approx(c, n):
    f = lambda b: np.exp(b*(1-c)) - (2*n+1)*(b*(1-c*c) - c)
    lo, hi = 1e-6, 1e4
    bs = np.geomspace(1e-3, 1e4, 200000); v = f(bs); i = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    return bs[i[-1]+1] if len(i) else np.nan
print("   theta(deg)   beta_c(dynamics)   approx formula   beta_c*theta^2 (rad)")
for deg in (180, 150, 120, 90, 60, 30, 15):
    th = np.deg2rad(deg); a = np.array([1.0, 0, 0]); b = np.array([np.cos(th), np.sin(th), 0])
    bc = beta_c_dyn(np.array([a, b]), [n, n])
    print(f"   {deg:5d}        {bc:9.3f}        {approx(np.cos(th), n):9.3f}        {bc*th*th:7.2f}")

print("\nb) K labels at random positions in dimension d, n = 4 free tokens each (5 draws): threshold from the dynamics, and the closest pair")
for K, d in ((4, 3), (8, 3), (8, 16), (16, 16)):
    out = []
    for _ in range(5):
        A = rng.standard_normal((K, d)); A /= np.linalg.norm(A, axis=1, keepdims=True)
        G = A @ A.T; np.fill_diagonal(G, -1); thmin = np.arccos(G.max())
        bc = beta_c_dyn(A, [4]*K, it=14)
        out.append((bc, np.rad2deg(thmin), bc*thmin**2))
    print(f"   K={K:2d} d={d:2d}:  " + "  ".join(f"beta_c={b:6.1f} (closest pair {t:4.0f} deg, beta_c*theta_min^2={x:5.1f})" for b, t, x in out[:3]))

print("\nc) a finite number of layers: below threshold the label escapes at rate lambda; from a tilt phi0 it needs about ln(1/phi0)/lambda units of depth")
def lam(n, beta): return ((2*n+1)*np.exp(-beta) - np.exp(beta)) / (2*(n+1)*np.cosh(beta))
print("   n = 15 (beta_c = 1.717), phi0 = 0.1 :   beta    lambda    depth to lose the label")
for beta in (0.25, 0.5, 1.0, 1.4, 1.6, 1.7):
    l = lam(15, beta); print(f"                                         {beta:4.2f}   {l:+.4f}   {np.log(10)/l:8.1f}")
print("   paper 1, no pins, same phi0:            beta    lambda    depth")
for beta in (0.5, 1.0, 1.4, 1.7, 3.0):
    l = 2/(1+np.exp(2*beta)); print(f"                                         {beta:4.2f}   {l:+.4f}   {np.log(10)/l:8.1f}")
