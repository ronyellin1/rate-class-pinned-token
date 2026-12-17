"""Sketch check (not a paper result): paper 1's particle model of attention on the sphere (scheme I),
with some tokens PINNED (they are read by the others but do not move) -- the toy analogue of a store entry.

  x_i' = g * P_{x_i} * sum_j A_ij x_j ,  A_ij = softmax_j( beta <x_i, x_j> ),  P_x = I - x x^T   (mobile tokens only)

Paper 1: two antipodal clusters are a saddle; the relative rotation grows at lambda_u = 2 g sigma(-2 beta).
Here: one pinned token at each pole (a and -a), n mobile tokens sitting on each.
Claim to check: the symmetric mode has eigenvalue
     lambda = g * [ (2n+1) e^{-beta} - e^{beta} ] / [ 2 (n+1) cosh(beta) ]
so the state is a saddle for beta < beta_c = 0.5 ln(2n+1) and a stable node above it.
"""
import numpy as np
rng = np.random.default_rng(5)
g = 1.0

def rhs(X, mobile, beta):
    S = beta * X @ X.T
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    V = A @ X
    V = V - (V * X).sum(axis=1, keepdims=True) * X
    V[~mobile] = 0.0
    return g * V

def setup(n, d, eps):
    a = np.zeros(d); a[0] = 1.0
    X = [a, -a] + [a] * n + [-a] * n
    X = np.array(X, float)
    mobile = np.array([False, False] + [True] * (2 * n))
    return X, mobile

def jac_max_eig(n, d, beta, h=1e-6):
    """largest real part of the Jacobian of the mobile-token flow at the anchored state, tangent directions only"""
    X0, mobile = setup(n, d, 0)
    idx = np.flatnonzero(mobile)
    # tangent basis at each mobile token: e_1..e_{d-1} (directions orthogonal to +-a)
    m = len(idx) * (d - 1)
    J = np.zeros((m, m))
    def flat(F): return F[idx][:, 1:].reshape(-1)
    for k in range(m):
        i, c = divmod(k, d - 1)
        Xp = X0.copy(); Xp[idx[i], 1 + c] += h; Xp[idx[i]] /= np.linalg.norm(Xp[idx[i]])
        Xm = X0.copy(); Xm[idx[i], 1 + c] -= h; Xm[idx[i]] /= np.linalg.norm(Xm[idx[i]])
        J[:, k] = (flat(rhs(Xp, mobile, beta)) - flat(rhs(Xm, mobile, beta))) / (2 * h)
    ev = np.linalg.eigvals(J)
    return ev.real.max(), np.abs(ev.imag).max()

def formula(n, beta):
    return g * ((2 * n + 1) * np.exp(-beta) - np.exp(beta)) / (2 * (n + 1) * np.cosh(beta))

print("1) largest eigenvalue at the anchored state: numerical Jacobian vs formula   (d = 3)")
print("   n   beta   numeric    formula    max|imag|   beta_c=0.5 ln(2n+1)")
for n in (1, 4, 15, 31):
    bc = 0.5 * np.log(2 * n + 1)
    for beta in (0.5 * bc, 0.9 * bc, 1.1 * bc, 2.0 * bc):
        num, im = jac_max_eig(n, 3, beta)
        print(f"  {n:3d}  {beta:5.2f}  {num:+.5f}   {formula(n, beta):+.5f}   {im:.1e}     {bc:.3f}")

print("\n2) same in higher dimension (n = 15):")
for d in (3, 8, 32):
    bc = 0.5 * np.log(31)
    print(f"   d={d:3d}: beta=0.9bc numeric {jac_max_eig(15, d, 0.9*bc)[0]:+.5f} formula {formula(15, 0.9*bc):+.5f} ; beta=1.1bc numeric {jac_max_eig(15, d, 1.1*bc)[0]:+.5f} formula {formula(15, 1.1*bc):+.5f}")

print("\n3) paper 1's case recovered with no pinned tokens: lambda_u = 2 g sigma(-2 beta)")
for beta in (1.0, 2.0, 3.0):
    print(f"   beta={beta}: 2*sigma(-2beta) = {2/(1+np.exp(2*beta)):.5f}   (anchored, n=15: {formula(15,beta):+.5f})")

print("\n4) reduced symmetric flow phi' = f(phi): fixed points between the anchored state (phi=0) and the merged state (phi=pi/2), n = 15")
def f(phi, n, beta):
    Z = n*np.exp(beta) + np.exp(beta*np.cos(phi)) + n*np.exp(-beta*np.cos(2*phi)) + np.exp(-beta*np.cos(phi))
    return g * (-np.exp(beta*np.cos(phi))*np.sin(phi) + n*np.exp(-beta*np.cos(2*phi))*np.sin(2*phi) + np.exp(-beta*np.cos(phi))*np.sin(phi)) / Z
phi = np.linspace(1e-4, np.pi/2 - 1e-4, 200001)
bc = 0.5*np.log(31)
for beta in (0.8*bc, 1.05*bc, 1.5*bc, 2.5*bc, 4.0*bc):
    y = f(phi, 15, beta); s = np.flatnonzero(np.sign(y[1:]) != np.sign(y[:-1]))
    roots = ", ".join(f"{phi[i]:.3f}" for i in s) if len(s) else "none"
    print(f"   beta={beta:5.2f} ({beta/bc:.2f} beta_c): sign of f just above 0: {'+' if y[0]>0 else '-'}  (anchored {'unstable' if y[0]>0 else 'stable'});  interior fixed points at phi = {roots};  f just below pi/2: {'+' if y[-1]>0 else '-'} (merged {'attracting' if y[-1]>0 else 'repelling'} along this line)")

print("\n5) full simulation, n = 15 per pole, d = 3, random kick of size 0.05 rad: does the label survive? (mean |<x_i, a>| of mobile tokens at t = 400)")
def run(n, d, beta, kick, T=400.0, dt=0.05):
    X, mobile = setup(n, d, 0)
    X[mobile] += kick * rng.standard_normal((mobile.sum(), d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
        X = X + dt*rhs(Xm, mobile, beta); X /= np.linalg.norm(X, axis=1, keepdims=True)
    return np.abs(X[mobile][:, 0]).mean()
for beta in (0.6*bc, 0.9*bc, 1.1*bc, 1.5*bc, 2.5*bc):
    print(f"   beta={beta:5.2f} ({beta/bc:.2f} beta_c): alignment with the poles = {run(15, 3, beta, 0.05):.3f}   (1 = label kept, 0 = merged at the equator)")
print("   same with NO pinned tokens (paper 1), beta = 1.5 beta_c:", end=" ")
def run_free(n, d, beta, kick, T=400.0, dt=0.05):
    a = np.zeros(d); a[0] = 1
    X = np.array([a]*(n+1) + [-a]*(n+1), float); mobile = np.ones(len(X), bool)
    X += kick * rng.standard_normal(X.shape); X /= np.linalg.norm(X, axis=1, keepdims=True)
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
        X = X + dt*rhs(Xm, mobile, beta); X /= np.linalg.norm(X, axis=1, keepdims=True)
    G = X @ X.T
    return G.min()
print(f"smallest cosine between two tokens at t=400 = {run_free(15, 3, 1.5*bc, 0.05):+.3f}  (+1 = all merged, -1 = still two antipodal clusters)")
