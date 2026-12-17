"""Sketch check, part 5: (1) pin weight m per pole -- the continuous passage from paper 1's saddle to a node;
(2) the control asked for by the paper-1 chat: a dominant VALUE direction with no pins (Altafini) against pins with identity value map."""
import numpy as np
rng = np.random.default_rng(17)
g = 1.0
def rhs(X, mobile, beta, V=None):
    S = beta * X @ X.T
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    Y = A @ X
    if V is not None: Y = Y @ V.T
    Y = Y - (Y * X).sum(axis=1, keepdims=True) * X
    Y[~mobile] = 0.0
    return g * Y
def max_eig(X0, mobile, beta, V=None, h=1e-6):
    idx = np.flatnonzero(mobile); d = X0.shape[1]; bases = []
    for i in idx:
        Q, _ = np.linalg.qr(np.column_stack([X0[i], np.eye(d)])); bases.append(Q[:, 1:d])
    m = len(idx)*(d-1); J = np.zeros((m, m))
    flat = lambda F: np.concatenate([bases[a].T @ F[i] for a, i in enumerate(idx)])
    for k in range(m):
        a, c = divmod(k, d-1); i = idx[a]
        Xp = X0.copy(); Xp[i] += h*bases[a][:, c]; Xp[i] /= np.linalg.norm(Xp[i])
        Xm = X0.copy(); Xm[i] -= h*bases[a][:, c]; Xm[i] /= np.linalg.norm(Xm[i])
        J[:, k] = (flat(rhs(Xp, mobile, beta, V)) - flat(rhs(Xm, mobile, beta, V)))/(2*h)
    return np.linalg.eigvals(J).real.max()
def run(X, mobile, beta, V=None, T=600.0, dt=0.05):
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta, V); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
        X = X + dt*rhs(Xm, mobile, beta, V); X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X

print("1) m pinned tokens per pole, n free per pole:  lambda = g[(2n+m)e^-b - m e^b] / [2(n+m)cosh b],  beta_c = 0.5 ln(1 + 2n/m)")
a = np.array([1.0, 0, 0]); n = 15
for m in (1, 2, 5):
    X = np.array([a]*m + [-a]*m + [a]*n + [-a]*n); mob = np.array([False]*(2*m) + [True]*(2*n))
    bc = 0.5*np.log(1 + 2*n/m)
    for beta in (0.8*bc, 1.2*bc):
        f = g*((2*n+m)*np.exp(-beta) - m*np.exp(beta))/(2*(n+m)*np.cosh(beta))
        print(f"   m={m} beta={beta:.3f}: numeric {max_eig(X, mob, beta):+.5f}  formula {f:+.5f}   (beta_c={bc:.3f})")

print("\n2) control: value map V = diag(1, v, v) with a dominant direction e0, NO pins; n = 15 per cluster")
def free(clusters, n):
    X = np.concatenate([np.tile(c, (n, 1)) for c in clusters]).astype(float); return X, np.ones(len(X), bool)
for v in (1.0, 0.8, 0.5):
    V = np.diag([1.0, v, v])
    X, mob = free([a, -a], n)
    print(f"   v={v}: two clusters at +-e0 (aligned with the dominant direction): largest eigenvalue at beta=1: {max_eig(X, mob, 1.0, V):+.4f}, at beta=2: {max_eig(X, mob, 2.0, V):+.4f}")
print("   -- where do the clusters end when they do NOT start on the dominant direction? (V = diag(1, 0.5, 0.5), beta = 2)")
V = np.diag([1.0, 0.5, 0.5])
for deg in (0, 30, 60, 85):
    th = np.deg2rad(deg); p = np.array([np.cos(th), np.sin(th), 0.0])
    X, mob = free([p, -p], n); X += 1e-3*rng.standard_normal(X.shape); X /= np.linalg.norm(X, axis=1, keepdims=True)
    X = run(X, mob, 2.0, V)
    A = X[:n].mean(0); B = X[n:].mean(0)
    print(f"      start at {deg:2d} deg from e0: cluster A ends at {np.rad2deg(np.arccos(np.clip(abs(A[0])/np.linalg.norm(A),0,1))):5.1f} deg from the e0 axis; A and B still apart: {A@B < 0}")
print("   -- three labels at 120 deg in the plane containing e0 (V = diag(1,0.5,0.5), beta = 4, no pins): how many distinct clusters survive?")
P3 = [np.array([np.cos(t), np.sin(t), 0.0]) for t in (0, 2*np.pi/3, 4*np.pi/3)]
X, mob = free(P3, n); X += 1e-3*rng.standard_normal(X.shape); X /= np.linalg.norm(X, axis=1, keepdims=True)
X = run(X, mob, 4.0, V, T=3000.0)
C = [X[i*n:(i+1)*n].mean(0) for i in range(3)]
print("      pairwise cosines between the three groups at the end:", [round(float(C[i]@C[j]), 3) for i, j in ((0,1),(0,2),(1,2))])
print("   -- same three labels with ONE PIN each and V = identity, beta = 4 (threshold 3.29):")
X = np.array(P3 + sum([[p]*n for p in P3], [])); mob = np.array([False]*3 + [True]*(3*n))
X[mob] += 1e-3*rng.standard_normal((mob.sum(), 3)); X /= np.linalg.norm(X, axis=1, keepdims=True)
X = run(X, mob, 4.0, None, T=3000.0)
C = [X[3+i*n:3+(i+1)*n].mean(0) for i in range(3)]
print("      pairwise cosines between the three groups at the end:", [round(float(C[i]@C[j]), 3) for i, j in ((0,1),(0,2),(1,2))], " (-0.5 = all three kept)")
