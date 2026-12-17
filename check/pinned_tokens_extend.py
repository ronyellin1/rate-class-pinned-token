"""Sketch check, part 3: the pinned-token toy beyond two labels, with unequal clusters, and with the causal mask.
Same flow as paper 1 scheme (I); pinned tokens are read and do not move."""
import numpy as np, itertools
rng = np.random.default_rng(11)
g = 1.0

def rhs(X, mobile, beta, M=None):
    S = beta * X @ X.T
    if M is not None: S = np.where(M, S, -np.inf)
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    V = A @ X; V = V - (V * X).sum(axis=1, keepdims=True) * X
    V[~mobile] = 0.0
    return g * V

def simplex(K):
    P = np.eye(K) - 1.0 / K
    return P / np.linalg.norm(P, axis=1, keepdims=True)          # K unit vectors, pairwise cosine -1/(K-1)

def build(anchors, counts):
    X = [p for p in anchors]; lab = [-1] * len(anchors)
    for k, n in enumerate(counts):
        X += [anchors[k]] * n; lab += [k] * n
    X = np.array(X, float); mobile = np.array([False] * len(anchors) + [True] * sum(counts))
    return X, mobile, np.array(lab)

def max_eig(X0, mobile, beta, M=None, h=1e-6):
    idx = np.flatnonzero(mobile); d = X0.shape[1]
    bases = []
    for i in idx:                                               # orthonormal tangent basis at each mobile token
        Q, _ = np.linalg.qr(np.column_stack([X0[i], np.eye(d)]))
        bases.append(Q[:, 1:d])
    m = len(idx) * (d - 1); J = np.zeros((m, m))
    def flat(F): return np.concatenate([bases[a].T @ F[i] for a, i in enumerate(idx)])
    for k in range(m):
        a, c = divmod(k, d - 1); i = idx[a]
        Xp = X0.copy(); Xp[i] += h * bases[a][:, c]; Xp[i] /= np.linalg.norm(Xp[i])
        Xm = X0.copy(); Xm[i] -= h * bases[a][:, c]; Xm[i] /= np.linalg.norm(Xm[i])
        J[:, k] = (flat(rhs(Xp, mobile, beta, M)) - flat(rhs(Xm, mobile, beta, M))) / (2 * h)
    return np.linalg.eigvals(J).real.max(), J

def beta_c(anchors, counts, M=None, lo=0.01, hi=12.0):
    X, mobile, _ = build(anchors, counts)
    if max_eig(X, mobile, hi, M)[0] > 0: return np.nan
    if max_eig(X, mobile, lo, M)[0] < 0: return 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if max_eig(X, mobile, mid, M)[0] > 0: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

print("A) K labels on a regular simplex (pairwise cosine c = -1/(K-1)), n mobile tokens per label, no mask")
print("   K   n   beta_c(numeric)   candidate: ln(K n + 1) / (1 - c)")
for K in (2, 3, 4, 8):
    c = -1.0 / (K - 1)
    for n in (1, 4, 15):
        bc = beta_c(simplex(K), [n] * K)
        print(f"  {K:2d} {n:3d}    {bc:8.4f}          {np.log(K*n + 1)/(1-c):8.4f}")

print("\nB) two labels, unequal clusters n_a, n_b (no mask):  beta_c numeric vs 0.5 ln(n_a + n_b + 1)")
for na, nb in ((1, 15), (4, 15), (15, 15), (2, 60)):
    a = np.array([1.0, 0, 0]); bc = beta_c(np.array([a, -a]), [na, nb])
    print(f"   n_a={na:2d} n_b={nb:2d}:  {bc:.4f}    {0.5*np.log(na+nb+1):.4f}")

print("\nC) causal mask: pinned tokens come first and are seen by all; mobile token i sees mobile tokens j <= i. Two labels, n = 15 each.")
def mask_for(order_labels):
    N = 2 + len(order_labels); M = np.zeros((N, N), bool)
    M[:, :2] = True
    for i in range(2, N): M[i, 2:i+1] = True
    M[0, :] = False; M[0, 0] = True; M[1, :] = False; M[1, 1] = True
    return M
def build_ordered(order_labels):
    a = np.array([1.0, 0, 0]); anchors = np.array([a, -a])
    X = np.array([a, -a] + [anchors[l] for l in order_labels]); mobile = np.array([False, False] + [True]*len(order_labels))
    return X, mobile
def bc_masked(order_labels):
    X, mobile = build_ordered(order_labels); M = mask_for(order_labels)
    lo, hi = 1e-3, 12.0
    if max_eig(X, mobile, lo, M)[0] < 0: return 0.0
    for _ in range(40):
        mid = 0.5*(lo+hi)
        if max_eig(X, mobile, mid, M)[0] > 0: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def predicted(order_labels):
    worst = 0.0; m = [0, 0]
    for l in order_labels:
        ratio = (1 + m[1-l]) / (1 + m[l]); worst = max(worst, ratio); m[l] += 1
    return 0.5*np.log(worst) if worst > 1 else 0.0
n = 15
orders = {"alternating a,b,a,b,...": [i % 2 for i in range(2*n)],
          "random order": list(rng.permutation([0]*n + [1]*n)),
          "all of a first, then b (worst)": [0]*n + [1]*n}
for name, od in orders.items():
    print(f"   {name:34s}: beta_c numeric {bc_masked(od):.4f}   predicted 0.5 ln max_i[(1+m_other)/(1+m_own)] = {predicted(od):.4f}")
print(f"   (no mask: 0.5 ln(2n+1) = {0.5*np.log(2*n+1):.4f})")

print("\nD) causal mask, NO pinned tokens (paper 1's masked toy): two antipodal clusters, alternating order")
def no_pin(n, beta):
    a = np.array([1.0, 0, 0]); od = [i % 2 for i in range(2*n)]
    X = np.array([a if l == 0 else -a for l in od]); N = len(od)
    M = np.tril(np.ones((N, N), bool)); mobile = np.ones(N, bool); mobile[0] = True
    return max_eig(X, mobile, beta, M)[0]
for beta in (1.0, 2.0, 3.0):
    print(f"   beta={beta}: largest eigenvalue {no_pin(15, beta):+.5f}   (g*sigma(-2beta) = {1/(1+np.exp(2*beta)):.5f}, 2g*sigma(-2beta) = {2/(1+np.exp(2*beta)):.5f})")

print("\nE) transient growth under the mask (non-normal): max over t of ||exp(Jt)||, n = 15, alternating order, with pinned tokens")
from scipy.linalg import expm
for beta in (0.5, 1.0, 2.0, 3.0):
    od = [i % 2 for i in range(2*n)]; X, mobile = build_ordered(od); M = mask_for(od)
    lam, J = max_eig(X, mobile, beta, M)
    G = max(np.linalg.norm(expm(J*t), 2) for t in np.linspace(0, 60, 241))
    print(f"   beta={beta}: largest eigenvalue {lam:+.4f}   max transient growth {G:.2f}")
