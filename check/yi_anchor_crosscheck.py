"""Cross-check with Yi, "Attention can hold tokens apart" (arXiv:2611.39030), Proposition 4.1:
one anchor at e1 (the first token under the mask), one free token, V = diag(lam, mu), score diag(a, b).
His derivatives at the two poles:
    token on the anchor      : -(2 lam - mu)/2
    token opposite the anchor: lam (1 - r e^{2a}) / (1 + e^{2a}),  r = (lam - mu)/lam
Reading tested here (ours):  rate = lam_perp * (attention share on the tokens that move)
                                   - lam_par  * (net alignment <x, attention-weighted mean>)
and its extension to n free tokens opposite m pinned ones.  Idealised sketch."""
import numpy as np
def rhs(X, mobile, A, V):
    S = X @ A @ X.T
    W = np.exp(S - S.max(axis=1, keepdims=True)); W /= W.sum(axis=1, keepdims=True)
    Y = (W @ X) @ V.T
    Y = Y - (Y * X).sum(axis=1, keepdims=True) * X
    Y[~mobile] = 0.0
    return Y
def top(Xpin, Xfree, A, V):
    X = np.array(Xpin + Xfree); mobile = np.array([False]*len(Xpin) + [True]*len(Xfree)); idx = np.where(mobile)[0]
    def f(z):
        Y = X.copy(); Y[idx] = z.reshape(-1, 2); return rhs(Y, mobile, A, V)[idx].ravel()
    z0 = X[idx].ravel(); h = 1e-6; J = np.zeros((z0.size, z0.size))
    for k in range(z0.size):
        e = np.zeros(z0.size); e[k] = h; J[:, k] = (f(z0+e) - f(z0-e))/(2*h)
    ev = np.linalg.eigvals(J); 
    # tangent eigenvalues: drop radial ones (eigenvectors along +-e1 at each token)
    w, U = np.linalg.eig(J); keep = []
    for k in range(len(w)):
        u = U[:, k].real.reshape(-1, 2)
        if np.abs(u[:, 1]).sum() > 1e-6: keep.append(w[k].real)
    return max(keep)
e1 = np.array([1.0, 0.0])
print("one anchor, one free token (his setting)")
print("  lam  mu    a     b   | on anchor: num   his      | opposite: num    his      ours")
for lam, mu, a, b in [(8,3,0.0,1.9),(8,3,0.1,1.5),(2,1,0.7,0.7),(5,4,1.2,0.3),(3,2.9,0.4,2.0)]:
    A = np.diag([a, b]); V = np.diag([lam, mu]); r = (lam-mu)/lam
    n0 = top([e1], [e1.copy()], A, V); h0 = -(2*lam-mu)/2
    n1 = top([e1], [-e1], A, V); h1 = lam*(1-r*np.exp(2*a))/(1+np.exp(2*a))
    o1 = mu*np.exp(a)/(np.exp(a)+np.exp(-a)) - lam*np.tanh(a)
    print(f"  {lam:3.1f} {mu:3.1f}  {a:3.1f}  {b:3.1f}  |  {n0:+.5f} {h0:+.5f}  |  {n1:+.5f} {h1:+.5f} {o1:+.5f}")
print("extension: n free tokens opposite m pinned ones (free tokens see each other; a = b = beta)")
print("  lam  mu  beta  n  m |  num        share/alignment formula")
for lam, mu, beta, n, m in [(1,1,0.8,3,1),(1,1,0.3,5,2),(2,1,0.5,4,1),(1,0.7,1.0,6,2),(3,2,0.2,2,5)]:
    A = np.diag([beta, beta]); V = np.diag([lam, mu])
    num = top([e1]*m, [-e1]*n, A, V)
    Z = n*np.exp(beta) + m*np.exp(-beta); share = n*np.exp(beta)/Z; align = (n*np.exp(beta) - m*np.exp(-beta))/Z
    print(f"  {lam:3.1f} {mu:3.1f} {beta:3.1f}  {n}  {m} |  {num:+.6f}  {mu*share - lam*align:+.6f}")
