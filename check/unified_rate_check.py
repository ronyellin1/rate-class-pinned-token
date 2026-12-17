"""One formula for the two-label state, pins or no pins, any value strength:
      rate = g * [ lam_perp * n/(n+m)  -  lam_par * tanh(beta) ]
n free and m pinned tokens per pole, labels on the axis with value eigenvalue lam_par,
lam_perp the largest value eigenvalue across it.  Checks against a numerical Jacobian.
Special cases: m=0, V=I -> 2 g sigma(-2 beta) (paper 1);  m=0 -> Altafini Lemma 10 (equal clusters);
V=I -> the pinned-token threshold beta_c = (1/2) ln(1 + 2n/m)."""
import numpy as np
def rhs(X, mobile, beta, V):
    S = beta * X @ X.T
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    Y = (A @ X) @ V.T
    Y = Y - (Y * X).sum(axis=1, keepdims=True) * X
    Y[~mobile] = 0.0
    return Y
def top_rate(n, m, beta, lam_par, lam_perp):
    V = np.diag([lam_perp, lam_par, lam_perp * 0.5]); e1 = np.array([0, 1.0, 0])
    X = np.array([e1]*m + [-e1]*m + [e1]*n + [-e1]*n)
    mobile = np.array([False]*(2*m) + [True]*(2*n)); idx = np.where(mobile)[0]
    def f(z):
        Y = X.copy(); Y[idx] = z.reshape(-1, 3); return rhs(Y, mobile, beta, V)[idx].ravel()
    z0 = X[idx].ravel(); h = 1e-6; J = np.zeros((z0.size, z0.size))
    for k in range(z0.size):
        e = np.zeros(z0.size); e[k] = h; J[:, k] = (f(z0+e) - f(z0-e))/(2*h)
    return np.linalg.eigvals(J).real.max()
print("  n  m  beta  lam_par lam_perp   numerical    formula     diff")
worst = 0
for (n, m, beta, lp, lq) in [(5,0,0.7,1,1),(5,0,1.3,0.6,1),(5,0,1.3,1,0.6),(4,1,0.8,1,1),(4,1,1.5,1,1),
                             (4,1,2.0,0.8,1),(4,1,2.0,0.9,1),(9,3,1.0,0.7,1),(9,3,3.0,0.7,1),
                             (15,1,2.5,1,1),(15,1,2.5,0.95,1),(6,2,1.2,1.0,0.5),(6,2,0.4,1.3,0.9)]:
    num = top_rate(n, m, beta, lp, lq); form = lq*n/(n+m) - lp*np.tanh(beta)
    # other eigenvalues (radial, relative) can exceed the formula when it is very negative; report both
    worst = max(worst, abs(num-form)) if form > -0.3 else worst
    print(f" {n:2d} {m:2d}  {beta:3.1f}   {lp:4.2f}   {lq:4.2f}    {num:+.6f}  {form:+.6f}  {num-form:+.1e}")
print("largest difference where the formula mode is the top one:", f"{worst:.1e}")
