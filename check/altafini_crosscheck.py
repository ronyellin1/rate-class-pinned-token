"""Cross-check: eigenvalues at the two-cluster state (+v_k, -v_k) from Altafini
(arXiv:2511.11553, Lemma 10) against a numerical Jacobian, and against the
two formulas used in papers 1 and 2:
   V = I            : rate = 2*sigma(-2*beta)                (paper 1)
   V = diag(1,v,v)  : rate = 2*sigma(-2*beta) - (1 - v)      (paper 2 control)
Q = K = sqrt(beta) I, g = 1.  Idealised sketch."""
import numpy as np

def field(x, n, d, beta, V):
    X = x.reshape(n, d)
    S = beta * X @ X.T
    A = np.exp(S - S.max(axis=1, keepdims=True)); A /= A.sum(axis=1, keepdims=True)
    Y = (A @ X) @ V.T
    Y = Y - (Y * X).sum(axis=1, keepdims=True) * X
    return Y.ravel()

def num_eigs(n1, n2, d, beta, V):
    n = n1 + n2
    X = np.zeros((n, d)); X[:n1, 0] = 1.0; X[n1:, 0] = -1.0
    x0 = X.ravel(); h = 1e-6
    J = np.zeros((n*d, n*d))
    for k in range(n*d):
        e = np.zeros(n*d); e[k] = h
        J[:, k] = (field(x0+e, n, d, beta, V) - field(x0-e, n, d, beta, V)) / (2*h)
    return np.sort(np.linalg.eigvals(J).real)

def lemma10(n1, n2, d, beta, lam):
    lk = lam[0]; a1 = np.exp(beta); a2 = np.exp(-beta)
    b1 = n1*a1 + n2*a2; b2 = n1*a2 + n2*a1
    d1 = (n1*a1 - n2*a2)/b1; d2 = (n2*a1 - n1*a2)/b2
    ev = [-2*d1*lk]*n1 + [-2*d2*lk]*n2
    gp = []
    for lj in lam[1:]:
        a = -d1*lk + lj*n1*a1/b1; b = lj*n2*a2/b1
        c = lj*n1*a2/b2;          dd = -d2*lk + lj*n2*a1/b2
        r = np.sqrt((a-dd)**2 + 4*b*c)
        ev += [(a+dd+r)/2, (a+dd-r)/2]; gp.append((a+dd+r)/2)
    n = n1+n2
    # third class: -d1*lk on (n1-1)(d-1) vectors, -d2*lk on (n2-1)(d-1)
    ev += [-d1*lk]*((n1-1)*(d-1)) + [-d2*lk]*((n2-1)*(d-1))
    return np.sort(np.array(ev)), max(gp), d1, d2

sig = lambda z: 1/(1+np.exp(-z))
print("case                         max|num - Lemma10|   top transverse   our formula")
for (n1, n2, beta, v) in [(5,5,0.7,1.0),(5,5,1.3,1.0),(5,5,0.7,0.8),(5,5,1.3,0.6),
                          (8,3,0.9,1.0),(8,3,0.9,0.7),(12,2,0.6,0.9),(12,2,1.5,0.9)]:
    d = 3; V = np.diag([1.0, v, v])
    ne = num_eigs(n1, n2, d, beta, V)
    le, gtop, d1, d2 = lemma10(n1, n2, d, beta, [1.0, v, v])
    ours = 2*sig(-2*beta) - (1-v) if n1 == n2 else float('nan')
    print(f"n1={n1:2d} n2={n2:2d} beta={beta:.1f} v={v:.1f}   {np.abs(ne-le).max():.2e}        {gtop:+.5f}       {ours:+.5f}   d1={d1:+.3f} d2={d2:+.3f}")
print()
print("minority cluster of size n2 against n1: delta_2 changes sign at e^(2 beta) = n1/n2")
for n1, n2 in [(8,3),(12,2),(15,1)]:
    print(f"  n1={n1} n2={n2}: beta = {0.5*np.log(n1/n2):.4f}")

# Kuehn & Yoon (arXiv:2604.26085, Remark 5.3 as reported): with Q^T K = V, the two-cluster state on e_p
# (n+ and n- tokens) needs every transverse value eigenvalue below lam_p * sigma(c, r),
# sigma(c, r) = (c - r)(c r - 1) / (r (c^2 - 1)),  c = exp(2 beta lam_p),  r = n+/n-.
# Compare with the threshold found by bisection on the numerical Jacobian (lam_p = 1, so Q^T K = beta*I matches).
def v_threshold(n1, n2, beta):
    lo, hi = 0.0, 1.5
    for _ in range(45):
        mid = 0.5*(lo+hi)
        le, gtop, d1, d2 = lemma10(n1, n2, 3, beta, [1.0, mid, mid])
        if gtop < 0: lo = mid
        else: hi = mid
    return lo
print()
print("transverse threshold: bisection on Lemma 10   vs   sigma(c, r) of Kuehn & Yoon")
for n1, n2, beta in [(5,5,0.7),(5,5,1.3),(8,3,0.9),(8,3,1.6),(12,2,1.5),(12,2,2.5)]:
    c = np.exp(2*beta); r = n1/n2
    print(f"  n+={n1:2d} n-={n2:2d} beta={beta:.1f}:  {v_threshold(n1,n2,beta):.6f}   {(c-r)*(c*r-1)/(r*(c*c-1)):.6f}   tanh(beta)={np.tanh(beta):.6f}")
