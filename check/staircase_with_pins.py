"""Does a pin end the staircase at a step?  (Suggested by the paper-1 chat, 4 Dec.)
Tokens on the circle, identity matrices, no mask.  n free tokens from random starts; K pinned tokens.
Printed: number of clusters of the free tokens and the interaction energy, against time (log grid).
Three runs from the SAME starts: no pins; pins, sharpness above the threshold; pins, below it.
Idealised sketch."""
import numpy as np
from scipy.integrate import solve_ivp
def run(theta0, pins, beta, T):
    n = len(theta0); P = np.array(pins)
    def f(t, th):
        allth = np.concatenate([th, P])
        D = allth[None, :] - th[:, None]
        W = np.exp(beta*(np.cos(D) - 1)); W /= W.sum(axis=1, keepdims=True)
        return (W*np.sin(D)).sum(axis=1)
    ts = np.logspace(-1, np.log10(T), 13); ts[-1] = T
    sol = solve_ivp(f, (0, T), theta0, t_eval=ts, method='LSODA', rtol=1e-9, atol=1e-11)
    out = []
    for k, t in enumerate(sol.t):
        th = np.mod(sol.y[:, k], 2*np.pi); s = np.sort(th)
        gaps = np.diff(np.concatenate([s, [s[0] + 2*np.pi]]))
        ncl = max(1, int((gaps > 0.05).sum()))
        allth = np.concatenate([th, P]); D = allth[None, :] - allth[:, None]
        E = np.exp(beta*(np.cos(D) - 1)).sum() / len(allth)**2
        near = np.abs(np.angle(np.exp(1j*(th[:, None] - P[None, :])))).min(axis=1).max() if len(P) else np.nan
        out.append((t, ncl, E, near))
    return out
rng = np.random.default_rng(3); n = 24
theta0 = rng.uniform(0, 2*np.pi, n)
pins3 = [0.3, 0.3 + 2*np.pi/3, 0.3 + 4*np.pi/3]
for label, pins, beta, T in [("no pins, beta = 6", [], 6.0, 3e5),
                             ("3 pins at 120 deg, beta = 6 (above threshold)", pins3, 6.0, 3e5),
                             ("3 pins at 120 deg, beta = 1.5 (below threshold)", pins3, 1.5, 3e5)]:
    print(label); print("     time   clusters   energy   farthest free token from a pin (rad)")
    for t, ncl, E, near in run(theta0, pins, beta, T):
        print(f"  {t:9.1f}     {ncl:2d}      {E:.4f}    {near:.3f}")
