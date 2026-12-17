"""Sketch check, part 2: end states of the pinned-token toy. Label kept = each mobile token still on its own pole.
Measures: own = mean of s_i*<x_i,a> (s_i = +1/-1 for the pole the token started on): +1 kept, 0 lost.
          side = mean of <x_i,a>: +1 or -1 means ALL mobile tokens ended on one pole (one stored value captured everything)."""
import numpy as np
from pinned_tokens_sketch import rhs, setup, g
rng = np.random.default_rng(7)
def run(n, d, beta, kick, T, dt=0.05):
    X, mobile = setup(n, d, 0)
    s = np.sign(X[mobile][:, 0]).copy()
    X[mobile] += kick * rng.standard_normal((mobile.sum(), d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    for _ in range(int(T/dt)):
        k1 = rhs(X, mobile, beta); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
        X = X + dt*rhs(Xm, mobile, beta); X /= np.linalg.norm(X, axis=1, keepdims=True)
    x0 = X[mobile][:, 0]
    return (s*x0).mean(), x0.mean()
n, d = 15, 3; bc = 0.5*np.log(2*n+1)
print(f"n={n} per pole, d={d}, beta_c={bc:.3f}; kick 0.05 rad; T=3000")
for r in (0.6, 0.9, 1.1, 1.5, 2.5):
    own, side = run(n, d, r*bc, 0.05, 3000.0)
    print(f"  beta={r*bc:5.2f} ({r:.1f} beta_c): own-pole {own:+.3f}   one-side {side:+.3f}")
print("basin of the anchored state: largest symmetric kick (rad) from which the label is still kept, against the unstable point phi* of the reduced flow")
for r, phistar in ((1.05, 0.210), (1.5, 0.570), (2.5, 0.783)):
    def kept(kick):
        X, mobile = setup(n, d, 0)
        # rotate each mobile cluster toward the other pole by `kick` in the (e0,e1) plane
        c, s_ = np.cos(kick), np.sin(kick)
        for i in np.flatnonzero(mobile):
            sign = np.sign(X[i, 0]); X[i] = 0; X[i, 0] = sign*c; X[i, 1] = s_
        beta = r*bc; dt = 0.05
        X[mobile] += 1e-4*rng.standard_normal((mobile.sum(), d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        for _ in range(int(1500/dt)):
            k1 = rhs(X, mobile, beta); Xm = X + 0.5*dt*k1; Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
            X = X + dt*rhs(Xm, mobile, beta); X /= np.linalg.norm(X, axis=1, keepdims=True)
        sg = np.array([1]*n + [-1]*n)
        return (sg*X[mobile][:, 0]).mean() > 0.9
    lo, hi = 0.0, np.pi/2
    for _ in range(12):
        mid = 0.5*(lo+hi)
        if kept(mid): lo = mid
        else: hi = mid
    print(f"  {r:.2f} beta_c: basin half-width {lo:.3f} rad   (phi* = {phistar})")
