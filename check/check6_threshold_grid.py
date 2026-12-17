"""Seed check 6, registered rerun (18 Dec 2026). Grid fixed before the run: n in {1,2,4,8,15,31,64},
m in {1,2,3,5}; circle, V = I, two opposite labels, n free + m pinned per pole. beta_c found by bisection
on the sign of the numerical rate (central difference of the symmetric reduced field at the axis, h=1e-6);
pass = |beta_c - 0.5*ln(1+2n/m)| <= 1e-8 (bisection tolerance 1e-12, finite-difference error ~1e-10).
Verification, not measurement."""
import numpy as np, json
from scipy.optimize import brentq
from ghost_scaling_check import f
out=[]; th=np.pi; h=1e-6
for n in (1,2,4,8,15,31,64):
    for m in (1,2,3,5):
        rate=lambda b:(f(h,b,th,n,m)-f(-h,b,th,n,m))/(2*h)
        bc=brentq(rate,1e-3,20,xtol=1e-12); ex=0.5*np.log(1+2*n/m)
        out.append(dict(n=n,m=m,beta_c_numeric=bc,beta_c_formula=ex,diff=abs(bc-ex)))
w=max(r['diff'] for r in out); json.dump(dict(cases=out,worst=w,passed=bool(w<=1e-8)),open('check6_threshold_grid.json','w'),indent=1)
print(len(out),'cases worst',w,'pass',w<=1e-8)
