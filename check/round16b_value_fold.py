"""Round 16b (registered 25 Dec 2026, committed before its run; written after round 16 was read).
Round 16, descriptive part, showed for (n,m) = (4,1), beta = 3, labels at a = 0.05 from e1: at v = 0.85 a stable
resting point near the label, an unstable one beyond it and a stable one near e2; at v = 0.80 only the one near e2.
At a = 0 the reduced field has unstable side branches for v above n/(n+m): the turning mode has a subcritical
pitchfork at v = n/(n+m). A subcritical pitchfork with a constant push added (here the misalignment a) becomes a
fold, as in the paper's section on nearly opposite labels.
REGISTERED: v_fold(a) = the value strength below which the resting point near the label no longer exists (reduced
field F of round 16). The log-log slope of v_fold(a) - n/(n+m) against a is within 0.667 +- 0.05 over
a = 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, for (n,m) = (4,1) and (15,1), at beta = 3 and 6 (four slopes).
Reported, no rule: v_fold at a = 1, 5 and 10 degrees, next to n/(n+m) and to n/((n+m) tanh beta), the threshold of the paper.
"""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
def F(psi,a,b,n,m,v):
    th=a+psi; Z=2*n*np.cosh(b)+2*m*np.cosh(b*np.cos(psi))
    return (2*n*np.sinh(b)*(1-v)*np.sin(th)*np.cos(th)+2*m*np.sinh(b*np.cos(psi))*(np.cos(th)*np.sin(a)-v*np.sin(th)*np.cos(a)))/Z
def minF(v,a,b,n,m):
    ps=np.linspace(0,1.0,20001); f=F(ps,a,b,n,m,v); k=int(np.argmin(f)); lo,hi=ps[max(k-1,0)],ps[min(k+1,len(ps)-1)]
    r=minimize_scalar(F,bounds=(lo,hi),args=(a,b,n,m,v),method='bounded',options=dict(xatol=1e-14)); return min(float(r.fun),float(f[k]))
def vfold(a,b,n,m):
    vc=n/(n+m); return brentq(lambda v:minF(v,a,b,n,m),vc+1e-12,0.9999,xtol=1e-14)
out={}
for (n,m) in ((4,1),(15,1)):
    for b in (3.0,6.0):
        aa=[1e-4,3e-4,1e-3,3e-3,1e-2]; vf=[vfold(a,b,n,m) for a in aa]; d=[x-n/(n+m) for x in vf]
        sl=float(np.polyfit(np.log(aa),np.log(d),1)[0]); deg=[np.radians(x) for x in (1,5,10)]
        out[f"{n},{m},beta{b}"]=dict(a=aa,v_fold=vf,diff=d,slope=sl,met=bool(abs(sl-2/3)<=0.05),v_pitchfork=n/(n+m),v_paper_threshold=n/((n+m)*np.tanh(b)),
                                   v_fold_at_1_5_10_deg=[vfold(x,b,n,m) for x in deg])
        print(n,m,b,'slope %.4f'%sl,out[f"{n},{m},beta{b}"]['met'],'vc %.4f paper thr %.5f'%(n/(n+m),n/((n+m)*np.tanh(b))),'1,5,10 deg:',[round(x,4) for x in out[f"{n},{m},beta{b}"]['v_fold_at_1_5_10_deg']])
json.dump(out,open('round16b_value_fold.json','w'),indent=1)
