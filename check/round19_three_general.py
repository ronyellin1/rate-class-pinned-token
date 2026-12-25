"""Round 19 (registered 25 Dec 2026, committed before its run).  THREE LABELS IN GENERAL POSITION: TEN ARRANGEMENTS.
Until now: one case (labels at 0, 100, 220 degrees; threshold 3.892 against 3.935 for the closest pair alone).
Known too: at three equal gaps of 120 degrees the threshold is 2.290 (n = 4), far below 2.813 for two labels at 120
degrees, so "the closest pair sets the threshold" cannot hold when the gaps are equal.
Setting as in round 4, G3: labels on a circle, n = 4 free tokens and one pinned token on each, reduced flow of the three
free clusters. Ten arrangements: gaps drawn by numpy default_rng(19) (Dirichlet(2,2,2) times 360 degrees, kept if every
gap is at least 50 degrees and the smallest is at most 115), sorted so that the smallest gap is between labels 1 and 2.
beta_c3 = threshold of the three-label state (the node near the labels ceases to exist);
beta_c2 = threshold of two labels alone at the smallest gap, same counts.
Reasoning written before the run: the third cluster pulls each cluster of the close pair toward itself, that is, apart
from the other, so it should not raise the threshold.
REGISTERED.
 R1  beta_c3 <= 1.005 beta_c2 in all ten.
 R2  where the second-smallest gap exceeds the smallest by at least 20 degrees: beta_c3 within 5 % of beta_c2.
 R3  in those same arrangements, at the threshold the two clusters of the closest pair are each displaced from their
     labels by more than the third cluster is.
Reported, no rule: the arrangements with nearly equal smallest gaps.
"""
import numpy as np, json
from scipy.optimize import brentq, fsolve, minimize_scalar
r=4.0
def f(phi,beta,th):
    a=np.array([0.0,phi,th-phi,th]); w=np.array([1.0,r,r,1.0])*np.exp(beta*(np.cos(a-phi)-1)); return (w*np.sin(a-phi)).sum()/w.sum()
def fvec(ps,beta,th):
    a=np.array([0.0,0.0,th,th])[None,:]+np.array([0.0,1.0,-1.0,0.0])[None,:]*ps[:,None]; d=a-ps[:,None]
    w=np.array([1.0,r,r,1.0])[None,:]*np.exp(beta*(np.cos(d)-1)); return (w*np.sin(d)).sum(1)/w.sum(1)
def fmin(beta,th):
    ps=np.linspace(1e-9,th/2*0.98,3001); v=fvec(ps,beta,th); i=int(np.argmin(v))
    return minimize_scalar(lambda p:f(p,beta,th),bounds=(ps[max(i-1,0)],ps[min(i+1,len(ps)-1)]),method='bounded',options=dict(xatol=1e-15)).fun
def bc2(th):
    bs=np.linspace(1.2,30,200); v=[fmin(b,th) for b in bs]; i=max(k for k in range(len(bs)-1) if v[k]>0>=v[k+1]); return brentq(lambda b:fmin(b,th),bs[i],bs[i+1],xtol=1e-13)
def bc3(pins):
    def F3(psi,beta):
        a=np.r_[psi,pins]; w0=np.r_[r*np.ones(3),np.ones(3)]; o=[]
        for q in psi:
            w=w0*np.exp(beta*(np.cos(a-q)-1)); o.append((w*np.sin(a-q)).sum()/w.sum())
        return np.array(o)
    def node(beta,guess):
        s=fsolve(lambda p:F3(p,beta),guess,xtol=1e-14)
        if np.abs(F3(s,beta)).max()>1e-10 or np.abs(s-pins).max()>0.6: return None
        J=np.array([(F3(s+1e-6*np.eye(3)[k],beta)-F3(s-1e-6*np.eye(3)[k],beta))/2e-6 for k in range(3)]).T
        return s if np.linalg.eigvals(J).real.max()<0 else None
    b=40.0; s=node(b,pins.copy()); assert s is not None
    while True:
        nb=b*0.98; s2=node(nb,s)
        if s2 is None: lo=nb; break
        b,s=nb,s2
    hi=b
    for _ in range(60):
        mid=0.5*(lo+hi); s2=node(mid,s)
        if s2 is None: lo=mid
        else: hi,s=mid,s2
    return hi,s
rng=np.random.default_rng(19); arr=[]
while len(arr)<10:
    g=np.sort(rng.dirichlet([2,2,2])*360.0)
    if g[0]>=50 and g[0]<=115: arr.append(g)
out=[]
for g in arr:
    pins=np.radians([0.0,g[0],g[0]+g[1]])      # gaps: g0 between labels 1,2 (smallest); g1 between 2,3; g2 between 3,1
    b3,s=bc3(pins); b2=bc2(np.radians(g[0])); disp=np.abs(s-pins)
    margin=float(g[1]-g[0]); rec=dict(gaps_deg=[float(x) for x in g],margin_deg=margin,beta_c3=b3,beta_c2=b2,ratio=b3/b2,disp_rad=disp.tolist(),
        R1=bool(b3<=1.005*b2),applies=bool(margin>=20),R2=bool(abs(b3/b2-1)<=0.05),R3=bool(min(disp[0],disp[1])>disp[2]))
    out.append(rec); print(['%.1f'%x for x in g],'margin %.1f'%margin,'bc3 %.4f bc2 %.4f ratio %.4f'%(b3,b2,b3/b2),'disp',np.round(disp,4),rec['R1'],rec['applies'],rec['R2'],rec['R3'])
json.dump(out,open('round19_three_general.json','w'),indent=1)
