"""Round 18 (registered 25 Dec 2026, committed before its run).  WHY THE TWO SOFT MODES DIFFER: THE PULL BETWEEN THE CLUSTERS.
Explanation to be tested (written after round 17 failed its rule B1): on the turned state the two in-plane modes,
clusters turning together and clusters turning against each other, differ only through the attention one free
cluster gives the other. From the Jacobian, the difference of their rates should be
      D = 2 w12 (v sin^2(th) + cos^2(th)),   w12 = n e^{-beta} / (n e^{beta} + n e^{-beta} + m e^{beta cos(phi)} + m e^{-beta cos(phi)}),
with th = a + phi the angle of the cluster from e1 and phi its turn; "against" is the less stable one.
Disclosure: before registering I checked this by hand on ONE case already run in round 17, (4,1), beta 3, 5 degrees:
formula 0.00398, found 0.00397. The cases below are new.
REGISTERED: D within 2 % of (rate against) - (rate together) from the full Jacobian of individual tokens, at
v = 1.02 v_fold, for (n, m, beta, a in degrees) = (8,2,2.5,7), (15,1,4,3), (4,1,2,5), (6,3,3.5,12), (10,1,1.8,2).
"""
import numpy as np, json, importlib.util, sys, io, contextlib
src=open('round17_value_general.py').read().split('out={')[0]      # the functions of round 17, nothing run
ns={}; exec(src,ns)
F=None
def Ff(psi,a,b,n,m,v):
    th=a+psi; Z=2*n*np.cosh(b)+2*m*np.cosh(b*np.cos(psi))
    return (2*n*np.sinh(b)*(1-v)*np.sin(th)*np.cos(th)+2*m*np.sinh(b*np.cos(psi))*(np.cos(th)*np.sin(a)-v*np.sin(th)*np.cos(a)))/Z
from scipy.optimize import brentq, minimize_scalar
def minF(v,a,b,n,m):
    ps=np.linspace(0,1.0,20001); f=Ff(ps,a,b,n,m,v); k=int(np.argmin(f)); lo,hi=ps[max(k-1,0)],ps[min(k+1,len(ps)-1)]
    r=minimize_scalar(Ff,bounds=(lo,hi),args=(a,b,n,m,v),method='bounded',options=dict(xatol=1e-14)); return min(float(r.fun),float(f[k]))
def vfold(a,b,n,m): return brentq(lambda v:minF(v,a,b,n,m),n/(n+m)+1e-12,0.9999,xtol=1e-14)
def node(a,b,n,m,v):
    ps=np.linspace(0,1.0,20001); f=Ff(ps,a,b,n,m,v); i=np.where((f[:-1]>0)&(f[1:]<=0))[0]; return brentq(Ff,ps[i[0]],ps[i[0]+1],args=(a,b,n,m,v),xtol=1e-15)
out=[]
for (n,m,b,deg) in [(8,2,2.5,7),(15,1,4,3),(4,1,2,5),(6,3,3.5,12),(10,1,1.8,2)]:
    a=np.radians(deg); v=min(1.02*vfold(a,b,n,m),0.9999); phi=node(a,b,n,m,v); th=a+phi
    p=np.array([np.cos(a),np.sin(a),0.]); x=np.array([np.cos(th),np.sin(th),0.]); V=np.diag([v,1.,1.])
    X=ns['state'](x,n); J,B=ns['jac'](X,ns['pins'](p,m),V,b); w,U=np.linalg.eig(J); rates={}
    for k in range(len(w)):
        d=(B@U[:,k].real).reshape(-1,3); c1=d[:n].mean(0); c2=d[n:].mean(0); within=np.abs(d[:n]-c1).max()+np.abs(d[n:]-c2).max(); oop=np.abs(d[:,2]).sum()/np.abs(d).sum()
        if within<1e-6 and oop<1e-6: rates['together' if np.linalg.norm(c1-c2)>np.linalg.norm(c1+c2) else 'against']=float(w[k].real)
    w12=n*np.exp(-b)/(n*np.exp(b)+n*np.exp(-b)+m*np.exp(b*np.cos(phi))+m*np.exp(-b*np.cos(phi))); D=2*w12*(v*np.sin(th)**2+np.cos(th)**2)
    found=rates['against']-rates['together']; out.append(dict(n=n,m=m,beta=b,deg=deg,v=v,phi=phi,rates=rates,found=found,formula=float(D),ratio=found/float(D),met=bool(abs(found/float(D)-1)<=0.02)))
    print(n,m,b,deg,'v %.4f phi %.3f'%(v,phi),rates,'found %.6f formula %.6f ratio %.4f'%(found,D,found/D))
json.dump(out,open('round18_split.json','w'),indent=1)
