"""Round 7 (23 Dec 2026). THIS HEADER IS COMMITTED BEFORE THE FIRST RUN. Verification of mathematics.
THE CLOSE-LABEL CONSTANT FOR UNEQUAL COUNTS.  Same Gaussian limit as eq. (G), two variables. With phi_1 = xi_1 theta,
phi_2 = xi_2 theta, beta = C / theta^2, r_1 = n_1/m, r_2 = n_2/m, the two reduced fields become, up to positive factors,
  G_1 = -xi_1 E(xi_1) + r_2 (1 - xi_1 - xi_2) E(1 - xi_1 - xi_2) + (1 - xi_1) E(1 - xi_1),
  G_2 = -xi_2 E(xi_2) + r_1 (1 - xi_1 - xi_2) E(1 - xi_1 - xi_2) + (1 - xi_2) E(1 - xi_2),   E(z) = exp(-C z^2 / 2).
C_c(r_1, r_2) is the C at which G_1 = G_2 = 0 and det d(G_1,G_2)/d(xi_1,xi_2) = 0 (the fold of the node near the labels).
Pass: (a) C_c(4,4) and C_c(15,15) equal the equal-count C_c of the paper (10.921, 13.925) within 1e-6 relative;
      (b) C_c(4,12) within 0.5 % of beta_c theta^2 = 12.5225 measured at theta = 0.1 in round 6, and closer to it
          than the theta = 0.2 value (12.5384) is;
      (c) C_c(2,16) within 0.5 % of beta_c theta^2 measured here at theta = 0.1 with round 6's method.
Reported, no rule: xi_1, xi_2 at the fold; a small table of C_c(r_1, r_2)."""
import numpy as np, json, sys
from scipy.optimize import fsolve
def Gun(x,C,r1,r2):
    E=lambda z: np.exp(-C*z*z/2); x1,x2=x; s=1-x1-x2
    return np.array([-x1*E(x1)+r2*s*E(s)+(1-x1)*E(1-x1), -x2*E(x2)+r1*s*E(s)+(1-x2)*E(1-x2)])
def sys3(v,r1,r2):
    x=v[:2]; C=v[2]; e=1e-6; J=np.array([(Gun(x+e*np.eye(2)[k],C,r1,r2)-Gun(x-e*np.eye(2)[k],C,r1,r2))/(2*e) for k in range(2)]).T
    return np.r_[Gun(x,C,r1,r2),np.linalg.det(J)*1e2]
def Cc2(r1,r2):
    best=None
    for C0 in (8,10,12,14,16,18,22):
        for x0 in ((0.08,0.08),(0.12,0.04),(0.04,0.12),(0.15,0.02),(0.02,0.15),(0.1,0.06),(0.06,0.1)):
            v,info,ier,_=fsolve(sys3,[x0[0],x0[1],C0],args=(r1,r2),full_output=True,xtol=1e-13)
            if np.abs(sys3(v,r1,r2)).max()<1e-9 and 0<v[0]<0.5 and 0<v[1]<0.5 and v[0]+v[1]<1 and v[2]>0:
                if best is None or v[2]>best[2]: best=v   # the node near the labels is lost at the largest such C
    return best
out={}
a=Cc2(4,4); b=Cc2(15,15); out['equal']=dict(C44=a.tolist(),C1515=b.tolist(),met=bool(abs(a[2]/10.921386381729672-1)<1e-6 and abs(b[2]/13.925396759685556-1)<1e-6)); print('a',a,b,out['equal']['met'])
c=Cc2(4,12); out['4_12']=dict(sol=c.tolist(),measured_01=12.522535808019137,measured_02=12.538436183690429,rel=abs(c[2]/12.522535808019137-1),met=bool(abs(c[2]/12.522535808019137-1)<=0.005 and abs(c[2]-12.522535808019137)<abs(12.538436183690429-12.522535808019137))); print('b',c,out['4_12'])
sys.argv=['x','none']; src=open('round6_unequal.py').read(); exec(src.split("out={'cases':[]}")[0].split('import numpy as np, json, sys')[1].replace("sys.argv=['x','none']; ",""))
d=Cc2(2,16); bc,_=find_bc(0.1,2,16,2.0*(Cc(16.0)[0]/0.01)); out['2_16']=dict(sol=d.tolist(),measured_01=bc*0.01,rel=abs(d[2]/(bc*0.01)-1),met=bool(abs(d[2]/(bc*0.01)-1)<=0.005)); print('c',d,bc*0.01,out['2_16']['met'])
tab={}
for r1,r2 in ((1,1),(1,4),(1,15),(4,4),(4,15),(15,15),(4,12),(2,16),(8,8)):
    v=Cc2(r1,r2); tab[f'{r1},{r2}']=v.tolist(); print(r1,r2,np.round(v,4))
out['table']=tab; json.dump(out,open('round7_Cc_unequal.json','w'),indent=1)
