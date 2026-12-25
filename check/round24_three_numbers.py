"""Round 24 (25 Dec 2026). No rule: three numbers quoted in the text that had no result file, computed from the symmetric
reduced field (pins at 0 and theta, m pinned and n free per label, clusters at phi and theta - phi):
  numerator of the field = -m e^{b cos phi} sin phi + n e^{b cos(theta-2phi)} sin(theta-2phi) + m e^{b cos(theta-phi)} sin(theta-phi)
beta_c(theta) = the beta at which its minimum over 0 < phi < theta/2 crosses zero.
 (1) two labels alone at 100 degrees, n = 4, m = 1;  (2) the rise of beta_c at 1 and 10 degrees from opposite, r = 4, 15."""
import numpy as np, json
from scipy.optimize import brentq, minimize_scalar
def num(p,b,th,n,m): return -m*np.exp(b*(np.cos(p)-1))*np.sin(p)+n*np.exp(b*(np.cos(th-2*p)-1))*np.sin(th-2*p)+m*np.exp(b*(np.cos(th-p)-1))*np.sin(th-p)
def fmin(b,th,n,m):
    g=np.linspace(1e-6,th/2-1e-6,4001); v=num(g,b,th,n,m); i=int(np.argmin(v)); lo=g[max(i-1,0)]; hi=g[min(i+1,len(g)-1)]
    return minimize_scalar(lambda p:num(p,b,th,n,m),bounds=(lo,hi),method='bounded',options={'xatol':1e-13}).fun
def bc(th,n,m):
    b0=0.5*np.log(1+2*n/m); return brentq(lambda b:fmin(b,th,n,m),b0*0.999,60,xtol=1e-12)
out={'two_labels_at_100_deg_n4_m1':bc(np.radians(100),4,1)}
for r in (4,15):
    b0=0.5*np.log(1+2*r)
    for deg in (1,10): out[f'rise_at_{deg}_deg_from_opposite_r{r}']=bc(np.pi-np.radians(deg),r,1)/b0-1
print(out); json.dump(out,open('round24_three_numbers.json','w'),indent=1)
