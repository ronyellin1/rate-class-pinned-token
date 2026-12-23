"""Figure only (23 Dec 2026): illustrates results already checked in ghost_scaling_check and round4 G1. No new claim.
Case theta = pi/2, n = 4, m = 1. Left: reduced field above, at and below beta_c. Right: phi(t) from the label for
three distances below beta_c, with the time pi/sqrt(a b (beta_c - beta)) of eq. (ghostT) marked."""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
g=[x for x in json.load(open('round4_growth.json'))['PART2']['G1'] if x['theta']=='pi/2' and x['r']==4.0][0]
th=np.pi/2; r=4.0; bc=g['beta_c']; a=g['a']; b=g['b']; pf=g['phi_fold']
fig,ax=plt.subplots(1,2,figsize=(9.2,3.5)); ps=np.linspace(0,0.3,600)
for fac,c,l in ((1.03,'C0',r'$\beta=1.03\,\beta_c$'),(1.0,'k',r'$\beta=\beta_c$'),(0.97,'C3',r'$\beta=0.97\,\beta_c$')):
    ax[0].plot(ps,fvec(ps,fac*bc,th,r),color=c,lw=1.6,label=l)
ax[0].axhline(0,color='0.6',lw=0.7); ax[0].set_xlabel(r'distance of the cluster from its label, $\varphi$ (rad)'); ax[0].set_ylabel(r'speed toward the other label, $\dot\varphi$'); ax[0].legend(frameon=False,fontsize=8); ax[0].set_ylim(-0.004,0.006)
out={}
for rel,c in ((1e-2,'C3'),(1e-3,'C1'),(1e-4,'C2')):
    beta=bc*(1-rel); T=np.pi/np.sqrt(a*b*bc*rel)
    ev=lambda t,y: y[0]-0.9*th/2; ev.terminal=True
    s=solve_ivp(lambda t,y:[f(y[0],beta,th,r)],[0,50*T],[0.0],events=ev,rtol=1e-10,atol=1e-12,dense_output=True,method='LSODA')
    t=np.logspace(0,np.log10(s.t[-1]),800); ax[1].semilogx(t,s.sol(t)[0],color=c,lw=1.6,label=r'$(\beta_c-\beta)/\beta_c=10^{%d}$'%int(np.log10(rel)))
    ax[1].axvline(T,color=c,lw=0.8,ls=':'); out[str(rel)]=dict(T_formula=T,T_sim=float(s.t_events[0][0]))
ax[1].axhline(pf,color='0.6',lw=0.7); ax[1].text(1.2,pf+0.012,'where the fixed point was',fontsize=7,color='0.4')
ax[1].set_xlabel('time'); ax[1].set_ylabel(r'$\varphi$ (rad)'); ax[1].legend(frameon=False,fontsize=8,loc='upper left')
plt.tight_layout(); plt.savefig('../figs/fig-ghost.png',dpi=200); json.dump(out,open('fig_ghost.json','w'),indent=1); print(out,bc,pf)
