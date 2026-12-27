"""Figure only (23 Dec 2026): illustrates results already checked in ghost_scaling_check and round4 G1. No new claim.
Case theta = pi/2, n = 4, m = 1. Left: the stable and the unstable fixed point against beta/beta_c (zeros of the reduced field). Right: phi(t) from the label for
three distances below beta_c, with the time pi/sqrt(a b (beta_c - beta)) of eq. (ghostT) marked."""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
sys.argv=['x','none']; exec(open('round4_growth.py').read().split("if PART in('all','1')")[0])
g=[x for x in json.load(open('round4_growth.json'))['PART2']['G1'] if x['theta']=='pi/2' and x['r']==4.0][0]
th=np.pi/2; r=4.0; bc=g['beta_c']; a=g['a']; b=g['b']; pf=g['phi_fold']
fig,ax3=plt.subplots(1,3,figsize=(12.6,3.6)); ax=[ax3[0],ax3[2]]; axm=ax3[1]
from scipy.optimize import brentq
bs=bc*np.r_[1+np.logspace(-6,np.log10(0.35),160)]; st=[]; un=[]
for be in bs:
    ps=np.linspace(1e-9,th/2*0.98,6001); v=fvec(ps,be,th,r); idx=[i for i in range(len(ps)-1) if v[i]*v[i+1]<0][:2]
    z=[brentq(lambda p:f(p,be,th,r),ps[i],ps[i+1],xtol=1e-14) for i in idx]; st.append(z[0]); un.append(z[1])
B=np.r_[1.0,bs/bc]; ax[0].plot(B,np.r_[pf,st],'k-',lw=1.8,label='stable: the cluster rests here'); ax[0].plot(B,np.r_[pf,un],'k--',lw=1.4,label='unstable: edge of its basin')
from scipy.optimize import minimize_scalar
bl=np.linspace(0.85,1.0,40); gl=[minimize_scalar(lambda p:f(p,x*bc,th,r),bounds=(0.03,0.30),method='bounded',options=dict(xatol=1e-10)).x for x in bl]
ax[0].plot(bl,gl,':',color='C3',lw=1.6,label='no fixed point: slowest place (ghost)')
ax[0].plot([1],[pf],'o',color='C3',ms=6); ax[0].axvline(1,color='0.7',lw=0.7); ax[0].axvspan(0.85,1,color='C3',alpha=0.07)
ax[0].annotate('the two meet',xy=(1,pf),xytext=(0.885,0.22),fontsize=7.5,color='C3',arrowprops=dict(arrowstyle='->',color='C3',lw=0.8))
ax[0].text(0.862,0.03,'the cluster leaves',fontsize=7.5,color='0.3')
ax[0].set_xlim(0.85,1.35); ax[0].set_ylim(0,0.45); ax[0].set_xlabel(r'sharpness in units of the threshold, $\beta/\beta_c$'); ax[0].set_ylabel(r'distance of the cluster from its label, $\varphi$ (rad)'); ax[0].legend(frameon=False,fontsize=8,loc='upper right')
ps=np.linspace(0,0.3,600)
for fac,c,l in ((1.03,'C0',r'$1.03\,\beta_c$: two fixed points'),(1.0,'k',r'$\beta_c$: they meet'),(0.97,'C3',r'$0.97\,\beta_c$: none')):
    axm.plot(ps,fvec(ps,fac*bc,th,r),color=c,lw=1.6,label=l)
axm.axhline(0,color='0.6',lw=0.7); axm.plot([pf],[0],'o',color='C3',ms=5); axm.set_ylim(-0.0062,0.007); axm.legend(frameon=False,fontsize=7,loc='lower left',borderaxespad=0.2,handlelength=1.2)
axm.annotate('',xy=(0.27,-0.0018),xytext=(0.27,0.005),arrowprops=dict(arrowstyle='->',color='0.35',lw=0.9)); axm.text(0.283,0.0016,'sharper attention',rotation=90,fontsize=7.5,color='0.35',va='center')
axm.set_xlabel(r'$\varphi$ (rad)'); axm.set_ylabel(r'speed of the cluster away from its label, $\dot\varphi$')
for q,t in zip(ax3,'abc'): q.set_title('('+t+')',loc='left',fontsize=9)
out={}
for rel,c in ((1e-2,'C3'),(1e-3,'C1'),(1e-4,'C2')):
    beta=bc*(1-rel); T=np.pi/np.sqrt(a*b*bc*rel)
    ev=lambda t,y: y[0]-0.9*th/2; ev.terminal=True
    s=solve_ivp(lambda t,y:[f(y[0],beta,th,r)],[0,50*T],[0.0],events=ev,rtol=1e-10,atol=1e-12,dense_output=True,method='LSODA')
    t=np.logspace(0,np.log10(s.t[-1]),800); ax[1].semilogx(t,s.sol(t)[0],color=c,lw=1.6,label=r'$(\beta_c-\beta)/\beta_c=10^{%d}$'%int(np.log10(rel)))
    ax[1].axvline(T,color=c,lw=0.8,ls=':'); out[str(rel)]=dict(T_formula=T,T_sim=float(s.t_events[0][0]))
ax[1].axhline(pf,color='0.6',lw=0.7); ax[1].text(1.2,pf+0.012,'where the fixed point was',fontsize=7,color='0.4')
ax[1].set_xlabel('time'); ax[1].set_ylabel(r'$\varphi$ (rad)'); ax[1].legend(frameon=False,fontsize=8,loc='upper left')
plt.tight_layout(); plt.savefig('../figs/fig-ghost.png',dpi=200); out['ghost_line']=dict(beta_over_bc=bl.tolist(),phi_min=[float(x) for x in gl]); out['branch']=dict(beta_over_bc=B.tolist(),stable=[pf]+st,unstable=[pf]+un); json.dump(out,open('fig_ghost.json','w'),indent=1); print(out,bc,pf)
