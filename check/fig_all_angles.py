"""Fig. all-angles, drawn from stored data: round4_growth.json, PART1 (the curve beta_c(theta) for n/m = 1, 4, 15; the
constants C_c, C_1, K, beta_0; the rise near opposite labels). Usage: python3 fig_all_angles.py out.png [out2.png]"""
import numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P=json.load(open('round4_growth.json'))['PART1']; cur=P['curve']
plt.rcParams.update({'font.size':10}); fig,ax=plt.subplots(1,2,figsize=(9.2,3.6),dpi=200)
for r,c in (('1','0.55'),('4','C0'),('15','C3')):
    th=np.array(cur[r]['theta']); bc=np.array(cur[r]['beta_c']); ax[0].plot(th,bc,color=c,lw=2.4,label=f'$n/m={r}$'); ax[0].plot([np.pi],[cur[r]['beta_0']],'o',color=c,ms=6)
    if r in P:
        t=th[th<=1.9]; ax[0].plot(t,P[r]['C_c']/t**2+P[r]['C_1'],'k--',lw=1.1,dashes=(3,2))
        ch=np.linspace(1e-3,0.5,60); ax[0].plot(np.pi-ch,P[r]['beta_0']+P[r]['K']*ch**(2/3),'k:',lw=1.6)
ax[0].set_yscale('log'); ax[0].set_xticks([0.5,1,np.pi/2,2,2.5,np.pi]); ax[0].set_xticklabels(['0.5','1',r'$\pi/2$','2','2.5',r'$\pi$'])
ax[0].set_xlabel(r'angle between the labels $\theta$'); ax[0].set_ylabel(r'$\beta_c$'); ax[0].legend(frameon=False,fontsize=9)
for r,c in (('4','C0'),('15','C3')):
    e=np.array(P[r]['eps']); ax[1].plot(e,P[r]['delta_beta'],'o',color=c,ms=5,label=f'$n/m={r}$'); ax[1].plot(e,P[r]['K']*e**(2/3),color=c,lw=1.2)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel(r'$\pi-\theta$'); ax[1].set_ylabel(r'$\beta_c(\theta)-\beta_c(\pi)$'); ax[1].legend(frameon=False,fontsize=9)
fig.tight_layout()
for f in sys.argv[1:]: fig.savefig(f)
