"""Candidate figures A (the claim) and B (mask basin). A: eq. (rate) at V = I, lambda/g = n/(n+m) - tanh(beta), and eq. (bc).
B: counts of Table dim (rounds 4, 8, 9, 9b without the mask; round 21 with it)."""
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9})
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0),dpi=300); b=np.linspace(0,3,400); n=4
ax[0].axhspan(-0.4,0,color='0.84',lw=0); ax[0].axhline(0,color='k',lw=0.8)
for m,c,l in ((0,'0.35','no pinned token'),(1,'C0','$m=1$'),(2,'C3','$m=2$'),(3,'C2','$m=3$')):
    ax[0].plot(b,n/(n+m)-np.tanh(b),color=c,lw=2,label=l)
    if m: bc=0.5*np.log(1+2*n/m); ax[0].plot([bc],[0],'o',color=c,ms=6)
ax[0].text(2.95,-0.33,'stable',ha='right',fontsize=8.5); ax[0].text(2.95,0.9,'unstable',ha='right',fontsize=8.5)
ax[0].set_xlim(0,3); ax[0].set_ylim(-0.4,1.02); ax[0].set_xlabel(r'sharpness $\beta$'); ax[0].set_ylabel(r'growth rate of the fastest mode, $\lambda/g$'); ax[0].legend(fontsize=8,frameon=False,loc='upper center'); ax[0].set_title('(a)',loc='left',fontsize=9)
r=np.logspace(-0.5,2,200); bc=0.5*np.log(1+2*r); ax[1].fill_between(r,bc,6,color='0.84',lw=0); ax[1].plot(r,bc,'k',lw=2)
from scipy.optimize import brentq
f3=lambda rr:brentq(lambda q:np.exp(1.5*q)-(3*rr+2)*(0.5+0.75*q),1e-6,20)      # m e^{1.5b} = (3n+2m)(0.5+0.75b), a function of n/m (round 22)
b3=[f3(nn) for nn in r]
ax[1].fill_between(r,b3,6,color='0.66',lw=0); ax[1].plot(r,b3,'k--',lw=1.5,label=r'three labels at $120^\circ$')
for mm,cc in ((1,'C0'),(2,'C3'),(3,'C2')): ax[1].plot([n/mm],[0.5*np.log(1+2*n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5); ax[1].plot([n/mm],[f3(n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5)
ax[1].plot([],[],'k',lw=2,label='two opposite labels'); ax[1].legend(fontsize=8,frameon=False,loc='upper left')
ax[1].text(60,0.45,'unstable',fontsize=8.5,ha='right')
ax[1].text(0.42,3.3,'stable for two and\nfor three labels',fontsize=8.5,linespacing=1.25); ax[1].text(7.5,2.02,'stable for two labels',fontsize=8.5,rotation=21,rotation_mode='anchor')
ax[1].set_xscale('log'); ax[1].set_xlim(r[0],r[-1]); ax[1].set_ylim(0,5.5); ax[1].set_xlabel(r'free tokens per pinned token, $n/m$'); ax[1].set_ylabel(r'threshold $\beta_c$'); ax[1].set_title('(b)',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1])
fig,ax=plt.subplots(figsize=(4.3,3.0),dpi=300); k=[1.2,2,3,5,8]
U={3:[4,14,18,20],8:[0,3,10,20],32:[0,0,1,11,17]}; M={3:[20,20,20,20],8:[12,20,20,20],32:[6,13,18,19,19]}
for d,c in ((3,'C0'),(8,'C2'),(32,'C3')):
    ax.plot(k[:len(U[d])],U[d],'o-',color=c,lw=1.6,ms=4,label=f'$d={d}$, no mask'); ax.plot(k[:len(M[d])],M[d],'s--',color=c,lw=1.6,ms=4,mfc='w',label=f'$d={d}$, mask')
ax.set_xscale('log'); ax.set_xticks(k); ax.set_xticklabels(['1.2','2','3','5','8']); ax.minorticks_off(); ax.set_ylim(-0.8,21); ax.set_yticks([0,5,10,15,20])
ax.set_xlabel(r'sharpness $\beta/\beta_c$'); ax.set_ylabel('runs of 20 keeping both labels'); ax.legend(fontsize=7,frameon=False,ncol=1,loc='lower right'); fig.tight_layout(); fig.savefig(sys.argv[2])
