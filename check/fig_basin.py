"""Fig. basin (half-points recomputed from the stored counts, round 23; x-axis: the registered law): measured half-points against the fitted power law (eq. power). Data: rounds 4, 8, 9, 11, 12, 13, 13b, 14."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
law=lambda d,N,m:1.2562804716*d**0.40316*N**0.14058*m**(-0.71274)
fit=[(3,24,1,2.704),(8,24,1,4.828),(16,24,1,6.0),(32,24,1,7.725),(64,24,1,10.681),(64,24,4,3.825),(16,12,1,5.333),(3,48,1,3.308),(3,24,2,1.949)]
test=[(64,24,2,6.8),(64,12,1,9.0)]
two3=[(8,24,1,3.8),(16,24,1,5.43),(32,24,1,7.17)]
all3=[(8,24,1,6.43),(16,24,1,7.5),(32,24,1,12.0),(64,24,2,8.5),(64,24,4,4.5),(16,24,2,5.55),(16,12,1,6.0)]
plt.rcParams.update({'font.size':9})
fig,ax=plt.subplots(figsize=(4.3,4.1),dpi=300)
x=np.array([1.5,16]); ax.fill_between(x,0.85*x,1.15*x,color='0.88',lw=0); ax.plot(x,x,'k-',lw=1); ax.plot(x,1.4*x,'k:',lw=1)
def P(pts,**k): ax.plot([law(*p[:3]) for p in pts],[p[3] for p in pts],ls='',**k)
P(fit,marker='o',ms=6,mfc='C0',mec='k',label='two labels, fitted')
P(test,marker='*',ms=11,mfc='C1',mec='k',label='two labels, predicted')
P(two3,marker='^',ms=7,mfc='w',mec='C2',mew=1.5,label='three labels, two kept')
P(all3,marker='s',ms=6,mfc='w',mec='C3',mew=1.5,label='three labels, all kept')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1.5,16); ax.set_ylim(1.5,16)
t=[2,3,4,6,8,12]; ax.set_xticks(t); ax.set_yticks(t); ax.set_xticklabels(t); ax.set_yticklabels(t); ax.minorticks_off()
ax.set_xlabel(r'fitted law, $1.26\,d^{0.40}N^{0.14}m^{-0.71}$'); ax.set_ylabel(r'measured $\beta^{*}$')
ax.legend(fontsize=8,loc='upper left',frameon=False,handletextpad=0.3); ax.set_aspect('equal'); fig.tight_layout()
for f in sys.argv[1:]: fig.savefig(f)
