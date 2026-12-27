"""Fig. basin, two panels. (b): the counts of Table dim (rounds 4, 8, 9, 9b without the mask; round 21 with it). (a): (error bars: round 27; half-points recomputed from the stored counts, round 23; x-axis: the registered law): measured half-points against the fitted power law (eq. power). Data: rounds 4, 8, 9, 11, 12, 13, 13b, 14."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
law=lambda d,N,m:1.2562804716*d**0.40316*N**0.14058*m**(-0.71274)
fit=[(3,24,1,2.704),(8,24,1,4.828),(16,24,1,6.0),(32,24,1,7.725),(64,24,1,10.681),(64,24,4,3.825),(16,12,1,5.333),(3,48,1,3.308),(3,24,2,1.949)]
test=[(64,24,2,6.8),(64,12,1,9.0)]
two3=[(8,24,1,4.25),(16,24,1,5.43),(32,24,1,7.17)]
all3=[(8,24,1,6.43),(16,24,1,7.5),(32,24,1,12.0),(64,24,2,8.5),(64,24,4,4.5),(16,24,2,5.55),(16,12,1,6.0)]
plt.rcParams.update({'font.size':9})
fig,axs=plt.subplots(1,2,figsize=(8.6,4.0),dpi=300); ax=axs[0]
x=np.array([1.5,16]); ax.fill_between(x,0.85*x,1.15*x,color='0.88',lw=0); ax.plot(x,x,'k-',lw=1); ax.plot(x,1.4*x,'k:',lw=1)
import json; ERR=json.load(open(__file__.replace('fig_basin.py','round27_halfpoint_errors.json')))
def P(pts,key='two',ec='k',**k):
    for p in pts:  # error bars of round 27: spread from twenty starts; an arrow where the bar is open on that side
        e=ERR[f"{key} ({p[0]}, {p[1]}, {p[2]})"]; x=law(*p[:3]); o=e['open_side']
        if o!='down': ax.plot([x,x],[e['lo'],p[3]],'-',color=ec,lw=1,zorder=1.5); ax.plot([x/1.025,x*1.025],[e['lo']]*2,'-',color=ec,lw=1,zorder=1.5)
        if o!='up': ax.plot([x,x],[p[3],e['hi']],'-',color=ec,lw=1,zorder=1.5); ax.plot([x/1.025,x*1.025],[e['hi']]*2,'-',color=ec,lw=1,zorder=1.5)
        if o: y2=p[3]*(1.16 if o=='up' else 1/1.16); ax.annotate('',xy=(x,y2),xytext=(x,p[3]),arrowprops=dict(arrowstyle='->',color=ec,lw=1),zorder=1.5)
    ax.plot([law(*p[:3]) for p in pts],[p[3] for p in pts],ls='',zorder=3,**k)
P(fit,marker='o',ms=6,mfc='C0',mec='k',label='two labels, fitted')
P(test,marker='*',ms=11,mfc='C1',mec='k',label='two labels, predicted')
P(two3,key='two_of_three',ec='C2',marker='^',ms=7,mfc='w',mec='C2',mew=1.5,label='three labels, two kept')
P(all3,key='all_three',ec='C3',marker='s',ms=6,mfc='w',mec='C3',mew=1.5,label='three labels, all kept')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1.5,16); ax.set_ylim(1.5,16)
t=[2,3,4,6,8,12]; ax.set_xticks(t); ax.set_yticks(t); ax.set_xticklabels(t); ax.set_yticklabels(t); ax.minorticks_off()
ax.set_xlabel(r'fitted law, $1.26\,d^{0.40}N^{0.14}m^{-0.71}$'); ax.set_ylabel(r'measured sharpness at the half-point, $\beta^{*}$')
ax.legend(fontsize=8,loc='upper left',frameon=False,handletextpad=0.3); ax.set_aspect('equal'); ax.set_title('(a)',loc='left',fontsize=9)
ax=axs[1]; k=[1.2,2,3,5,8]
U={3:[4,14,18,20],8:[0,3,10,20],32:[0,0,1,11,17]}; M={3:[20,20,20,20],8:[12,20,20,20],32:[6,13,18,19,19]}
for d,c in ((3,'C0'),(8,'C2'),(32,'C3')):
    ax.plot(k[:len(U[d])],U[d],'o-',color=c,lw=1.6,ms=5,label=f'$d={d}$, no mask'); ax.plot(k[:len(M[d])],M[d],'s--',color=c,lw=1.6,ms=5,mfc='w',label=f'$d={d}$, mask')
ax.set_xscale('log'); ax.set_xticks(k); ax.set_xticklabels(['1.2','2','3','5','8']); ax.minorticks_off(); ax.set_ylim(-0.8,21); ax.set_yticks([0,5,10,15,20])
ax.set_xlabel(r'sharpness in units of the threshold, $\beta/\beta_c$'); ax.set_ylabel('runs of 20 keeping both labels'); ax.legend(fontsize=7.5,frameon=False,loc='lower right'); ax.set_title('(b)',loc='left',fontsize=9); fig.tight_layout()
for f in sys.argv[1:]: fig.savefig(f)
