"""Fig. claim, three panels, drawn in the order (a) rate, (b) threshold, (c) the state. In the code below the
state is built first. A drawing of the state: two opposite labels on the sphere, pinned and free tokens on
each, and the tilt whose growth rate is eq. (rate). (b) eq. (rate) at V = I. (c) eq. (bc) and eq. (three) against n/m,
with the threshold under the causal mask in the worst order of the tokens, (1/2)ln(1+n/m) (round 26). Nothing here is fitted. Usage: python3 fig_claim.py out.png"""
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import brentq
plt.rcParams.update({'font.size':9})
fig=plt.figure(figsize=(9.6,6.9),dpi=300); gs=fig.add_gridspec(2,2,height_ratios=[1,0.78]); ax=[fig.add_subplot(gs[1,:]),fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1])]   # code order: the state (bottom, small), rate (top left), threshold (top right)
a=ax[0]; t=np.linspace(0,2*np.pi,300); a.plot(np.cos(t),np.sin(t),color='0.6',lw=1.2); a.plot([0,0],[-1,1],color='0.8',lw=0.8,ls=':')
ph=0.36
for base,sg in ((0.0,1),(np.pi,-1)):                     # top label, bottom label; angles measured from the top, clockwise
    a.plot([np.sin(base)],[np.cos(base)],'s',color='k',ms=8,zorder=5)
    c=base+sg*ph                                         # both clusters lean to the right: toward each other
    for d in (-0.075,-0.025,0.025,0.075): a.plot([np.sin(c+d)],[np.cos(c+d)],'o',mfc='w',mec='C0',mew=1.4,ms=6,zorder=4)
    arc=np.linspace(base+sg*0.06,base+sg*0.27,30); a.plot(0.8*np.sin(arc),0.8*np.cos(arc),color='C3',lw=1.2)
    a.annotate('',xy=(0.8*np.sin(arc[-1]),0.8*np.cos(arc[-1])),xytext=(0.8*np.sin(arc[-4]),0.8*np.cos(arc[-4])),arrowprops=dict(arrowstyle='->',color='C3',lw=1.2))
a.text(0.02,0.52,r'tilt $\varphi$',color='C3',fontsize=8.5)
a.text(0,1.17,'label',ha='center',fontsize=8.5); a.text(0,-1.27,'label',ha='center',fontsize=8.5)
a.text(-0.14,1.0,r'$m$ pinned',ha='right',va='center',fontsize=8.5); a.text(-0.14,-1.0,r'$m$ pinned',ha='right',va='center',fontsize=8.5)
a.text(0.6,0.93,r'$n$ free',fontsize=8.5,color='C0',va='center'); a.text(0.6,-0.93,r'$n$ free',fontsize=8.5,color='C0',va='center')
a.set_xlim(-2.5,2.5); a.set_ylim(-1.4,1.33); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_color('k'); sp.set_linewidth(0.8); a.set_title('(c)',loc='left',fontsize=9)
b=np.linspace(0,3,400); n=4; a=ax[1]
INSET=not (len(sys.argv)>2 and sys.argv[2]=='noinset')
def tok(m,opp,bb): Z=(m+1)*np.exp(bb)+(opp+m)*np.exp(-bb); return (-m*np.exp(bb)+(opp+m)*np.exp(-bb))/Z   # under the mask: a token with none of its own label before it and opp of the other (round 26)
a.axhspan(-0.4,0,color='0.84',lw=0); a.axhline(0,color='k',lw=0.8)
a.fill_between(b,tok(0,1,b),tok(0,n,b),color='0.25',alpha=0.13,lw=0)
for m,c,l in ((0,'0.25','no pinned token'),(1,'C0','$m=1$'),(2,'C3','$m=2$'),(3,'C2','$m=3$')):
    a.plot(b,n/(n+m)-np.tanh(b),color=c,lw=2,label=l)
    if m: a.plot([0.5*np.log(1+2*n/m)],[0],'o',color=c,ms=6)
a.plot(b,tok(0,n,b),color='0.25',lw=1.3,ls='--',label='no pinned token, mask:\nworst order'); a.plot(b,tok(0,1,b),color='0.25',lw=1.3,ls=':',label='best order')
a.text(0.08,-0.3,'stable',ha='left',fontsize=8.5)
a.set_xlim(0,3); a.set_ylim(-0.4,1.02); a.set_xlabel(r'sharpness $\beta$'); a.set_ylabel(r'growth rate of the fastest mode, $\lambda/g$'); a.set_title('(a)',loc='left',fontsize=9)
if INSET:
    h,l=a.get_legend_handles_labels(); a.text(0.42,0.955,'unstable',ha='left',va='center',fontsize=8.5)
    a.legend(h[:4],l[:4],fontsize=7.2,frameon=False,loc='upper left',bbox_to_anchor=(0.115,0.93),ncol=2,handlelength=1.4,labelspacing=0.3,columnspacing=1.0,handletextpad=0.5)
    a.annotate('band: no pinned token, under the mask',xy=(1.2,0.2),xytext=(1.62,0.3),fontsize=6.6,ha='left',va='center',arrowprops=dict(arrowstyle='-',color='0.3',lw=0.6))
    q=a.inset_axes([0.66,0.60,0.32,0.37]); bb=np.linspace(0,1.8,300); q.axhspan(-0.45,0,color='0.84',lw=0); q.axhline(0,color='k',lw=0.6)
    q.plot(bb,1-np.tanh(bb),color='0.25',lw=1.4)
    for m,c in ((0,'0.25'),(1,'C0'),(2,'C3'),(3,'C2')):
        q.plot(bb,tok(m,n,bb),color=c,lw=1.4,ls='--')
        if m: q.plot([0.5*np.log(1+n/m)],[0],'o',mfc='w',mec=c,mew=1.1,ms=4.5)
    q.set_xlim(0,1.8); q.set_ylim(-0.45,1.02); q.tick_params(labelsize=5.8,length=2,pad=1.5); q.set_xticks([0,0.5,1,1.5]); q.set_yticks([0,0.5,1.0]); q.text(1.75,0.95,'mask,\nworst order',fontsize=6.2,ha='right',va='top',linespacing=1.1)
else:
    a.text(2.95,0.9,'unstable',ha='right',fontsize=8.5); a.legend(fontsize=7.6,frameon=False,loc='upper center',bbox_to_anchor=(0.6,1.0))
a=ax[2]; r=np.logspace(-0.5,2,200); bc=0.5*np.log(1+2*r); a.fill_between(r,bc,6,color='0.84',lw=0); a.plot(r,bc,'k',lw=2,label='two opposite labels')
f3=lambda rr:brentq(lambda q:np.exp(1.5*q)-(3*rr+2)*(0.5+0.75*q),1e-6,20)
b3=[f3(x) for x in r]; a.fill_between(r,b3,6,color='0.66',lw=0); a.plot(r,b3,'k--',lw=1.5,label=r'three labels at $120^\circ$')
a.plot(r,0.5*np.log(1+r),color='C1',lw=1.6,ls=':',label='under the mask, worst order')
for mm,cc in ((1,'C0'),(2,'C3'),(3,'C2')): a.plot([n/mm],[0.5*np.log(1+2*n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5); a.plot([n/mm],[f3(n/mm)],'o',color=cc,ms=6,mec='k',mew=0.6,zorder=5)
a.legend(fontsize=7.3,frameon=False,loc='upper left'); a.text(90,1.05,'unstable',fontsize=8.5,ha='right')
a.set_xscale('log'); a.set_xlim(r[0],r[-1]); a.set_ylim(0,5.5); a.set_xlabel(r'free tokens per pinned token, $n/m$'); a.set_ylabel(r'threshold $\beta_c$'); a.set_title('(b)',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1])
