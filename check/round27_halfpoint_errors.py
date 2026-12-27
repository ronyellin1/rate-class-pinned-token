"""Round 27. Error bars for the half-points of Fig. basin (a), from the stored counts; no new runs.
Rule, written before the calculation: at each sharpness the count out of 20 is redrawn from a binomial with
p = (count + 1/2)/21 (so that 0 and 20 are not treated as certain); the half-point is re-read by the same rule as in the
paper (first crossing of 10, linear between the two sharpness values); 20000 redraws; the bar is the 16th to 84th percentile.
A redraw with no crossing inside the range run is counted and left out of the percentiles.
Expectation (stated in the chat before this was run, no pass condition): bars of roughly 5 to 10% of the half-point,
wider where the counts rise slowly with the sharpness; comparable to the +-15% band of the fit.
Covers only the spread from twenty starts; not the choice of sharpness values or of the reading rule.
Correction after the first run, rule unchanged: for (64,24,4) the count at beta = 5.5 from round 11 (20 of 20) was left out; added.
Where more than 5% of the redraws have no crossing inside the range run, the bar is open on that side (flag open_side)."""
import numpy as np, json
bc=lambda N,m:0.5*np.log(1+N/m)
def unit(k,c,N,m): return [x*bc(N,m) for x in k],c
two={ # (d,N,m): (betas, kept of 20)
 (3,24,1):unit([0.8,1.2,2,3,5],[0,4,14,18,20],24,1),(8,24,1):unit([1.2,2,3,5],[0,3,10,20],24,1),
 (32,24,1):unit([1.2,2,3,5,8],[0,0,1,11,17],24,1),(64,24,1):unit([1.2,2,3,5,8],[0,0,0,4,15],24,1),
 (3,48,1):unit([0.8,1.2,2,3,5],[0,5,13,18,20],48,1),(3,24,2):unit([0.8,1.2,2,3,5],[0,6,16,19,20],24,2),
 (16,24,1):None,(64,24,4):([1.5,2,2.7,3.3,4,5.5],[0,0,0,4,12,20]),(16,12,1):([2.2,3,3.7,4.5,5.5],[0,0,1,5,11]),
 (64,24,2):([3.5,4.5,5.5,6.5,8],[0,0,3,9,14]),(64,12,1):([4.5,5.5,6.7,8,9.5],[0,1,3,8,11])}
r11=json.load(open('round11_basin_estimate.json'))['X2']; two[(16,24,1)]=([r['beta'] for r in r11['rows']],[r['counts']['KEEP'] for r in r11['rows']])
r13=json.load(open('round13_three_labels.json')); r14=json.load(open('round14_three_labels_factor_result.json'))['configs']
two3={(v['d'],24,1):([r['beta'] for r in v['rows']],[r['counts']['3']+r['counts']['2'] for r in v['rows']]) for v in r13.values()}
all3={(v['d'],24,1):([r['beta'] for r in v['rows']],[r['counts']['3'] for r in v['rows']]) for v in r13.values() if v['half_all_three']}
all3.update({(v['d'],v['N'],v['m']):([r['beta'] for r in v['table']],[r['three'] for r in v['table']]) for v in r14.values()})
def half(b,c):
    for i in range(len(b)-1):
        if c[i]<10<=c[i+1]: return b[i]+(10-c[i])/(c[i+1]-c[i])*(b[i+1]-b[i])
    return np.nan
rng=np.random.default_rng(27); out={}
for name,S in (('two',two),('two_of_three',two3),('all_three',all3)):
    for k,(b,c) in S.items():
        h=half(b,c); p=(np.array(c)+0.5)/21; D=rng.binomial(20,p,size=(20000,len(c)))
        hs=np.array([half(b,x) for x in D]); ok=~np.isnan(hs); lo,hi=np.percentile(hs[ok],[16,84])
        out[f'{name} {k}']=dict(betas=list(map(float,b)),counts=list(map(int,c)),half=float(h),lo=float(lo),hi=float(hi),minus_pct=float(100*(h-lo)/h),plus_pct=float(100*(hi-h)/h),no_crossing_frac=float(1-ok.mean()),open_side=(None if 1-ok.mean()<=0.05 else ('up' if c[-1]<15 and c[0]<10 and (np.array(D)[~ok,-1]<10).mean()>0.5 else 'down')))
        print(f"{name:13s}{str(k):13s} half {h:6.2f}  -{100*(h-lo)/h:4.1f}% +{100*(hi-h)/h:4.1f}%  no crossing {1-ok.mean():.3f}")
json.dump(out,open('round27_halfpoint_errors.json','w'),indent=1)
