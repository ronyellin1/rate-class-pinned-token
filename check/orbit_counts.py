"""Orbit counts used in Appendix A (Step 2): the number of orbits of the symmetric group S_k on
(ordered pair, ordered pair), (ordered pair, point) and (point, point), by direct enumeration, k = 3..6.
Stated in the text: 7, 3, 2 for k >= 4 and 6, 3, 2 for k = 3."""
import itertools, json
def orbits(k,A,B):
    seen=set(); n=0
    perms=list(itertools.permutations(range(k)))
    for a in A:
        for b in B:
            if (a,b) in seen: continue
            n+=1
            for p in perms:
                seen.add((tuple(p[i] for i in a),tuple(p[i] for i in b)))
    return n
out={}
for k in range(3,7):
    P=[(i,j) for i in range(k) for j in range(k) if i!=j]; Q=[(i,) for i in range(k)]
    out[k]=dict(pair_pair=orbits(k,P,P),pair_point=orbits(k,P,Q),point_point=orbits(k,Q,Q))
json.dump(out,open('orbit_counts.json','w'),indent=1); print(out)
