"""Empirical Jacobian dimension at identical physical predictions, on the training subset."""
from pathlib import Path
import numpy as np, csv,sys,os,hashlib
root=Path(sys.argv[1])
ds=sys.argv[2]
ranks=int(sys.argv[3])
subset=sys.argv[4] if len(sys.argv)>4 else "all"
dims=[]
for k in range(ranks):
    ln=[s for s in (root/f'{k}.out').read_text().splitlines() if s.startswith('TANGENT ')]
    assert len(ln)==1 and int(ln[0].split()[1])==k
    t=ln[0].split()[2:]
    dims.append(list(map(int,t[:5]))+list(map(float,t[5:])))
dims=np.array(dims)
r,edge,node=map(int,dims[0,2:5]);n=int(dims[:,1].sum())
assert np.all(dims[:,2:5]==[r,edge,node])
assert n=={'inputs':5760,'vo2':5694}[ds]
print('max parent identity, Jacobian discrepancy, finite differences',dims[:,5:].max(axis=0),flush=True)
mat=np.empty((n,r+edge+node))
offset=0;seen=set()
with open('observations.csv','x')as fp:
    w=csv.writer(fp);w.writerow(['frame','component','natoms','prediction','reference'])
    for k in range(ranks):
        count=int(dims[k,1])
        mat[offset:offset+count]=np.fromfile(root/f'{k}.jac',dtype=np.float64).reshape(count,-1)
        z=(root/f'{k}.meta').read_text().splitlines()
        assert len(z)==count
        for line in z:
            a,b,c,x,y=line.split()
            assert (a,b) not in seen and -1<=int(b)<3*int(c)
            seen.add((a,b))
            w.writerow([a,b,c,x,y])
        offset+=count
assert offset==n and np.all(np.isfinite(mat))
print('data',ds,n,r,edge,node,hashlib.sha256(mat).hexdigest(),flush=True)
# Raw rows are physically defined E_i / N_i (eV per atom) or F_{i,a} (eV/A).
# Column normalization removes explicit choice of parameter units. Very small
# columns are excluded identically before comparing each nested matrix.
l2=np.linalg.norm(mat,axis=0)
inactive=l2<1.e-12*max(l2)
mat[:,inactive]=0.
mat[:,~inactive]/=l2[None,~inactive]
print('inactive',np.sum(inactive),flush=True)
cuts=(1.e-3,1.e-4,1.e-6,1.e-8,1.e-10)
results=[]
def spectrum(x):
    v=np.linalg.svd(x,compute_uv=False,full_matrices=False)
    assert np.isfinite(v).all() and np.all(v[:-1]>=v[1:])
    return v
baseline=mat[:,:r]
all_sig={'ref':spectrum(baseline)}
print('ref complete',flush=True)
if subset=='parent':
    for cut in cuts:
        nr=int((all_sig['ref']>cut).sum())
        results.append(dict(dataset=ds,mode='K5',rows=n,base_params=r,added=0,
                             cutoff=cut,base_rank=nr,augmented_rank=nr,gain=0,gain_pct=0.))
augments=[] if subset=='parent' else [('wbn',mat[:,r+edge:]),('full',mat[:,r:r+edge]),('wbnfull',mat[:,r:])]
for name,b in augments:
    aug=np.column_stack((baseline,b))
    all_sig[name]=spectrum(aug)
    for cut in cuts:
        nr=int((all_sig['ref']>cut).sum()); nx=int((all_sig[name]>cut).sum())
        assert 0<=nx-nr<=b.shape[1]
        results.append(dict(dataset=ds,mode=name,rows=n,base_params=r,added=b.shape[1],
                            cutoff=cut,base_rank=nr,augmented_rank=nx,gain=nx-nr,
                            gain_pct=100*(nx-nr)/nr))
    print('effective dimension at 1e-6',results[-3],flush=True)
np.savez_compressed('singular.npz',**all_sig,norms=l2)
with open('local_rank.csv','x')as fp:
    w=csv.DictWriter(fp,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print('READY')
