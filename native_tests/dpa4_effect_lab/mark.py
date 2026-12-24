#!/usr/bin/env python3
"""Create a new research potential. Never overwrite the reference file."""
import argparse
import random
from pathlib import Path

def add_attention(src, mode, sigma=0.0, seed=271):
    lines=src.splitlines()
    def field(key):
        values=[s.partition('=')[2].strip() for s in lines if s.partition('=')[0].strip()==key]
        if len(values)!=1:
            raise ValueError('missing or repeated '+key)
        return values[0]
    plain = field('version')=='1.12.0' and mode=='wbn'
    if (field('version')!='1.24.0' and not plain) or field('outer_radial_mode')!='effect-mix-basis':
        raise ValueError('requires Effect mix-basis 1.24.0 or 1.12.0 for wbn')
    if plain and (not 1 <= int(field('sh_l_max')) <= 4 or any(
            s.lstrip().startswith(('directional_gate_', 'sl_attention_')) for s in lines)):
        raise ValueError('invalid plain WBN base')
    if mode not in ('rms','wbnrms','wbngrms','wbnrmsfull','rb','qk','full','wide','power','out','axis','lift','joint','axisfull','liftwide','cg','cgself','cgq','cgatt','focus','allfocus','stack','route','s5','near','s5q','nearq','turn','tilt','twoway','wbn','wbnz','wbnzx','wbng','wbns','wbnfull','diag','norm','gram','gramo','gramfull','twowbn','twowbng','sowbn','sowbng','wbngfull','wm1','wm4','wm1full','wm4full','soi','soj','sopair','m2i'):
        raise ValueError('unknown ablation')
    l,g,o=int(field('sh_l_max'))+1,int(field('two_layer_gate_k_rank')),int(field('outer_k_rank'))
    d=0 if mode in ('rb','axis','lift') else (l*g if mode=='power' else g)
    h=o*l if mode in ('wide','liftwide') else o
    radial=0 if mode in ('qk','out','axis','lift') else 6
    if mode in ('axis','axisfull'):radial+=3*(l-1)
    if mode in ('lift','joint','liftwide'):radial+=3*min(6,2*(l-1))
    q=0 if mode=='out' else d
    receiver=0 if mode=='qk' else d
    n=h*(radial+q*(q+1)+receiver)
    if mode in ('cg','cgself','cgq','cgatt'):
        if not 2<=l<=7:raise ValueError("Node CG requires degree 1 to 6")
        paths=sum(len(range(abs(j-b),min(j+b+1,l),2)) for j in range(1,l) for b in range(l))
        n=o*paths*(o if mode=='cgself' else g)
        if mode=='cgq':n+=o*(g+1)*g
        if mode=='cgatt':n+=o*(6+g*(g+2))
    if mode in ('focus','allfocus','stack','route'):
        if mode!='stack' and o<2:raise ValueError("Focus competition requires multiple channels")
        n=0 if mode=='stack' else o*o*(1 if mode=='focus' else l)
        if mode in ('stack','route'):n+=o*l*l
    if mode in ('s5','near','s5q','nearq'):n=o*(1+(g*(g+1) if mode.endswith('q') else 0))
    if mode in ('turn','tilt','twoway'):
        if not 2<=l<=7:raise ValueError("Transverse transport requires degree 1 to 6")
        n=(l-1)**2*g*o*(2 if mode=='twoway' else 1)
    if mode in ('wbnrms','wbngrms','wbnrmsfull','wbn','wbnz','wbnzx','wbng','wbns','wbnfull','wbngfull','twowbn','twowbng','sowbn','sowbng'):
        if not 2<=l<=7:raise ValueError("Local bilinear requires degree 1 to 6")
        pairs=sum((o if mode=='wbns' else o*(o+1)//2 if a==b else o*o)
                   for a in range(l)for b in range(a+1)for d in range(a-b,min(l,a+b+1),2))
        n=o*pairs+(o*o if mode in ('wbngrms','wbng','wbngfull','twowbng','sowbng') else 0)
        if mode in ('wbnz','wbnzx'):
            paths=sum(len(range(abs(a-b),min(l,a+b+1),2)) for a in range(min(3,l)) for b in range(l))
            n+=paths*o*(o if mode=='wbnzx' else 1)
        if mode.endswith('full'):n+=o*(6+g*(2+g))
        if mode in ('twowbn','twowbng'):n+=2*(l-1)**2*g*o
        if mode in ('sowbn','sowbng'):
            if l>5:raise ValueError("Bond SO(2) supports degree 1 to 4")
            n+=2*g*o*sum((l-m)**2 for m in range(1,l))
    if mode in ('diag','norm','gram','gramo','gramfull'):
        width=1 if mode=='norm' else l*o if mode=='diag' else l*o*(o+1)//2
        n=width*(o if mode in ('gramo','gramfull') else l*o)
        if mode=='gramfull':n+=o*(6+g*(g+2))
    if mode in ('soi','soj','sopair','m2i'):
        first=2 if mode=='m2i' else 1
        if not first<l<=5:raise ValueError("Bond SO(2) requires appropriate degree up to 4")
        n=o*g*(1+(mode=='sopair'))*sum((l-m)**2 for m in range(first,l))
    if mode=='rms':n=l*o
    if mode in ('wbnrms','wbngrms','wbnrmsfull'):n+=l*o
    span=0
    if mode.startswith('wm'):
        if not 2<=l<=7:raise ValueError("Wigner block requires degree 1 to 6")
        span=l*l*o*int(mode[2])
        n=(n if mode.endswith('full') else 0)+3*span
    anchor='two_layer_gate_radial_mixing_coeffs' if plain else 'directional_gate_weights'
    where=next(i for i,s in enumerate(lines) if s.partition('=')[0].strip()==anchor)
    rng=random.Random(seed)
    w=', '.join(format(rng.gauss(0,sigma),'.17g') if sigma else '0' for _ in range(n))
    if span:
        # Initialize both hidden maps while keeping a zero output branch.
        init=random.Random(seed+17)
        weights=[0.0]*n
        for k in range(n-3*span,n-span):weights[k]=init.gauss(0,o**-.5)
        rng=random.Random(seed)
        w=', '.join(format(v+(rng.gauss(0,sigma) if sigma else 0.),'.17g') for v in weights)
    lines.insert(where+1,'sl_attention_weights = {'+w+'}')
    lines[1]='version = D4A1.wbn_plain' if plain else 'version = D4A1.'+mode
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('input','output','mode'):p.add_argument(k)
    p.add_argument('--sigma',type=float,default=0.)
    args=p.parse_args()
    result=add_attention(Path(args.input).read_text(),args.mode,args.sigma)
    with open(args.output,'x') as out:out.write(result)
