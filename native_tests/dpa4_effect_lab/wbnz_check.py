"""Isolate the native WBN operators, compare fast / tape / PT on synthetic data.

Usage: python -B wbnz_check.py --pt /path/to/SUS2-SH-PyTorch
Only the local kernels are compiled. No model files or neighborhoods are used.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT/'dev_src'


def section(name, start, stop):
    text = (SRC/name).read_text()
    first = text.index(start)
    return text[first:text.index(stop, first)]


def source():
    # Pull in the actual arithmetic from the standalone source sections.
    tape = 'mtpr_directional.inc'
    return r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>
#include "effect_attention.h"
#define ERROR(s) throw std::runtime_error(s)
using namespace std;
using Array1D=std::vector<double>;
""" + section('mtpr.cpp', 'double GateUpgradeFact(', 'std::string GateUpgradeTensorKey') + """
namespace directional_gate {
""" + section(tape, 'struct Dual {', '} // namespace directional_gate') + """
}
""" + section('effect_attention_flow.inc', 'namespace directional_gate {', '#include "effect_attention_axis.inc"') + """
#include "effect_attention_cg.inc"
#include "effect_attention_wbn.inc"
}
namespace directional_gate {
""" + section(tape, 'struct State {', '// A tape only lives') + section(
        tape,'struct Link {','// The common axis') + r"""
}
using namespace directional_gate;

int main(){
    int L,O,count;
    string mode;
    cout<<setprecision(17);
    while(cin>>mode>>L>>O>>count){
        const int H=L*L,N=H*O;
        const effect_attention::Layout layout(mode,L,2,O);
        if(layout.count()!=count || !layout.wbn)return 2;
        auto read=[](int n){
            vector<double> a(n);
            for(double& v:a)if(!(cin>>v))throw runtime_error("missing input");
            return a;
        };
        auto emit=[](double v){cout<<v<<' ';};
        const auto w=read(count),x=read(N),tangent=read(N),a=read(N),da=read(N);
        vector<int> output(L*O),slot;
        // Nontrivial reversed storage catches assumptions about contiguous channels.
        for(int j=0;j<L;++j)for(int o=0;o<O;++o){
            int pos=(H-(j+1)*(j+1))*O+(O-1-o)*(2*j+1);
            output[j*O+o]=pos;
            for(int m=0;m<=2*j;++m)slot.push_back(pos+m);
        }
        effect_attention::Bilinear<double> real(layout,L,output,w.data());
        effect_attention::Bilinear<Dual> mixed(layout,L,output,w.data());
        vector<double> y(N),dx(N),g(count),dg(count),oracle(count);
        vector<Dual> yd(N),dxd(N);
        for(int i=0;i<N;++i){
            y[slot[i]]=x[i]; dx[slot[i]]=a[i];
            yd[slot[i]]=Dual(x[i],tangent[i]);dxd[slot[i]]=Dual(a[i],da[i]);
        }
        real.forward(y.data()); real.reverse(dx.data(),g.data()); real.finish(g.data());
        mixed.forward(yd.data()); mixed.reverse(dxd.data(),dg.data()); mixed.finish(dg.data());
        Program p;p.reset(true);
        vector<int> moment(N),inputs(N);
        auto param=[&](int k){int id=p.leaf(w.at(k));p.parameters.emplace_back(id,k);return id;};
        auto accumulate=[&](int& out,int a,int b,double c){out=p.add(out,p.product(a,b,c));};
        auto OuterKRank1OuterBasicIndex=[&](int o,int j,int m){return output[j*O+o]+j+m;};
        auto AttentionWeightOffset=[](){return 0;};
        for(int i=0;i<N;++i)inputs[i]=moment[slot[i]]=p.leaf({x[i],tangent[i]});
""" + section('effect_attention_tape.inc', '    // Construct the oracle', '    auto rms_center') + r"""
        wigner_center();
        for(int i=0;i<N;++i)p.seed(moment[slot[i]],Dual(da[i],a[i]));
        p.pullback<true>(oracle.data());
        for(int k:slot)emit(y[k]);
        for(int k:slot)emit(dx[k]);
        for(double value:g)emit(value);
        for(int k:slot)emit(yd[k].value);
        for(int k:slot)emit(yd[k].dot);
        for(int k:slot)emit(dxd[k].value);
        for(int k:slot)emit(dxd[k].dot);
        for(double value:dg)emit(value);
        for(int k:slot)emit(p.nodes[moment[k]].x.value);
        for(int k:slot)emit(p.nodes[moment[k]].x.dot);
        for(int k:inputs)emit(p.nodes[k].adj.dot);
        for(int k:inputs)emit(p.nodes[k].adj.value);
        for(double value:oracle)emit(value);
        cout<<endl;
    }
}
"""


def run(exe, api):
    rng = torch.Generator().manual_seed(27193)
    rand = lambda n: torch.randn(n, generator=rng, dtype=torch.float64)
    errors = {}
    total = 0
    for lmax, o in [(1, 1), (2, 3), (3, 4), (3, 8), (4, 2), (5, 1), (6, 2)]:
        for mode in ("wbn", "wbnz", "wbnzx"):
            model = torch.nn.Module()
            model.lmax, model.site_outer_channels, model.site_mode = lmax, o, mode
            model.register_buffer('angular_pole_factors', torch.ones(lmax+1, dtype=torch.float64))
            api.prepare(model)
            n = o*(lmax+1)**2
            sizes = tuple(o*(2*j+1) for j in range(lmax+1))

            def evaluate(x, w):
                y = api.update(model, x.view(1,n).split(sizes, dim=1), w)
                return torch.cat(y, dim=1).reshape(n)

            for zeros in ([False, True] if mode != 'wbn' else [False]):
                weights = .1*rand(api.weight_count(lmax, o, mode))
                if zeros:
                    weights[api.weight_count(lmax, o):] = 0.
                w = weights.requires_grad_()
                x, t, seed, dseed = rand(n).requires_grad_(), rand(n), rand(n), rand(n)
                y = evaluate(x, w)
                if zeros:
                    base = torch.nn.Module()
                    base.lmax, base.site_outer_channels, base.site_mode = lmax, o, 'wbn'
                    base.register_buffer('angular_pole_factors', model.angular_pole_factors)
                    api.prepare(base)
                    plain = api.update(base, x.view(1,n).split(sizes, 1), w[:api.weight_count(lmax,o)])
                    torch.testing.assert_close(y, torch.cat(plain,1).flatten(), atol=0, rtol=0)
                dx, g = torch.autograd.grad(y @ seed, (x,w), create_graph=True)
                hx, dg = torch.autograd.grad(dx @ t + y @ dseed, (x,w))
                _, dy = torch.autograd.functional.jvp(lambda z:evaluate(z,w), x,t)
                fields = [("y",y),("dx",dx),("g",g),("dual_y",y),("dual_dy",dy),
                          ("dual_dx",dx),("dual_hx",hx),("dual_dg",dg),("tape_y",y),
                          ("tape_dy",dy),("tape_dx",dx),("tape_hx",hx),("tape_dg",dg)]
                data = torch.cat([w,x,t,seed,dseed]).detach().tolist()
                text = f"{mode} {lmax+1} {o} {len(w)} " + " ".join(map(repr,data)) + "\n"
                out = subprocess.check_output([exe], input=text.encode()).split()
                result = torch.tensor([float(s) for s in out], dtype=torch.double)
                assert result.numel() == sum(v.numel() for _,v in fields)
                offset = 0
                for name, expected in fields:
                    got = result[offset:offset+expected.numel()]
                    torch.testing.assert_close(got, expected, atol=2.e-12, rtol=3.e-12,
                                               msg=lambda m: f"{mode} L{lmax} O{o} {name}: {m}")
                    errors[name] = max(errors.get(name,0.), (got-expected).detach().abs().max().item())
                    offset += len(got)
                total += 1
    print('Synthetic cases',total,'max absolute differences',errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt', type=Path, default=ROOT.parent/'pt')
    args = parser.parse_args()
    sys.path.insert(0, str(args.pt.resolve()))
    from sus2shpt.model import site_wbn
    with TemporaryDirectory(dir=ROOT) as tmp:
        exe = Path(tmp)/'wbnz'
        cmd = [os.getenv('CXX','c++'),'-std=c++11','-O1','-I',str(SRC),'-x','c++','-o',str(exe),'-']
        subprocess.run(cmd, input=source().encode(), check=True, env=dict(os.environ,TMPDIR=tmp))
        run(exe, site_wbn)
