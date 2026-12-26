"""Test actual real CG tables against direct SO(3) cubic integrals.
The integral is symmetrized under inversion, to retain natural parity.
Pass the C++ source directory as argv[1]. Only NumPy and C++11 are needed.
"""
import subprocess as sp
import sys, tempfile, os
import numpy as np
from pathlib import Path

def cgtables(source,L):
    raw=(source/'dev_src/mtpr.cpp').read_text()
    code=r'''
#include <complex>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#define ERROR(x) throw std::runtime_error(x)
'''
    code+=raw[raw.index('double GateUpgradeFact('):raw.index('std::string GateUpgradeTensorKey(')]
    code+=r'''
int main(int argc, char** argv) {
  const int L=std::stoi(argv[1]);
  std::cout<<std::setprecision(17);
  for(int j=0;j<=L;++j)for(int b=0;b<=j;++b)
    for(int d=j-b;d<=j+b && d<=L;d+=2)
      for(int m=-j;m<=j;++m)for(int n=-b;n<=b;++n)for(int u=-d;u<=d;++u) {
         const double v=GateUpgradeRealCGCoeff(j,m,b,n,d,u);
         if(v!=0.)std::cout<<j<<" "<<b<<" "<<d<<" "<<m+j<<" "<<n+b<<" "<<u+d<<" "<<v<<"\n";
      }
}
'''
    blocks={}
    with tempfile.TemporaryDirectory() as root:
        f=Path(root)/'t.cpp'; f.write_text(code); exe=f.with_suffix('')
        sp.run([os.environ.get('CXX','c++'),'-std=c++11','-O2',str(f),'-o',str(exe)],check=True)
        for line in sp.check_output([exe,str(L)],text=True).splitlines():
            t=line.split();j,h,d,a,b,c=map(int,t[:6])
            key=(j,h,d)
            if key not in blocks:blocks[key]=np.zeros((2*j+1,2*h+1,2*d+1))
            blocks[key][a,b,c]=float(t[6])
    return blocks

def group(L):
    # Smooth Haar measure, Legendre in cos(beta), periodic in the two azimuths.
    n=3*L+2
    x,w=np.polynomial.legendre.leggauss((3*L+3)//2+1)
    alpha=2*np.pi*np.arange(n)/n
    matrices=[]
    for l in range(L+1):
        m=np.arange(-l,l+1)
        jp=np.diag(np.sqrt((l-m[:-1])*(l+m[:-1]+1)),-1)
        vals,V=np.linalg.eigh((jp-jp.T)/(2j))
        y=(V*np.exp(-1j*np.arccos(x)[:,None,None]*vals[None,None,:]))@V.conj().T
        z=np.exp(-1j*alpha[:,None]*m[None,:])
        rot=z[:,None,None,:,None]*y[None,:,None,:,:]*z[None,None,:,None,:]
        u=np.zeros((2*l+1,2*l+1),complex);u[l,l]=1
        for r in range(1,l+1):
            u[l+r,l+r]=(-1)**r/np.sqrt(2);u[l+r,l-r]=1/np.sqrt(2)
            u[l-r,l+r]=-1j*(-1)**r/np.sqrt(2);u[l-r,l-r]=1j/np.sqrt(2)
        y=(u@rot.reshape(-1,2*l+1,2*l+1)@u.conj().T)
        assert np.max(abs(y.imag))<2e-13
        matrices.append(y.real.copy())
    weight=np.broadcast_to(w[None,:,None],(n,len(w),n)).reshape(-1)/(2*n*n)
    return matrices,weight

def main():
    rng=np.random.default_rng(20261223)
    L=6
    cg=cgtables(Path(sys.argv[1]),L)
    reps,w=group(L)
    maximum=0
    for (j,h,d),block in sorted(cg.items()):
        # Every distinct degree block, random dense frame pairs.
        for _ in range(3):
            A=rng.normal(size=(2*j+1,2*j+1));B=rng.normal(size=(2*h+1,2*h+1))
            fa=np.einsum('pmk,mk->p',reps[j],A)
            fb=np.einsum('pmk,mk->p',reps[h],B)
            z=(2*d+1)*np.einsum('pmk,p->mk',reps[d],w*fa*fb)
            fast=np.einsum('kia,ljb,kl,ij->ab',block,block,A,B,optimize=True)
            maximum=max(maximum,float(np.max(abs(z-fast))))
    print('WIGNER_QUADRATURE',L,len(cg),3*len(cg),len(w),maximum)
    assert maximum<3e-11
if __name__=='__main__':main()
