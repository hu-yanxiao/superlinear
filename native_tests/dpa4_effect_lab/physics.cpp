// Native evaluation on three fixed validation cells. All physical derivatives and all atoms
// are recomputed. Probe one collective displacement and one fully populated deformation.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <stdexcept>
struct Error {
    double abs=0, scaled=0;
    void add(double a,double b) {
        if(!std::isfinite(a+b)) throw std::runtime_error("nonfinite comparison");
        double d=std::abs(a-b);
        abs=std::max(abs,d);
        scaled=std::max(scaled,d/(1+std::abs(a)+std::abs(b)));
    }
};
int main(int argc,char** argv){
    if(argc!=3)return 2;
    MLMTPR ml(argv[1]);
    std::ifstream f(argv[2]);
    std::cout<<std::setprecision(16);
    auto eval=[&](Configuration s){Neighborhoods nb(s,ml.CutOff());ml.CalcEFS(s,nb);return s;};
    Configuration c;
    for(int idx=0;idx<=163;++idx) {
        if(!c.Load(f))return 3;
        if(idx!=0 && idx!=31 && idx!=163)continue;
        const int n=c.size();
        if(n<1)return 4;
        const auto p=eval(c);
        Error cov,net,rep,per,df,dw;
        Configuration q(c);
        for(int a=0;a<3;++a){
            double g=0;for(int i=0;i<n;++i)g+=p.force(i,a);net.add(g,0);
            for(int b=0;b<3;++b)cov.add(p.stresses[a][b],p.stresses[b][a]);
        }
        // Move both the species and the atoms when reversing the atom list.
        for(int i=0;i<n;++i)q.type(i)=c.type(n-1-i);
        // Simultaneous reverse ordering, translation, and a lattice translation on one atom.
        for(int i=0;i<n;++i)for(int a=0;a<3;++a)
            q.pos(i,a)=c.pos(n-1-i,a)+.037*(a+1)+(i==1?c.lattice[1][a]-c.lattice[0][a]:0);
        const auto v=eval(q);
        per.add(p.energy,v.energy);
        for(int i=0;i<n;++i)for(int a=0;a<3;++a)per.add(p.force(i,a),v.force(n-1-i,a));
        for(int a=0;a<3;++a)for(int b=0;b<3;++b)per.add(p.stresses[a][b],v.stresses[a][b]);
        // Rotate into a reflected frame and exchange lattice rows to keep the determinant positive.
        double t=.32,beta=.51;
        Matrix3 R;
        R[0][0]=cos(t)*cos(beta); R[0][1]=-sin(t); R[0][2]=cos(t)*sin(beta);
        R[1][0]=sin(t)*cos(beta); R[1][1]= cos(t); R[1][2]=sin(t)*sin(beta);
        R[2][0]=sin(beta); R[2][1]=0; R[2][2]=-cos(beta);
        q=c;q.Deform(R);
        for(int a=0;a<3;++a)std::swap(q.lattice[0][a],q.lattice[1][a]);
        const auto z=eval(q);
        cov.add(p.energy,z.energy);
        for(int i=0;i<n;++i)for(int a=0;a<3;++a)cov.add((p.force(i)*R)[a],z.force(i,a));
        for(int a=0;a<3;++a) for(int b=0;b<3;++b){
            double v0=0;
            for(int x=0;x<3;++x) for(int y=0;y<3;++y)
                v0+=R[x][a]*R[y][b]*p.stresses[x][y];
            cov.add(v0,z.stresses[a][b]);
        }
        q=c;q.ReplicateUnitCell(2,1,1); const auto y=eval(q);
        rep.add(p.energy,y.energy*.5);
        for(int i=0;i<n*2;++i)for(int a=0;a<3;++a)rep.add(p.force(i/2,a),y.force(i,a));
        for(int a=0;a<3;++a)for(int b=0;b<3;++b)rep.add(p.stresses[a][b],y.stresses[a][b]*.5);
        for(int kind=0;kind<2;++kind){
            auto u=[](int i,int a){return sin(1.73*(i+1)+.94*(a+.3));};
            auto strain=[](int a,int b){return .27*cos(.61*(a+2)*(b+1));};
            double dot=0;
            if(kind==0)for(int i=0;i<n;++i)for(int a=0;a<3;++a)dot-=p.force(i,a)*u(i,a);
            else for(int a=0;a<3;++a)for(int b=0;b<3;++b)dot-=p.stresses[a][b]*strain(a,b);
            auto energy=[&](double h){
                auto a=c;
                if(kind==0)for(int i=0;i<n;++i)for(int j=0;j<3;++j)a.pos(i,j)+=h*u(i,j);
                else for(int j=0;j<3;++j)for(int k=0;k<3;++k){
                    for(int i=0;i<n;++i)a.pos(i,j)+=h*c.pos(i,k)*strain(j,k);
                    for(int i=0;i<3;++i)a.lattice[i][j]+=h*c.lattice[i][k]*strain(j,k);
                }
                return eval(a).energy;
            };
            const double h=1.0e-5;
            auto derivative=(8*(energy(h)-energy(-h))-(energy(2*h)-energy(-2*h)))/(12*h);
            (kind==0?df:dw).add(derivative,dot);
        }
        std::cout<<"EFS_CHECK "<<idx<<" "<<n;
        for(auto item:{net,per,cov,rep,df,dw})std::cout<<" "<<item.abs<<" "<<item.scaled;
        std::cout<<std::endl;
    }
}
