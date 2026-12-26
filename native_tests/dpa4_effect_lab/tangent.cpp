// Diagnostic on a fitted parent and the same parent with zero WBN+attention.
// Output Jacobian columns: all original physical coefficients, edge attention,
// then the local bilinear weights. The optional "active" selector drops the
// frozen radial shifts and all redundant entries with the training mask.
// The optional "parent" selector reports only the unaugmented active model.
#include "dev_src/mtpr.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <random>
#include <numeric>
#include <vector>
#include <stdexcept>
static double scaled(double a,double b){
    if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite tangent");
    return std::abs(a-b)/(1.+std::abs(a)+std::abs(b));
}
int main(int argc,char**argv){
    if(argc!=9 && argc!=10) return 2;
    const std::string subset=argc==10?argv[9]:"all";
    if(subset!="all" && subset!="active" && subset!="parent") return 2;
    MLMTPR a(argv[1]),b(argv[2]);
    const int rank=std::stoi(argv[4]),size=std::stoi(argv[5]),nf=std::stoi(argv[6]);
    if(size<=0||rank<0||rank>=size||nf<=0)return 3;
    std::ifstream data(argv[3]);std::ofstream out(argv[7],std::ios::binary),meta(argv[8]);
    int base=a.CoeffCount(),total=b.CoeffCount(),idx=b.AttentionWeightOffset(),added=total-base;
    if(!data||!out||!meta||added!=b.AttentionLayout().count()||added<=0||
       b.AttentionLayout().mode!="wbnfull"||idx>base||idx<0||a.CutOff()!=b.CutOff())return 4;
    for(int k=0;k<total;k++){
        double expected=k<idx?a.Coeff()[k]:k<idx+added?0.:a.Coeff()[k-added];
        if(expected!=b.Coeff()[k])throw std::runtime_error("not the same nested point");
    }
    std::vector<int> keep;
    if(subset=="all"){
        keep.resize(base);
        std::iota(keep.begin(),keep.end(),0);
    } else {
        a.BuildActiveCoeffIndices(keep,false,"",true);
        std::vector<int> aug;
        b.BuildActiveCoeffIndices(aug,false,"",true);
        std::vector<int> mapped;
        for(int k:aug) if(k<idx || k>=idx+added) mapped.push_back(k<idx?k:k-added);
        if(keep!=mapped || aug.size()!=keep.size()+added || keep.empty())
            throw std::runtime_error("active sets not nested");
    }
    const int old_count=static_cast<int>(keep.size());
    if(subset!="parent") for(int k=base;k<total;k++)keep.push_back(k);
    std::vector<double> compact(keep.size());
    double maxy=0,maxj=0,maxfd=0;
    int count=0,cells=0;
    meta<<std::setprecision(17);
    for(int fid=0;;++fid){
        Configuration c;
        if(!c.Load(data))break;
        if(fid%size!=rank)continue;
        const int n=c.size();
        Neighborhoods nb(c,a.CutOff());
        auto f=c,g=c;a.CalcEFS(f,nb);b.CalcEFS(g,nb);
        maxy=std::max(maxy,scaled(f.energy,g.energy));
        for(int i=0;i<n;i++)for(int r=0;r<3;r++)maxy=std::max(maxy,scaled(f.force(i,r),g.force(i,r)));
        std::vector<int> components(3*n);
        std::iota(components.begin(),components.end(),0);
        std::mt19937 rng(1223+fid);
        std::shuffle(components.begin(),components.end(),rng);
        for(int row=-1;row<std::min(nf,3*n);row++){
            int target=row<0?-1:components[row];
            std::vector<double> ew(n,target<0?1./n:0.);
            std::vector<Vector3> fw(n,Vector3(0.,0.,0.));
            if(target>=0)fw[target/3][target%3]=1.;
            Matrix3 sw(0.,0.,0.,0.,0.,0.,0.,0.,0.);
            Array1D dy(total,0.);
            auto eval=c;
            b.AccumulateEFSCombinationGrad(eval,ew,fw,sw,dy,nb);
            for(double q:dy)if(!std::isfinite(q))throw std::runtime_error("Jacobian NaN");
            if(row<=0) {
                Array1D dx(base,0.);
                eval=c;a.AccumulateEFSCombinationGrad(eval,ew,fw,sw,dx,nb);
                for(int k=0;k<base;k++)
                    maxj=std::max(maxj,scaled(dx[k],dy[k<idx?k:k+added]));
            }
            auto value=[&](const Configuration& z) {return target<0?z.energy/n:z.force(target/3,target%3);};
            if(cells==0&&row<=0){
                std::vector<double> p(b.Coeff(),b.Coeff()+total),v(total);
                std::normal_distribution<double> gaussian(0.,1./std::sqrt(added));
                std::mt19937 random(400+fid+row);
                double dot=0.;
                for(int k=idx;k<idx+added;k++)dot+=dy[k]*(v[k]=gaussian(random));
                auto probe=[&](double h){
                    for(int k=idx;k<idx+added;k++)b.Coeff()[k]=p[k]+h*v[k];
                    auto z=c;b.CalcEFS(z,nb);
                    return value(z);
                };
                double h=1.e-5;
                double u1=probe(h),u2=probe(-h),u3=probe(2*h),u4=probe(-2*h);
                std::copy(p.begin(),p.end(),b.Coeff());
                maxfd=std::max(maxfd,scaled(dot,(8*(u1-u2)-u3+u4)/(12*h)));
            }
            std::rotate(dy.begin()+idx,dy.begin()+idx+added,dy.end());
            for(size_t s=0;s<keep.size();s++)compact[s]=dy[keep[s]];
            out.write(reinterpret_cast<const char*>(compact.data()),compact.size()*sizeof(double));
            meta<<fid<<" "<<target<<" "<<n<<" "<<value(f)<<" "<<value(c)<<"\n";
            count++;
        }
        cells++;
    }
    out.close();meta.close();
    std::cout<<"TANGENT "<<rank<<" "<<cells<<" "<<count<<" "<<old_count<<" "<<(subset=="parent"?0:b.AttentionLayout().node_offset())
        <<" "<<(subset=="parent"?0:b.AttentionLayout().wbn_size)<<" "<<std::setprecision(12)<<maxy<<" "<<maxj<<" "<<maxfd<<std::endl;
    if(!cells||maxy>1e-9||maxj>1e-8||maxfd>2e-6||!out||!meta)return 5;
}
