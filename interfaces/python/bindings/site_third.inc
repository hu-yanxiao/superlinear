// Inside SiteBilinear. B has component-major layout; the original Z and
// graph adjoint use the physical, descending (l,o) rows. No feedback from
// a previously accumulated output is allowed on either leg.
struct ThirdPath {
  int j,h,d;
  std::size_t offset;
  std::vector<Term> terms;
};
std::vector<ThirdPath> third_;
bool third_cross_=false;

void initialize_third(std::size_t& offset,bool cross_channels) {
  third_cross_=cross_channels;
  for(int j=0;j<L && j<=2;++j)for(int h=0;h<L;++h)
    for(int d=std::abs(j-h);d<L && d<=j+h;d+=2){
      ThirdPath p{j,h,d,offset,{}};
      for(int a=-j;a<=j;++a)for(int b=-h;b<=h;++b)for(int m=-d;m<=d;++m){
        if(std::abs(m)!=std::abs(a+b) && std::abs(m)!=std::abs(a-b))continue;
        const double c=j?wbn_detail::GateUpgradeRealCGCoeff(j,a,h,b,d,m):double(b==m);
        if(c!=0.)p.terms.push_back({(j*j+a+j)*O,b+h,m+d,c});
      }
      offset+=std::size_t(O)*(third_cross_ ? O : 1);
      third_.push_back(std::move(p));
    }
}

// In reverse, accumulate both branches before touching the incoming seed.
// The Z derivative bypasses normalization; the B derivative joins the WBN
// seed and flows through the same normalized CG contraction exactly once.
template<bool Back> void apply_third(double* x,Scratch& s) const {
  if(Back)std::fill(s.dz.begin(),s.dz.end(),0.);
  for(const auto& p:third_)for(int o=0;o<O;++o){
    const int nc=third_cross_?O:1, first=third_cross_?0:o, nm=2*p.h+1;
    const double* w=weights.data()+p.offset+o*nc;
    double mix[9]{}, d_mix[9]{};
    for(int k=0;k<nc;++k){
      const auto* z=s.z.data()+physical[p.h*O+first+k];
      for(int b=0;b<nm;++b)mix[b]+=w[k]*z[b];
    }
    auto* out=x+physical[p.d*O+o];
    for(const auto& t:p.terms){
      const int i=t.a+o;
      if(Back){
        const double seed=t.c*out[t.m];
        s.db[i]+=seed*mix[t.b];
        d_mix[t.b]+=seed*s.b[i];
      }else out[t.m]+=t.c*s.b[i]*mix[t.b];
    }
    if(Back)for(int k=0;k<nc;++k){
      auto* dz=s.dz.data()+physical[p.h*O+first+k];
      for(int b=0;b<nm;++b)dz[b]+=w[k]*d_mix[b];
    }
  }
  if(Back){
    for(int q=0;q<N;++q)x[q]+=s.dz[q];
    s.b.swap(s.db);
  }
}
