    // Differentiate the actual frame recurrence here. In contrast to the
    // optimized torque pullback, this also differentiates a common roll.
    // Its contributions cancel between equal-frequency real components.
    auto spectral_center=[&](int i,int e,const Neighborhood& nb,const int* y) {
        const int first=layout.min_frequency, sides=layout.sides;
        auto rsqrt_node=[&](int t) {
            Dual v=p.nodes[t].x;
            double f=1./std::sqrt(v.value),d=-.5*f/v.value;
            int a=p.leaf({f,d*v.dot}); p.link(a,t,d,-1.5*d*v.dot/v.value);return a;
        };
        int n[3],ex[3]={},ey[3]={};
        const int order[]={3,1,2};
        for(int a=0;a<3;++a)n[a]=p.scale(y[order[a]],1./RDM0Angular::PoleValue(1));
        const int pick=std::abs(p.nodes[n[0]].x.value)>=std::abs(p.nodes[n[1]].x.value)?0:1;
        const int r=rsqrt_node(p.add(p.product(n[pick],n[pick]),p.product(n[2],n[2])));
        ex[pick]=p.product(n[2],r);ex[2]=p.product(n[pick],r,-1.);
        for(int a=0;a<3;++a) {
            const int u=(a+1)%3,v=(a+2)%3;
            ey[a]=p.add(p.product(n[u],ex[v]),p.product(n[v],ex[u],-1.));
        }
        int matrix[25][9]={};
        for(int j=first;j<L;++j){
            const int k=j*j+j;
            const auto& tab=sus2_azimuth::table(j);
            for(int t=0;t<=2*j;++t)matrix[k][t]=p.scale(y[j*j+t],1./RDM0Angular::PoleValue(j));
            double prev=0.;
            for(int m=1;m<=j;++m) {
                const double norm=.5*std::sqrt(double((j+m)*(j-m+1))*(m==1 ? 2. : 1.))/j;
                for(int t=0;t<=2*j;++t) {
                    if(m>1)matrix[k+m][t]=p.scale(matrix[k+m-2][t],prev/norm);
                    if(m>2)matrix[k-m][t]=p.scale(matrix[k-m+2][t],prev/norm);
                }
                for(int t=0;t<tab.count;++t) {
                    const auto& w=tab.terms[t];
                    accumulate(matrix[k+m][w.from],ey[w.axis],matrix[k+m-1][w.to],w.weight/norm);
                    if(m==1)accumulate(matrix[k-m][w.from],ex[w.axis],matrix[k-m+1][w.to],-w.weight/norm);
                    else accumulate(matrix[k-m][w.from],ey[w.axis],matrix[k-m+1][w.to],w.weight/norm);
                }
                prev=norm;
            }
        }
        std::vector<int> z(sides*G*H),result(H*O);
        for(int side=0;side<sides;++side) {
            const bool source=layout.source&&!side;
            auto* row=state.data()+size_t(source?nb.inds[e]:i)*width;
            for(int h=first;h<L;++h) {
                int mag=p.leaf(.1);
                std::vector<int> t((2*h+1)*G);
                for(int g=0;g<G;++g)for(int a=0;a<=2*h;++a) {
                    const int v=p.bind(row[g*H+h*h+a]);
                    t[g*(2*h+1)+a]=v;
                    accumulate(mag,v,v,1./(G*(2*h+1)));
                }
                const int scale=rsqrt_node(mag);
                for(int g=0;g<G;++g)for(int m=-h;m<=h;++m)if(std::abs(m)>=first) {
                    const int k=h*h+h+m;
                    int u=0;
                    for(int a=0;a<=2*h;++a)accumulate(u,t[g*(2*h+1)+a],matrix[k][a],1.);
                    z[(side*G+g)*H+k]=p.product(scale,u,source && h%2 ? -1. : 1.);
                }
            }
        }
        int coeff=AttentionWeightOffset();
        for(int m=first;m<L;++m)for(int l=m;l<L;++l)for(int o=0;o<O;++o) {
            const double scale=.5*RDM0Angular::PoleValue(l)/std::sqrt(double((L-m)*G*sides));
            int plus=0,minus=0;
            for(int b=0;b<sides;++b)for(int h=m;h<L;++h)for(int g=0;g<G;++g){
                const int k=(b*G+g)*H+h*h+h;
                const int w=param(coeff++);
                accumulate(plus,z[k+m],w,scale);accumulate(minus,z[k-m],w,scale);
            }
            for(int a=0;a<=2*l;++a){
                int& s=result[o*H+l*l+a];
                accumulate(s,plus,matrix[l*l+l+m][a],1.);
                accumulate(s,minus,matrix[l*l+l-m][a],1.);
            }
        }
        if(coeff!=AttentionWeightOffset()+layout.turn_size)throw std::logic_error("SO(2) channel count");
        return result;
    };
