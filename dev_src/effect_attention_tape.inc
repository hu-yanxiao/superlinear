    // Independent scalar reference for descriptors, linear components,
    // E/F/W and their parameter derivatives. This deliberately does not
    // share the hand-derived softmax pullback in Flow.
    const auto layout=AttentionLayout();
    const bool attend=layout.heads && !request.penalty;
    std::vector<int> ar,values,angles_saved;
    auto attend_center = [&](int i,const Neighborhood& nb) {
        const int D=layout.features,heads=layout.heads;
        const double invD=D ? 1./std::sqrt(double(D)) : 0.;
        const int one=p.leaf(1.);
        auto power=[&](int id,double b) {
            const Dual x=p.nodes[id].x;
            const double v=std::pow(x.value,b),a=b*v/x.value;
            int node=p.leaf({v,a*x.dot});
            p.link(node,id,a,a*(b-1.)*x.dot/x.value);
            return node;
        };
        auto exponential=[&](int id) {
            const Dual x=p.nodes[id].x;
            const double v=std::exp(x.value);
            int node=p.leaf({v,v*x.dot});
            p.link(node,id,v,v*x.dot);
            return node;
        };
        auto lift=[&](int a) {
            std::vector<int> nodes(D);
            if (!D) return nodes;
            int norm=p.leaf(.01);
            for(int u=0;u<D;++u) {
                const int g=u%G,l=u/G;
                State* row=state.data()+size_t(a)*width+g*H+l*l;
                if (!l) nodes[u]=p.bind(*row);
                else {
                    int q=p.leaf(.01);
                    for(int m=0;m<=2*l;++m) {
                        int t=p.bind(row[m]);
                        accumulate(q,t,t,1./(2*l+1));
                    }
                    nodes[u]=p.add(power(q,.5),p.leaf(-.1));
                }
                accumulate(norm,nodes[u],nodes[u],1./D);
            }
            int f=power(norm,-.5);
            for(int& t:nodes) t=p.product(t,f);
            return nodes;
        };
        const auto a=lift(i);
        std::vector<int> theta(layout.count()),out(heads),den(heads,one),b(layout.radial);
        for(int k=0;k<int(theta.size());++k) theta[k]=param(AttentionWeightOffset()+k);
        int norm=one;
        std::vector<int> v(size_t(nb.count)*heads);
        for(int e=0;e<nb.count;++e) {
            const auto j=layout.query ? lift(nb.inds[e]) : std::vector<int>();
            const int x=p.scale(ar[e],1./CutOff());
            int f=p.nodes[x].x.value<1. ? p.add(one,p.scale(x,-1.)) : 0;
            f=p.product(f,f);
            norm=p.add(norm,f);
            if(layout.radial) {
                b[0]=p.activate(p.add(p.scale(x,4.),p.leaf(-1.44)));
                for(int n=1;n<layout.radial;++n)
                    b[n]=p.add(p.product(b[0],b[n-1],2.),p.scale(n==1 ? one : b[n-2],-1.));
            }
            for(int h=0;h<heads;++h) {
                const int start=h*layout.head_size;
                int w=0;
                for(int n=0;n<layout.radial;++n) accumulate(w,b[n],theta[start+n],1.);
                for(int g=0;g<layout.query;++g) {
                    int q=theta[start+layout.radial+g];
                    for(int t=0;t<D;++t) accumulate(q,a[t],theta[start+layout.radial+D+t*D+g],invD);
                    accumulate(w,q,j[g],invD);
                }
                int y=exponential(p.scale(p.activate(p.scale(w,.25)),4.));
                v[e*heads+h]=y;
                accumulate(den[h],f,y,1.);
            }
        }
        for(int h=0;h<heads;++h) {
            int gate_sum=0;
            for(int j=0;j<layout.receiver;++j)
                accumulate(gate_sum,a[j],theta[h*layout.head_size+layout.output()+j],invD);
            out[h]=p.product(p.add(one,p.activate(gate_sum)),p.product(norm,power(den[h],-1.)));
        }
        for(int e=0;e<nb.count;++e) for(int l=0;l<L;++l) for(int o=0;o<O;++o) {
            const int h=layout.head(l,o);
            int t=p.product(p.product(v[e*heads+h],out[h]),values[(e*L+l)*O+o]);
            for(int m=-l;m<=l;++m)
                accumulate(moment[OuterKRank1OuterBasicIndex(o,l,m)],t,angles_saved[e*H+l*l+l+m],1.);
        }
    };
