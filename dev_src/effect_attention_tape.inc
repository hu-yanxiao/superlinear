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
            int prior=0;
            if(layout.envelope) {
                const int a=p.scale(x,layout.envelope);
                // Deliberately use the expanded polynomial in the oracle.
                int y=0;
                if (p.nodes[a].x.value<1.) {
                    int r5=one;
                    for(int k=0;k<5;++k)r5=p.product(r5,a);
                    int t=p.leaf(35.);
                    for(double c : {-120.,140.,-56.})t=p.add(p.leaf(c),p.product(a,t));
                    y=p.add(one,p.product(r5,t));
                }
                const int g=p.add(p.leaf(.025),p.product(y,y,.975));
                const Dual v=p.nodes[g].x;
                const double iv=1./v.value;
                prior=p.leaf({std::log(v.value),v.dot*iv});
                p.link(prior,g,iv,-iv*iv*v.dot);
            }
            if(layout.bias) {
                b[0]=p.activate(p.add(p.scale(x,4.),p.leaf(-1.44)));
                for(int n=1;n<layout.bias;++n)
                    b[n]=p.add(p.product(b[0],b[n-1],2.),p.scale(n==1 ? one : b[n-2],-1.));
            }
            if (layout.angular) {
                // Slow independent oracle. The fast path never constructs triplets.
                const int J=layout.angular;
                std::fill(b.begin()+layout.bias,b.end(),0);
                auto env=[&](int id) {
                    const int t=p.add(one,p.product(id,id,-2.25));
                    return p.product(t,p.product(t,t));
                };
                if (p.nodes[x].x.value<2./3.) for(int t=0;t<nb.count;++t) {
                    if (t==e || nb.dists[t]>=2.*CutOff()/3.) continue;
                    const int y=p.scale(ar[t],1./CutOff());
                    int cs=0;
                    for(int a=0;a<3;++a) accumulate(cs,coords[e][a],coords[t][a],1.);
                    cs=p.product(cs,power(p.product(ar[t],ar[e]),-1.));
                    const int u=p.activate(p.scale(p.add(y,p.leaf(-1./3.)),5.));
                    const int f[3]={one,u,p.add(p.product(u,u,2.),p.leaf(-1.))};
                    const int w=p.product(env(x),env(y),2.);
                    int prev=one,cur=cs;
                    for(int l=1;l<=J;++l) {
                        const int prod=p.product(w,cur);
                        for(int q=0;q<3;++q)
                            accumulate(b[layout.bias+q*J+l-1],f[q],prod,1.);
                        const int next=p.add(p.product(cs,cur,(2.*l+1)/(l+1)),p.scale(prev,-double(l)/(l+1)));
                        prev=cur;cur=next;
                    }
                }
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
                int logit=p.scale(p.activate(p.scale(w,.25)),4.);
                if(layout.envelope)
                    accumulate(logit,prior,p.activate(p.scale(theta[start+layout.head_size-1],.5)),2.);
                int y=exponential(logit);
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

    // Tape oracle uses out-of-place degree vectors and normalizes before
    // the contraction. The same native CG convention fixes basis phases.
    auto couple_center = [&](int i) {
        const int r=layout.rank,base=AttentionWeightOffset()+layout.node_offset();
        const auto& rows=effect_attention::NodeCG::get(L)->blocks;
        std::vector<int> a(r*H),b(O*H);
        for(int h=0;h<L;++h) for(int m=-h;m<=h;++m) for(int o=0;o<O;++o)
            b[o*H+h*h+h+m]=moment[OuterKRank1OuterBasicIndex(o,h,m)];
        for(int j=1;j<L;++j) {
            int norm=p.leaf(.1);
            for (int g=0;g<r;++g) for(int m=-j;m<=j;++m) {
                const int k=g*H+j*j+j+m;
                a[k]=layout.self ? b[k] : p.bind(state[size_t(i)*width+k]);
                accumulate(norm,a[k],a[k],1./(r*(2*j+1)));
            }
            const Dual x=p.nodes[norm].x;
            const double inv=1./std::sqrt(x.value),der=-.5*inv/x.value;
            const int f=p.leaf({inv,der*x.dot});
            p.link(f,norm,der,-1.5*der*x.dot/x.value);
            for(int g=0;g<r;++g) for(int m=-j;m<=j;++m) {
                int& v=a[g*H+j*j+j+m];v=p.product(v,f);
            }
        }
        int idx=base;
        for(const auto& block:rows) for(int o=0;o<O;++o) for(int g=0;g<r;++g) {
            std::vector<int> sums(2*block.D+1);
            for(const auto& t:block.terms)
                accumulate(sums[t.d],a[g*H+block.J*block.J+t.j],b[o*H+block.H*block.H+t.h],t.c);
            const int w=param(idx++);
            for(int m=-block.D;m<=block.D;++m)
                accumulate(moment[OuterKRank1OuterBasicIndex(o,block.D,m)],sums[m+block.D],w,.5/std::sqrt(double(r)));
        }
    };
    auto focus_center = [&](const Neighborhood& nb) {
        const int D=layout.competition,begin=AttentionWeightOffset();
        std::vector<int> feat(L*O),mult(O),score(O);
        const int one=p.leaf(1.);
        for(int e=0;e<nb.count;++e) {
            auto inv_pow=[&](int t,double a) {
                const Dual x=p.nodes[t].x;
                const double r=std::pow(x.value,a),d=a*r/x.value;
                const int f=p.leaf({r,d*x.dot});
                p.link(f,t,d,(a-1.)*d*x.dot/x.value);
                return f;
            };
            const int* raw=values.data()+size_t(e)*L*O;
            for(int l=0;l<L;++l) {
                int rms=p.leaf(.01);
                for(int o=0;o<O;++o) accumulate(rms,raw[l*O+o],raw[l*O+o],1./O);
                const int f=inv_pow(rms,-.5);
                for(int o=0;o<O;++o)feat[l*O+o]=p.product(raw[l*O+o],f);
            }
            if(D) {
                int sum=0;
                for(int o=0;o<O;++o) {
                    int s=0;
                    for(int k=0;k<D;++k)accumulate(s,feat[k],param(begin+o*D+k),.25/std::sqrt(double(D)));
                    const int a=p.scale(p.activate(s),4.);
                    const Dual v=p.nodes[a].x;
                    const double y=std::exp(v.value);
                    score[o]=p.leaf({y,y*v.dot});
                    p.link(score[o],a,y,y*v.dot);
                    sum=p.add(sum,score[o]);
                }
                const int inv=inv_pow(sum,-1.);
                for(int o=0;o<O;++o)mult[o]=p.add(p.leaf(.05),p.product(inv,score[o],.95*O));
            }
            for(int l=0;l<L;++l) for(int o=0;o<O;++o) {
                const int k=l*O+o;
                int v=D ? p.product(raw[k],mult[o]) : raw[k];
                if(layout.stack) {
                    int s=0;
                    for(int q=0;q<L;++q)accumulate(s,feat[q*O+o],param(begin+O*D+k*L+q),1./std::sqrt(double(L)));
                    v=p.product(v,p.add(one,p.activate(s)));
                }
                for(int m=-l;m<=l;++m)
                    accumulate(moment[OuterKRank1OuterBasicIndex(o,l,m)],v,angles_saved[e*H+l*l+l+m],1.);
            }
        }
    };

#include "effect_attention_frame_tape.inc"
    auto transport_center = [&](int i,int e,const Neighborhood& nb,const int* y) {
        if(layout.min_frequency)return spectral_center(i,e,nb,y);
        // Direct products in the independent scalar tape. Order values as
        // [endpoint, J, g, lane] and contract with a new CG column for output.
        const auto* table=effect_attention::Transverse::get(L);
        const int n=(L-1)*G*layout.sides;
        std::vector<int> d(3*H),q(3*n),result(O*H);
        for(const auto& a:table->map)
            d[a.h*3+a.lane]=p.add(d[a.h*3+a.lane],p.scale(y[a.k],a.c));
        for(int side=0;side<layout.sides;++side) {
            const bool source=layout.source && side==0;
            auto* row=state.data()+size_t(source ? nb.inds[e] : i)*width;
            for(int h=1;h<L;++h) {
                int mag=p.leaf(.1);
                std::vector<int> t((2*h+1)*G);
                for(int g=0;g<G;++g)for(int m=0;m<=2*h;++m) {
                    const int s=p.bind(row[g*H+h*h+m]);
                    t[g*(2*h+1)+m]=s;
                    accumulate(mag,s,s,1./(G*(2*h+1)));
                }
                const Dual x=p.nodes[mag].x;
                const double val=(source && h%2 ? -1. : 1.)/(std::sqrt(x.value)*RDM0Angular::PoleValue(h));
                const double a=-.5*val/x.value;
                const int f=p.leaf({val,a*x.dot});
                p.link(f,mag,a,-1.5*a*x.dot/x.value);
                for(int g=0;g<G;++g)for(int m=0;m<=2*h;++m) {
                    const int normalized=p.product(t[g*(2*h+1)+m],f);
                    const int k=(side*(L-1)+h-1)*G+g;
                    for(int c=0;c<3;++c)accumulate(q[k*3+c],d[(h*h+m)*3+c],normalized,1.);
                }
            }
        }
        const double scale=.5/std::sqrt(double(n));
        for(int l=1;l<L;++l)for(int o=0;o<O;++o) {
            const int start=AttentionWeightOffset()+((l-1)*O+o)*n;
            for(int c=0;c<3;++c) {
                int t=0;
                for(int k=0;k<n;++k)accumulate(t,q[k*3+c],param(start+k),scale);
                for(int m=0;m<=2*l;++m)accumulate(result[o*H+l*l+m],t,d[(l*l+m)*3+c],1.);
            }
        }
        return result;
    };

    // The scalar oracle enumerates the channel pairs independently of the
    // fast path's flattened table.
    auto gram_center = [&]() {
        std::vector<int> channel;
        for(int j=0;j<L;++j) {
            std::vector<int> inv(O);
            for(int a=0;a<O;++a) {
                int t=p.leaf(effect_attention::gram_epsilon);
                for(int m=-j;m<=j;++m) {
                    int q=moment[OuterKRank1OuterBasicIndex(a,j,m)];
                    accumulate(t,q,q,1./(2*j+1));
                }
                const Dual x=p.nodes[t].x;
                const double r=1./std::sqrt(x.value), dr=-.5*r/x.value;
                inv[a]=p.leaf({r,dr*x.dot});
                p.link(inv[a],t,dr,-1.5*dr*x.dot/x.value);
                for(int b=layout.gram_diag?a:0;b<=a;++b) {
                    int z=0;
                    for(int m=-j;m<=j;++m) {
                        int u=moment[OuterKRank1OuterBasicIndex(a,j,m)];
                        int v=moment[OuterKRank1OuterBasicIndex(b,j,m)];
                        accumulate(z,u,v,1./(2*j+1));
                    }
                    channel.push_back(p.product(z,p.product(inv[a],inv[b])));
                }
            }
        }
        const int width=layout.gram_width;
        const int start=AttentionWeightOffset()+layout.node_offset();
        for(int j=0;j<L;++j)for(int o=0;o<O;++o) {
            const int h=layout.gram_shared?o:j*O+o;
            int v=0;
            for(int k=0;k<width;++k)accumulate(v,param(start+h*width+k),channel[layout.gram_local?h:k],1./std::sqrt(double(width)));
            int g=p.add(p.leaf(1.),p.activate(v));
            for(int m=-j;m<=j;++m) {
                int& t=moment[OuterKRank1OuterBasicIndex(o,j,m)];
                t=p.product(t,g);
            }
        }
    };
    // Construct the oracle's ordered CG tables once per configuration.
    std::vector<effect_attention::NodeCG::Block> bz_rows;
    if(layout.trilinear)for(int lam=0;lam<=2 && lam<L;++lam)for(int j=0;j<L;++j)
        for(int d=std::abs(lam-j);d<L && d<=lam+j;d+=2) {
            effect_attention::NodeCG::Block row{lam,j,d,{}};
            for(int a=-lam;a<=lam;++a)for(int b=-j;b<=j;++b)for(int m=-d;m<=d;++m) {
                const double cg=GateUpgradeRealCGCoeff(lam,a,j,b,d,m);
                if(cg!=0.)row.terms.push_back({lam+a,j+b,d+m,cg});
            }
            bz_rows.push_back(std::move(row));
        }
    auto wigner_center = [&]() {
        int base=AttentionWeightOffset()+layout.node_offset();
        std::vector<int> u(H*O),npaths(L),gain(O,p.leaf(1.));
        std::vector<int> original(layout.trilinear ? H*O : 0),inc(original.size());
        for(int j=0;j<L;++j) {
            int s=p.leaf(.25);
            for(int a=0;a<O;++a) for(int m=-j;m<=j;++m) {
                const int t=moment[OuterKRank1OuterBasicIndex(a,j,m)];
                u[a*H+j*j+j+m]=t;
                if(layout.trilinear)original[a*H+j*j+j+m]=t;
                accumulate(s,t,t,1./(O*(2*j+1)));
            }
            const Dual x=p.nodes[s].x;
            const double r=1./std::sqrt(x.value),dr=-.5*r/x.value;
            const int f=p.leaf({r,dr*x.dot});
            p.link(f,s,dr,-1.5*dr*x.dot/x.value);
            for(int a=0;a<O;++a)for(int m=0;m<=2*j;++m) {
                int& t=u[a*H+j*j+m];t=p.product(t,f);
            }
        }
        if(layout.safety)for(int o=0;o<O;++o) {
            int t=0;
            for(int a=0;a<O;++a)accumulate(t,u[a*H],param(base+layout.pair_size+o*O+a),1./std::sqrt(double(O)));
            gain[o]=p.add(gain[o],p.activate(t));
        }
        for(int j=0;j<L;++j)for(int h=0;h<=j;++h)for(int d=j-h;d<=j+h&&d<L;d+=2)
            npaths[d]+=layout.diagonal ? O : h==j ? O*(O+1)/2 : O*O;
        if(layout.hidden) {
            // Independent oracle. Explicitly build left and right Wigner
            // coefficients. Ordered channel sums, no folded weight table.
            const int chi=layout.hidden, span=H*chi*O;
            for(int c=0;c<chi;++c) {
                std::vector<int> left(H*H),right(H*H),z(H*H);
                for(int j=0;j<L;++j)for(int m=0;m<=2*j;++m)for(int k=0;k<=2*j;++k) {
                    const int i=(j*j+m)*H+j*j+k;
                    for(int a=0;a<O;++a) {
                        const int q=base+((j*j+k)*chi+c)*O+a;
                        accumulate(left[i],param(q),u[a*H+j*j+m],1.);
                        accumulate(right[i],param(q+span),u[a*H+j*j+m],1.);
                    }
                }
                auto couple=[&](const effect_attention::NodeCG::Block& row) {
                    const int j=row.J,h=row.H,d=row.D;
                    for(const auto& t:row.terms)for(const auto& e:row.terms) {
                        const int a=(j*j+t.j)*H+j*j+e.j;
                        const int b=(h*h+t.h)*H+h*h+e.h;
                        int& dst=z[(d*d+t.d)*H+d*d+e.d];
                        accumulate(dst,left[a],right[b],t.c*e.c);
                        if(j!=h)accumulate(dst,left[b],right[a],t.c*e.c);
                    }
                };
                couple({0,0,0,{{0,0,0,1.}}});
                for(const auto& row:effect_attention::NodeCG::get(L)->blocks)
                    if(row.J>=row.H)couple(row);
                for(int d=0;d<L;++d)for(int m=0;m<=2*d;++m)for(int k=0;k<=2*d;++k)
                    for(int o=0;o<O;++o) {
                        const int q=base+2*span+((d*d+k)*chi+c)*O+o;
                        accumulate(moment[OuterKRank1OuterBasicIndex(o,d,m-d)],
                            z[(d*d+m)*H+d*d+k],param(q),O/std::sqrt(2.*chi*(2*d+1)*npaths[d]));
                    }
            }
            return;
        }
        auto append_product=[&](int a,int b,int j,int h,int d,const std::vector<effect_attention::NodeCG::Term>& terms) {
            std::vector<int> z(2*d+1);
            for(const auto& t:terms)
                accumulate(z[t.d],u[a*H+j*j+t.j],u[b*H+h*h+t.h],t.c);
            for(int o=0;o<O;++o) {
                int w=p.product(gain[o],param(base++));
                for(int m=-d;m<=d;++m) {
                    int& dst=layout.trilinear ? inc[o*H+d*d+d+m]
                                               : moment[OuterKRank1OuterBasicIndex(o,d,m)-(layout.wbn_cross ? 2*d+1 : 0)];
                    accumulate(dst,w,z[m+d],1./std::sqrt(double(npaths[d])));
                }
            }
        };
        for(int a=0;a<O;++a)for(int b=layout.diagonal?a:0;b<=a;++b)
            append_product(a,b,0,0,0,{{0,0,0,1.}});
        for(const auto& row:effect_attention::NodeCG::get(L)->blocks)
            if(row.J>=row.H)for(int a=0;a<O;++a)for(int b=0;b<O;++b) {
                if(layout.diagonal ? a!=b : row.J==row.H && b>a) continue;
                append_product(a,b,row.J,row.H,row.D,row.terms);
            }
        if(base!=AttentionWeightOffset()+layout.node_offset()+layout.pair_size)
            throw std::logic_error("Incorrect bilinear pair count");
        if(layout.trilinear) {
            for(int o=0;o<O;++o)for(int d=0;d<L;++d)for(int m=-d;m<=d;++m) {
                const int k=o*H+d*d+d+m;
                moment[OuterKRank1OuterBasicIndex(o,d,m)]=p.add(original[k],inc[k]);
            }
            // Oracle forms a separate angular product for every ordered (o,c).
            // No channel folding, normalized Z or extra path scaling.
            for(const auto& row:bz_rows) {
                const int lam=row.J,j=row.H,d=row.D;
                for(int o=0;o<O;++o)for(int c=0;c<O;++c) {
                    if(!layout.trilinear_cross && c!=o)continue;
                    int product[13]={};
                    for(const auto& t:row.terms)
                        accumulate(product[t.d],inc[o*H+lam*lam+t.j],original[c*H+j*j+t.h],t.c);
                    const int w=param(base++);
                    for(int m=-d;m<=d;++m)
                        accumulate(moment[OuterKRank1OuterBasicIndex(o,d,m)],w,product[d+m],1.);
                }
            }
            if(base!=AttentionWeightOffset()+layout.node_offset()+layout.wbn_size)
                throw std::logic_error("Incorrect trilinear weight count");
        }
    };

    auto rms_center = [&]() {
        auto isqrt=[&](int id){
            const Dual x=p.nodes[id].x;
            const double r=1./std::sqrt(x.value),s=-.5*r/x.value;
            const int result=p.leaf({r,s*x.dot});
            p.link(result,id,s,-1.5*s*x.dot/x.value);
            return result;
        };
        const int one=p.leaf(1.);
        const int off=AttentionWeightOffset()+layout.count()-layout.rms_size;
        for(int j=0;j<L;++j) for(int o=0;o<O;++o) {
            int q=0;
            for(int m=-j;m<=j;++m){
                const int y=moment[OuterKRank1OuterBasicIndex(o,j,m)];
                accumulate(q,y,y,(j==0 ? 1. : 16.)/(2*j+1));
            }
            const int c=param(off+j*O+o);
            const int dot=p.product(p.product(q,c),isqrt(p.add(one,q)));
            const int gain=isqrt(p.add(p.add(one,dot),p.product(q,p.product(c,c))));
            for(int m=-j;m<=j;++m){
                int& y=moment[OuterKRank1OuterBasicIndex(o,j,m)];
                y=p.product(y,gain);
            }
        }
    };
