// Host-only lowering. Independent (J,H,lambda,g,g') columns use the
// trainer's exact CoupledBlock. Legacy columns are the same bilinears
// with different weights. Do this once per model, never per MD step.
#ifndef LMP_SUS2_SL_CUDA_COLUMNS_H
#define LMP_SUS2_SL_CUDA_COLUMNS_H
#include "sus2_sl_cuda.h"
#include "sus2_sl_model.h"
namespace LAMMPS_NS { namespace SUS2SL {
struct CudaColumns {
  std::vector<CudaPairColumn> cols;
  std::vector<CudaEndpointRow> endpoints;
  std::vector<CudaEndpointTerm> pull;
  std::vector<double> weights;
  std::vector<CudaGenerator> rotations;
  std::vector<double> amplitude;

  // Transpose the pair incidence once. The even and odd transverse
  // phases differ between the two endpoints. The axial sender already
  // contains its parity and uses the ordered, self-corrected projection.
  void transpose_pairs(CudaMixPlan& x,int G) {
    const int H=(x.j+1)*(x.j+1)-1;
    std::vector<std::vector<CudaEndpointTerm>> parts(G*H);
    endpoints.resize(G*H);
    for(int r=0;r<G*H;++r)endpoints[r]={25*(r/H)+1+r%H,0,0,-1};
    for(int f=0;f<x.columns;++f) {
      const auto& c=cols[f];
      const int a=c.a*H+c.j*(c.j+1)-1,b=c.b*H+c.h*(c.h+1)-1;
      if(!c.j) {
        endpoints[b].direct=f;
        continue;
      }
      const int parity=c.m && (c.h-c.j)%2 ? -1 : 1;
      for(int m=-c.m;m<=c.m;m+=c.m ? 2*c.m : 1) {
        const int left=c.m ? endpoints[a+m].dest : -1-((c.j-1)*G+c.a);
        const int right=c.m ? endpoints[b+m].dest : -1-((c.h-1)*G+c.b);
        // Integer numerators share the factor 1/2. Fold the diagonal.
        if(a==b)parts[a+m].push_back({f,right,2,2});
        else {
          parts[a+m].push_back({f,right,1,parity});
          parts[b+m].push_back({f,left,parity,1});
        }
      }
    }
    for(int r=0;r<G*H;++r) {
      endpoints[r].first=int(pull.size());
      pull.insert(pull.end(),parts[r].begin(),parts[r].end());
      endpoints[r].end=int(pull.size());
    }
    x.endpoints=endpoints.data();
    x.pull=pull.data();
    x.pull_count=int(pull.size());
  }

  // A warp handles neighboring outputs of the same basis. Move the
  // projection row to the contiguous dimension only on this path.
  static void pack(std::vector<double>& w,int rows,int inner) {
    const auto stride=std::size_t(rows)*inner;
    if(!stride || w.size()%stride)throw std::invalid_argument("incomplete mix-basis matrix");
    std::vector<double> v(w.size());
    for(std::size_t i=0;i<w.size();i+=stride)
      for(int r=0;r<rows;++r)for(int k=0;k<inner;++k)
        v[i+std::size_t(k)*rows+r]=w[i+std::size_t(r)*inner+k];
    w.swap(v);
  }

  // Fuse an old rank contraction with its scalar radial coefficients.
  // It is legal only when the product graph never consumes a raw basic.
  static void fuse(std::vector<double>& dst,const std::vector<double>& radial,
                   const std::vector<double>& weight,int L,int A,int K,int R) {
    const auto count=std::size_t(L)*A*K;
    if(weight.size()!=count || radial.size()!=std::size_t(L)*K*R)
      throw std::invalid_argument("incomplete legacy radial rank contraction");
    dst.resize(count*R);
    for(int l=0;l<L;++l) for(int a=0;a<A;++a) for(int k=0;k<K;++k) {
      const auto row=(std::size_t(l)*A+a)*K+k;
      for(int n=0;n<R;++n) dst[row*R+n]=weight[row]*radial[(k*L+l)*R+n];
    }
  }

  void prepare(const Model& m, CudaModelDesc& desc) {
    auto& x=desc.mix;
    const int G=desc.gate_rank,O=desc.outer_rank,L=m.lmax+1;
    x.diagonal=m.text("outer_radial_mode")=="adaptive-coefficients";
    x.adaptive=x.diagonal || m.text("outer_radial_mode")=="adaptive-mix-basis";
    x.tanh_activation=x.adaptive && m.text("adaptive_radial_activation")=="tanh";
    x.source_species=m.text("adaptive_radial_amplitude_mode")=="species";
    x.shared_n=m.text("adaptive_radial_projection")=="shared-n";
    x.shared_o=m.text("adaptive_radial_projection")=="shared-o";
    x.lanes=x.shared_n ? m.integer("adaptive_radial_shared_n_rank",1) : m.radial_size;
    x.outputs=x.adaptive ? L*(x.shared_o ? 1 : O)*x.lanes : m.radial_funcs;
    if (!desc.gated) x.outputs=0;
    x.j=m.integer("directional_gate_l_max");
    x.comm=x.outputs+G*((x.j+1)*(x.j+1)-1);
    x.rc_angular=m.angular_max_dist;
    x.extended=desc.mix_basis && (x.adaptive || x.j || desc.rb_type==2 ||
        m.angular_max_dist!=m.max_dist || m.lmax!=3 || desc.scaling_mode!=2 ||
        G!=3 || O!=3 || m.kmax>16 || (m.radial_size!=8 && m.radial_size!=10));
    if (x.adaptive) {
      amplitude=m.numbers("adaptive_radial_amplitudes");
      pack(amplitude,L*O,(x.diagonal?1:m.kmax)*m.radial_size*(x.shared_n?x.lanes:1));
      x.amp=amplitude.data();
      x.amp_count=amplitude.size();
    }
    if (!x.j) return;
    const int J=x.j;
    const auto w=m.numbers("directional_gate_weights");
    const int P=x.outputs,F=int(w.size()/P);
    const auto add=[&](int j,int a,int h,int b,int mm,int first,int stride=0,
                       const double* coeff=nullptr,int terms=1) {
      // m=0 has had the ordered radial self terms removed. The phase
      // (-1)^j is already in the sender, so only m>0 needs a phase.
      cols.push_back({j,a,h,b,mm});
      for(int p=0;p<P;++p) {
        double v=0.;
        for(int t=0;t<terms;++t)
          v+=(coeff ? coeff[t] : 1.)*w.at(std::size_t(p)*F+first+t*stride);
        weights.push_back(v);
      }
    };
    if (m.directional_channels_cross()) {
      const directional_gate::CrossPlan plan(m.directional_limits().text(),G);
      for (int u=0;u<plan.one;++u) add(0,0,1+u/G,u%G,0,u);
      plan.visit([&](const directional_gate::CrossPlan::Pair& pair,int a,int b,int idx) {
        for (int mm=0;mm<=pair.j;++mm)
          add(pair.j,a,pair.h,b,mm,idx,pair.stride,pair.block.matrix[mm],pair.block.width);
      });
    } else {
      for (int j=1;j<=J;++j) for(int g=0;g<G;++g) {
        add(0,0,j,g,0,(j-1)*G+g);
        for(int h=j;h<=J;++h) {
          if (m.directional_joint())
            add(j,g,h,g,0,sus2_azimuth::first_polar(J,j,h)*G+g);
          if (!m.directional_transverse() || (j!=h && !m.directional_cross())) continue;
          const int first=j==h ? sus2_azimuth::first(J,j) : sus2_azimuth::first_cross(J,j,h);
          for(int mm=1;mm<=j;++mm) {
            const int col=m.directional_azimuth() ? first+mm-1 : J+j-1;
            add(j,g,h,g,mm,col*G+g);
          }
        }
      }
    }
    // Each lane generates a column of the real bond rotation. Rows
    // j*j .. (j+1)^2-1 share a degree, and contain all nonzero terms of
    // the corresponding angular generator. Keep the native normalization.
    rotations.resize((J+1)*(J+1));
    for(int j=1;j<=J;++j) {
      const auto& t=sus2_azimuth::table(j);
      for(int u=0;u<t.count;++u) {
        const auto& q=t.terms[u];
        auto& row=rotations[j*j+q.from];
        if(row.count>=CudaGenerator::capacity) throw std::logic_error("angular generator overflow");
        const int k=row.count++;
        row.to[k]=q.to;
        row.axis[k]=q.axis;
        row.weight[k]=q.weight;
      }
    }
    x.columns=int(cols.size());
    x.keys=cols.data();
    transpose_pairs(x,G);
    // The reverse contraction streams contiguous columns. Both views
    // derive from the same physical matrix, with no fit or truncation.
    const std::size_t n=weights.size();
    weights.resize(2*n);
    for(int p=0;p<P;++p) {
      // Adjoint messages use k-major indexing in the Effect model.
      const int row=x.adaptive?p:(p%m.kmax)*L+p/m.kmax;
      for(int a=0;a<x.columns;++a)
        weights[n+std::size_t(row)*x.columns+a]=weights[std::size_t(a)*P+p];
    }
    x.w=weights.data();
    x.rot=rotations.data();
  }
};
}} // namespace LAMMPS_NS::SUS2SL
#endif
