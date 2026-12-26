// Research-only Effect mix-basis extension. No fields in production MTPs.
#ifndef SUS2_EFFECT_ATTENTION_H
#define SUS2_EFFECT_ATTENTION_H
#include <string>
#include <memory>
#include <type_traits>
#include <limits>
#include <algorithm>
#include <stdexcept>

namespace effect_attention {
struct Layout {
    std::string mode;
    int heads=0, channels=0, features=0, radial=0, receiver=0, query=0, head_size=0;
    int angular=0,bias=0;
    double envelope=0.;
    int sides=0,turn_size=0,min_frequency=0;
    bool source=false;
    bool wbn=false, wbn_cross=false, diagonal=false, safety=false;
    bool trilinear=false, trilinear_cross=false;
    int pair_size=0,wbn_size=0,hidden=0,rms_size=0;
    int gram_width=0,gram_heads=0;
    bool gram_diag=false,gram_shared=false,gram_local=false;
    bool resolved=false, powers=false, coupling=false, self=false;
    int degree_count=0, rank=0, paths=0;
    bool focus=false,stack=false;
    int competition=0,focus_size=0;
    static int path_count(int L) {
        int n=0;
        for (int j=1;j<L;++j) for(int h=0;h<L;++h)
            for(int d=std::abs(j-h);d<L && d<=j+h;d+=2) ++n;
        return n;
    }
    static bool valid(const std::string& s) {
        return s=="rb" || s=="qk" || s=="full" || s=="wide" || s=="power" || s=="out" ||
               s=="axis" || s=="lift" || s=="joint" || s=="axisfull" || s=="liftwide" ||
               s=="cg" || s=="cgself" || s=="cgq" || s=="cgatt" ||
               s=="focus" || s=="allfocus" || s=="stack" || s=="route" ||
               s=="s5" || s=="near" || s=="s5q" || s=="nearq" ||
               s=="turn" || s=="tilt" || s=="twoway" ||
               s=="twowbn" || s=="twowbng" || s=="sowbn" || s=="sowbng" || s=="wbngfull" ||
               s=="wm1" || s=="wm4" || s=="wm1full" || s=="wm4full" ||
               s=="rms" || s=="wbnrms" || s=="wbngrms" || s=="wbnrmsfull" ||
               s=="wbn" || s=="wbncross" || s=="wbng" || s=="wbns" || s=="wbnfull" ||
               s=="wbnz" || s=="wbnzx" ||
               s=="norm" || s=="diag" || s=="gram" || s=="gramo" || s=="gramfull" ||
               s=="soi" || s=="soj" || s=="sopair" || s=="m2i";
    }
    Layout(const std::string& name, int L,int G,int O) : mode(name),channels(O) {
        if (name.empty()) return;
        if (!valid(name) || G<=0 || L<=0 || O<=0)
            throw std::invalid_argument("Unsupported experimental Effect attention layout");
        resolved=name=="wide" || name=="liftwide";
        powers=name=="power";
        if(name=="norm" || name=="diag" || name=="gram" || name=="gramo" || name=="gramfull") {
            gram_diag=name=="norm" || name=="diag";
            gram_local=name=="norm";
            gram_shared=name=="gramo" || name=="gramfull";
            const int max_size=std::numeric_limits<int>::max();
            if(1LL*O*L>max_size) throw std::overflow_error("Gram channel overflow");
            const long long width=gram_local?1:gram_diag?O*L:1LL*O*L*(O+1LL)/2;
            gram_heads=gram_shared?O:O*L;
            if(width>max_size/gram_heads)throw std::overflow_error("Gram weight count overflow");
            gram_width=int(width);
            if(name!="gramfull")return;
        }
        if(name=="rms" || name=="wbnrms" || name=="wbngrms" || name=="wbnrmsfull") {
            if(1LL*O*L>std::numeric_limits<int>::max())
                throw std::overflow_error("RMS channel overflow");
            rms_size=L*O;
            if(name=="rms")return;
        }
        if(name=="wm1" || name=="wm1full")hidden=1;
        if(name=="wm4" || name=="wm4full")hidden=4;
        const bool bond_local=name=="twowbn" || name=="twowbng" || name=="sowbn" || name=="sowbng";
        trilinear_cross=name=="wbnzx";
        trilinear=trilinear_cross || name=="wbnz";
        wbn_cross=name=="wbncross";
        wbn=wbn_cross || trilinear || rms_size || bond_local || name=="wbngfull" || hidden || name=="wbn" || name=="wbng" || name=="wbns" || name=="wbnfull";
        if(wbn) {
            if(L<2 || L>7) throw std::invalid_argument("Local bilinear block requires degree 1 to 6");
            if(1LL*O*O>std::numeric_limits<int>::max())
                throw std::overflow_error("Local pair channels too large");
            diagonal=name=="wbns";
            safety=name=="wbngrms" || name=="wbng" || name=="wbngfull" || name=="twowbng" || name=="sowbng";
            long long n=0;
            for(int j=0;j<L;++j)for(int h=0;h<=j;++h)
                for(int d=j-h;d<L && d<=j+h;d+=2)
                    n+=diagonal ? O : j==h ? 1LL*O*(O+1LL)/2 : 1LL*O*O;
            if(n>(std::numeric_limits<int>::max()-rms_size)/O-(safety?O:0))
                throw std::overflow_error("Local pair weights too large");
            pair_size=int(n*O);
            wbn_size=pair_size+(safety?O*O:0);
            if(trilinear) {
                // P[lambda,J,d,o,(c)] follows the unmodified WBN array.
                long long extra=0;
                for(int lam=0;lam<L && lam<=2;++lam)for(int j=0;j<L;++j)
                    for(int d=std::abs(lam-j);d<L && d<=lam+j;d+=2)
                        extra+=1LL*O*(trilinear_cross ? O : 1);
                if(extra>std::numeric_limits<int>::max()-wbn_size)
                    throw std::overflow_error("Local trilinear weights too large");
                wbn_size+=int(extra);
            }
            if(hidden) {
                if(3LL*L*L*O*hidden>std::numeric_limits<int>::max())
                    throw std::overflow_error("Wigner channel count overflow");
                wbn_size=3*L*L*O*hidden;
            }
            if(!bond_local && name!="wbnrmsfull" && name!="wbngfull" && name!="wbnfull" && name!="wm1full" && name!="wm4full")
                return;
        }
        if(name=="sowbn" || name=="sowbng" || name=="soi" || name=="soj" || name=="sopair" || name=="m2i") {
            min_frequency=name=="m2i"?2:1;
            if(L<=min_frequency || L>5)
                throw std::invalid_argument("Requested frequency unavailable in degree 1..4 frame table");
            source=name=="soj" || name=="sopair" || name=="sowbn" || name=="sowbng";
            sides=name=="sopair" || name=="sowbn" || name=="sowbng" ? 2 : 1;
            long long n=0;
            for(int m=min_frequency;m<L;++m)n+=1LL*O*sides*(L-m)*(L-m);
            if(n>(std::numeric_limits<int>::max()-wbn_size)/G)
                throw std::overflow_error("Bond transport weight count overflow");
            turn_size=int(n*G);return;
        }
        if (bond_local || name=="turn" || name=="tilt" || name=="twoway") {
            if (L<2 || L>7) throw std::invalid_argument("Transverse requires degree 1 to 6");
            source=name!="tilt";
            sides=bond_local || name=="twoway" ? 2 : 1;
            const long long n=1LL*O*(L-1)*(L-1)*sides;
            if(n>(std::numeric_limits<int>::max()-wbn_size)/G)
                throw std::overflow_error("Transverse block size overflow");
            turn_size=int(n*G);return;
        }
        stack=name=="stack" || name=="route";
        focus=stack || name=="focus" || name=="allfocus";
        if (focus) {
            if (1LL*O*L>std::numeric_limits<int>::max()) throw std::overflow_error("Focus width overflow");
            competition=name=="stack" ? 0 : name=="focus" ? O : L*O;
            if (competition && O<2) throw std::invalid_argument("Competition requires multiple channels");
            const long long count=1LL*O*competition+(stack ? 1LL*O*L*L : 0);
            if(count>std::numeric_limits<int>::max()) throw std::overflow_error("Focus weight count overflow");
            focus_size=int(count);return;
        }
        coupling=name=="cg" || name=="cgself" || name=="cgq" || name=="cgatt";
        self=name=="cgself";
        if (coupling) {
            if (L<2 || L>7) throw std::invalid_argument("Node CG requires angular degree 1 to 6");
            degree_count=L; rank=self ? O : G; paths=path_count(L);
            if (1LL*paths*rank*O>std::numeric_limits<int>::max())
                throw std::overflow_error("Node CG block size overflow");
            if (name=="cg" || self) return;
        }
        if(name=="s5" || name=="s5q") envelope=1.;
        if(name=="near" || name=="nearq") envelope=1.5;
        const bool local=name=="axis" || name=="lift";
        if (name=="axis" || name=="axisfull") angular=L-1;
        if (name=="lift" || name=="joint" || name=="liftwide") angular=std::min(2*(L-1),6);
        if ((local || name=="joint" || name=="axisfull" || name=="liftwide") && (angular<1 || angular>6))
            throw std::invalid_argument("Axial attention requires 1 to 6 angular degrees");
        const long long d=(name=="rb" || name=="s5" || name=="near" || local) ? 0 : (powers ? 1LL*G*L : G);
        const long long h=resolved ? 1LL*L*O : O;
        if (d>46339 || h>std::numeric_limits<int>::max())
            throw std::overflow_error("Attention block size overflow");
        features=int(d);
        heads=int(h);
        bias=(local || envelope || name=="qk" || name=="cgq" || name=="out") ? 0 : 6;
        radial=bias+3*angular;
        query=name=="out" ? 0 : features;
        receiver=(envelope || name=="qk" || name=="cgq") ? 0 : features;
        const long long stride=radial+receiver+1LL*query*(query+1)+(envelope ? 1 : 0);
        if (stride*h+1LL*rank*paths*O+wbn_size+rms_size+gram_heads*gram_width>std::numeric_limits<int>::max())
            throw std::overflow_error("Attention weight count overflow");
        head_size=int(stride);
    }
    int node_offset() const {return heads*head_size+turn_size;}
    int count() const { return node_offset()+rank*paths*channels+focus_size+wbn_size+rms_size+gram_heads*gram_width; }
    int head(int l,int o) const { return resolved ? channels*l+o : o; }
    // Each head stores [radial, key bias, QK bilinear, output gate].
    int output() const { return head_size-receiver; }
};
}
#endif
