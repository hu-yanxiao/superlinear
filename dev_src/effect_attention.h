// Research-only Effect mix-basis extension. No fields in production MTPs.
#ifndef SUS2_EFFECT_ATTENTION_H
#define SUS2_EFFECT_ATTENTION_H
#include <string>
#include <limits>
#include <algorithm>
#include <stdexcept>

namespace effect_attention {
struct Layout {
    std::string mode;
    int heads=0, channels=0, features=0, radial=0, receiver=0, query=0, head_size=0;
    int angular=0,bias=0;
    bool resolved=false, powers=false;
    static bool valid(const std::string& s) {
        return s=="rb" || s=="qk" || s=="full" || s=="wide" || s=="power" || s=="out" ||
               s=="axis" || s=="lift" || s=="joint" || s=="axisfull" || s=="liftwide";
    }
    Layout(const std::string& name, int L,int G,int O) : mode(name),channels(O) {
        if (name.empty()) return;
        if (!valid(name) || G<=0 || L<=0 || O<=0)
            throw std::invalid_argument("Unsupported experimental Effect attention layout");
        resolved=name=="wide" || name=="liftwide";
        powers=name=="power";
        const bool local=name=="axis" || name=="lift";
        if (name=="axis" || name=="axisfull") angular=L-1;
        if (name=="lift" || name=="joint" || name=="liftwide") angular=std::min(2*(L-1),6);
        if ((local || name=="joint" || name=="axisfull" || name=="liftwide") && (angular<1 || angular>6))
            throw std::invalid_argument("Axial attention requires 1 to 6 angular degrees");
        const long long d=(name=="rb" || local) ? 0 : (powers ? 1LL*G*L : G);
        const long long h=resolved ? 1LL*L*O : O;
        if (d>46339 || h>std::numeric_limits<int>::max())
            throw std::overflow_error("Attention block size overflow");
        features=int(d);
        heads=int(h);
        bias=(local || name=="qk" || name=="out") ? 0 : 6;
        radial=bias+3*angular;
        query=name=="out" ? 0 : features;
        receiver=name=="qk" ? 0 : features;
        const long long stride=radial+receiver+1LL*query*(query+1);
        if (stride*h>std::numeric_limits<int>::max())
            throw std::overflow_error("Attention weight count overflow");
        head_size=int(stride);
    }
    int count() const { return heads*head_size; }
    int head(int l,int o) const { return resolved ? channels*l+o : o; }
    // Each head stores [radial, key bias, QK bilinear, output gate].
    int output() const { return head_size-receiver; }
};
}
#endif
