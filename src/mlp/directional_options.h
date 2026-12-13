#ifndef SUS2_SL_DIRECTIONAL_OPTIONS_H
#define SUS2_SL_DIRECTIONAL_OPTIONS_H

#include <algorithm>
#include <cctype>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>

namespace sus2 {
namespace directional {
using Options = std::map<std::string, std::string>;

// Keep the old term sets and the new triples disjoint. Canonical triples
// contain commas and are passed only between the initializer and trainer.
struct Limits {
    int j, h, lambda;
    int order() const { return std::max(j,h); }
    int smaller() const { return std::min(j,h); }
    int one_sided() const { return std::min(h,lambda); }
    // 1.24 stores the independent columns directly. Each lambda
    // uses an upper triangle on the diagonal and all ordered channels
    // on distinct ranks. The directed constant has only a sender index.
    int CrossWidth(int channels) const {
        if (channels < 1) throw std::invalid_argument("Cross-channel gate requires positive rank");
        const long long g = channels;
        const auto max = std::numeric_limits<int>::max();
        long long width = one_sided()*g;
        for (int a = 1; a <= smaller(); ++a)
            for (int b = a; b <= order() && b-a <= lambda; ++b) {
                const long long pairs = a == b ? g*(g+1)/2 : g*g;
                if (pairs > max) throw std::invalid_argument("Too many directional channel pairs");
                width += pairs * (1+(std::min(lambda,a+b)-(b-a))/2);
            }
        if (width <= 0 || width > max) throw std::invalid_argument("Invalid cross-channel gate width");
        return static_cast<int>(width);
    }
    std::string text() const {
        return std::to_string(j) + "," + std::to_string(h) + "," + std::to_string(lambda);
    }
    void CheckModel(int lmax) const {
        if (order() > lmax || lambda > lmax)
            throw std::invalid_argument("--directional-limits must not exceed the model l-max");
    }
    static Limits Parse(const std::string& text) {
        const char* message = "--directional-limits expects s or J,H,lambda (0<=J<=4, 1<=H<=4, 0<=lambda<=L)";
        int values[3] = {}, n = 0;
        std::size_t start = 0;
        for (;;) {
            const auto end = text.find(',', start);
            const std::string part = text.substr(start, end-start);
            const auto a = part.find_first_not_of(" \t"), b = part.find_last_not_of(" \t");
            if (n == 3 || a == std::string::npos) throw std::invalid_argument(message);
            int x = 0;
            for (std::size_t i = a; i <= b; ++i) {
                if (part[i] < '0' || part[i] > '9') throw std::invalid_argument(message);
                x = x * 10 + part[i] - '0';
                if (x > 4) throw std::invalid_argument(message);
            }
            values[n++] = x;
            if (end == std::string::npos) break;
            start = end+1;
        }
        if (n == 1) values[1] = values[2] = values[0];
        if (n == 2 || !values[1]) throw std::invalid_argument(message);
        if (!values[0] && !values[2])
            throw std::invalid_argument("--directional-limits leaves no scalar columns");
        return {values[0], values[1], values[2]};
    }
};
inline bool UsesLimits(const std::string& terms) { return terms.find(',') != std::string::npos; }

// One canonical string for both native entry points. The sparse subset is an
// optimizer constraint. A potential continues to store its physical weights.
inline std::string Selection(const Options& opts) {
    const auto channels = opts.find("directional-channels");
    if (channels != opts.end() && channels->second != "cross" && channels->second != "same")
        throw std::invalid_argument("--directional-channels expects same or cross");
    const auto level = opts.find("directional-gate");
    const auto exact = opts.find("directional-terms");
    const auto limits = opts.find("directional-limits");
    const int count = (level != opts.end()) + (exact != opts.end()) + (limits != opts.end());
    if (channels != opts.end() && limits == opts.end() && count)
        throw std::invalid_argument("--directional-channels requires the angular limits selector");
    if (!count) return {};
    if (count != 1)
        throw std::invalid_argument("Choose one of --directional-limits, --directional-gate and --directional-terms");
    for (const char* name : {"directional-gate-transverse", "directional-gate-azimuth",
                             "directional-gate-cross", "directional-gate-joint"}) {
        const auto old = opts.find(name);
        if (old != opts.end())
            throw std::invalid_argument("Use one directional selector or the legacy expansion flags");
    }
    if (limits != opts.end()) return Limits::Parse(limits->second).text();
    const std::string order = "DTAXP";
    if (level != opts.end()) {
        const std::string x = level->second == "true" ? "X" : level->second;
        if (x.size() == 1) {
            const auto index = order.find(char(std::toupper(static_cast<unsigned char>(x[0]))));
            if (index != std::string::npos) return order.substr(0, index + 1);
        }
        throw std::invalid_argument("--directional-gate expects one level D, T, A, X or P");
    }
    std::string seen;
    bool need_term = true;
    for (unsigned char c : exact->second) {
        if (std::isspace(c)) continue;
        if (c == ',' && !need_term) {
            need_term = true;
            continue;
        }
        const char symbol = char(std::toupper(c));
        if (order.find(symbol) == std::string::npos || seen.find(symbol) != std::string::npos)
            throw std::invalid_argument("--directional-terms expects distinct entries from D,T,A,X,P");
        seen += symbol;
        need_term = false;
    }
    if (need_term)
        throw std::invalid_argument("Empty entry in --directional-terms");
    std::string result;
    for (char symbol : order)
        if (seen.find(symbol) != std::string::npos) result += symbol;
    return result;
}

inline void CheckWidth(const std::string& terms, int s) {
    if (s < 1 || s > 4)
        throw std::invalid_argument("Directional Effect requires 1 <= Jmax <= min(4,L)");
    if (UsesLimits(terms)) {
        if (s != Limits::Parse(terms).order())
            throw std::invalid_argument("--directional-gate-l-max must equal max(J,H) for --directional-limits");
        return;
    }
    if (s == 1 && terms.find_first_of("DTP") == std::string::npos)
        throw std::invalid_argument("Zero width directional selection at Jmax=1");
}

inline void PrepareNew(Options& opts, const std::string& terms, int lmax) {
    if (opts.count("directional-channels") && !UsesLimits(terms))
        throw std::invalid_argument("--directional-channels requires --directional-limits on initialization");
    if (terms.empty()) return;
    const auto mode = opts.find("superlinear-mode");
    const auto mix = opts.find("effect-radial-layout");
    if ((mode != opts.end() && mode->second != "legacy") ||
        (mix != opts.end() && mix->second != "mix-basis"))
        throw std::invalid_argument("Directional selection requires coordination-effect with mix-basis");
    opts["effect-radial-layout"] = "mix-basis";
    if (!opts.count("outer-k-rank") && !opts.count("outer-k-rank1"))
        opts["outer-k-rank"] = opts.count("k-max") ? opts.at("k-max") : "3";
    int order = std::min(4, lmax);
    if (UsesLimits(terms)) {
        const Limits limits = Limits::Parse(terms);
        limits.CheckModel(lmax);
        order = limits.order();
    }
    if (!opts.count("directional-gate-l-max"))
        opts["directional-gate-l-max"] = std::to_string(order);
}
} // namespace directional
} // namespace sus2
#endif
