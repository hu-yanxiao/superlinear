#ifndef SUS2_SL_DIRECTIONAL_OPTIONS_H
#define SUS2_SL_DIRECTIONAL_OPTIONS_H

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>
#include <string>

namespace sus2 {
namespace directional {
using Options = std::map<std::string, std::string>;

// One canonical string for both native entry points. The sparse subset is an
// optimizer constraint. A potential continues to store its physical weights.
inline std::string Selection(const Options& opts) {
    const auto level = opts.find("directional-gate");
    const auto exact = opts.find("directional-terms");
    if (level == opts.end() && exact == opts.end()) return {};
    if (level != opts.end() && exact != opts.end())
        throw std::invalid_argument("Choose --directional-gate or --directional-terms, not both");
    for (const char* name : {"directional-gate-transverse", "directional-gate-azimuth",
                             "directional-gate-cross", "directional-gate-joint"}) {
        const auto old = opts.find(name);
        if (old != opts.end())
            throw std::invalid_argument("Use one directional selector or the legacy expansion flags");
    }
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
    if (s == 1 && terms.find_first_of("DTP") == std::string::npos)
        throw std::invalid_argument("Zero width directional selection at Jmax=1");
}

inline void PrepareNew(Options& opts, const std::string& terms, int lmax) {
    if (terms.empty()) return;
    const auto mode = opts.find("superlinear-mode");
    const auto mix = opts.find("effect-radial-layout");
    if ((mode != opts.end() && mode->second != "legacy") ||
        (mix != opts.end() && mix->second != "mix-basis"))
        throw std::invalid_argument("Directional selection requires coordination-effect with mix-basis");
    opts["effect-radial-layout"] = "mix-basis";
    if (!opts.count("outer-k-rank") && !opts.count("outer-k-rank1"))
        opts["outer-k-rank"] = opts.count("k-max") ? opts.at("k-max") : "3";
    if (!opts.count("directional-gate-l-max"))
        opts["directional-gate-l-max"] = std::to_string(std::min(4, lmax));
}
} // namespace directional
} // namespace sus2
#endif
