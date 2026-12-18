// Host-only wire format shared by the standalone LAMMPS and GPUMD interfaces.
// sl-zbl-radii-v1, Z=1..118. SHA256 of integer 1e-4 A ticks joined by commas:
// efc7e4f2fb90982d4a00fcbd45b0939b9f48f19e389f3bee58927c9c0808349b
// These are effective radii. The historical multiplier is NOT part of v1.
#ifndef SUS2_SL_ZBL_METADATA_H
#define SUS2_SL_ZBL_METADATA_H

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sus2_zbl_md {

inline void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error("Superlinear ZBL: " + message);
}

inline double radius_v1(int z) {
  static const double table[118] = {
    0.2560, 0.3680, 1.0640, 0.7970, 0.6748, 0.5832, 0.5323, 0.4939, 0.5120, 0.5360,
    1.2400, 1.1120, 1.0080, 0.9280, 0.8880, 0.8240, 0.7920, 0.7680, 1.5680, 1.3680,
    1.1840, 1.0880, 1.0720, 0.9760, 0.9520, 0.9280, 0.8880, 0.8800, 0.8960, 0.9440,
    0.9920, 0.9680, 0.9680, 0.9280, 0.9120, 0.9360, 1.6800, 1.4800, 1.3040, 1.2320,
    1.1760, 1.1040, 1.0240, 1.0000, 1.0000, 0.9600, 1.0240, 1.0880, 1.1360, 1.1200,
    1.1200, 1.0880, 1.0640, 1.0480, 1.8560, 1.5680, 1.4400, 1.3040, 1.4080, 1.3920,
    1.3840, 1.3760, 1.3440, 1.3520, 1.3440, 1.3360, 1.3280, 1.3200, 1.3120, 1.3600,
    1.2960, 1.2160, 1.1680, 1.0960, 1.0480, 1.0320, 0.9760, 0.9840, 0.9920, 1.0640,
    1.1520, 1.1520, 1.2080, 1.1600, 1.1760, 1.1360, 1.7840, 1.6080, 1.4880, 1.4000,
    1.3520, 1.3600, 1.3680, 1.3760, 1.3280, 1.3280, 1.3440, 1.3440, 1.3200, 1.3360,
    1.3840, 1.4080, 1.2880, 1.2560, 1.1920, 1.1440, 1.1280, 1.0720, 1.0320, 1.0240,
    0.9680, 0.9760, 1.0880, 1.1440, 1.2960, 1.4000, 1.3200, 1.2560
  };
  check(z >= 1 && z <= 118, "sl-zbl-radii-v1 requires Z in [1,118]");
  return table[z-1];
}

inline const char* symbol(int z) {
  static const char* const names[118] = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
  };
  check(z >= 1 && z <= 118, "invalid atomic number");
  return names[z-1];
}

inline std::string strip(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

inline double number(const std::string& key, const std::string& s) {
  char* end = nullptr;
  errno = 0;
  const double x = std::strtod(s.c_str(), &end);
  check(end != s.c_str() && end == s.c_str() + s.size() && errno != ERANGE &&
        std::isfinite(x) && s.find_first_not_of("0123456789.eE+-") == std::string::npos,
        "invalid number for " + key);
  return x;
}

inline std::vector<double> list(const std::string& key, const std::string& s) {
  check(s.size() >= 2 && s.front() == '{' && s.back() == '}', "expected {...} for " + key);
  std::vector<double> v;
  size_t pos = 1;
  for (;;) {
    size_t end = s.find(',', pos);
    if (end == std::string::npos) end = s.size() - 1;
    if (end == s.size() - 1 && v.empty() && strip(s.substr(1, end-1)).empty()) break;
    v.push_back(number(key, strip(s.substr(pos, end-pos))));
    if (end == s.size() - 1) break;
    pos = end + 1;
  }
  return v;
}

// File order is significant for v1. Disabled and global models never select a
// table implicitly. A legacy factor of 1 is still legacy; never guess by value.
struct Order {
  size_t prefix = 0;
  void key(const std::string& name) {
    static const char* const keys[] = {
      "zbl_enabled", "zbl_inner", "zbl_outer", "zbl_typewise_cutoff_enabled",
      "zbl_typewise_cutoff_factor", "zbl_radius_table", "zbl_atomic_numbers_v2",
      "zbl_effective_radii"};
    const bool v1 = name == keys[5] || name == keys[6] || name == keys[7];
    if (prefix < 8 && name == keys[prefix]) { ++prefix; return; }
    check(!v1, "misplaced " + name + " or missing preceding v1 field");
    prefix = name == keys[0] ? 1 : 0;
  }
};

struct Section {
  std::map<std::string, std::string> fields;
  Order order;
  std::string pending;
  // Ignore unrelated MTP lines, including long coefficient lists. Lists can
  // span lines in older exports. Never consume an assignment as a list item.
  void line(const std::string& text) {
    const auto start = text.find_first_not_of(" \r\t");
    if (start == std::string::npos || text[start] == '#') return;
    if (!pending.empty()) {
      check(text.find('=') == std::string::npos, "unterminated " + pending);
      fields[pending] += " " + strip(text);
      if (text.find('}') != std::string::npos) pending.clear();
      return;
    }
    if (text.compare(start, 4, "zbl_") != 0 &&
        text.compare(start, 16, "scaling_elements") != 0) {
      order.prefix = 0;
      return;
    }
    const auto eq = text.find('=', start);
    check(eq != std::string::npos, "expected an assignment");
    const std::string key = strip(text.substr(start, eq-start));
    order.key(key);
    const auto value = strip(text.substr(eq+1));
    check(fields.emplace(key, value).second, "duplicate " + key);
    if (!value.empty() && value.front() == '{' && value.find('}') == std::string::npos)
      pending = key;
  }
};

struct Metadata {
  bool enabled = false, typewise = false, v1 = false;
  double inner = 0.7, outer = 1.4, factor = 0.7;
  std::vector<int> z;

  // Called at setup only. The device and per-edge kernels keep the same inputs.
  double fill_v1(double* pair_inner, double* pair_outer, double* pair_sq) const {
    check(v1 && !z.empty(), "missing v1 species");
    double max_outer = 0;
    for (size_t i = 0; i < z.size(); ++i)
      for (size_t j = 0; j < z.size(); ++j) {
        const size_t p = i*z.size() + j;
        const double r = std::min(outer, factor*(radius_v1(z[i]) + radius_v1(z[j])));
        check(r > 0 && std::isfinite(r*r) && r*r > 0, "invalid pair cutoff");
        if (pair_inner) pair_inner[p] = 0;
        if (pair_outer) pair_outer[p] = r;
        if (pair_sq) pair_sq[p] = r*r;
        max_outer = std::max(max_outer, r);
      }
    return max_outer;
  }
};

// GPUMD historically also allowed a completely absent legacy Z list when the
// potential line supplied the element names. This never applies to a v1 file.
inline Metadata parse(const std::map<std::string, std::string>& f, int count,
                      bool gpumd_legacy = false) {
  Metadata a;
  for (auto it = f.lower_bound("zbl_"); it != f.end() && it->first.compare(0,4,"zbl_")==0; ++it) {
    const auto& k = it->first;
    check(k == "zbl_enabled" || k == "zbl_inner" || k == "zbl_outer" ||
          k == "zbl_typewise_cutoff_enabled" || k == "zbl_typewise_cutoff_factor" ||
          k == "zbl_atomic_numbers" || k == "zbl_radius_table" ||
          k == "zbl_atomic_numbers_v2" || k == "zbl_effective_radii", "unknown field " + k);
  }
  auto flag = [&](const std::string& key, bool fallback) {
    if (!f.count(key)) return fallback;
    const auto& s = f.at(key);
    if (s=="1" || s=="true" || (gpumd_legacy && (s=="yes" || s=="on" || s=="TRUE"))) return true;
    if (s=="0" || s=="false" || (gpumd_legacy && (s=="no" || s=="off" || s=="FALSE"))) return false;
    throw std::runtime_error("Superlinear ZBL: invalid flag " + key);
  };
  auto real = [&](const std::string& key, double fallback) {
    return f.count(key) ? number(key, f.at(key)) : fallback;
  };
  a.enabled = flag("zbl_enabled", false);
  a.v1 = f.count("zbl_radius_table") || f.count("zbl_atomic_numbers_v2") || f.count("zbl_effective_radii");
  if (a.v1) {
    check(a.enabled && !f.count("zbl_atomic_numbers"), "v1 requires enabled ZBL and no legacy atomic numbers");
    for (const char* k : {"zbl_inner","zbl_outer","zbl_typewise_cutoff_enabled","zbl_typewise_cutoff_factor",
                          "zbl_radius_table","zbl_atomic_numbers_v2","zbl_effective_radii"})
      check(f.count(k) == 1, std::string("missing ") + k);
    check(f.at("zbl_radius_table") == "sl-zbl-radii-v1", "unknown radius table");
  }
  if (a.enabled)
    a.typewise = flag("zbl_typewise_cutoff_enabled", gpumd_legacy && f.count("zbl_typewise_cutoff_factor"));
  const std::string key = a.v1 ? "zbl_atomic_numbers_v2" : "zbl_atomic_numbers";
  if (f.count(key)) {
    if (a.v1)
      check(f.at(key).find_first_not_of("{}0123456789, \t\r\n") == std::string::npos,
            "expected integer zbl_atomic_numbers_v2");
    std::vector<double> numbers;
    if (!a.v1 && gpumd_legacy) {
      // Legacy GPUMD accepted both whitespace and comma separated integers.
      std::string entries = f.at(key);
      check(entries.size() >= 2 && entries.front() == '{' && entries.back() == '}', "invalid legacy atomic numbers");
      std::replace(entries.begin(), entries.end(), ',', ' ');
      std::istringstream input(entries.substr(1, entries.size()-2));
      std::string item;
      while (input >> item) numbers.push_back(number(key, item));
    } else {
      numbers = list(key, f.at(key));
    }
    for (double x : numbers) {
      check(x >= 1 && x <= (a.enabled && a.typewise && !a.v1 ? 94 : 118) && x == std::floor(x), "invalid atomic number");
      a.z.push_back(static_cast<int>(x));
    }
  }
  if (!a.enabled) return a;
  check(count > 0 && (a.z.size() == static_cast<size_t>(count) ||
        (gpumd_legacy && !a.v1 && a.z.empty())), "one atomic number required per species");
  a.inner = real("zbl_inner", 0.7);
  a.outer = real("zbl_outer", 1.4);
  a.factor = real("zbl_typewise_cutoff_factor", a.v1 ? 1.0 : 0.7);
  check(a.inner >= 0 && a.outer > 0 && (a.typewise || a.inner < a.outer), "invalid cutoff");
  if (a.typewise) check(a.factor >= 0.5, "typewise factor must be at least 0.5");
  if (a.v1) {
    check(a.typewise && a.inner == 0, "v1 requires typewise cutoff and inner = 0");
    if (f.count("scaling_elements")) {
      const auto& names = f.at("scaling_elements");
      check(names.size() >= 3 && names.front() == '{' && names.back() == '}', "invalid scaling_elements");
      std::istringstream input(names.substr(1, names.size()-2));
      std::string item;
      for (int z : a.z)
        check(std::getline(input, item, ',') && strip(item) == symbol(z), "scaling_elements disagrees with zbl_atomic_numbers_v2");
      check(input.eof(), "extra scaling_elements");
    }
    const auto rho = list("zbl_effective_radii", f.at("zbl_effective_radii"));
    check(rho.size() == a.z.size(), "one v1 radius required per species");
    // Match the native/PT decimal input tolerance. Always use canonical table values.
    for (size_t i = 0; i < rho.size(); ++i)
      check(std::abs(rho[i] - radius_v1(a.z[i])) <= 1e-12, "effective radius disagrees with atomic number at species " + std::to_string(i));
  }
  return a;
}

} // namespace sus2_zbl_md
#endif
