// Python glue only: all model mathematics remain in the audited C++ engine.
// Layout/API patterned after PySUS2SH's bindings/pysus2sh_core.cpp.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <limits>
#include <optional>
#include <algorithm>
#include <sstream>
#include "src/neighborhoods.h"
#include <stdexcept>
#include <unordered_map>
#include "descriptor_model.h"
#include "ase_neighbor_cache.h"
#include "sus2_sl_kernel.h"
#include "sus2_sl_zbl_metadata.h"

namespace py = pybind11;
namespace sl = LAMMPS_NS::SUS2SL;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

static void check_finite(double x) {
    if (!std::isfinite(x)) throw std::invalid_argument("nonfinite geometry or model output");
}

// A checkout with an older native reader can still build and load historical
// models. Never allow that reader to reinterpret a new typewise table.
template<class Repulsion>
auto has_v1_table(const Repulsion& z, int) -> decltype(z.RadiusTable(), bool()) {
    using Table = decltype(z.RadiusTable());
    return z.RadiusTable() == Table::V1;
}
template<class Repulsion>
bool has_v1_table(const Repulsion&, long) { return false; }

class SuperlinearModel {
    std::string path_;
    std::vector<int> species_;
    std::unordered_map<int, int> types_;
    std::unique_ptr<DescriptorModel> model_;
    std::unique_ptr<sl::Kernel> kernel_;
    ase_geometry::NeighborCache neighbor_cache_;
    std::vector<sl::Edge> edges_;
    std::vector<int> atom_types_;
    std::string fallback_reason_, version_;
    bool use_table_ = false;
    std::string zbl_table_ = "off";

    using Clock = std::chrono::steady_clock;
    bool profiling_ = false;
    std::size_t calls_ = 0, rebuilds_ = 0, reuses_ = 0;
    double neighbor_seconds_ = 0, kernel_seconds_ = 0, total_seconds_ = 0;
    double inner_seconds_ = 0, projection_seconds_ = 0, readout_seconds_ = 0;
    double pullback_seconds_ = 0, finish_seconds_ = 0;
    Clock::time_point stamp() const {
        return profiling_ ? Clock::now() : Clock::time_point{};
    }
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now()-start).count();
    }

    void evaluate_embedded(Configuration& cfg, py::array_t<double>* descriptors = nullptr,
                           bool descriptors_only = false) {
        const auto geometry_start = stamp();
        edges_.clear();
        const bool reused = neighbor_cache_.for_each(cfg, kernel_->cutoff(), [&](int i, int j, const Vector3& d, double) {
            edges_.push_back({i, j, {d[0], d[1], d[2]}});
        });
        const int count = cfg.size();
        atom_types_.resize(count);
        for (int i = 0; i < count; ++i) atom_types_[i] = cfg.type(i);
        if (profiling_ && !descriptors_only) {
            neighbor_seconds_ += elapsed(geometry_start);
            if (reused) ++reuses_; else ++rebuilds_;
        }
        const auto kernel_start = stamp();
        kernel_->set_forward_only(descriptors_only);
        kernel_->begin_swap(count, count, atom_types_, edges_);
        if (descriptors_only) {
            kernel_->descriptors(descriptors->mutable_data(), descriptors->size());
            return;
        }
        if (profiling_) inner_seconds_ += elapsed(kernel_start);
        if (descriptors) kernel_->outer_with_descriptors(descriptors->mutable_data(), descriptors->size());
        else kernel_->outer();
        const auto finish_start=stamp();
        const auto& result = kernel_->finish();
        if (profiling_) {
            kernel_seconds_ += elapsed(kernel_start);
            finish_seconds_ += elapsed(finish_start);
            const auto& stages=kernel_->outer_profile();
            projection_seconds_ += stages[0]+stages[1];
            readout_seconds_ += stages[2];
            pullback_seconds_ += stages[3]+stages[4];
        }
        cfg.energy = result.energy;
        cfg.has_forces(true);
        for (int i = 0; i < count; ++i)
            for (int a = 0; a < 3; ++a) cfg.force(i,a) = result.force[i][a];
        // Kernel virial order: xx yy zz xy xz yz. ASE expects xx yy zz yz xz xy.
        constexpr int row[] = {0,1,2,0,0,1}, col[] = {0,1,2,1,2,2};
        for (int k = 0; k < 6; ++k)
            cfg.stresses[row[k]][col[k]] = cfg.stresses[col[k]][row[k]] = result.virial[k];
    }
public:
    SuperlinearModel(const std::string& path, const std::vector<int>& species, const std::string& backend,
                     std::optional<std::size_t> radial_cache_mb)
        : path_(path), species_(species) {
        if (radial_cache_mb && *radial_cache_mb > (std::numeric_limits<std::size_t>::max() >> 20))
            throw std::invalid_argument("radial_cache_mb exceeds the addressable byte count");
        if (species.empty()) throw std::invalid_argument("explicit species mapping is required");
        for (size_t i=0; i<species.size(); ++i) {
            if (species[i]<1 || species[i]>118 || !types_.emplace(species[i], i).second)
                throw std::invalid_argument("invalid or duplicate atomic number in species mapping");
        }
        // Keep the safety check outside the embedded-to-native fallback.
        // Otherwise a bad marker or a species permutation can go unnoticed.
        sus2_zbl_md::Section zbl;
        double angular_cutoff = 0;
        bool has_angular = false;
        bool has_update = false;
        {
            std::ifstream input(path);
            if (!input) throw std::invalid_argument("cannot read superlinear potential");
            std::string line;
            while (std::getline(input, line)) {
                zbl.line(line);
                const auto start = line.find_first_not_of(" \t\r");
                if (start == std::string::npos) continue;
                if (line.compare(start, 7, "version") == 0) {
                    const auto eq = line.find('=', start);
                    if (!version_.empty() || eq == std::string::npos ||
                        !(std::istringstream(line.substr(eq + 1)) >> version_))
                        throw std::invalid_argument("invalid or duplicate model version");
                }
                if (line.compare(start, 13, "sl_attention_") == 0) {
                    const auto end = line.find_first_of(" \t=", start);
                    if (has_update || line.substr(start,end-start) != "sl_attention_weights")
                        throw std::invalid_argument("unknown or duplicate sl_attention field");
                    has_update = true;
                }
                if (line.compare(start, 16, "angular_max_dist") == 0) {
                    const auto eq = line.find('=', start);
                    if (has_angular || eq == std::string::npos ||
                        !(std::istringstream(line.substr(eq + 1)) >> angular_cutoff))
                        throw std::invalid_argument("invalid or duplicate angular_max_dist");
                    has_angular = true;
                }
            }
            if (input.bad()) throw std::runtime_error("error reading superlinear potential");
        }
        if (has_update != (version_.compare(0,5,"D4A1.") == 0))
            throw std::invalid_argument("model version and sl_attention_weights disagree");
        const auto md = sus2_zbl_md::parse(zbl.fields, static_cast<int>(species.size()));
        if (md.enabled && md.z != species)
            throw std::invalid_argument("species order disagrees with ZBL atomic numbers");
        model_ = std::make_unique<DescriptorModel>(path);
        if (has_update != !model_->AttentionLayout().mode.empty())
            throw std::invalid_argument("native reader changed the serialized Effect mode");
        // Some old test fixtures appended angular_max_dist after moment_coeffs.
        // The order-sensitive CLI ignores such a field, while the embedded
        // reader honors it. Never change the physical cutoff by backend.
        if (has_angular && angular_cutoff != model_->p_RadialBasis->angular_max_dist)
            throw std::invalid_argument("angular_max_dist disagrees with native radial layout; "
                                        "place it immediately after max_dist");
        if (model_->HasZBL() != md.enabled || (md.enabled &&
            (model_->ZBL().AtomicNumbers() != md.z ||
             model_->ZBL().TypewiseCutoffEnabled() != md.typewise ||
             (md.typewise && has_v1_table(model_->ZBL(), 0) != md.v1))))
            throw std::invalid_argument("ZBL metadata disagrees with the native reader; use a matching core");
        if (md.enabled) zbl_table_ = !md.typewise ? "fixed" : md.v1 ? "sl-zbl-radii-v1" : "legacy";
        // Own the analytic correction at this E/F/virial boundary. Historical
        // native Adaptive paths may add it both in the radial evaluator and in
        // the outer wrapper. Embedded handles it in its own pair kernel.
        if (md.enabled) model_->SetZBLEvaluationEnabled(false);
        if (model_->species_count != static_cast<int>(species.size()))
            throw std::invalid_argument("species mapping length differs from model species_count");
        if (backend != "auto" && backend != "native" && backend != "embedded" && backend != "embedded-table")
            throw std::invalid_argument("backend must be auto, native, embedded or embedded-table");
        // WBN-Cross needs a matching pair of graph lanes in *every* group.
        // Require the independent graph validator even for the native path,
        // and never hide a layout failure behind an automatic fallback.
        const bool grouped_update = model_->WBNCross();
        if (backend == "native" && !grouped_update) return;
        if (backend == "auto") {
            if (!model_->IsSHPotential() || model_->MultiLayerGateEnabled() ||
                model_->TwoLayerResidualEnabled()) {
                fallback_reason_ = "native model layout";
                return;
            }
        }
        // The native reader has already validated this model. Keep its evaluator for
        // features that the inference-only kernel cannot parse (e.g. a newer warp).
        try {
            sl::Model model;
            auto parse_session = std::make_shared<sl::Model::NativeLoad>();
            model.load_native_checked(path_, parse_session);
            if (backend == "native") return;
            auto kernel = std::make_unique<sl::Kernel>(model);
            use_table_ = backend == "embedded-table";
            // For a wide adaptive projection the 8-edge transpose competes
            // with the outer coefficients in L1. Sharing the scalar radial
            // warp across both passes is faster. Leave the table layout,
            // explicit lane overrides and standalone MD policy unchanged.
            if (!use_table_ && model_->AdaptiveUsesMixBasis() &&
                static_cast<long long>(model.kmax) * model_->OuterKRank() >= 30 &&
                !std::getenv("SUS2_SL_MIX_LANES"))
                kernel->set_mix_lanes_allowed(false);
            if (radial_cache_mb) kernel->set_radial_cache_bytes(*radial_cache_mb << 20);
            kernel->configure_radial(use_table_ ? sl::RadialTableMode::Auto : sl::RadialTableMode::Direct,
                                     0.001, 256u * 1024u * 1024u);
            if (use_table_ && model_->EffectUsesMixBasis()) kernel->enable_radial_blocks();
            kernel_ = std::move(kernel);
        } catch (const std::runtime_error& e) {
            if (backend != "auto" || grouped_update) throw;
            fallback_reason_ = e.what();
        } catch (const std::invalid_argument& e) {
            if (backend != "auto" || grouped_update) throw;
            fallback_reason_ = e.what();
        }
    }

private:
    double geometry(const Array<int>& numbers, const Array<double>& positions,
                    const Array<double>& cell, const Array<bool>& pbc,
                    Configuration& cfg, bool native_types) const {
        // Validate shapes before unchecked access, including empty inputs.
        if (numbers.ndim()!=1 || positions.ndim()!=2 || positions.shape(1)!=3 ||
            numbers.shape(0)!=positions.shape(0) || numbers.shape(0)==0 || numbers.shape(0)>INT_MAX)
            throw std::invalid_argument("expected nonempty numbers[N] and positions[N,3]");
        if (cell.ndim()!=2 || cell.shape(0)!=3 || cell.shape(1)!=3 || pbc.ndim()!=1 || pbc.shape(0)!=3)
            throw std::invalid_argument("expected cell[3,3] and pbc[3]");
        auto num=numbers.unchecked<1>(); auto pos=positions.unchecked<2>();
        auto cel=cell.unchecked<2>(); auto periodic=pbc.unchecked<1>();
        const py::ssize_t n=numbers.shape(0);
        cfg.resize(static_cast<int>(n));
        Matrix3 original;
        int active_count=0;
        Vector3 basis[3];
        for (int a=0; a<3; ++a) {
            Vector3 v;
            for (int b=0; b<3; ++b) {
                check_finite(cel(a,b)); original[a][b]=cel(a,b);
                cfg.lattice[a][b]=periodic(a) ? cel(a,b) : 0.0;
                v[b]=cel(a,b);
            }
            if (periodic(a)) {
                // Gram-Schmidt prevents singular active periodic rows from
                // entering the native neighbor extension loop.
                for (int j=0; j<active_count; ++j) {
                    double dot=0; for(int b=0;b<3;++b) dot+=v[b]*basis[j][b];
                    for(int b=0;b<3;++b) v[b]-=dot*basis[j][b];
                }
                double norm=0; for(int b=0;b<3;++b) norm+=v[b]*v[b];
                norm=std::sqrt(norm);
                if(norm<0.5) throw std::invalid_argument("periodic cell is degenerate or thinner than 0.5 A");
                for(int b=0;b<3;++b) basis[active_count][b]=v[b]/norm;
                ++active_count;
            }
        }
        for (int i=0; i<n; ++i) {
            auto it=types_.find(num(i));
            if(it==types_.end()) throw std::invalid_argument("element is outside the model species mapping");
            cfg.type(i)=it->second;
            if (native_types) { cfg.unique_elems.insert(it->second); cfg.type_num[it->second]++; }
            for(int a=0;a<3;++a) {check_finite(pos(i,a)); cfg.pos(i,a)=pos(i,a);}
        }
        const double volume=std::abs(original.det());
        check_finite(volume);
        return volume;
    }

public:
    py::dict effective_pairs(Array<int> numbers, Array<double> positions,
                             Array<double> cell, Array<bool> pbc) {
        Configuration cfg;
        geometry(numbers, positions, cell, pbc, cfg, true);
        // Reuse the ASE skin and its full image list. No files, EFS call,
        // force derivatives or interpolated radial tables on this path.
        Neighborhoods list;
        const double cutoff=model_->CutOff();
        const double radius=kernel_ ? std::max(cutoff,kernel_->cutoff()) : cutoff;
        list.cutoff=cutoff;
        list.resize(cfg.size());
        for (int i=0;i<cfg.size();++i) {
            auto& site=list[i];
            site.my_type=cfg.type(i);
            site.count=0;
        }
        neighbor_cache_.for_each(cfg,radius,[&](int i,int j,const Vector3& d,double r) {
            if (r>=cutoff) return;
            auto& site=list[i];
            site.inds.push_back(j);
            site.types.push_back(cfg.type(j));
            site.vecs.push_back(d);
            site.dists.push_back(r);
            ++site.count;
        });
        // Ordinary EFS owns ZBL in this binding, so the native evaluation
        // flag is off. Include that same repulsion exactly once here.
        const auto result=model_->CalcEffectivePairs(cfg,list,true);
        const py::ssize_t m=static_cast<py::ssize_t>(result.pairs.size());
        py::array_t<int> i(m),j(m),a(m),b(m),shift({m,py::ssize_t(3)});
        py::array_t<double> dr({m,py::ssize_t(3)}),distance(m),from_i(m),from_j(m),
                            learned(m),repulsion(m),pair(m),reference(cfg.size()),sites(cfg.size());
        // Get writable buffers once. pybind11 checks the writable flag on
        // every mutable_data() call, including zero-copy array views.
        int *ip=i.mutable_data(), *jp=j.mutable_data(), *ta=a.mutable_data(),
            *tb=b.mutable_data(), *images=shift.mutable_data();
        double *vectors=dr.mutable_data(), *r=distance.mutable_data(),
               *u=from_i.mutable_data(), *v=from_j.mutable_data(),
               *ep=learned.mutable_data(), *z=repulsion.mutable_data(),
               *total=pair.mutable_data();
        for (py::ssize_t k=0;k<m;++k) {
            const auto& p=result.pairs[k];
            ip[k]=p.i;
            jp[k]=p.j;
            ta[k]=cfg.type(p.i);
            tb[k]=cfg.type(p.j);
            for (int axis=0;axis<3;++axis) {
                images[3*k+axis]=p.shift[axis];
                vectors[3*k+axis]=p.displacement[axis];
            }
            r[k]=p.distance;
            u[k]=p.from_i;
            v[k]=p.from_j;
            ep[k]=p.learned();
            z[k]=p.zbl;
            total[k]=p.total();
        }
        std::copy(result.one_body.begin(),result.one_body.end(),reference.mutable_data());
        std::copy(result.site_energies.begin(),result.site_energies.end(),sites.mutable_data());
        py::dict out;
        out["i"]=i; out["j"]=j; out["type_i"]=a; out["type_j"]=b;
        out["shift"]=shift; out["displacement"]=dr; out["distance"]=distance;
        out["from_i"]=from_i; out["from_j"]=from_j;
        out["ep_energy"]=learned; out["zbl_energy"]=repulsion; out["pair_energy"]=pair;
        out["one_body"]=reference; out["site_energies"]=sites;
        out["energy"]=result.energy;
        return out;
    }

    py::array_t<double> descriptors(Array<int> numbers, Array<double> positions,
                                    Array<double> cell, Array<bool> pbc) {
        Configuration cfg;
        const bool fast = kernel_ && kernel_->supports_descriptors();
        geometry(numbers, positions, cell, pbc, cfg, !fast);
        py::array_t<double> result({py::ssize_t(cfg.size()), py::ssize_t(model_->descriptor_width())});
        if (fast) evaluate_embedded(cfg, &result, true);
        else {
            const Neighborhoods neighbors(cfg, model_->p_RadialBasis->max_dist);
            model_->descriptors(cfg, neighbors, result.mutable_data(), result.size());
        }
        for (py::ssize_t i = 0; i < result.size(); ++i) check_finite(result.data()[i]);
        return result;
    }

    py::dict calculate(Array<int> numbers, Array<double> positions,
                       Array<double> cell, Array<bool> pbc) {
        return evaluate(numbers,positions,cell,pbc,nullptr);
    }

    py::dict calculate_with_descriptors(Array<int> numbers, Array<double> positions,
                                        Array<double> cell, Array<bool> pbc) {
        if (!kernel_ || !kernel_->supports_descriptors()) {
            // Interpolated E/F must never change the analytic descriptor contract.
            auto out = calculate(numbers,positions,cell,pbc);
            out["descriptors"] = descriptors(numbers,positions,cell,pbc);
            return out;
        }
        py::array_t<double> rows;
        auto out = evaluate(numbers,positions,cell,pbc,&rows);
        for (py::ssize_t i=0; i<rows.size(); ++i) check_finite(rows.data()[i]);
        out["descriptors"] = std::move(rows);
        return out;
    }

private:
    py::dict evaluate(const Array<int>& numbers, const Array<double>& positions,
                      const Array<double>& cell, const Array<bool>& pbc,
                      py::array_t<double>* rows) {
        const auto calculation_start = stamp();
        Configuration cfg;
        const double volume = geometry(numbers, positions, cell, pbc, cfg, !kernel_);
        const py::ssize_t n = cfg.size();
        // Keep the GIL: the engine has mutable caches and process-global
        // diagnostics. Parallel throughput uses independent CPU processes.
        if (rows) *rows=py::array_t<double>({n,py::ssize_t(model_->descriptor_width())});
        if (kernel_) evaluate_embedded(cfg,rows);
        else {
            const auto start = stamp();
            if (model_->HasZBL()) {
                Neighborhoods neighbors(cfg, model_->CutOff());
                model_->CalcEFS(cfg, neighbors);
                const auto& z = model_->ZBL();
                if (neighbors.cutoff >= z.MaxOuterCutoff()) z.AddTo(cfg, neighbors);
                else z.AddTo(cfg);  // repulsion can extend beyond the learned cutoff
            } else {
                model_->CalcEFS(cfg);
            }
            if (profiling_) kernel_seconds_ += elapsed(start);
        }
        check_finite(cfg.energy);
        py::array_t<double> forces({n, py::ssize_t(3)});
        auto f=forces.mutable_unchecked<2>();
        for(int i=0;i<n;++i) for(int a=0;a<3;++a) {check_finite(cfg.force(i,a)); f(i,a)=cfg.force(i,a);}
        py::array_t<double> virial({py::ssize_t(3),py::ssize_t(3)});
        auto v=virial.mutable_unchecked<2>();
        for(int a=0;a<3;++a) for(int b=0;b<3;++b) {check_finite(cfg.stresses[a][b]); v(a,b)=cfg.stresses[a][b];}
        py::dict out;
        out["energy"]=cfg.energy; out["forces"]=forces; out["virial"]=virial;
        out["volume"]=volume; out["stress"]=py::none();
        if(volume>1e-6) {
            py::array_t<double> stress(6); auto s=stress.mutable_unchecked<1>();
            const int aa[6]={0,1,2,1,0,0}, bb[6]={0,1,2,2,2,1};
            for(int k=0;k<6;++k) {s(k)=-v(aa[k],bb[k])/volume; check_finite(s(k));}
            out["stress"]=stress;
        }
        if (profiling_) {
            ++calls_;
            total_seconds_ += elapsed(calculation_start);
        }
        return out;
    }

public:
    void set_profiling(bool enabled) {
        profiling_ = enabled;
        if (kernel_) kernel_->configure_profile(enabled);
        calls_ = rebuilds_ = reuses_ = 0;
        neighbor_seconds_ = kernel_seconds_ = total_seconds_ = 0;
        inner_seconds_=projection_seconds_=readout_seconds_=pullback_seconds_=finish_seconds_=0;
    }

    py::dict profile() const {
        py::dict p;
        p["enabled"] = profiling_;
        p["calls"] = calls_;
        p["neighbor_rebuilds"] = rebuilds_;
        p["neighbor_reuses"] = reuses_;
        p["neighbor_seconds"] = neighbor_seconds_;
        p["kernel_seconds"] = kernel_seconds_;
        if (kernel_) {
            p["inner_seconds"]=inner_seconds_;
            p["projection_seconds"]=projection_seconds_;
            p["readout_seconds"]=readout_seconds_;
            p["pullback_seconds"]=pullback_seconds_;
            p["finish_seconds"]=finish_seconds_;
        }
        p["total_seconds"] = total_seconds_;
        return p;
    }

    py::dict metadata() const {
        py::dict d;
        d["model_path"]=path_; d["atomic_numbers"]=species_;
        d["model_version"]=version_;
        d["effective_pair_backend"]="native-analytic";
        d["descriptor_count"]=model_->descriptor_width();
        d["descriptor_backend"]=kernel_ && kernel_->supports_descriptors() ? "embedded" : "native";
        d["single_pass_descriptors"]=kernel_ && kernel_->supports_descriptors();
        d["packed_site_graph"]=kernel_ && kernel_->has_site_graph();
        d["batched_wbn"]=kernel_ && kernel_->has_site_batch();
        d["outer_descriptor_count"]=model_->alpha_scalar_moments;
        d["source_revision"]=SUPERLINEAR_SOURCE_REVISION;
#ifdef PYSUPERLINEAR_TARGET_AVX2
        d["cpu_target"]="avx2-fma";
#else
        d["cpu_target"]="generic";
#endif
        d["zbl_radius_table"]=zbl_table_;
        if (model_->HasZBL()) {
            d["zbl_max_outer"]=model_->ZBL().MaxOuterCutoff();
            if (model_->ZBL().TypewiseCutoffEnabled())
                d["zbl_typewise_cutoff_factor"]=model_->ZBL().TypewiseCutoffFactor();
        }
        d["precision"]="float64"; d["backend"]=kernel_ ? "superlinear-embedded-in-process" : "superlinear-cpp-in-process";
        d["radial_cache_mb"]=kernel_ ? kernel_->radial_cache_bytes() >> 20 : 0;
        d["blocked_kernel"]=kernel_ && kernel_->uses_blocked_kernel();
        d["mix_lanes"]=kernel_ && kernel_->uses_mix_lanes();
        d["batch_blas_active"]=kernel_ && kernel_->batch_blas_active();
        d["cross_batch_active"]=kernel_ && kernel_->cross_batch_active();
        d["radial_evaluation"]=use_table_ ? "table" : "direct";
        if (!fallback_reason_.empty()) d["backend_fallback_reason"]=fallback_reason_;
        d["is_sh_potential"]=model_->IsSHPotential();
        d["species_count"]=model_->species_count; d["cutoff"]=model_->HasZBL() ? std::max(model_->CutOff(), model_->ZBL().MaxOuterCutoff()) : model_->CutOff();
        d["radial_cutoff"]=model_->p_RadialBasis->max_dist;
        d["angular_cutoff"]=model_->p_RadialBasis->angular_max_dist;
        // L stores the angular-order count; K_ is the number of warp blocks,
        // which is NOT the radial channel count for L/LK/pair sharing.
        d["L"]=model_->L-1;
        d["K"]=model_->L > 0 ? model_->radial_func_count/model_->L : 0;
        d["scaling_map"]=model_->ScalingMap();
        d["coefficient_count"]=model_->CoeffCount();
        d["basis_size"]=model_->p_RadialBasis->rb_size;
        d["basis_type"]=model_->p_RadialBasis->GetRBTypeString();
        d["gate_rank"]=model_->TwoLayerGateKRank(); d["outer_rank"]=model_->OuterKRank();
        const auto layout=model_->AttentionLayout();
        d["site_mode"]=layout.mode.empty() ? "none" : layout.mode;
        d["site_only_wbn"]=model_->SiteOnlyWBN();
        d["wbn_cross"]=layout.wbn_cross;
        d["outer_graph_channels"]=model_->OuterGraphChannels();
        d["attention_weight_count"]=layout.count();
        d["transport_weight_count"]=layout.turn_size;
        d["wbn_weight_count"]=layout.pair_size;
        d["trilinear_weight_count"]=layout.trilinear ? layout.wbn_size-layout.pair_size : 0;
        d["so2_m_max"]=layout.sides ? (layout.min_frequency ? model_->L-1 : 1) : 0;
        d["readout"]=model_->ReadoutMode(); d["joint"]=model_->JointReadoutEnabled();
        d["adaptive_radial"]=model_->OuterUsesAdaptiveRadialCoefficients();
        d["projection"]=model_->AdaptiveRadialProjection();
        d["shared_n_rank"]=model_->AdaptiveRadialSharedNRank();
        d["activation"]=model_->AdaptiveRadialActivation();
        d["amplitude_mode"]=model_->AdaptiveRadialAmplitudeMode();
        d["directional_gate_l_max"]=model_->DirectionalGateLMax();
        d["directional_channels_cross"]=model_->DirectionalChannelsCross();
        d["directional_gate_limits"]=model_->DirectionalGateLimits();
        d["directional_channel_width"]=model_->DirectionalChannelWidth();
        d["effect_gate_projection"]=model_->EffectGateProjection();
        d["directional_gate_transverse"]=model_->DirectionalGateTransverse();
        d["directional_gate_cross"]=model_->DirectionalGateCross();
        d["directional_gate_joint"]=model_->DirectionalGateJoint();
        d["directional_gate_azimuth"]=model_->DirectionalGateAzimuth();
        d["directional_gate_weight_count"]=model_->DirectionalGateWeightCount();
        d["tensor_message_lmax"]=model_->TensorMessageLMax();
        d["outer_coupling"]=model_->outer_channel_mode()=="grouped-cross" ? "grouped-cross"
            : (model_->OuterUsesSameChannelGraph() ? "diagonal" : "cross");
        d["outer_channel_block_size"]=model_->outer_block_size();
        d["coordination_enabled"]=model_->TwoLayerGateEnabled();
        if (use_table_) {
            const auto stats = kernel_->radial_stats();
            py::dict table;
            table["blocks"] = stats.tables;
            table["bytes"] = stats.bytes;
            table["hits"] = stats.hits;
            table["direct_fallbacks"] = stats.direct_fallbacks;
            table["memory_fallbacks"] = stats.memory_fallbacks;
            table["validation_fallbacks"] = stats.invalid_fallbacks;
            d["radial_table_stats"] = table;
        }
        d["mix_basis"]=model_->EffectUsesMixBasis();
        d["family"]=model_->OuterUsesAdaptiveRadialCoefficients() ? "adaptive"
            : (model_->TwoLayerGateEnabled() ? "effect" : "static");
        d["kind"]=model_->OuterUsesAdaptiveRadialCoefficients() ? "coordination-adaptive"
            : (model_->OuterUsesPureRadialMatrix() ? "pure-matrix"
               : (model_->TwoLayerGateEnabled() ? "coordination-effect" : "static-radial"));
        return d;
    }
};

PYBIND11_MODULE(_core, m) {
    m.doc()="Persistent superlinear C++ inference for ASE; no subprocess or CFG I/O";
    py::register_exception_translator([](std::exception_ptr p) {
        try { if(p) std::rethrow_exception(p); }
        catch(const MlipException& e) { PyErr_SetString(PyExc_RuntimeError,e.What()); }
    });
    py::class_<SuperlinearModel>(m,"SuperlinearModel")
        .def(py::init<const std::string&,const std::vector<int>&,const std::string&,std::optional<std::size_t>>(),
             py::arg("model"),py::arg("atomic_numbers"),py::arg("backend")="auto",
             py::kw_only(),py::arg("radial_cache_mb")=py::none())
        .def("calculate",&SuperlinearModel::calculate,py::arg("numbers"),py::arg("positions"),py::arg("cell"),py::arg("pbc"))
        .def("calculate_with_descriptors",&SuperlinearModel::calculate_with_descriptors,
             py::arg("numbers"),py::arg("positions"),py::arg("cell"),py::arg("pbc"),
             "Energy, forces, virial, stress and raw per-atom descriptors for the same frame.")
        .def("effective_pairs",&SuperlinearModel::effective_pairs,
             py::arg("numbers"),py::arg("positions"),py::arg("cell"),py::arg("pbc"),
             "Return both site contributions, translation and ZBL for each physical image pair.")
        .def("descriptors",&SuperlinearModel::descriptors,py::arg("numbers"),py::arg("positions"),py::arg("cell"),py::arg("pbc"),
             "Per-atom raw descriptor rows, in native calc-descriptors column order.")
        .def("set_profiling",&SuperlinearModel::set_profiling, py::arg("enabled"))
        .def_property_readonly("profile",&SuperlinearModel::profile)
        .def_property_readonly("metadata",&SuperlinearModel::metadata);
}
