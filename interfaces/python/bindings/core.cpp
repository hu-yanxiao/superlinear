// Python glue only: all model mathematics remain in the audited C++ engine.
// Layout/API patterned after PySUS2SH's bindings/pysus2sh_core.cpp.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <chrono>
#include <climits>
#include <fstream>
#include <memory>
#include <algorithm>
#include "src/neighborhoods.h"
#include <stdexcept>
#include <unordered_map>
#include "dev_src/mtpr.h"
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
    std::unique_ptr<MLMTPR> model_;
    std::unique_ptr<sl::Kernel> kernel_;
    ase_geometry::NeighborCache neighbor_cache_;
    std::vector<sl::Edge> edges_;
    std::vector<int> atom_types_;
    std::string fallback_reason_;
    bool use_table_ = false;
    std::string zbl_table_ = "off";

    using Clock = std::chrono::steady_clock;
    bool profiling_ = false;
    std::size_t calls_ = 0, rebuilds_ = 0, reuses_ = 0;
    double neighbor_seconds_ = 0, kernel_seconds_ = 0, total_seconds_ = 0;
    Clock::time_point stamp() const {
        return profiling_ ? Clock::now() : Clock::time_point{};
    }
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now()-start).count();
    }

    void evaluate_embedded(Configuration& cfg) {
        const auto geometry_start = stamp();
        edges_.clear();
        const bool reused = neighbor_cache_.for_each(cfg, kernel_->cutoff(), [&](int i, int j, const Vector3& d, double) {
            edges_.push_back({i, j, {d[0], d[1], d[2]}});
        });
        const int count = cfg.size();
        atom_types_.resize(count);
        for (int i = 0; i < count; ++i) atom_types_[i] = cfg.type(i);
        if (profiling_) {
            neighbor_seconds_ += elapsed(geometry_start);
            if (reused) ++reuses_; else ++rebuilds_;
        }
        const auto kernel_start = stamp();
        kernel_->begin(count, count, atom_types_, edges_);
        kernel_->outer();
        const auto& result = kernel_->finish();
        if (profiling_) kernel_seconds_ += elapsed(kernel_start);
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
    SuperlinearModel(const std::string& path, const std::vector<int>& species, const std::string& backend)
        : path_(path), species_(species) {
        if (species.empty()) throw std::invalid_argument("explicit species mapping is required");
        for (size_t i=0; i<species.size(); ++i) {
            if (species[i]<1 || species[i]>118 || !types_.emplace(species[i], i).second)
                throw std::invalid_argument("invalid or duplicate atomic number in species mapping");
        }
        // Keep the safety check outside the embedded-to-native fallback.
        // Otherwise a bad marker or a species permutation can go unnoticed.
        sus2_zbl_md::Section zbl;
        {
            std::ifstream input(path);
            if (!input) throw std::invalid_argument("cannot read superlinear potential");
            std::string line;
            while (std::getline(input, line)) zbl.line(line);
            if (input.bad()) throw std::runtime_error("error reading superlinear potential");
        }
        const auto md = sus2_zbl_md::parse(zbl.fields, static_cast<int>(species.size()));
        if (md.enabled && md.z != species)
            throw std::invalid_argument("species order disagrees with ZBL atomic numbers");
        model_.reset(new MLMTPR(path));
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
        const bool effect_mix = model_->EffectUsesMixBasis() && !model_->AdaptiveUsesMixBasis();
        const bool directional = model_->DirectionalGateLMax() > 0;
        if (backend == "native" || (backend == "auto" && !effect_mix && !directional)) return;
        if ((backend == "embedded-table") && !effect_mix && !directional)
            throw std::invalid_argument("embedded-table requires an Effect or directional Adaptive mix-basis model");
        // The native reader has already validated this model. Keep its evaluator for
        // features that the inference-only kernel cannot parse (e.g. a newer warp).
        try {
            sl::Model model;
            model.load(path_);
            auto kernel = std::make_unique<sl::Kernel>(model);
            use_table_ = backend == "embedded-table";
            kernel->configure_radial(use_table_ ? sl::RadialTableMode::Auto : sl::RadialTableMode::Direct,
                                     0.001, 256u * 1024u * 1024u);
            if (use_table_) kernel->enable_radial_blocks();
            kernel_ = std::move(kernel);
        } catch (const std::runtime_error& e) {
            if (backend != "auto") throw;
            fallback_reason_ = e.what();
        } catch (const std::invalid_argument& e) {
            if (backend != "auto") throw;
            fallback_reason_ = e.what();
        }
    }

    py::dict calculate(Array<int> numbers, Array<double> positions,
                       Array<double> cell, Array<bool> pbc) {
        const auto calculation_start = stamp();
        // Validate shapes before unchecked access, including empty inputs.
        if (numbers.ndim()!=1 || positions.ndim()!=2 || positions.shape(1)!=3 ||
            numbers.shape(0)!=positions.shape(0) || numbers.shape(0)==0 || numbers.shape(0)>INT_MAX)
            throw std::invalid_argument("expected nonempty numbers[N] and positions[N,3]");
        if (cell.ndim()!=2 || cell.shape(0)!=3 || cell.shape(1)!=3 || pbc.ndim()!=1 || pbc.shape(0)!=3)
            throw std::invalid_argument("expected cell[3,3] and pbc[3]");
        auto num=numbers.unchecked<1>(); auto pos=positions.unchecked<2>();
        auto cel=cell.unchecked<2>(); auto periodic=pbc.unchecked<1>();
        const py::ssize_t n=numbers.shape(0);
        Configuration cfg;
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
            if (!kernel_) { cfg.unique_elems.insert(it->second); cfg.type_num[it->second]++; }
            for(int a=0;a<3;++a) {check_finite(pos(i,a)); cfg.pos(i,a)=pos(i,a);}
        }
        // Keep the GIL: the engine has mutable caches and process-global
        // diagnostics. Parallel throughput uses independent CPU processes.
        if (kernel_) evaluate_embedded(cfg);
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
        double volume=std::abs(original.det());
        check_finite(volume);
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

    void set_profiling(bool enabled) {
        profiling_ = enabled;
        calls_ = rebuilds_ = reuses_ = 0;
        neighbor_seconds_ = kernel_seconds_ = total_seconds_ = 0;
    }

    py::dict profile() const {
        py::dict p;
        p["enabled"] = profiling_;
        p["calls"] = calls_;
        p["neighbor_rebuilds"] = rebuilds_;
        p["neighbor_reuses"] = reuses_;
        p["neighbor_seconds"] = neighbor_seconds_;
        p["kernel_seconds"] = kernel_seconds_;
        p["total_seconds"] = total_seconds_;
        return p;
    }

    py::dict metadata() const {
        py::dict d;
        d["model_path"]=path_; d["atomic_numbers"]=species_;
        d["source_revision"]=SUPERLINEAR_SOURCE_REVISION;
        d["zbl_radius_table"]=zbl_table_;
        if (model_->HasZBL()) {
            d["zbl_max_outer"]=model_->ZBL().MaxOuterCutoff();
            if (model_->ZBL().TypewiseCutoffEnabled())
                d["zbl_typewise_cutoff_factor"]=model_->ZBL().TypewiseCutoffFactor();
        }
        d["precision"]="float64"; d["backend"]=kernel_ ? "superlinear-embedded-in-process" : "superlinear-cpp-in-process";
        d["blocked_kernel"]=kernel_ && kernel_->uses_blocked_kernel();
        d["batch_blas_active"]=kernel_ && kernel_->batch_blas_active();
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
        d["readout"]=model_->ReadoutMode(); d["joint"]=model_->JointReadoutEnabled();
        d["adaptive_radial"]=model_->OuterUsesAdaptiveRadialCoefficients();
        d["projection"]=model_->AdaptiveRadialProjection();
        d["shared_n_rank"]=model_->AdaptiveRadialSharedNRank();
        d["activation"]=model_->AdaptiveRadialActivation();
        d["amplitude_mode"]=model_->AdaptiveRadialAmplitudeMode();
        d["directional_gate_l_max"]=model_->DirectionalGateLMax();
        d["directional_gate_transverse"]=model_->DirectionalGateTransverse();
        d["directional_gate_cross"]=model_->DirectionalGateCross();
        d["directional_gate_joint"]=model_->DirectionalGateJoint();
        d["directional_gate_azimuth"]=model_->DirectionalGateAzimuth();
        d["directional_gate_weight_count"]=model_->DirectionalGateWeightCount();
        d["tensor_message_lmax"]=model_->TensorMessageLMax();
        d["outer_coupling"]=model_->OuterUsesSameChannelGraph() ? "diagonal" : "cross";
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
        .def(py::init<const std::string&,const std::vector<int>&,const std::string&>(),py::arg("model"),py::arg("atomic_numbers"),py::arg("backend")="auto")
        .def("calculate",&SuperlinearModel::calculate,py::arg("numbers"),py::arg("positions"),py::arg("cell"),py::arg("pbc"))
        .def("set_profiling",&SuperlinearModel::set_profiling, py::arg("enabled"))
        .def_property_readonly("profile",&SuperlinearModel::profile)
        .def_property_readonly("metadata",&SuperlinearModel::metadata);
}
