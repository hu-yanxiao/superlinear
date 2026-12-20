// Compare each native prediction with the learned part plus one ZBL sum.
#include "dev_src/mtpr.h"
#ifdef MLIP_MPI
#include <mpi.h>
#endif
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void close(double actual, double expected, const char* field)
{
    if (!std::isfinite(actual) || !std::isfinite(expected)
        || std::abs(actual - expected) > 1.e-10 * (1. + std::abs(expected))) {
        std::cerr << field << " got " << actual << " expected " << expected << '\n';
        throw std::runtime_error("incorrect native ZBL contribution");
    }
}

void check_efs(const Configuration& got, const Configuration& expected)
{
    close(got.energy, expected.energy, "EFS energy");
    if (!got.has_energy() || !got.has_forces() || !got.has_stresses())
        throw std::runtime_error("missing EFS fields");
    for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < got.size(); ++i)
            close(got.force(i,a), expected.force(i,a), "force");
        for (int b = 0; b < 3; ++b)
            close(got.stresses[a][b], expected.stresses[a][b], "virial");
    }
}

void check(MLMTPR& model, const Configuration& input)
{
    const Neighborhoods graph(input, model.CutOff());
    model.SetZBLEvaluationEnabled(false);
    Configuration learned(input);
    model.CalcEFS(learned);
    Configuration total(learned);
    model.ZBL().AddTo(total);
    if (!(total.energy > learned.energy))
        throw std::runtime_error("fixture must include a repulsive contact");

    // Exercise the same on/off/on transition as residual training and reporting.
    for (bool enabled : {true, false, true}) {
        model.SetZBLEvaluationEnabled(enabled);
        const auto& expected = enabled ? total : learned;
        Configuration efs(input), cached(input), energy(input), sites(input);
        model.CalcEFS(efs);
        model.CalcEFS(cached, graph);
        check_efs(efs, expected);
        check_efs(cached, expected);
        model.CalcEnergyAndSiteEnergies(sites, graph);
        close(sites.energy, expected.energy, "site total");
        model.CalcE(energy);
        close(energy.energy, expected.energy, "CalcE");
        // CalcE must leave pre-existing force and virial labels unchanged.
        Configuration labelled(learned);
        model.CalcE(labelled);
        close(labelled.energy, expected.energy, "labelled CalcE");
        labelled.energy = learned.energy;
        check_efs(labelled, learned);
    }
}
}

int main(int argc, char** argv)
{
    if (argc < 3) return 2; // geometry.cfg model.sus2 [more two-species models ...]
#ifdef MLIP_MPI
    MPI_Init(&argc, &argv);
#endif
    int status = 0;
    try {
        std::ifstream file(argv[1]);
        Configuration input;
        if (!input.Load(file) || input.size() < 2)
            throw std::runtime_error("expected a two-species geometry");
        for (int i = 2; i < argc; ++i) {
            std::cout << "checking " << argv[i] << std::endl;
            MLMTPR model(argv[i]);
            if (!model.HasZBL()) model.ConfigureZBL({6,8}, 0., 1.4, true, 1.);
            const auto& z = model.ZBL();
            const auto& ids = z.AtomicNumbers();
            const double cutoff = z.TypewiseCutoffEnabled()
                ? ZBLTypewiseOuterCutoff(ids.at(input.type(0)), ids.at(input.type(1)),
                                         z.OuterCutoff(), z.TypewiseCutoffFactor(), z.RadiusTable())
                : z.OuterCutoff();
            input.pos(1) = input.pos(0);
            input.pos(1,0) += std::min(.7, .8 * cutoff);
            check(model, input);
            // The model's graph is too short for this fixed cutoff.
            model.ConfigureZBL({6,8}, .7, model.CutOff() + .5, false, .7);
            check(model, input);
        }
    } catch (const MlipException& e) {
        std::cerr << e.What() << '\n';
        status = 1;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        status = 1;
    }
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return status;
}
