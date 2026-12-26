// Link as a native test without the CLI entry point. Usage: TEST MODEL CFG
// Use a small model with an ordinary linear head and E/F/virial labels.
#include "dev_src/mtpr_trainer.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#ifdef MLIP_MPI
#include <mpi.h>
#endif

static int Check(const char* model, const char* data)
{
    MLMTPR direct(model), explicit_clear(model);
    MTPR_trainer a(&direct, 1., .1, .01), b(&explicit_clear, 1., .1, .01);
    std::ifstream input(data);
    Configuration frame;
    if (!frame.Load(input) || !frame.size()) return 2;
    for (int iteration = 0; iteration < 2; ++iteration) {
        if (iteration) a.ClearSLAE();
        b.ClearSLAE();
        // A tiny frame yields an underdetermined system. Request both
        // orientations. The solve must always keep its reference order.
        setenv("SUS2_SL_HEAD_JVP", "1", 1);
        a.AddToSLAE(frame);
        setenv("SUS2_SL_HEAD_JVP", "0", 1);
        b.AddToSLAE(frame);
        unsetenv("SUS2_SL_HEAD_JVP");
        a.SolveSLAE();
        b.SolveSLAE();
        for (int i = 0; i < direct.CoeffCount(); ++i) {
            const double x = direct.Coeff()[i], y = explicit_clear.Coeff()[i];
            if (!std::isfinite(x) || !std::isfinite(y) ||
                std::abs(x - y) > 1.e-10 * (1. + std::abs(x))) {
                std::cerr << "Linear equation mismatch at " << i << " " << x << " " << y << std::endl;
                return 3;
            }
        }
    }
    std::cout << "PASS lazy initialization and reuse" << std::endl;
    return 0;
}

int main(int argc, char** argv)
{
#ifdef MLIP_MPI
    MPI_Init(&argc, &argv);
#endif
    int result = argc == 3 ? Check(argv[1], argv[2]) : 1;
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return result;
}
