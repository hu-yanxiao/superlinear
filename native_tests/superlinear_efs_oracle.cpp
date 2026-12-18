// Independent oracle for interfaces/lammps/tests. Link with a frozen native
// build's objects except its CLI entrypoint. No embedded or GPU kernel code.
#include "dev_src/mtpr.h"
#ifdef MLIP_MPI
#include <mpi.h>
#endif
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
namespace {
void write_record(const char* model, const char* path) {
    MLMTPR m(model);
    Configuration c;
    std::ifstream f(path);
    if (!c.Load(f) || !c.size()) throw std::runtime_error("invalid geometry");
    m.CalcEFS(c);
    // The old static EFS path only wrote the first two site energies.
    // Its independent energy-only path computes the entire decomposition.
    auto sites=c;
    m.CalcEnergyAndSiteEnergies(sites);
    if (sites.cal_se.size()!=static_cast<size_t>(c.size()))
        throw std::runtime_error("native evaluation did not return site energies");
    // Native cal_se contains the learned decomposition only. LAMMPS
    // pe/atom also assigns half of every ZBL pair to each endpoint.
    if (m.HasZBL() && m.ZBLEvaluationEnabled()) {
        const auto& z=m.ZBL();
        const auto& ids=z.AtomicNumbers();
        std::vector<double> inner,outer,outer_sq;
        FillZBLPairCutoffTables(ids,z.InnerCutoff(),z.OuterCutoff(),
            z.TypewiseCutoffEnabled(),z.TypewiseCutoffFactor(),inner,outer,outer_sq,z.RadiusTable());
        const Neighborhoods graph(c,z.MaxOuterCutoff());
        for (int i=0;i<c.size();++i) {
            const auto& nb=graph[i];
            for (int a=0;a<nb.count;++a) {
                int u=c.type(i), v=c.type(nb.inds[a]);
                const size_t ij=u*ids.size()+v;
                if (nb.dists[a]<outer.at(ij))
                    sites.cal_se[i]+=.5*ComputeZBLPair(ids.at(u),ids.at(v),nb.dists[a],
                                                      inner[ij],outer[ij]).energy;
            }
        }
    }
    std::cout<<std::setprecision(17)<<"NATIVE_EFS_JSON {\"energy\":"<<c.energy<<",\"forces\":[";
    for(int i=0;i<c.size();++i)
        std::cout<<(i?",[":"[")<<c.force(i,0)<<','<<c.force(i,1)<<','<<c.force(i,2)<<']';
    std::cout<<"],\"virial\":[";
    for(int i=0;i<3;++i)
        std::cout<<(i?",[":"[")<<c.stresses[i][0]<<','<<c.stresses[i][1]<<','<<c.stresses[i][2]<<']';
    std::cout<<"],\"site_energies\":[";
    for(int i=0;i<c.size();++i) std::cout<<(i?",":"")<<sites.cal_se[i];
    std::cout<<"]}"<<std::endl;
}
}
int main(int argc,char** argv) {
    if(argc!=4 || std::string(argv[1])!="eval-efs") return 2;
#ifdef MLIP_MPI
    MPI_Init(&argc,&argv);
#endif
    int rc=0;
    try { write_record(argv[2],argv[3]); }
    catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; rc=1; }
#ifdef MLIP_MPI
    MPI_Finalize();
#endif
    return rc;
}
