"""Run with the matching 1.13 sus2shpt package on PYTHONPATH.

Usage: python kokkos_adaptive_mix_oracle.py NATIVE_MLP KOKKOS_PARITY OUTPUT_DIR
The five atoms match kokkos_kernel_parity.cpp. All three evaluators consume the
same exported model. The harness additionally compares against embedded CPU,
partitions, dense environments, resident tables and exact zero-budget fallback.
"""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
from sus2shpt.init_sh import SHInitOptions, build_initial_sh_model
from sus2shpt.io.cfg import AtomRecord, Configuration, write_cfg
from sus2shpt.io.mtp import save_mtp_model
from sus2shpt.model.sus2_sh import SUS2SHPyTorch
from sus2shpt.parity.cpp_oracle import run_cpp_calc_efs


def components(energy, forces, stress):
    stress = np.asarray(stress)
    return np.r_[float(energy), np.asarray(forces).ravel(),
                 stress[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]]


def run_case(directory, native, harness, projection, warp, rank):
    directory.mkdir(parents=True, exist_ok=True)
    options = SHInitOptions(
        species_count=2, k_max=2, l_max=2, radial_basis_size=4, outer_k_rank=3,
        body_order=3, two_layer_gate_k_rank=3, two_layer_gate_body_order=3,
        two_layer_gate=True, two_layer_gate_mode="mu-scalar-full",
        two_layer_gate_shared_radial=True, factor_pruning="same-k",
        two_layer_gate_factor_pruning="q-total", scaling_map=warp, cutoff=4.0,
        min_dist=.65, angular_cutoff=2., effect_radial_layout="mix-basis",
        superlinear_mode="radial-coefficient-gate", init_params="random", seed=407,
        adaptive_radial_amplitude_mode="species", adaptive_radial_activation="tanh",
        adaptive_radial_projection=projection, adaptive_radial_shared_n_rank=rank,
    )
    model = SUS2SHPyTorch(build_initial_sh_model(options))
    generator = torch.Generator().manual_seed(296)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "scal_coeffs" not in name:
                param.uniform_(-.45, .65, generator=generator)
    xyz = ((0,0,0),(1.7,.3,.2),(.2,1.9,.5),(1.5,1.8,.9),(.5,.6,2.1))
    atoms = tuple(AtomRecord(i+1, i%2, np.array(x, dtype=float)) for i,x in enumerate(xyz))
    cfg = Configuration(5, np.eye(3)*16., atoms)
    model_file, cfg_file = directory/"model.sus2", directory/"atoms.cfg"
    save_mtp_model(model.to_mtp_model(), model_file)
    write_cfg(cfg_file, [cfg])
    pt = model.forward_configuration(cfg, compute_forces=True, compute_stress=True)
    expected = components(pt.energy.detach(), pt.forces.detach(), pt.stress.detach())
    result = run_cpp_calc_efs(native, model_file, cfg_file, directory, lossless=True).configurations[0]
    np.testing.assert_allclose(components(result.energy,[a.force for a in result.atoms],result.stress),
                               expected, rtol=2e-9, atol=2e-10)
    for mode in ("direct", "table"):
        completed = subprocess.run([str(harness),str(model_file),mode], check=True,
            env=dict(os.environ, SUS2_TEST_EMIT_EFS="1", SUS2_TEST_REQUIRE_MIX_TABLE_HITS="1"),
            capture_output=True, text=True)
        (directory/f"kokkos-{mode}.log").write_text(completed.stdout)
        line, = (line for line in completed.stdout.splitlines() if line.startswith("KOKKOS_EFS "))
        measured = np.array([float(token) for token in line.split()[1:]])
        np.testing.assert_allclose(measured, expected, rtol=2e-8, atol=2e-9)
        print(projection, mode, "maximum absolute difference", np.max(abs(measured-expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("harness", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for mode, warp, rank in (("full","K",1),("shared-o","LK",1),("shared-n","K",2)):
        run_case(args.output.resolve()/mode, args.native.resolve(strict=True),
                 args.harness.resolve(strict=True), mode, warp, rank)
