"""Extend an untrained Effect template without changing any common parameters."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess


def fields(lines):
    out = {}
    for line in lines:
        name, sep, value = line.partition("=")
        if sep:
            key = name.strip()
            if key in out:
                raise ValueError("duplicate " + key)
            out[key] = value.strip()
    return out


def initialize(binary, source, output, mode):
    original = source.read_text().splitlines()
    a = fields(original)
    if (a["version"] not in ("1.24.0", "1.12.0") or
            a["outer_channel_mode"] != "same-channel" or a["outer_radial_mode"] != "effect-mix-basis" or
            {"moment_coeffs", "species_coeffs", "sl_attention_weights"} & a.keys()):
        raise ValueError("expected an untrained same-channel 1.12.0 or 1.24.0 Effect template")
    names = {"l-max": "sh_l_max", "k-max": "sh_k_max", "cutoff": "max_dist",
             "min-dist": "min_dist", "scaling-map": "scaling_map",
             "radial-basis-size": "radial_basis_size", "radial-basis-type": "radial_basis_type",
             "readout-mode": "readout_mode", "two-layer-gate-mode": "two_layer_gate_mode",
             "two-layer-gate-radial-mode": "two_layer_gate_radial_mode",
             "two-layer-gate-k-rank": "two_layer_gate_k_rank",
             "two-layer-gate-body-order": "two_layer_gate_body_order_max",
             "two-layer-gate-factor-pruning": "two_layer_gate_factor_pruning",
             "body-order": "sh_body_order", "body-l-max": "sh_body_l_max"}
    if a["version"] == "1.24.0":
        names["directional-limits"] = "directional_gate_limits"
    args = ["--elements=B", "--two-layer-gate", "--effect-radial-layout=mix-basis",
            "--effect-lab=" + mode, "--sh-factor-pruning=same-k", "--outer-k-rank=" + a.get("outer_k_rank", "1")]
    args += ["--" + name + "=" + a[key].strip("{}").replace(" ", "") for name, key in names.items()]
    if "directional-limits" in names:
        args.append("--directional-channels=cross")
    with TemporaryDirectory(dir=output.parent) as d:
        temp = Path(d) / "graph.sus2"
        subprocess.run([str(binary), "init-sh", str(temp)] + args, check=True)
        b = fields(temp.read_text().splitlines())
    # Keep every original radial, species and gate field. Only transplant
    # graph metadata after proving the donor's gate prefix is identical.
    for key in ("alpha_index_basic", "outer_k_rank1_basic_begin", "outer_k_rank1_product_begin",
                "two_layer_gate_scalar_moment_indices", "two_layer_gate_scalar_body_orders"):
        if a[key] != b[key]:
            raise ValueError("graph layout changed: " + key)
    split = int(a["outer_k_rank1_product_begin"])
    if a["sh_products"].split("},")[:split] != b["sh_products"].split("},")[:split]:
        raise ValueError("different inner graph")
    keys = ("alpha_moments_count", "sh_product_count", "sh_products", "alpha_scalar_moments",
            "alpha_moment_mapping", "sh_scalar_info_count", "sh_scalar_info", "outer_k_rank1_basic_count")
    if mode == "wbn" and any(a[key] != b[key] for key in keys):
        raise ValueError("WBN must preserve the original graph exactly")
    after = "directional_gate_weights" if a["version"] == "1.24.0" else "two_layer_gate_radial_mixing_coeffs"
    lines = []
    for line in original:
        key = line.partition("=")[0].strip()
        lines.append(key + " = " + b[key] if key in keys or key == "version" else line)
        if key == after:
            lines.append("sl_attention_weights = " + b["sl_attention_weights"])
    c = fields(lines)
    if c.get("sl_attention_weights") != b["sl_attention_weights"]:
        raise ValueError("missing attention section")
    with output.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print(mode, "scalars", c["alpha_scalar_moments"], "products", c["sh_product_count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("wbn", "wbncross"))
    args = parser.parse_args()
    initialize(args.binary.resolve(), args.input, args.output, args.mode)
