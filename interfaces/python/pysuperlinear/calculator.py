from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes, equal
from ase.data import atomic_numbers

from ._core import SuperlinearModel

_KNOWN_CHANGES = frozenset(("positions", "numbers", "cell", "pbc",
                            "initial_charges", "initial_magmoms"))
_FAST_STATE = _KNOWN_CHANGES == frozenset(all_changes)


class SuperlinearCalculator(Calculator):
    """Persistent float64 C++ model with explicit type-index species order.

    Independent CPU processes should each own their calculator. No external
    process, temporary CFG, model reload, or gradient approximation is used.
    A calculator is not safe to share between concurrent ASE calculations.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, species, *, backend="auto", radial_cache_mb=None, **kwargs):
        super().__init__(**kwargs)
        self.model_path = str(Path(model).expanduser().resolve(strict=True))
        if isinstance(species, str):
            raise ValueError("species must be a sequence of chemical symbols in full model type order")
        self.species = tuple(species)
        if not self.species or not all(isinstance(s, str) for s in self.species):
            raise ValueError("species must contain chemical symbols in full model type order")
        if len(set(self.species)) != len(self.species):
            raise ValueError("species must be nonempty and unique, in exact model type order")
        try:
            numbers = [atomic_numbers[s] for s in self.species]
        except KeyError as exc:
            raise ValueError(f"unknown chemical symbol: {exc.args[0]}") from exc
        if radial_cache_mb is not None:
            if (isinstance(radial_cache_mb, (bool, np.bool_))
                    or not isinstance(radial_cache_mb, (int, np.integer))
                    or not 0 <= int(radial_cache_mb) <= int(np.iinfo(np.uintp).max) >> 20):
                raise ValueError("radial_cache_mb must be a nonnegative integer MiB budget")
            radial_cache_mb = int(radial_cache_mb)
        self.model = SuperlinearModel(self.model_path, numbers, backend, radial_cache_mb=radial_cache_mb)
        self.calls = 0
        self._checked_lattice = None

    @property
    def metadata(self):
        return {**dict(self.model.metadata), "species": self.species}

    def check_state(self, atoms, tol=1e-15):
        # In a typical relaxation/MD step ASE requests E, F and stress in
        # succession. Avoid multiple allclose calls on exactly equal buffers.
        # Compare with ASE's private copy, never with an id of mutable Atoms.
        old = self.atoms
        if (not _FAST_STATE or old is None or self.ignored_changes or
                not np.array_equal(old.cell.array, atoms.cell.array) or
                not np.array_equal(old.pbc, atoms.pbc) or
                not np.array_equal(old.numbers, atoms.numbers)):
            return super().check_state(atoms, tol)
        for key in ("initial_charges", "initial_magmoms"):
            if key in old.arrays or key in atoms.arrays:
                if (key not in old.arrays or key not in atoms.arrays or
                        not np.array_equal(old.arrays[key], atoms.arrays[key])):
                    return super().check_state(atoms, tol)
        if np.array_equal(old.positions, atoms.positions) or equal(old.positions, atoms.positions, atol=tol):
            return []
        return ["positions"]

    def _geometry(self, atoms):
        if atoms is None:
            raise ValueError("an ASE Atoms object is required")
        # ASE mutates its arrays in place. Cache only the last successful
        # lattice check by value, also when switching between slabs and bulk.
        lattice = (atoms.cell.array.tobytes(), atoms.pbc.tobytes())
        if lattice != self._checked_lattice:
            active = atoms.cell.array[atoms.pbc]
            if len(active):
                if not np.isfinite(active).all():
                    raise ValueError("periodic lattice must be finite")
                if np.linalg.svd(active, compute_uv=False).min() < 0.5:
                    raise ValueError("periodic lattice is degenerate or thinner than 0.5 A")
            self._checked_lattice = lattice
        return (
            np.asarray(atoms.numbers, dtype=np.int32),
            np.asarray(atoms.positions, dtype=np.float64),
            np.asarray(atoms.cell.array, dtype=np.float64),
            np.asarray(atoms.pbc, dtype=np.bool_),
        )

    def get_descriptors(self, atoms=None):
        """Return independent float64 rows as in calc-descriptors, without type IDs.

        Use the last evaluated structure when atoms is omitted. Descriptors
        are always analytic, even when table interpolation is requested for
        forces. This method does not change the ASE energy/force cache.
        """
        return self.model.descriptors(*self._geometry(self.atoms if atoms is None else atoms))

    def get_effective_pairs(self, atoms=None):
        """Partition the analytic energy into one-body and image-pair energies.

        Each row represents (i, j, shift), with displacement r[j] + shift @
        cell - r[i]. Zero-based indices refer to the supplied geometry.
        from_i and from_j are learned contributions at the two centers.
        ep_energy is their sum. pair_energy includes zbl_energy exactly once.
        Sum one_body and pair_energy to reconstruct energy. site_energies
        includes half the repulsion at each end, also for self-images.

        Results are independent arrays. The ASE results cache is unchanged.
        Omit atoms to use the last geometry evaluated for energy or forces.
        For embedded-table calculators the partition uses analytic radial
        values, as with descriptors.
        """
        return self.model.effective_pairs(*self._geometry(self.atoms if atoms is None else atoms))

    def calculate_with_descriptors(self, atoms=None):
        """Return E/F/virial/stress and raw descriptors without changing ASE's cache.

        The analytic embedded kernel shares its forward pass. Other backends
        preserve the separate analytic descriptor path. Forces are raw model
        predictions, before ASE applies any constraints.
        """
        geometry = self._geometry(self.atoms if atoms is None else atoms)
        return self.model.calculate_with_descriptors(*geometry)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        result = self.model.calculate(*self._geometry(self.atoms))
        self.calls += 1
        self.results = {
            "energy": float(result["energy"]),
            "free_energy": float(result["energy"]),
            "forces": np.asarray(result["forces"]),
            "superlinear_virial": np.asarray(result["virial"]),
        }
        if result["stress"] is not None:
            self.results["stress"] = np.asarray(result["stress"])
        elif "stress" in properties:
            raise PropertyNotImplementedError("stress requires a finite nonzero 3D cell volume")
