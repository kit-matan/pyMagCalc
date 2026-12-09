"""Unknown-key check for config files: a misspelled key is reported, not ignored.

The Pydantic schema (`magcalc/schema.py`) is permissive by design (`extra='allow'`
on every model, and most blocks are plain dicts), because the config surface is
larger than the schema and the GUI passes unknown blocks through verbatim. The cost
was that a misspelled key was accepted without a word and the engine ran on the
default: `calculation: {hamiltonain_builder: symbolic}` validated, and the run used
`auto`. Shipped examples carried keys that nothing reads (`plotting.broadening`,
whose real name is `broadening_width`, so the plot used 0.2 instead of the 0.4 the
config asked for).

This module lists, per block, the keys the engine reads. `find_unknown_keys` walks a
config and returns each key outside its block's list, with the closest known key as
a suggestion. The runner logs each as a WARNING, and `magcalc validate` prints them
(`--strict` makes them an error).

Only the blocks with a fixed key set are checked. Blocks whose keys are the user's
own names (`parameters`, `q_path` point labels, `interactions` entries,
`magnetic_structure`, which the schema's discriminated union checks by type) are not.

When a new config key is added to the engine, add it here too.
`tests/test_known_keys.py` fails if a key the code reads (found by parsing the
package, `tests/config_keys.py`), a schema field, a key in a shipped config or a key
in a YAML block of the docs is missing from these lists.
"""
from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional

# Top-level blocks and keys. `name`, `description`, `experiment` and `notes` are
# metadata: read by nothing, accepted so a config can describe itself.
TOP_LEVEL: FrozenSet[str] = frozenset({
    "crystal_structure", "interactions", "parameters", "model_params",
    "parameter_order", "hamiltonian_params", "tasks", "minimization", "q_path",
    "output", "plotting", "calculation", "calculation_settings", "transformations",
    "magnetic_structure", "fitting", "powder_average", "energy_cut", "thermal_mc",
    "kpm", "scga", "corrections", "wang_landau", "sampled_correlations",
    "static_correlations", "sun_sampled_correlations", "units",
    "spin_model_module", "python_model_file", "from_mcif", "mcif",
    # metadata
    "name", "description", "experiment", "notes",
})

# Task keys understood by runner.run_calculation.
TASKS: FrozenSet[str] = frozenset({
    "scga", "thermal_mc", "sampled_correlations", "static_sqw",
    "static_correlations", "wang_landau", "sun_sampled_correlations", "kpm_sqw",
    "minimization", "dispersion", "sqw_map", "powder_average", "corrections",
    "energy_cut", "calculate_dispersion", "calculate_sqw_map", "export_csv",
    "plot_dispersion", "plot_sqw_map", "plot_structure", "run_plotting",
    "run_powder_average", "fit", "plot_fit",
    "satellites",   # the single-k ω(q±k) branches may be switched on here too
})

CALCULATION: FrozenSet[str] = frozenset({
    "mode", "backend", "kernels", "hamiltonian_builder", "classical_energy",
    "cache_mode", "cache_file_base", "on_imaginary", "imaginary_tolerance",
    "imaginary_rel_tolerance", "energy_tolerance", "distance_tolerance",
    "cross_section", "sqw_method", "temperature", "domains", "n_workers", "units",
    "series_order", "series_resum", "series_checkpoint",
    "anisotropy_renormalization", "h2_rel_tolerance",
})

PLOTTING: FrozenSet[str] = frozenset({
    "save_plot", "show_plot", "plot_dir", "plot_structure", "plot_fit",
    "disp_plot_filename", "disp_title", "energy_limits_disp", "auto_scale_disp",
    "sqw_plot_filename", "sqw_title", "energy_limits_sqw", "broadening_width",
    "resolution", "cmap", "energy_grid_step",
    "energy_cut_plot_filename", "energy_cut_title",
    "fit_plot_filename", "fit_title", "kpm_plot_filename",
    "powder_plot_filename", "powder_title", "scga_plot_filename",
    "sampled_correlations_plot_filename", "structure_plot_filename",
    "thermal_mc_plot_filename",
})

OUTPUT: FrozenSet[str] = frozenset({
    "save_data", "disp_data_filename", "disp_csv_filename", "sqw_data_filename",
    "sqw_csv_filename", "powder_data_filename", "fit_report_filename",
    "fit_params_filename", "optimized_structure_filename", "kpm_filename",
    "scga_filename", "thermal_mc_filename", "corrections_filename",
    "energy_cut_data_filename", "sampled_correlations_filename",
})

MINIMIZATION: FrozenSet[str] = frozenset({
    "enabled", "method", "num_starts", "n_workers", "seed", "early_stopping",
    "maxiter", "max_iterations", "ftol", "tolerance", "n_sweeps",
    "initial_configuration", "optimize_k", "optimize_axis", "k_grid", "k_init",
    "lt_guess", "axis",
    # anneal / steep
    "T_start", "T_end", "polish",
    # forwarded to scipy.optimize.minimize by the gradient methods
    "tol", "options", "jac", "hess", "bounds", "constraints",
})

CRYSTAL_STRUCTURE: FrozenSet[str] = frozenset({
    "lattice_parameters", "lattice_vectors", "unit_cell_vectors", "atoms_uc",
    "wyckoff_atoms", "atom_positions", "atom_mode", "magnetic_elements",
    "magnetic_supercell", "dimensionality", "dims", "cif_file",
})

LATTICE_PARAMETERS: FrozenSet[str] = frozenset({
    "a", "b", "c", "alpha", "beta", "gamma", "space_group", "hall_number",
    "dimensionality",
})

SITE: FrozenSet[str] = frozenset({
    "label", "pos", "spin_S", "species", "element", "ion", "charge", "g", "wyckoff",
})

POWDER_AVERAGE: FrozenSet[str] = frozenset({
    "num_samples", "q_count", "q_min", "q_max", "q_magnitudes",
})

ENERGY_CUT: FrozenSet[str] = frozenset({"origin", "axis1", "axis2", "cuts"})

FITTING: FrozenSet[str] = frozenset({
    "enabled", "type", "data_file", "data_label", "match", "method", "vary", "bounds",
    "expr", "fast", "fit_kws", "lineshape", "domains", "temperature", "background",
    "scale", "energy_broadening", "cross_section",
})

# Fields of the Studio's editor that it writes into `plotting` next to the runner's
# own spelling (gui/src/lib/configIO.js). The runner reads none of them. Each maps to
# the key the runner does read, or to None when there is no such key. One is reported
# only when the config lacks the runner's key: `broadening: 0.1` with no
# `broadening_width` plots at the default 0.2.
EDITOR_KEYS: Dict[str, Dict[str, Optional[str]]] = {
    "plotting": {
        "broadening": "broadening_width",
        "energy_min": "energy_limits_disp",
        "energy_max": "energy_limits_disp",
        # No runner key. The Studio stopped writing these two on 2026-12-09 (they did
        # nothing); configs saved before that still carry them.
        "energy_resolution": None,
        "momentum_max": None,
    },
}

# block path -> known keys. A path ending in "[]" is each entry of a list.
KNOWN_KEYS: Dict[str, FrozenSet[str]] = {
    "": TOP_LEVEL,
    "tasks": TASKS,
    "calculation": CALCULATION,
    "plotting": PLOTTING,
    "output": OUTPUT,
    "minimization": MINIMIZATION,
    "crystal_structure": CRYSTAL_STRUCTURE,
    "crystal_structure.lattice_parameters": LATTICE_PARAMETERS,
    "crystal_structure.atoms_uc[]": SITE,
    "crystal_structure.wyckoff_atoms[]": SITE,
    "powder_average": POWDER_AVERAGE,
    "energy_cut": ENERGY_CUT,
    "fitting": FITTING,
}


@dataclass(frozen=True)
class UnknownKey:
    block: str                 # "" for the top level, else e.g. "calculation"
    key: str
    suggestion: Optional[str]  # the closest known key in that block, if any is close

    @property
    def path(self) -> str:
        return f"{self.block}.{self.key}" if self.block else self.key

    def message(self) -> str:
        where = f"in `{self.block}`" if self.block else "at the top level"
        if self.suggestion and self.key in EDITOR_KEYS.get(self.block, {}):
            return (f"config key `{self.key}` {where} is ignored: the runner reads "
                    f"`{self.suggestion}`, which this config does not set")
        hint = f" (did you mean `{self.suggestion}`?)" if self.suggestion else ""
        return f"unknown config key `{self.key}` {where} is ignored{hint}"


def _check(block: str, d: Any, out: List[UnknownKey]) -> None:
    if not isinstance(d, dict):
        return
    known = KNOWN_KEYS[block]
    editor = EDITOR_KEYS.get(block, {})
    for k in d:
        if not isinstance(k, str) or k in known:
            continue
        if k in editor:
            runner_key = editor[k]
            if runner_key is not None and runner_key not in d:
                out.append(UnknownKey(block, k, runner_key))
            continue
        close = difflib.get_close_matches(k, sorted(known), n=1, cutoff=0.75)
        out.append(UnknownKey(block, k, close[0] if close else None))


def find_unknown_keys(config: Dict[str, Any]) -> List[UnknownKey]:
    """Every key in a checked block that the engine does not read, in config order."""
    out: List[UnknownKey] = []
    if not isinstance(config, dict):
        return out
    # A config whose model sits one level down under a single wrapper key
    # (`cvo_model: {...}`), as `magcalc validate` accepts.
    if not any(k in config for k in ("crystal_structure", "python_model_file",
                                     "spin_model_module")) and len(config) == 1:
        inner = next(iter(config.values()))
        if isinstance(inner, dict):
            config = inner
    _check("", config, out)
    for block in ("tasks", "calculation", "plotting", "output", "minimization",
                  "crystal_structure", "powder_average", "energy_cut", "fitting"):
        _check(block, config.get(block), out)
    cs = config.get("crystal_structure")
    if isinstance(cs, dict):
        _check("crystal_structure.lattice_parameters", cs.get("lattice_parameters"), out)
        for lst in ("atoms_uc", "wyckoff_atoms"):
            entries = cs.get(lst)
            if isinstance(entries, list):
                for e in entries:
                    _check(f"crystal_structure.{lst}[]", e, out)
    # One report per (block, key): a list of sites repeats the same typo per site.
    seen, uniq = set(), []
    for u in out:
        if (u.block, u.key) not in seen:
            seen.add((u.block, u.key))
            uniq.append(u)
    return uniq


def warn_unknown_keys(config: Dict[str, Any],
                      log: Optional[logging.Logger] = None) -> List[UnknownKey]:
    """Log one WARNING per unknown key and return them."""
    log = log or logging.getLogger(__name__)
    found = find_unknown_keys(config)
    for u in found:
        log.warning(u.message())
    return found
