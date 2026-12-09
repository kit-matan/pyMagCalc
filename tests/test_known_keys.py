"""A misspelled config key is reported instead of running on the default.

The Pydantic schema is permissive (`extra='allow'` everywhere, most blocks plain
dicts), so `calculation: {hamiltonain_builder: symbolic}` validated and the run used
`auto`. `magcalc/known_keys.py` lists the keys the engine reads; these tests pin the
check itself, its two entry points (the runner's log and `magcalc validate`), and that
the lists cover every shipped config, every YAML block in the docs, the schema's own
fields and what the Studio writes.
"""
import glob
import logging
import os
import re
import subprocess
import sys

import pytest
import yaml

from magcalc import known_keys, schema
from magcalc.known_keys import find_unknown_keys

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SW01 = os.path.join(ROOT, "examples", "spinw_tutorials", "SW01_FM_chain", "config.yaml")


def _sw01():
    with open(SW01) as fh:
        return yaml.safe_load(fh)


def _paths(cfg):
    return [(u.path, u.suggestion) for u in find_unknown_keys(cfg)]


def test_a_misspelled_calculation_key_is_named_with_the_right_one():
    cfg = _sw01()
    cfg["calculation"] = {"hamiltonain_builder": "symbolic", "cache_mode": "none"}
    assert _paths(cfg) == [("calculation.hamiltonain_builder", "hamiltonian_builder")]


@pytest.mark.parametrize("block, key, want", [
    ("tasks", "run_dispersion", "dispersion"),
    ("plotting", "show_structure", "plot_structure"),
    ("output", "save_dat", "save_data"),
    ("minimization", "num_start", "num_starts"),
    ("powder_average", "q_cnt", "q_count"),
])
def test_typos_in_each_checked_block(block, key, want):
    cfg = _sw01()
    cfg[block] = dict(cfg.get(block) or {}, **{key: 1})
    assert (f"{block}.{key}", want) in _paths(cfg)


def test_typos_in_the_crystal_structure_and_at_the_top_level():
    cfg = _sw01()
    cfg["crystal_structure"]["atoms_uc"][0]["form_factor_ion"] = "Cu2+"
    cfg["crystal_structure"]["lattice_parameters"] = {"a": 3.0, "hall_numbr": 5}
    cfg["calculations"] = {"mode": "SUN"}
    assert _paths(cfg) == [
        ("calculations", "calculation"),
        ("crystal_structure.lattice_parameters.hall_numbr", "hall_number"),
        ("crystal_structure.atoms_uc[].form_factor_ion", None),
    ]


def test_a_key_far_from_every_known_one_is_reported_without_a_suggestion():
    cfg = _sw01()
    cfg["calculation"] = {"zzz": 1}
    assert _paths(cfg) == [("calculation.zzz", None)]


def test_user_named_blocks_are_not_checked():
    """Parameter names and q-path labels are the user's own."""
    cfg = _sw01()
    cfg["parameters"]["Jprime_made_up"] = 0.1
    cfg["q_path"]["MyPoint"] = [0.5, 0, 0]
    assert _paths(cfg) == []


def test_a_repeated_typo_is_reported_once():
    cfg = _sw01()
    site = dict(cfg["crystal_structure"]["atoms_uc"][0])
    site["spn_S"] = 1.0
    cfg["crystal_structure"]["atoms_uc"] = [dict(site), dict(site), dict(site)]
    assert _paths(cfg).count(("crystal_structure.atoms_uc[].spn_S", "spin_S")) == 1


def test_a_single_wrapper_key_is_looked_through():
    inner = _sw01()
    inner["calculation"] = {"mod": "SUN"}
    assert _paths({"my_model": inner}) == [("calculation.mod", "mode")]


# --------------------------------------------------------------------------
# The Studio's editor fields
# --------------------------------------------------------------------------
def test_editor_fields_are_quiet_beside_the_runner_key_and_reported_alone():
    """The Studio writes `broadening` next to `broadening_width`; that pair is fine.
    `broadening` alone is the defect two shipped configs had: the plot used the
    default 0.2, not the value written."""
    cfg = _sw01()
    cfg["plotting"] = {"broadening": 0.4, "broadening_width": 0.4,
                       "energy_min": 0, "energy_max": 5, "energy_limits_disp": [0, 5],
                       "energy_resolution": 0.05, "momentum_max": 4}
    assert _paths(cfg) == []
    cfg["plotting"] = {"broadening": 0.4, "energy_min": 0}
    assert _paths(cfg) == [("plotting.broadening", "broadening_width"),
                           ("plotting.energy_min", "energy_limits_disp")]
    msg = find_unknown_keys(cfg)[0].message()
    assert "broadening_width" in msg and "does not set" in msg


def test_the_runner_reads_the_keys_the_editor_fields_map_to():
    for block, fields in known_keys.EDITOR_KEYS.items():
        for field, runner_key in fields.items():
            assert field not in known_keys.KNOWN_KEYS[block]
            assert runner_key is None or runner_key in known_keys.KNOWN_KEYS[block]


# --------------------------------------------------------------------------
# The lists cover what exists
# --------------------------------------------------------------------------
def _shipped_configs():
    out = []
    for f in glob.glob(os.path.join(ROOT, "examples", "**", "*.yaml"), recursive=True):
        if "future_exmaples" in f or os.sep + "archive" in f:
            continue
        try:
            with open(f) as fh:
                c = yaml.safe_load(fh)
        except yaml.YAMLError:
            continue
        if isinstance(c, dict) and ("crystal_structure" in c or "python_model_file" in c
                                    or "spin_model_module" in c):
            out.append((os.path.relpath(f, ROOT), c))
    return out


def test_no_shipped_config_has_an_unknown_key():
    """Each shipped config was checked by hand when this was added: every hit was a
    key nothing read. A new hit is either a typo in the config or a new engine key
    missing from `magcalc/known_keys.py`."""
    configs = _shipped_configs()
    assert len(configs) >= 40, f"only {len(configs)} configs discovered"
    bad = {rel: [u.path for u in find_unknown_keys(c)] for rel, c in configs}
    bad = {rel: keys for rel, keys in bad.items() if keys}
    assert not bad, bad


@pytest.mark.parametrize("doc", ["TUTORIAL.md", "CLAUDE.md", "README.md",
                                 "MAGCALC_GUIDE.md"])
def test_no_documented_key_is_unknown(doc):
    """A key the docs show in a YAML block must be one the engine reads."""
    with open(os.path.join(ROOT, doc)) as fh:
        text = fh.read()
    bad, n = [], 0
    for block in re.findall(r"```yaml\n(.*?)```", text, re.S):
        try:
            cfg = yaml.safe_load(block)
        except yaml.YAMLError:
            continue
        if not isinstance(cfg, dict):
            continue
        n += 1
        # `{...}` is the docs' placeholder for "the rest of the block"
        bad += [u.path for u in find_unknown_keys(cfg) if u.key != "..."
                and u.block != ""]
    assert not bad, bad
    if doc in ("TUTORIAL.md", "CLAUDE.md"):
        assert n >= 20, f"only {n} YAML blocks parsed in {doc}"


@pytest.mark.parametrize("model, keys", [
    (schema.MagCalcConfig, known_keys.TOP_LEVEL),
    (schema.CrystalStructure, known_keys.CRYSTAL_STRUCTURE),
    (schema.LatticeParameters, known_keys.LATTICE_PARAMETERS),
    (schema.AtomUC, known_keys.SITE),
    (schema.WyckoffAtom, known_keys.SITE),
])
def test_every_schema_field_is_a_known_key(model, keys):
    assert set(model.model_fields) <= keys


def test_every_key_the_code_reads_is_a_known_key():
    """The guard against the lists going stale: `tests/config_keys.py` parses the
    package for the keys it reads off each config block (OPEN_WORK item 5's audit).
    A key the engine reads must be in the list, or a correct config is reported."""
    sys.path.insert(0, HERE)
    try:
        import config_keys as scan
    finally:
        sys.path.remove(HERE)
    found = scan.code_keys()
    checked = [b for b in found if b in known_keys.KNOWN_KEYS]
    assert len(checked) >= 8, checked
    missing = {b: sorted(found[b] - known_keys.KNOWN_KEYS[b]) for b in checked}
    missing = {b: keys for b, keys in missing.items() if keys}
    assert not missing, (f"read by the code, absent from magcalc/known_keys.py: "
                         f"{missing}")


def test_gui_default_blocks_are_known():
    """What the Studio writes into a new config must not be reported. Read from the
    editor's own default state (gui/src/lib/defaultConfig.js)."""
    path = os.path.join(ROOT, "gui", "src", "lib", "defaultConfig.js")
    with open(path) as fh:
        js = fh.read()
    found = 0
    for block in ("tasks", "plotting", "output", "minimization", "powder_average"):
        m = re.search(r"^  %s: \{(.*?)^  \}," % block, js, re.S | re.M)
        assert m, f"block {block} not found in defaultConfig.js"
        keys = re.findall(r"^\s{4}(\w+):", m.group(1), re.M)
        assert keys, block
        found += len(keys)
        allowed = known_keys.KNOWN_KEYS[block] | set(known_keys.EDITOR_KEYS.get(block, {}))
        assert set(keys) <= allowed, (block, sorted(set(keys) - allowed))
    assert found >= 25


# --------------------------------------------------------------------------
# The two entry points
# --------------------------------------------------------------------------
def test_the_runner_logs_a_warning(tmp_path, monkeypatch, caplog):
    from magcalc import runner
    cfg = _sw01()
    cfg["tasks"] = {"minimization": False, "dispersion": False}
    cfg["calculation"] = {"cache_mode": "none", "hamiltonain_builder": "symbolic"}
    cfg["plotting"] = {"save_plot": False, "show_plot": False, "plot_structure": False}
    cfg["output"] = {"save_data": False}
    p = tmp_path / "typo.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.WARNING):
        runner.run_calculation(str(p))
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("hamiltonain_builder" in m and "hamiltonian_builder" in m for m in msgs), msgs


def _validate(path, *flags):
    return subprocess.run([sys.executable, "-m", "magcalc", "validate", str(path), *flags],
                          capture_output=True, text=True,
                          env=dict(os.environ, MAGCALC_NO_GUI="1"))


def test_validate_warns_and_strict_fails(tmp_path):
    cfg = _sw01()
    cfg["calculation"] = {"hamiltonain_builder": "symbolic"}
    p = tmp_path / "typo.yaml"
    p.write_text(yaml.safe_dump(cfg))
    r = _validate(p)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "hamiltonain_builder" in r.stdout and "did you mean `hamiltonian_builder`" in r.stdout
    r = _validate(p, "--strict")
    assert r.returncode == 1
    assert "--strict" in r.stdout


def test_validate_strict_passes_a_clean_config(tmp_path):
    r = _validate(SW01, "--strict")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Warning" not in r.stdout


def test_the_studio_writes_no_field_that_nothing_reads():
    """`energy_resolution` and `momentum_max` were two Studio inputs that went into the
    config and were read by nothing. They were removed from both Studios on
    2026-12-09; an editor field with no runner key must not come back."""
    dead = [f for fields in known_keys.EDITOR_KEYS.values()
            for f, runner_key in fields.items() if runner_key is None]
    assert sorted(dead) == ["energy_resolution", "momentum_max"]
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    sources = []
    for sub, ext in (("gui/src", (".js", ".jsx")),
                     ("native/MagCalcStudio/Sources", (".swift",))):
        for d, _, files in os.walk(os.path.join(root, sub)):
            sources += [os.path.join(d, f) for f in files if f.endswith(ext)]
    assert len(sources) > 10
    for path in sources:
        with open(path) as fh:
            text = fh.read()
        for field in dead:
            assert field not in text, f"{os.path.relpath(path, root)} writes `{field}`"
