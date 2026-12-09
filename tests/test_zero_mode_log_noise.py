"""An exact zero mode is dropped without a warning; a real mode is still reported.

At a Bragg point of an antiferromagnet or a spiral the Goldstone modes have omega = 0
exactly. Their intensity is reported as zero by the zero-mode rule
(`tests/test_zero_mode_rule.py`). The per-q KKdMatrix fallback that such a q takes
then logged, for those same modes, "Sign mismatch between G_ii and N_ii" (at
omega = 0 the +-omega partners are degenerate and sort into either block) and "No
matching -q eigenvector subspace" (a defective mode has no partner), plus a count
line: 125 warnings on SW10's energy cut, 16 on SW37, on correct spectra. Nobody saw
them, because the session ran with logging disabled (`tests/test_logging_guard.py`).

They are DEBUG now, and only for a mode that already carries no intensity. The
numbers are unchanged: the finite-energy modes at the same q keep their intensity,
pinned here against the point just beside it.
"""
import logging
import os

import numpy as np
import pytest
import yaml

import magcalc as mc
from magcalc import linalg
from magcalc.core import reciprocal_b_matrix
from magcalc.generic_model import GenericSpinModel

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples", "spinw_tutorials")


def _calc(rel, tmp_path, monkeypatch):
    path = os.path.join(EX, rel)
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    monkeypatch.chdir(tmp_path)
    m = GenericSpinModel(cfg, base_path=os.path.dirname(path))
    th, ph = m.generate_magnetic_structure()
    m.set_magnetic_structure(th, ph)
    S = float(m.config["crystal_structure"]["atoms_uc"][0]["spin_S"])
    pv = [m.config["parameters"][k] for k in m.config.get("parameter_order", [])]
    calc = mc.MagCalc(spin_model_module=m, spin_magnitude=S, cache_mode="none",
                      cache_file_base="zm", hamiltonian_params=pv)
    return calc, reciprocal_b_matrix(np.array(m.unit_cell()))


def _sqw(calc, B, q_rlu):
    out = calc.calculate_sqw(np.array([np.asarray(q_rlu, float) @ B]))
    return np.real(np.asarray(out.energies)[0]), np.real(np.asarray(out.intensities)[0])


def _linalg_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == "magcalc.linalg" and r.levelno >= logging.WARNING]


def test_sw10_bragg_points_are_quiet_and_keep_the_optic_intensity(tmp_path, monkeypatch,
                                                                  caplog):
    calc, B = _calc("SW10_energy_cut/config.yaml", tmp_path, monkeypatch)
    with caplog.at_level(logging.DEBUG):
        E0, I0 = _sqw(calc, B, [1, 0, 0])            # a zone centre of the 2x2 cell
        E1, I1 = _sqw(calc, B, [1.01, 0, 0])
        for q in ([0, 0, 0], [1, 1, 0], [2, 0, 0]):
            _sqw(calc, B, q)
    assert _linalg_warnings(caplog) == []
    # it did take the path that used to warn, and said so at DEBUG
    assert any("No matching -q eigenvector subspace" in r.getMessage()
               for r in caplog.records if r.levelno == logging.DEBUG)
    # two exact zero modes, reported as zero; the 4 meV pair keeps its weight
    assert np.allclose(E0, [0, 0, 4, 4], atol=1e-6)
    assert np.allclose(I0[:2], 0.0)
    assert I0[2:].sum() > 0.5
    # ... and it is continuous with the neighbouring q (a degenerate pair: its total)
    assert abs(I0[2:].sum() - I1[2:].sum()) < 0.03 * I0[2:].sum()


def test_sw37_spiral_gamma_point_is_quiet(tmp_path, monkeypatch, caplog):
    calc, B = _calc("SW37_triangular_AFM_instrument/config.yaml", tmp_path, monkeypatch)
    with caplog.at_level(logging.DEBUG):
        E0, I0 = _sqw(calc, B, [0, 0, 0])
        E1, I1 = _sqw(calc, B, [1e-3, 1e-3, 0])
    assert _linalg_warnings(caplog) == []
    assert np.allclose(E0, 0.0, atol=1e-6) and np.allclose(I0, 0.0)
    assert I1.max() < 5e-3                           # the weight vanishes toward Gamma


def test_a_sign_mismatch_on_a_finite_energy_mode_still_warns(caplog):
    """The quieting is for omega = 0 only."""
    G = np.diag([1.0, -1.0])
    V = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)   # norms -1, +1: both wrong
    with caplog.at_level(logging.DEBUG):
        linalg._calculate_alpha_matrix(V, G, 1e-6, "q=test",
                                       eigenvalues=np.array([2.0, -2.0]), energy_scale=1.0)
    assert len(_linalg_warnings(caplog)) == 2
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        linalg._calculate_alpha_matrix(V, G, 1e-6, "q=test",
                                       eigenvalues=np.array([0.0, 0.0]), energy_scale=1.0)
    assert _linalg_warnings(caplog) == []


def test_an_unmatched_mode_that_carries_intensity_still_warns(caplog):
    """`_match_and_reorder_minus_q` with -q vectors that match nothing: the +q modes
    with alpha != 0 are reported, the one with alpha = 0 is not, and the count line
    names only the real loss."""
    n = 2
    Vp = np.eye(4, dtype=complex)
    alpha_p = np.diag([1.0, 0.0, 1.0, 1.0]).astype(complex)
    Vm = np.zeros((4, 4), dtype=complex)             # nothing to project onto
    with caplog.at_level(logging.DEBUG):
        linalg._match_and_reorder_minus_q(
            Vp, alpha_p, Vm, np.array([1.0, 2.0, -1.0, -2.0], dtype=complex),
            np.eye(4, dtype=complex), n, 1e-5, 1e-5, 1e-6, "q=test")
    warns = _linalg_warnings(caplog)
    assert sum("No matching" in w for w in warns) == 3
    assert not any("index 1 " in w for w in warns)
    assert any("Number of matched -q vectors (0) does not equal 4" in w for w in warns)
