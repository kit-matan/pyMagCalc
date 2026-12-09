"""
Test-session guard: never open a GUI window.

Setting this here rather than relying on the caller exporting `MPLBACKEND=Agg`
is the whole point. The default backend on macOS is `macosx`, which is
INTERACTIVE, and `magcalc/plotting.py:show_plot_if_possible` calls `plt.show()`
on any non-Agg backend. Unattended, that blocks until a human closes the window:
the run wedges at ~0% CPU with no output and no timeout. A hang is far worse
than a failure -- it costs a whole gate (~14 min) and looks identical to a slow
test.

Seven shipped configs under `examples/` set `plotting: {show_plot: true}`
(FeI2, ZnCVO, aCVO x2, KFe3J, aRuCl3 x2), and they are reached from at least
seven test modules -- test_config_smoke, test_form_factor, test_zncvo,
test_gui_roundtrip, test_config_robustness, test_kfe3j_config, and magpipe's
test_excite.

`test_config_smoke.py` has always called `matplotlib.use("Agg", force=True)` at
import, but that only binds the ONE pytest-xdist worker that imports that
module. Both pytest.ini files run `-n auto --dist worksteal`, so which worker
draws which test is not fixed between runs -- which is exactly why the windows
appeared intermittently rather than every time.

Two mechanisms, because one is not enough:

* `os.environ["MPLBACKEND"]` is inherited by SUBPROCESSES. Tests spawn
  `magcalc run` (magpipe's `run_magcalc`, `test_fit_example`,
  `test_config_smoke`), and those child processes are where the `show_plot`
  configs actually execute. `matplotlib.use()` in this process cannot reach
  them. The two call sites that build a custom `env=` both start from
  `dict(os.environ)`, so they inherit it too.
* `matplotlib.use(..., force=True)` covers THIS process, including the case
  where something has already imported pyplot before conftest ran.

Escape hatch, mirroring `MAGCALC_SHADOW_GUARD=off`: set `MAGCALC_TEST_GUI=1` to
skip both and get your interactive backend back. Do not set it for a gate run.
"""
import os

import pytest

if not os.environ.get("MAGCALC_TEST_GUI"):
    os.environ["MPLBACKEND"] = "Agg"
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except ImportError:      # matplotlib is not a hard dependency of every project
        pass

    # Backend-independent second line of defence. `show_plot_if_possible` is the
    # ONE place that can call `plt.show()`, and it honours this in any process
    # that inherits the environment -- including `magcalc run` subprocesses,
    # which is where the `show_plot` configs actually execute. The backend
    # setting above is necessary but not sufficient: it only protects processes
    # that ran this conftest, and a window opened by one that did not will hang
    # the entire session with no indication of which test is responsible.
    os.environ["MAGCALC_NO_GUI"] = "1"


def pytest_runtest_setup(item):
    """
    Re-assert the headless backend before every test.

    Necessary because a third-party import can UNDO it: `import pyalps` (ALPS's
    Python bindings, imported by `magpipe/tests/test_alps.py` and
    `test_thermo.py`) resets matplotlib's backend from Agg to the interactive
    `macosx`, overriding both `$MPLBACKEND` and an explicit
    `matplotlib.use("Agg", force=True)` that ran earlier. Setting the backend
    once at conftest import is therefore not durable.

    That is what made the windows INTERMITTENT rather than constant: under
    `-n auto --dist worksteal` only the workers that happened to import those
    modules were flipped, and only the config runs that landed in those workers
    afterwards opened a window -- so the same gate could be clean one run and
    hang the next.

    Restoring is the right response rather than failing: pyalps is a legitimate
    dependency doing something legitimate to its own process, and a test suite
    that refused to run because of it would help nobody. The backend-independent
    `MAGCALC_NO_GUI` guard in `magcalc.plotting.show_plot_if_possible` is the
    actual seatbelt; this keeps the backend itself sane so figures are still
    rendered offscreen rather than through a GUI toolkit.
    """
    if os.environ.get("MAGCALC_TEST_GUI"):
        return
    try:
        import matplotlib
    except ImportError:
        return
    if not matplotlib.get_backend().lower().startswith("agg"):
        matplotlib.use("Agg", force=True)


@pytest.fixture(autouse=True)
def _logging_is_on():
    """Every test starts with logging enabled, whatever ran or was imported before.

    `logging.disable` is process-wide. fMagCalc's tests, collected in the same
    session by the workspace-root gate, still call it at import, and this conftest
    cannot reach them. Autouse fixtures are set up before requested ones, so
    `quiet_logging` below still switches it off for the tests that ask."""
    import logging

    logging.disable(logging.NOTSET)
    yield


@pytest.fixture
def quiet_logging():
    """Switch logging off for one test and put it back.

    For modules whose tests drive the engine through thousands of logged calls:
    `pytestmark = pytest.mark.usefixtures("quiet_logging")`.

    NEVER call `logging.disable(...)` at module level in a test file. It is
    process-wide and nothing undoes it, and every xdist worker imports every test
    module at collection, so six modules doing it switched logging off for the WHOLE
    session. `test_config_smoke.py`, whose check is "this config logged no ERROR and
    no unexpected WARNING", then saw no records at all and passed on anything: run
    alone it failed 10 of 64 shipped configs that every full gate had passed
    (GAP_STATUS, "Unknown config keys, tests that wrote into the
    repository, and a blind smoke test"). `tests/test_logging_guard.py`
    pins both halves.
    """
    import logging

    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(previous)


@pytest.fixture(params=["numpy", "rust"])
def kernels(request):
    """Run a test under both kernel sets (`calculation.kernels`).

    The optional Rust kernels (rsMagCalc) are pinned to the NumPy path and to the
    same oracles, by running the oracle tests twice. The 'rust' case skips with a
    NAMED reason when the package is not built -- the one kind of skip the gate
    accepts (an optional dependency), and `pytest -rs` shows it by name.
    """
    if request.param == "rust":
        from magcalc import kernels as _kernels

        if _kernels.rust_module() is None:
            pytest.skip("rsmagcalc not installed (optional Rust kernels)")
    return request.param


@pytest.fixture(params=["numeric", "symbolic"])
def builder(request, monkeypatch):
    """Run a test under both H(q) builders (`calculation.hamiltonian_builder`).

    The numeric builder (K8: `magcalc/numeric_hq.py` on rsMagCalc's `DipoleHq`) is
    pinned entry by entry to SymPy's gen_HM in tests/test_numeric_hq.py; this
    re-validates it END TO END against every Sunny, SpinW and closed-form oracle in
    the modules that use it (`_under_both_builders` there). The environment
    variable reaches `magcalc run` children too. 'numeric' skips with a named
    reason when rsMagCalc is not built.
    """
    from magcalc import numeric_hq

    if request.param == "numeric" and numeric_hq.rust_dipole_hq() is None:
        pytest.skip("rsmagcalc with K8 (DipoleHq) not installed (numeric H(q) builder)")
    monkeypatch.setenv(numeric_hq.ENV, request.param)
    return request.param


def fortran_backend_status():
    """None when fMagCalc's compiled S(Q,w) path can serve a mixed-spin model,
    else the reason it cannot (the skip message)."""
    import inspect

    try:
        import fmagcalc
    except Exception:
        return "fmagcalc not installed (optional Fortran backend)"
    if getattr(fmagcalc, "backend", None) != "ctypes":
        return "fmagcalc's compiled library not built (optional Fortran backend)"
    if "spins" not in inspect.signature(fmagcalc.run_sqw).parameters:
        return "fmagcalc predates per-site spins (K6); reinstall it"
    return None


@pytest.fixture(params=["numpy", "fortran"])
def backend(request):
    """Run a dipole S(Q,w) test under both `calculation.backend` values.

    fMagCalc is pinned to the NumPy path the same way the `kernels` fixture pins
    rsMagCalc; the 'fortran' case skips with a NAMED reason when the package is
    absent or too old to carry per-site spins.
    """
    if request.param == "fortran":
        reason = fortran_backend_status()
        if reason:
            pytest.skip(reason)
    return request.param


@pytest.fixture
def fortran_backend():
    """'fortran', for a test that only makes sense against fMagCalc (a parity
    check); skips with the same named reason as `backend`."""
    reason = fortran_backend_status()
    if reason:
        pytest.skip(reason)
    return "fortran"
