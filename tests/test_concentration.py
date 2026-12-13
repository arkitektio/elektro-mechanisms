"""A concentration owner between a Ca writer and a cai reader, through both emitters."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from elektro_mechanisms import (
    CurrentOutput,
    Dimension,
    IonUse,
    MechanismDefinition,
    Parameter,
    StateVariable,
    TimeDerivative,
)
from elektro_mechanisms.emit.nmodl import NmodlMechanism, to_nmodl
from elektro_mechanisms.library import PAS

neuron = pytest.importorskip("neuron")

D = Dimension
DT, T_MAX = 0.025, 200.0

WRITER = MechanismDefinition(
    name="caleak",
    parameters=[Parameter(name="g", dimension=D.CONDUCTANCE_DENSITY, default=1e-4)],
    ions=[IonUse(species="ca", valence=2, writes_current=True)],
    currents=[CurrentOutput(ion="ca", value="g * (v - 120)")],
)
POOL = MechanismDefinition(
    name="pool",
    parameters=[
        Parameter(name="c0", dimension=D.CONCENTRATION, default=1e-4),
        Parameter(name="tau", dimension=D.TIME, default=50.0),
    ],
    ions=[IonUse(species="ca", valence=2, reads=["i"], concentration_state="c")],
    states=[StateVariable(name="c", dimension=D.CONCENTRATION, initial="c0")],
    time_derivatives=[
        TimeDerivative(variable="c", value="-ica * 0.05 + (c0 - c) / tau")
    ],
)
READER = MechanismDefinition(
    name="kcai",
    parameters=[Parameter(name="g", dimension=D.CONDUCTANCE_DENSITY, default=5e-3)],
    ions=[
        IonUse(species="k", valence=1, reads=["erev"], writes_current=True),
        IonUse(species="ca", valence=2, reads=["ci"]),
    ],
    currents=[CurrentOutput(ion="k", value="g * cai / (cai + 0.001) * (v - ek)")],
)
DEFS = [PAS, WRITER, POOL, READER]


@pytest.fixture(scope="module")
def mods(tmp_path_factory: pytest.TempPathFactory) -> dict[str, NmodlMechanism]:
    out = {d.name: to_nmodl(d) for d in DEFS}
    build = tmp_path_factory.mktemp("conc")
    for m in out.values():
        (build / f"{m.suffix}.mod").write_text(m.text)
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    subprocess.run(["nrnivmodl"], cwd=build, env=env, check=True, capture_output=True)
    neuron.load_mechanisms(str(build))
    return out


def _step() -> np.ndarray:
    t = np.arange(int(round(T_MAX / DT)) + 1) * DT
    return np.where((t >= 20) & (t < 120), 0.05, 0.0)


def test_pool_feeds_reader_in_both_engines(mods: dict[str, NmodlMechanism]) -> None:
    from neuron import h

    h.load_file("stdrun.hoc")
    sec = h.Section(name="c")
    sec.L = sec.diam = 10.0
    for m in mods.values():
        sec.insert(m.suffix)
    sec.ek = -80.0
    stim = h.IClamp(sec(0.5))
    stim.delay, stim.dur = 0, 1e9
    play = h.Vector(_step())
    play.play(stim._ref_amp, DT)
    v, cai = h.Vector().record(sec(0.5)._ref_v), h.Vector().record(sec(0.5)._ref_cai)
    h.celsius, h.dt, h.steps_per_ms = 37.0, DT, 1 / DT
    h.finitialize(-70.0)
    h.continuerun(T_MAX)
    v_nrn, cai_nrn = np.asarray(v), np.asarray(cai)
    h.delete_section(sec=sec)
    assert cai_nrn.max() > 2e-4  # the writer reaches the pool

    pytest.importorskip("jaxley")
    import jax

    jax.config.update("jax_enable_x64", True)
    import jaxley as jx

    from elektro_mechanisms.emit.jaxley import IonWiring, jaxley_channel

    cell = jx.Cell([jx.Branch(jx.Compartment(), ncomp=1)], parents=[-1])
    for d in DEFS:
        cell.insert(jaxley_channel(d, {"ca": IonWiring(ci="state")}))
    cell.set("length", 10.0)
    cell.set("radius", 5.0)
    cell.set("ek", -80.0)
    cell.set("celsius", 37.0)
    cell.set("v", -70.0)
    cell.init_states()
    here = cell.branch(0).loc(0.5)
    here.record("v", verbose=False)
    here.record("cai", verbose=False)
    here.stimulate(_step(), verbose=False)
    v_jx, cai_jx = np.asarray(jx.integrate(cell, delta_t=DT))[:, : v_nrn.size]

    assert (
        np.max(np.abs(v_jx - v_nrn)) < 0.5
    )  # mV; the engines differ only in the first fast transient
    assert np.max(np.abs(cai_jx - cai_nrn)) < 1e-3 * cai_nrn.max()
