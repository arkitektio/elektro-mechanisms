"""One definition, two engines: generated hh against NEURON's own, and Jaxley against both."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from elektro_mechanisms.emit.nmodl import NmodlMechanism, to_nmodl
from elektro_mechanisms.library import HH

neuron = pytest.importorskip("neuron")

DT, T_MAX, AMP = 0.025, 60.0, 0.15  # ms, ms, nA
L = DIAM = 18.8  # um


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> NmodlMechanism:
    mod = to_nmodl(HH)
    build = tmp_path_factory.mktemp("mods")
    (build / f"{mod.suffix}.mod").write_text(mod.text)
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    subprocess.run(["nrnivmodl"], cwd=build, env=env, check=True, capture_output=True)
    neuron.load_mechanisms(str(build))
    return mod


def _neuron_trace(insert: str, mod: NmodlMechanism | None = None) -> np.ndarray:
    from neuron import h

    h.load_file("stdrun.hoc")
    sec = h.Section(name=insert)
    sec.L, sec.diam, sec.nseg = L, DIAM, 1
    sec.insert(insert)
    if insert == "hh":
        h.usetable_hh = 0
    stim = h.IClamp(sec(0.5))
    stim.delay, stim.dur, stim.amp = 10.0, 1e9, AMP
    v = h.Vector().record(sec(0.5)._ref_v)
    h.celsius, h.dt, h.steps_per_ms = 6.3, DT, 1 / DT
    h.finitialize(-65.0)
    h.continuerun(T_MAX)
    out = np.asarray(v)
    h.delete_section(sec=sec)
    return out


def _spikes(v: np.ndarray) -> np.ndarray:
    return np.nonzero((v[:-1] < 0) & (v[1:] >= 0))[0] * DT


def test_generated_nmodl_matches_neuron_hh(generated: NmodlMechanism) -> None:
    ours, theirs = _neuron_trace(generated.suffix, generated), _neuron_trace("hh")
    assert len(_spikes(ours)) == len(_spikes(theirs)) > 0
    assert np.max(np.abs(ours - theirs)) < 0.05


def test_jaxley_matches_generated_nmodl(generated: NmodlMechanism) -> None:
    pytest.importorskip("jaxley")
    import jax

    jax.config.update("jax_enable_x64", True)
    import jaxley as jx

    from elektro_mechanisms.emit.jaxley import jaxley_channel

    cell = jx.Cell([jx.Branch(jx.Compartment(), ncomp=1)], parents=[-1])
    cell.insert(jaxley_channel(HH))
    cell.set("length", L)
    cell.set("radius", DIAM / 2)
    cell.set("axial_resistivity", 35.4)
    cell.set("celsius", 6.3)
    cell.set("ena", 50.0)
    cell.set("ek", -77.0)
    cell.set("v", -65.0)
    cell.init_states()
    cell.branch(0).loc(0.5).record("v", verbose=False)
    n = int(round(T_MAX / DT)) + 1
    t = np.arange(n) * DT
    cell.branch(0).loc(0.5).stimulate(np.where(t >= 10.0, AMP, 0.0), verbose=False)
    ours = np.asarray(jx.integrate(cell, delta_t=DT))[0][:n]
    ref = _neuron_trace(generated.suffix, generated)[:n]

    s_ours, s_ref = _spikes(ours), _spikes(ref)
    assert len(s_ours) == len(s_ref) > 0
    assert np.max(np.abs(s_ours - s_ref)) < 0.2  # ms


def test_jaxley_gradient_is_finite() -> None:
    pytest.importorskip("jaxley")
    import jax
    import jax.numpy as jnp
    import jaxley as jx

    from elektro_mechanisms.emit.jaxley import jaxley_channel

    cell = jx.Cell([jx.Branch(jx.Compartment(), ncomp=1)], parents=[-1])
    cell.insert(jaxley_channel(HH))
    cell.set("celsius", 6.3)
    cell.init_states()
    cell.make_trainable("hh_gnabar", verbose=False)
    cell.branch(0).loc(0.5).record("v", verbose=False)
    cur = jnp.where(jnp.arange(801) * DT >= 5.0, 0.2, 0.0)
    params = cell.get_parameters()

    def loss(p: list[dict[str, jax.Array]]) -> jax.Array:
        data = cell.branch(0).loc(0.5).data_stimulate(cur, verbose=False)
        return jnp.mean(
            jx.integrate(cell, params=p, data_stimuli=data, delta_t=DT)  # pyright: ignore[reportArgumentType] ** 2
        )

    g = jax.grad(loss)(params)
    assert all(bool(jnp.all(jnp.isfinite(v))) for d in g for v in d.values())
