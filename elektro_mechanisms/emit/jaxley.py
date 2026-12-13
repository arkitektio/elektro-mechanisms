"""MechanismDefinition → a Jaxley channel (needs the `jaxley` extra).

Keys: own parameters and states are `<name>_<x>`; shared values are unprefixed
(`celsius`, `e<sp>`, `<sp>i`, `<sp>o`). A state that is an ion's internal
concentration is stored as `<sp>i`, so other channels read it. Reading `i<sp>` reads
Jaxley's summed `i_<sp>` of the previous step.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jaxley.channels import Channel

from ..definition import MechanismDefinition
from ..expr import evaluate, jax_functions, parse
from ..validate import evaluate_all, nominal_scope

R_GAS = 8.314462618  # J/(mol K)
FARADAY = 96485.33212  # C/mol


@dataclass(frozen=True)
class IonWiring:
    """How a compartment provides an ion: erev fixed or Nernst; `<sp>i` a param or another mechanism's state."""

    erev: Literal["param", "nernst"] = "param"
    ci: Literal["param", "state"] = "param"


def _select(conds: list[Any], vals: list[Any]) -> Any:
    out = vals[-1]
    for c, v in zip(reversed(conds), reversed(vals[:-1]), strict=True):
        out = jnp.where(c, v, out)
    return out


def current_name(defn: MechanismDefinition) -> str:
    ions = [c.ion for c in defn.currents]
    return (
        f"i_{ions[0]}" if len(ions) == 1 and ions[0] is not None else f"i_{defn.name}"
    )


def jaxley_channel(
    defn: MechanismDefinition,
    wiring: Mapping[str, IonWiring] | None = None,
    name: str | None = None,
) -> Channel:
    """A Jaxley channel running `defn`; `name` distinguishes wiring variants of one definition."""
    wiring = dict(wiring or {})
    cname = name or defn.name
    F = jax_functions()
    nominal = nominal_scope(defn)
    ode = defn.ode()
    owned = {
        i.concentration_state: f"{i.species}i"
        for i in defn.ions
        if i.concentration_state
    }
    own_states = [s.name for s in defn.states]

    def skey(s: str) -> str:
        return owned.get(s, f"{cname}_{s}")

    shared_params: dict[str, float] = {"celsius": nominal["celsius"]}
    ion_reads: dict[str, tuple[str, str]] = {}  # expr name → (where, key)
    for ion in defn.ions:
        sp = ion.species
        w = wiring.get(sp, IonWiring())
        for r in ion.reads:
            if r == "erev" and w.erev == "param":
                shared_params[f"e{sp}"] = nominal[f"e{sp}"]
                ion_reads[f"e{sp}"] = ("param", f"e{sp}")
            elif r == "erev":
                ion_reads[f"e{sp}"] = ("nernst", sp)
            elif r == "ci":
                ion_reads[f"{sp}i"] = (
                    "state" if w.ci == "state" else "param",
                    f"{sp}i",
                )
                if w.ci == "param":
                    shared_params[f"{sp}i"] = nominal[f"{sp}i"]
            elif r == "co":
                shared_params[f"{sp}o"] = nominal[f"{sp}o"]
                ion_reads[f"{sp}o"] = ("param", f"{sp}o")
            else:
                ion_reads[f"i{sp}"] = ("state", f"i_{sp}")
        if "erev" in ion.reads and w.erev == "nernst":
            shared_params.setdefault(f"{sp}o", nominal[f"{sp}o"])
            if w.ci == "param":
                shared_params.setdefault(f"{sp}i", nominal[f"{sp}i"])
    valence = {i.species: i.valence for i in defn.ions}
    current_reads = {n for n, (_, k) in ion_reads.items() if k.startswith("i_")}
    for c in defn.currents:
        if defn.closure(parse(c.value).names) & current_reads:
            raise NotImplementedError(
                f"{defn.name}: a current output reads a current sum; Jaxley cannot"
            )
    shared_states = [
        k
        for where, k in ion_reads.values()
        if where == "state" and not k.startswith("i_")
    ]
    shared_states += [
        f"{sp}i"
        for where, sp in ion_reads.values()
        if where == "nernst" and wiring.get(sp, IonWiring()).ci == "state"
    ]

    def scope_of(
        states: Mapping[str, Any], v: Any, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        s: dict[str, Any] = {"v": v, "celsius": params["celsius"]}
        s |= {p.name: params[f"{cname}_{p.name}"] for p in defn.parameters}
        s |= {c.name: c.value for c in defn.constants}
        s |= {st: states[skey(st)] for st in own_states}
        for n, (where, key) in ion_reads.items():
            if where == "param":
                s[n] = params[key]
            elif where == "state" and key.startswith("i_") and key not in states:
                s[n] = jnp.zeros_like(
                    v
                )  # compute_current is not handed the current sums
            elif where == "state":
                s[n] = states[key]
        for n, (where, sp) in ion_reads.items():
            if where == "nernst":
                ci = states[f"{sp}i"] if f"{sp}i" in states else params[f"{sp}i"]
                rt_zf = R_GAS * (params["celsius"] + 273.15) / (valence[sp] * FARADAY)
                s[n] = 1e3 * rt_zf * jnp.log(params[f"{sp}o"] / ci)
        return s

    def env_of(scope: Mapping[str, Any]) -> dict[str, Any]:
        return evaluate_all(defn, scope, F, _select)

    class _Generated(Channel):
        def __init__(self) -> None:
            self.current_is_in_mA_per_cm2 = True
            super().__init__(cname)
            self.channel_params = {
                f"{cname}_{p.name}": float(p.default) for p in defn.parameters
            } | shared_params
            self.channel_states = {
                skey(s.name): float(nominal[s.name]) if s.name in owned else 0.0
                for s in defn.states
            }
            # Jaxley hands a channel only its declared states: declare what is read, never return it.
            self.channel_states |= {k: float(nominal[k]) for k in shared_states}
            self.current_name = current_name(defn)

        def update_states(  # pyright: ignore[reportIncompatibleMethodOverride]
            self, states: dict[str, Any], dt: float, v: Any, params: dict[str, Any]
        ) -> dict[str, Any]:
            scope = scope_of(states, v, params)
            new = {}
            for s, rhs in ode.items():

                def f(x: Any, s: str = s, rhs: str = rhs) -> Any:
                    return evaluate(rhs, env_of({**scope, s: x}), F)

                x = scope[s]
                r, b = jax.jvp(f, (x,), (jnp.ones_like(x),))
                # Exponential Euler: exact for x' = a + b x, smooth through b -> 0.
                new[skey(s)] = x + dt * r / F["exprel"](b * dt)
            return new

        def compute_current(
            self, states: dict[str, Any], v: Any, params: dict[str, Any]
        ) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
            env = env_of(scope_of(states, v, params))
            total = jnp.zeros_like(v)
            for c in defn.currents:
                total = total + evaluate(c.value, env, F)
            return total

        def init_state(
            self, states: dict[str, Any], v: Any, params: dict[str, Any], delta_t: float
        ) -> dict[str, Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
            filled = dict(states)
            for st in own_states:
                filled.setdefault(skey(st), jnp.zeros_like(v))
            for where, key in ion_reads.values():  # no current has flowed yet
                if where == "state" and key.startswith("i_"):
                    filled.setdefault(key, jnp.zeros_like(v))
            env = env_of(scope_of(filled, v, params))
            return {
                skey(s.name): evaluate(parse(s.initial), env, F) for s in defn.states
            }

    _Generated.__name__ = f"{cname}_channel"
    return _Generated()
