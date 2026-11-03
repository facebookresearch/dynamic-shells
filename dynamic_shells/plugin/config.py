# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Config groups from module `Cfg`s, and the checks on a parsed config: the registry's, switches
that act only while their module is on, what may change on resume, and the recorded settings of a run's cfg.yaml
that are not options of this code (`RETIRED`)."""

import copy
import typing
from dataclasses import asdict, field, fields, is_dataclass, make_dataclass

from loguru import logger as guru

from dynamic_shells.plugin import module

#: Settings a run's cfg.yaml (or a checkpoint's module state) may record that are not options of this code: flat key
#: -> the value the code always uses. A module's key counts only if the run had that module on; a host's own key (no
#: module: the D3DGS tracker's and refine's) always.
RETIRED = {
    "mesh.canonical.tets": 0, "mesh.jacobian.tets": 0, "mesh.motion.tets": 0, "mesh.posed.tets": 0,
    "mesh.jacobian.aggregate": "tet", "mesh.jacobian.surface_only": True, "mesh.motion.w_shear": 0.0, "mesh.temporal_arap.window": 1,
    "mesh.temporal_arap.fg_only": True, "mesh.depth_normal.after_control": True,
    "mesh.depth_normal.detach_target": False, "mesh.depth_normal.fg_only": False,
    "geometry.isosurface.normal_correct": True,
    "geometry.normal_field.detach_geometry": False, "geometry.normal_field.frame": "local",
    "rigidity.rigid_edge.time_reduce": "max", "rigidity.rigid_edge.normalize": True,
    "rigidity.rigid_edge.num_views": 0, "rigidity.rigid_edge.frozen_off": False,
    "particle_control.prune.criterion": "score", "particle_control.prune.max_views": 0,
    "particle_control.prune.require_visible": False, "particle_control.prune.max_prune_frac_fg": 0.1,
    "particle_control.prune.max_prune_frac_bg": 0.1,
    "rendering.ours.aux_via_ours": False, "rendering.ours.sample_range": 0.0,
    "rendering.mip.scale": 1.0, "rendering.mip.every": 100,
    "shared.camera_cache.w": 0.0, "shared.pivot_graph.include_bg_bg": False, "shared.pivot_graph.rebuild_every": 500,
    "milo.carve_stride": 1, "milo.max_carve_views": 0, "milo.start_step": 0, "milo.pivot_frame": "normal",
    "milo.delaunay_frame": -1, "milo.iso": -1.0, "milo.antialias": True, "milo.keep_frozen_shell": True,
    "milo.prune_small": 0, "milo.prune_small_at": "freeze", "milo.prune_small_rounds": 3,
}
#: The same for the hosts' own settings, per stage (`d3dgs_wrapper`'s tracker and refine).
RETIRED_HOST = {
    "d3dgs.track": {"gw0_ply": "", "gw0_frame0_only": False, "gw0_exposure_lr": 0.0, "gw0_fit_exposure": True,
                    "gw0_clamp_colors": True, "gw0_mip_tol": 0.05, "gw0_opacity_clamp": 30.0, "gw0_seg_knn": 8,
                    "gw0_seg_max_dist": 0.05},
    "d3dgs.refine": {"bg_growth_unseen": 0.05,
                     **{f"w_{t}": None for t in ("im", "seg", "rigid", "rot", "iso", "floor", "bg", "soft_col_cons")}},
}
#: Modules this code does not have -> their switch: a run that had one on used behaviour this code does not have.
RETIRED_MODULES = {"mesh.prior_mask": "w"}
#: Values a current setting does not take, while its module is on: flat key -> (test, what that value meant).
RETIRED_VALUES = {"milo.cluster_tolerance": (lambda v: float(v) <= 0, "the unclustered mesh (cluster-tolerance 0)")}


def groups(modules) -> list[tuple]:
    """`(name, type, field)` per module group: its leaves' `Cfg`s as fields, a service's at the
    group root as its base."""
    out = []
    for g in sorted({m.group for m in modules if m.Cfg}):
        mods = [m for m in modules if m.group == g and m.Cfg]
        leaves = [(m.leaf, m.Cfg, field(default_factory=m.Cfg)) for m in mods if m.leaf]
        cls = make_dataclass(f"{g.title().replace('_', '')}Cfg", leaves,
                             bases=tuple(m.Cfg for m in mods if not m.leaf))
        out.append((g, cls, field(default_factory=cls)))
    return out


def check_switches(cfg, modules, upstream: str = "som"):
    """Every registry check on a parsed `cfg` of a run on `upstream`; a switch set while its module
    is off warns."""
    on = {m.name for m in module.activate(cfg, modules, upstream)}
    # A warning, not a raise: such a switch is ignored.
    for m in modules:
        if m.name not in on and m.Cfg and m.switches[1:]:
            c, d = m.cfg_of(cfg), m.Cfg()
            for s in m.switches[1:]:
                if getattr(c, s) != getattr(d, s):
                    guru.warning(f"{module.flag(m, s)} has no effect while {m.name} is off")


def flatten(d, prefix="") -> dict:
    d = asdict(d) if is_dataclass(d) else d
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = list(v) if isinstance(v, tuple) else v
    return out


def _section(cfg: dict, name: str) -> dict:
    out = cfg
    for key in name.split("."):
        out = out.get(key, {}) if isinstance(out, dict) else {}
    return out if isinstance(out, dict) else {}


def active_in(cfg: dict, modules) -> set[str]:
    """The modules a cfg dict (a cfg.yaml, or a flattened-back parsed config) has on: each by its switch, then the
    services they require. Keys its `Cfg` lacks are ignored; a section it cannot build counts as off."""
    by_name, on = {m.name: m for m in modules}, set()
    for m in modules:
        if m.Cfg is None or m.service:
            continue
        sec, names = _section(cfg, m.name), {f.name for f in fields(m.Cfg)}
        try:
            if m.enabled(m.Cfg(**{k: v for k, v in sec.items() if k in names})):
                on.add(m.name)
        except (TypeError, ValueError):
            continue
    todo = list(on)
    while todo:
        for r in by_name[todo.pop()].requires:
            if r in by_name and r not in on:
                on.add(r)
                todo.append(r)
    return on


def _owner(key: str, names) -> str | None:
    """The module a flat key belongs to (`group.leaf.field` or a service's `group.field`); None: the host's own."""
    parts = key.split(".")
    for n in (".".join(parts[:2]), parts[0]):
        if n in names and n != key:
            return n
    return None


def _drop(d: dict, key: str):
    *path, leaf = key.split(".")
    for p in path:
        d = d.get(p)
        if not isinstance(d, dict):
            return
    d.pop(leaf, None)


def drop_retired(recorded: dict, modules, host: str | None = None, what: str = "this run") -> dict:
    """`recorded` (a run's cfg.yaml) without the settings that are not options of this code (`RETIRED`, the `host`
    stage's `RETIRED_HOST`, `RETIRED_MODULES`) and without a choice a module the run had off does not offer (its
    default stands in). Raises, naming them, if the run used behaviour this code does not have: such a setting of a
    module it had on (or of the host) at another value than the one the code always uses, a module of
    `RETIRED_MODULES` on, or a current setting at a value it does not take (`RETIRED_VALUES`)."""
    out, flat = copy.deepcopy(recorded), flatten(recorded)
    names = {m.name for m in modules} | set(RETIRED_MODULES)
    on = active_in(recorded, modules)
    bad = []
    for name, switch in RETIRED_MODULES.items():
        if flat.get(f"{name}.{switch}"):
            bad.append(f"{name} on ({switch} {flat[f'{name}.{switch}']!r}): that term no longer exists")
        _drop(out, name)
    for key, want in {**RETIRED, **RETIRED_HOST.get(host, {})}.items():
        if key not in flat:
            continue
        owner = _owner(key, names)
        if (owner is None or owner in on) and flat[key] != want:
            bad.append(f"{key} {flat[key]!r} (now always {want!r})")
        _drop(out, key)
    for key, (test, desc) in RETIRED_VALUES.items():
        if key in flat and _owner(key, names) in on and test(flat[key]):
            bad.append(f"{key} {flat[key]!r}: {desc} no longer exists")
    for m in modules:
        if m.Cfg is None:
            continue
        pre = m.name + "."
        for k, t in typing.get_type_hints(m.Cfg).items():
            if typing.get_origin(t) is typing.Literal and (v := flat.get(pre + k, t.__args__[0])) not in t.__args__:
                if m.name in on:
                    bad.append(f"{pre}{k} {v!r}: no longer one of {t.__args__}")
                _drop(out, pre + k)
    if bad:
        raise ValueError(f"{what} trained with settings that no longer exist: " + "; ".join(bad))
    return out


def retire_state(name: str, state: dict) -> dict:
    """A module's checkpoint state (`extra_state`) without its settings in `RETIRED`; raises if one holds another
    value than the one the code always uses."""
    out = dict(state)
    for k in list(out):
        if (key := f"{name}.{k}") in RETIRED:
            if out[k] != RETIRED[key]:
                raise ValueError(f"the checkpoint's {key} is {out[k]!r}: now always {RETIRED[key]!r}")
            del out[k]
    return out


def check_resume(recorded, cfg, allow, upstream, host=None, modules=None):
    """Refuse to resume `recorded` (the run's `cfg.yaml`) if `cfg` differs outside the keys `allow`.
    A key `recorded` lacks compares against its default, except in the `upstream` groups (those
    no module extends). The settings of a module off in both are not compared (they act on nothing), nor those of
    `RETIRED`, which `drop_retired` checks first (`host`: the stage, for its own)."""
    modules = module.discover() if modules is None else modules
    recorded = drop_retired(recorded, modules, host, "the run to resume")
    old, new = flatten(recorded), flatten(cfg)
    dflt = flatten({g: asdict(type(v)()) for g, v in vars(cfg).items()
                    if g not in upstream and is_dataclass(v)})
    names = {m.name for m in modules if m.Cfg is not None}
    idle = names - active_in(recorded, modules) - active_in(asdict(cfg), modules) - {"core.trainer"}
    bad = [k for k in sorted(new) if k not in allow and _owner(k, names) not in idle
           and old.get(k, dflt.get(k)) != new[k]]
    if bad:
        diff = (f"{k}: {old.get(k, dflt.get(k))!r} -> {new.get(k)!r}" for k in bad)
        raise ValueError("cannot resume: " + ", ".join(diff))
