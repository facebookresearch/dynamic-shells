# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The recipe and the datasets, resolved into the flags of one run's stage.

- `configs/recipe.yaml`, the method: `shells`, our settings on both inputs (module flags); `som`, the Shape of Motion
  fit (its schedule and own flags, and the weights that differ there); `d3dgs.track`, the Dynamic 3D Gaussians
  tracker, whole; `d3dgs.refine`, the joint fit of every frame after it; `post`, the meshes made from every fit
  after training besides `live` (per upstream if a mapping).
- `configs/datasets.yaml`: per dataset its upstreams, root, scenes, seeds, data flags, protocol and smoke subset.

A setting is a module flag path (`geometry.depth-normal.w`), which both fits read, or a qualified name: `som.<flag>`,
`d3dgs.track.<flag>`, `d3dgs.refine.<flag>`, `d3dgs.<flag>` (both D3DGS stages), and the schedules `som.epochs`,
`d3dgs.track.iters`, `d3dgs.frames` (the tracker's frames; a refine takes its tracker's) and `d3dgs.refine.epochs`.
Precedence: module defaults < recipe < the dataset's data flags < the scene's flags < the smoke schedule <
overrides; `0`/`false` turns a term off, `null` puts a setting back to its default.

Flags come out canonical: sorted by flag, booleans bare or `--a.no-b`, ints as ints, floats as `repr`, a module setting
at its default or of an inactive module dropped, so equal configs give equal lists. Python + yaml + the module registry
(`dynamic_shells.plugin`, which imports no upstream).
"""

import copy
import functools
import os
import re
import sys
import typing
from dataclasses import fields
from pathlib import Path
from typing import NamedTuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs" / "recipe.yaml"
DATASETS = ROOT / "configs" / "datasets.yaml"

TIERS = ("bench", "smoke")
#: The recipe's sections and the scope each one fills ("" = the module flags both fits read).
SECTIONS = {"shells": "", "som": "som", "d3dgs": "d3dgs", "d3dgs.track": "d3dgs.track", "d3dgs.refine": "d3dgs.refine"}
#: The scopes a target reads, in precedence order.
TARGETS = {"som": ("", "som"), "d3dgs.track": ("d3dgs", "d3dgs.track"), "d3dgs.refine": ("", "d3dgs", "d3dgs.refine")}
SCOPES = ("d3dgs.track", "d3dgs.refine", "d3dgs", "som")
#: Qualified schedule names -> (scope, the upstream's flag).
SCHEDULE = {"som.epochs": ("som", "num-epochs"), "d3dgs.track.iters": ("d3dgs.track", "iters"),
            "d3dgs.frames": ("d3dgs.track", "num-frames"), "d3dgs.refine.epochs": ("d3dgs.refine", "num-epochs")}
SCHEDULE_KEYS = frozenset(f"{s}/{f}" for s, f in SCHEDULE.values())
#: The recipe's name: its D3DGS tracker's (a benchmark's `init/recipe/`).
NAME = "recipe"
#: What SoM's init reads: a fit and its init must agree on these.
SOM_INIT = re.compile(r"data\.(?!data-dir$).*|num-fg|num-bg|num-motion-bases")
#: The meshes made after training (`post`, `scripts.extract RUN NAME`); `live`, training's own, is always made.
POST = re.compile(r"t?qslim|taubin")


class Resolved(NamedTuple):
    flags: list[str]  # canonical
    init: str | None  # the init's name (D3DGS: its tracker; SoM init and fit: `som`; SoM all: None)
    skip: str | None  # why it can't run there (a module of the other upstream)
    post: list[str]  # extra mesh names (stage init: none)
    modules: list[str]  # the active modules


# -- files --------------------------------------------------------------------------------------------------------

@functools.cache
def _yaml(path: Path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def datasets() -> dict:
    """`configs/datasets.yaml`: `{name: {upstreams ([0] the paired one), root, scenes, seeds, data_flags, protocol,
    smoke {scenes, seeds, schedule}, held_out? (Panoptic)}}`."""
    return copy.deepcopy(_yaml(DATASETS))


def data_path(path) -> Path:
    """A data path of `configs/datasets.yaml` or the recipe: as is if absolute, else under the data root (`$DS_DATA`,
    default `data/` in this repo)."""
    p = Path(os.path.expandvars(str(path)))
    return p if p.anchor else Path(os.environ.get("DS_DATA") or ROOT / "data") / p


def _dataset(name: str) -> dict:
    d = _yaml(DATASETS)
    if name not in d:
        raise ValueError(f"dataset {name!r}: one of {', '.join(d)} (configs/datasets.yaml)")
    return d[name]


def scene_dir(dataset: str, scene: str) -> Path:
    """`root/scene` of a listed scene; pass `--data-dir` for another."""
    d = _dataset(dataset)
    if str(scene) not in d["scenes"]:
        raise ValueError(f"{scene!r} is not a {dataset} scene of configs/datasets.yaml: pass --data-dir")
    return data_path(d["root"]) / str(scene)


# -- settings -------------------------------------------------------------------------------------------------------

@functools.cache
def _registry():
    """-> (modules, {flag path: (module, field, type)}, the module names some module requires)."""
    from dynamic_shells.plugin import module

    mods = module.discover()
    table = {}
    for m in mods:
        if m.Cfg:
            hints = typing.get_type_hints(m.Cfg)
            for f in fields(m.Cfg):
                table[module.flag(m, f.name)[2:]] = (m, f.name, hints[f.name])
    return mods, table, frozenset(r for m in mods for r in m.requires)


def _norm(path: str) -> str:
    return path.lstrip("-").replace("_", "-")


def _generic(v):
    """A value with no declared type: numbers from flag text, a whole float as an int (`--num-epochs 20`)."""
    if isinstance(v, (list, tuple)):
        return [_generic(x) for x in v]
    if v is None or isinstance(v, bool):
        return v
    if not isinstance(v, (int, float)):
        try:
            v = float(str(v))
        except ValueError:
            return str(v)
    return int(v) if float(v).is_integer() else float(v)


def _coerce(v, hint):
    if v is None:
        return None
    if typing.get_origin(hint) is typing.Literal:
        for a in typing.get_args(hint):
            if str(a) == str(v):
                return a
        raise ValueError(f"{v!r}: one of {typing.get_args(hint)}")
    if hint is bool:
        if isinstance(v, str):
            if v.lower() in ("true", "1"):
                return True
            if v.lower() in ("false", "0"):
                return False
            raise ValueError(f"{v!r}: not a boolean")
        return bool(v)
    if hint is int:
        f = float(v)
        if not f.is_integer():
            raise ValueError(f"{v!r}: not an integer")
        return int(f)
    if hint is float:
        return float(v)
    if hint is str:
        return str(v)
    return _generic(v)


def _typed(key: str, v):
    ent = _registry()[1].get(key.rpartition("/")[2])
    try:
        return _coerce(v, ent[2]) if ent else _generic(v)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{key}: {e}") from None


def _qualify(path: str, scope: str | None = None) -> str:
    """-> a setting's key: a module flag path, or `scope/flag`. An unqualified upstream flag takes `scope`."""
    path = _norm(path)
    if path in SCHEDULE:
        return "/".join(SCHEDULE[path])
    for s in SCOPES:
        if path.startswith(s + "."):
            return f"{s}/{path[len(s) + 1:]}"
    if path in _registry()[1]:
        return path
    if scope is None:
        raise ValueError(f"{path}: not a module flag; qualify an upstream's flag (som.{path}, d3dgs.refine.{path}, ...)")
    return f"{scope}/{path}"


def _walk(tree: dict, pre: str = ""):
    for k, v in tree.items():
        k = "on" if k is True else str(k)  # YAML reads a bare `on` as true
        if isinstance(v, dict):
            yield from _walk(v, f"{pre}{k}.")
        else:
            yield f"{pre}{k}", v


def _from_tree(tree, scope: str | None = None) -> dict:
    """Nested or dotted keys (a recipe section, overrides) -> settings."""
    out = {}
    for path, v in _walk(tree or {}):
        key = _qualify(path, scope)
        out[key] = _typed(key, v)
    return out


def _from_flags(tokens, scope: str) -> dict:
    """Flag text (`--a.b 1 --c.on --d.no-e`) -> settings; flags no module declares are `scope`'s."""
    tokens, out, i = [str(t) for t in tokens], {}, 0
    while i < len(tokens):
        if not tokens[i].startswith("--"):
            raise ValueError(f"{tokens[i]!r}: expected a --flag")
        j = i + 1
        while j < len(tokens) and not tokens[j].startswith("--"):
            j += 1
        path, vals = _norm(tokens[i][2:]), tokens[i + 1:j]
        if vals:
            v = vals[0] if len(vals) == 1 else vals
        else:
            pre, dot, leaf = path.rpartition(".")
            v = not leaf.startswith("no-")
            path = path if v else pre + dot + leaf[3:]
        key = path if path in _registry()[1] else f"{scope}/{path}"
        out[key] = _typed(key, v)
        i = j
    return out


def _view(layer: dict, target: str) -> dict:
    """The settings of `layer` that `target` reads, as flag paths; `None` = back to the default."""
    out = {}
    for s in TARGETS[target]:
        for k, v in layer.items():
            ks, _, path = k.rpartition("/")
            if ks == s:
                out[path] = v
    return out


def _merge(views) -> dict:
    out = {}
    for view in views:
        for p, v in view.items():
            if v is None:
                out.pop(p, None)
            else:
                out[p] = v
    return out


def _text(v) -> str:
    return repr(v) if isinstance(v, float) else str(v)


def _render(p: str, v) -> list[str]:
    if v is True:
        return [f"--{p}"]
    if v is False:
        pre, dot, leaf = p.rpartition(".")
        return [f"--{pre}{dot}no-{leaf}"]
    return [f"--{p}", *map(_text, v if isinstance(v, list) else [v])]


def _canonical(view: dict, target: str, pinned=frozenset()):
    """-> (canonical flags, active modules, skip) of a target's settings; raises on an unmet `requires`. A setting at
    its default is left out, unless `pinned` (the dataset's or the scene's flags set it: written out, so that a run's
    flags say it whatever comes before them)."""
    from dynamic_shells.plugin.module import runs_on

    mods, table, required = _registry()
    by_name = {m.name: m for m in mods}
    cfgs = {}
    for p, v in view.items():
        if p in table:
            m, f, _ = table[p]
            cfgs.setdefault(m.name, {})[f] = v
    on = {m.name for m in mods if m.Cfg and not m.service and m.enabled(m.Cfg(**cfgs.get(m.name, {})))}
    todo, missing = list(on), []
    while todo:
        m = by_name[todo.pop()]
        for r in m.requires:
            dep = by_name.get(r)
            if dep is None:
                raise ValueError(f"{m.name} requires {r}, which is not registered")
            if r not in on:
                if dep.service:
                    on.add(r)
                    todo.append(r)
                else:
                    missing.append(f"{m.name} requires {r}")
    bad = sorted(n for n in on if not runs_on(by_name[n], target))
    if missing and not bad:
        raise ValueError("; ".join(missing))
    skip = (f"not on {target}: " + ", ".join(f"{n} (runs on {', '.join(by_name[n].upstreams)})" for n in bad)
            if bad else None)
    always = {m.name for m in mods if m.service and m.name not in required}  # core.trainer: read by every host
    keep = {}
    for p, v in view.items():
        if p in table:
            m, f, hint = table[p]
            if m.name not in on | always or (v == _coerce(getattr(m.Cfg(), f), hint) and p not in pinned):
                continue
        keep[p] = v
    return [t for p in sorted(keep) for t in _render(p, keep[p])], sorted(on), skip


def _target(upstream: str, stage: str) -> str:
    if upstream == "som" and stage in ("init", "fit", "all"):
        return "som"
    if upstream == "d3dgs" and stage in ("init", "fit"):
        return {"init": "d3dgs.track", "fit": "d3dgs.refine"}[stage]
    raise ValueError(f"no stage {stage!r} on upstream {upstream!r}: init|fit (and SoM all)")


# -- recipe ---------------------------------------------------------------------------------------------------------

def _recipe_layer(tree: dict) -> dict:
    """A recipe's settings: its sections, each filling its scope (`SECTIONS`)."""
    if extra := set(tree) - set(SECTIONS) - {"post"}:
        raise ValueError(f"recipe: {', '.join(sorted(map(str, extra)))} outside its sections {', '.join(SECTIONS)}")
    shells = _from_tree(tree.get("shells"))
    if scoped := [k for k in shells if "/" in k]:
        raise ValueError(f"recipe shells: module flags only, not {', '.join(scoped)}")
    return {**shells, **_from_tree({k: v for k, v in tree.items() if k not in ("shells", "post")})}


@functools.cache
def _recipe(path: Path) -> dict:
    return _recipe_layer(_yaml(path))


def _stage_view(view: dict, upstream: str, stage: str) -> dict:
    if (upstream, stage) == ("som", "init"):  # SoM's init reads its data and sizes only
        return {p: v for p, v in view.items() if SOM_INIT.fullmatch(p)}
    return view


# -- resolution -------------------------------------------------------------------------------------------------

def post_names(post, upstream: str | None = None) -> list[str]:
    """A `post` list: mesh names, optionally per upstream (`{som: [...], d3dgs: [...]}`)."""
    if isinstance(post, dict):
        if bad := set(post) - {"som", "d3dgs"}:
            raise ValueError(f"post: unknown upstream {', '.join(sorted(bad))}")
        if upstream not in ("som", "d3dgs"):
            raise ValueError("an upstream is required for an upstream-specific post list")
        post = post.get(upstream)
    names = [str(n) for n in post or []]
    if bad := [n for n in names if not POST.fullmatch(n)]:
        raise ValueError(f"post: {', '.join(bad)} not one of tqslim, qslim, taubin")
    return names


def settings(root: dict, own: dict, upstream: str, stage: str, tier: str, dataset: str | None,
             overrides: dict | None, scene: str | None = None) -> tuple[dict, set]:
    """The flag paths and values of `upstream`'s stage from the settings `root` (a recipe's layer) and `own` (more
    settings over the dataset's and the scene's flags; `{}` for the recipe), and the paths the dataset's or the
    scene's flags set."""
    target = _target(upstream, stage)
    if tier not in TIERS:
        raise ValueError(f"tier {tier!r}: one of {', '.join(TIERS)}")
    layers = [root, {}, own]
    if dataset is not None:
        d = _dataset(dataset)
        if upstream not in d["upstreams"]:
            raise ValueError(f"dataset {dataset} runs on {', '.join(d['upstreams'])}, not {upstream}")
        scope = "som" if upstream == "som" else "d3dgs"
        layers[1] = _from_flags(d.get("data_flags") or [], scope)
        if scene is not None:  # the scene's own flags, over the dataset's (`own` still wins)
            layers.insert(2, _from_flags(scene_flags(dataset).get(str(scene)) or [], scope))
    if tier == "smoke":
        if dataset is None:
            raise ValueError("tier smoke needs the dataset (its smoke schedule)")
        layers.append(_from_tree(_dataset(dataset)["smoke"].get("schedule")))
    layers.append(_from_tree(overrides))
    pinned = set(_stage_view(_merge(_view(layer, target) for layer in layers[1:3 if scene is not None else 2]),
                             upstream, stage)) if dataset is not None else set()
    return _stage_view(_merge(_view(layer, target) for layer in layers), upstream, stage), pinned


def scene_flags(dataset: str) -> dict:
    """`{scene: [flag, ...]}`: the dataset's `scene_flags` (configs/datasets.yaml), each a scene of its `scenes`."""
    d = _dataset(dataset)
    out = {str(k): v for k, v in (d.get("scene_flags") or {}).items()}
    if bad := sorted(set(out) - {str(s) for s in d.get("scenes") or []}):
        raise ValueError(f"dataset {dataset}: scene_flags for {', '.join(bad)}, not among its scenes")
    return out


def canonical(view: dict, upstream: str, stage: str, pinned=frozenset()):
    """-> (canonical flags, active modules, skip) of a stage's settings (`settings`); refuses a seed."""
    flags, modules, skip = _canonical(view, _target(upstream, stage), pinned)
    if "--core.trainer.seed" in flags:
        raise ValueError("sets --core.trainer.seed; seeds come from configs/datasets.yaml (train --seed)")
    return flags, modules, skip


def init_name(upstream: str, stage: str) -> str | None:
    """The init a recipe run's stage reads: the recipe's tracker on D3DGS, SoM's init (`som`) on SoM, none for SoM
    `all`."""
    _target(upstream, stage)
    if upstream == "d3dgs":
        return NAME
    return None if stage == "all" else "som"


def resolve(upstream: str, stage: str, tier: str = "bench", dataset: str | None = None,
            overrides: dict | None = None, scene: str | None = None, config=None) -> Resolved:
    """One run's stage of the recipe on `upstream`: its canonical flags, with the stage's schedule, the dataset's data
    flags, the scene's flags, the smoke schedule (tier smoke) and `overrides` (qualified names), and its `post`.
    `config`: another recipe file, sectioned as `configs/recipe.yaml`, in its place (`scripts.train --config`)."""
    path = RECIPE if config is None else Path(config)
    view, pinned = settings(_recipe(path), {}, upstream, stage, tier, dataset, overrides, scene)
    flags, modules, skip = canonical(view, upstream, stage, pinned)
    post = [] if stage == "init" else post_names(_yaml(path).get("post"), upstream)
    return Resolved(flags, init_name(upstream, stage), skip, post, modules)


def module_dirs(names) -> list[str]:
    """The folders (repo-relative where inside it) of the modules `names`."""
    mods = {m.name: m for m in _registry()[0]}
    out = set()
    for n in names:
        d = Path(sys.modules[mods[n].__module__].__file__).resolve().parent
        out.add(d.relative_to(ROOT).as_posix() if d.is_relative_to(ROOT) else str(d))
    return sorted(out)
