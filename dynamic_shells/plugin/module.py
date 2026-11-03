# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Module protocol, registration, discovery and activation checks.

A module is one contribution: a class with a `Cfg` dataclass whose first field is its switch, plus
hooks the trainer calls in `order`. Its name is also its CLI path: `group.leaf` puts `Cfg` at
`--group.leaf.*`, a bare `group` at `--group.*`. A service (`service = True`) has no switch: it is
active iff an active module `requires` it. A module with `Cfg = None` has no flags. `upstreams` names
the upstream fits it can run on; enabling it on another is a config-time error.
"""

import importlib
import os
import pkgutil
import typing
from dataclasses import dataclass, fields
from typing import ClassVar

REGISTRY: dict[str, type["Module"]] = {}
#: Plug-in packages (or single files) `discover` imports. A package appends its own name in its
#: `__init__`; `DS_PLUGINS` adds more, space-separated.
PLUGINS: list[str] = os.environ.get("DS_PLUGINS", "").split()


class Module:
    name: ClassVar[str] = ""
    order: ClassVar[int]  # unique per stage
    stage: ClassVar[str] = "step"  # mesh terms: "global" | "view", run by the milo loop
    service: ClassVar[bool] = False
    requires: ClassVar[tuple] = ()  # module names: "shared.pivot_graph", "geometry.normal_field"
    lrs: ClassVar[dict] = {}  # {"fg.normals": 2.5e-2} -> --lr.fg.normals
    switches: ClassVar[tuple] = ()  # Cfg fields past the first that only act while the module is on
    #: Where it runs: "som", "d3dgs" (both D3DGS stages) or one stage, "d3dgs.track" / "d3dgs.refine".
    upstreams: ClassVar[tuple] = ("som", "d3dgs")

    @dataclass
    class Cfg:
        w: float = 0.0

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls.group, _, cls.leaf = cls.name.partition(".")

    def __init__(self, cfg):
        self.cfg = cfg

    @classmethod
    def cfg_of(cls, train_cfg):
        if cls.Cfg is None:
            return None
        g = getattr(train_cfg, cls.group)
        return getattr(g, cls.leaf) if cls.leaf else g

    @classmethod
    def enabled(cls, c) -> bool:
        return not cls.service and bool(getattr(c, fields(c)[0].name))

    @classmethod
    def check(cls, cfg):
        """Config-time validation beyond `requires`; gets the whole train cfg."""

    def alloc(self, model): ...
    def setup(self, tr): ...
    def pre_step(self, ctx): ...
    def loss(self, ctx):
        """-> `(weighted scalar, stats)` or None."""
    def weighted(self, ctx, x):
        ctx.stat(f"ds/{self.name}/loss", x.detach())
        return self.cfg.w * x, {}
    def control(self, ctx, edits): ...
    def after_control(self, ctx, ran): ...
    def after_save(self, ctx, path): ...
    def extra_state(self) -> dict:
        return {}
    def load_extra_state(self, d): ...


def register(cls):
    """Add `cls` to the registry. Without an `order` of its own it takes the next free one of its stage: it runs
    after every module registered before it there, and theirs are unchanged."""
    old = REGISTRY.get(cls.name)
    if old is not None:
        raise ValueError(f"module {cls.name} registered by {old.__module__} and {cls.__module__}")
    if "order" not in vars(cls):
        cls.order = 1 + max((m.order for m in REGISTRY.values() if m.stage == cls.stage), default=0)
    REGISTRY[cls.name] = cls
    return cls


def discover() -> list[type[Module]]:
    """Import every plug-in and every file of a plug-in package (except `_*`); -> the registered modules.

    Module files must import CUDA extensions lazily and no upstream, so this runs on a CPU-only
    host and loads no SoM.
    """
    def walk(path, prefix):
        for info in pkgutil.iter_modules(path, prefix):
            if info.name.rpartition(".")[2].startswith("_"):
                continue
            mod = importlib.import_module(info.name)
            if info.ispkg:
                walk(mod.__path__, info.name + ".")

    for name in PLUGINS:
        mod = importlib.import_module(name)
        if hasattr(mod, "__path__"):
            walk(mod.__path__, name + ".")
    return list(REGISTRY.values())


def flag(m, field: str) -> str:
    return f"--{m.name}.{field}".replace("_", "-")


def validate(modules):
    seen, slots = {}, {}
    for m in modules:
        for key, table in ((m.name, seen), ((m.stage, m.order), slots)):
            if key in table:
                raise ValueError(f"modules {table[key]} and {m.name} share {key!r}")
            table[key] = m.name
        if not m.leaf and m.Cfg and not m.service:
            raise ValueError(f"module {m.name}: only a service may sit at a group root")


def _check_literals(m, c):
    for k, t in typing.get_type_hints(type(c)).items():
        if typing.get_origin(t) is typing.Literal and getattr(c, k) not in typing.get_args(t):
            raise ValueError(f"{flag(m, k)} must be one of {typing.get_args(t)}, "
                             f"got {getattr(c, k)!r}")


def runs_on(m, upstream: str) -> bool:
    """`upstream` is one of `m.upstreams`, or a stage of one ("d3dgs.track" of "d3dgs")."""
    return any(upstream == u or upstream.startswith(u + ".") for u in m.upstreams)


def activate(cfg, modules=None, upstream: str = "som") -> list[type[Module]]:
    """The active modules of `cfg` on `upstream`, sorted by `(stage, order)`, after every
    config-time check."""
    modules = discover() if modules is None else modules
    validate(modules)
    by_name = {m.name: m for m in modules}
    for m in modules:
        if m.Cfg:
            _check_literals(m, m.cfg_of(cfg))
    on = {m.name for m in modules if m.enabled(m.cfg_of(cfg))}
    todo = list(on)
    while todo:
        m = by_name[todo.pop()]
        for r in m.requires:
            dep = by_name.get(r)
            if dep is None:
                raise ValueError(f"{m.name} requires {r}, which is not registered")
            if r in on:
                continue
            if not dep.service:
                f0 = fields(dep.Cfg)[0]
                hint = flag(dep, f0.name) + ("" if f0.type in (bool, "bool") else " >0")
                raise ValueError(f"{m.name} requires {r}; add {hint}")
            on.add(r)
            todo.append(r)
    active = sorted((by_name[n] for n in on), key=lambda m: (m.stage, m.order))
    if bad := [m.name for m in active if not runs_on(m, upstream)]:
        raise ValueError(f"not available on {upstream}: " + ", ".join(
            f"{n} (runs on {', '.join(by_name[n].upstreams)})" for n in bad))
    for m in active:
        m.check(cfg)
    return active


def enabled_losses(cfg, modules=None, upstream: str = "som") -> list[str]:
    return [m.name for m in activate(cfg, modules, upstream) if m.loss is not Module.loss]
