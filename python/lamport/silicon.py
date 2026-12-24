"""Silicon cost model (``silicon-v1``): what a device costs to build, from its resources.

A ``prices-v1`` file prices each resource linearly. A chip architect's costs aren't linear:
SRAM, compute and memory interfaces take die area, and die cost grows faster than area, because
fewer dies fit on a wafer and fewer of them work. A die larger than the reticle can't be made,
and a power cap rules out designs that draw too much. A ``silicon-v1`` file states those
physics with a source on every figure, and :class:`SiliconBook` turns a machine into a cost per
device, a breakdown, and the design rule it breaks, if any.

Per device (``docs/design/silicon-cost.md``):

- **Die area** A = fixed + Σ SRAM capacity · mm²/byte + peak FLOPS · mm²/FLOPS + Σ off-die
  memory interface bandwidth · mm²/(B/s) + Σ link bandwidth · mm²/(B/s).
- **Die cost** = wafer price / (dies per wafer · yield): dies per wafer
  ``pi r^2/A - pi d_eff/sqrt(2A)`` with ``d_eff`` the usable diameter; yield is negative
  binomial, ``(1 + A*D0/alpha)^-alpha``.
- **Memory** = Σ off-die tier capacity · price per byte (HBM, LPDDR, stacked DRAM, ...).
  Host memory, NVMe and remote stores are system costs and aren't counted.
- **Wafer-bonded stacked DRAM** (optional, ``wafer_bonded``): the stacked-DRAM tier is priced
  from its components as ``max_layers`` whole layers bonded onto the logic wafer, not per byte,
  in matched-wafer sites, with the test price charged per bonded stack. The bonded footprint
  grows to hold the tier within that cap and the layer count does not shrink with logic area.
- **Packaging** = a fixed price per device + a price per mm² of die (interposer and substrate).
- **Chiplets** (optional): the logic area may be split into up to ``max`` chiplets, each with
  a die-to-die overhead and an assembly cost; the cheapest count whose dies fit the reticle is
  used, and smaller dies yield better.
- **Power** (at full rate, for the cap and the energy cost) = static + peak FLOPS · J/FLOP +
  Σ tier path bandwidth · J/bit + Σ link bandwidth · J/bit.
- **Energy** (optional) = power · utilisation · lifetime · price per kWh · PUE.

Every term grows with every resource, so cost never falls along an axis and the inverse search
stays exact (``sizing.md``); a machine that breaks the reticle or the power cap is excluded from
the answer, not counted as missing the target.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lamport import _core

CONFIDENCE = ("measured", "vendor_doc", "paper", "vendor_claim", "estimate", "assumed")
ON_DIE = ("sram",)
OFF_DIE = ("hbm", "gddr", "lpddr", "ddr", "stacked_dram")
SYSTEM = ("host", "nvme", "remote_store")
_TOP = {"schema", "description", "currency", "wafer", "area", "memory", "packaging", "power",
        "energy", "chiplets", "wafer_bonded"}  # fmt: skip


def _src(d: Mapping[str, Any], where: str) -> None:
    s = d.get("source")
    if not isinstance(s, dict) or not str(s.get("ref", "")).strip():
        raise ValueError(f"{where}: needs a source with a ref")
    if s.get("confidence") not in CONFIDENCE:
        raise ValueError(f"{where}.source.confidence must be one of {CONFIDENCE}")
    extra = set(s) - {"ref", "confidence"}
    if extra:
        raise ValueError(f"{where}.source: unknown keys {sorted(extra)}")


def _keys(d: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = set(d) - allowed
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)}")


def _num(d: Mapping[str, Any], key: str, where: str, *, positive: bool = False) -> float:
    if key not in d:
        raise ValueError(f"{where}: missing {key!r}")
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{where}.{key} must be a finite number")
    if v < 0 or (positive and v == 0):
        raise ValueError(f"{where}.{key} must be {'> 0' if positive else '>= 0'}")
    return float(v)


def _midpoint(d: Mapping[str, Any], value_key: str, where: str) -> None:
    """A figure published as a range is taken at its midpoint (issue #68).

    ``range: [lo, hi]`` records the published range, in the figure's own units. The value must be
    ``(lo + hi) / 2``, so no file can pick the end of a range that favours it.
    """
    if "range" not in d:
        return
    r = d["range"]
    if (
        not isinstance(r, list)
        or len(r) != 2
        or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in r)
        or not all(math.isfinite(x) for x in r)
    ):
        raise ValueError(f"{where}.range must be [lo, hi], two finite numbers")
    lo, hi = float(r[0]), float(r[1])
    if not 0 <= lo < hi:
        raise ValueError(f"{where}.range must have 0 <= lo < hi")
    mid = (lo + hi) / 2
    if not math.isclose(float(d[value_key]), mid, rel_tol=1e-9):
        raise ValueError(
            f"{where}.{value_key} is {d[value_key]}, but a range is taken at its midpoint: "
            f"{mid:g} for [{lo:g}, {hi:g}]"
        )


def _cap(d: Mapping[str, Any], where: str) -> float:
    """A capacity figure: ``value`` in bytes."""
    return _figure(d, "value", where, positive=True)


def _per(d: Mapping[str, Any], dim: str | None, where: str) -> float:
    if "per" not in d:
        raise ValueError(f"{where}: missing 'per'")
    per = d["per"]
    v = float(per) if dim is None else _core.parse_quantity(dim, str(per))
    if not v > 0:
        raise ValueError(f"{where}.per must be > 0")
    return v


def _rate(d: Any, value_key: str, dim: str | None, where: str) -> float:
    """``value_key`` per ``per`` as a rate per base unit, with its source checked."""
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected a mapping")
    _keys(d, {value_key, "per", "range", "source"}, where)
    _src(d, where)
    v = _num(d, value_key, where)
    _midpoint(d, value_key, where)
    return v / _per(d, dim, where)


def _figure(d: Any, value_key: str, where: str, *, positive: bool = False) -> float:
    if not isinstance(d, dict):
        raise ValueError(f"{where}: expected a mapping")
    _keys(d, {value_key, "range", "source"}, where)
    _src(d, where)
    v = _num(d, value_key, where, positive=positive)
    _midpoint(d, value_key, where)
    return v


@dataclass(frozen=True)
class SiliconBook:
    """A loaded ``silicon-v1`` file. All rates are per base unit (bytes, bytes/s, FLOP/s)."""

    currency: str
    sha256: str
    wafer_price: float
    usable_diameter_mm: float
    d0_per_mm2: float
    alpha: float
    reticle_mm2: float
    fixed_mm2: float
    sram_mm2_per_byte: float
    compute_format: str
    compute_mm2_per_flops: float
    interface_mm2_per_bps: dict[str, float]
    link_mm2_per_bps: float
    memory_price_per_byte: dict[str, float]
    package_fixed: float
    package_per_mm2: float
    static_w: float
    j_per_flop: float
    j_per_bit: dict[str, float]
    link_j_per_bit: float
    power_cap_w: float | None
    energy_price_per_j: float = 0.0  # price per joule over the lifetime, PUE and utilisation in
    max_chiplets: int = 1  # split the die into up to this many chiplets (1: monolithic)
    chiplet_overhead_mm2: float = 0.0  # per chiplet when split: die-to-die PHY, duplicated logic
    chiplet_assembly: float = 0.0  # per chiplet when split: bonding, test, assembly
    wafer_diameter_mm: float = 0.0  # the wafer the file was loaded from
    wafer_bonded: dict[str, float] | None = None  # DRAM layers bonded on the logic wafer
    bonded_scribe_mm: float = 0.0  # dicing street between bonded sites
    bonded_edge_loss_mm: float = 0.0  # unusable edge of the bonded DRAM wafers
    notes: tuple[str, ...] = field(default_factory=tuple)

    # --- the machine's resources ---

    @staticmethod
    def _tiers(m: dict[str, Any]) -> list[dict[str, Any]]:
        return list(m["device"]["tiers"])

    @staticmethod
    def _path_bw(m: dict[str, Any], tier: dict[str, Any]) -> float:
        path = next(p for p in m["device"]["paths"] if p["id"] == tier["path"])
        bw = float(path["read_bytes_per_s"])
        cap = tier.get("read_bytes_per_s")
        return bw if cap is None else min(bw, float(cap))

    def _paths_by_kind(self, m: dict[str, Any]) -> dict[str, float]:
        """Read bandwidth per tier kind, each path counted once."""
        seen: set[str] = set()
        out: dict[str, float] = {}
        for t in self._tiers(m):
            if t["path"] in seen:
                continue
            seen.add(t["path"])
            out[t["kind"]] = out.get(t["kind"], 0.0) + self._path_bw(m, t)
        return out

    @staticmethod
    def _link_bw(m: dict[str, Any]) -> float:
        return sum(float(lv["bytes_per_s"]) for lv in m.get("topology", []))

    def _peak(self, m: dict[str, Any]) -> float:
        peaks = m["device"]["compute"]["peak_flops_per_s"]
        if self.compute_format not in peaks:
            raise ValueError(f"{m['name']}: no peak for {self.compute_format!r}, the format the "
                             "silicon file sizes compute area by")  # fmt: skip
        return float(peaks[self.compute_format])

    def _bonded_tiers(self, m: dict[str, Any]) -> list[dict[str, Any]]:
        if self.wafer_bonded is None:
            return []
        return [t for t in self._tiers(m) if t["kind"] == "stacked_dram"]

    def _layer_bytes(self, area: float, tier: dict[str, Any], bonded_bits: float) -> float:
        """Bytes one bonded layer holds on a die of ``area`` mm²: the layer's capacity per mm²
        times the die area."""
        wb = self.wafer_bonded
        assert wb is not None
        return wb["layer_per_area"] * area

    def _layers(self, area: float, tier: dict[str, Any], bonded_bits: float) -> int:
        cap = float(tier["capacity_bytes"])
        if not cap:
            return 0
        wb = self.wafer_bonded
        assert wb is not None
        ratio = cap / self._layer_bytes(area, tier, bonded_bits)
        layers = math.ceil(ratio - 1e-9 * max(1.0, ratio))
        return min(max(layers, 1), int(wb["max_layers"]))

    def _bonded_bits(self, tiers: list[dict[str, Any]]) -> float:
        """Capacity of the ``stacked_dram`` tiers the bonded stack carries (each tier at most
        once, on its first tier of that kind)."""
        return sum(float(t["capacity_bytes"]) for i, t in enumerate(tiers)
                   if not any(u["kind"] == t["kind"] for u in tiers[:i]))  # fmt: skip

    def stacked_layers(self, m: dict[str, Any]) -> tuple[int, float]:
        """The bonded DRAM layers the device needs and the bytes one holds on its logic die, or
        (0, 0.0) when the file prices stacked DRAM per byte or the machine has no such tier."""
        tiers = self._bonded_tiers(m)
        if not tiers:
            return 0, 0.0
        bits = self._bonded_bits(tiers)
        _, area, _ = self._bonded_split(sum(self.area_mm2(m).values()), tiers, bits)
        first = tiers[0]
        wb = self.wafer_bonded
        assert wb is not None
        floor = float(first["capacity_bytes"]) / (wb["max_layers"] * wb["layer_per_area"])
        return self._layers(floor, first, bits), self._layer_bytes(area, first, bits)

    def _bonded_split(
        self, logic: float, tiers: list[dict[str, Any]], bits: float
    ) -> tuple[int, float, float]:
        """Cheapest split of ``logic`` mm² into chiplets whose dies fit the reticle, each with
        its bonded stack: ``(chiplets, area per die, cost)``; the whole logic as one die when
        none fits (excluded as over the reticle)."""
        wb = self.wafer_bonded
        assert wb is not None
        floor = bits / (wb["max_layers"] * wb["layer_per_area"])
        best: tuple[int, float, float] | None = None
        for n in range(1, self.max_chiplets + 1):
            a = max(logic if n == 1 else logic / n + self.chiplet_overhead_mm2, floor)
            if a > self.reticle_mm2:
                continue
            c = n * (self._bonded_stack(a, tiers, bits)
                     + (self.chiplet_assembly if n > 1 else 0.0))  # fmt: skip
            if best is None or c < best[2]:
                best = (n, a, c)
        if best is not None:
            return best
        a = max(logic, floor)
        return (1, a, self._bonded_stack(a, tiers, bits))

    def check(self, m: dict[str, Any]) -> None:
        """Refuse a machine with a device memory kind the file doesn't cost or that lacks its
        interface area."""
        for t in self._tiers(m):
            k = t["kind"]
            priced = k == "stacked_dram" and self.wafer_bonded is not None
            if k in OFF_DIE and not priced and k not in self.memory_price_per_byte:
                raise ValueError(f"tier {t['name']!r} is {k}, which the silicon file doesn't "
                                 "price")  # fmt: skip
            if k in OFF_DIE and k not in self.interface_mm2_per_bps:
                raise ValueError(f"tier {t['name']!r} is {k}: the silicon file gives no interface "
                                 "area for it")  # fmt: skip
        self._peak(m)

    # --- the model ---

    def area_mm2(self, m: dict[str, Any]) -> dict[str, float]:
        sram = sum(float(t["capacity_bytes"]) for t in self._tiers(m) if t["kind"] in ON_DIE)
        bw = self._paths_by_kind(m)
        iface = sum(self.interface_mm2_per_bps.get(k, 0.0) * v for k, v in bw.items()
                    if k in OFF_DIE)  # fmt: skip
        return {
            "fixed": self.fixed_mm2,
            "sram": sram * self.sram_mm2_per_byte,
            "compute": self._peak(m) * self.compute_mm2_per_flops,
            "memory_interface": iface,
            "links": self._link_bw(m) * self.link_mm2_per_bps,
        }

    def dies_per_wafer(self, area: float) -> float:
        d = self.usable_diameter_mm
        return max(math.pi * (d / 2) ** 2 / area - math.pi * d / math.sqrt(2 * area), 0.0)

    def _yield(self, area: float, d0_per_mm2: float) -> float:
        return float((1 + area * d0_per_mm2 / self.alpha) ** (-self.alpha))

    def yield_(self, area: float) -> float:
        return self._yield(area, self.d0_per_mm2)

    def power_w(self, m: dict[str, Any]) -> float:
        bw = self._paths_by_kind(m)
        mem = sum(self.j_per_bit.get(k, 0.0) * v * 8 for k, v in bw.items())
        return (self.static_w + self._peak(m) * self.j_per_flop + mem
                + self._link_bw(m) * 8 * self.link_j_per_bit)  # fmt: skip

    def die_cost(self, area: float) -> float:
        dpw = self.dies_per_wafer(area)
        y = self.yield_(area)
        return self.wafer_price / (dpw * y) if dpw > 0 and y > 0 else math.inf

    def split(self, area: float) -> tuple[int, float, float]:
        """The cheapest way to build ``area`` mm² of logic: ``(chiplets, area per chiplet, die
        cost including assembly)``, over every chiplet count whose dies fit the reticle. With
        none that fits, the monolithic die (the machine is then excluded)."""
        best: tuple[int, float, float] | None = None
        for n in range(1, self.max_chiplets + 1):
            a = area if n == 1 else area / n + self.chiplet_overhead_mm2
            if a > self.reticle_mm2:
                continue
            c = n * self.die_cost(a) + (n * self.chiplet_assembly if n > 1 else 0.0)
            if best is None or c < best[2]:
                best = (n, a, c)
        return best if best is not None else (1, area, self.die_cost(area))

    def _bonded_stack(self, chiplet: float, tiers: list[dict[str, Any]], bits: float) -> float:
        """One logic die of ``chiplet`` mm² with its bonded DRAM layers, per usable stack:
        AccelStack Eqs. 7, 8 and 13, attach yield on the whole bonded stack."""
        wb = self.wafer_bonded
        assert wb is not None
        sites = min(self.dies_per_wafer(chiplet), self.bonded_sites(chiplet))
        if sites <= 0:
            return math.inf
        dram = wb["wafer_yield"] * self._yield(chiplet, wb["d0_per_mm2"])
        per_layer = wb["dram_wafer_price"] + wb["bond_wafer_price"]
        cost = 0.0
        for i, t in enumerate(tiers):
            cap = float(t["capacity_bytes"])
            share = cap / bits
            floor = cap / (wb["max_layers"] * wb["layer_per_area"])
            layers = self._layers(floor, t, bits)
            per_site = (self.wafer_price * share + layers * per_layer) / sites
            part = per_site + (wb["test_price"] if i == 0 else 0.0)
            good = wb["bond_yield"] ** layers * self.yield_(chiplet) * dram
            cost += part / good if good > 0 else math.inf
        return cost / wb["attach_yield"]

    def bonded_sites(self, area: float) -> float:
        """Whole bonded-stack sites per wafer for a die of ``area`` mm²: the die plus the scribe
        lane, in the usable wafer diameter less the bonding edge loss."""
        pitch = math.sqrt(area) + self.bonded_scribe_mm
        d = self.wafer_diameter_mm - 2 * self.bonded_edge_loss_mm
        return max(math.floor(math.pi * (d / 2) ** 2 / pitch**2
                              - math.pi * d / (math.sqrt(2) * pitch)), 0)  # fmt: skip

    def breakdown(self, m: dict[str, Any]) -> dict[str, float]:
        """Cost per device by part, plus area (mm²), chiplets, yield, dies per wafer and power
        (W)."""
        parts = self.area_mm2(m)
        logic = sum(parts.values())
        bonded = self._bonded_tiers(m)
        if bonded:
            n, chiplet, die = self._bonded_split(logic, bonded, self._bonded_bits(bonded))
        else:
            n, chiplet, die = self.split(logic)
        area = n * chiplet  # silicon, including any die-to-die overhead
        dpw = self.dies_per_wafer(chiplet)
        y = self.yield_(chiplet)
        memory = sum(self.memory_price_per_byte[t["kind"]] * float(t["capacity_bytes"])
                     for t in self._tiers(m)
                     if t["kind"] in OFF_DIE
                     and not (t["kind"] == "stacked_dram" and self.wafer_bonded is not None)
                     )  # fmt: skip
        if bonded:
            bare = n * self.die_cost(chiplet) + (n * self.chiplet_assembly if n > 1 else 0.0)
            memory += max(die - bare, 0.0)
            die = bare
        package = self.package_fixed + self.package_per_mm2 * area
        power = self.power_w(m)
        energy = power * self.energy_price_per_j
        return {
            "die": die, "memory": memory, "package": package, "energy": energy,
            "total": die + memory + package + energy, "area_mm2": area,
            **{f"area_{k}_mm2": v for k, v in parts.items()},
            "yield": y, "dies_per_wafer": dpw, "power_w": power,
            "chiplets": float(n), "chiplet_area_mm2": chiplet,
        }  # fmt: skip

    def per_device(self, m: dict[str, Any]) -> float:
        return self.breakdown(m)["total"]

    def cost(self, m: dict[str, Any]) -> float:
        return float(m["device_count"]) * self.per_device(m)

    def excluded(self, m: dict[str, Any]) -> str | None:
        """The design rule the machine breaks (die over the reticle, power over the cap)."""
        b = self.breakdown(m)
        if b["chiplet_area_mm2"] > self.reticle_mm2:
            split = "" if self.max_chiplets == 1 else f" even as {self.max_chiplets} chiplets"
            return (f"die {b['chiplet_area_mm2']:.0f} mm2 exceeds the {self.reticle_mm2:.0f} mm2 "
                    f"reticle{split}")  # fmt: skip
        if self.power_cap_w is not None and b["power_w"] > self.power_cap_w:
            return f"power {b['power_w']:.0f} W exceeds the {self.power_cap_w:.0f} W cap"
        return None


def _wafer(wf: dict[str, Any], w: str) -> dict[str, Any]:
    _keys(wf, {"price", "diameter_mm", "edge_exclusion_mm", "defect_density_per_cm2",
               "yield_alpha", "reticle_mm2"}, f"{w}: wafer")  # fmt: skip
    diam = _num(wf, "diameter_mm", f"{w}: wafer", positive=True)
    edge = _num(wf, "edge_exclusion_mm", f"{w}: wafer")
    if edge * 2 >= diam:
        raise ValueError(f"{w}: wafer edge exclusion leaves no usable area")
    return {
        "wafer_price": _figure(wf["price"], "value", f"{w}: wafer.price", positive=True),
        "usable_diameter_mm": diam - 2 * edge,
        "d0_per_mm2": _figure(wf["defect_density_per_cm2"], "value",
                              f"{w}: wafer.defect_density_per_cm2") / 100.0,
        "alpha": _figure(wf["yield_alpha"], "value", f"{w}: wafer.yield_alpha", positive=True),
        "reticle_mm2": _figure(wf["reticle_mm2"], "value", f"{w}: wafer.reticle_mm2",
                               positive=True),
    }  # fmt: skip


def _area(ar: dict[str, Any], w: str) -> dict[str, Any]:
    _keys(ar, {"fixed", "sram", "compute", "memory_interface", "links"}, f"{w}: area")
    comp = ar["compute"]
    if not isinstance(comp, dict) or "format" not in comp:
        raise ValueError(f"{w}: area.compute needs a format")
    iface = {}
    for kind, d in (ar.get("memory_interface") or {}).items():
        if kind not in OFF_DIE:
            raise ValueError(f"{w}: area.memory_interface.{kind}: not an off-die memory kind")
        iface[kind] = _rate(d, "mm2", "bytes_per_s", f"{w}: area.memory_interface.{kind}")
    return {
        "fixed_mm2": _figure(ar["fixed"], "mm2", f"{w}: area.fixed"),
        "sram_mm2_per_byte": _rate(ar["sram"], "mm2", "bytes", f"{w}: area.sram"),
        "compute_format": str(comp["format"]),
        "compute_mm2_per_flops": _rate({k: v for k, v in comp.items() if k != "format"}, "mm2",
                                       None, f"{w}: area.compute"),
        "interface_mm2_per_bps": iface,
        "link_mm2_per_bps": _rate(ar["links"], "mm2", "bytes_per_s", f"{w}: area.links")
        if "links" in ar else 0.0,
    }  # fmt: skip


def _power(pw: dict[str, Any], fmt: str, w: str) -> dict[str, Any]:
    _keys(pw, {"static_w", "pj_per_flop", "pj_per_bit", "link_pj_per_bit", "cap_w"}, f"{w}: power")
    pjf = pw["pj_per_flop"]
    if not isinstance(pjf, dict) or pjf.get("format") != fmt:
        raise ValueError(f"{w}: power.pj_per_flop.format must be {fmt!r}, the compute format")
    j_bit = {}
    for kind, d in (pw.get("pj_per_bit") or {}).items():
        if kind not in ON_DIE + OFF_DIE:
            raise ValueError(f"{w}: power.pj_per_bit.{kind}: not a device memory kind")
        j_bit[kind] = _figure(d, "value", f"{w}: power.pj_per_bit.{kind}") * 1e-12
    return {
        "static_w": _figure(pw["static_w"], "value", f"{w}: power.static_w"),
        "j_per_flop": _figure({k: v for k, v in pjf.items() if k != "format"}, "value",
                              f"{w}: power.pj_per_flop") * 1e-12,
        "j_per_bit": j_bit,
        "link_j_per_bit": _figure(pw["link_pj_per_bit"], "value", f"{w}: power.link_pj_per_bit")
        * 1e-12 if "link_pj_per_bit" in pw else 0.0,
        "power_cap_w": _figure(pw["cap_w"], "value", f"{w}: power.cap_w", positive=True)
        if "cap_w" in pw else None,
    }  # fmt: skip


def _energy(en: dict[str, Any], w: str) -> float:
    """Price per joule drawn at full rate, over the lifetime, with utilisation and PUE."""
    _keys(en, {"price_per_kwh", "years", "utilisation", "pue"}, f"{w}: energy")
    kwh = _figure(en["price_per_kwh"], "value", f"{w}: energy.price_per_kwh")
    years = _num(en, "years", f"{w}: energy", positive=True)
    util = _num(en, "utilisation", f"{w}: energy")
    pue = _num(en, "pue", f"{w}: energy", positive=True)
    if util > 1 or pue < 1:
        raise ValueError(f"{w}: energy.utilisation must be <= 1 and pue >= 1")
    return kwh / 3.6e6 * years * 365.25 * 86400 * util * pue


def _chiplets(ch: dict[str, Any], w: str) -> dict[str, Any]:
    _keys(ch, {"max", "overhead_mm2", "assembly"}, f"{w}: chiplets")
    n = ch.get("max")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 64:
        raise ValueError(f"{w}: chiplets.max must be an integer from 1 to 64")
    return {
        "max_chiplets": n,
        "chiplet_overhead_mm2": _figure(ch["overhead_mm2"], "mm2", f"{w}: chiplets.overhead_mm2"),
        "chiplet_assembly": _figure(ch["assembly"], "price", f"{w}: chiplets.assembly"),
    }


def _wafer_bonded(wb: dict[str, Any], w: str) -> dict[str, Any]:
    """The bonded DRAM layer: its components and yields, its capacity and its site geometry."""
    _keys(
        wb,
        {
            "dram_wafer_price",
            "bond_wafer_price",
            "bond_yield",
            "dram_wafer_yield",
            "defect_density_per_cm2",
            "attach_yield",
            "layer_per_area",
            "max_layers",
            "test_price",
            "scribe_mm",
            "edge_loss_mm",
        },
        f"{w}: wafer_bonded",
    )
    if "layer_per_area" not in wb:
        raise ValueError(f"{w}: wafer_bonded: missing 'layer_per_area'")
    if "max_layers" not in wb:
        raise ValueError(f"{w}: wafer_bonded: missing 'max_layers'")
    max_layers = _figure(wb["max_layers"], "value", f"{w}: wafer_bonded.max_layers", positive=True)
    if not max_layers.is_integer():
        raise ValueError(f"{w}: wafer_bonded.max_layers must be an integer")
    y = _figure(wb["dram_wafer_yield"], "value", f"{w}: wafer_bonded.dram_wafer_yield",
                positive=True) if "dram_wafer_yield" in wb else 1.0  # fmt: skip
    return {
        "wafer_yield": y,
        "dram_wafer_price": _figure(wb["dram_wafer_price"], "value",
                                    f"{w}: wafer_bonded.dram_wafer_price", positive=True),
        "bond_wafer_price": _figure(wb["bond_wafer_price"], "value",
                                    f"{w}: wafer_bonded.bond_wafer_price", positive=True),
        "bond_yield": _figure(wb["bond_yield"], "value", f"{w}: wafer_bonded.bond_yield",
                              positive=True),
        "attach_yield": _figure(wb["attach_yield"], "value", f"{w}: wafer_bonded.attach_yield",
                                positive=True),
        "d0_per_mm2": _figure(wb["defect_density_per_cm2"], "value",
                              f"{w}: wafer_bonded.defect_density_per_cm2") / 100.0,
        "test_price": _figure(wb["test_price"], "value", f"{w}: wafer_bonded.test_price"),
        "layer_per_area": _cap(wb["layer_per_area"], f"{w}: wafer_bonded.layer_per_area")
        if "layer_per_area" in wb else None,
        "max_layers": max_layers,
        "scribe_mm": _figure(wb["scribe_mm"], "value", f"{w}: wafer_bonded.scribe_mm")
        if "scribe_mm" in wb else 0.0,
        "edge_loss_mm": _figure(wb["edge_loss_mm"], "value", f"{w}: wafer_bonded.edge_loss_mm")
        if "edge_loss_mm" in wb else 0.0,
    }  # fmt: skip


def load_silicon(path: str | Path) -> SiliconBook:
    """Read a ``silicon-v1`` file strictly: unknown keys refused, a source on every figure."""
    text = Path(path).read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    w = str(path)
    if not isinstance(raw, dict) or raw.get("schema") != "silicon-v1":
        raise ValueError(f"{w}: not a silicon-v1 file")
    _keys(raw, _TOP, w)
    for k in ("currency", "wafer", "area", "packaging", "power"):
        if k not in raw:
            raise ValueError(f"{w}: missing {k!r}")
    if "memory" not in raw and "wafer_bonded" not in raw:
        raise ValueError(f"{w}: missing 'memory'")
    area = _area(raw["area"], w)
    memory = {}
    for kind, d in raw.get("memory", {}).items():
        if kind not in OFF_DIE:
            raise ValueError(f"{w}: memory.{kind}: not an off-die memory kind {OFF_DIE}")
        memory[kind] = _rate(d, "price", "bytes", f"{w}: memory.{kind}")
    wb = _wafer_bonded(raw["wafer_bonded"], w) if "wafer_bonded" in raw else None
    if wb is not None and "stacked_dram" in memory:
        raise ValueError(f"{w}: give memory.stacked_dram or wafer_bonded, not both")
    pk = raw["packaging"]
    _keys(pk, {"per_device", "per_mm2"}, f"{w}: packaging")
    return SiliconBook(
        currency=str(raw["currency"]), sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        **_wafer(raw["wafer"], w), **area, memory_price_per_byte=memory,
        package_fixed=_figure(pk["per_device"], "price", f"{w}: packaging.per_device"),
        package_per_mm2=_figure(pk["per_mm2"], "price", f"{w}: packaging.per_mm2")
        if "per_mm2" in pk else 0.0,
        **_power(raw["power"], area["compute_format"], w),
        energy_price_per_j=_energy(raw["energy"], w) if "energy" in raw else 0.0,
        **(_chiplets(raw["chiplets"], w) if "chiplets" in raw else {}),
        wafer_diameter_mm=float(raw["wafer"]["diameter_mm"]),
        wafer_bonded=wb,
        bonded_scribe_mm=0.0 if wb is None else float(wb["scribe_mm"]),
        bonded_edge_loss_mm=0.0 if wb is None else float(wb["edge_loss_mm"]),
    )  # fmt: skip
