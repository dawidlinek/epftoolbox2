"""Marginal generation cost of gas and coal plants, and the carbon price at which they swap places.

See `FuelCostTransformer` and the docs page `transformers/fuel-cost`.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .base import Transformer

# 1 MMBtu = 1.05505585262 GJ = 0.29307107 MWh (International Table British thermal unit).
MWH_PER_MMBTU = 0.29307107
GAS_UNITS = ("EUR/MWh", "USD/MMBtu")
COAL_UNITS = ("USD/t", "EUR/t")


class FuelCostTransformer(Transformer):
    """Short-run marginal cost of a gas and a coal plant from fuel, carbon and FX columns, and the fuel-switch price.

    **Formulas** (every value from the same row; `x_fuel` is the fuel price in EUR per MWh of fuel heat):

    - `{prefix}_gas_fuel_cost` = gas_fuel / gas_efficiency (EUR/MWh_el), whenever `gas` is given.
    - `{prefix}_gas_cost` = (gas_fuel + carbon * gas_emission_factor) / gas_efficiency, when `carbon` is given too.
    - `{prefix}_coal_fuel_cost`, `{prefix}_coal_cost`: the same for `coal`, the coal price divided by `coal_energy`
      to make it per MWh of heat.
    - `{prefix}_switch_price` (EUR/tCO2) = (gas_fuel_cost - coal_fuel_cost) /
      (coal_emission_factor / coal_efficiency - gas_emission_factor / gas_efficiency): the carbon price at which
      `gas_cost` equals `coal_cost`, when both `gas` and `coal` are given (it needs no carbon column). Above it gas is
      the cheaper plant. NaN on every row when the two emission terms are equal.

    A name always means the same quantity: `*_fuel_cost` is the fuel term alone, `*_cost` the full cost with
    carbon, which is emitted only when `carbon` is given (never a fuel-only value under the full cost's name).

    **No look-ahead of its own.** Each output is computed from the inputs of its own row, with no shift, fill or
    window, so it is known when the latest of its inputs is, and a NaN in any input gives NaN. `FuelSource` columns
    are as known at its issue time on D, so these outputs are too: use them unshifted, `_d-1` for yesterday's.
    `InformationSet.with_source_rules` given this transformer judges each output by the latest rule of its inputs
    (`derived_columns()`).

    **Units.** `gas_unit` "EUR/MWh" (THE, TTF, MIBGAS) or "USD/MMBtu" (World Bank, IMF; 1 MMBtu = 0.29307107 MWh);
    `coal_unit` "USD/t" (API2, World Bank) or "EUR/t". `usd_rate` is a column of US dollars per euro (`fuel_ecb_usd`),
    needed only when a unit is in USD: USD amounts are divided by it. `carbon` is in EUR/tCO2 (EUA).

    **Defaults.** Net efficiencies of a fleet-average plant: 0.50 for gas (between open-cycle and older combined-cycle
    units, about 0.35-0.50, and new CCGTs, about 0.58-0.60) and 0.38 for hard coal (the EU fleet's order of magnitude); emission factors are
    the IPCC 2006 defaults per net calorific value, natural gas 56.1 tCO2/TJ = 0.202 tCO2/MWh and other bituminous coal
    94.6 tCO2/TJ = 0.341 tCO2/MWh; `coal_energy` 6.978 MWh/t is API2's 6,000 kcal/kg NAR (net as received). Each
    parameter is on the basis of the price it is applied to. European gas hubs quote per MWh of gross calorific value
    (GCV), about 1.108 times the net: the defaults read the gas price as if it were net, the usual clean spark spread
    convention. For a strictly gross basis use `gas_efficiency` = 0.50 / 1.108 = 0.451 and `gas_emission_factor` =
    0.202 / 1.108 = 0.182 (the carbon term per MWh_el is unchanged, the fuel term rises by 10.8%). As features of a
    linear model, a common scale on every row matters little; as cost levels, it does.

    Args:
        gas: Column of the gas price, or None for no gas outputs.
        gas_unit: "EUR/MWh" or "USD/MMBtu".
        coal: Column of the coal price, or None for no coal outputs.
        coal_unit: "USD/t" or "EUR/t".
        carbon: Column of the carbon price (EUR/tCO2), or None for fuel-only costs.
        usd_rate: Column of US dollars per euro; required when `gas_unit` or `coal_unit` is in USD, refused otherwise.
        gas_efficiency: Net electrical efficiency of the gas plant, in (0, 1].
        coal_efficiency: Net electrical efficiency of the coal plant, in (0, 1].
        gas_emission_factor: tCO2 per MWh of gas heat.
        coal_emission_factor: tCO2 per MWh of coal heat.
        coal_energy: MWh of heat per tonne of coal on the coal price's basis.
        prefix: Output prefix: `{prefix}_gas_cost`, ... (empty: `gas_cost`, ...).

    Example:
        >>> FuelCostTransformer(gas="fuel_the_gas", coal="fuel_api2_front", carbon="fuel_eua_auction",
        ...                     usd_rate="fuel_ecb_usd").transform(df)
    """

    def __init__(
        self,
        gas: Optional[str] = None,
        gas_unit: str = "EUR/MWh",
        coal: Optional[str] = None,
        coal_unit: str = "USD/t",
        carbon: Optional[str] = None,
        usd_rate: Optional[str] = None,
        gas_efficiency: float = 0.50,
        coal_efficiency: float = 0.38,
        gas_emission_factor: float = 0.202,
        coal_emission_factor: float = 0.341,
        coal_energy: float = 6.978,
        prefix: str = "fuel",
    ):
        self.gas = gas
        self.gas_unit = gas_unit
        self.coal = coal
        self.coal_unit = coal_unit
        self.carbon = carbon
        self.usd_rate = usd_rate
        self.gas_efficiency = gas_efficiency
        self.coal_efficiency = coal_efficiency
        self.gas_emission_factor = gas_emission_factor
        self.coal_emission_factor = coal_emission_factor
        self.coal_energy = coal_energy
        self.prefix = prefix
        self._validate()

    # -- configuration ------------------------------------------------------------------------------------------

    def _validate(self) -> None:
        for name in ("gas", "coal", "carbon", "usd_rate"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"FuelCostTransformer: {name} must be a column name or None, got {value!r}")
        if self.gas is None and self.coal is None:
            raise ValueError("FuelCostTransformer: give `gas`, `coal` or both")
        if self.gas_unit not in GAS_UNITS:
            raise ValueError(f"FuelCostTransformer: gas_unit must be one of {list(GAS_UNITS)}, got {self.gas_unit!r}")
        if self.coal_unit not in COAL_UNITS:
            raise ValueError(
                f"FuelCostTransformer: coal_unit must be one of {list(COAL_UNITS)}, got {self.coal_unit!r}"
            )
        if self._needs_usd() and self.usd_rate is None:
            raise ValueError(
                "FuelCostTransformer: a price in USD needs `usd_rate`, a column of US dollars per euro "
                "(e.g. 'fuel_ecb_usd')"
            )
        if not self._needs_usd() and self.usd_rate is not None:
            raise ValueError(
                f"FuelCostTransformer: usd_rate={self.usd_rate!r} is given but no configured price is in USD"
            )
        for name in ("gas_efficiency", "coal_efficiency"):
            value = self._number(name)
            if not 0 < value <= 1:
                raise ValueError(f"FuelCostTransformer: {name} must be in (0, 1], got {value!r}")
        for name in ("gas_emission_factor", "coal_emission_factor"):
            if self._number(name) < 0:
                raise ValueError(f"FuelCostTransformer: {name} must not be negative, got {getattr(self, name)!r}")
        if self._number("coal_energy") <= 0:
            raise ValueError(f"FuelCostTransformer: coal_energy must be positive, got {self.coal_energy!r}")
        if not isinstance(self.prefix, str):
            raise ValueError(f"FuelCostTransformer: prefix must be a string, got {self.prefix!r}")
        itself = sorted({self.gas, self.coal, self.carbon, self.usd_rate} & set(self.derived_columns()))
        if itself:
            raise ValueError(f"FuelCostTransformer: {itself} are both inputs and outputs (change `prefix`)")

    def _number(self, name: str) -> float:
        value = getattr(self, name)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"FuelCostTransformer: {name} must be a number, got {value!r}")
        if not np.isfinite(value):
            raise ValueError(f"FuelCostTransformer: {name} must be finite, got {value!r}")
        return float(value)

    def _needs_usd(self) -> bool:
        return (self.gas is not None and self.gas_unit.startswith("USD")) or (
            self.coal is not None and self.coal_unit.startswith("USD")
        )

    def _name(self, what: str) -> str:
        return f"{self.prefix}_{what}" if self.prefix else what

    def _gas_inputs(self) -> List[str]:
        return [self.gas] + ([self.usd_rate] if self.gas_unit.startswith("USD") else [])

    def _coal_inputs(self) -> List[str]:
        return [self.coal] + ([self.usd_rate] if self.coal_unit.startswith("USD") else [])

    def derived_columns(self) -> Dict[str, List[str]]:
        """Each output column and the input columns it is computed from, row by row (read by `InformationSet`)."""
        out: Dict[str, List[str]] = {}
        carbon = [self.carbon] if self.carbon is not None else []
        if self.gas is not None:
            out[self._name("gas_fuel_cost")] = self._gas_inputs()
            if carbon:
                out[self._name("gas_cost")] = self._gas_inputs() + carbon
        if self.coal is not None:
            out[self._name("coal_fuel_cost")] = self._coal_inputs()
            if carbon:
                out[self._name("coal_cost")] = self._coal_inputs() + carbon
        if self.gas is not None and self.coal is not None:
            out[self._name("switch_price")] = list(dict.fromkeys(self._gas_inputs() + self._coal_inputs()))
        return out

    def output_columns(self) -> List[str]:
        return list(self.derived_columns())

    def lookback_days(self) -> int:
        """Its output on a row reads the row's own inputs only."""
        return 0

    # -- transform ----------------------------------------------------------------------------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        needed = list(dict.fromkeys(c for c in (self.gas, self.coal, self.carbon, self.usd_rate) if c is not None))
        missing = [c for c in needed if c not in df.columns]
        if missing:
            raise ValueError(
                f"FuelCostTransformer: column(s) {missing} not in the data. Available: {sorted(map(str, df.columns))}"
            )
        outputs = self.output_columns()
        clashes = [c for c in outputs if c in df.columns]
        if clashes:
            raise ValueError(f"FuelCostTransformer would overwrite existing columns: {clashes} (change `prefix`)")

        def column(name: str) -> pd.Series:
            return pd.to_numeric(df[name], errors="raise").astype(float)

        usd = column(self.usd_rate) if self.usd_rate is not None else None
        carbon = column(self.carbon) if self.carbon is not None else None
        out = df.copy()
        fuel: Dict[str, pd.Series] = {}
        if self.gas is not None:
            gas = column(self.gas)
            if self.gas_unit == "USD/MMBtu":
                gas = gas / MWH_PER_MMBTU / usd
            fuel["gas"] = gas
        if self.coal is not None:
            coal = column(self.coal) / float(self.coal_energy)
            if self.coal_unit == "USD/t":
                coal = coal / usd
            fuel["coal"] = coal
        intensity = {}
        for plant, heat in fuel.items():
            efficiency = float(getattr(self, f"{plant}_efficiency"))
            factor = float(getattr(self, f"{plant}_emission_factor"))
            intensity[plant] = factor / efficiency  # tCO2 per MWh_el
            out[self._name(f"{plant}_fuel_cost")] = heat / efficiency
            if carbon is not None:
                out[self._name(f"{plant}_cost")] = (heat + carbon * factor) / efficiency
        if len(fuel) == 2:
            spread = intensity["coal"] - intensity["gas"]
            gap = out[self._name("gas_fuel_cost")] - out[self._name("coal_fuel_cost")]
            out[self._name("switch_price")] = gap / spread if spread != 0 else np.nan
        return out
