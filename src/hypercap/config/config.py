"""
Configuration management for pipe grid optimization.

Usage:
    from config import GridConfig

    # Load defaults only
    cfg = GridConfig()

    # Load with user overrides
    cfg = GridConfig.from_file("my_project.toml")

    # Access values
    cfg.hydraulic.liquid.rel_press_limit_Pa_per_m  → 250
    cfg.hydraulic.gas.compressibility_factor        → 0.95
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List
from typing import Optional
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # pip install tomli for Python <3.11


@dataclass
class CustomInterconnectionType:
    """User-defined interconnection type, configurable via TOML.

    Allows users to register custom coupling technologies without
    writing Python code.  The coupling is currently limited to a
    linear efficiency relationship between the power side and the
    mass-flow side.

    Attributes
    ----------
    name : str
        Unique identifier used as ``ic_type`` in the interconnections
        DataFrame and on graph edges.
    eta : float
        Coupling efficiency (output / input).
    coupling : str
        Coupling formula selector.  ``"linear"`` is the only supported
        value at present.
    power_sign : int
        ``+1`` if the technology *produces* power (e.g. CHP), ``-1`` if
        it *consumes* power (e.g. electrolyzer, heat pump).  Determines
        the sign in the power-balance constraint.
    """
    name: str = ""
    eta: float = 1.0
    coupling: str = "linear"
    power_sign: int = -1


@dataclass
class GeneralConfig:
    """Top-level general (non-physical) options for a grid optimization run.

    Attributes
    ----------
    scaling : str
        Scaling strategy applied to the model (e.g. ``"none"``).
    handle_switches : bool
        Whether switch elements are explicitly modelled.
    clean_graph : bool
        Whether the network graph is cleaned (dead ends removed, etc.).
    use_default_loadcases : bool
        Whether built-in default load cases are used.
    as_dataframe : bool
        Whether pandapower/pandapipes nets are kept as dataframes.
    interconnection : bool
        Whether interconnection (multi-carrier) modelling is enabled.
    one_ic_constraint : bool
        Whether expansion for just one interconnection is allowed.
    heatpumps : bool
        Whether heat-pump elements are enabled.
    electrolyzer : bool
        Whether electrolyzer interconnections are enabled.
    chp : bool
        Whether CHP (combined heat and power) interconnections are enabled.
    custom_ic_types : list[CustomInterconnectionType]
        User-defined interconnection types loaded from config / TOML.
    """
    scaling: str = "none"
    handle_switches: bool = False
    clean_graph: bool = False
    use_default_loadcases: bool = False
    as_dataframe: bool = True
    interconnection: bool = False
    one_ic_constraint: bool = False
    heatpumps: bool = False
    electrolyzer: bool = False
    chp: bool = False
    custom_ic_types: List["CustomInterconnectionType"] = field(default_factory=list)


@dataclass
class LiquidHydraulicConfig:
    """Hydraulic limits and constants for liquid (water) networks.

    Attributes
    ----------
    rel_press_limit_Pa_per_m : float
        Maximum relative pressure gradient along a pipe [Pa/m].
    abs_press_limit_Pa : float
        Absolute pressure upper bound [Pa].
    M_phi : float
        Big-M value for the liquid flow-potential constraint.
    Q_eps_m3_per_s : float
        Volumetric flow regularisation epsilon [m³/s].
    """
    rel_press_limit_Pa_per_m: float = 250.0
    abs_press_limit_Pa: float = 50000.0
    M_phi: float = 200.0
    Q_eps_m3_per_s: float = 1e-6

@dataclass
class CostConfig:
    """Cost coefficients (fixed and variable) for grid assets.

    All monetary values are in EUR. Each asset class has a fixed
    per-km term and a variable term scaled by the asset's rated size.

    Attributes
    ----------
    pipe_fixed_eur_per_km : float
        Fixed pipe cost per kilometre [EUR/km].
    pipe_variable_eur_per_m_km : float
        Pipe cost per metre of diameter per kilometre [EUR/(m·km)].
    pipe_reduction_savings_eur_per_m_km : float
        Savings credited per metre of diameter reduction per kilometre of
        existing pipe that is replaced by a smaller one [EUR/(m·km)]. Zero
        disables rewarding diameter reductions in the objective.
        Deprecated: only takes effect when the deprecated
        ``hydraulic.allow_diameter_reduction`` is enabled.
    power_line_fixed_eur_per_km : float
        Fixed power-line cost per kilometre [EUR/km].
    power_line_variable_eur_per_mva_km : float
        Power-line cost per MVA of rating per kilometre [EUR/(MVA·km)].
    trafo_fixed_eur : float
        Fixed cost of building a slack-transformer expansion [EUR].
        Preliminary default — calibrate for your use case.
    trafo_variable_eur_per_mva : float
        Variable cost of a slack-transformer expansion per MVA of
        added rating [EUR/MVA]. Preliminary default.
    slack_junction_fixed_eur : float
        Fixed cost of building a slack-junction (ext-grid feed-in)
        expansion [EUR]. Preliminary default.
    slack_junction_variable_eur_per_mva : float
        Variable cost of a slack-junction expansion per MW of added
        feed-in capacity [EUR/MW]. Preliminary default.
    ic_fixed_eur : float
        Fixed cost of an interconnection [EUR].
    ic_variable_eur_per_mw : float
        Variable cost of an interconnection per MW [EUR/MW].
    hp_fixed_eur : float
        Fixed cost of a heat pump [EUR].
    hp_variable_eur_per_mw : float
        Variable cost of a heat pump per MW [EUR/MW].
    ely_fixed_eur : float
        Fixed cost of an electrolyzer [EUR].
    ely_variable_eur_per_mw : float
        Variable cost of an electrolyzer per MW [EUR/MW].
    chp_fixed_eur : float
        Fixed cost of a CHP unit [EUR].
    chp_variable_eur_per_mw : float
        Variable cost of a CHP unit per MW [EUR/MW].
    capacity_exceeded_cost_factor : float
        Cost multiplier ``x`` applied to an element's expansion cost when its
        built size exceeds the optional per-element limit (power line:
        ``net.line.max_capacity_mva`` on the built MVA rating; pipe:
        ``net.pipe.max_diameter_m`` on the built diameter). ``1.0`` disables
        the surcharge.
    """
    pipe_fixed_eur_per_km: float = 10_000
    pipe_variable_eur_per_m_km: float = 300_000  # per diameter [m] per km
    pipe_reduction_savings_eur_per_m_km: float = 0.0  # deprecated: per reduced diameter [m] per km
    power_line_fixed_eur_per_km: float = 10_000
    power_line_variable_eur_per_mva_km: float = 3_000
    trafo_fixed_eur: float = 10_000  # ToDo: correct costs
    trafo_variable_eur_per_mva: float = 3_000  # ToDo: correct costs
    slack_junction_fixed_eur: float = 10_000  # ToDo: correct costs
    slack_junction_variable_eur_per_mva: float = 3_000  # ToDo: correct costs
    ic_fixed_eur: float = 500
    ic_variable_eur_per_mw: float = 20_000
    hp_fixed_eur: float = 4_000
    hp_variable_eur_per_mw: float = 1_000_000
    ely_fixed_eur: float = 5_000
    ely_variable_eur_per_mw: float = 500_000
    chp_fixed_eur: float = 8_000
    chp_variable_eur_per_mw: float = 700_000
    capacity_exceeded_cost_factor: float = 1.0


@dataclass
class GasHydraulicConfig:
    """Hydraulic constants and bounds for gas networks.

    Attributes
    ----------
    specific_gas_constant_J_per_kgK : float
        Specific gas constant of the transported gas [J/(kg·K)].
    compressibility_factor : float
        Gas compressibility factor (Z) used in the steady-state equation.
    p_min_bar : float
        Minimum operating pressure [bar].
    p_max_bar : float
        Maximum operating pressure [bar].
    max_dp2_per_m_bar2 : float
        Maximum squared-pressure gradient along a pipe [bar²/m].
    """
    specific_gas_constant_J_per_kgK: float = 518.0
    compressibility_factor: float = 0.95
    p_min_bar: float = 0.8
    p_max_bar: float = 4.0
    max_dp2_per_m_bar2: float = 0.001

    @property
    def M_phi_bar2(self) -> float:
        """Big-M for gas potential: p_max² - p_min² [bar²]."""
        return self.p_max_bar ** 2 - self.p_min_bar ** 2

    @property
    def PA2_TO_BAR2(self) -> float:
        """Conversion factor from Pa² to bar² (1e-10)."""
        return 1e-10


@dataclass
class HydraulicConfig:
    """Hydraulic bounds shared by liquid and gas networks.

    Attributes
    ----------
    min_diameter_m : float
        Minimum admissible pipe diameter [m].
    max_diameter_m : float
        Maximum admissible pipe diameter [m].
    max_flow_velocity_m_per_s : float
        Maximum flow velocity [m/s].
    mdot_max_kg_per_s : float
        Maximum mass flow rate [kg/s].
    gravity_m_per_s2 : float
        Gravitational acceleration [m/s²].
    allow_diameter_reduction : bool
        Whether existing pipe diameters may be reduced. Deprecated: the
        reduction machinery exists but is inactive; keep at ``False``
        unless you explicitly rely on the legacy feature.
    qmax_bridge_margin : float
        Safety margin applied to the tight flow bound of bridge pipes:
        ``q_max = margin * (net injections behind the bridge)``. Set to a
        value ``> 1`` large enough to also cover foreseeable extra draws
        (e.g. interconnections such as CHP units) that are not part of
        the fixed junction injections.
    qmax_eps : float
        Regularisation epsilon of the bridge flow bound [kg/s].
    slack_junction_loading_max_percent : float
        Maximum admissible utilization of a slack junction's feed-in
        capacity (ext grid), applied to existing plus expanded capacity
        [%]. Values below 100 create a strategic reserve.
    liquid : LiquidHydraulicConfig
        Liquid-specific hydraulic settings.
    gas : GasHydraulicConfig
        Gas-specific hydraulic settings.
    """
    min_diameter_m: float = 0.020
    max_diameter_m: float = 0.500
    max_flow_velocity_m_per_s: float = 20.0
    mdot_max_kg_per_s: float = 500.0
    gravity_m_per_s2: float = 9.81
    allow_diameter_reduction: bool = False
    qmax_bridge_margin: float = 1.10
    qmax_eps: float = 1e-6
    slack_junction_loading_max_percent: float = 100.0
    liquid: LiquidHydraulicConfig = field(default_factory=LiquidHydraulicConfig)
    gas: GasHydraulicConfig = field(default_factory=GasHydraulicConfig)


@dataclass
class ThermalConfig:
    """Thermal modelling parameters.

    Attributes
    ----------
    delta_T_K : float
        Design temperature spread across the network [K].
    heat_pump_cop : float
        Coefficient of performance of the heat pumps.
    electrolyzer_eta : float
        Electrical-to-hydrogen efficiency of electrolyzers [-].
    chp_eta_el : float
        Electrical efficiency of CHP units [-].
    chp_eta_th : float
        Thermal efficiency of CHP units [-].
    lhv_h2_J_per_kg : float
        Lower heating value of hydrogen [J/kg].
    lhv_ng_J_per_kg : float
        Lower heating value of natural gas [J/kg].
    """
    delta_T_K: float = 30.0
    heat_pump_cop: float = 2.5
    electrolyzer_eta: float = 0.70
    chp_eta_el: float = 0.40
    chp_eta_th: float = 0.45
    lhv_h2_J_per_kg: float = 120e6
    lhv_ng_J_per_kg: float = 46e6


@dataclass
class ElectricalConfig:
    """Electrical-network settings.

    Attributes
    ----------
    voltage_level_kv : float
        Nominal grid voltage level [kV].
    line_loading_max_percent : float
        Maximum admissible line utilization, applied to existing plus
        expanded rating [%]. Values below 100 create a strategic
        reserve.
    trafo_loading_max_percent : float
        Maximum admissible utilization of a slack (transformer) bus's
        apparent power, applied to existing plus expanded transformer
        rating [%].
    """
    voltage_level_kv: float = 20.0
    line_loading_max_percent: float = 100.0
    trafo_loading_max_percent: float = 100.0


@dataclass
class DiameterBreakpointsConfig:
    """Discrete diameter candidate sets used by the optimization.

    Attributes
    ----------
    liquid_m : list[float]
        Diameter breakpoints for liquid pipes [m].
    gas_m : list[float]
        Diameter breakpoints for gas pipes [m].
    """
    liquid_m: List[float] = field(default_factory=lambda: [
        0.020, 0.025, 0.032, 0.040, 0.050, 0.065, 0.080, 0.100,
        0.125, 0.150, 0.200, 0.250, 0.300, 0.350, 0.400, 0.500
    ])
    gas_m: List[float] = field(default_factory=lambda: [
        0.020, 0.025, 0.032, 0.040, 0.050, 0.065, 0.080, 0.100,
        0.125, 0.150, 0.200, 0.250, 0.300, 0.350, 0.400, 0.500
    ])


@dataclass
class OptimizationConfig:
    """Settings controlling the optimization formulation.

    Attributes
    ----------
    n_diameter_breakpoints : int
        Number of diameter breakpoints selected from the candidate set.
    diameter_breakpoints : DiameterBreakpointsConfig
        Candidate diameter breakpoints for liquid and gas pipes.
    h_disag_ub_floor : float
        Lower-floor value applied to the disaggregation variable upper bound.
    diameter_expansion_eps_m : float
        Minimum diameter expansion [m] required when ``is_pipe_expanded``
        is active. Expansions smaller than this are treated as zero;
        must stay well above solver feasibility tolerance (~1e-6) to
        keep the activation binary meaningful.
    """
    n_diameter_breakpoints: int = 6
    diameter_breakpoints: DiameterBreakpointsConfig = field(
        default_factory=DiameterBreakpointsConfig
    )
    h_disag_ub_floor = 1e-6
    diameter_expansion_eps_m: float = 1e-5


@dataclass
class SolverConfig:
    """Solver selection and tuning parameters.

    Attributes
    ----------
    time_limit_s : int
        Solver wall-clock time limit [s].
    mip_gap : float
        Target relative MIP optimality gap.
    threads : int
        Number of solver threads (0 = solver default).
    name : str
        Solver name (``"scip"`` or ``"gurobi"``). SCIP is the default
        because it is free; Gurobi requires a license.
    io : str
        ``solver_io`` option passed to the Gurobi solver factory.
    feasibility_tol : float
        Solver feasibility tolerance.
    numeric_focus : int
        Gurobi numeric-focus emphasis level.
    tee : bool
        Whether solver log output is streamed to stdout.
    """
    time_limit_s: int = 300
    mip_gap: float = 0.03
    threads: int = 0
    name: str = "scip"             # "scip", "scip_direct", "gurobi"
    io: str = "python"           # solver_io for Gurobi
    feasibility_tol: float = 1e-6
    numeric_focus: int = 1
    tee = True


@dataclass
class GridConfig:
    """Top-level configuration container for a grid optimization job.

    Aggregates all sub-configs (general, hydraulic, thermal, electrical,
    optimization, cost, solver) and exposes shorthand properties for the
    most commonly used values.

    Attributes
    ----------
    general : GeneralConfig
        Non-physical general options.
    hydraulic : HydraulicConfig
        Hydraulic bounds and sub-settings.
    thermal : ThermalConfig
        Thermal modelling parameters.
    electrical : ElectricalConfig
        Electrical-network settings.
    optimization : OptimizationConfig
        Optimization-formulation settings.
    cost : CostConfig
        Asset cost coefficients.
    solver : SolverConfig
        Solver selection and tuning.
    """
    general: GeneralConfig = field(default_factory=GeneralConfig)
    hydraulic: HydraulicConfig = field(default_factory=HydraulicConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    electrical: ElectricalConfig = field(default_factory=ElectricalConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)

    @property
    def PA2_TO_BAR2(self) -> float:
        """Pa²-to-bar² conversion factor, forwarded from the gas config."""
        return self.hydraulic.gas.PA2_TO_BAR2

    @property
    def D_MIN(self) -> float:
        """Minimum pipe diameter [m], forwarded from the hydraulic config."""
        return self.hydraulic.min_diameter_m

    @property
    def D_MAX(self) -> float:
        """Maximum pipe diameter [m], forwarded from the hydraulic config."""
        return self.hydraulic.max_diameter_m

    @property
    def G(self) -> float:
        """Gravitational acceleration [m/s²], forwarded from the hydraulic config."""
        return self.hydraulic.gravity_m_per_s2

    @property
    def MDOT_MAX(self) -> float:
        """Maximum mass flow rate [kg/s], forwarded from the hydraulic config."""
        return self.hydraulic.mdot_max_kg_per_s

    @property
    def MAX_DP_PER_M(self) -> float:
        """Maximum relative pressure gradient [Pa/m], forwarded from liquid config."""
        return self.hydraulic.liquid.rel_press_limit_Pa_per_m

    @property
    def M_PHI_LIQUID(self) -> float:
        """Big-M for liquid flow potential, forwarded from the liquid config."""
        return self.hydraulic.liquid.M_phi

    @property
    def M_PHI_GAS(self) -> float:
        """Big-M for gas flow potential [bar²], forwarded from the gas config."""
        return self.hydraulic.gas.M_phi_bar2

    @property
    def MAX_DP2_PER_M_BAR2(self) -> float:
        """Maximum squared-pressure gradient [bar²/m], forwarded from the gas config."""
        return self.hydraulic.gas.max_dp2_per_m_bar2

    @property
    def qmax_bridge_margin(self) -> float:
        """Bridge-pipe flow-bound margin, forwarded from the hydraulic config."""
        return self.hydraulic.qmax_bridge_margin

    @property
    def qmax_eps(self) -> float:
        """Bridge-pipe flow-bound regularisation epsilon [kg/s]."""
        return self.hydraulic.qmax_eps

    @property
    def Z(self) -> float:
        """Gas compressibility factor, forwarded from the gas config."""
        return self.hydraulic.gas.compressibility_factor

    @property
    def R_GAS(self) -> float:
        """Specific gas constant [J/(kg·K)], forwarded from the gas config."""
        return self.hydraulic.gas.specific_gas_constant_J_per_kgK

    @property
    def Q_EPS(self) -> float:
        """Volumetric flow regularisation epsilon [m³/s], forwarded from liquid config."""
        return self.hydraulic.liquid.Q_eps_m3_per_s

    @property
    def D_BREAKPOINTS_LIQUID(self) -> List[float]:
        """Sorted liquid diameter breakpoints [m]."""
        return sorted(self.optimization.diameter_breakpoints.liquid_m)

    @property
    def D_BREAKPOINTS_GAS(self) -> List[float]:
        """Sorted gas diameter breakpoints [m]."""
        return sorted(self.optimization.diameter_breakpoints.gas_m)

    @classmethod
    def from_file(cls, path: str | Path) -> "GridConfig":
        """Load config from a TOML file, merging with defaults.

        Parameters
        ----------
        path : str | pathlib.Path
            Path to the TOML config file.

        Returns
        -------
        GridConfig
            A config populated with defaults and overridden by the values
            found in ``path``.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "rb") as f:
            user_data = tomllib.load(f)

        cfg = cls()  # start with defaults
        _recursive_update(cfg, user_data)
        return cfg

    @classmethod
    def from_dict(cls, d: dict) -> "GridConfig":
        """Create config from a dictionary (e.g., from kwargs)."""
        cfg = cls()
        _recursive_update(cfg, d)
        return cfg

    def to_dict(self) -> dict:
        """Export full config as nested dict."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """Save current config to a TOML file.

        Parameters
        ----------
        path : str | pathlib.Path
            Destination file path.
        """
        import tomli_w
        path = Path(path)
        with open(path, "wb") as f:
            tomli_w.dump(self.to_dict(), f)


def _recursive_update(obj, data: dict):
    """Update dataclass fields from a nested dict, preserving defaults.

    Parameters
    ----------
    obj : object
        Target dataclass instance to update in place.
    data : dict
        Nested mapping of override values; unknown keys are skipped.
    """
    for key, value in data.items():
        if not hasattr(obj, key):
            continue  # skip unknown keys

        current = getattr(obj, key)

        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            # Recurse into nested dataclass
            _recursive_update(current, value)
        elif key == "custom_ic_types" and isinstance(value, list):
            # Convert TOML list-of-dicts into CustomInterconnectionType instances
            obj.custom_ic_types = [
                CustomInterconnectionType(**item) if isinstance(item, dict) else item
                for item in value
            ]
        elif key == "values" and isinstance(value, list):
            # Handle breakpoint lists stored as {"values": [...]}
            # Parent handles this
            pass
        else:
            setattr(obj, key, value)

    # Special handling for breakpoint lists in TOML format
    bp_obj = getattr(obj, "diameter_breakpoints", None)
    if bp_obj is None and hasattr(obj, "liquid_m"):
        bp_obj = obj
    if bp_obj is not None:
        bp = data.get("diameter_breakpoints_liquid_m")
        if isinstance(bp, dict) and "values" in bp:
            bp_obj.liquid_m = sorted(bp["values"])
        bp = data.get("diameter_breakpoints_gas_m")
        if isinstance(bp, dict) and "values" in bp:
            bp_obj.gas_m = sorted(bp["values"])

def _apply_kwargs_to_config(cfg, kwargs):
    """Map flat kwargs to nested config fields.

    Parameters
    ----------
    cfg : GridConfig
        Config instance to update in place.
    kwargs : dict
        Flat keyword arguments mapped to nested fields via an internal
        lookup table.
    """
    MAP = {
        "min_diameter": lambda c, v: setattr(c.hydraulic, "min_diameter_m", v),
        "use_default_loadcases": lambda c, v: setattr(c.general, "use_default_loadcases", v),
        "rel_press_limit": lambda c, v: setattr(c.hydraulic.liquid, "rel_press_limit_Pa_per_m", v),
        "abs_press_limit": lambda c, v: setattr(c.hydraulic.liquid, "abs_press_limit_Pa", v),
        "max_flow_velocity": lambda c, v: setattr(c.hydraulic, "max_flow_velocity_m_per_s", v),
        "delta_T_K": lambda c, v: setattr(c.thermal, "delta_T_K", v),
        "heat_pump_cop": lambda c, v: setattr(c.thermal, "heat_pump_cop", v),
        "voltage_level_kv": lambda c, v: setattr(c.electrical, "voltage_level_kv", v),
        "specific_gas_constant": lambda c, v: setattr(c.hydraulic.gas, "specific_gas_constant_J_per_kgK", v),
        "compressibility_factor": lambda c, v: setattr(c.hydraulic.gas, "compressibility_factor", v),
        "scaling": lambda c, v: setattr(c.general, "scaling", v),
        "interconnection": lambda c, v: setattr(c.general, "interconnection", v),
        "heatpumps": lambda c, v: setattr(c.general, "heatpumps", v),
        "electrolyzer": lambda c, v: setattr(c.general, "electrolyzer", v),
        "chp": lambda c, v: setattr(c.general, "chp", v),
        "electrolyzer_eta": lambda c, v: setattr(c.thermal, "electrolyzer_eta", v),
        "chp_eta_el": lambda c, v: setattr(c.thermal, "chp_eta_el", v),
        "chp_eta_th": lambda c, v: setattr(c.thermal, "chp_eta_th", v),
        "lhv_h2_J_per_kg": lambda c, v: setattr(c.thermal, "lhv_h2_J_per_kg", v),
        "lhv_ng_J_per_kg": lambda c, v: setattr(c.thermal, "lhv_ng_J_per_kg", v),
        "solver": lambda c, v: setattr(c.solver, "name", v),
        "time_limit": lambda c, v: setattr(c.solver, "time_limit_s", v),
        "mip_gap": lambda c, v: setattr(c.solver, "mip_gap", v),
    }
    for key, value in kwargs.items():
        if key in MAP:
            MAP[key](cfg, value)
