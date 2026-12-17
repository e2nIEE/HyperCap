"""Closed-form hydraulic equations used for bounds and physics checks.

The role of each equation in the optimization model is documented
in :doc:`/formulation`.
"""

import math

import numpy as np

def nikuradse_lambda_fully_rough(d_m, k_mm):
    """Nikuradse fully-rough friction factor (no Reynolds dependence).

    Formula::

        1/sqrt(λ) = -2*log10( (k/d)/3.71 )
        λ = [ -2*log10( (k/d)/3.71 ) ]^-2

    Parameters
    ----------
    d_m : float or array_like
        Pipe inner diameter(s) [m].
    k_mm : float or array_like
        Equivalent roughness [mm] (broadcastable to ``d_m``).

    Returns
    -------
    float or numpy.ndarray
        Friction factor(s) ``λ``; ``0.0`` where ``k_mm <= 0`` or
        ``d_m <= 0`` (no turbulent term, leaving only the laminar term).
        Scalar input returns a Python float; array input returns an
        array of the broadcast shape.
    """
    if np.ndim(d_m) == 0 and np.ndim(k_mm) == 0:
        try:
            d = float(d_m)
            k_m = float(k_mm) / 1000.0
            if d <= 0 or k_m <= 0:
                return 0.0
            arg = (k_m / d) / 3.71
            if arg <= 0:
                return 0.0
            return 1.0 / ((-2.0 * math.log10(arg)) ** 2)
        except Exception:
            return 0.0

    d = np.asarray(d_m, dtype=np.float64)
    k = np.asarray(k_mm, dtype=np.float64) / 1000.0
    valid = (d > 0) & (k > 0)
    d_safe = np.where(valid, d, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = np.where(valid, k, 1.0) / 3.71 / d_safe
        lam = np.where(valid, 1.0 / ((-2.0 * np.log10(arg)) ** 2), 0.0)
    return lam


def max_velocity_from_dp_per_m(delta_p_max_pa_per_m, d_m, rho_kg_per_m3, eta_pa_s, k_mm):
    """Solve for maximum velocity from the mixed laminar/turbulent pressure-gradient model.

    Solves ``a*v^2 + b*v = Δp/L`` with::

        a = 0.5 * λ * ρ / d
        b = 32 * η / d^2

    where ``λ`` is the Nikuradse fully-rough friction factor (Re independent).
    The positive root is computed in closed form,
    ``v = (-b + sqrt(b^2 + 4·a·Δp/L)) / (2a)``, which is vectorised. The
    mathematically equivalent ``v = 2·Δp/L / (sqrt(b^2 + 4·a·Δp/L) + b)``
    is used internally because the direct form suffers catastrophic
    cancellation (and evaluates to exactly ``0``) whenever
    ``4·a·Δp/L << b^2``, e.g. for very small diameters.

    Parameters
    ----------
    delta_p_max_pa_per_m : float or array_like
        Maximum allowable pressure gradient [Pa/m].
    d_m : float or array_like
        Pipe inner diameter(s) [m].
    rho_kg_per_m3 : float or array_like
        Fluid density [kg/m³].
    eta_pa_s : float or array_like
        Dynamic viscosity [Pa·s].
    k_mm : float or array_like
        Equivalent roughness [mm].

    Returns
    -------
    float or None, or numpy.ndarray
        Largest positive real root (maximum velocity [m/s]). Scalar
        input returns a Python float, ``0`` for invalid inputs, or
        ``None`` if no positive real root exists. Array input returns
        an array of the broadcast shape with ``0.0`` for invalid
        entries and ``NaN`` where no positive root exists.
    """
    inputs = (delta_p_max_pa_per_m, d_m, rho_kg_per_m3, eta_pa_s, k_mm)
    scalar = all(np.ndim(x) == 0 for x in inputs)

    if scalar:
        try:
            d = float(d_m)
            rho = float(rho_kg_per_m3)
            eta = float(eta_pa_s)
            dpL = float(delta_p_max_pa_per_m)
            if d <= 0 or rho <= 0 or eta <= 0 or dpL <= 0:
                return 0

            lam = nikuradse_lambda_fully_rough(d, k_mm)
            a = 0.5 * lam * rho / d
            b = 32.0 * eta / (d ** 2)

            # If 'a' ~ 0, fall back to laminar-only: b*v = dpL => v = dpL/b
            if abs(a) < 1e-20:
                return dpL / b if b > 0 else None

            # Positive root of a*v^2 + b*v = dpL, written in the
            # cancellation-free form (-b + sqrt(disc))/(2a) is equal to
            # 2*dpL/(sqrt(disc) + b). disc >= b^2 > 0 and dpL > 0, so the
            # denominator is always positive and v > 0.
            disc = b * b + 4.0 * a * dpL
            if disc < 0:
                return None
            v = 2.0 * dpL / (math.sqrt(disc) + b)
            return v if v > 0 else None
        except Exception:
            return None

    dpL_a = np.asarray(delta_p_max_pa_per_m, dtype=np.float64)
    d_a = np.asarray(d_m, dtype=np.float64)
    rho_a = np.asarray(rho_kg_per_m3, dtype=np.float64)
    eta_a = np.asarray(eta_pa_s, dtype=np.float64)
    k_a = np.asarray(k_mm, dtype=np.float64)

    valid = (d_a > 0) & (rho_a > 0) & (eta_a > 0) & (dpL_a > 0)
    d_safe = np.where(valid, d_a, 1.0)
    rho_safe = np.where(valid, rho_a, 1.0)
    eta_safe = np.where(valid, eta_a, 1.0)
    dpL_safe = np.where(valid, dpL_a, 0.0)

    lam = nikuradse_lambda_fully_rough(d_safe, np.where(valid, k_a, 0.0))
    a = 0.5 * lam * rho_safe / d_safe
    b = 32.0 * eta_safe / (d_safe ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Laminar-only: a ~ 0 -> v = dpL / b (NaN where b <= 0)
        laminar = valid & (np.abs(a) < 1e-20)
        v_lam = np.where(b > 0, dpL_safe / np.where(b > 0, b, 1.0), np.nan)

        # Turbulent: positive root of a*v^2 + b*v - dpL = 0, in the
        # cancellation-free form 2*dpL/(sqrt(b^2+4*a*dpL) + b) (the
        # direct form underflows to exactly 0 for small diameters).
        disc = np.maximum(b * b + 4.0 * a * dpL_safe, 0.0)
        v_quad = 2.0 * dpL_safe / (np.sqrt(disc) + b)
        quad_ok = valid & ~laminar & (a != 0) & (v_quad > 0)
        v_quad = np.where(quad_ok, v_quad, np.nan)

        v = np.where(valid, np.nan, 0.0)
        v = np.where(laminar, v_lam, v)
        v = np.where(quad_ok, v_quad, v)
    return v


def max_velocity_from_dp2_per_m_gas(max_dp2_per_m_bar2, d_m, rho, k_mm, Z, R_gas, T_K):
    """Vectorised maximum gas velocity from a dp²/L limit.

    Formula::

        dp²/L = 16·f·Z·R·T / (π²·D⁵) · ṁ²
        ṁ = sqrt(dp²/L · π²·D⁵ / (16·f·Z·R·T))
        v = ṁ / (ρ·A)

    Parameters
    ----------
    max_dp2_per_m_bar2 : float
        Maximum pressure-squared gradient [bar²/m].
    d_m : float or array_like
        Pipe inner diameter(s) [m].
    rho : float or array_like
        Gas density [kg/m³].
    k_mm : float or array_like
        Equivalent roughness [mm].
    Z : float
        Gas compressibility factor [-].
    R_gas : float
        Specific gas constant [J/(kg·K)].
    T_K : float
        Gas temperature [K].

    Returns
    -------
    numpy.ndarray
        Maximum velocity(s) [m/s]; ``0.0`` entries where inputs are invalid.
    """
    d_m = np.asarray(d_m, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    k_mm = np.asarray(k_mm, dtype=np.float64)

    # Convert bar²/m → Pa²/m
    dp2_pa2_per_m = max_dp2_per_m_bar2 * 1e10  # (1 bar = 1e5 Pa)²

    eps = k_mm * 1e-3
    with np.errstate(divide='ignore', invalid='ignore'):
        f = np.where(
            d_m > 0,
            (1.0 / (-2.0 * np.log10(eps / (3.7 * np.maximum(d_m, 1e-12))))) ** 2,
            0.025
        )

    numerator = dp2_pa2_per_m * np.pi ** 2 * d_m ** 5
    denominator = 16.0 * f * Z * R_gas * T_K

    with np.errstate(divide='ignore', invalid='ignore'):
        mdot_max = np.where(denominator > 0, np.sqrt(numerator / denominator), 0.0)

    # v = ṁ / (ρ·A)
    A = 0.25 * np.pi * d_m ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        v_max = np.where((rho > 0) & (A > 0), mdot_max / (rho * A), 0.0)

    return v_max

def pipe_capacity_mw(d_m, rho_kg_per_m3, cp_kj_per_kgK, delta_T_K, v_m_per_s):
    """Thermal transport capacity of a pipe [MW].

    Formula::

        m_dot = ρ * A * v,  A = π·d²/4
        P_W = m_dot * cp * ΔT   (cp in J/(kg·K))
        MW  = P_W / 1e6

    Parameters
    ----------
    d_m : float
        Pipe inner diameter [m].
    rho_kg_per_m3 : float
        Fluid density [kg/m³].
    cp_kj_per_kgK : float
        Specific heat capacity [kJ/(kg·K)].
    delta_T_K : float
        Temperature difference [K].
    v_m_per_s : float
        Flow velocity [m/s].

    Returns
    -------
    float
        Thermal capacity [MW]; ``0`` for invalid inputs, ``None`` on error.
    """
    try:
        d = float(d_m)
        rho = float(rho_kg_per_m3)
        cp_J = float(cp_kj_per_kgK) * 1000.0
        dT = float(delta_T_K)
        v = float(v_m_per_s)
        if d <= 0 or rho <= 0 or cp_J <= 0 or dT <= 0 or v <= 0:
            return 0
        A = math.pi * (d ** 2) / 4.0
        m_dot = rho * A * v
        P_W = m_dot * cp_J * dT
        return P_W / 1e6
    except Exception:
        return None

def gas_pipe_chemical_power_mw(
    d_m,
    rho_kg_per_m3,
    v_m_per_s,
    lhv_j_per_kg
):
    """Chemical energy flow of a gas stream [MW].

    Formula::

        m_dot = ρ * A * v
        Power_W = m_dot * LHV   (LHV in J/kg)
        MW = Power_W / 1e6

    Parameters
    ----------
    d_m : float
        Pipe inner diameter [m].
    rho_kg_per_m3 : float
        Gas density [kg/m³].
    v_m_per_s : float
        Gas velocity [m/s].
    lhv_j_per_kg : float
        Lower heating value [J/kg].

    Returns
    -------
    float
        Chemical power [MW]; ``0.0`` for invalid inputs, ``None`` on error.
    """
    try:
        d = float(d_m)
        rho = float(rho_kg_per_m3)
        v = float(v_m_per_s)
        LHV_J = float(lhv_j_per_kg) #* 1e6

        if d <= 0 or rho <= 0 or v <= 0 or LHV_J <= 0:
            return 0.0

        A = math.pi * (d ** 2) / 4.0
        m_dot = rho * A * v          # kg/s
        P_W = m_dot * LHV_J          # W

        return P_W / 1e6             # MW
    except Exception:
        return None

def electrical_capacity_mw(I_ka, V_kv, power_factor=1.0):
    """Three-phase apparent electrical capacity estimate [MW].

    Uses ``sqrt(3) * I[kA] * V[kV] * PF``.

    Parameters
    ----------
    I_ka : float
        Line current [kA].
    V_kv : float
        Line-to-line voltage [kV].
    power_factor : float, optional
        Power factor (default ``1.0``).

    Returns
    -------
    float or None
        Apparent power [MW]; ``None`` if inputs are missing or invalid.
    """
    if I_ka is None or V_kv is None:
        return None
    try:
        return math.sqrt(3.0) * float(I_ka) * float(V_kv) * float(power_factor)
    except Exception:
        return None



def _gas_pipe_capacity(data: dict, cfg) -> float:
    """Chemical capacity of a gas pipe [MW] using dp²-based velocity.

    Parameters
    ----------
    data : dict
        Pipe data; expects keys ``rho``, ``lhv`` and optionally
        ``pipe_diameter_expanded_m``, ``pipe_friction_mm``, ``tfluid_k``.
    cfg : object
        Configuration with attributes ``MAX_DP2_PER_M_BAR2``, ``Z``,
        ``R_GAS`` and ``hydraulic.max_flow_velocity_m_per_s``.

    Returns
    -------
    float
        Chemical capacity [MW]; ``0.0`` when the expanded diameter is
        non-positive.
    """
    d_m = data.get("pipe_diameter_expanded_m", 0.0)  # expanded, not expansion!
    if d_m <= 0:
        return 0.0

    rho = data["rho"]
    lhv = data["lhv"]
    k_mm = data.get("pipe_friction_mm", 0.1)

    # Geschwindigkeit aus dp²-Limit berechnen
    v_from_dp2 = max_velocity_from_dp2_per_m_gas(
        max_dp2_per_m_bar2=cfg.MAX_DP2_PER_M_BAR2,
        d_m=d_m,
        rho=rho,
        k_mm=k_mm,
        Z=cfg.Z,
        R_gas=cfg.R_GAS,
        T_K=data.get("tfluid_k", 293.15),
    )

    # Minimum of dp²-limit and absolute v_max
    vel = min(v_from_dp2, cfg.hydraulic.max_flow_velocity_m_per_s)

    return gas_pipe_chemical_power_mw(d_m, rho, vel, lhv)