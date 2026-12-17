formulation
===========

HyperCap plans cost-optimal reinforcement and expansion of coupled
electricity, gas and heating networks. This page documents the
mathematical model that the optimizer actually solves: the closed-form
hydraulic equations used to derive capacities and bounds, and the
mixed-integer optimization model assembled from the network graph by
:mod:`hypercap.optimization` with `Pyomo
<https://pyomo.readthedocs.io>`_ [Hart2017]_ and solved by SCIP or Gurobi
(see :doc:`architecture` for how the model is built, and :doc:`manual`
for how to configure a run).

The model minimizes total investment cost subject to operating
constraints for every loadcase. All constraints are linear except for
one convex quadratic *perspective* inequality per pipe diameter
breakpoint, which makes the program a mixed-integer quadratically
constrained program (MIQCP). Investment decisions are shared by all
loadcases while the operational constraints are replicated per
loadcase. Throughout this page the loadcase index is suppressed for
readability; mass flows are in kg/s, volumetric flows in m³/s
(:math:`Q = \dot m / \rho`), pipe diameters in metres and pipe lengths
:math:`L_p` in kilometres.

Friction factor and resistance coefficients
--------------------------------------------

All hydraulic coefficients use the fully-rough (Reynolds-independent)
friction factor in its Nikuradse fully-rough form [Colebrook1939]_ [Nikuradse1933]_

.. math::

   f(D) = \left[ -2\,\log_{10}\!\left( \frac{k}{3.7\,D} \right) \right]^{-2},

where :math:`k` is the pipe roughness. Because the fully-rough factor
does not depend on the Reynolds number, the resistance of a pipe is a
pure function of its diameter: this is what allows the optimizer to
precompute one loss coefficient per candidate diameter. The toolbox
helper :func:`~hypercap.toolbox.equations.nikuradse_lambda_fully_rough` evaluates
the same formula (with the Nikuradse constant 3.71); the model builder
adds its internal variant via ``r_coeff_liquid`` and ``r_coeff_gas``.

For **liquid pipes** (heating water) the pressure loss follows
Darcy–Weisbach with the above friction factor, quadratic in the
volumetric flow:

.. math::

   \Delta h = r\,Q^{2},
   \qquad
   r = \frac{8\,f\,L}{\pi^{2}\,g\,D^{5}} \;\; \mathrm{s^2/m^5} ,

where :math:`\Delta h` is the head loss in metres. The corresponding
pressure budget is expressed as a head budget over the whole pipe,

.. math::

   \gamma^{\max} = \frac{(\Delta p / L)_{\max}}{\rho\,g}\, L .

For **gas pipes** the loss is modelled in the pressure-squared
(Weymouth-type) form [Menon2005]_, quadratic in the mass flow:

.. math::

   p_1^{2} - p_2^{2} = r\,\dot m^{2},
   \qquad
   r = \frac{16\,f\,L\,Z\,R\,T}{\pi^{2}\,D^{5}} \cdot 10^{-10}
   \;\; \mathrm{bar^2\,s^2/kg^2} ,

with the compressibility factor :math:`Z`, the specific gas constant
:math:`R` and the mean fluid temperature :math:`T` (the factor
:math:`10^{-10}` converts Pa² to bar²). The pressure budget per pipe is

.. math::

   \gamma^{\max} = (\Delta p^{2} / L)_{\max}\, L \;\; \mathrm{bar^2} .

The pressure-gradient limits come from the configuration fields
``hydraulic.liquid.rel_press_limit_Pa_per_m`` and
``hydraulic.gas.max_dp2_per_m_bar2``.

Closed-form capacities and velocity limits
------------------------------------------

The closed-form helpers in :mod:`hypercap.toolbox` derive velocity and
capacity bounds from the pressure budgets above. For liquid pipes,
:func:`~hypercap.toolbox.equations.max_velocity_from_dp_per_m` solves the mixed
laminar/turbulent pressure-gradient model

.. math::

   a\,v^{2} + b\,v = \frac{\Delta p}{L},
   \qquad
   a = \frac{f\,\rho}{2\,D}, \quad b = \frac{32\,\eta}{D^{2}},

for its positive root :math:`v_{\max}` (:math:`\eta` is the dynamic
viscosity; the laminar term is kept here because it matters for small
diameters). For gas pipes,
:func:`~hypercap.toolbox.equations.max_velocity_from_dp2_per_m_gas` inverts the
pressure-squared law:

.. math::

   \dot m_{\max} = \sqrt{\frac{(\Delta p^{2}/L)_{\max}\;\pi^{2} D^{5}}
   {16\,f\,Z\,R\,T}},
   \qquad
   v_{\max} = \frac{\dot m_{\max}}{\rho\,A},
   \quad A = \frac{\pi D^{2}}{4} .

Velocities are additionally capped by
``hydraulic.max_flow_velocity_m_per_s``. The transport capacity of a
pipe follows from mass flow times the energy content of the carrier:

.. math::

   P_{\mathrm{th}} = \dot m\,c_p\,\Delta T,
   \qquad
   P_{\mathrm{chem}} = \dot m\,H_{\mathrm{u}},
   \qquad
   S = \sqrt{3}\,U\,I ,

implemented by :func:`~hypercap.toolbox.equations.pipe_capacity_mw`,
:func:`~hypercap.toolbox.equations.gas_pipe_chemical_power_mw` and
:func:`~hypercap.toolbox.equations.electrical_capacity_mw`. These capacities
bound the pipe and line flows in the optimization model and feed the
per-loadcase flow caps.

Diameter discretization
-----------------------

Each pipe chooses its diameter from a per-pipe list of *breakpoints*
:math:`D_1 < \dots < D_K`, log-spaced between
``hydraulic.min_diameter_m`` and ``hydraulic.max_diameter_m`` (the
candidate lists ``optimization.diameter_breakpoints.liquid_m`` /
``gas_m`` are resampled to ``optimization.n_diameter_breakpoints``
points). When diameter reduction is disabled
(``hydraulic.allow_diameter_reduction = false``), breakpoints below the
installed diameter are pruned and the exact installed diameter is
inserted, so existing pipes can only keep or grow their diameter.

Pipe constraints
----------------

**Mass balance.** At every carrier junction the pipe and coupling-asset
mass flows conserve mass for every loadcase:

.. math::

   \sum_{p \in \mathrm{out}} \dot m_p + \sum_{i \in \mathrm{out}} \dot m_i
   - \sum_{p \in \mathrm{in}} \dot m_p - \sum_{i \in \mathrm{in}} \dot m_i
   = \dot m^{\mathrm{dem}} + \dot m^{\mathrm{slack}} ,

where the right-hand side collects the loadcase demand injection and the
slack injection. (Combined heat and power assets transfer gas to hot
water, so their to-side mass flow differs from the feed-side flow and
enters the balance separately.)

**Convex-combination diameter.** With the pipe-built switch
:math:`b_p \in \{0, 1\}`, the segment binaries :math:`z_s` and the
convex weights :math:`\lambda_k \in [0, 1]`:

.. math::

   \sum_{k=1}^{K} \lambda_k = b_p,
   \qquad
   \sum_{s=1}^{K-1} z_s = b_p,

.. math::

   \lambda_1 \le z_1,
   \qquad
   \lambda_k \le z_{k-1} + z_k \;\; (1 < k < K),
   \qquad
   \lambda_K \le z_{K-1},

.. math::

   D_p = \sum_{k=1}^{K} \lambda_k\,D_k .

The adjacency inequalities leave at most two neighbouring weights
positive, so the diameter is a convex combination of two adjacent
breakpoints — an envelope-exact piecewise-linear interpolation of
everything that depends on :math:`D_p` (the standard "lambda"
formulation, equivalent to SOS2 without relying on solver SOS2
support [Vielma2010]_). Unbuilt pipes (:math:`b_p = 0`) get
:math:`\lambda \equiv 0`, hence :math:`D_p = 0` and zero flow.

**Flow bounds.** The mass and volumetric flows obey

.. math::

   |\dot m_p| \le \dot m^{\mathrm{cap}}_{\ell p}\, b_p ,
   \qquad
   |Q_p| \le Q^{\mathrm{cap}}_{\ell p}\, b_p ,

with per-loadcase caps derived from the velocity and pressure-budget
capacities above (and ``hydraulic.mdot_max_kg_per_s``).

**Disaggregated headloss (perspective formulation).** The quadratic loss
law is modelled with normalized per-breakpoint variables
:math:`\hat q_k \in [-1, 1]` and :math:`\hat h_k \in [0, 1]`, scaled by
the per-breakpoint caps :math:`\bar q_k = \min\!\big(q^{\max}_p,
\sqrt{\gamma^{\max} / r_k}\big)` and :math:`\bar h_k = \min\!\big(
\gamma^{\max},\, \max(r_k \bar q_k^{2}, \mathrm{floor})\big)`:

.. math::

   |\hat q_k| \le \lambda_k,
   \qquad
   \hat h_k \le \lambda_k,
   \qquad
   \hat q_k^{2} \le \hat h_k\, \lambda_k ,

.. math::

   \dot m_p = \sum_{k} \bar q_k\, \hat q_k,
   \qquad
   \gamma_p = \sum_{k} \bar h_k\, \hat h_k \le \gamma^{\max}\, b_p .

The third inequality is the only nonlinearity of the model: a convex
rotated second-order (perspective) constraint. Substituting
:math:`\bar h_k = r_k \bar q_k^{2}` shows that it is the perspective
form of the loss law :math:`\gamma \geq r_k q^{2}` — exact at the
breakpoint diameters and the tightest convex envelope between them. The
normalization to unit intervals keeps the constraint matrix
well-scaled: the resistances themselves (which span several orders of
magnitude) appear only in the precomputed caps. The floor (configuration
``optimization.h_disag_ub_floor``) protects degenerate breakpoints from
numerically useless bounds.

**Expansion activation.** The expansion switch :math:`y_p` links to the
diameter without a big-M constant:

.. math::

   \sum_{k \,:\, D_k > D^{\mathrm{inst}}_p} \lambda_k \le y_p,
   \qquad
   D_p - D^{\mathrm{inst}}_p \ge \varepsilon\, y_p,
   \qquad
   y_p \le b_p ,

with the activation threshold ``optimization.diameter_expansion_eps_m``;
diameter changes smaller than :math:`\varepsilon` are deliberately
treated as zero. Existing pipes are fixed to :math:`b_p = 1` and obey
:math:`D_p \ge D^{\mathrm{inst}}_p` when diameter reduction is
disabled. (The optional, deprecated reduction feature additionally
book-keeps :math:`\max(0, D^{\mathrm{inst}}_p - D_p)` with a big-M
scheme.)

Electrical network
------------------

**Linearized power flow.** With the per-unit voltage magnitude
:math:`v` and angle :math:`\theta` at every bus, the active and reactive
line flows follow a linearized (decoupled) model

.. math::

   P_e = S_{\mathrm{base}} \big( g_e\,(v_1 - v_2) - b_e\,(\theta_1 - \theta_2) \big),
   \qquad
   Q_e = S_{\mathrm{base}} \big( -g_e\,(\theta_1 - \theta_2) - b_e\,(v_1 - v_2) \big) ,

where the line admittances are affine functions of the total rated
apparent power :math:`S^{\mathrm{tot}}_e = S^{\max}_e + S^{\mathrm{exp}}_e`
(installed plus expansion), following fitted linear models:

.. math::

   g_e = \frac{0.3353\,S^{\mathrm{tot}}_e - 0.2248}{L_e\,y_{\mathrm{base}}},
   \qquad
   b_e = \frac{-0.4956\,S^{\mathrm{tot}}_e + 3.2479}{L_e\,y_{\mathrm{base}}} .

**Nodal balances.** Kirchhoff's laws hold at every bus for active and
reactive power: the net injection equals the demand plus the signed
power of the interconnection assets attached to the bus, and the net
injection equals the sum of outflows minus inflows.

**Apparent power.** The apparent power is bounded by an octagonal
approximation of the disk :math:`\sqrt{P^{2} + Q^{2}} \le S` with
eight half-planes:

.. math::

   \cos\!\Big(\frac{n\pi}{4}\Big) P + \sin\!\Big(\frac{n\pi}{4}\Big) Q
   \le S^{\mathrm{bound}} ,
   \qquad n = 0, \dots, 7 .

The octagon circumscribes the disk: it is exact along the plane
normals (axes and 45° diagonals), but between two normals it admits an
apparent power up to :math:`1/\cos(\pi/8) \approx 8\,\%` above the
nominal bound — the reason practical studies choose loading reserves
below 100 % (see :doc:`manual`).

**Capacities and loading limits.** For every loadcase, the line flow
:math:`S_e` (bounded through the octagon above) obeys

.. math::

   S_e \le \big( S^{\max}_e + S^{\mathrm{exp}}_e \big)
   \, \frac{\ell^{\mathrm{ln}}}{100},
   \qquad
   S^{\mathrm{exp}}_e \le 100\, b_e ,

with the loading reserve ``electrical.line_loading_max_percent``
:math:`\ell^{\mathrm{ln}}` and the line-built switch :math:`b_e`.
Slack (transformer) buses carry the same octagonal bound on the
apparent power of the net injection
:math:`(P^{\mathrm{tr}}_b, Q^{\mathrm{tr}}_b) = (P_b, Q_b)`, where the
installed rating :math:`S^{\max,\mathrm{tr}}_b` is read from the
pandapower transformer's ``sn_mva`` (the transformer element is folded
onto its low-voltage bus with the ext grid) and the continuous
expansion variable ``trafo_s_expansion_mva`` extends it behind the
binary build switch :math:`b^{\mathrm{tr}}_b`:

.. math::

   S^{\mathrm{tr}}_b \le \big( S^{\max,\mathrm{tr}}_b
        + S^{\mathrm{exp,tr}}_b \big) \, \frac{\ell^{\mathrm{tr}}}{100},
   \qquad
   S^{\mathrm{exp,tr}}_b \le 100\, b^{\mathrm{tr}}_b ,

with ``electrical.trafo_loading_max_percent`` :math:`\ell^{\mathrm{tr}}`.

Slack-side feed-in (pipe networks)
----------------------------------

External feed-in stations (pandapipes ``ext_grid``) become *slack
junctions*. Their per-loadcase injection
:math:`\dot m^{\mathrm{slack}}` enters the mass balances above; its
*energy* content is normalized by the carrier-dependent conversion

.. math::

   x_{sj} = c_p\,\Delta T \quad \text{(heating water)},
   \qquad
   x_{sj} = H_{\mathrm{u}} \quad \text{(fuel gas)},
   \qquad [\mathrm{MW\,s/kg}] ,

stored on the node as ``slack_mw_per_kg_per_s`` (:math:`\Delta T` is
``thermal.delta_T_K``). The existing feed-in capacity is read from the
ext-grid column ``capacity_mw`` [MW]; the optimizer may extend it by
the continuous variable ``slack_junction_expansion_mw``
:math:`\alpha^{\mathrm{MW}}_{sj}` behind the binary build switch
:math:`b^{\mathrm{sj}}_{sj}`:

.. math::

   x_{sj}\, \dot m^{\mathrm{slack}}_{lc,sj}
   \le \big( \mathrm{cap}_{sj} + \alpha^{\mathrm{MW}}_{sj} \big)
        \, \frac{\ell^{\mathrm{sj}}}{100},
   \qquad
   \alpha^{\mathrm{MW}}_{sj} \le 100\, b^{\mathrm{sj}}_{sj} ,

with ``hydraulic.slack_junction_loading_max_percent``
:math:`\ell^{\mathrm{sj}}`. An ext grid without a ``capacity_mw``
entry has zero existing capacity, so any positive feed-in already
requires expansion.

Coupling assets
---------------

Interconnection assets (grid connections, heat pumps, electrolyzers, CHP
units, custom types) couple an electrical bus with a carrier network.
Each asset :math:`i` carries the built switch :math:`b_i`, expansion
variables :math:`\alpha^{\mathrm{MW}}_i` and
:math:`\alpha^{\mathrm{kg}}_i`, and (per loadcase) a power flow
:math:`P_i \geq 0` and a mass flow :math:`\dot m_i \geq 0`, linked with
a constant conversion efficiency :math:`\eta` (the COP for heat pumps)
and the mass-side energy content
:math:`x_i \in \{c_p\,\Delta T,\; H_{\mathrm{u}}\}` [J/kg]:

.. math::

   \eta\, P_i = \dot m_i\, x_i \cdot 10^{-6}
   \qquad \text{(power to carrier, e.g.\ heat pumps, electrolyzers)}

.. math::

   P_i = \eta\, \dot m_i\, x_i \cdot 10^{-6}
   \qquad \text{(carrier to power, e.g.\ CHP)} ,

where ``power_sign`` fixes which side feeds the other in the nodal
balances, and the side sign is flipped for injection-type assets. The
flows respect the installed capacity extended by the expansion (:math:`P_i
\le \mathrm{cap}_i + \alpha^{\mathrm{MW}}_i`, likewise for the mass
flow), the combined capacity is capped by the technical maximum
:math:`\mathrm{cap}^{\max}_i = \dot m^{\max}_i x_i / (\eta \cdot 10^{6})`,
and flow or expansion requires the built switch:

.. math::

   P_i \le \mathrm{cap}^{\max}_i\, b_i,
   \qquad
   \alpha^{\mathrm{MW}}_i \le (\mathrm{cap}^{\max}_i - \mathrm{cap}_i)\, b_i .

With ``general.one_ic_constraint`` enabled, exactly one eligible
(non-decentralized) coupling asset must be built.

Objective
---------

The objective minimizes the total investment cost in millions of EUR
(the internal scale factor :math:`10^{6}` improves solver conditioning):

.. math::

   \min \;
   \frac{1}{10^{6}} \big[
   \underbrace{\sum_{p} L_p \big( c^{\mathrm{pip}}_{\mathrm{fix}}\, y_p
        + c^{\mathrm{pip}}_{\mathrm{var}}\, D_p\, y_p \big)}_{\mathrm{pipes}}
   + \underbrace{\sum_{e} L_e \big( c^{\mathrm{ln}}_{\mathrm{fix}}\, b_e
        + c^{\mathrm{ln}}_{\mathrm{var}}\, S^{\mathrm{exp}}_e \big)}_{\mathrm{power\ lines}}
   + \underbrace{\sum_{tb} \big( c^{\mathrm{tr}}_{\mathrm{fix}}\, b^{\mathrm{tr}}_{tb}
        + c^{\mathrm{tr}}_{\mathrm{var}}\, S^{\mathrm{exp,tr}}_{tb} \big)}_{\mathrm{slack\ transformers}}
   + \underbrace{\sum_{sj} \big( c^{\mathrm{sj}}_{\mathrm{fix}}\, b^{\mathrm{sj}}_{sj}
        + c^{\mathrm{sj}}_{\mathrm{var}}\, \alpha^{\mathrm{MW}}_{sj} \big)}_{\mathrm{slack\ junctions}}
   + \underbrace{\sum_{i} \big( c^{\mathrm{ic}}_{\mathrm{fix}}\, b_i
        + c^{\mathrm{ic}}_{\mathrm{var}}\, \alpha^{\mathrm{MW}}_i \big)}_{\mathrm{coupling\ assets}}
   + \underbrace{\Gamma^{\mathrm{over}}}_{\mathrm{over\text{-}capacity\ surcharge}}
   \big] .

- Pipes pay a fixed cost per kilometre plus a cost per metre of
  (chosen) diameter per kilometre, applied to expanded pipes
  (``cost.pipe_fixed_eur_per_km``, ``cost.pipe_variable_eur_per_m_km``).
  With the deprecated reduction feature enabled, credited savings
  ``cost.pipe_reduction_savings_eur_per_m_km`` per reduced metre of
  diameter are subtracted.
- Power lines pay a fixed cost per kilometre when built
  (``cost.power_line_fixed_eur_per_km``) plus a cost per MVA of added
  rating per kilometre (``cost.power_line_variable_eur_per_mva_km``).
- Slack-side expansions pay a fixed cost when built plus a cost per
  unit of added capacity: slack transformers
  (``cost.trafo_fixed_eur`` / ``cost.trafo_variable_eur_per_mva``) in
  power grids and ext-grid feed-ins
  (``cost.slack_junction_fixed_eur`` /
  ``cost.slack_junction_variable_eur_per_mva``) in pipe networks. The
  shipped defaults of these two pairs are *preliminary placeholders* —
  calibrate them for your use case.
- Coupling assets pay a fixed cost when built plus a cost per expanded
  megawatt, with separate coefficient pairs per technology
  (``cost.ic_fixed_eur`` / ``ic_variable_eur_per_mw`` and the
  ``hp_*``/``ely_*``/``chp_*`` analogues).
- :math:`\Gamma^{\mathrm{over}}` is a surcharge on the share of a
  capacity-limited element that is built *above* its per-element limit
  (pipe ``max_diameter_m``, line ``max_capacity_mva``): the exceeding
  share is priced with the factor ``cost.capacity_exceeded_cost_factor``
  :math:`x`, i.e. :math:`(x-1)\, c^{\mathrm{pip}}_{\mathrm{var}}\,
  d^{\mathrm{over}}_p\, L_p` per pipe and :math:`(x-1)\,
  \big(\tfrac{c^{\mathrm{ln}}_{\mathrm{fix}}}{100} +
  c^{\mathrm{ln}}_{\mathrm{var}}\big)\, S^{\mathrm{over}}_e\, L_e` per
  line — the line surcharge deliberately keeps the legacy coefficient
  of the pre-v0.1.0 objective.

Configuration summary
---------------------

.. list-table::
   :widths: 42 58
   :header-rows: 0

   * - Configuration field
     - Meaning
   * - ``hydraulic.min_diameter_m`` / ``hydraulic.max_diameter_m``
     - Diameter breakpoint range [m]
   * - ``optimization.n_diameter_breakpoints``
     - Number of resampled breakpoints per pipe
   * - ``optimization.diameter_expansion_eps_m``
     - Minimum diameter expansion that counts as built (activation
       threshold :math:`\varepsilon`)
   * - ``optimization.h_disag_ub_floor``
     - Numerical floor for the disaggregated headloss caps
   * - ``hydraulic.max_flow_velocity_m_per_s``
     - Absolute velocity cap used for capacity bounds
   * - ``hydraulic.mdot_max_kg_per_s``
     - Absolute mass-flow cap in the model bounds
   * - ``hydraulic.liquid.rel_press_limit_Pa_per_m``
     - Maximum relative pressure gradient for liquid pipes
   * - ``hydraulic.gas.max_dp2_per_m_bar2``
     - Maximum pressure-squared gradient for gas pipes [bar²/m]
   * - ``hydraulic.allow_diameter_reduction``
     - Whether existing pipes may shrink (deprecated; guards the
       breakpoint pruning and the reduction bookkeeping)
   * - ``electrical.line_loading_max_percent``
     - Maximum admissible utilization of existing-plus-expanded line
       ratings [%]
   * - ``electrical.trafo_loading_max_percent``
     - Maximum admissible utilization of existing-plus-expanded
       slack-transformer ratings [%]
   * - ``hydraulic.slack_junction_loading_max_percent``
     - Maximum admissible utilization of existing-plus-expanded
       ext-grid feed-in capacity [%]
   * - ``cost.trafo_fixed_eur`` / ``cost.trafo_variable_eur_per_mva``
     - Slack-transformer expansion cost (preliminary defaults)
   * - ``cost.slack_junction_fixed_eur`` /
        ``cost.slack_junction_variable_eur_per_mva``
     - Ext-grid (slack-junction) feed-in expansion cost (preliminary
       defaults)
   * - ``cost.capacity_exceeded_cost_factor``
     - Surcharge multiplier on the share built above per-element
       capacity limits

References
----------

.. [Colebrook1939] C. F. Colebrook (1939). Turbulent flow in pipes, with
   particular reference to the transition region between the smooth and
   rough pipe laws. *Journal of the Institution of Civil Engineers*,
   11(4), 133–156.

.. [Nikuradse1933] J. Nikuradse (1933). *Strömungsgesetze in rauhen
   Rohren*. VDI-Forschungsheft 361.

.. [Menon2005] E. S. Menon (2005). *Gas Pipeline Hydraulics*. CRC Press.

.. [Vielma2010] J. P. Vielma, S. Ahmed, G. L. Nemhauser (2010).
   Mixed-integer models for nonseparable piecewise-linear optimization:
   unifying framework and extensions. *Operations Research*, 58(2),
   512–527.

.. [Thurner2018] L. Thurner et al. (2018). pandapower — An open source
   Python tool for convenient modeling, analysis, and optimization of
   electric power systems. *IEEE Transactions on Power Systems*, 33(6),
   6510–6521.

.. [Hart2017] W. E. Hart, C. D. Laird, J.-P. Watson, D. L. Woodruff
   (2017). *Pyomo — Optimization Modeling in Python*, 2nd edition.
   Springer.

See also the open-source simulators HyperCap builds upon: `pandapower
<https://www.pandapower.org>`_ [Thurner2018]_ and `pandapipes
<https://www.pandapipes.org>`_.
