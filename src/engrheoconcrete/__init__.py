"""engrheoconcrete: Computational Rheology and Processing of Concrete.

A 24-chapter Learning-by-Computing Python library and MyST open textbook covering:
    - Chapter 00: Foundations primer (fresh concrete stress, plug flow, and NumPy/SciPy from zero)
    - Part I   (Ch 01-05): Constitutive rheology, thixotropy, and Couette inverse viscometry
    - Part II  (Ch 06-10): Physics and simulation of concrete flowability tests
    - Part III (Ch 11-15): Single- and two-fluid pipeline concrete pumping and dies
    - Part IV  (Ch 16-20): 3D concrete printing extrusion, buildability, and hardened mechanics
    - Part V   (Ch 21-23): Discrete coarse-aggregate jamming/DEM, pipeline networks/transients, and UB/LB FELA duality

Plotting utilities are lazy-loaded via PEP 562 ``__getattr__`` so the minimal
core package depends solely on ``numpy`` and ``scipy``.
"""

from __future__ import annotations

from typing import Any

from .constitutive import (
    chateau_ovarlez_yield_stress,
    krieger_dougherty_viscosity,
    UnifiedYieldStressFluid,
)
from .thixotropy import (
    RousselThixotropyParams,
    common_abscissa_hysteresis_area,
    perzyna_evp_step_response,
    simulate_roussel_thixotropy,
    simulate_stepped_vs_ramp_protocol,
)
from .couette import (
    CouetteGeometry,
    couette_angular_velocity_single,
    couette_high_speed_intercept_g_inf,
    couette_speed_casson,
    couette_speed_modified_bingham_closed_form,
    couette_speed_parabolic,
    couette_speed_reiner_riwlin,
    couette_speed_robertson_stiff,
    couette_speed_rps,
    couette_torque_for_speed,
    couette_torque_heirman_approx,
    critical_plug_speed_rps,
)
from .couette_inverse import (
    HEIRMAN_2009_SCC_TABLE3,
    SKADSEM_2019_FANN35_TABLE1,
    convert_heirman_2009_with_ci,
    fit_couette_parametric_exact,
    fit_heirman_decoupled_hb,
    fit_parabolic_plug_pruned,
    skadsem_bob_wall_shear_rates,
    tikhonov_couette_nonparametric,
)
from .tribometry import (
    WANG_2023_CONTEC_TABLE2_3,
    TwoFluidCouetteConfig,
    estimate_twofluid_couette_ll,
    solve_2d_polar_ribbed_couette,
    two_fluid_couette_speed_rps,
    two_fluid_couette_torque_for_speed,
)
from .slump import (
    SlumpConeGeometry,
    conical_slump_1d_exact,
    cylindrical_slump_pashias_exact,
    ferraris_delarrard_abrams_yield_stress_fit,
    invert_yield_stress_from_slump_1d,
    roussel_2006_abrams_yield_stress_fit,
)
from .spreading import (
    PENG_2021_PASTE_SPREAD_DATA,
    huppert_1982_newtonian_radius,
    roussel_coussot_arrest_profile,
    roussel_coussot_arrest_radius,
    roussel_coussot_spread_yield_stress,
    simulate_axisymmetric_slump_flow_pde,
    viscoplastic_lubrication_flux,
)
from .channel_formwork import (
    lcpc_box_analytical_profile,
    ovarlez_roussel_formwork_pressure,
    simulate_planar_channel_dambreak_pde,
)
from .confined_tests import (
    VFunnelGeometry,
    simulate_lbox_rebar_passing_pde,
    simulate_vfunnel_efflux,
)
from .squeeze_plastometry import (
    ParallelPlateGeometry,
    btrheom_torque_closed_form,
    btrheom_torque_quadrature,
    fit_btrheom_rheology,
    scott_powerlaw_squeeze_force,
    squeeze_force_noslip_lubrication,
    squeeze_force_perfect_slip,
    stefan_newtonian_squeeze_force,
)
from .pipe_single import (
    modified_pressure_gradient,
    q_hp_single_fluid,
    q_hp_tozzi_hartt,
    single_fluid_radial_profile,
    solve_single_fluid_pressure_gradient,
    weissenberg_rabinowitsch_wall_shear_rate,
)
from .pipe_twofluid import (
    BURJ_KHALIFA_VERTICAL_TEST,
    KWON_2013_FIELD_TESTS,
    ZHAIDARBEK_2023_TABLE1,
    PumpingRadialProfile,
    TwoFluidPipeConfig,
    compute_twofluid_radial_profiles,
    kaplan_2005_piecewise_linear_pressure_gradient,
    kaplan_approx_flow_rate,
    khatib_khayat_2021_eq29_flow_rate,
    kwon_2013_bingham_flow_rate,
    solve_pressure_gradient_for_flow_rate,
    two_fluid_flow_rate,
)
from .sipm import (
    simulate_phillips_sipm_transient_pde,
    solve_phillips_sipm_steady_bvp,
    stratified_sipm_flow_and_effective_ll,
)
from .ll_identifiability import (
    estimate_lubrication_layer_multi_pipe,
    profile_likelihood_ell_grid,
    propagate_rheology_covariance_to_pumping,
    pumping_ll_fisher_information,
    thin_layer_slip_conductance,
)
from .nozzles_dies import (
    concentric_annulus_newtonian_exact_q,
    nozzle_extrusion_pressure_drop,
    rectangular_duct_newtonian_exact_q,
    solve_2d_rectangular_die_viscoplastic,
    solve_helical_annular_printhead,
)
from .swell import (
    COMMINAL_2018_TABLE3_CARREAU,
    COMMINAL_2018_TABLE4_OLDROYDB,
    COMMINAL_2018_TABLE5_GIESEKUS,
    PlanarSwellResult,
    StructuredQ2Q1Grid,
    build_swell_grid,
    giesekus_planar_extensional_viscosity,
    giesekus_shear_functions,
    roussel_3dcp_extrusion_regime,
    solve_carreau_swell,
    solve_fully_developed_inlet,
    solve_viscoelastic_swell,
    tanner_planar_swell,
)
from .evp_deposition import (
    HAGHIGHAT_2027_PRINTABLE_PASTES,
    SYNTHETIC_CORESHELL_MORTARS,
    LayerDepositionSnapshot,
    MortarEVPParams,
    coreshell_pumping_memory_yield_stress,
    filament_speed_ratio_diagnostics,
    simulate_multilayer_3dcp,
)
from .curing_buckling import (
    CELESTIAL_BODIES,
    GREENHILL_SELF_WEIGHT_FACTOR,
    JSC1A_CASES,
    LMS1_GEOPOLYMER,
    MOLLAH_2026_TABLE4_LMS1,
    RegolithMixture,
    RegolithPrintResult,
    greenhill_uniform_wall_critical_height,
    simulate_regolith_printing,
    solve_suiker_wall_stability,
)
from .reinforced_beams import (
    BEAM_CONFIGS,
    BeamConfigSpec,
    BeamFEMResult,
    ContinuumCM2DParams,
    InterfaceIFM2DParams,
    RebarParams,
    rankine_hill_equivalent_tensile_stress,
    solve_beam_fem,
)
from .truss_fela import (
    MINIMASS_BEAMS,
    PRANDTL_EXACT_NC,
    CFTFormForceResult,
    MinimassAnalysisResult,
    MinimassBeamSpec,
    analyze_minimass_beam,
    compute_stepped_chord_capacity_curve,
    concrete_properties_from_cube,
    solve_2d_lower_bound_fela_punch,
    solve_cft_graphic_statics,
)
from .aggregate_jamming import (
    AggregateSizeClass,
    DEMContactParams,
    analytical_spring_dashpot_restitution,
    fuller_thompson_grading,
    roussel_2009_blocking_probability,
    simulate_2d_dem_particles,
    simulate_rebar_gate_dem,
    single_arch_bridging_probability,
)
from .pipeline_network import (
    ElbowBendSegment,
    StraightPipeSegment,
    TaperedReducerSegment,
    concrete_effective_wave_speed,
    dual_piston_flow_waveform,
    elbow_bend_pressure_drop,
    evaluate_boom_pipeline_circuit,
    simulate_1d_moc_piston_pumping,
)
from .upper_bound_fela import (
    bracket_2d_fela_punch,
    directional_edge_slip_cohesion_ratio,
    solve_2d_upper_bound_fela_punch,
)

__version__ = "1.4.4"

_PLOTTING_EXPORTS = {
    "PALETTE",
    "set_plot_style",
    "panel_label",
    "slope_triangle",
}

__all__ = [
    "__version__",
    "UnifiedYieldStressFluid",
    "krieger_dougherty_viscosity",
    "chateau_ovarlez_yield_stress",
    "RousselThixotropyParams",
    "simulate_roussel_thixotropy",
    "simulate_stepped_vs_ramp_protocol",
    "common_abscissa_hysteresis_area",
    "perzyna_evp_step_response",
    "CouetteGeometry",
    "couette_angular_velocity_single",
    "couette_speed_rps",
    "couette_torque_for_speed",
    "critical_plug_speed_rps",
    "couette_speed_reiner_riwlin",
    "couette_speed_casson",
    "couette_speed_robertson_stiff",
    "couette_speed_parabolic",
    "couette_speed_modified_bingham_closed_form",
    "couette_torque_heirman_approx",
    "couette_high_speed_intercept_g_inf",
    "convert_heirman_2009_with_ci",
    "fit_couette_parametric_exact",
    "fit_heirman_decoupled_hb",
    "fit_parabolic_plug_pruned",
    "tikhonov_couette_nonparametric",
    "skadsem_bob_wall_shear_rates",
    "HEIRMAN_2009_SCC_TABLE3",
    "SKADSEM_2019_FANN35_TABLE1",
    "TwoFluidCouetteConfig",
    "two_fluid_couette_speed_rps",
    "two_fluid_couette_torque_for_speed",
    "estimate_twofluid_couette_ll",
    "solve_2d_polar_ribbed_couette",
    "WANG_2023_CONTEC_TABLE2_3",
    "SlumpConeGeometry",
    "cylindrical_slump_pashias_exact",
    "conical_slump_1d_exact",
    "invert_yield_stress_from_slump_1d",
    "ferraris_delarrard_abrams_yield_stress_fit",
    "roussel_2006_abrams_yield_stress_fit",
    "roussel_coussot_spread_yield_stress",
    "roussel_coussot_arrest_radius",
    "roussel_coussot_arrest_profile",
    "huppert_1982_newtonian_radius",
    "viscoplastic_lubrication_flux",
    "simulate_axisymmetric_slump_flow_pde",
    "PENG_2021_PASTE_SPREAD_DATA",
    "lcpc_box_analytical_profile",
    "simulate_planar_channel_dambreak_pde",
    "ovarlez_roussel_formwork_pressure",
    "VFunnelGeometry",
    "simulate_vfunnel_efflux",
    "simulate_lbox_rebar_passing_pde",
    "ParallelPlateGeometry",
    "btrheom_torque_closed_form",
    "btrheom_torque_quadrature",
    "fit_btrheom_rheology",
    "squeeze_force_perfect_slip",
    "stefan_newtonian_squeeze_force",
    "scott_powerlaw_squeeze_force",
    "squeeze_force_noslip_lubrication",
    "modified_pressure_gradient",
    "q_hp_tozzi_hartt",
    "q_hp_single_fluid",
    "solve_single_fluid_pressure_gradient",
    "single_fluid_radial_profile",
    "weissenberg_rabinowitsch_wall_shear_rate",
    "TwoFluidPipeConfig",
    "PumpingRadialProfile",
    "two_fluid_flow_rate",
    "kaplan_approx_flow_rate",
    "solve_pressure_gradient_for_flow_rate",
    "compute_twofluid_radial_profiles",
    "kaplan_2005_piecewise_linear_pressure_gradient",
    "kwon_2013_bingham_flow_rate",
    "khatib_khayat_2021_eq29_flow_rate",
    "KWON_2013_FIELD_TESTS",
    "BURJ_KHALIFA_VERTICAL_TEST",
    "ZHAIDARBEK_2023_TABLE1",
    "solve_phillips_sipm_steady_bvp",
    "simulate_phillips_sipm_transient_pde",
    "stratified_sipm_flow_and_effective_ll",
    "thin_layer_slip_conductance",
    "pumping_ll_fisher_information",
    "estimate_lubrication_layer_multi_pipe",
    "profile_likelihood_ell_grid",
    "propagate_rheology_covariance_to_pumping",
    "nozzle_extrusion_pressure_drop",
    "rectangular_duct_newtonian_exact_q",
    "solve_2d_rectangular_die_viscoplastic",
    "concentric_annulus_newtonian_exact_q",
    "solve_helical_annular_printhead",
    "COMMINAL_2018_TABLE3_CARREAU",
    "COMMINAL_2018_TABLE4_OLDROYDB",
    "COMMINAL_2018_TABLE5_GIESEKUS",
    "StructuredQ2Q1Grid",
    "PlanarSwellResult",
    "roussel_3dcp_extrusion_regime",
    "giesekus_shear_functions",
    "giesekus_planar_extensional_viscosity",
    "tanner_planar_swell",
    "solve_fully_developed_inlet",
    "build_swell_grid",
    "solve_carreau_swell",
    "solve_viscoelastic_swell",
    "MortarEVPParams",
    "LayerDepositionSnapshot",
    "filament_speed_ratio_diagnostics",
    "coreshell_pumping_memory_yield_stress",
    "SYNTHETIC_CORESHELL_MORTARS",
    "HAGHIGHAT_2027_PRINTABLE_PASTES",
    "simulate_multilayer_3dcp",
    "GREENHILL_SELF_WEIGHT_FACTOR",
    "RegolithMixture",
    "JSC1A_CASES",
    "LMS1_GEOPOLYMER",
    "CELESTIAL_BODIES",
    "MOLLAH_2026_TABLE4_LMS1",
    "RegolithPrintResult",
    "greenhill_uniform_wall_critical_height",
    "solve_suiker_wall_stability",
    "simulate_regolith_printing",
    "ContinuumCM2DParams",
    "InterfaceIFM2DParams",
    "RebarParams",
    "BeamConfigSpec",
    "BEAM_CONFIGS",
    "BeamFEMResult",
    "rankine_hill_equivalent_tensile_stress",
    "solve_beam_fem",
    "PRANDTL_EXACT_NC",
    "CFTFormForceResult",
    "solve_cft_graphic_statics",
    "MinimassBeamSpec",
    "MINIMASS_BEAMS",
    "MinimassAnalysisResult",
    "concrete_properties_from_cube",
    "compute_stepped_chord_capacity_curve",
    "analyze_minimass_beam",
    "solve_2d_lower_bound_fela_punch",
    "AggregateSizeClass",
    "DEMContactParams",
    "fuller_thompson_grading",
    "single_arch_bridging_probability",
    "roussel_2009_blocking_probability",
    "analytical_spring_dashpot_restitution",
    "simulate_2d_dem_particles",
    "simulate_rebar_gate_dem",
    "StraightPipeSegment",
    "TaperedReducerSegment",
    "ElbowBendSegment",
    "elbow_bend_pressure_drop",
    "evaluate_boom_pipeline_circuit",
    "concrete_effective_wave_speed",
    "dual_piston_flow_waveform",
    "simulate_1d_moc_piston_pumping",
    "directional_edge_slip_cohesion_ratio",
    "solve_2d_upper_bound_fela_punch",
    "bracket_2d_fela_punch",
    *_PLOTTING_EXPORTS,
]


def __getattr__(name: str) -> Any:
    if name in _PLOTTING_EXPORTS:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
