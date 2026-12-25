//! Core domain model, working fluid database, unit parser, and pure-fluid CFD presets for KFlow.

pub mod i18n;
pub mod materials;
pub mod presets;
pub mod project;
pub mod units;

pub use i18n::{display_name, help_topic, HelpTopic, Language};
pub use materials::{
    altitude_density_factor, builtin_fan_datasheets, builtin_fluids, builtin_solids,
    builtin_thermal_presets, eval_fan_pq_pressure, find_fluid, find_solid,
    fluid_thermal_cond_temp_multiplier, fluid_viscosity_temp_multiplier, FanDatasheetPreset,
    FluidMaterial, SolidMaterial, ThermalComponentPreset,
};
pub use presets::{find_preset, list_presets, preset_by_id, PresetInfo};
pub use project::{
    AblTerrain, DetectedCadPort, DomainBoundaries, DomainConfig, FaceBoundary, FaceId,
    FlowDirection, FlowRateUnit, GridPreset, MonitorProbe, PartRole, PartShape, PartThermal,
    Project, ScenarioCategory, ScenePart, SetupWarning, SimulationGoal, SolverBackendPref,
    SolverPrecisionMode, TurbulenceModel, WarningSeverity, PROJECT_FORMAT,
};
pub use units::{parse_quantity, QuantityKind};
