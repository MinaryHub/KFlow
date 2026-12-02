//! Core domain model, physical material databases, unit parser, and presets for KFlow.

pub mod i18n;
pub mod materials;
pub mod presets;
pub mod project;
pub mod units;

pub use i18n::{help_topic, HelpTopic, Language};
pub use materials::{
    altitude_density_factor, builtin_fluids, builtin_solids, find_fluid, find_solid, FluidMaterial,
    SolidMaterial,
};
pub use presets::{list_presets, preset_by_id, PresetInfo};
pub use project::{
    DomainBoundaries, DomainConfig, FaceBoundary, FaceId, GridPreset, MonitorProbe, PartRole,
    PartShape, PartThermalMode, Project, ScenarioCategory, ScenePart, SetupWarning,
    SolverBackendPref, TurbulenceModel, WarningSeverity,
};
pub use units::{parse_quantity, QuantityKind};
