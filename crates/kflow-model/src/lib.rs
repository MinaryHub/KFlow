//! Core domain model, working fluid database, unit parser, and pure-fluid CFD presets for KFlow.

pub mod i18n;
pub mod materials;
pub mod presets;
pub mod project;
pub mod units;

pub use i18n::{help_topic, HelpTopic, Language};
pub use materials::{altitude_density_factor, builtin_fluids, find_fluid, FluidMaterial};
pub use presets::{list_presets, preset_by_id, PresetInfo};
pub use project::{
    DomainBoundaries, DomainConfig, FaceBoundary, FaceId, FlowDirection, GridPreset, MonitorProbe,
    PartRole, PartShape, Project, ScenarioCategory, ScenePart, SetupWarning, SimulationGoal,
    SolverBackendPref, TurbulenceModel, WarningSeverity,
};
pub use units::{parse_quantity, QuantityKind};
