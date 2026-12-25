//! Pure 3D Fluid Dynamics (CFD) project document, geometry parts, boundaries, and `.kflow` archive I/O.

use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::CompressionMethod;

use crate::i18n::display_name;
use crate::materials::{altitude_density_factor, find_fluid, FluidMaterial};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScenarioCategory {
    ExternalWindTunnel,
    FanTurbomachinery,
    IndoorVentilation,
    InternalDuct,
    MultiphaseFreeSurface,
}

impl ScenarioCategory {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::ExternalWindTunnel, true) => "외부 풍동 · 공력 해석",
            (Self::ExternalWindTunnel, false) => "External Wind Tunnel",
            (Self::FanTurbomachinery, true) => "축류팬 · 회전 유동",
            (Self::FanTurbomachinery, false) => "Axial Fan & Swirl Flow",
            (Self::IndoorVentilation, true) => "실내 환기 · CO₂ / 공기연령",
            (Self::IndoorVentilation, false) => "Indoor Ventilation & IAQ",
            (Self::InternalDuct, true) => "내부 덕트 · 필터 / 배관",
            (Self::InternalDuct, false) => "Internal Duct & Filter",
            (Self::MultiphaseFreeSurface, true) => "다상 유동 · 자유표면 수류 (VOF)",
            (Self::MultiphaseFreeSurface, false) => "Multiphase Free-Surface (VOF)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridPreset {
    Fast,
    Standard,
    Fine,
    Ultra,
    Contract,
    Custom,
}

impl GridPreset {
    /// Presets with a fixed resolution and the names the command line and the MCP server use.
    pub const NAMED: [(&'static str, Self); 5] = [
        ("fast", Self::Fast),
        ("standard", Self::Standard),
        ("fine", Self::Fine),
        ("ultra", Self::Ultra),
        ("contract", Self::Contract),
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Fast, true) => "빠름 (초기 검토 · 실시간)",
            (Self::Fast, false) => "Fast (Real-time preview)",
            (Self::Standard, true) => "표준 (권장 균형)",
            (Self::Standard, false) => "Standard (Balanced)",
            (Self::Fine, true) => "정밀 (후류·경계층 상세)",
            (Self::Fine, false) => "Fine (Detailed wake/boundary)",
            (Self::Ultra, true) => "초정밀 (GPU 고해상도)",
            (Self::Ultra, false) => "Ultra (High-res GPU)",
            (Self::Contract, true) => "수주 납품급 (FP16 초고밀도)",
            (Self::Contract, false) => "Contract Grade (FP16 High-Density)",
            (Self::Custom, true) => "사용자 직접 지정",
            (Self::Custom, false) => "Custom grid",
        }
    }

    pub fn longest_axis_cells(self) -> usize {
        match self {
            Self::Fast => 44,
            Self::Standard => 64,
            Self::Fine => 92,
            Self::Ultra => 136,
            Self::Contract => 184,
            Self::Custom => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverBackendPref {
    AutoGpu,
    Cpu,
}

/// Numerical discretization & floating-point precision tier for the 3D CFD solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SolverPrecisionMode {
    /// High-speed exploration & high-VRAM efficiency (`D3Q19 RR-LBM` + `FP16S` GPU).
    #[default]
    Balanced,
    /// Research & final sign-off precision (`D3Q27 Parametrized Cumulant LBM` + `FP32`, unclamped Re > 10⁷).
    HighPrecisionFp32,
}

impl SolverPrecisionMode {
    pub const ALL: [Self; 2] = [Self::Balanced, Self::HighPrecisionFp32];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Balanced, true) => "고속 균형 (D3Q19 RR-LBM · FP16S)",
            (Self::Balanced, false) => "Balanced Fast (D3Q19 RR-LBM · FP16S)",
            (Self::HighPrecisionFp32, true) => "초정밀 검증 (D3Q27 Cumulant · FP32)",
            (Self::HighPrecisionFp32, false) => "High-Precision (D3Q27 Cumulant · FP32)",
        }
    }

    pub fn is_d3q27_cumulant(self) -> bool {
        matches!(self, Self::HighPrecisionFp32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurbulenceModel {
    /// Wall-Adapting Local Eddy-Viscosity LES (Nicoud & Ducros 1999) — natural O(y³) wall decay
    WaleLes,
    /// Standard Smagorinsky subgrid-scale LES
    SmagorinskyLes,
    /// Direct laminar viscosity (no subgrid eddy viscosity)
    Laminar,
}

impl TurbulenceModel {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::WaleLes, true) => "WALE LES (벽면 적응 · 권장)",
            (Self::WaleLes, false) => "WALE LES (Wall-Adapting)",
            (Self::SmagorinskyLes, true) => "Smagorinsky LES",
            (Self::SmagorinskyLes, false) => "Smagorinsky LES",
            (Self::Laminar, true) => "층류 (Laminar)",
            (Self::Laminar, false) => "Laminar",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FaceId {
    MinX,
    MaxX,
    MinY,
    MaxY,
    MinZ,
    MaxZ,
}

impl FaceId {
    pub const ALL: [Self; 6] = [
        Self::MinX,
        Self::MaxX,
        Self::MinY,
        Self::MaxY,
        Self::MinZ,
        Self::MaxZ,
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::MinX, true) => "-X 면 (좌측/입구)",
            (Self::MinX, false) => "-X Face (West / Inlet)",
            (Self::MaxX, true) => "+X 면 (우측/출구)",
            (Self::MaxX, false) => "+X Face (East / Outlet)",
            (Self::MinY, true) => "-Y 면 (전면)",
            (Self::MinY, false) => "-Y Face (Front)",
            (Self::MaxY, true) => "+Y 면 (후면)",
            (Self::MaxY, false) => "+Y Face (Back)",
            (Self::MinZ, true) => "-Z 면 (바닥)",
            (Self::MinZ, false) => "-Z Face (Floor / Bottom)",
            (Self::MaxZ, true) => "+Z 면 (천장/상단)",
            (Self::MaxZ, false) => "+Z Face (Ceiling / Top)",
        }
    }

    /// Short compact axis-face tag (`-X`, `+X`, `-Y`, `+Y`, `-Z`, `+Z`).
    pub fn short_label(self) -> &'static str {
        match self {
            Self::MinX => "-X",
            Self::MaxX => "+X",
            Self::MinY => "-Y",
            Self::MaxY => "+Y",
            Self::MinZ => "-Z",
            Self::MaxZ => "+Z",
        }
    }

    /// Inward unit normal pointing from the boundary face into the domain interior.
    pub fn inward_normal(self) -> [f32; 3] {
        match self {
            Self::MinX => [1.0, 0.0, 0.0],
            Self::MaxX => [-1.0, 0.0, 0.0],
            Self::MinY => [0.0, 1.0, 0.0],
            Self::MaxY => [0.0, -1.0, 0.0],
            Self::MinZ => [0.0, 0.0, 1.0],
            Self::MaxZ => [0.0, 0.0, -1.0],
        }
    }
}

/// Practical catalog / field engineering flow-rate units (no manual `m/s` conversion needed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FlowRateUnit {
    #[default]
    Cmh,
    Cfm,
    Lpm,
    M3s,
    KgS,
}

impl FlowRateUnit {
    pub const ALL: [Self; 5] = [Self::Cmh, Self::Cfm, Self::Lpm, Self::M3s, Self::KgS];

    pub fn label(self) -> &'static str {
        match self {
            Self::Cmh => "CMH (m³/h)",
            Self::Cfm => "CFM (ft³/min)",
            Self::Lpm => "L/min (LPM)",
            Self::M3s => "m³/s",
            Self::KgS => "kg/s",
        }
    }

    pub fn to_m3_s(self, value: f32, fluid_density: f32) -> f32 {
        let v = value.max(0.0);
        match self {
            Self::Cmh => v / 3600.0,
            Self::Cfm => v / 2118.88,
            Self::Lpm => v / 60_000.0,
            Self::M3s => v,
            Self::KgS => v / fluid_density.max(1e-3),
        }
    }

    pub fn from_m3_s(self, q_m3_s: f32, fluid_density: f32) -> f32 {
        match self {
            Self::Cmh => q_m3_s * 3600.0,
            Self::Cfm => q_m3_s * 2118.88,
            Self::Lpm => q_m3_s * 60_000.0,
            Self::M3s => q_m3_s,
            Self::KgS => q_m3_s * fluid_density.max(1e-3),
        }
    }
}

/// Atmospheric Boundary Layer (ABL) terrain roughness profile `U(z) = U_ref * (z / z_ref)^α`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AblTerrain {
    #[default]
    Urban,
    Suburban,
    OpenCoast,
}

impl AblTerrain {
    pub const ALL: [Self; 3] = [Self::Urban, Self::Suburban, Self::OpenCoast];

    pub fn exponent(self) -> f32 {
        match self {
            Self::Urban => 0.30,
            Self::Suburban => 0.22,
            Self::OpenCoast => 0.14,
        }
    }

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Urban, true) => "도심지 · 빌딩군 (α=0.30)",
            (Self::Urban, false) => "Urban / City Center (α=0.30)",
            (Self::Suburban, true) => "교외 · 저층 주거지 (α=0.22)",
            (Self::Suburban, false) => "Suburban / Residential (α=0.22)",
            (Self::OpenCoast, true) => "해안 · 평야 개활지 (α=0.14)",
            (Self::OpenCoast, false) => "Open Terrain / Coastal (α=0.14)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FaceBoundary {
    /// Prescribed velocity vector `[ux, uy, uz]` [m/s].
    VelocityInlet { velocity: [f32; 3] },
    /// Prescribed volumetric or mass flow rate (`CMH`, `CFM`, `L/min`, `m³/s`, `kg/s`) normal to the face.
    VolumeFlowInlet {
        flow_m3_s: f32,
        #[serde(default)]
        unit: FlowRateUnit,
    },
    /// Atmospheric Boundary Layer (ABL) altitude-dependent wind profile `U(z) = U_ref * ((z - z0)/z_ref)^α`.
    AblWindInlet {
        ref_speed_m_s: f32,
        ref_height_m: f32,
        #[serde(default)]
        terrain: AblTerrain,
    },
    /// Constant static gauge pressure outlet [Pa] (with characteristic non-reflecting CBC damping).
    PressureOutlet { gauge_pa: f32 },
    /// Impermeable no-slip solid wall (`u = 0`).
    NoSlipWall,
    /// Moving tangential solid wall (e.g. automotive wind-tunnel moving ground belt or conveyor).
    MovingWall { velocity: [f32; 3] },
    /// Free-slip symmetry / wind-tunnel outer boundary (zero normal velocity, zero shear).
    FreeSlipSymmetry,
    /// Open ambient-pressure vent (allows bidirectional inflow/outflow at 0 Pa gauge).
    OpenVent,
}

impl FaceBoundary {
    pub fn kind_label(&self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::VelocityInlet { .. }, true) => "유속 입구 (m/s)",
            (Self::VelocityInlet { .. }, false) => "Velocity Inlet (m/s)",
            (Self::VolumeFlowInlet { .. }, true) => "유량/풍량 입구 (CMH·LPM)",
            (Self::VolumeFlowInlet { .. }, false) => "Flow-Rate Inlet (CMH·LPM)",
            (Self::AblWindInlet { .. }, true) => "대기경계층 바람 입구 (ABL)",
            (Self::AblWindInlet { .. }, false) => "ABL Wind Profile Inlet",
            (Self::PressureOutlet { .. }, true) => "압력 출구 (비반사 배기)",
            (Self::PressureOutlet { .. }, false) => "Pressure Outlet (CBC)",
            (Self::NoSlipWall, true) => "점착 벽면 (No-Slip)",
            (Self::NoSlipWall, false) => "No-Slip Wall",
            (Self::MovingWall { .. }, true) => "이동 지면/벽면 (Moving Wall)",
            (Self::MovingWall { .. }, false) => "Moving Ground / Wall",
            (Self::FreeSlipSymmetry, true) => "대칭/슬립 벽면 (풍동 외벽)",
            (Self::FreeSlipSymmetry, false) => "Free-Slip / Symmetry",
            (Self::OpenVent, true) => "개방 통풍구 (0 Pa)",
            (Self::OpenVent, false) => "Open Ambient Vent",
        }
    }

    pub fn is_inflow(&self) -> bool {
        matches!(
            self,
            Self::VelocityInlet { .. } | Self::VolumeFlowInlet { .. } | Self::AblWindInlet { .. }
        )
    }

    pub fn is_outlet(&self) -> bool {
        matches!(self, Self::PressureOutlet { .. } | Self::OpenVent)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainBoundaries {
    pub min_x: FaceBoundary,
    pub max_x: FaceBoundary,
    pub min_y: FaceBoundary,
    pub max_y: FaceBoundary,
    pub min_z: FaceBoundary,
    pub max_z: FaceBoundary,
}

impl Default for DomainBoundaries {
    fn default() -> Self {
        Self {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [5.0, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::NoSlipWall,
            max_z: FaceBoundary::FreeSlipSymmetry,
        }
    }
}

impl DomainBoundaries {
    pub fn get(&self, face: FaceId) -> &FaceBoundary {
        match face {
            FaceId::MinX => &self.min_x,
            FaceId::MaxX => &self.max_x,
            FaceId::MinY => &self.min_y,
            FaceId::MaxY => &self.max_y,
            FaceId::MinZ => &self.min_z,
            FaceId::MaxZ => &self.max_z,
        }
    }

    pub fn get_mut(&mut self, face: FaceId) -> &mut FaceBoundary {
        match face {
            FaceId::MinX => &mut self.min_x,
            FaceId::MaxX => &mut self.max_x,
            FaceId::MinY => &mut self.min_y,
            FaceId::MaxY => &mut self.max_y,
            FaceId::MinZ => &mut self.min_z,
            FaceId::MaxZ => &mut self.max_z,
        }
    }
}

fn default_vof_density() -> f32 {
    997.0
}
fn default_vof_sigma() -> f32 {
    0.0728
}
fn default_species_ppm() -> f32 {
    420.0
}
fn default_species_diff() -> f32 {
    1.6e-5
}
fn default_conv_vel_tol() -> f32 {
    0.003
}
fn default_ambient_temp_c() -> f32 {
    22.0
}
fn default_heat_source_temp_c() -> f32 {
    65.0
}
fn default_thermal_beta() -> f32 {
    0.0034
}
fn default_true() -> bool {
    true
}
fn default_sponge_cells() -> u8 {
    4
}
fn default_inlet_turb_pct() -> f32 {
    2.0
}
fn default_amr_levels() -> u8 {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainConfig {
    /// Minimum corner `[x, y, z]` in world metres (Z is up, matching Kreate).
    pub min: [f32; 3],
    /// Maximum corner `[x, y, z]` in world metres.
    pub max: [f32; 3],
    pub grid_preset: GridPreset,
    /// Custom grid dimensions `[nx, ny, nz]` when `grid_preset == GridPreset::Custom`.
    pub custom_cells: [usize; 3],
    pub fluid_id: String,
    /// Gravity vector `[gx, gy, gz]` [m/s²]; default `[0, 0, -9.81]` (used by VOF free-surface & buoyancy).
    pub gravity: [f32; 3],
    pub turbulence: TurbulenceModel,
    /// Smagorinsky subgrid constant `C_s` (typical 0.12–0.17).
    pub smagorinsky_cs: f32,
    /// Numerical discretization & precision tier (`Balanced` D3Q19-FP16S vs `HighPrecisionFp32` D3Q27-Cumulant).
    #[serde(default)]
    pub precision_mode: SolverPrecisionMode,
    /// Absorbing outlet sponge/fringe thickness in cells (`0` = off, `4..=8` = smooth acoustic wave damping).
    #[serde(default = "default_sponge_cells")]
    pub outlet_sponge_cells: u8,
    /// Inlet free-stream turbulence intensity `I` [%] (`0..25%`, active under LES turbulence models).
    #[serde(default = "default_inlet_turb_pct")]
    pub inlet_turbulence_pct: f32,
    /// Enables Stefan-Boltzmann surface-to-ambient thermal radiation `q_rad = ε σ (T_s⁴ - T_amb⁴)` in gas CHT.
    #[serde(default = "default_true")]
    pub thermal_radiation_enabled: bool,
    /// Enables temperature-dependent fluid viscosity `ν(T)` and thermal conductivity `k_f(T)` (Sutherland / Vogel).
    #[serde(default = "default_true")]
    pub temp_dependent_fluid: bool,
    /// Multi-level 2-Way Lagrava AMR refinement depth (`1` = `2:1`, `2` = `4:1` nested surface-wake blocks).
    #[serde(default = "default_amr_levels")]
    pub amr_levels: u8,
    /// Enables 3D Volume-of-Fluid (VOF) two-phase free-surface liquid tracking (`α ∈ [0, 1]`).
    #[serde(default)]
    pub multiphase_vof: bool,
    /// Heavy liquid phase density `ρ_liquid` [kg/m³] for VOF (default water 997 kg/m³).
    #[serde(default = "default_vof_density")]
    pub vof_liquid_density: f32,
    /// Interfacial surface tension `σ` [N/m] for CSF capillary force (water–air 0.0728 N/m).
    #[serde(default = "default_vof_sigma")]
    pub vof_surface_tension: f32,
    /// Enables 3D passive scalar species transport (CO₂ ppm / cleanroom smoke dispersion).
    #[serde(default)]
    pub species_enabled: bool,
    /// Fresh-air / inlet background concentration [ppm] (outdoor CO₂ ~ 420 ppm).
    #[serde(default = "default_species_ppm")]
    pub species_ambient_ppm: f32,
    /// Molecular diffusivity `D_m` [m²/s] (CO₂ in air ≈ 1.6e-5 m²/s).
    #[serde(default = "default_species_diff")]
    pub species_diffusivity: f32,
    /// Enables optional 3D thermal transport, CHT conduction & Boussinesq buoyancy (GPU-accelerated).
    #[serde(default)]
    pub thermal_enabled: bool,
    /// Ambient inlet / reference temperature [°C] (default 22 °C).
    #[serde(default = "default_ambient_temp_c")]
    pub ambient_temp_c: f32,
    /// Default heated solid obstacle surface temperature [°C] when per-part thermal is unset (default 65 °C).
    #[serde(default = "default_heat_source_temp_c")]
    pub heat_source_temp_c: f32,
    /// Volumetric thermal expansion coefficient `β` [1/K] (air ≈ 0.0034 1/K).
    #[serde(default = "default_thermal_beta")]
    pub thermal_expansion_beta: f32,
    /// Enables automatic 2:1 / 4:1 Local ROI Mesh Refinement around CAD bodies & wake (default ON).
    #[serde(default = "default_true")]
    pub auto_focus_mesh: bool,
    /// Enables characteristic non-reflecting CBC + acoustic sponge damping at pressure outlets (default ON).
    #[serde(default = "default_true")]
    pub non_reflecting_outlet: bool,
    /// Automatically seals sub-voxel non-watertight CAD micro-gaps during voxelization (default ON).
    #[serde(default = "default_true")]
    pub auto_heal_cad: bool,
    /// Automatically pause solver when velocity residual meets convergence tolerance.
    #[serde(default)]
    pub auto_stop_converged: bool,
    /// Relative velocity L2 residual tolerance for steady convergence.
    #[serde(default = "default_conv_vel_tol")]
    pub convergence_vel_tol: f32,
    /// Installation altitude above sea level [m] for ICAO barometric gas density scaling.
    #[serde(default)]
    pub altitude_m: f32,
    pub backend_pref: SolverBackendPref,
    pub boundaries: DomainBoundaries,
}

impl Default for DomainConfig {
    fn default() -> Self {
        Self {
            min: [-0.8, -0.7, 0.0],
            max: [2.4, 0.7, 0.9],
            grid_preset: GridPreset::Standard,
            custom_cells: [64, 40, 32],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.14,
            precision_mode: SolverPrecisionMode::Balanced,
            outlet_sponge_cells: 4,
            inlet_turbulence_pct: 2.0,
            thermal_radiation_enabled: true,
            temp_dependent_fluid: true,
            amr_levels: 1,
            multiphase_vof: false,
            vof_liquid_density: 997.0,
            vof_surface_tension: 0.0728,
            species_enabled: false,
            species_ambient_ppm: 420.0,
            species_diffusivity: 1.6e-5,
            thermal_enabled: false,
            ambient_temp_c: 22.0,
            heat_source_temp_c: 65.0,
            thermal_expansion_beta: 0.0034,
            auto_focus_mesh: true,
            non_reflecting_outlet: true,
            auto_heal_cad: true,
            auto_stop_converged: false,
            convergence_vel_tol: 0.003,
            altitude_m: 0.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries::default(),
        }
    }
}

impl DomainConfig {
    pub fn size(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]).max(1e-4),
            (self.max[1] - self.min[1]).max(1e-4),
            (self.max[2] - self.min[2]).max(1e-4),
        ]
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Computes isotropic lattice dimensions `[nx, ny, nz]` and uniform spacing `dx` [m].
    pub fn resolved_grid(&self) -> ([usize; 3], f32) {
        let size = self.size();
        if self.grid_preset == GridPreset::Custom {
            let nx = self.custom_cells[0].clamp(6, 360);
            let dx = size[0] / nx as f32;
            let ny = ((size[1] / dx).round() as usize).clamp(6, 360);
            let nz = ((size[2] / dx).round() as usize).clamp(6, 360);
            return ([nx, ny, nz], dx);
        }
        let max_len = size[0].max(size[1]).max(size[2]);
        let n_max = self.grid_preset.longest_axis_cells();
        if !(max_len.is_finite() && max_len > 0.0) {
            // Degenerate / inverted domain: fall back to a valid minimal grid instead of NaN Δx
            return ([12, 12, 12], 0.01);
        }
        let dx = max_len / n_max as f32;
        let nx = ((size[0] / dx).round() as usize).clamp(12, 360);
        let ny = ((size[1] / dx).round() as usize).clamp(12, 360);
        let nz = ((size[2] / dx).round() as usize).clamp(12, 360);
        ([nx, ny, nz], size[0] / nx as f32)
    }

    pub fn fluid(&self) -> FluidMaterial {
        let mut f = find_fluid(&self.fluid_id);
        // Apply ICAO barometric gas density derating for gases (`rho < 50 kg/m³`)
        if self.altitude_m > 1.0 && f.density < 50.0 {
            let factor = altitude_density_factor(self.altitude_m);
            f.density *= factor;
            f.kinematic_viscosity /= factor;
        }
        f
    }
}

fn default_obstacle_color() -> [f32; 3] {
    [0.64, 0.70, 0.78]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PartRole {
    /// Impermeable no-slip solid body / obstacle / baffle / building / chassis.
    SolidObstacle {
        #[serde(default = "default_obstacle_color")]
        color_rgb: [f32; 3],
    },
    /// Internal momentum & fresh-air supply (fixed-velocity diffuser / blower).
    SupplyFan { velocity: [f32; 3] },
    /// Rotating Axial Fan / Impeller Actuator Disk with P-Q performance curve (`ΔP_max`, `Q_max`) and RPM swirl.
    AxialFan {
        /// Unit flow thrust axis `[ax, ay, az]`
        axis: [f32; 3],
        /// Shut-off static pressure `ΔP_max` [Pa] at Q = 0
        max_pressure_pa: f32,
        /// Free-delivery volumetric flow rate `Q_max` [m³/s] at ΔP = 0
        max_flow_m3s: f32,
        /// Impeller rotational speed [RPM] generating helical downstream swirl
        rpm: f32,
    },
    /// Multiple Reference Frame (`MRF`) 3D rotating zone: spins enclosed real 3D CAD rotor/impeller blades at `rpm` around `center` + `axis`.
    RotatingZoneMrf {
        axis: [f32; 3],
        center: [f32; 3],
        rpm: f32,
    },
    /// Internal pressure sink / return exhaust grille.
    ExhaustVent { gauge_pa: f32 },
    /// Porous medium (filter, perforated grill) that costs `loss_coeff` [1/m] dynamic pressures per
    /// metre: `Δp = loss_coeff · L · ½ρu²`.
    PorousFilter { loss_coeff: f32 },
    /// Initial liquid volume (`α = 1.0`) for 3D VOF free-surface / dam-break / sloshing simulation.
    LiquidRegion,
    /// Volumetric gas/contaminant emitter (e.g. CO₂ exhalation or smoke source, `ppm·m³/s`).
    SpeciesSource { emission_rate_ppm_m3s: f32 },
}

impl PartRole {
    pub fn summary_label(&self, ko: bool) -> String {
        match self {
            Self::SolidObstacle { .. } => {
                if ko {
                    "고체 장애물 / 벽체".into()
                } else {
                    "Solid Obstacle / Body".into()
                }
            }
            Self::SupplyFan { velocity } => {
                let speed =
                    (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2)).sqrt();
                if ko {
                    format!("급기 디퓨저 ({speed:.2} m/s)")
                } else {
                    format!("Supply Diffuser ({speed:.2} m/s)")
                }
            }
            Self::AxialFan {
                max_pressure_pa,
                rpm,
                ..
            } => {
                if ko {
                    format!("회전 축류팬 ({rpm:.0} RPM · ΔPmax {max_pressure_pa:.0} Pa)")
                } else {
                    format!("Axial Fan ({rpm:.0} RPM · {max_pressure_pa:.0} Pa)")
                }
            }
            Self::RotatingZoneMrf { rpm, .. } => {
                if ko {
                    format!("실제 블레이드 MRF 회전영역 ({rpm:.0} RPM)")
                } else {
                    format!("3D Rotor MRF Zone ({rpm:.0} RPM)")
                }
            }
            Self::ExhaustVent { .. } => {
                if ko {
                    "배기구 / 리턴 그릴".into()
                } else {
                    "Exhaust / Return Vent".into()
                }
            }
            Self::PorousFilter { loss_coeff } => {
                if ko {
                    format!("다공성 필터/망 (K={loss_coeff:.1})")
                } else {
                    format!("Porous Filter (K={loss_coeff:.1})")
                }
            }
            Self::LiquidRegion => {
                if ko {
                    "초기 액체 수조 영역 (VOF α=1)".into()
                } else {
                    "VOF Liquid Volume (α=1)".into()
                }
            }
            Self::SpeciesSource {
                emission_rate_ppm_m3s,
            } => {
                if ko {
                    format!("CO₂/가스 발생원 ({emission_rate_ppm_m3s:.1} ppm·m³/s)")
                } else {
                    format!("Species Emitter ({emission_rate_ppm_m3s:.1} ppm·m³/s)")
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PartShape {
    Box {
        min: [f32; 3],
        max: [f32; 3],
    },
    Cylinder {
        center_a: [f32; 3],
        center_b: [f32; 3],
        radius: f32,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    /// Arbitrary 3D triangle mesh imported from Kreate (`.kreate`, bridge, collab session) or CAD files.
    ///
    /// The buffers are shared: cloning a project (undo history, solver thread) does not copy them.
    TriMesh {
        vertices: Arc<Vec<[f32; 3]>>,
        indices: Arc<Vec<[u32; 3]>>,
        source_label: String,
    },
}

impl PartShape {
    pub fn tri_mesh(
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        source_label: impl Into<String>,
    ) -> Self {
        Self::TriMesh {
            vertices: Arc::new(vertices),
            indices: Arc::new(indices),
            source_label: source_label.into(),
        }
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        match self {
            Self::Box { min, max } => (*min, *max),
            Self::Cylinder {
                center_a,
                center_b,
                radius,
            } => (
                [
                    center_a[0].min(center_b[0]) - radius,
                    center_a[1].min(center_b[1]) - radius,
                    center_a[2].min(center_b[2]) - radius,
                ],
                [
                    center_a[0].max(center_b[0]) + radius,
                    center_a[1].max(center_b[1]) + radius,
                    center_a[2].max(center_b[2]) + radius,
                ],
            ),
            Self::Sphere { center, radius } => (
                [center[0] - radius, center[1] - radius, center[2] - radius],
                [center[0] + radius, center[1] + radius, center[2] + radius],
            ),
            Self::TriMesh { vertices, .. } => {
                if vertices.is_empty() {
                    return ([0.0; 3], [0.0; 3]);
                }
                let mut lo = [f32::INFINITY; 3];
                let mut hi = [f32::NEG_INFINITY; 3];
                for v in vertices.iter() {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
                (lo, hi)
            }
        }
    }

    /// Approximate geometric volume [m³] for reporting.
    pub fn approx_volume(&self) -> f32 {
        match self {
            Self::Box { min, max } => {
                ((max[0] - min[0]) * (max[1] - min[1]) * (max[2] - min[2])).max(1e-12)
            }
            Self::Cylinder {
                center_a,
                center_b,
                radius,
            } => {
                let len = ((center_b[0] - center_a[0]).powi(2)
                    + (center_b[1] - center_a[1]).powi(2)
                    + (center_b[2] - center_a[2]).powi(2))
                .sqrt();
                (std::f32::consts::PI * radius * radius * len).max(1e-12)
            }
            Self::Sphere { radius, .. } => {
                (4.0 / 3.0 * std::f32::consts::PI * radius.powi(3)).max(1e-12)
            }
            Self::TriMesh { vertices, indices, .. } => {
                let mut signed = 0.0f64;
                for tri in indices.iter() {
                    let Some(&a) = vertices.get(tri[0] as usize) else { continue };
                    let Some(&b) = vertices.get(tri[1] as usize) else { continue };
                    let Some(&c) = vertices.get(tri[2] as usize) else { continue };
                    let cross = [
                        (b[1] as f64) * (c[2] as f64) - (b[2] as f64) * (c[1] as f64),
                        (b[2] as f64) * (c[0] as f64) - (b[0] as f64) * (c[2] as f64),
                        (b[0] as f64) * (c[1] as f64) - (b[1] as f64) * (c[0] as f64),
                    ];
                    signed += ((a[0] as f64) * cross[0]
                        + (a[1] as f64) * cross[1]
                        + (a[2] as f64) * cross[2])
                        / 6.0;
                }
                let vol = signed.abs() as f32;
                if vol > 1e-11 {
                    vol
                } else {
                    let (lo, hi) = self.bounds();
                    (((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) * 0.35).max(1e-9)
                }
            }
        }
    }

    /// Translates the part geometry by `[dx, dy, dz]` metres.
    pub fn translate(&mut self, delta: [f32; 3]) {
        match self {
            Self::Box { min, max } => {
                for k in 0..3 {
                    min[k] += delta[k];
                    max[k] += delta[k];
                }
            }
            Self::Cylinder {
                center_a, center_b, ..
            } => {
                for k in 0..3 {
                    center_a[k] += delta[k];
                    center_b[k] += delta[k];
                }
            }
            Self::Sphere { center, .. } => {
                for k in 0..3 {
                    center[k] += delta[k];
                }
            }
            Self::TriMesh { vertices, .. } => {
                for v in Arc::make_mut(vertices) {
                    for k in 0..3 {
                        v[k] += delta[k];
                    }
                }
            }
        }
    }

    /// Centers the geometry at `new_center` metres.
    pub fn set_center(&mut self, new_center: [f32; 3]) {
        let (lo, hi) = self.bounds();
        let cur = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        self.translate([
            new_center[0] - cur[0],
            new_center[1] - cur[1],
            new_center[2] - cur[2],
        ]);
    }

    /// Resizes a `Box` shape symmetrically around its current center to `size` metres.
    pub fn set_box_size(&mut self, size: [f32; 3]) {
        if let Self::Box { min, max } = self {
            for k in 0..3 {
                let c = 0.5 * (min[k] + max[k]);
                let half = 0.5 * size[k].max(0.0005);
                min[k] = c - half;
                max[k] = c + half;
            }
        }
    }

    /// Uniformly scales coordinates about the world origin (e.g. `0.001` for `mm -> m`).
    pub fn scale(&mut self, factor: f32) {
        let f = factor.max(1e-6);
        match self {
            Self::Box { min, max } => {
                for k in 0..3 {
                    min[k] *= f;
                    max[k] *= f;
                }
            }
            Self::Cylinder {
                center_a,
                center_b,
                radius,
            } => {
                for k in 0..3 {
                    center_a[k] *= f;
                    center_b[k] *= f;
                }
                *radius *= f;
            }
            Self::Sphere { center, radius } => {
                for k in 0..3 {
                    center[k] *= f;
                }
                *radius *= f;
            }
            Self::TriMesh { vertices, .. } => {
                for v in Arc::make_mut(vertices) {
                    for k in 0..3 {
                        v[k] *= f;
                    }
                }
            }
        }
    }

    /// Rotates the part by +90° around the Z axis passing through its own bounding-box center.
    pub fn rotate_z_90(&mut self) {
        let (lo, hi) = self.bounds();
        let cx = 0.5 * (lo[0] + hi[0]);
        let cy = 0.5 * (lo[1] + hi[1]);
        let rot = |p: &mut [f32; 3]| {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            p[0] = cx - dy;
            p[1] = cy + dx;
        };
        match self {
            Self::Box { min, max } => {
                let hx = 0.5 * (max[0] - min[0]);
                let hy = 0.5 * (max[1] - min[1]);
                min[0] = cx - hy;
                max[0] = cx + hy;
                min[1] = cy - hx;
                max[1] = cy + hx;
            }
            Self::Cylinder {
                center_a, center_b, ..
            } => {
                rot(center_a);
                rot(center_b);
            }
            Self::Sphere { .. } => {}
            Self::TriMesh { vertices, .. } => {
                for v in Arc::make_mut(vertices) {
                    rot(v);
                }
            }
        }
    }
}

fn default_safe_temp_c() -> f32 {
    85.0
}

fn default_solid_mat() -> String {
    "al_6061".into()
}

/// Per-part thermal boundary / Conjugate Heat Transfer (CHT) specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum PartThermal {
    /// Uses global fallback (`heat_source_temp_c`) or passive solid when `thermal_enabled` is off.
    #[default]
    DefaultRole,
    /// Volumetric heat dissipation in Watts (`Q [W]`) conducted through solid `material_id` into fluid.
    PowerWatts {
        watts: f32,
        #[serde(default = "default_solid_mat")]
        material_id: String,
        #[serde(default = "default_safe_temp_c")]
        max_safe_temp_c: f32,
    },
    /// Fixed isothermal component surface/volume temperature `[°C]` (e.g. coldplate coil or constant-T heater).
    FixedTempC { temp_c: f32 },
    /// Passive heat-conducting solid (`Al 6061`, `Copper`, `PCB FR4`) for CHT fin/spreader conduction.
    ConductingSolid {
        #[serde(default = "default_solid_mat")]
        material_id: String,
    },
}

impl PartThermal {
    pub fn summary_badge(&self, ko: bool) -> Option<String> {
        match self {
            Self::DefaultRole => None,
            Self::PowerWatts {
                watts,
                material_id,
                max_safe_temp_c,
            } => Some(if ko {
                format!("🔥 발열 {watts:.1} W ({material_id} · 허용 {max_safe_temp_c:.0}°C)")
            } else {
                format!("🔥 {watts:.1} W ({material_id} · Limit {max_safe_temp_c:.0}°C)")
            }),
            Self::FixedTempC { temp_c } => Some(if ko {
                format!("🔥 고정 온도 {temp_c:.1} °C")
            } else {
                format!("🔥 Fixed {temp_c:.1} °C")
            }),
            Self::ConductingSolid { material_id } => Some(if ko {
                format!("❄ 열전도 고체 ({material_id})")
            } else {
                format!("❄ CHT Solid ({material_id})")
            }),
        }
    }
}

/// Auto-detected open boundary port (circular/planar rim opening) on an imported 3D CAD mesh.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DetectedCadPort {
    pub index: usize,
    pub part_id: u64,
    pub part_name: String,
    pub center: [f32; 3],
    /// Outward-pointing unit normal of the open port plane.
    pub normal: [f32; 3],
    pub radius_m: f32,
    pub area_m2: f32,
}

fn default_part_emissivity() -> f32 {
    0.85
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenePart {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub shape: PartShape,
    pub role: PartRole,
    /// Per-part CHT / power-dissipation thermal model (`PowerWatts`, `FixedTempC`, `ConductingSolid`).
    #[serde(default)]
    pub thermal: PartThermal,
    /// Optional multi-point fan datasheet P-Q curve `[(q_m3_s, dp_pa)]` when `role` is `AxialFan`.
    #[serde(default)]
    pub fan_curve_pts: Vec<[f32; 2]>,
    /// Resistance per axis `[C2_x, C2_y, C2_z]` [1/m] that a `PorousFilter` has on top of `loss_coeff`.
    #[serde(default)]
    pub porous_inertial_c2: [f32; 3],
    /// Surface infrared emissivity `ε ∈ [0, 1]` for Stefan-Boltzmann thermal radiation (`q_rad = ε σ (T_s⁴ - T_amb⁴)`).
    #[serde(default = "default_part_emissivity")]
    pub emissivity: f32,
    /// Thermal Interface Material (TIM) contact resistance `[°C·cm²/W]` across dissimilar solid-to-solid interfaces (`0` = ideal bonded).
    #[serde(default)]
    pub contact_resistance_cm2_kw: f32,
    /// Zero-bloat thin-plate baffle / fin sheet mode (`true` = blocks intersecting lattice links directly without inflating voxel volume).
    #[serde(default)]
    pub thin_baffle: bool,
}

impl ScenePart {
    pub fn display_color(&self) -> [f32; 3] {
        match (&self.role, &self.thermal) {
            (PartRole::SolidObstacle { .. }, PartThermal::PowerWatts { .. }) => [0.94, 0.42, 0.24],
            (PartRole::SolidObstacle { .. }, PartThermal::FixedTempC { temp_c }) => {
                if *temp_c < 20.0 {
                    [0.24, 0.68, 0.96]
                } else {
                    [0.92, 0.50, 0.22]
                }
            }
            (PartRole::SolidObstacle { color_rgb }, _) => *color_rgb,
            (PartRole::SupplyFan { .. }, _) => [0.18, 0.72, 0.82],
            (PartRole::AxialFan { .. }, _) => [0.16, 0.62, 0.90],
            (PartRole::RotatingZoneMrf { .. }, _) => [0.58, 0.38, 0.92],
            (PartRole::ExhaustVent { .. }, _) => [0.46, 0.76, 0.44],
            (PartRole::PorousFilter { .. }, _) => [0.68, 0.64, 0.46],
            (PartRole::LiquidRegion, _) => [0.14, 0.56, 0.92],
            (PartRole::SpeciesSource { .. }, _) => [0.88, 0.66, 0.20],
        }
    }
}

/// Pinned 3D virtual anemometer / pressure / species monitor probe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MonitorProbe {
    pub id: u64,
    pub name: String,
    pub position: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WarningSeverity {
    Info,
    Warning,
}

/// High-level non-expert goal for 1-click CAD auto-configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimulationGoal {
    WindTunnel,
    FanDuct,
    IndoorVentilation,
    WaterFlow,
    ThermalCooling,
}

impl SimulationGoal {
    pub const ALL: [Self; 5] = [
        Self::WindTunnel,
        Self::FanDuct,
        Self::IndoorVentilation,
        Self::WaterFlow,
        Self::ThermalCooling,
    ];

    pub fn icon(self) -> &'static str {
        match self {
            Self::WindTunnel => "🚗",
            Self::FanDuct => "🌀",
            Self::IndoorVentilation => "🏢",
            Self::WaterFlow => "💧",
            Self::ThermalCooling => "🔥",
        }
    }

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::WindTunnel, true) => "바람 · 공력 테스트",
            (Self::WindTunnel, false) => "Wind / Aerodynamics",
            (Self::FanDuct, true) => "팬 · 덕트 · 배관",
            (Self::FanDuct, false) => "Fan / Duct / Pipe",
            (Self::IndoorVentilation, true) => "실내 환기 · 공기질",
            (Self::IndoorVentilation, false) => "Indoor Ventilation",
            (Self::WaterFlow, true) => "물 · 액체 유동",
            (Self::WaterFlow, false) => "Water / Liquid Flow",
            (Self::ThermalCooling, true) => "발열 · 복합 열유동 냉각",
            (Self::ThermalCooling, false) => "Thermal / Electronics CHT",
        }
    }

    pub fn default_speed(self) -> f32 {
        match self {
            Self::WindTunnel => 15.0,
            Self::FanDuct => 4.0,
            Self::IndoorVentilation => 1.5,
            Self::WaterFlow => 1.2,
            Self::ThermalCooling => 1.2,
        }
    }

    pub fn description(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::WindTunnel, true) => "차량·드론·건물 주변의 바람 흐름, 공기저항(Cd), 후류 와류를 분석합니다.",
            (Self::WindTunnel, false) => "External airflow, drag (Cd), and wake vortices around vehicles or buildings.",
            (Self::FanDuct, true) => "덕트·배관·냉각기 내부의 풍속 분포, 유량 분배, 압력 손실(ΔP·Cv)을 확인합니다.",
            (Self::FanDuct, false) => "Internal duct, pipe, and cooling channel velocity, flow split, and pressure drop (ΔP).",
            (Self::IndoorVentilation, true) => "실내 환기 횟수(ACH), 공기 정체 구역, CO₂ 농도 분포를 점검합니다.",
            (Self::IndoorVentilation, false) => "Room ventilation (ACH), stagnant dead-zones, and CO₂ air quality.",
            (Self::WaterFlow, true) => "수로·배관 속 물의 유속과 압력 손실을 확인합니다. 액체 영역 부품이 있으면 자유표면(VOF)도 풉니다.",
            (Self::WaterFlow, false) => "Speed and pressure drop of water in channels and pipes; with a liquid region part, also its free surface (VOF).",
            (Self::ThermalCooling, true) => "부품 발열량(W)·방열판 열전도(CHT)와 공기 부력/강제냉각 최고온도(°C)를 GPU로 분석합니다.",
            (Self::ThermalCooling, false) => "GPU 3D conjugate heat transfer (W), heatsink conduction, and buoyancy/forced cooling.",
        }
    }
}

/// Intuitive flow inflow direction for non-expert goal wizard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlowDirection {
    PlusX,
    MinusX,
    PlusY,
    MinusY,
    MinusZ,
}

impl FlowDirection {
    pub const ALL: [Self; 5] = [
        Self::PlusX,
        Self::MinusX,
        Self::PlusY,
        Self::MinusY,
        Self::MinusZ,
    ];

    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::PlusX, true) => "→ +X (왼쪽→오른쪽)",
            (Self::PlusX, false) => "→ +X (Left to Right)",
            (Self::MinusX, true) => "← -X (오른쪽→왼쪽)",
            (Self::MinusX, false) => "← -X (Right to Left)",
            (Self::PlusY, true) => "↗ +Y (앞→뒤)",
            (Self::PlusY, false) => "↗ +Y (Front to Back)",
            (Self::MinusY, true) => "↙ -Y (뒤→앞)",
            (Self::MinusY, false) => "↙ -Y (Back to Front)",
            (Self::MinusZ, true) => "↓ -Z (위→아래)",
            (Self::MinusZ, false) => "↓ -Z (Top Down)",
        }
    }
}

/// Pre-flight CAD/grid/boundary diagnostic warning for real-world CFD reliability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SetupWarning {
    pub severity: WarningSeverity,
    pub message_ko: String,
    pub message_en: String,
    pub suggest_mm_to_m: bool,
    #[serde(default)]
    pub suggest_expand_domain: bool,
}

fn default_next_probe_id() -> u64 {
    1
}

/// Version of the project format that this program writes.
pub const PROJECT_FORMAT: u32 = 3;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub format_version: u32,
    pub name: String,
    pub description: String,
    pub preset_id: Option<String>,
    pub category: ScenarioCategory,
    pub domain: DomainConfig,
    pub parts: Vec<ScenePart>,
    pub next_part_id: u64,
    #[serde(default)]
    pub probes: Vec<MonitorProbe>,
    #[serde(default = "default_next_probe_id")]
    pub next_probe_id: u64,
}

impl Default for Project {
    fn default() -> Self {
        crate::presets::preset_by_id("wind_tunnel")
    }
}

impl Project {
    /// Replaces the scene, keeping the ids handed out later distinct from the imported ones.
    pub fn replace_parts(&mut self, parts: Vec<ScenePart>) {
        self.next_part_id = parts.iter().map(|p| p.id).max().unwrap_or(0) + 1;
        self.parts = parts;
    }

    pub fn add_part(&mut self, name: impl Into<String>, shape: PartShape, role: PartRole) -> u64 {
        let id = self.next_part_id;
        self.next_part_id += 1;
        self.parts.push(ScenePart {
            id,
            name: name.into(),
            visible: true,
            shape,
            role,
            thermal: PartThermal::DefaultRole,
            fan_curve_pts: Vec::new(),
            porous_inertial_c2: [0.0; 3],
            emissivity: 0.85,
            contact_resistance_cm2_kw: 0.0,
            thin_baffle: false,
        });
        id
    }

    pub fn add_probe(&mut self, name: impl Into<String>, position: [f32; 3]) -> u64 {
        let id = self.next_probe_id.max(1);
        self.next_probe_id = id + 1;
        self.probes.push(MonitorProbe {
            id,
            name: name.into(),
            position,
        });
        id
    }

    pub fn duplicate_part(&mut self, part_id: u64, offset: [f32; 3]) -> Option<u64> {
        let orig = self.parts.iter().find(|p| p.id == part_id)?.clone();
        let id = self.next_part_id;
        self.next_part_id += 1;
        let mut copy = orig;
        copy.id = id;
        // "Wing" -> "Wing (2)" -> "Wing (3)": readable in every language, never used twice
        let base = match copy.name.rsplit_once(" (") {
            Some((base, n)) if n.strip_suffix(')').is_some_and(|n| n.parse::<u32>().is_ok()) => base,
            _ => &copy.name,
        };
        copy.name = (2..)
            .map(|n| format!("{base} ({n})"))
            .find(|name| self.parts.iter().all(|p| p.name != *name))
            .unwrap_or_default();
        copy.shape.translate(offset);
        self.parts.push(copy);
        Some(id)
    }

    /// Scales all parts, probes, and domain bounds uniformly (e.g. `0.001` to fix mm→m CAD imports).
    pub fn scale_all_parts(&mut self, factor: f32) {
        let f = factor.max(1e-6);
        for p in &mut self.parts {
            p.shape.scale(f);
        }
        for pr in &mut self.probes {
            for k in 0..3 {
                pr.position[k] *= f;
            }
        }
        for k in 0..3 {
            self.domain.min[k] *= f;
            self.domain.max[k] *= f;
        }
    }

    /// Computes the tight Region-of-Interest (ROI) bounding box around active CAD bodies, fans,
    /// porous media, and downstream wake zone for 2:1 Local Mesh Refinement (`Auto-Focus`).
    pub fn roi_focus_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for p in self.parts.iter().filter(|p| p.visible) {
            if matches!(p.role, PartRole::LiquidRegion) {
                continue;
            }
            let (plo, phi) = p.shape.bounds();
            if !(0..3).all(|k| plo[k].is_finite() && phi[k].is_finite() && plo[k] <= phi[k]) {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(plo[k]);
                hi[k] = hi[k].max(phi[k]);
            }
            any = true;
        }
        if !any {
            return None;
        }
        let span = [
            (hi[0] - lo[0]).max(0.02),
            (hi[1] - lo[1]).max(0.02),
            (hi[2] - lo[2]).max(0.02),
        ];
        // Pad upstream by 0.65L, downstream wake by 1.35L, and lateral sides by 0.65L, clamped inside domain
        let r_lo = [
            (lo[0] - span[0] * 0.65).max(self.domain.min[0]),
            (lo[1] - span[1] * 0.65).max(self.domain.min[1]),
            (lo[2] - span[2] * 0.55).max(self.domain.min[2]),
        ];
        let r_hi = [
            (hi[0] + span[0] * 1.35).min(self.domain.max[0]),
            (hi[1] + span[1] * 0.65).min(self.domain.max[1]),
            (hi[2] + span[2] * 0.65).min(self.domain.max[2]),
        ];
        if (0..3).all(|k| r_hi[k] - r_lo[k] > 1e-3) {
            Some((r_lo, r_hi))
        } else {
            None
        }
    }

    /// Automatically detects open boundary loops / tubular openings on imported `TriMesh` CAD parts
    /// so beginners can click 2 ports ("Inlet" -> "Outlet") to set up internal pipe/duct/housing flow.
    pub fn detect_cad_open_ports(&self) -> Vec<DetectedCadPort> {
        use std::collections::{HashMap, HashSet, VecDeque};

        let mut ports = Vec::new();
        for part in self.parts.iter().filter(|p| p.visible) {
            let PartShape::TriMesh {
                vertices, indices, ..
            } = &part.shape
            else {
                continue;
            };
            if vertices.len() < 3 || indices.is_empty() {
                continue;
            }
            let (blo, bhi) = part.shape.bounds();
            let diag = ((bhi[0] - blo[0]).powi(2)
                + (bhi[1] - blo[1]).powi(2)
                + (bhi[2] - blo[2]).powi(2))
            .sqrt()
            .max(1e-4);
            // Quantize vertices to weld duplicate STL triangle corners (`1e-5 * diag`)
            let inv_tol = 1.0 / (diag * 1e-5).max(1e-7);
            let mut welded_pos: Vec<[f32; 3]> = Vec::new();
            let mut vert_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
            let mut remap = Vec::with_capacity(vertices.len());
            for &v in vertices.iter() {
                let key = (
                    (v[0] * inv_tol).round() as i64,
                    (v[1] * inv_tol).round() as i64,
                    (v[2] * inv_tol).round() as i64,
                );
                let idx = *vert_map.entry(key).or_insert_with(|| {
                    let id = welded_pos.len();
                    welded_pos.push(v);
                    id
                });
                remap.push(idx);
            }

            let mut edge_counts: HashMap<(usize, usize), u32> = HashMap::new();
            for tri in indices.iter() {
                let (Some(&a), Some(&b), Some(&c)) = (
                    remap.get(tri[0] as usize),
                    remap.get(tri[1] as usize),
                    remap.get(tri[2] as usize),
                ) else {
                    continue;
                };
                if a == b || b == c || c == a {
                    continue;
                }
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let e = if u < v { (u, v) } else { (v, u) };
                    *edge_counts.entry(e).or_insert(0) += 1;
                }
            }

            let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
            for ((u, v), cnt) in edge_counts {
                if cnt == 1 {
                    adj.entry(u).or_default().push(v);
                    adj.entry(v).or_default().push(u);
                }
            }

            let part_center = [
                0.5 * (blo[0] + bhi[0]),
                0.5 * (blo[1] + bhi[1]),
                0.5 * (blo[2] + bhi[2]),
            ];
            let mut visited: HashSet<usize> = HashSet::new();
            let mut part_ports_before = ports.len();

            for &start_v in adj.keys() {
                if !visited.insert(start_v) {
                    continue;
                }
                let mut comp = Vec::new();
                let mut q = VecDeque::new();
                q.push_back(start_v);
                while let Some(cur) = q.pop_front() {
                    comp.push(cur);
                    if let Some(nbs) = adj.get(&cur) {
                        for &nb in nbs {
                            if visited.insert(nb) {
                                q.push_back(nb);
                            }
                        }
                    }
                }
                if comp.len() < 3 {
                    continue;
                }
                let mut cx = 0.0f32;
                let mut cy = 0.0f32;
                let mut cz = 0.0f32;
                for &vi in &comp {
                    let p = welded_pos[vi];
                    cx += p[0];
                    cy += p[1];
                    cz += p[2];
                }
                let inv_n = 1.0 / (comp.len() as f32);
                let center = [cx * inv_n, cy * inv_n, cz * inv_n];
                let mut r_sum = 0.0f32;
                let mut r_max = 0.0f32;
                for &vi in &comp {
                    let p = welded_pos[vi];
                    let r = ((p[0] - center[0]).powi(2)
                        + (p[1] - center[1]).powi(2)
                        + (p[2] - center[2]).powi(2))
                    .sqrt();
                    r_sum += r;
                    r_max = r_max.max(r);
                }
                let r_mean = (r_sum * inv_n).max(r_max * 0.75);
                // Ignore microscopic non-watertight pinhole defects (`r < 1.5% of CAD diagonal`)
                if r_mean < diag * 0.015 {
                    continue;
                }
                // Estimate outward normal from covariance minor axis or vector from part centroid
                let mut out_vec = [
                    center[0] - part_center[0],
                    center[1] - part_center[1],
                    center[2] - part_center[2],
                ];
                let mut n_est = [0.0f32; 3];
                for i in 0..comp.len() {
                    let p0 = welded_pos[comp[i]];
                    let p1 = welded_pos[comp[(i + 1) % comp.len()]];
                    let u = [p0[0] - center[0], p0[1] - center[1], p0[2] - center[2]];
                    let v = [p1[0] - center[0], p1[1] - center[1], p1[2] - center[2]];
                    n_est[0] += u[1] * v[2] - u[2] * v[1];
                    n_est[1] += u[2] * v[0] - u[0] * v[2];
                    n_est[2] += u[0] * v[1] - u[1] * v[0];
                }
                let n_len =
                    (n_est[0] * n_est[0] + n_est[1] * n_est[1] + n_est[2] * n_est[2]).sqrt();
                let o_len =
                    (out_vec[0].powi(2) + out_vec[1].powi(2) + out_vec[2].powi(2)).sqrt();
                let normal = if n_len > 1e-9 {
                    let mut nn = [n_est[0] / n_len, n_est[1] / n_len, n_est[2] / n_len];
                    if nn[0] * out_vec[0] + nn[1] * out_vec[1] + nn[2] * out_vec[2] < 0.0 {
                        nn = [-nn[0], -nn[1], -nn[2]];
                    }
                    nn
                } else if o_len > 1e-6 {
                    out_vec[0] /= o_len;
                    out_vec[1] /= o_len;
                    out_vec[2] /= o_len;
                    out_vec
                } else {
                    [1.0, 0.0, 0.0]
                };
                let area = (std::f32::consts::PI * r_mean * r_mean).max(1e-6);
                let index = ports.len();
                ports.push(DetectedCadPort {
                    index,
                    part_id: part.id,
                    part_name: part.name.clone(),
                    center,
                    normal,
                    radius_m: r_mean,
                    area_m2: area,
                });
            }

            // Fallback for watertight double-walled hollow pipes/ducts: detect ends along longest axis
            if ports.len() == part_ports_before {
                let spans = [bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2]];
                let main_ax = if spans[0] >= spans[1] && spans[0] >= spans[2] {
                    0
                } else if spans[1] >= spans[2] {
                    1
                } else {
                    2
                };
                let cross_r = 0.35
                    * match main_ax {
                        0 => spans[1].min(spans[2]),
                        1 => spans[0].min(spans[2]),
                        _ => spans[0].min(spans[1]),
                    };
                if cross_r > 1e-3 {
                    for &(pos_end, sign) in &[(blo[main_ax], -1.0f32), (bhi[main_ax], 1.0f32)] {
                        let mut c = part_center;
                        c[main_ax] = pos_end;
                        let mut n = [0.0f32; 3];
                        n[main_ax] = sign;
                        let index = ports.len();
                        ports.push(DetectedCadPort {
                            index,
                            part_id: part.id,
                            part_name: part.name.clone(),
                            center: c,
                            normal: n,
                            radius_m: cross_r,
                            area_m2: std::f32::consts::PI * cross_r * cross_r,
                        });
                    }
                }
                part_ports_before = ports.len();
                let _ = part_ports_before;
            }
        }
        ports
    }

    /// Snaps a 3D Cylindrical Port Cap (`SupplyFan` inlet or `ExhaustVent` outlet) directly onto a
    /// detected CAD opening and configures the outer domain as a sealed internal-flow enclosure!
    pub fn snap_cad_port_boundary(
        &mut self,
        port: &DetectedCadPort,
        as_inlet: bool,
        value: f32,
        flow_unit: Option<FlowRateUnit>,
    ) -> u64 {
        let fluid = self.domain.fluid();
        let inward = [-port.normal[0], -port.normal[1], -port.normal[2]];
        let half_t = (port.radius_m * 0.22).clamp(0.004, 0.06);
        let center_a = [
            port.center[0] - port.normal[0] * half_t,
            port.center[1] - port.normal[1] * half_t,
            port.center[2] - port.normal[2] * half_t,
        ];
        let center_b = [
            port.center[0] + port.normal[0] * half_t,
            port.center[1] + port.normal[1] * half_t,
            port.center[2] + port.normal[2] * half_t,
        ];
        let shape = PartShape::Cylinder {
            center_a,
            center_b,
            radius: (port.radius_m * 0.96).max(0.003),
        };
        let (name, role) = if as_inlet {
            let speed = match flow_unit {
                Some(u) => {
                    let q_m3s = u.to_m3_s(value, fluid.density);
                    (q_m3s / port.area_m2.max(1e-6)).clamp(0.05, 80.0)
                }
                None => value.clamp(0.05, 80.0),
            };
            (
                format!("입구 포트 #{} ({})", port.index + 1, port.part_name),
                PartRole::SupplyFan {
                    velocity: [inward[0] * speed, inward[1] * speed, inward[2] * speed],
                },
            )
        } else {
            (
                format!("출구 포트 #{} ({})", port.index + 1, port.part_name),
                PartRole::ExhaustVent { gauge_pa: 0.0 },
            )
        };

        // Switch project into enclosed internal-duct mode tightly fitted around parts
        self.category = ScenarioCategory::InternalDuct;
        self.fit_domain_around_parts(0.15, 0.15, 0.15);
        self.domain.boundaries = DomainBoundaries {
            min_x: FaceBoundary::NoSlipWall,
            max_x: FaceBoundary::NoSlipWall,
            min_y: FaceBoundary::NoSlipWall,
            max_y: FaceBoundary::NoSlipWall,
            min_z: FaceBoundary::NoSlipWall,
            max_z: FaceBoundary::NoSlipWall,
        };
        self.add_part(name, shape, role)
    }

    /// Pre-flight CAD scale, thin-feature grid resolution, blockage ratio, and mass-balance diagnostics.
    pub fn diagnose_setup(&self) -> Vec<SetupWarning> {
        let mut out = Vec::new();
        let d_size = self.domain.size();
        let max_dim = d_size[0].max(d_size[1]).max(d_size[2]);
        let (_, dx) = self.domain.resolved_grid();

        if max_dim > 150.0 {
            out.push(SetupWarning {
                severity: WarningSeverity::Warning,
                message_ko: format!(
                    "도메인 크기가 {max_dim:.1} m로 매우 큽니다. mm 단위 CAD/STL을 m로 가져왔을 가능성이 높습니다."
                ),
                message_en: format!(
                    "Domain spans {max_dim:.1} m — imported CAD/STL may be in millimetres instead of metres."
                ),
                suggest_mm_to_m: true,
                suggest_expand_domain: false,
            });
        }

        // Check for thin solid parts thinner than 0.65 * dx
        let mut thin_names = Vec::new();
        let mut solid_lo = [f32::INFINITY; 3];
        let mut solid_hi = [f32::NEG_INFINITY; 3];
        let mut any_solid = false;
        for p in self.parts.iter().filter(|p| p.visible) {
            let (lo, hi) = p.shape.bounds();
            let min_t = (hi[0] - lo[0]).min(hi[1] - lo[1]).min(hi[2] - lo[2]);
            if !p.thin_baffle && min_t > 1e-6 && min_t < dx * 0.65 {
                thin_names.push(p.name.clone());
            }
            if matches!(p.role, PartRole::SolidObstacle { .. }) {
                for k in 0..3 {
                    solid_lo[k] = solid_lo[k].min(lo[k]);
                    solid_hi[k] = solid_hi[k].max(hi[k]);
                }
                any_solid = true;
            }
        }
        if !thin_names.is_empty() {
            let sample = |ko: bool| {
                let names: Vec<_> = thin_names.iter().take(2).map(|n| display_name(n, ko)).collect();
                names.join(", ")
            };
            out.push(SetupWarning {
                severity: WarningSeverity::Info,
                message_ko: format!(
                    "격자 간격(Δx = {:.2} mm)보다 얇은 부품 {}개({} 등)가 있습니다. '정밀' 격자 또는 자동 정밀 집중(Auto-Focus)을 권장합니다.",
                    dx * 1000.0,
                    thin_names.len(),
                    sample(true)
                ),
                message_en: format!(
                    "{} part(s) ({}) are thinner than cell size Δx = {:.2} mm; consider Fine grid or Auto-Focus ROI.",
                    thin_names.len(),
                    sample(false),
                    dx * 1000.0
                ),
                suggest_mm_to_m: false,
                suggest_expand_domain: false,
            });
        }

        // Check wind-tunnel blockage ratio (> 24% inflates drag Cd via wall confinement)
        if any_solid && self.category == ScenarioCategory::ExternalWindTunnel {
            let cross_area = (d_size[1] * d_size[2]).max(1e-6);
            let solid_area =
                (solid_hi[1] - solid_lo[1]).max(0.0) * (solid_hi[2] - solid_lo[2]).max(0.0);
            let blockage_pct = (solid_area / cross_area) * 100.0;
            if blockage_pct > 24.0 && blockage_pct < 98.0 {
                out.push(SetupWarning {
                    severity: WarningSeverity::Warning,
                    message_ko: format!(
                        "외부 풍동 막힘률(Blockage)이 {blockage_pct:.0}%로 높습니다(권장 15% 이하). 풍동 여백을 넓히면 항력(Cd)이 더 정확해집니다."
                    ),
                    message_en: format!(
                        "Wind-tunnel blockage ratio is {blockage_pct:.0}% (recommended < 15%). Expanding the domain improves drag accuracy."
                    ),
                    suggest_mm_to_m: false,
                    suggest_expand_domain: true,
                });
            }
        }

        // Check if an inflow exists without any pressure outlet / exhaust vent
        let b = &self.domain.boundaries;
        let faces = [&b.min_x, &b.max_x, &b.min_y, &b.max_y, &b.min_z, &b.max_z];
        let has_inflow = faces.iter().any(|f| f.is_inflow())
            || self
                .parts
                .iter()
                .filter(|p| p.visible)
                .any(|p| matches!(p.role, PartRole::SupplyFan { .. }));
        let has_outlet = faces.iter().any(|f| f.is_outlet())
            || self
                .parts
                .iter()
                .filter(|p| p.visible)
                .any(|p| matches!(p.role, PartRole::ExhaustVent { .. }));
        if has_inflow && !has_outlet {
            out.push(SetupWarning {
                severity: WarningSeverity::Warning,
                message_ko: "유입(급기) 경계는 있으나 압력 출구 또는 배기구가 없습니다. 질량 보존을 위해 최소 1개 출구를 설정하세요.".into(),
                message_en: "Inflow boundary present with no Pressure Outlet or Exhaust Vent — add at least one outlet for mass conservation.".into(),
                suggest_mm_to_m: false,
                suggest_expand_domain: false,
            });
        }

        out
    }

    /// Configures fluid, boundaries, turbulence, physics, and safe domain padding from a 3-question non-expert goal wizard.
    pub fn apply_goal_wizard(
        &mut self,
        goal: SimulationGoal,
        dir: FlowDirection,
        speed_m_s: f32,
        quality: GridPreset,
    ) {
        let spd = speed_m_s.clamp(0.1, 80.0);
        self.domain.grid_preset = quality;
        self.domain.turbulence = TurbulenceModel::WaleLes;
        self.domain.multiphase_vof = false;
        self.domain.species_enabled = false;
        self.domain.thermal_enabled = false;

        match goal {
            SimulationGoal::WindTunnel => {
                self.category = ScenarioCategory::ExternalWindTunnel;
                self.domain.fluid_id = "air_20c".into();
                self.fit_domain_around_parts(1.2, 2.4, 1.3);
            }
            SimulationGoal::FanDuct => {
                self.category = ScenarioCategory::InternalDuct;
                self.domain.fluid_id = "air_20c".into();
                self.fit_domain_around_parts(0.6, 1.2, 0.35);
            }
            SimulationGoal::IndoorVentilation => {
                self.category = ScenarioCategory::IndoorVentilation;
                self.domain.fluid_id = "air_20c".into();
                self.domain.species_enabled = true;
                self.domain.species_ambient_ppm = 420.0;
                self.fit_domain_around_parts(0.4, 0.4, 0.4);
            }
            SimulationGoal::WaterFlow => {
                self.category = ScenarioCategory::InternalDuct;
                self.domain.fluid_id = "water_25c".into();
                self.domain.multiphase_vof =
                    self.parts.iter().any(|p| matches!(p.role, PartRole::LiquidRegion));
                self.fit_domain_around_parts(0.7, 1.4, 0.5);
            }
            SimulationGoal::ThermalCooling => {
                self.category = ScenarioCategory::InternalDuct;
                self.domain.fluid_id = "air_20c".into();
                self.domain.thermal_enabled = true;
                self.domain.ambient_temp_c = 22.0;
                self.domain.heat_source_temp_c = 68.0;
                self.fit_domain_around_parts(0.8, 1.4, 0.8);
            }
        }

        let side_bc = match goal {
            SimulationGoal::WindTunnel => FaceBoundary::FreeSlipSymmetry,
            _ => FaceBoundary::NoSlipWall,
        };
        let mut b = DomainBoundaries {
            min_x: side_bc.clone(),
            max_x: side_bc.clone(),
            min_y: side_bc.clone(),
            max_y: side_bc.clone(),
            min_z: FaceBoundary::NoSlipWall,
            max_z: if matches!(goal, SimulationGoal::ThermalCooling | SimulationGoal::WindTunnel) {
                FaceBoundary::FreeSlipSymmetry
            } else {
                side_bc
            },
        };

        match dir {
            FlowDirection::PlusX => {
                b.min_x = FaceBoundary::VelocityInlet {
                    velocity: [spd, 0.0, 0.0],
                };
                b.max_x = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
            }
            FlowDirection::MinusX => {
                b.max_x = FaceBoundary::VelocityInlet {
                    velocity: [-spd, 0.0, 0.0],
                };
                b.min_x = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
            }
            FlowDirection::PlusY => {
                b.min_y = FaceBoundary::VelocityInlet {
                    velocity: [0.0, spd, 0.0],
                };
                b.max_y = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
            }
            FlowDirection::MinusY => {
                b.max_y = FaceBoundary::VelocityInlet {
                    velocity: [0.0, -spd, 0.0],
                };
                b.min_y = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
            }
            FlowDirection::MinusZ => {
                b.max_z = FaceBoundary::VelocityInlet {
                    velocity: [0.0, 0.0, -spd],
                };
                b.max_x = FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
            }
        }
        // Warm air may leave through the top unless the fan blows in there
        if goal == SimulationGoal::ThermalCooling && dir != FlowDirection::MinusZ {
            b.max_z = FaceBoundary::OpenVent;
        }
        self.domain.boundaries = b;
    }

    /// Auto-fits a padded wind-tunnel or flow-channel domain around all visible parts.
    pub fn fit_domain_around_parts(&mut self, upstream_pad: f32, downstream_pad: f32, side_pad: f32) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for p in self.parts.iter().filter(|p| p.visible) {
            let (plo, phi) = p.shape.bounds();
            // Skip degenerate parts (e.g. empty / NaN meshes) that would poison the domain
            let valid = (0..3).all(|k| plo[k].is_finite() && phi[k].is_finite() && plo[k] <= phi[k]);
            if !valid {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(plo[k]);
                hi[k] = hi[k].max(phi[k]);
            }
            any = true;
        }
        if !any {
            return;
        }
        let span = [
            (hi[0] - lo[0]).max(0.02),
            (hi[1] - lo[1]).max(0.02),
            (hi[2] - lo[2]).max(0.02),
        ];
        self.domain.min = [
            lo[0] - span[0] * upstream_pad,
            lo[1] - span[1] * side_pad,
            lo[2] - span[2] * (side_pad * 0.5),
        ];
        self.domain.max = [
            hi[0] + span[0] * downstream_pad,
            hi[1] + span[1] * side_pad,
            hi[2] + span[2] * side_pad,
        ];
    }

    /// Saves the project deterministically into a `.kflow` zip container.
    pub fn save_bytes(&self) -> Result<Vec<u8>, String> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default()
                .compression_method(CompressionMethod::Deflated)
                .last_modified_time(zip::DateTime::default());

            let manifest = serde_json::json!({
                "format": "kflow",
                "version": 2,
                "mode": "fluid_only",
                "generator": format!("KFlow {}", env!("CARGO_PKG_VERSION")),
            });
            zip.start_file("manifest.json", opts)
                .map_err(|e| e.to_string())?;
            let m_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
            zip.write_all(&m_bytes).map_err(|e| e.to_string())?;

            zip.start_file("project.json", opts)
                .map_err(|e| e.to_string())?;
            let p_bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
            zip.write_all(&p_bytes).map_err(|e| e.to_string())?;
            zip.finish().map_err(|e| e.to_string())?;
        }
        Ok(cursor.into_inner())
    }

    /// Brings a project written by an older version up to date.
    fn upgrade(mut self) -> Self {
        if self.format_version < 3 {
            // Up to format 2 the filter resistance was multiplied by the solver's velocity scale
            // (reference speed / 0.065); now it is the loss coefficient per metre it claims to be.
            for part in &mut self.parts {
                if let PartRole::PorousFilter { loss_coeff } = &mut part.role {
                    *loss_coeff /= 0.065;
                }
            }
            self.format_version = PROJECT_FORMAT;
        }
        self
    }

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        let project: Self = if bytes.starts_with(b"PK") {
            let mut archive =
                zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| e.to_string())?;
            let entry = archive
                .by_name("project.json")
                .map_err(|e| format!("missing project.json in .kflow archive: {e}"))?;
            if entry.size() > (256 << 20) {
                return Err("project.json exceeds 256 MiB safety limit".into());
            }
            let mut json_bytes = Vec::new();
            entry
                .take(256 << 20)
                .read_to_end(&mut json_bytes)
                .map_err(|e| e.to_string())?;
            serde_json::from_slice(&json_bytes)
        } else {
            serde_json::from_slice(bytes)
        }
        .map_err(|e| e.to_string())?;
        Ok(project.upgrade())
    }

    pub fn save_file(&self, path: &Path) -> Result<(), String> {
        let bytes = self.save_bytes()?;
        let tmp = path.with_extension("kflow.part");
        std::fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::load_bytes(&bytes)
    }
}
