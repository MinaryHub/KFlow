//! CFD & Conjugate Heat Transfer project document, geometry parts, boundaries, and `.kflow` archive I/O.

use std::io::{Cursor, Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::CompressionMethod;

use crate::materials::{
    altitude_density_factor, find_fluid, find_solid, FluidMaterial, SolidMaterial,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScenarioCategory {
    ElectronicsCooling,
    IndoorHvac,
    ExternalWindTunnel,
    InternalPipe,
    MultiphaseFreeSurface,
}

impl ScenarioCategory {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::ElectronicsCooling, true) => "전자기기 방열 · 히트싱크",
            (Self::ElectronicsCooling, false) => "Electronics Cooling & CHT",
            (Self::IndoorHvac, true) => "실내 환기 · 공조 열쾌적성",
            (Self::IndoorHvac, false) => "Indoor HVAC & Ventilation",
            (Self::ExternalWindTunnel, true) => "외부 풍동 · 공력 해석",
            (Self::ExternalWindTunnel, false) => "External Wind Tunnel",
            (Self::InternalPipe, true) => "내부 배관 · 열교환 채널",
            (Self::InternalPipe, false) => "Internal Pipe & Channel",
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
    Custom,
}

impl GridPreset {
    pub fn label(self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::Fast, true) => "빠름 (초기 검토 · 실시간)",
            (Self::Fast, false) => "Fast (Real-time preview)",
            (Self::Standard, true) => "표준 (권장 균형)",
            (Self::Standard, false) => "Standard (Balanced)",
            (Self::Fine, true) => "정밀 (핀·경계층 상세)",
            (Self::Fine, false) => "Fine (Detailed fins/wake)",
            (Self::Ultra, true) => "초정밀 (GPU 고해상도)",
            (Self::Ultra, false) => "Ultra (High-res GPU)",
            (Self::Custom, true) => "사용자 직접 지정",
            (Self::Custom, false) => "Custom grid",
        }
    }

    pub fn longest_axis_cells(self) -> usize {
        match self {
            Self::Fast => 44,
            Self::Standard => 64,
            Self::Fine => 88,
            Self::Ultra => 116,
            Self::Custom => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverBackendPref {
    AutoGpu,
    Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurbulenceModel {
    SmagorinskyLes,
    Laminar,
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
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum FaceBoundary {
    /// Prescribed velocity vector `[ux, uy, uz]` [m/s] and inlet fluid temperature [°C].
    VelocityInlet {
        velocity: [f32; 3],
        temperature_c: f32,
    },
    /// Constant static gauge pressure outlet [Pa] with zero-gradient thermal outflow.
    PressureOutlet {
        gauge_pa: f32,
        backflow_temp_c: f32,
    },
    /// No-slip wall with zero heat flux (insulated).
    NoSlipAdiabatic,
    /// No-slip wall held at a constant temperature [°C].
    NoSlipIsothermal { temperature_c: f32 },
    /// No-slip wall with external convective cooling `q'' = h_w_m2k * (T_w - ambient_temp_c)` (Robin BC).
    NoSlipConvection {
        h_w_m2k: f32,
        ambient_temp_c: f32,
    },
    /// No-slip wall with prescribed inward surface heat flux `flux_w_m2` [W/m²] (e.g. solar load, Neumann BC).
    NoSlipHeatFlux { flux_w_m2: f32 },
    /// Free-slip symmetry / wind-tunnel side wall (zero normal velocity, zero shear, adiabatic).
    FreeSlipSymmetry,
    /// Natural-convection open vent at ambient pressure and ambient backflow temperature.
    NaturalVent { ambient_temp_c: f32 },
}

impl FaceBoundary {
    pub fn kind_label(&self, ko: bool) -> &'static str {
        match (self, ko) {
            (Self::VelocityInlet { .. }, true) => "유속 입구 (급기)",
            (Self::VelocityInlet { .. }, false) => "Velocity Inlet",
            (Self::PressureOutlet { .. }, true) => "압력 출구 (배기)",
            (Self::PressureOutlet { .. }, false) => "Pressure Outlet",
            (Self::NoSlipAdiabatic, true) => "단열 벽면 (점착)",
            (Self::NoSlipAdiabatic, false) => "Adiabatic No-Slip Wall",
            (Self::NoSlipIsothermal { .. }, true) => "등온 벽면 (고정 온도)",
            (Self::NoSlipIsothermal { .. }, false) => "Isothermal No-Slip Wall",
            (Self::NoSlipConvection { .. }, true) => "외부 대류 벽면 (h_ext)",
            (Self::NoSlipConvection { .. }, false) => "External Convection (h)",
            (Self::NoSlipHeatFlux { .. }, true) => "열유속 벽면 (W/m²)",
            (Self::NoSlipHeatFlux { .. }, false) => "Heat Flux Wall (W/m²)",
            (Self::FreeSlipSymmetry, true) => "대칭/슬립 벽면 (풍동 외벽)",
            (Self::FreeSlipSymmetry, false) => "Free-Slip / Symmetry",
            (Self::NaturalVent { .. }, true) => "자연 통풍구 (개방 경계)",
            (Self::NaturalVent { .. }, false) => "Open Natural Vent",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
                velocity: [2.0, 0.0, 0.0],
                temperature_c: 22.0,
            },
            max_x: FaceBoundary::PressureOutlet {
                gauge_pa: 0.0,
                backflow_temp_c: 22.0,
            },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::NoSlipAdiabatic,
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

fn default_rad_temp() -> f32 {
    24.0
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

fn default_thermal_dt() -> f32 {
    0.5
}

fn default_conv_temp_tol() -> f32 {
    0.02
}

fn default_conv_vel_tol() -> f32 {
    0.003
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DomainConfig {
    /// Minimum corner `[x, y, z]` in world metres (Z is up, matching Kreate).
    pub min: [f32; 3],
    /// Maximum corner `[x, y, z]` in world metres.
    pub max: [f32; 3],
    pub grid_preset: GridPreset,
    /// Custom grid dimensions `[nx, ny, nz]` when `grid_preset == GridPreset::Custom`.
    pub custom_cells: [usize; 3],
    pub fluid_id: String,
    pub ambient_temp_c: f32,
    /// Gravity vector `[gx, gy, gz]` [m/s²]; default `[0, 0, -9.81]`.
    pub gravity: [f32; 3],
    /// Enables Boussinesq thermal buoyancy body force `F_b = -ρ β (T - T_amb) g`.
    pub buoyancy_enabled: bool,
    pub turbulence: TurbulenceModel,
    /// Smagorinsky subgrid constant `C_s` (typical 0.12–0.17).
    pub smagorinsky_cs: f32,
    /// Turbulent Prandtl number `Pr_t` (typical 0.85).
    pub turbulent_prandtl: f32,
    /// Enables Stefan-Boltzmann surface-to-ambient thermal radiation on solid-fluid interfaces.
    #[serde(default)]
    pub radiation_enabled: bool,
    /// Far-field / enclosure radiation sink temperature `T_rad` [°C].
    #[serde(default = "default_rad_temp")]
    pub radiation_ambient_c: f32,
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
    /// Enables implicit Backward-Euler transient thermal inertia `ρ·cp·∂T/∂t` (false = steady-state CHT).
    #[serde(default)]
    pub transient_thermal: bool,
    /// Physical thermal time step `Δt_th` [s] per solver step when `transient_thermal` is true.
    #[serde(default = "default_thermal_dt")]
    pub thermal_dt_s: f32,
    /// Automatically pause solver when temperature and velocity residuals meet convergence tolerances.
    #[serde(default)]
    pub auto_stop_converged: bool,
    /// Max temperature change tolerance per step [°C] for steady convergence.
    #[serde(default = "default_conv_temp_tol")]
    pub convergence_temp_tol_c: f32,
    /// Relative velocity L2 residual tolerance for steady convergence.
    #[serde(default = "default_conv_vel_tol")]
    pub convergence_vel_tol: f32,
    /// Installation altitude above sea level [m] for ICAO barometric gas density derating.
    #[serde(default)]
    pub altitude_m: f32,
    pub backend_pref: SolverBackendPref,
    pub boundaries: DomainBoundaries,
}

impl Default for DomainConfig {
    fn default() -> Self {
        Self {
            min: [-0.08, -0.06, 0.0],
            max: [0.16, 0.06, 0.08],
            grid_preset: GridPreset::Standard,
            custom_cells: [64, 40, 32],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 24.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.14,
            turbulent_prandtl: 0.85,
            radiation_enabled: false,
            radiation_ambient_c: 24.0,
            multiphase_vof: false,
            vof_liquid_density: 997.0,
            vof_surface_tension: 0.0728,
            species_enabled: false,
            species_ambient_ppm: 420.0,
            species_diffusivity: 1.6e-5,
            transient_thermal: false,
            thermal_dt_s: 0.5,
            auto_stop_converged: false,
            convergence_temp_tol_c: 0.02,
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
            let nx = self.custom_cells[0].clamp(12, 256);
            let dx = size[0] / nx as f32;
            let ny = ((size[1] / dx).round() as usize).clamp(12, 256);
            let nz = ((size[2] / dx).round() as usize).clamp(12, 256);
            return ([nx, ny, nz], dx);
        }
        let max_len = size[0].max(size[1]).max(size[2]);
        let n_max = self.grid_preset.longest_axis_cells();
        let dx = max_len / n_max as f32;
        let nx = ((size[0] / dx).round() as usize).clamp(12, 220);
        let ny = ((size[1] / dx).round() as usize).clamp(12, 220);
        let nz = ((size[2] / dx).round() as usize).clamp(12, 220);
        ([nx, ny, nz], size[0] / nx as f32)
    }

    pub fn fluid(&self) -> FluidMaterial {
        let mut f = find_fluid(&self.fluid_id);
        // Apply ICAO barometric air density derating for gases (`rho < 50 kg/m³`)
        if self.altitude_m > 1.0 && f.density < 50.0 {
            let factor = altitude_density_factor(self.altitude_m);
            f.density *= factor;
            // Dynamic viscosity μ is pressure-independent, so kinematic viscosity ν = μ / ρ scales as 1 / factor.
            f.kinematic_viscosity /= factor;
        }
        f
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PartThermalMode {
    /// Insulated solid obstacle (`q = 0` at surface).
    Adiabatic,
    /// Conjugate heat transfer (passive thermally conducting solid such as heatsink fins or chassis).
    Conduction,
    /// Active volumetric heat generation `watts` [W] inside a solid part (e.g. CPU die, VRM, occupant).
    HeatPower { watts: f32 },
    /// Solid held at a fixed temperature [°C] (e.g. chiller coldplate, hot window, boiling pipe).
    FixedTemperature { temperature_c: f32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PartRole {
    Solid {
        material_id: String,
        thermal: PartThermalMode,
    },
    /// Internal momentum & fresh-air supply (fixed-velocity HVAC diffuser / blower).
    SupplyFan {
        velocity: [f32; 3],
        supply_temp_c: f32,
    },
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
        /// Optional conditioned supply temperature [°C] (None = recirculating fan)
        supply_temp_c: Option<f32>,
    },
    /// Internal pressure sink / return exhaust grille.
    ExhaustVent { gauge_pa: f32 },
    /// Porous medium (filter, perforated grill) with Darcy-Forchheimer loss coefficient `loss_coeff` [1/m].
    PorousFilter { loss_coeff: f32 },
    /// Initial liquid volume (`α = 1.0`) for 3D VOF free-surface / dam-break / sloshing simulation.
    LiquidRegion { initial_temp_c: f32 },
    /// Volumetric gas/contaminant emitter (e.g. CO₂ exhalation or smoke source, `ppm·m³/s`).
    SpeciesSource { emission_rate_ppm_m3s: f32 },
}

impl PartRole {
    pub fn summary_label(&self, ko: bool) -> String {
        match self {
            Self::Solid {
                material_id,
                thermal,
            } => {
                let mat = find_solid(material_id);
                let mat_name = if ko { &mat.name_ko } else { &mat.name_en };
                match thermal {
                    PartThermalMode::Adiabatic => {
                        if ko {
                            format!("단열 고체 ({mat_name})")
                        } else {
                            format!("Adiabatic Solid ({mat_name})")
                        }
                    }
                    PartThermalMode::Conduction => {
                        if ko {
                            format!("열전도 방열체 ({mat_name})")
                        } else {
                            format!("Conducting Solid ({mat_name})")
                        }
                    }
                    PartThermalMode::HeatPower { watts } => {
                        if ko {
                            format!("발열 부품 ({watts:.1} W · {mat_name})")
                        } else {
                            format!("Heat Source ({watts:.1} W · {mat_name})")
                        }
                    }
                    PartThermalMode::FixedTemperature { temperature_c } => {
                        if ko {
                            format!("고정 온도 ({temperature_c:.1} °C)")
                        } else {
                            format!("Fixed Temp ({temperature_c:.1} °C)")
                        }
                    }
                }
            }
            Self::SupplyFan {
                velocity,
                supply_temp_c,
            } => {
                let speed =
                    (velocity[0].powi(2) + velocity[1].powi(2) + velocity[2].powi(2)).sqrt();
                if ko {
                    format!("급기 디퓨저 ({speed:.2} m/s, {supply_temp_c:.1} °C)")
                } else {
                    format!("Supply Diffuser ({speed:.2} m/s, {supply_temp_c:.1} °C)")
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
            Self::LiquidRegion { initial_temp_c } => {
                if ko {
                    format!("초기 액체 수조 영역 (VOF α=1, {initial_temp_c:.1} °C)")
                } else {
                    format!("VOF Liquid Volume (α=1, {initial_temp_c:.1} °C)")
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

    pub fn solid_material(&self) -> Option<SolidMaterial> {
        match self {
            Self::Solid { material_id, .. } => Some(find_solid(material_id)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    TriMesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        source_label: String,
    },
}

impl PartShape {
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
                for v in vertices {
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
                // Signed tetrahedral volume for closed meshes, falling back to bounding-box fill.
                let mut signed = 0.0f64;
                for tri in indices {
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
                for v in vertices {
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
                for v in vertices {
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
                for v in vertices {
                    rot(v);
                }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScenePart {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub shape: PartShape,
    pub role: PartRole,
    /// Interfacial Thermal Contact Resistance (TIM / grease / pad) `R''_c` in `[K·cm²/W]`
    /// applied across solid–solid faces touching another distinct part (0.0 = ideal bonded contact).
    #[serde(default)]
    pub contact_resistance_k_cm2_w: f32,
}

impl ScenePart {
    pub fn display_color(&self) -> [f32; 3] {
        match &self.role {
            PartRole::Solid {
                material_id,
                thermal,
            } => {
                if matches!(thermal, PartThermalMode::HeatPower { watts } if *watts > 0.0) {
                    [0.92, 0.38, 0.22]
                } else if matches!(thermal, PartThermalMode::FixedTemperature { .. }) {
                    [0.24, 0.62, 0.88]
                } else {
                    find_solid(material_id).color_rgb
                }
            }
            PartRole::SupplyFan { .. } => [0.18, 0.72, 0.82],
            PartRole::AxialFan { .. } => [0.16, 0.62, 0.90],
            PartRole::ExhaustVent { .. } => [0.46, 0.76, 0.44],
            PartRole::PorousFilter { .. } => [0.68, 0.64, 0.46],
            PartRole::LiquidRegion { .. } => [0.14, 0.56, 0.92],
            PartRole::SpeciesSource { .. } => [0.88, 0.66, 0.20],
        }
    }
}

/// Pinned 3D virtual thermocouple / anemometer sensor probe.
#[derive(Clone, Debug, Serialize, Deserialize)]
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

/// Pre-flight CAD/grid/boundary diagnostic warning for real-world engineering reliability.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SetupWarning {
    pub severity: WarningSeverity,
    pub message_ko: String,
    pub message_en: String,
    pub suggest_mm_to_m: bool,
}

fn default_next_probe_id() -> u64 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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
    #[serde(default)]
    pub custom_solids: Vec<SolidMaterial>,
}

impl Default for Project {
    fn default() -> Self {
        crate::presets::preset_by_id("cpu_heatsink")
    }
}

impl Project {
    pub fn add_part(&mut self, name: impl Into<String>, shape: PartShape, role: PartRole) -> u64 {
        let id = self.next_part_id;
        self.next_part_id += 1;
        self.parts.push(ScenePart {
            id,
            name: name.into(),
            visible: true,
            shape,
            role,
            contact_resistance_k_cm2_w: 0.0,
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
        copy.name = format!("{} (복사)", copy.name);
        copy.shape.translate(offset);
        self.parts.push(copy);
        Some(id)
    }

    /// Returns all built-in solids plus project-specific custom solid materials.
    pub fn all_solids(&self) -> Vec<SolidMaterial> {
        let mut list = crate::materials::builtin_solids();
        list.extend(self.custom_solids.iter().cloned());
        list
    }

    /// Resolves a solid material by ID, checking project custom solids before built-ins.
    pub fn find_solid(&self, id: &str) -> SolidMaterial {
        if let Some(m) = self.custom_solids.iter().find(|s| s.id == id) {
            return m.clone();
        }
        find_solid(id)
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

    /// Pre-flight CAD scale, thin-feature grid resolution, and thermal-escape diagnostics.
    pub fn diagnose_setup(&self) -> Vec<SetupWarning> {
        let mut out = Vec::new();
        let d_size = self.domain.size();
        let max_dim = d_size[0].max(d_size[1]).max(d_size[2]);
        let (_, dx) = self.domain.resolved_grid();

        if max_dim > 40.0 {
            out.push(SetupWarning {
                severity: WarningSeverity::Warning,
                message_ko: format!(
                    "도메인 크기가 {max_dim:.1} m로 매우 큽니다. mm 단위 CAD/STL을 m로 가져왔을 가능성이 높습니다."
                ),
                message_en: format!(
                    "Domain spans {max_dim:.1} m — imported CAD/STL may be in millimetres instead of metres."
                ),
                suggest_mm_to_m: true,
            });
        }

        // Check for thin solid parts thinner than 0.65 * dx
        let mut thin_names = Vec::new();
        for p in self.parts.iter().filter(|p| p.visible) {
            let (lo, hi) = p.shape.bounds();
            let min_t = (hi[0] - lo[0]).min(hi[1] - lo[1]).min(hi[2] - lo[2]);
            if min_t > 1e-6 && min_t < dx * 0.65 {
                thin_names.push(p.name.clone());
            }
        }
        if !thin_names.is_empty() {
            let sample = thin_names.iter().take(2).cloned().collect::<Vec<_>>().join(", ");
            out.push(SetupWarning {
                severity: WarningSeverity::Info,
                message_ko: format!(
                    "격자 간격(Δx = {:.2} mm)보다 얇은 부품 {}개({sample} 등)가 있습니다. '정밀' 격자를 권장합니다.",
                    dx * 1000.0,
                    thin_names.len()
                ),
                message_en: format!(
                    "{} part(s) ({sample}) are thinner than cell size Δx = {:.2} mm; consider Fine grid.",
                    thin_names.len(),
                    dx * 1000.0
                ),
                suggest_mm_to_m: false,
            });
        }

        // Check if steady-state heat source exists with zero thermal escape path
        if self.total_heat_watts() > 0.1
            && !self.domain.transient_thermal
            && !self.domain.radiation_enabled
        {
            let b = &self.domain.boundaries;
            let faces = [&b.min_x, &b.max_x, &b.min_y, &b.max_y, &b.min_z, &b.max_z];
            let has_face_sink = faces.iter().any(|f| {
                !matches!(
                    f,
                    FaceBoundary::NoSlipAdiabatic
                        | FaceBoundary::FreeSlipSymmetry
                        | FaceBoundary::NoSlipHeatFlux { .. }
                )
            });
            let has_part_sink = self.parts.iter().filter(|p| p.visible).any(|p| {
                matches!(
                    p.role,
                    PartRole::SupplyFan { .. }
                        | PartRole::ExhaustVent { .. }
                        | PartRole::Solid {
                            thermal: PartThermalMode::FixedTemperature { .. },
                            ..
                        }
                )
            });
            if !has_face_sink && !has_part_sink {
                out.push(SetupWarning {
                    severity: WarningSeverity::Warning,
                    message_ko: "발열 부품이 있으나 모든 외벽이 단열 상태입니다. 외부 대류(h_ext), 통풍구, 또는 복사 냉각을 설정하세요.".into(),
                    message_en: "Heat source present with all outer walls adiabatic — add external convection (h), vents, or radiation.".into(),
                    suggest_mm_to_m: false,
                });
            }
        }

        out
    }

    pub fn total_heat_watts(&self) -> f32 {
        self.parts
            .iter()
            .filter(|p| p.visible)
            .map(|p| match &p.role {
                PartRole::Solid {
                    thermal: PartThermalMode::HeatPower { watts },
                    ..
                } => *watts,
                _ => 0.0,
            })
            .sum()
    }

    /// Auto-fits a padded wind-tunnel or thermal-enclosure domain around all visible parts.
    pub fn fit_domain_around_parts(&mut self, upstream_pad: f32, downstream_pad: f32, side_pad: f32) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut any = false;
        for p in self.parts.iter().filter(|p| p.visible) {
            let (plo, phi) = p.shape.bounds();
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
                "version": 1,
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

    pub fn load_bytes(bytes: &[u8]) -> Result<Self, String> {
        // Accept either `.kflow` zip container or raw `project.json` for easy scripting.
        if bytes.starts_with(b"PK") {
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
            serde_json::from_slice(&json_bytes).map_err(|e| e.to_string())
        } else {
            serde_json::from_slice(bytes).map_err(|e| e.to_string())
        }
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
