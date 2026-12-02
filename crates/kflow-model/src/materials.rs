//! Physical property databases for working fluids and conjugate heat transfer (CHT) solids.
//!
//! All properties are stored in strict SI units:
//! - Density `rho`: kg/m³
//! - Kinematic viscosity `nu`: m²/s
//! - Thermal conductivity `k`: W/(m·K)
//! - Specific heat capacity `cp`: J/(kg·K)
//! - Thermal expansion coefficient `beta`: 1/K

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FluidMaterial {
    pub id: String,
    pub name_ko: String,
    pub name_en: String,
    pub category_ko: String,
    pub category_en: String,
    /// Density ρ [kg/m³]
    pub density: f32,
    /// Kinematic viscosity ν = μ / ρ [m²/s]
    pub kinematic_viscosity: f32,
    /// Thermal conductivity k [W/(m·K)]
    pub thermal_conductivity: f32,
    /// Isobaric specific heat c_p [J/(kg·K)]
    pub specific_heat: f32,
    /// Volumetric thermal expansion coefficient β [1/K] for Boussinesq buoyancy
    pub thermal_expansion: f32,
    /// Reference temperature [°C] at which nominal properties are evaluated
    pub reference_temp_c: f32,
}

impl FluidMaterial {
    /// Thermal diffusivity α = k / (ρ · c_p) [m²/s]
    pub fn thermal_diffusivity(&self) -> f32 {
        self.thermal_conductivity / (self.density * self.specific_heat).max(1e-12)
    }

    /// Prandtl number Pr = ν / α
    pub fn prandtl(&self) -> f32 {
        self.kinematic_viscosity / self.thermal_diffusivity().max(1e-12)
    }

    /// Dynamic viscosity μ = ρ · ν [Pa·s]
    pub fn dynamic_viscosity(&self) -> f32 {
        self.density * self.kinematic_viscosity
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidMaterial {
    pub id: String,
    pub name_ko: String,
    pub name_en: String,
    /// Density ρ [kg/m³]
    pub density: f32,
    /// Isotropic / base thermal conductivity k [W/(m·K)]
    pub thermal_conductivity: f32,
    /// Optional orthotropic directional conductivity `[k_x, k_y, k_z]` [W/(m·K)]
    /// (e.g. multilayer copper-clad PCB with high in-plane `k_xy` and low through-plane `k_z`).
    #[serde(default)]
    pub k_xyz: Option<[f32; 3]>,
    /// Specific heat c_p [J/(kg·K)]
    pub specific_heat: f32,
    /// Surface thermal emissivity ε ∈ [0, 1] for Stefan-Boltzmann radiation
    #[serde(default = "default_emissivity")]
    pub emissivity: f32,
    /// Recommended continuous operating temperature limit [°C]
    pub warning_temp_c: f32,
    /// Critical maximum safe temperature [°C]
    pub max_temp_c: f32,
    /// Display RGB color `[0..1]` for 3D CAD rendering
    pub color_rgb: [f32; 3],
}

fn default_emissivity() -> f32 {
    0.80
}

impl SolidMaterial {
    pub fn thermal_diffusivity(&self) -> f32 {
        self.thermal_conductivity / (self.density * self.specific_heat).max(1e-12)
    }

    /// Returns directional thermal conductivity `[k_x, k_y, k_z]` [W/(m·K)].
    pub fn conductivity_xyz(&self) -> [f32; 3] {
        self.k_xyz.unwrap_or([
            self.thermal_conductivity,
            self.thermal_conductivity,
            self.thermal_conductivity,
        ])
    }

    /// Returns `[k_xy / k_base, k_z / k_base]` anisotropy ratios for compact GPU packing.
    pub fn anisotropy_ratios(&self) -> [f32; 2] {
        let base = self.thermal_conductivity.max(1e-6);
        let [kx, ky, kz] = self.conductivity_xyz();
        let k_xy = 0.5 * (kx + ky);
        [(k_xy / base).clamp(0.01, 200.0), (kz / base).clamp(0.01, 200.0)]
    }
}

/// ICAO Standard Atmosphere air density ratio `ρ(h) / ρ(0)` at altitude `altitude_m` [m].
pub fn altitude_density_factor(altitude_m: f32) -> f32 {
    let h = altitude_m.clamp(0.0, 15_000.0);
    (1.0 - 2.255_77e-5 * h).max(0.1).powf(4.255_88)
}

pub fn builtin_fluids() -> Vec<FluidMaterial> {
    vec![
        FluidMaterial {
            id: "air_20c".into(),
            name_ko: "공기 (실온 20 °C, 1 atm)".into(),
            name_en: "Air (20 °C, 1 atm)".into(),
            category_ko: "기체 · 공조/풍동/공랭".into(),
            category_en: "Gas · HVAC / Wind Tunnel / Air Cooling".into(),
            density: 1.204,
            kinematic_viscosity: 1.516e-5,
            thermal_conductivity: 0.0257,
            specific_heat: 1006.0,
            thermal_expansion: 3.41e-3,
            reference_temp_c: 20.0,
        },
        FluidMaterial {
            id: "air_50c".into(),
            name_ko: "고온 공기 (50 °C, 서버랙·밀폐함 내부)".into(),
            name_en: "Warm Air (50 °C, Enclosure / Server Rack)".into(),
            category_ko: "기체 · 전자기기 방열".into(),
            category_en: "Gas · Electronics Cooling".into(),
            density: 1.092,
            kinematic_viscosity: 1.798e-5,
            thermal_conductivity: 0.0280,
            specific_heat: 1007.0,
            thermal_expansion: 3.09e-3,
            reference_temp_c: 50.0,
        },
        FluidMaterial {
            id: "water_25c".into(),
            name_ko: "물 / 수랭 냉각수 (25 °C)".into(),
            name_en: "Water Coolant (25 °C)".into(),
            category_ko: "액체 · 수랭 콜드플레이트/배관".into(),
            category_en: "Liquid · Coldplate / Piping".into(),
            density: 997.0,
            kinematic_viscosity: 0.893e-6,
            thermal_conductivity: 0.607,
            specific_heat: 4181.0,
            thermal_expansion: 2.57e-4,
            reference_temp_c: 25.0,
        },
        FluidMaterial {
            id: "glycol_50".into(),
            name_ko: "에틸렌글리콜 50% 수용액 (부동 냉각수)".into(),
            name_en: "Ethylene Glycol 50% (Chiller Loop)".into(),
            category_ko: "액체 · 전기차 배터리/칠러".into(),
            category_en: "Liquid · EV Battery / Industrial Chiller".into(),
            density: 1068.0,
            kinematic_viscosity: 2.95e-6,
            thermal_conductivity: 0.415,
            specific_heat: 3320.0,
            thermal_expansion: 5.20e-4,
            reference_temp_c: 25.0,
        },
        FluidMaterial {
            id: "dielectric_novec".into(),
            name_ko: "절연 침지 냉각유 (불소계 플루오리너트)".into(),
            name_en: "Dielectric Immersion Fluid (Engineered Fluid)".into(),
            category_ko: "액체 · AI 서버 액침 냉각".into(),
            category_en: "Liquid · Data Center Immersion Cooling".into(),
            density: 1510.0,
            kinematic_viscosity: 0.38e-6,
            thermal_conductivity: 0.069,
            specific_heat: 1183.0,
            thermal_expansion: 1.60e-3,
            reference_temp_c: 25.0,
        },
        FluidMaterial {
            id: "mineral_oil".into(),
            name_ko: "절연 광유 (변압기·고전압 냉각유)".into(),
            name_en: "Dielectric Mineral Oil".into(),
            category_ko: "액체 · 전력기기/변압기".into(),
            category_en: "Liquid · Transformer / High Voltage".into(),
            density: 850.0,
            kinematic_viscosity: 1.45e-5,
            thermal_conductivity: 0.133,
            specific_heat: 1960.0,
            thermal_expansion: 7.00e-4,
            reference_temp_c: 40.0,
        },
        FluidMaterial {
            id: "helium_25c".into(),
            name_ko: "헬륨 가스 (He, 고열전도 불활성 기체)".into(),
            name_en: "Helium Gas (He, 25 °C)".into(),
            category_ko: "기체 · 특수 냉각/반도체".into(),
            category_en: "Gas · Semiconductor / Specialty".into(),
            density: 0.164,
            kinematic_viscosity: 1.22e-4,
            thermal_conductivity: 0.155,
            specific_heat: 5193.0,
            thermal_expansion: 3.35e-3,
            reference_temp_c: 25.0,
        },
    ]
}

pub fn builtin_solids() -> Vec<SolidMaterial> {
    vec![
        SolidMaterial {
            id: "al_6061".into(),
            name_ko: "알루미늄 6061-T6 (방열판·기구물)".into(),
            name_en: "Aluminum 6061-T6 (Heatsink / Chassis)".into(),
            density: 2700.0,
            thermal_conductivity: 167.0,
            k_xyz: None,
            specific_heat: 896.0,
            emissivity: 0.25,
            warning_temp_c: 100.0,
            max_temp_c: 150.0,
            color_rgb: [0.76, 0.79, 0.84],
        },
        SolidMaterial {
            id: "al_6061_anodized".into(),
            name_ko: "흑색 아노다이징 알루미늄 (고방사 방열판, ε=0.85)".into(),
            name_en: "Black Anodized Aluminum (High-Emissivity, ε=0.85)".into(),
            density: 2700.0,
            thermal_conductivity: 167.0,
            k_xyz: None,
            specific_heat: 896.0,
            emissivity: 0.85,
            warning_temp_c: 100.0,
            max_temp_c: 150.0,
            color_rgb: [0.20, 0.23, 0.27],
        },
        SolidMaterial {
            id: "copper_c11000".into(),
            name_ko: "무산소 구리 C11000 (히트스프레더·수랭블록)".into(),
            name_en: "Copper C11000 (Heat Spreader / Coldplate)".into(),
            density: 8940.0,
            thermal_conductivity: 391.0,
            k_xyz: None,
            specific_heat: 385.0,
            emissivity: 0.12,
            warning_temp_c: 120.0,
            max_temp_c: 200.0,
            color_rgb: [0.84, 0.52, 0.34],
        },
        SolidMaterial {
            id: "silicon_die".into(),
            name_ko: "실리콘 반도체 칩 (CPU / GPU / 전력소자)".into(),
            name_en: "Silicon Die (CPU / GPU / Power IC)".into(),
            density: 2330.0,
            thermal_conductivity: 130.0,
            k_xyz: None,
            specific_heat: 700.0,
            emissivity: 0.72,
            warning_temp_c: 75.0,
            max_temp_c: 95.0,
            color_rgb: [0.24, 0.28, 0.34],
        },
        SolidMaterial {
            id: "fr4_pcb".into(),
            name_ko: "FR-4 단면 에폭시 PCB (등방성 k=0.85)".into(),
            name_en: "FR-4 Single-Layer Epoxy PCB (Isotropic)".into(),
            density: 1850.0,
            thermal_conductivity: 0.85,
            k_xyz: None,
            specific_heat: 1100.0,
            emissivity: 0.88,
            warning_temp_c: 85.0,
            max_temp_c: 105.0,
            color_rgb: [0.16, 0.44, 0.30],
        },
        SolidMaterial {
            id: "fr4_pcb_multilayer".into(),
            name_ko: "4층 2oz 구리 다층 PCB (이방성 k_xy=28 / k_z=0.45)".into(),
            name_en: "4-Layer 2oz Cu PCB (Orthotropic k_xy=28, k_z=0.45)".into(),
            density: 2150.0,
            thermal_conductivity: 28.0,
            k_xyz: Some([28.0, 28.0, 0.45]),
            specific_heat: 950.0,
            emissivity: 0.86,
            warning_temp_c: 90.0,
            max_temp_c: 115.0,
            color_rgb: [0.10, 0.52, 0.32],
        },
        SolidMaterial {
            id: "ceramic_aln".into(),
            name_ko: "질화알루미늄 세라믹 (AlN 방열 기판)".into(),
            name_en: "Aluminum Nitride Ceramic (AlN)".into(),
            density: 3260.0,
            thermal_conductivity: 170.0,
            k_xyz: None,
            specific_heat: 740.0,
            emissivity: 0.90,
            warning_temp_c: 200.0,
            max_temp_c: 350.0,
            color_rgb: [0.88, 0.87, 0.83],
        },
        SolidMaterial {
            id: "steel_304".into(),
            name_ko: "스테인리스강 SUS304 (케이스·덕트)".into(),
            name_en: "Stainless Steel SUS304".into(),
            density: 8000.0,
            thermal_conductivity: 16.2,
            k_xyz: None,
            specific_heat: 500.0,
            emissivity: 0.35,
            warning_temp_c: 250.0,
            max_temp_c: 400.0,
            color_rgb: [0.62, 0.65, 0.69],
        },
        SolidMaterial {
            id: "abs_plastic".into(),
            name_ko: "ABS / 폴리카보네이트 플라스틱 외함".into(),
            name_en: "ABS / Polycarbonate Enclosure".into(),
            density: 1050.0,
            thermal_conductivity: 0.22,
            k_xyz: None,
            specific_heat: 1400.0,
            emissivity: 0.92,
            warning_temp_c: 65.0,
            max_temp_c: 80.0,
            color_rgb: [0.35, 0.38, 0.42],
        },
        SolidMaterial {
            id: "concrete_wall".into(),
            name_ko: "콘크리트·석고보드 건축 벽체/가구".into(),
            name_en: "Concrete / Gypsum Building Structure".into(),
            density: 2100.0,
            thermal_conductivity: 1.35,
            k_xyz: None,
            specific_heat: 880.0,
            emissivity: 0.91,
            warning_temp_c: 50.0,
            max_temp_c: 80.0,
            color_rgb: [0.72, 0.71, 0.68],
        },
        SolidMaterial {
            id: "human_thermal".into(),
            name_ko: "실내 발열원 (재실자·장비 등가체)".into(),
            name_en: "Indoor Thermal Load (Occupant / Appliance)".into(),
            density: 985.0,
            thermal_conductivity: 0.55,
            k_xyz: None,
            specific_heat: 3500.0,
            emissivity: 0.95,
            warning_temp_c: 38.0,
            max_temp_c: 45.0,
            color_rgb: [0.78, 0.58, 0.44],
        },
    ]
}

pub fn find_fluid(id: &str) -> FluidMaterial {
    builtin_fluids()
        .into_iter()
        .find(|f| f.id == id)
        .unwrap_or_else(|| builtin_fluids().remove(0))
}

pub fn find_solid(id: &str) -> SolidMaterial {
    builtin_solids()
        .into_iter()
        .find(|s| s.id == id)
        .unwrap_or_else(|| builtin_solids().remove(0))
}
