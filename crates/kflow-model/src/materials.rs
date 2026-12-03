//! Physical property database for working fluids in pure 3D fluid dynamics (CFD).
//!
//! All properties are stored in strict SI units:
//! - Density `rho`: kg/m³
//! - Kinematic viscosity `nu`: m²/s
//! - Dynamic viscosity `mu = rho * nu`: Pa·s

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
}

impl FluidMaterial {
    /// Dynamic viscosity μ = ρ · ν [Pa·s]
    pub fn dynamic_viscosity(&self) -> f32 {
        self.density * self.kinematic_viscosity
    }
}

/// ICAO Standard Atmosphere gas density ratio `ρ(h) / ρ(0)` at altitude `altitude_m` [m].
pub fn altitude_density_factor(altitude_m: f32) -> f32 {
    let h = altitude_m.clamp(0.0, 15_000.0);
    (1.0 - 2.255_77e-5 * h).max(0.1).powf(4.255_88)
}

pub fn builtin_fluids() -> Vec<FluidMaterial> {
    vec![
        FluidMaterial {
            id: "air_20c".into(),
            name_ko: "공기 (표준 대기, 1 atm)".into(),
            name_en: "Air (Standard Atmosphere, 1 atm)".into(),
            category_ko: "기체 · 풍동/공조/덕트".into(),
            category_en: "Gas · Wind Tunnel / HVAC / Duct".into(),
            density: 1.204,
            kinematic_viscosity: 1.516e-5,
        },
        FluidMaterial {
            id: "water_25c".into(),
            name_ko: "물 (담수, 표준)".into(),
            name_en: "Water (Freshwater)".into(),
            category_ko: "액체 · 배관/수조/자유수면".into(),
            category_en: "Liquid · Piping / Open Channel / VOF".into(),
            density: 997.0,
            kinematic_viscosity: 0.893e-6,
        },
        FluidMaterial {
            id: "seawater".into(),
            name_ko: "해수 (염분 3.5%)".into(),
            name_en: "Seawater (3.5% Salinity)".into(),
            category_ko: "액체 · 선박/해양 유체".into(),
            category_en: "Liquid · Marine / Hydrodynamics".into(),
            density: 1025.0,
            kinematic_viscosity: 1.05e-6,
        },
        FluidMaterial {
            id: "glycol_50".into(),
            name_ko: "에틸렌글리콜 50% 수용액".into(),
            name_en: "Ethylene Glycol 50% Solution".into(),
            category_ko: "액체 · 산업용 순환 배관".into(),
            category_en: "Liquid · Industrial Loop".into(),
            density: 1068.0,
            kinematic_viscosity: 2.95e-6,
        },
        FluidMaterial {
            id: "hydraulic_oil".into(),
            name_ko: "유압 작동유 (ISO VG 32)".into(),
            name_en: "Hydraulic Oil (ISO VG 32)".into(),
            category_ko: "액체 · 밸브/유압 매니폴드".into(),
            category_en: "Liquid · Valve / Hydraulic Manifold".into(),
            density: 865.0,
            kinematic_viscosity: 3.2e-5,
        },
        FluidMaterial {
            id: "helium_25c".into(),
            name_ko: "헬륨 가스 (He, 저밀도 기체)".into(),
            name_en: "Helium Gas (He, Low-Density)".into(),
            category_ko: "기체 · 반도체/특수 유동".into(),
            category_en: "Gas · Semiconductor / Specialty".into(),
            density: 0.164,
            kinematic_viscosity: 1.22e-4,
        },
    ]
}

pub fn find_fluid(id: &str) -> FluidMaterial {
    builtin_fluids()
        .into_iter()
        .find(|f| f.id == id)
        .unwrap_or_else(|| builtin_fluids().remove(0))
}
