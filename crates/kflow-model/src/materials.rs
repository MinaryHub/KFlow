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

    /// Kinematic viscosity ν(T) [m²/s] evaluated at local temperature `temp_c` [°C].
    pub fn kinematic_viscosity_at_temp(&self, temp_c: f32, ref_temp_c: f32) -> f32 {
        self.kinematic_viscosity
            * fluid_viscosity_temp_multiplier(self.density, temp_c, ref_temp_c)
    }
}

/// Temperature-dependent kinematic viscosity multiplier `ν(T) / ν(T_ref)`:
/// - Gases (`ρ < 50 kg/m³`): Isobaric Sutherland's Law `(T/T0)^(5/2) * (T0 + 110.4) / (T + 110.4)`
/// - Liquids (`ρ ≥ 50 kg/m³`): NIST Vogel-Fulcher-Tammann law `10^(247.8/(T - 140) - 247.8/(T0 - 140))`
#[inline]
pub fn fluid_viscosity_temp_multiplier(density: f32, temp_c: f32, ref_temp_c: f32) -> f32 {
    let t_k = (temp_c + 273.15).clamp(210.0, 900.0);
    let t0_k = (ref_temp_c + 273.15).clamp(210.0, 900.0);
    if (t_k - t0_k).abs() < 0.05 {
        return 1.0;
    }
    if density < 50.0 {
        let s = 110.4f32;
        let ratio = t_k / t0_k;
        (ratio * ratio * ratio.sqrt() * (t0_k + s) / (t_k + s)).clamp(0.35, 3.5)
    } else {
        let exp_t = 247.8 / (t_k - 140.0).max(45.0);
        let exp_0 = 247.8 / (t0_k - 140.0).max(45.0);
        10.0f32.powf(exp_t - exp_0).clamp(0.18, 4.5)
    }
}

/// Temperature-dependent fluid molecular thermal conductivity multiplier `k_f(T) / k_f(T_ref)`.
#[inline]
pub fn fluid_thermal_cond_temp_multiplier(density: f32, temp_c: f32, ref_temp_c: f32) -> f32 {
    let t_k = (temp_c + 273.15).clamp(210.0, 900.0);
    let t0_k = (ref_temp_c + 273.15).clamp(210.0, 900.0);
    if (t_k - t0_k).abs() < 0.05 {
        return 1.0;
    }
    if density < 50.0 {
        // Gas thermal conductivity ~ (T / T0)^0.81
        (t_k / t0_k).powf(0.81).clamp(0.5, 2.5)
    } else {
        // Water thermal conductivity rises ~0.19%/K between 10°C and 90°C
        (1.0 + 0.0019 * (t_k - t0_k)).clamp(0.75, 1.35)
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

fn default_solid_emissivity() -> f32 {
    0.82
}

/// Solid material properties for 3D Conjugate Heat Transfer (CHT) conduction & surface radiation inside solid CAD parts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolidMaterial {
    pub id: String,
    pub name_ko: String,
    pub name_en: String,
    /// Thermal conductivity `k` [W/(m·K)]
    pub thermal_conductivity_w_mk: f32,
    /// Density `ρ_s` [kg/m³]
    pub density: f32,
    /// Specific heat capacity `c_p` [J/(kg·K)]
    pub specific_heat_j_kgk: f32,
    /// Default infrared thermal surface emissivity `ε ∈ [0, 1]` for Stefan-Boltzmann radiation.
    #[serde(default = "default_solid_emissivity")]
    pub default_emissivity: f32,
}

impl SolidMaterial {
    /// Thermal diffusivity `α_s = k / (ρ_s · c_p)` [m²/s].
    pub fn thermal_diffusivity(&self) -> f32 {
        self.thermal_conductivity_w_mk / (self.density * self.specific_heat_j_kgk).max(1.0)
    }
}

pub fn builtin_solids() -> Vec<SolidMaterial> {
    vec![
        SolidMaterial {
            id: "al_6061".into(),
            name_ko: "알루미늄 6061 (양극산화 방열판, 167 W/m·K · ε=0.82)".into(),
            name_en: "Aluminum 6061 (Anodized Heatsink, 167 W/m·K · ε=0.82)".into(),
            thermal_conductivity_w_mk: 167.0,
            density: 2700.0,
            specific_heat_j_kgk: 896.0,
            default_emissivity: 0.82,
        },
        SolidMaterial {
            id: "copper".into(),
            name_ko: "구리 C1100 (히트스프레더/냉각판, 398 W/m·K · ε=0.15)".into(),
            name_en: "Copper C1100 (Coldplate/Spreader, 398 W/m·K · ε=0.15)".into(),
            thermal_conductivity_w_mk: 398.0,
            density: 8960.0,
            specific_heat_j_kgk: 385.0,
            default_emissivity: 0.15,
        },
        SolidMaterial {
            id: "silicon_die".into(),
            name_ko: "실리콘 반도체 패키지 (CPU/GPU 다이, 130 W/m·K · ε=0.70)".into(),
            name_en: "Silicon Semiconductor Die (130 W/m·K · ε=0.70)".into(),
            thermal_conductivity_w_mk: 130.0,
            density: 2330.0,
            specific_heat_j_kgk: 700.0,
            default_emissivity: 0.70,
        },
        SolidMaterial {
            id: "steel_304".into(),
            name_ko: "스테인리스 SUS304 (배관/덕트, 16.2 W/m·K · ε=0.45)".into(),
            name_en: "Stainless Steel 304 (16.2 W/m·K · ε=0.45)".into(),
            thermal_conductivity_w_mk: 16.2,
            density: 8000.0,
            specific_heat_j_kgk: 500.0,
            default_emissivity: 0.45,
        },
        SolidMaterial {
            id: "pcb_fr4".into(),
            name_ko: "FR-4 PCB 기판 (0.35 W/m·K · ε=0.90)".into(),
            name_en: "FR-4 PCB Substrate (0.35 W/m·K · ε=0.90)".into(),
            thermal_conductivity_w_mk: 0.35,
            density: 1850.0,
            specific_heat_j_kgk: 1100.0,
            default_emissivity: 0.90,
        },
        SolidMaterial {
            id: "plastic_abs".into(),
            name_ko: "ABS / 폴리카보네이트 외함 (0.22 W/m·K · ε=0.92)".into(),
            name_en: "ABS / Polycarbonate Enclosure (0.22 W/m·K · ε=0.92)".into(),
            thermal_conductivity_w_mk: 0.22,
            density: 1050.0,
            specific_heat_j_kgk: 1400.0,
            default_emissivity: 0.92,
        },
        SolidMaterial {
            id: "concrete".into(),
            name_ko: "건축 콘크리트 / 벽체 (1.4 W/m·K · ε=0.91)".into(),
            name_en: "Architectural Concrete (1.4 W/m·K · ε=0.91)".into(),
            thermal_conductivity_w_mk: 1.4,
            density: 2300.0,
            specific_heat_j_kgk: 880.0,
            default_emissivity: 0.91,
        },
    ]
}

pub fn find_solid(id: &str) -> SolidMaterial {
    let canonical = match id {
        "copper_c1100" | "cu" => "copper",
        "fr4_pcb" | "fr4" => "pcb_fr4",
        "silicon" => "silicon_die",
        "aluminum" | "al" => "al_6061",
        other => other,
    };
    builtin_solids()
        .into_iter()
        .find(|s| s.id == canonical)
        .unwrap_or_else(|| builtin_solids().remove(0))
}

/// Beginner 1-click thermal component preset (no thermal engineering jargon needed).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThermalComponentPreset {
    pub id: &'static str,
    pub name_ko: &'static str,
    pub name_en: &'static str,
    pub watts: f32,
    pub material_id: &'static str,
    pub max_safe_temp_c: f32,
}

pub fn builtin_thermal_presets() -> Vec<ThermalComponentPreset> {
    vec![
        ThermalComponentPreset {
            id: "cpu_65w",
            name_ko: "💻 CPU / 프로세서 칩셋 (65 W · 허용 85°C)",
            name_en: "💻 CPU / Processor Package (65 W · Limit 85°C)",
            watts: 65.0,
            material_id: "silicon_die",
            max_safe_temp_c: 85.0,
        },
        ThermalComponentPreset {
            id: "gpu_180w",
            name_ko: "🎮 고성능 GPU / AI 가속기 (180 W · 허용 88°C)",
            name_en: "🎮 High-Power GPU / Accelerator (180 W · Limit 88°C)",
            watts: 180.0,
            material_id: "silicon_die",
            max_safe_temp_c: 88.0,
        },
        ThermalComponentPreset {
            id: "battery_30w",
            name_ko: "🔋 배터리 모듈 / 셀 팩 (30 W · 허용 55°C)",
            name_en: "🔋 EV / ESS Battery Module (30 W · Limit 55°C)",
            watts: 30.0,
            material_id: "al_6061",
            max_safe_temp_c: 55.0,
        },
        ThermalComponentPreset {
            id: "psu_22w",
            name_ko: "⚡ 전원공급기 / 인버터 소자 (22 W · 허용 80°C)",
            name_en: "⚡ Power Supply / MOSFET Module (22 W · Limit 80°C)",
            watts: 22.0,
            material_id: "al_6061",
            max_safe_temp_c: 80.0,
        },
        ThermalComponentPreset {
            id: "occupant_100w",
            name_ko: "👤 실내 재실자 인체 발열 (100 W · 쾌적 36°C)",
            name_en: "👤 Indoor Human Occupant (100 W · 36°C)",
            watts: 100.0,
            material_id: "concrete",
            max_safe_temp_c: 42.0,
        },
    ]
}

/// Commercial axial fan / blower datasheet preset with realistic multi-point P-Q stall saddle curve.
/// Curve points are `[q_m3_s, dp_pa]` sorted from shut-off (`Q = 0`) to free-delivery (`ΔP = 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FanDatasheetPreset {
    pub id: &'static str,
    pub name_ko: &'static str,
    pub name_en: &'static str,
    pub diameter_mm: f32,
    pub rpm: f32,
    pub max_pressure_pa: f32,
    pub max_flow_m3s: f32,
    pub pq_curve: Vec<[f32; 2]>,
}

pub fn builtin_fan_datasheets() -> Vec<FanDatasheetPreset> {
    vec![
        FanDatasheetPreset {
            id: "server_40mm_1u",
            name_ko: "40mm 1U 서버 고풍압 팬 (12,000 RPM · 240 Pa)",
            name_en: "40mm 1U Server Counter-Rotating Fan (12,000 RPM · 240 Pa)",
            diameter_mm: 40.0,
            rpm: 12000.0,
            max_pressure_pa: 240.0,
            max_flow_m3s: 0.011,
            pq_curve: vec![
                [0.0, 240.0],
                [0.0025, 195.0],
                [0.0045, 162.0], // axial stall dip
                [0.0065, 148.0],
                [0.0090, 82.0],
                [0.0110, 0.0],
            ],
        },
        FanDatasheetPreset {
            id: "chassis_80mm",
            name_ko: "80mm 산업용 장비 쿨링팬 (3,800 RPM · 68 Pa)",
            name_en: "80mm Industrial Chassis Fan (3,800 RPM · 68 Pa)",
            diameter_mm: 80.0,
            rpm: 3800.0,
            max_pressure_pa: 68.0,
            max_flow_m3s: 0.022,
            pq_curve: vec![
                [0.0, 68.0],
                [0.005, 54.0],
                [0.010, 41.0],
                [0.016, 26.0],
                [0.022, 0.0],
            ],
        },
        FanDatasheetPreset {
            id: "axial_120mm_high",
            name_ko: "120mm 고효율 라디에이터 팬 (2,400 RPM · 42 Pa · 125 CMH)",
            name_en: "120mm Radiator High-Static Fan (2,400 RPM · 42 Pa · 74 CFM)",
            diameter_mm: 120.0,
            rpm: 2400.0,
            max_pressure_pa: 42.0,
            max_flow_m3s: 0.035,
            pq_curve: vec![
                [0.0, 42.0],
                [0.008, 33.0],
                [0.015, 25.0],
                [0.024, 17.0],
                [0.035, 0.0],
            ],
        },
        FanDatasheetPreset {
            id: "hvac_250mm_duct",
            name_ko: "250mm 공조 덕트 인라인 블로워 (2,850 RPM · 320 Pa · 950 CMH)",
            name_en: "250mm HVAC Inline Duct Blower (2,850 RPM · 320 Pa · 560 CFM)",
            diameter_mm: 250.0,
            rpm: 2850.0,
            max_pressure_pa: 320.0,
            max_flow_m3s: 0.264,
            pq_curve: vec![
                [0.0, 320.0],
                [0.060, 285.0],
                [0.130, 230.0],
                [0.200, 135.0],
                [0.264, 0.0],
            ],
        },
    ]
}

/// Piecewise-linear interpolation on a multi-point fan P-Q curve `[(q_m3s, dp_pa)]`.
/// Falls back to standard quadratic curve `dp_max * (1 - (q/q_max)^2)` when `curve` has `< 2` points.
pub fn eval_fan_pq_pressure(
    curve: &[[f32; 2]],
    q_m3s: f32,
    max_pressure_pa: f32,
    max_flow_m3s: f32,
) -> f32 {
    if curve.len() < 2 {
        let r = q_m3s / max_flow_m3s.max(1e-5);
        return max_pressure_pa * (1.0 - r * r.abs()).clamp(-0.5, 1.0);
    }
    if q_m3s <= curve[0][0] {
        return curve[0][1];
    }
    for w in curve.windows(2) {
        let [q0, p0] = w[0];
        let [q1, p1] = w[1];
        if q_m3s <= q1 {
            let span = (q1 - q0).max(1e-7);
            let t = ((q_m3s - q0) / span).clamp(0.0, 1.0);
            return p0 + (p1 - p0) * t;
        }
    }
    let last = curve[curve.len() - 1];
    if q_m3s > last[0] {
        let over = (q_m3s - last[0]) / max_flow_m3s.max(last[0]).max(1e-5);
        (last[1] - max_pressure_pa * over).max(-0.5 * max_pressure_pa)
    } else {
        last[1]
    }
}

