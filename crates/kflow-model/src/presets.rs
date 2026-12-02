//! Built-in 1-click ready-to-run CFD & Thermal presets for beginners and benchmarks.

use serde::{Deserialize, Serialize};

use crate::project::{
    DomainBoundaries, DomainConfig, FaceBoundary, GridPreset, PartRole, PartShape, PartThermalMode,
    Project, ScenarioCategory, SolverBackendPref, TurbulenceModel,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PresetInfo {
    pub id: &'static str,
    pub title_ko: &'static str,
    pub title_en: &'static str,
    pub subtitle_ko: &'static str,
    pub subtitle_en: &'static str,
    pub category: ScenarioCategory,
}

pub fn list_presets() -> Vec<PresetInfo> {
    vec![
        PresetInfo {
            id: "cpu_heatsink",
            title_ko: "CPU 알루미늄 방열판 강제 공랭 (65 W)",
            title_en: "CPU Fin Heatsink Forced Air Cooling (65 W)",
            subtitle_ko: "발열 칩(65 W) + 구리 히트스프레더 + 7핀 알루미늄 히트싱크 복합 열전달(CHT)",
            subtitle_en: "65 W silicon die + copper spreader + 7-fin Al6061 heatsink CHT",
            category: ScenarioCategory::ElectronicsCooling,
        },
        PresetInfo {
            id: "pcb_enclosure",
            title_ko: "통풍형 전자기기 함체 자연대류 방열",
            title_en: "Ventilated PCB Enclosure Natural Convection",
            subtitle_ko: "팬 없이 부력(Boussinesq)만으로 냉각되는 다중 칩(26 W) 산업용 제어기 외함",
            subtitle_en: "Buoyancy-driven natural chimney cooling of a 26 W multi-IC enclosure",
            category: ScenarioCategory::ElectronicsCooling,
        },
        PresetInfo {
            id: "room_hvac",
            title_ko: "실내 에어컨 급기 · 환기 열쾌적성 해석",
            title_en: "Indoor Office HVAC & Ventilation Comfort",
            subtitle_ko: "천장형 급기(18 °C) · 창문 태양열 · 재실자/PC 발열 · 공기 연령(ACH) 분석",
            subtitle_en: "18 °C ceiling supply diffuser, warm window, occupant/PC heat & air age",
            category: ScenarioCategory::IndoorHvac,
        },
        PresetInfo {
            id: "liquid_coldplate",
            title_ko: "전력반도체 수랭 콜드플레이트 마이크로채널",
            title_en: "IGBT/GPU Liquid Coldplate Channel (240 W)",
            subtitle_ko: "240 W 고발열 모듈을 냉각수(25 °C) 내부 유로와 구리 핀으로 냉각",
            subtitle_en: "240 W power module cooled by water micro-channels in a copper block",
            category: ScenarioCategory::InternalPipe,
        },
        PresetInfo {
            id: "wind_tunnel",
            title_ko: "3D 외부 풍동 실험 (공력 항력·양력 + 배터리 방열)",
            title_en: "3D Aerodynamic Wind Tunnel (Drag/Lift & Cooling)",
            subtitle_ko: "유선형 차체/기체 주위 유선, 압력계수 Cp, 후류 와류(Q-기준) 및 하부 방열",
            subtitle_en: "External flow around streamlined body: Cd, Cl, wake vortices & underbody cooling",
            category: ScenarioCategory::ExternalWindTunnel,
        },
        PresetInfo {
            id: "axial_fan_server",
            title_ko: "1U 서버 회전 축류팬 (P-Q + 스월) · 복사 방열",
            title_en: "1U Server Axial Fan (P-Q + Swirl) & Radiation",
            subtitle_ko: "4200 RPM 축류팬(P-Q 곡선·선회류) + 흑색 아노다이징 방열판 복사(ε=0.85) + 95 W CPU",
            subtitle_en: "4200 RPM P-Q axial fan with helical swirl + black anodized heatsink radiation + 95 W CPU",
            category: ScenarioCategory::ElectronicsCooling,
        },
        PresetInfo {
            id: "dam_break_tank",
            title_ko: "3D 댐 붕괴 · 수조 자유표면 수류 (VOF 다상)",
            title_en: "3D Dam-Break & Tank Free-Surface Sloshing (VOF)",
            subtitle_ko: "물–공기 2상 자유표면(VOF α) 중력 붕괴, 장애물 충격파 및 표면장력(CSF) 시뮬레이션",
            subtitle_en: "Water-air VOF free-surface gravity collapse, obstacle splash & CSF surface tension",
            category: ScenarioCategory::MultiphaseFreeSurface,
        },
        PresetInfo {
            id: "rayleigh_benard",
            title_ko: "Rayleigh-Bénard 자연대류 플룸 벤치마크",
            title_en: "Rayleigh-Bénard Thermal Plume Benchmark",
            subtitle_ko: "하부 고온판(60 °C) · 상부 저온판(20 °C) 대류 셀 형성 및 Nusselt 수 검증",
            subtitle_en: "Classical heated-floor / cooled-ceiling thermal convection benchmark",
            category: ScenarioCategory::ElectronicsCooling,
        },
    ]
}

pub fn preset_by_id(id: &str) -> Project {
    match id {
        "pcb_enclosure" => build_pcb_enclosure(),
        "room_hvac" => build_room_hvac(),
        "liquid_coldplate" => build_liquid_coldplate(),
        "wind_tunnel" => build_wind_tunnel(),
        "axial_fan_server" => build_axial_fan_server(),
        "dam_break_tank" => build_dam_break_tank(),
        "rayleigh_benard" => build_rayleigh_benard(),
        _ => build_cpu_heatsink(),
    }
}

fn build_cpu_heatsink() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "CPU 알루미늄 방열판 강제 공랭 (65 W)".into(),
        description: "65 W 발열 실리콘 다이 위 구리 히트스프레더와 7핀 알루미늄 방열판의 복합 열전달(CHT) 및 압력강하 해석".into(),
        preset_id: Some("cpu_heatsink".into()),
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [-0.04, -0.045, 0.0],
            max: [0.10, 0.045, 0.055],
            grid_preset: GridPreset::Standard,
            custom_cells: [64, 42, 28],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 25.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.14,
            turbulent_prandtl: 0.85,
            radiation_enabled: true,
            radiation_ambient_c: 25.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [2.8, 0.0, 0.0],
                    temperature_c: 25.0,
                },
                max_x: FaceBoundary::PressureOutlet {
                    gauge_pa: 0.0,
                    backflow_temp_c: 25.0,
                },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // FR-4 PCB board at the bottom
    proj.add_part(
        "FR-4 메인보드 기판",
        PartShape::Box {
            min: [-0.025, -0.040, 0.0],
            max: [0.085, 0.040, 0.003],
        },
        PartRole::Solid {
            material_id: "fr4_pcb".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // 65 W CPU Silicon Die
    proj.add_part(
        "CPU 실리콘 다이 (65 W)",
        PartShape::Box {
            min: [0.012, -0.012, 0.003],
            max: [0.042, 0.012, 0.0065],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 65.0 },
        },
    );

    // Copper IHC / Heat Spreader
    proj.add_part(
        "구리 히트스프레더 (IHS)",
        PartShape::Box {
            min: [0.005, -0.020, 0.0065],
            max: [0.050, 0.020, 0.010],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // Aluminum Heatsink Base
    proj.add_part(
        "알루미늄 히트싱크 베이스",
        PartShape::Box {
            min: [-0.005, -0.032, 0.010],
            max: [0.062, 0.032, 0.014],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // 7 Extruded Aluminum Fins aligned with X airflow
    let fin_count = 7;
    let y_span = 0.058f32;
    let fin_thick = 0.0032f32;
    for i in 0..fin_count {
        let yc = -y_span * 0.5 + (i as f32) * (y_span / (fin_count - 1) as f32);
        proj.add_part(
            format!("방열핀 #{}", i + 1),
            PartShape::Box {
                min: [-0.005, yc - fin_thick * 0.5, 0.014],
                max: [0.062, yc + fin_thick * 0.5, 0.042],
            },
            PartRole::Solid {
                material_id: "al_6061".into(),
                thermal: PartThermalMode::Conduction,
            },
        );
    }

    // Realistic thermal grease TIM (0.25 K·cm²/W) between CPU die / IHS and aluminum heatsink
    if let Some(die) = proj.parts.iter_mut().find(|p| p.name.contains("CPU")) {
        die.contact_resistance_k_cm2_w = 0.25;
    }
    proj.add_probe("TC-1: CPU 다이 중심", [0.028, 0.0, 0.0055]);
    proj.add_probe("TC-2: 방열판 출구 공기", [0.075, 0.0, 0.026]);

    proj
}

fn build_pcb_enclosure() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "통풍형 전자기기 함체 자연대류 방열".into(),
        description: "하단 흡기·상단 배기 슬롯을 가진 수직 장착 산업용 제어기(SoC 15 W + 전원부 8 W + 메모리 3 W)의 무소음 자연대류 해석".into(),
        preset_id: Some("pcb_enclosure".into()),
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.12, 0.06, 0.16],
            grid_preset: GridPreset::Standard,
            custom_cells: [48, 28, 64],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 24.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.13,
            turbulent_prandtl: 0.85,
            radiation_enabled: true,
            radiation_ambient_c: 24.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                max_x: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                min_z: FaceBoundary::NaturalVent { ambient_temp_c: 24.0 },
                max_z: FaceBoundary::NaturalVent { ambient_temp_c: 24.0 },
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // Vertical PCB
    proj.add_part(
        "수직 제어 보드 (FR-4)",
        PartShape::Box {
            min: [0.015, 0.008, 0.018],
            max: [0.105, 0.013, 0.142],
        },
        PartRole::Solid {
            material_id: "fr4_pcb".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // Main SoC (15 W) + small Al heatsink
    proj.add_part(
        "메인 SoC 프로세서 (15 W)",
        PartShape::Box {
            min: [0.042, 0.013, 0.055],
            max: [0.072, 0.019, 0.085],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 15.0 },
        },
    );
    proj.add_part(
        "SoC 소형 방열판",
        PartShape::Box {
            min: [0.038, 0.019, 0.050],
            max: [0.076, 0.032, 0.090],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // Power VRM (8 W)
    proj.add_part(
        "전원부 DC-DC 모듈 (8 W)",
        PartShape::Box {
            min: [0.024, 0.013, 0.102],
            max: [0.052, 0.022, 0.124],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 8.0 },
        },
    );

    // DDR Memory (3 W)
    proj.add_part(
        "메모리 칩 (3 W)",
        PartShape::Box {
            min: [0.078, 0.013, 0.058],
            max: [0.096, 0.018, 0.088],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 3.0 },
        },
    );

    // Internal flow guide baffle
    proj.add_part(
        "내부 가이드 배플",
        PartShape::Box {
            min: [0.015, 0.038, 0.025],
            max: [0.055, 0.044, 0.042],
        },
        PartRole::Solid {
            material_id: "abs_plastic".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    proj
}

fn build_room_hvac() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "실내 사무실 에어컨 · 환기 열쾌적성".into(),
        description: "4.0 m × 3.0 m × 2.6 m 사무 공간의 천장 냉방 급기(18 °C), 서측 채광창 열부하, 재실자 및 워크스테이션 발열, 환기 효율(ACH·공기 연령) 해석".into(),
        preset_id: Some("room_hvac".into()),
        category: ScenarioCategory::IndoorHvac,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [4.0, 3.0, 2.6],
            grid_preset: GridPreset::Standard,
            custom_cells: [64, 48, 42],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 26.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.16,
            turbulent_prandtl: 0.85,
            radiation_enabled: true,
            radiation_ambient_c: 24.0,
            species_enabled: true,
            species_ambient_ppm: 420.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipAdiabatic,
                max_x: FaceBoundary::NoSlipAdiabatic,
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // Ceiling HVAC Supply Diffuser (18 °C cool jet angled downward)
    proj.add_part(
        "천장 에어컨 급기 디퓨저 (18 °C)",
        PartShape::Box {
            min: [0.9, 1.1, 2.45],
            max: [1.6, 1.9, 2.58],
        },
        PartRole::SupplyFan {
            velocity: [0.45, 0.0, -1.35],
            supply_temp_c: 18.0,
        },
    );

    // Wall Return / Exhaust Grille near upper east wall
    proj.add_part(
        "환기 배기 그릴 (리턴)",
        PartShape::Box {
            min: [3.82, 1.0, 2.05],
            max: [3.98, 2.0, 2.45],
        },
        PartRole::ExhaustVent { gauge_pa: 0.0 },
    );

    // Solar-heated West Window (36 °C)
    proj.add_part(
        "일사 채광 유리창 (36 °C)",
        PartShape::Box {
            min: [0.02, 0.6, 0.85],
            max: [0.10, 2.4, 2.15],
        },
        PartRole::Solid {
            material_id: "concrete_wall".into(),
            thermal: PartThermalMode::FixedTemperature {
                temperature_c: 36.0,
            },
        },
    );

    // Office Desk
    proj.add_part(
        "업무용 책상",
        PartShape::Box {
            min: [1.6, 0.8, 0.70],
            max: [2.7, 2.2, 0.78],
        },
        PartRole::Solid {
            material_id: "concrete_wall".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // Workstation PC Tower under desk (220 W)
    proj.add_part(
        "워크스테이션 PC 본체 (220 W)",
        PartShape::Box {
            min: [2.25, 0.90, 0.05],
            max: [2.65, 1.20, 0.52],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::HeatPower { watts: 220.0 },
        },
    );

    // Occupant seated at desk (110 W metabolic sensible heat)
    proj.add_part(
        "재실자 인체 발열 (110 W)",
        PartShape::Cylinder {
            center_a: [1.35, 1.50, 0.15],
            center_b: [1.35, 1.50, 1.32],
            radius: 0.22,
        },
        PartRole::Solid {
            material_id: "human_thermal".into(),
            thermal: PartThermalMode::HeatPower { watts: 110.0 },
        },
    );

    // Occupant CO2 breathing zone (~18 L/h CO2 = 5.0 ppm*m3/s equivalent source)
    proj.add_part(
        "재실자 호흡 CO₂ 발생 구역",
        PartShape::Sphere {
            center: [1.52, 1.50, 1.24],
            radius: 0.18,
        },
        PartRole::SpeciesSource {
            emission_rate_ppm_m3s: 6.0,
        },
    );

    proj.add_probe("센서-1: 재실자 호흡 구역", [1.55, 1.50, 1.24]);
    proj.add_probe("센서-2: 실내 중앙 (1.5m)", [2.00, 1.50, 1.50]);

    proj
}

fn build_liquid_coldplate() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "전력반도체 수랭 콜드플레이트 (240 W)".into(),
        description: "240 W IGBT/GPU 전력 모듈 하부 구리 수랭 핀 채널에 25 °C 냉각수를 흘려 열저항과 압력강하를 해석".into(),
        preset_id: Some("liquid_coldplate".into()),
        category: ScenarioCategory::InternalPipe,
        domain: DomainConfig {
            min: [0.0, -0.030, 0.0],
            max: [0.090, 0.030, 0.024],
            grid_preset: GridPreset::Standard,
            custom_cells: [68, 46, 24],
            fluid_id: "water_25c".into(),
            ambient_temp_c: 25.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.12,
            turbulent_prandtl: 0.85,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [0.65, 0.0, 0.0],
                    temperature_c: 25.0,
                },
                max_x: FaceBoundary::PressureOutlet {
                    gauge_pa: 0.0,
                    backflow_temp_c: 25.0,
                },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // Top Copper Coldplate Lid
    proj.add_part(
        "구리 콜드플레이트 상판",
        PartShape::Box {
            min: [0.008, -0.028, 0.015],
            max: [0.082, 0.028, 0.019],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    // 240 W Power Semiconductor Die mounted on top of copper lid
    proj.add_part(
        "IGBT/GPU 전력 모듈 (240 W)",
        PartShape::Box {
            min: [0.024, -0.018, 0.019],
            max: [0.066, 0.018, 0.0235],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 240.0 },
        },
    );

    // Internal Copper Pin-Fins inside coolant channel
    for ix in 0..5 {
        for iy in 0..4 {
            let stagger = if ix % 2 == 1 { 0.0055 } else { 0.0 };
            let x = 0.022 + ix as f32 * 0.011;
            let y = -0.017 + iy as f32 * 0.010 + stagger;
            if y.abs() < 0.023 {
                proj.add_part(
                    format!("냉각수로 구리 핀 #{}-{}", ix + 1, iy + 1),
                    PartShape::Cylinder {
                        center_a: [x, y, 0.001],
                        center_b: [x, y, 0.015],
                        radius: 0.0024,
                    },
                    PartRole::Solid {
                        material_id: "copper_c11000".into(),
                        thermal: PartThermalMode::Conduction,
                    },
                );
            }
        }
    }

    proj
}

fn build_wind_tunnel() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "3D 외부 풍동 실험 (공력 항력·양력 + 하부 배터리 방열)".into(),
        description: "15 m/s 풍동 내 유선형 테스트 바디(Ahmed/EV 프로파일) 주위 압력 분포, 항력 계수 Cd, 후류 와류 및 하부 배터리팩 냉각 해석".into(),
        preset_id: Some("wind_tunnel".into()),
        category: ScenarioCategory::ExternalWindTunnel,
        domain: DomainConfig {
            min: [-0.8, -0.7, 0.0],
            max: [2.4, 0.7, 0.9],
            grid_preset: GridPreset::Standard,
            custom_cells: [76, 36, 28],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.15,
            turbulent_prandtl: 0.85,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [15.0, 0.0, 0.0],
                    temperature_c: 20.0,
                },
                max_x: FaceBoundary::PressureOutlet {
                    gauge_pa: 0.0,
                    backflow_temp_c: 20.0,
                },
                min_y: FaceBoundary::FreeSlipSymmetry,
                max_y: FaceBoundary::FreeSlipSymmetry,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::FreeSlipSymmetry,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // Streamlined Ahmed/EV Body lower chassis
    proj.add_part(
        "차체 하부 바디",
        PartShape::Box {
            min: [-0.05, -0.24, 0.09],
            max: [0.95, 0.24, 0.28],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    // Rounded nose cylinder
    proj.add_part(
        "전면 에어로 노즈",
        PartShape::Cylinder {
            center_a: [-0.05, -0.24, 0.185],
            center_b: [-0.05, 0.24, 0.185],
            radius: 0.095,
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    // Greenhouse cabin
    proj.add_part(
        "상부 캐빈 루프",
        PartShape::Box {
            min: [0.16, -0.20, 0.28],
            max: [0.74, 0.20, 0.43],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    // Underbody EV Battery Pack (850 W heat dissipation into underbody airflow)
    proj.add_part(
        "하부 EV 배터리팩 방열판 (850 W)",
        PartShape::Box {
            min: [0.12, -0.20, 0.065],
            max: [0.78, 0.20, 0.09],
        },
        PartRole::Solid {
            material_id: "al_6061".into(),
            thermal: PartThermalMode::HeatPower { watts: 850.0 },
        },
    );

    proj
}

fn build_axial_fan_server() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "1U 서버 회전 축류팬 (P-Q + 스월) · 복사 방열".into(),
        description: "4200 RPM 축류팬의 P-Q 성능 곡선·선회류(Swirl)와 흑색 아노다이징 방열판(ε=0.85) 복사 열전달을 결합한 95 W 1U 서버 냉각 해석".into(),
        preset_id: Some("axial_fan_server".into()),
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, -0.055, 0.0],
            max: [0.18, 0.055, 0.048],
            grid_preset: GridPreset::Standard,
            custom_cells: [72, 44, 22],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 26.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.14,
            turbulent_prandtl: 0.85,
            radiation_enabled: true,
            radiation_ambient_c: 26.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NaturalVent { ambient_temp_c: 26.0 },
                max_x: FaceBoundary::PressureOutlet {
                    gauge_pa: 0.0,
                    backflow_temp_c: 26.0,
                },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // 40 mm 1U Server Axial Fan (4200 RPM, 95 Pa shut-off, 0.012 m3/s ~ 25 CFM free delivery)
    proj.add_part(
        "40mm 서버 축류팬 (4200 RPM · P-Q)",
        PartShape::Cylinder {
            center_a: [0.016, 0.0, 0.024],
            center_b: [0.032, 0.0, 0.024],
            radius: 0.019,
        },
        PartRole::AxialFan {
            axis: [1.0, 0.0, 0.0],
            max_pressure_pa: 95.0,
            max_flow_m3s: 0.012,
            rpm: 4200.0,
            supply_temp_c: Some(26.0),
        },
    );

    // 1U Fan Wall Shroud Baffles (prevent pressure short-circuiting around fan frame)
    proj.add_part(
        "팬 격벽 좌측 슈라우드",
        PartShape::Box {
            min: [0.018, -0.055, 0.0],
            max: [0.030, -0.020, 0.048],
        },
        PartRole::Solid {
            material_id: "abs_plastic".into(),
            thermal: PartThermalMode::Adiabatic,
        },
    );
    proj.add_part(
        "팬 격벽 우측 슈라우드",
        PartShape::Box {
            min: [0.018, 0.020, 0.0],
            max: [0.030, 0.055, 0.048],
        },
        PartRole::Solid {
            material_id: "abs_plastic".into(),
            thermal: PartThermalMode::Adiabatic,
        },
    );

    // Inlet Dust Filter Mesh (Porous Resistance)
    proj.add_part(
        "전면 먼지 필터 (다공성 저항)",
        PartShape::Box {
            min: [0.005, -0.048, 0.004],
            max: [0.011, 0.048, 0.044],
        },
        PartRole::PorousFilter { loss_coeff: 18.0 },
    );

    // 95 W Server Processor Die
    proj.add_part(
        "서버 CPU 다이 (95 W)",
        PartShape::Box {
            min: [0.078, -0.016, 0.003],
            max: [0.118, 0.016, 0.007],
        },
        PartRole::Solid {
            material_id: "silicon_die".into(),
            thermal: PartThermalMode::HeatPower { watts: 95.0 },
        },
    );

    // Black Anodized Aluminum Base & 7 High-Emissivity Radiation Fins (ε = 0.85)
    proj.add_part(
        "흑색 아노다이징 베이스 (ε=0.85)",
        PartShape::Box {
            min: [0.062, -0.036, 0.007],
            max: [0.138, 0.036, 0.011],
        },
        PartRole::Solid {
            material_id: "al_6061_anodized".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    for i in 0..7 {
        let yc = -0.032 + (i as f32) * (0.064 / 6.0);
        proj.add_part(
            format!("흑색 아노다이징 방열핀 #{}", i + 1),
            PartShape::Box {
                min: [0.062, yc - 0.0018, 0.011],
                max: [0.138, yc + 0.0018, 0.038],
            },
            PartRole::Solid {
                material_id: "al_6061_anodized".into(),
                thermal: PartThermalMode::Conduction,
            },
        );
    }

    if let Some(die) = proj.parts.iter_mut().find(|p| p.name.contains("CPU")) {
        die.contact_resistance_k_cm2_w = 0.25;
    }
    proj.add_probe("TC-1: 서버 CPU 다이", [0.098, 0.0, 0.005]);
    proj.add_probe("V-2: 축류팬 토출구", [0.045, 0.0, 0.024]);

    proj
}

fn build_dam_break_tank() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "3D 댐 붕괴 · 수조 자유표면 수류 (VOF 다상)".into(),
        description: "좌측 물기둥(α=1.0)이 중력으로 붕괴하며 우측 수조 내 장애물 기둥과 충돌하는 3D 자유표면(VOF + CSF 표면장력) 시뮬레이션".into(),
        preset_id: Some("dam_break_tank".into()),
        category: ScenarioCategory::MultiphaseFreeSurface,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.60, 0.24, 0.36],
            grid_preset: GridPreset::Standard,
            custom_cells: [60, 24, 36],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::SmagorinskyLes,
            smagorinsky_cs: 0.14,
            turbulent_prandtl: 0.85,
            multiphase_vof: true,
            vof_liquid_density: 997.0,
            vof_surface_tension: 0.0728,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipAdiabatic,
                max_x: FaceBoundary::NoSlipAdiabatic,
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NaturalVent { ambient_temp_c: 20.0 },
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    // Initial Water Column on the West Side (`x in [0.02, 0.22], z in [0.01, 0.25]`)
    proj.add_part(
        "초기 물기둥 (VOF 액체 수조)",
        PartShape::Box {
            min: [0.015, 0.015, 0.015],
            max: [0.22, 0.225, 0.26],
        },
        PartRole::LiquidRegion {
            initial_temp_c: 18.0,
        },
    );

    // Submerged Concrete Pier / Baffle Obstacle inside the tank
    proj.add_part(
        "수조 중앙 교각 장애물",
        PartShape::Box {
            min: [0.35, 0.075, 0.0],
            max: [0.41, 0.165, 0.14],
        },
        PartRole::Solid {
            material_id: "concrete_wall".into(),
            thermal: PartThermalMode::Adiabatic,
        },
    );

    proj
}

fn build_rayleigh_benard() -> Project {
    let mut proj = Project {
        format_version: 1,
        name: "Rayleigh-Bénard 자연대류 플룸 벤치마크".into(),
        description: "밀폐 캐비티 내부 하단 가열체(60 °C)에서 피어오르는 열 플룸(Thermal Plume)과 순환 와류를 검증하는 표준 벤치마크".into(),
        preset_id: Some("rayleigh_benard".into()),
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.10, 0.10, 0.10],
            grid_preset: GridPreset::Standard,
            custom_cells: [48, 48, 48],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, -9.81],
            buoyancy_enabled: true,
            turbulence: TurbulenceModel::Laminar,
            smagorinsky_cs: 0.12,
            turbulent_prandtl: 0.85,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipAdiabatic,
                max_x: FaceBoundary::NoSlipAdiabatic,
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipIsothermal {
                    temperature_c: 20.0,
                },
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    proj.add_part(
        "하부 중심 고온 열원 (60 °C)",
        PartShape::Box {
            min: [0.032, 0.032, 0.0],
            max: [0.068, 0.068, 0.012],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::FixedTemperature {
                temperature_c: 60.0,
            },
        },
    );

    proj
}
