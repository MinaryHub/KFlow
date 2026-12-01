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
        },
        parts: Vec::new(),
        next_part_id: 1,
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
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                max_x: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipIsothermal { temperature_c: 24.0 },
                min_z: FaceBoundary::NaturalVent { ambient_temp_c: 24.0 },
                max_z: FaceBoundary::NaturalVent { ambient_temp_c: 24.0 },
            },
        },
        parts: Vec::new(),
        next_part_id: 1,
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
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipAdiabatic,
                max_x: FaceBoundary::NoSlipAdiabatic,
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
        },
        parts: Vec::new(),
        next_part_id: 1,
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
        },
        parts: Vec::new(),
        next_part_id: 1,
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
        },
        parts: Vec::new(),
        next_part_id: 1,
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
        },
        parts: Vec::new(),
        next_part_id: 1,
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
