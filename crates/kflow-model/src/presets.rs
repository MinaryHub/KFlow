//! Built-in 1-click ready-to-run pure 3D Fluid Dynamics (CFD) presets.

use serde::{Deserialize, Serialize};

use crate::project::{
    DomainBoundaries, DomainConfig, FaceBoundary, GridPreset, PartRole, PartShape, Project,
    ScenarioCategory, SolverBackendPref, TurbulenceModel, PROJECT_FORMAT,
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
            id: "wind_tunnel",
            title_ko: "3D 외부 풍동 실험 (공력 항력·후류 와류)",
            title_en: "3D Aerodynamic Wind Tunnel (Drag & Wake)",
            subtitle_ko: "15 m/s 풍동 내 유선형 차체(Ahmed/EV 프로파일) 주위 압력 분포, 후류 와류 및 유속장 해석",
            subtitle_en: "15 m/s wind tunnel around streamlined body: pressure distribution, drag & wake vortices",
            category: ScenarioCategory::ExternalWindTunnel,
        },
        PresetInfo {
            id: "axial_fan_duct",
            title_ko: "덕트 회전 축류팬 유동 (P-Q + 선회 스월)",
            title_en: "Ducted Rotating Axial Fan (P-Q + Swirl)",
            subtitle_ko: "4200 RPM 축류팬(P-Q 곡선·선회류) + 전면 다공성 먼지 필터 + 내부 가이드 베인 유량·차압 해석",
            subtitle_en: "4200 RPM P-Q axial fan with helical swirl, porous intake filter & internal flow vanes",
            category: ScenarioCategory::FanTurbomachinery,
        },
        PresetInfo {
            id: "dam_break_tank",
            title_ko: "3D 댐 붕괴 · 수조 자유표면 수류 (VOF 다상)",
            title_en: "3D Dam-Break & Tank Free-Surface (VOF)",
            subtitle_ko: "물–공기 2상 자유표면(VOF α) 중력 붕괴, 교각 장애물 충돌파 및 표면장력(CSF) 시뮬레이션",
            subtitle_en: "Water-air VOF free-surface gravity collapse, pier obstacle splash & CSF surface tension",
            category: ScenarioCategory::MultiphaseFreeSurface,
        },
        PresetInfo {
            id: "room_ventilation",
            title_ko: "실내 환기 · CO₂ 희석 / 공기연령 해석",
            title_en: "Indoor Ventilation · CO₂ & Air Age",
            subtitle_ko: "천장 급기 디퓨저 · 리턴 배기 그릴 · 재실자 호흡 CO₂ 확산 및 실내 환기 효율(공기연령) 분석",
            subtitle_en: "Ceiling supply diffuser, return grille, occupant CO₂ dispersion & local air age",
            category: ScenarioCategory::IndoorVentilation,
        },
        PresetInfo {
            id: "pipe_manifold",
            title_ko: "내부 유로 · 다공성 필터 & 핀배플 차압 해석",
            title_en: "Internal Channel · Porous Filter & Pin-Baffles",
            subtitle_ko: "냉각수/유체 내부 유로 내 지그재그 실린더 배플 및 다공성 필터에 의한 압력강하(ΔP)와 유동 분배",
            subtitle_en: "Internal liquid channel with staggered pin-baffles & porous screen for ΔP and flow uniformity",
            category: ScenarioCategory::InternalDuct,
        },
        PresetInfo {
            id: "urban_wind",
            title_ko: "도심 빌딩군 풍환경 · 보행자 돌풍 해석",
            title_en: "Urban Building Cluster Wind & Gust Flow",
            subtitle_ko: "고층 빌딩군 사이 벤츄리 가속 돌풍, 건물 후면 재순환 와류 및 압력 분포 분석",
            subtitle_en: "Pedestrian-level Venturi gust acceleration and recirculation wakes around city buildings",
            category: ScenarioCategory::ExternalWindTunnel,
        },
    ]
}

/// The built-in example `id`, or the wind tunnel when there is none of that name.
pub fn preset_by_id(id: &str) -> Project {
    find_preset(id).unwrap_or_else(build_wind_tunnel)
}

pub fn find_preset(id: &str) -> Option<Project> {
    Some(match id {
        "wind_tunnel" => build_wind_tunnel(),
        "axial_fan_duct" | "axial_fan_server" => build_axial_fan_duct(),
        "dam_break_tank" => build_dam_break_tank(),
        "room_ventilation" | "room_hvac" => build_room_ventilation(),
        "pipe_manifold" | "liquid_coldplate" => build_pipe_manifold(),
        "urban_wind" => build_urban_wind(),
        _ => return None,
    })
}

fn build_wind_tunnel() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "3D 외부 풍동 실험 (공력 항력·후류 와류)".into(),
        description: "15 m/s 풍동 내 유선형 테스트 바디(Ahmed/EV 프로파일) 주위 속도장, 정압 분포 및 후류 와류(Vorticity) 해석".into(),
        preset_id: Some("wind_tunnel".into()),
        category: ScenarioCategory::ExternalWindTunnel,
        domain: DomainConfig {
            min: [-0.8, -0.7, 0.0],
            max: [2.4, 0.7, 0.9],
            grid_preset: GridPreset::Standard,
            custom_cells: [76, 36, 28],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.15,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [15.0, 0.0, 0.0],
                },
                max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
                min_y: FaceBoundary::FreeSlipSymmetry,
                max_y: FaceBoundary::FreeSlipSymmetry,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::FreeSlipSymmetry,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    // Streamlined Ahmed/EV Body lower chassis
    proj.add_part(
        "차체 하부 바디",
        PartShape::Box {
            min: [-0.05, -0.24, 0.09],
            max: [0.95, 0.24, 0.28],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.68, 0.73, 0.80],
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
        PartRole::SolidObstacle {
            color_rgb: [0.74, 0.78, 0.84],
        },
    );
    // Greenhouse cabin
    proj.add_part(
        "상부 캐빈 루프",
        PartShape::Box {
            min: [0.16, -0.20, 0.28],
            max: [0.74, 0.20, 0.43],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.36, 0.44, 0.56],
        },
    );
    // Rear aerodynamic spoiler wing
    proj.add_part(
        "리어 스포일러",
        PartShape::Box {
            min: [0.86, -0.24, 0.34],
            max: [0.96, 0.24, 0.37],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.22, 0.27, 0.34],
        },
    );

    proj.add_probe("P-1: 전면 정체점", [-0.20, 0.0, 0.19]);
    proj.add_probe("P-2: 후류 와류 중심", [1.35, 0.0, 0.24]);

    proj
}

fn build_axial_fan_duct() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "덕트 회전 축류팬 유동 (P-Q + 선회 스월)".into(),
        description: "4200 RPM 축류팬의 P-Q 성능 곡선·선회류(Swirl), 전면 다공성 필터 저항 및 내부 유동 가이드 베인 통과 유량·차압 해석".into(),
        preset_id: Some("axial_fan_duct".into()),
        category: ScenarioCategory::FanTurbomachinery,
        domain: DomainConfig {
            min: [0.0, -0.055, 0.0],
            max: [0.18, 0.055, 0.048],
            grid_preset: GridPreset::Standard,
            custom_cells: [72, 44, 22],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.14,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::OpenVent,
                max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
                min_y: FaceBoundary::NoSlipWall,
                max_y: FaceBoundary::NoSlipWall,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::NoSlipWall,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    // 40 mm Duct Axial Fan (4200 RPM, 95 Pa shut-off, 0.012 m3/s ~ 25 CFM free delivery)
    proj.add_part(
        "40mm 회전 축류팬 (4200 RPM · P-Q)",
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
        },
    );

    // Fan Wall Shroud Baffles
    proj.add_part(
        "팬 격벽 좌측 슈라우드",
        PartShape::Box {
            min: [0.018, -0.055, 0.0],
            max: [0.030, -0.020, 0.048],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.30, 0.35, 0.42],
        },
    );
    proj.add_part(
        "팬 격벽 우측 슈라우드",
        PartShape::Box {
            min: [0.018, 0.020, 0.0],
            max: [0.030, 0.055, 0.048],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.30, 0.35, 0.42],
        },
    );

    // Inlet Dust Filter Mesh (Porous Resistance)
    proj.add_part(
        "전면 먼지 필터 (다공성 저항)",
        PartShape::Box {
            min: [0.005, -0.048, 0.004],
            max: [0.011, 0.048, 0.044],
        },
        PartRole::PorousFilter { loss_coeff: 280.0 },
    );

    // 5 Internal Straightening Flow Guide Vanes
    for i in 0..5 {
        let yc = -0.028 + (i as f32) * (0.056 / 4.0);
        proj.add_part(
            format!("정류 가이드 베인 #{}", i + 1),
            PartShape::Box {
                min: [0.068, yc - 0.0020, 0.004],
                max: [0.136, yc + 0.0020, 0.040],
            },
            PartRole::SolidObstacle {
                color_rgb: [0.66, 0.72, 0.80],
            },
        );
    }

    proj.add_probe("V-1: 축류팬 토출구", [0.045, 0.0, 0.024]);
    proj.add_probe("V-2: 베인 후단 출구", [0.155, 0.0, 0.024]);

    proj
}

fn build_dam_break_tank() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "3D 댐 붕괴 · 수조 자유표면 수류 (VOF 다상)".into(),
        description: "좌측 물기둥(α=1.0)이 중력으로 붕괴하며 우측 수조 내 교각 장애물과 충돌하는 3D 자유표면(VOF + CSF 표면장력) 시뮬레이션".into(),
        preset_id: Some("dam_break_tank".into()),
        category: ScenarioCategory::MultiphaseFreeSurface,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.60, 0.24, 0.36],
            grid_preset: GridPreset::Standard,
            custom_cells: [60, 24, 36],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.14,
            multiphase_vof: true,
            vof_liquid_density: 997.0,
            vof_surface_tension: 0.0728,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipWall,
                max_x: FaceBoundary::NoSlipWall,
                min_y: FaceBoundary::NoSlipWall,
                max_y: FaceBoundary::NoSlipWall,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::OpenVent,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    proj.add_part(
        "초기 물기둥 (VOF 액체 수조)",
        PartShape::Box {
            min: [0.015, 0.015, 0.015],
            max: [0.22, 0.225, 0.26],
        },
        PartRole::LiquidRegion,
    );

    proj.add_part(
        "수조 중앙 교각 장애물",
        PartShape::Box {
            min: [0.35, 0.075, 0.0],
            max: [0.41, 0.165, 0.14],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.68, 0.67, 0.64],
        },
    );

    proj.add_probe("S-1: 교각 전면 충격부", [0.33, 0.12, 0.06]);

    proj
}

fn build_room_ventilation() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "실내 환기 · CO₂ 희석 / 공기연령 해석".into(),
        description: "4.0 m × 3.0 m × 2.6 m 실내 공간의 천장 급기 디퓨저, 벽면 배기 그릴, 재실자 호흡 CO₂ 확산 및 공기연령(Air Age) 환기 효율 해석".into(),
        preset_id: Some("room_ventilation".into()),
        category: ScenarioCategory::IndoorVentilation,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [4.0, 3.0, 2.6],
            grid_preset: GridPreset::Standard,
            custom_cells: [64, 48, 42],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.16,
            species_enabled: true,
            species_ambient_ppm: 420.0,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipWall,
                max_x: FaceBoundary::NoSlipWall,
                min_y: FaceBoundary::NoSlipWall,
                max_y: FaceBoundary::NoSlipWall,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::NoSlipWall,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    // Ceiling Supply Diffuser
    proj.add_part(
        "천장 급기 디퓨저",
        PartShape::Box {
            min: [0.9, 1.1, 2.45],
            max: [1.6, 1.9, 2.58],
        },
        PartRole::SupplyFan {
            velocity: [0.45, 0.0, -1.35],
        },
    );

    // Wall Return / Exhaust Grille
    proj.add_part(
        "환기 배기 그릴 (리턴)",
        PartShape::Box {
            min: [3.82, 1.0, 2.05],
            max: [3.98, 2.0, 2.45],
        },
        PartRole::ExhaustVent { gauge_pa: 0.0 },
    );

    // Office Desk Obstacle
    proj.add_part(
        "업무용 책상",
        PartShape::Box {
            min: [1.6, 0.8, 0.70],
            max: [2.7, 2.2, 0.78],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.64, 0.62, 0.58],
        },
    );

    // Partition Wall Baffle
    proj.add_part(
        "실내 파티션 칸막이",
        PartShape::Box {
            min: [2.72, 0.5, 0.0],
            max: [2.82, 2.4, 1.35],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.52, 0.58, 0.66],
        },
    );

    // Occupant obstacle
    proj.add_part(
        "재실자 형상",
        PartShape::Cylinder {
            center_a: [1.35, 1.50, 0.15],
            center_b: [1.35, 1.50, 1.32],
            radius: 0.22,
        },
        PartRole::SolidObstacle {
            color_rgb: [0.58, 0.64, 0.72],
        },
    );

    // Occupant CO2 breathing zone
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

fn build_pipe_manifold() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "내부 유로 · 다공성 필터 & 핀배플 차압 해석".into(),
        description: "0.65 m/s 물 유로 내부의 지그재그 실린더 핀배플 및 다공성 스크린 통과 시 정압 강하(ΔP)와 유동 균일도 해석".into(),
        preset_id: Some("pipe_manifold".into()),
        category: ScenarioCategory::InternalDuct,
        domain: DomainConfig {
            min: [0.0, -0.030, 0.0],
            max: [0.090, 0.030, 0.022],
            grid_preset: GridPreset::Standard,
            custom_cells: [68, 46, 20],
            fluid_id: "water_25c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.12,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [0.65, 0.0, 0.0],
                },
                max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
                min_y: FaceBoundary::NoSlipWall,
                max_y: FaceBoundary::NoSlipWall,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::NoSlipWall,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    // Inlet Porous Strainer Screen
    proj.add_part(
        "입구 다공성 스트레이너",
        PartShape::Box {
            min: [0.008, -0.028, 0.001],
            max: [0.013, 0.028, 0.021],
        },
        PartRole::PorousFilter { loss_coeff: 370.0 },
    );

    // Staggered Cylindrical Pin-Baffles
    for ix in 0..5 {
        for iy in 0..4 {
            let stagger = if ix % 2 == 1 { 0.0055 } else { 0.0 };
            let x = 0.024 + ix as f32 * 0.011;
            let y = -0.017 + iy as f32 * 0.010 + stagger;
            if y.abs() < 0.023 {
                proj.add_part(
                    format!("유로 실린더 배플 #{}-{}", ix + 1, iy + 1),
                    PartShape::Cylinder {
                        center_a: [x, y, 0.0],
                        center_b: [x, y, 0.022],
                        radius: 0.0024,
                    },
                    PartRole::SolidObstacle {
                        color_rgb: [0.70, 0.75, 0.82],
                    },
                );
            }
        }
    }

    proj.add_probe("P-1: 입구 전단", [0.004, 0.0, 0.011]);
    proj.add_probe("P-2: 출구 후단", [0.082, 0.0, 0.011]);

    proj
}

fn build_urban_wind() -> Project {
    let mut proj = Project {
        format_version: PROJECT_FORMAT,
        name: "도심 빌딩군 풍환경 · 보행자 돌풍 해석".into(),
        description: "10 m/s 대기 횡풍이 고층 빌딩군을 통과할 때 발생하는 벤츄리 협곡 돌풍과 건물 후면 재순환 와류 해석".into(),
        preset_id: Some("urban_wind".into()),
        category: ScenarioCategory::ExternalWindTunnel,
        domain: DomainConfig {
            min: [-20.0, -25.0, 0.0],
            max: [65.0, 25.0, 32.0],
            grid_preset: GridPreset::Standard,
            custom_cells: [72, 42, 28],
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, -9.81],
            turbulence: TurbulenceModel::WaleLes,
            smagorinsky_cs: 0.16,
            backend_pref: SolverBackendPref::AutoGpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::VelocityInlet {
                    velocity: [10.0, 0.0, 0.0],
                },
                max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
                min_y: FaceBoundary::FreeSlipSymmetry,
                max_y: FaceBoundary::FreeSlipSymmetry,
                min_z: FaceBoundary::NoSlipWall,
                max_z: FaceBoundary::FreeSlipSymmetry,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
    };

    proj.add_part(
        "타워 A (전면 좌측, 20 m)",
        PartShape::Box {
            min: [0.0, -14.0, 0.0],
            max: [12.0, -3.5, 20.0],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.64, 0.70, 0.78],
        },
    );
    proj.add_part(
        "타워 B (전면 우측, 16 m)",
        PartShape::Box {
            min: [2.0, 3.5, 0.0],
            max: [14.0, 14.0, 16.0],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.58, 0.65, 0.74],
        },
    );
    proj.add_part(
        "랜드마크 타워 C (후면 중앙, 24 m)",
        PartShape::Box {
            min: [22.0, -6.5, 0.0],
            max: [34.0, 6.5, 24.0],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.48, 0.58, 0.72],
        },
    );

    proj.add_probe("W-1: 빌딩 협곡 보행자(2m)", [7.0, 0.0, 2.0]);
    proj.add_probe("W-2: 타워 C 후류 와류", [44.0, 0.0, 6.0]);

    proj
}
