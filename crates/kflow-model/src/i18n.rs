//! Korean & English localization and contextual help catalog for pure 3D Fluid Dynamics (CFD).

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use crate::presets::list_presets;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Language {
    #[default]
    Ko,
    En,
}

impl Language {
    pub fn is_ko(self) -> bool {
        matches!(self, Self::Ko)
    }

    pub fn pick<'a>(self, ko: &'a str, en: &'a str) -> &'a str {
        if self.is_ko() {
            ko
        } else {
            en
        }
    }
}

/// Names of the built-in presets' parts and sensors.
const BUILTIN_NAMES: &[(&str, &str)] = &[
    ("차체 하부 바디", "Lower car body"),
    ("전면 에어로 노즈", "Aerodynamic nose"),
    ("상부 캐빈 루프", "Cabin roof"),
    ("리어 스포일러", "Rear spoiler"),
    ("P-1: 전면 정체점", "P-1: Front stagnation point"),
    ("P-2: 후류 와류 중심", "P-2: Wake vortex core"),
    ("40mm 회전 축류팬 (4200 RPM · P-Q)", "40 mm axial fan (4200 RPM · P-Q)"),
    ("팬 격벽 좌측 슈라우드", "Fan shroud, left"),
    ("팬 격벽 우측 슈라우드", "Fan shroud, right"),
    ("전면 먼지 필터 (다공성 저항)", "Front dust filter (porous)"),
    ("V-1: 축류팬 토출구", "V-1: Fan discharge"),
    ("V-2: 베인 후단 출구", "V-2: Behind the vanes"),
    ("초기 물기둥 (VOF 액체 수조)", "Initial water column (VOF liquid)"),
    ("수조 중앙 교각 장애물", "Pier in the tank"),
    ("S-1: 교각 전면 충격부", "S-1: Impact face of the pier"),
    ("천장 급기 디퓨저", "Ceiling supply diffuser"),
    ("환기 배기 그릴 (리턴)", "Return grille"),
    ("업무용 책상", "Desk"),
    ("실내 파티션 칸막이", "Partition"),
    ("재실자 형상", "Occupant"),
    ("재실자 호흡 CO₂ 발생 구역", "Occupant breathing zone (CO₂ source)"),
    ("센서-1: 재실자 호흡 구역", "S-1: Occupant breathing zone"),
    ("센서-2: 실내 중앙 (1.5m)", "S-2: Room centre (1.5 m)"),
    ("입구 다공성 스트레이너", "Porous inlet strainer"),
    ("P-1: 입구 전단", "P-1: Upstream of the inlet"),
    ("P-2: 출구 후단", "P-2: Downstream of the outlet"),
    ("타워 A (전면 좌측, 20 m)", "Tower A (front left, 20 m)"),
    ("타워 B (전면 우측, 16 m)", "Tower B (front right, 16 m)"),
    ("랜드마크 타워 C (후면 중앙, 24 m)", "Landmark tower C (rear centre, 24 m)"),
    ("W-1: 빌딩 협곡 보행자(2m)", "W-1: Pedestrian in the canyon (2 m)"),
    ("W-2: 타워 C 후류 와류", "W-2: Wake of tower C"),
];

/// The name to show for a project, part or sensor. The built-in presets carry Korean names; every
/// other name is the user's own and is shown as it is.
pub fn display_name(name: &str, ko: bool) -> Cow<'_, str> {
    if ko || name.is_ascii() {
        return name.into();
    }
    for (prefix, en) in [("유로 실린더 배플 ", "Pin baffle"), ("정류 가이드 베인 ", "Guide vane")] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return format!("{en} {rest}").into();
        }
    }
    // Copies are numbered: "name (2)"
    if let Some((base, n)) = name.rsplit_once(" (") {
        if n.strip_suffix(')').is_some_and(|n| n.parse::<u32>().is_ok()) {
            return format!("{} ({n}", display_name(base, ko)).into();
        }
    }
    let preset = || {
        list_presets()
            .into_iter()
            .find(|p| p.title_ko == name)
            .map(|p| p.title_en)
    };
    let part = BUILTIN_NAMES.iter().find(|(k, _)| *k == name).map(|(_, en)| *en);
    part.or_else(preset).unwrap_or(name).into()
}

pub struct HelpTopic {
    pub title: &'static str,
    pub body: &'static str,
}

pub fn help_topic(key: &str, lang: Language) -> HelpTopic {
    let ko = lang.is_ko();
    match key {
        "kreate_link" => HelpTopic {
            title: if ko { "Kreate 실시간 연동" } else { "Kreate Live Integration" },
            body: if ko {
                "• [Kreate에서 가져오기]: 현재 PC에서 실행 중인 Kreate(bridge.json)에 연결해 열려 있는 3D 모델을 즉시 불러옵니다.\n\
                 • [공동 편집 세션 연결]: Kreate의 '공동 편집 세션(TCP 7878)'에 참가해 형상이나 배플 위치를 수정할 때마다 유동 격자를 자동으로 갱신합니다.\n\
                 • [유선을 Kreate로 보내기]: 계산된 3D 유선(Streamlines)을 실행 중인 Kreate 씬에 컬러 튜브 메시로 바로 삽입합니다."
            } else {
                "• [Import from Kreate]: Connects to a running Kreate instance via bridge.json and pulls the active 3D scene.\n\
                 • [Join Live Session]: Joins Kreate's TCP 7878 collaboration session and live-updates CFD voxels as you edit geometry.\n\
                 • [Send Streamlines to Kreate]: Exports colored 3D streamline tubes directly back into the running Kreate viewport."
            },
        },
        "turbulence" => HelpTopic {
            title: if ko { "난류 모델 (Smagorinsky LES)" } else { "Turbulence (Smagorinsky LES)" },
            body: if ko {
                "유속이 빠르거나 형상이 복잡할 때 발생하는 미세 소용돌이(아격자 난류 점성 ν_t)를 국소 응력 텐서로부터 자동 계산해 고유속 후류와 박리 유동을 안정적으로 해석합니다."
            } else {
                "Computes subgrid eddy viscosity locally from the non-equilibrium stress tensor for stable high-Reynolds wake and separated flows."
            },
        },
        "pressure_drop" => HelpTopic {
            title: if ko { "정압 강하 ΔP (Pa) & 레이놀즈수 (Re)" } else { "Pressure Drop ΔP (Pa) & Reynolds (Re)" },
            body: if ko {
                "유체가 입구에서 출구까지 배플·필터·장애물을 통과하며 잃는 정압(ΔP = P_in - P_out)입니다. 차압이 작을수록 팬/펌프 소요 동력이 절감되며, Re = U·L / ν 로 층류/난류 영역을 판별합니다."
            } else {
                "Static pressure loss ΔP = P_in - P_out across ducts, baffles, or filters. Lower ΔP reduces fan/pump power; Re = U·L / ν characterizes the flow regime."
            },
        },
        "axial_fan" => HelpTopic {
            title: if ko { "회전 축류팬 (P-Q 곡선 + 선회 스월)" } else { "Rotating Axial Fan (P-Q + Swirl)" },
            body: if ko {
                "시스템 배압(필터·베인 저항)에 따라 팬의 실제 유량이 P-Q 곡선(ΔP = ΔP_max·(1 - (Q/Q_max)²)) 위에서 자동 결정되며 RPM에 비례한 3D 나선형 스월(Swirl)을 주입합니다."
            } else {
                "Actuator-disk fan model whose flow rate responds dynamically to downstream back-pressure along its P-Q curve while injecting helical RPM swirl."
            },
        },
        "vof" => HelpTopic {
            title: if ko { "자유표면 다상 유동 (VOF + 표면장력)" } else { "Free-Surface Multiphase (VOF)" },
            body: if ko {
                "물과 공기처럼 섞이지 않는 2개 유체의 경계면(액체 체적률 α ∈ [0, 1])을 추적합니다. 중력에 의한 댐 붕괴, 수조 슬로싱, 장애물 충격파와 CSF 표면장력을 3D로 시뮬레이션합니다."
            } else {
                "Volume-of-Fluid (VOF) interface tracking (α ∈ [0, 1]) for gravity-driven dam breaks, tank sloshing, open channels, and CSF capillary surface tension."
            },
        },
        "species" => HelpTopic {
            title: if ko { "가스·오염물질 확산 (CO₂ / 공기연령)" } else { "Species & CO₂ / Air Age" },
            body: if ko {
                "유동장 내 CO₂(ppm)나 연기·미세입자의 이류·난류 확산과 국소 공기 연령(Air Age, s)을 계산합니다. 실내 공조에서 800 ppm 이하(쾌적), 1200 ppm 초과(환기 부족)를 정량 판정합니다."
            } else {
                "Solves 3D advection-diffusion of CO₂ (ppm) and local Mean Age of Air (s) with turbulent Schmidt number Sc_t = 0.7 for IAQ and cleanroom verification."
            },
        },
        "convergence" => HelpTopic {
            title: if ko { "자동 수렴 판정 & 질량 수지" } else { "Auto-Convergence & Mass Balance" },
            body: if ko {
                "실무 CFD 검증의 핵심은 속도 잔차 감소와 질량 보존입니다. KFlow는 입·출구 질량 유량 오차(%)와 상대 속도 잔차를 실시간 감시하며, 기준치 이하로 안정화되면 자동 정지합니다."
            } else {
                "Tracks inlet-to-outlet mass-flow balance (%) and relative velocity L2 residual, auto-pausing once the flow field reaches steady state."
            },
        },
        "sweep" => HelpTopic {
            title: if ko { "파라메트릭 설계 스윕 (A/B 비교)" } else { "Parametric Design Sweep (A/B Study)" },
            body: if ko {
                "입구 유속·축류팬 정압·다공성 필터 저항·유체 점도를 여러 조건으로 자동 일괄 해석하여 최대 유속, 정압 강하(ΔP), 팬 유량(CFM), CO₂ 농도를 표로 비교하고 CSV로 내보냅니다."
            } else {
                "Runs automated parameter sweeps (inlet velocity, fan pressure, porous drag, viscosity) to compare |u|_max, ΔP, CFM, and CO₂ side-by-side."
            },
        },
        "probes" => HelpTopic {
            title: if ko { "가상 풍속·압력계 / 3D 모니터 프로브" } else { "Virtual Anemometer / 3D Flow Probes" },
            body: if ko {
                "풍속계·압력 센서를 설치하려는 3D 좌표에 모니터 프로브를 고정하여 국소 유속(|u|), 정압(Δp), 와도(|ω|), 공기연령, CO₂ 농도를 실시간 추적합니다. 뷰포트에서 '프로브' 모드로 단면을 클릭해 즉시 측정하세요."
            } else {
                "Pin 3D virtual anemometers and pressure taps at exact coordinates to monitor local speed, gauge pressure, vorticity, air age, and CO₂ live."
            },
        },
        "grid_study" => HelpTopic {
            title: if ko { "격자 독립성 검증 (GCI · Grid Study)" } else { "Grid Independence Study (GCI)" },
            body: if ko {
                "빠름(Fast) → 표준(Standard) → 정밀(Fine) 3단계 격자로 동일 유동 조건을 자동 해석하여 격자 해상도에 따른 정압 강하(ΔP)·최대 유속 변화율(GCI %)을 산출합니다."
            } else {
                "Runs Fast → Standard → Fine grids automatically and computes Grid Convergence Index (GCI %) on pressure drop and peak velocity."
            },
        },
        "altitude" => HelpTopic {
            title: if ko { "설치 고도 공기 밀도 보정 (ICAO)" } else { "Altitude Air Density Scaling (ICAO)" },
            body: if ko {
                "해발 고도가 높아지면 대기압과 기체 밀도가 낮아집니다(예: 2,000 m에서 약 21% 감소). 고도를 입력하면 기체 밀도(ρ)와 동점성계수(ν)가 ICAO 표준대기식으로 자동 보정됩니다."
            } else {
                "Applies ICAO Standard Atmosphere barometric density scaling for gases at elevation (e.g. -21% air density at 2,000 m) for aerospace & high-altitude ducts."
            },
        },
        _ => HelpTopic {
            title: if ko { "도움말" } else { "Help" },
            body: if ko {
                "입력창에는 숫자뿐 아니라 단위나 수식(예: 120 CFM, 50 mm, 36 km/h, 1.2 kPa, =12*5)을 바로 입력할 수 있습니다."
            } else {
                "Fields accept expressions and units directly (e.g., 120 CFM, 50 mm, 36 km/h, 1.2 kPa, =12*5)."
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset_by_id;

    #[test]
    fn built_in_names_are_translated_and_user_names_kept() {
        let hangul = |s: &str| s.chars().any(|c| ('가'..='힣').contains(&c));
        for info in list_presets() {
            let p = preset_by_id(info.id);
            let names = std::iter::once(&p.name)
                .chain(p.parts.iter().map(|p| &p.name))
                .chain(p.probes.iter().map(|p| &p.name));
            for name in names {
                assert!(!hangul(&display_name(name, false)), "{name} has no English name");
                assert_eq!(display_name(name, true), *name);
            }
        }
        assert_eq!(display_name("내 부품", false), "내 부품");
    }
}
