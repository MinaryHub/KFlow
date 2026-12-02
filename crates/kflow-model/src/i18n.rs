//! Korean & English localization and beginner-friendly contextual help catalog.

use serde::{Deserialize, Serialize};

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
                 • [공동 편집 세션 연결]: Kreate의 '공동 편집 세션(TCP 7878)'에 참가해 Kreate에서 핀 두께나 배플 위치를 수정할 때마다 유동 격자를 자동으로 갱신합니다.\n\
                 • [유선을 Kreate로 보내기]: 계산된 3D 유선(Streamlines)을 실행 중인 Kreate 씬에 컬러 튜브 메시로 바로 삽입합니다."
            } else {
                "• [Import from Kreate]: Connects to a running Kreate instance via bridge.json and pulls the active 3D scene.\n\
                 • [Join Live Session]: Joins Kreate's TCP 7878 collaboration session and live-updates CFD voxels as you edit geometry.\n\
                 • [Send Streamlines to Kreate]: Exports colored 3D streamline tubes directly back into the running Kreate viewport."
            },
        },
        "buoyancy" => HelpTopic {
            title: if ko { "자연대류 부력 (Boussinesq 근사)" } else { "Thermal Buoyancy (Boussinesq)" },
            body: if ko {
                "데워진 유체는 밀도가 낮아져 위로 떠오릅니다(F = -ρ·β·ΔT·g). 팬이 없는 밀폐함이나 실내 환기 해석에서는 반드시 켜 두세요. 고속 외부 풍동에서는 꺼도 결과에 거의 영향이 없습니다."
            } else {
                "Heated fluid becomes lighter and rises (F = -ρ·β·ΔT·g). Keep enabled for fanless electronics enclosures and room HVAC."
            },
        },
        "turbulence" => HelpTopic {
            title: if ko { "난류 모델 (Smagorinsky LES)" } else { "Turbulence (Smagorinsky LES)" },
            body: if ko {
                "유속이 빠르거나 형상이 복잡할 때 발생하는 미세 소용돌이(아격자 난류 점성 및 난류 열확산)를 자동으로 계산해 수치 발산을 막고 정확도를 높입니다."
            } else {
                "Computes subgrid eddy viscosity and turbulent thermal diffusivity locally from the non-equilibrium stress tensor for stable high-Reynolds flows."
            },
        },
        "thermal_resistance" => HelpTopic {
            title: if ko { "열저항 Rθ (K/W)" } else { "Thermal Resistance Rθ (K/W)" },
            body: if ko {
                "발열량 1 W당 부품 온도가 주변보다 몇 °C 올라가는지 나타냅니다(Rθ = (T_max - T_amb) / Q). 숫자가 낮을수록 방열 설계가 뛰어납니다."
            } else {
                "Temperature rise per Watt of heat input: Rθ = (T_max - T_amb) / Q. Lower values indicate superior cooling performance."
            },
        },
        "nusselt" => HelpTopic {
            title: if ko { "Nusselt 수 (Nu)" } else { "Nusselt Number (Nu)" },
            body: if ko {
                "순수 열전도 대비 대류(유체 흐름)로 인해 열전달이 몇 배 활발해졌는지 나타내는 무차원수입니다(Nu = h·L / k_fluid). Nu = 1이면 정지 유체 전도 수준이고, 클수록 냉각 효율이 높습니다."
            } else {
                "Ratio of convective to pure conductive heat transfer across the fluid (Nu = h·L / k_f). Higher Nu means stronger convective cooling."
            },
        },
        "radiation" => HelpTopic {
            title: if ko { "표면 복사 열전달 (Stefan-Boltzmann)" } else { "Surface Thermal Radiation" },
            body: if ko {
                "고온 부품 표면에서 적외선 복사로 주변에 방출되는 열(q = ε·σ·(T⁴ - T_rad⁴))을 Newton 접선 선형화로 안정적으로 계산합니다. 팬이 없는 자연대류 함체에서는 전체 방열의 20~40%를 복사가 담당하며, 흑색 아노다이징(ε=0.85) 효과가 즉시 반영됩니다."
            } else {
                "Computes infrared surface radiation q = ε·σ·(T⁴ - T_rad⁴) via unconditionally stable Newton-tangent linearization. Critical for fanless electronics and black-anodized heatsinks."
            },
        },
        "axial_fan" => HelpTopic {
            title: if ko { "회전 축류팬 (P-Q 곡선 + 선회 스월)" } else { "Rotating Axial Fan (P-Q + Swirl)" },
            body: if ko {
                "단순 고정 유속과 달리, 시스템 배압(방열핀·필터 저항)에 따라 팬의 실제 유량이 P-Q 곡선(ΔP = ΔP_max·(1 - (Q/Q_max)²)) 위에서 자동 결정되며 RPM에 비례한 3D 나선형 스월(Swirl)을 주입합니다."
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
            title: if ko { "가스·오염물질 확산 (CO₂ / 클린룸)" } else { "Species & CO₂ Dispersion" },
            body: if ko {
                "유동장 내 CO₂(ppm)나 연기·미세입자의 이류·난류 확산을 계산합니다. 실내 공조에서 800 ppm 이하(쾌적), 1200 ppm 초과(환기 부족)를 정량 판정합니다."
            } else {
                "Solves 3D advection-diffusion of CO₂ (ppm) or airborne contaminants with turbulent Schmidt number Sc_t = 0.7 for IAQ and cleanroom verification."
            },
        },
        "transient" => HelpTopic {
            title: if ko { "비정상 과도 열해석 (ρ·cp·∂T/∂t)" } else { "Transient Thermal Inertia (ρ·cp·∂T/∂t)" },
            body: if ko {
                "각 부품 재질의 실제 밀도(ρ)와 비열(cp)을 반영해 시간에 따른 온도 상승 곡선을 계산합니다. 단시간 피크 부하(예: 30초 고속 충전·급가속)에서 허용 온도에 도달하기까지 걸리는 시간을 정확히 예측할 수 있습니다."
            } else {
                "Implicit Backward-Euler transient thermal storage using per-material density ρ and specific heat cp to track real Temperature vs. Time (s) heat-up curves."
            },
        },
        "tim_contact" => HelpTopic {
            title: if ko { "접촉 열저항 / TIM (써멀그리스·패드)" } else { "Thermal Contact Resistance (TIM)" },
            body: if ko {
                "칩과 방열판 사이의 써멀그리스(0.25 K·cm²/W), 실리콘 패드(3.0 K·cm²/W), 건식 금속 접촉(5.0 K·cm²/W)에서 발생하는 계면 온도 점프(ΔT = q''·R''_c)를 반영해 실측 열전대 데이터와의 오차를 크게 줄입니다."
            } else {
                "Models interface thermal resistance R''_c [K·cm²/W] (thermal grease, gap pad, dry contact) across distinct solid parts, capturing real ΔT = q''·R''_c jumps."
            },
        },
        "convergence" => HelpTopic {
            title: if ko { "자동 수렴 판정 & 질량·에너지 수지" } else { "Auto-Convergence & Conservation Audit" },
            body: if ko {
                "실무 CFD 검증의 핵심은 잔차 감소와 물리량 보존입니다. KFlow는 입·출구 질량 유량 오차(%)와 총 발열량 대비 대류+복사 방열 에너지 수지 오차(%)를 실시간 감시하며, 온도 변화가 기준치 미만으로 안정화되면 자동 정지합니다."
            } else {
                "Tracks mass-flow balance (%) and thermal energy balance (%) between heat input and convective + radiative heat removal, auto-pausing once residuals settle."
            },
        },
        "sweep" => HelpTopic {
            title: if ko { "파라메트릭 설계 스윕 (A/B 비교)" } else { "Parametric Design Sweep (A/B Study)" },
            body: if ko {
                "입구 풍속·발열 배율·주변 온도·TIM 접촉저항을 여러 조건으로 자동 일괄 해석하여 최고 온도, 열저항(Rθ), 정압 강하(ΔP), 안전 판정을 표로 비교하고 CSV로 내보냅니다."
            } else {
                "Runs automated parameter sweeps (inlet velocity, heat scale, ambient temperature, TIM resistance) to compare T_max, Rθ, ΔP, and verdicts side-by-side."
            },
        },
        "probes" => HelpTopic {
            title: if ko { "가상 열전대 / 3D 모니터 프로브" } else { "Virtual Thermocouples / 3D Monitor Probes" },
            body: if ko {
                "실제 실험에서 열전대·풍속계를 부착하는 위치에 3D 모니터 포인트를 고정하여 국소 온도, 유속, 정압, CO₂ 농도를 실시간 추적합니다. 뷰포트에서 '프로브 측정' 모드를 켜고 단면을 클릭해 바로 측정할 수 있습니다."
            } else {
                "Pin 3D virtual thermocouples and anemometers at exact coordinates to monitor local temperature, speed, gauge pressure, and CO₂ live."
            },
        },
        "anisotropic_pcb" => HelpTopic {
            title: if ko { "이방성 열전도도 (다층 PCB k_xy / k_z)" } else { "Orthotropic Conductivity (Multilayer PCB)" },
            body: if ko {
                "다층 PCB는 구리 배선층 덕분에 면내(X/Y) 열전도도가 20~45 W/m·K로 높은 반면, 에폭시 수지를 통과하는 두께 방향(Z)은 0.3~0.8 W/m·K로 매우 낮습니다. KFlow는 방향별 열전도도(k_x, k_y, k_z)를 CPU·GPU 모두에서 정확히 반영합니다."
            } else {
                "Multilayer PCBs conduct strongly in-plane (k_xy ≈ 20–45 W/m·K via copper planes) but poorly through-plane (k_z ≈ 0.3–0.8 W/m·K). KFlow solves orthotropic directional conduction on CPU & GPU."
            },
        },
        "robin_bc" => HelpTopic {
            title: if ko { "외부 대류 (h_ext) · 열유속 (W/m²) 경계" } else { "External Convection & Heat Flux Boundaries" },
            body: if ko {
                "밀폐 함체나 건축 외벽에 외부 자연대류 열전달계수 h(일반 공기 5~15 W/m²K, 강제 공랭 25~80 W/m²K)나 태양 일사 열유속(예: 800 W/m²)을 직접 지정할 수 있습니다."
            } else {
                "Assign external convective film coefficient h [W/(m²·K)] (Robin BC) or prescribed surface heat flux q'' [W/m²] (Neumann BC) on any outer wall."
            },
        },
        "grid_study" => HelpTopic {
            title: if ko { "격자 독립성 검증 (GCI · Grid Study)" } else { "Grid Independence Study (GCI)" },
            body: if ko {
                "빠름(Fast) → 표준(Standard) → 정밀(Fine) 3단계 격자로 동일 조건을 자동 해석하여 격자 해상도에 따른 최고 온도·열저항 변화율(GCI %)을 산출합니다. 실무 보고서의 수치 신뢰도 증빙에 활용하세요."
            } else {
                "Runs Fast → Standard → Fine grids automatically and computes Grid Convergence Index (GCI %) to verify mesh-independent engineering accuracy."
            },
        },
        "altitude" => HelpTopic {
            title: if ko { "설치 고도 공기 밀도 보정 (ICAO)" } else { "Altitude Air Density Derating (ICAO)" },
            body: if ko {
                "해발 고도가 높아지면 대기압과 공기 밀도가 낮아져(예: 2,000 m에서 약 21% 감소) 공랭 방열 성능이 저하됩니다. 고도를 입력하면 기체 밀도(ρ)와 동점성계수(ν)가 ICAO 표준대기식으로 자동 보정됩니다."
            } else {
                "Applies ICAO Standard Atmosphere barometric density derating for gases at elevation (e.g. -21% air density at 2,000 m) for telecom & aerospace cooling."
            },
        },
        _ => HelpTopic {
            title: if ko { "도움말" } else { "Help" },
            body: if ko {
                "입력창에는 숫자뿐 아니라 단위나 수식(예: 65 W, 300 K, 50 mm, =12*5)을 바로 입력할 수 있습니다."
            } else {
                "Fields accept expressions and units directly (e.g., 65 W, 300 K, 50 mm, =12*5)."
            },
        },
    }
}
