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
