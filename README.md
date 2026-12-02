# KFlow

**Kreate 연동 3D 유체역학(CFD) & 열유동·방열(Conjugate Heat Transfer) 시뮬레이터** — 순수 Rust (`wgpu` GPU 컴퓨트·3D 뷰포트 + `egui` 한글 UI)로 작성되어 **Windows · macOS · Linux · Android**를 단일 코드베이스로 지원하며, AI 에이전트(Claude, Cursor, Antigravity 등)가 직접 시뮬레이션을 실행·검증할 수 있는 **MCP 서버(`kflow-mcp`)**를 내장합니다.

---

## 핵심 기능

### 1. 전문가 수준의 3D 다중물리 유체 + 열유동(CHT) 솔버 (`crates/kflow-solver`)
- **유체 운동량**: 3D **D3Q19 Regularized Lattice Boltzmann Method (LBM)** + **Smagorinsky SGS LES 난류 모델** + **Guo 외력 정밀 보정**
- **복합 열전달(Conjugate Heat Transfer)**: 유체–고체 계면 조화평균 열전도도(`k_harm`)와 **Patankar Power-Law 유한체적(FVM)** 2-color Red-Black SOR 에너지 방정식, 거친 격자 벽면 경계층 보정(Prandtl-Pohlhausen)을 결합해 방열판 핀·구리 히트스프레더·실리콘 칩 내부 전도와 유체 대류를 동시에 계산
- **표면 복사 열전달 (Stefan-Boltzmann)**: 고체–유체 계면에서 재질별 방사율(`ε`, 흑색 아노다이징 Al6061 `ε = 0.85` 포함)을 적용한 Newton-접선 선형화 복사 열손실(`q = ε·σ·(T⁴ - T_rad⁴)`) 및 총 복사 방열량 `Q_rad (W)` 산출
- **회전 축류팬 / 임펠러 액추에이터 디스크 (`PartRole::AxialFan`)**: 실제 팬 **P-Q 성능 곡선**(`ΔP_max`, `Q_max`)으로 시스템 저항(먼지 필터·방열핀)에 따라 작동 풍량(`CFM`)이 자동 결정되며, 블레이드 회전(RPM)에 따른 **나선형 스월(Helical Swirl `ω × r`)** 부여
- **자유표면 다상 유동 (3D VOF + CSF)**: MULES 플럭스 제한 보존형 VOF(`α ∈ [0, 1]`, 질량 오차 < 1%)로 물-공기 자유표면 붕괴·슬로싱·표면장력(Brackbill CSF `σ`)을 추적하고 실시간 3D 반투명 수면 메시로 시각화
- **가스 / CO₂ 확산 해석 (Passive Scalar Species)**: 난류 슈미트 수(`Sc_t = 0.7`) 기반 3D 이류-확산 방정식으로 실내 CO₂(ppm)·연기 확산을 해석하고 ASHRAE IAQ 안전 판정 자동 수행
- **자연대류 부력 & 실내 환기 지표**: Boussinesq 근사(`F_b = -ρ·β·(T - T_amb)·g`), **공기 연령(Mean Age of Air)**, **시간당 환기 횟수(ACH)**, **정체 구역(Dead-zone %)** 자동 산출
- **비정상 과도 열해석 (Transient Thermal Inertia `ρ·cp·∂T/∂t`)**: 암시적 Backward-Euler 시간 적분으로 고체·유체 열용량(`ρ·cp`)을 CPU·GPU 모두에서 반영해 물리 시간(`t [s]`)에 따른 예열/냉각 곡선을 추적
- **열계면 접촉 저항 (TIM `R''_c [K·cm²/W]`)**: 부품 간 접촉면에 써멀그리스(`0.25`), 실리콘 패드(`3.0`), 건조 금속 접촉(`5.0`) 등 직렬 접촉 열저항을 CPU·GPU CHT 행렬에 정확히 반영
- **자동 수렴 정지 & 질량·에너지 보존성 감사**: 입·출구 질량 유량 보존 오차(`%`), 열수지(`Q_in` vs `Q_conv + Q_rad` 오차 `%`) 실시간 모니터링 및 온도·유속 잔차 기준 충족 시 자동 일시정지
- **파라메트릭 설계 스윕 (A/B 자동 비교)**: 입구 풍속, 발열량 배율, 주변 온도, TIM 접촉저항별 다점 자동 해석 비교표 및 CSV 내보내기 (GUI 6단계 · `kflowc sweep` · MCP `run_parametric_sweep`)
- **공학 무차원수 & 판정**: 최고/평균 온도, 시스템 열저항 `Rθ (K/W)`, 대류 열전달계수 `h`, `Nusselt (Nu)`, `Reynolds (Re)`, `Rayleigh (Ra)`, `Prandtl (Pr)`, 정압 강하 `ΔP (Pa)`, 공력 항력/양력 계수 `Cd / Cl`, 복사 방열량 `Q_rad (W)`, 축류팬 풍량 `CFM`, VOF 액체 체적 `L`, CO₂ 평균/최고 `ppm`
- **GPU & CPU 하이브리드 가속**: Vulkan / Metal / DX12 기반 `wgpu` WGSL Compute Shader를 우선 사용하며, 헤드리스/저사양 환경에서는 멀티스레드 `rayon` CPU 솔버로 자동 폴백

### 2. 실무·초보자 겸용 6단계 가이드 UI (`apps/kflow`)
- **원클릭 8종 내장 프리셋**:
  1. `cpu_heatsink` — CPU 알루미늄 7핀 방열판 강제 공랭 + 써멀그리스 TIM + 가상 열전대 + 표면 복사 (65 W CHT)
  2. `pcb_enclosure` — 통풍형 산업용 제어기 함체 자연대류 + 복사 방열 (26 W)
  3. `room_hvac` — 실내 사무실 에어컨 급기(18 °C)·창문 일사·재실자 발열·**CO₂ 확산(IAQ)**·환기(ACH) + 호흡 높이 센서
  4. `liquid_coldplate` — 240 W 전력반도체 구리 수랭 콜드플레이트 마이크로채널
  5. `wind_tunnel` — 3D 외부 풍동 실험 (공력 항력·양력 + 하부 EV 배터리 방열)
  6. `rayleigh_benard` — Rayleigh-Bénard 열 플룸 표준 벤치마크
  7. `axial_fan_server` — **1U 서버 4200 RPM 회전 축류팬 (P-Q + 스월) + 다공성 먼지 필터 + 흑색 아노다이징 방열판(95 W) + TIM**
  8. `dam_break_tank` — **3D 댐 붕괴 수조 자유표면 수류 (물-공기 VOF + CSF 표면장력 + 교각 장애물)**
- **실무 CAD 편집 & 측정**: 부품 mm 정밀 중심 위치(`X/Y/Z`)·박스 크기(`L/W/H`) 편집, 부품 복제(`📋`), `Ctrl+Z`/`Ctrl+Y` 실행 취소/다시 실행, 3D 단면 **클릭 프로브(Click-to-Probe)** 즉시 측정 및 **3D 가상 열전대 핀** 고정
- **쉬운 결과 해석**: `안전 · 주의 · 위험` 판정 카드, 부품별 허용 온도 비교표, 파라메트릭 스윕 A/B 비교표, 설계 개선 조언, 단위·수식 자동 파서(`65 W`, `0.1 kW`, `300 K`, `=12*5`), 모든 핵심 항목의 `?` 도움말
- **실시간 3D 시각화**: 열화상 CAD 표면 매핑 / X-Ray 모드, X/Y/Z 등고선 컬러맵 단면, 3D 가상 열전대 핀, 3D RK4 유선 튜브, 애니메이션 유동 입자, 동적 3D VOF 물 표면 메시, 등온/와류 핵(Q-기준)/CO₂ 등치면, 한글 Pretendard 번들 폰트, 한국어/영어 전환, 다크/라이트 테마

### 3. Kreate 실시간 양방향 연동 (`crates/kflow-kreate`)
1. **실시간 브리지(`bridge.json`)**: 실행 중인 Kreate에서 전체 씬 또는 선택한 부품만 원클릭으로 가져오고, 계산된 **3D 컬러 유선(Streamlines)**을 Kreate 뷰포트로 즉시 되돌려 보냅니다.
2. **공동 편집 세션(`kreate-collab`, TCP 7878)**: Kreate의 공동 편집 세션에 읽기 전용 참여자로 붙어, Kreate에서 핀 두께·배플 위치를 수정할 때마다 KFlow의 CFD 격자가 실시간 자동 갱신됩니다.
3. **네이티브 파일 직접 열기**: `kreate-io` 리더를 내장하여 `.kreate`, `.step/.stp`, `.stl`, `.obj`, `.glb/.gltf`, `.3mf`, `.ply`, `.fbx` 파일을 Kreate 없이도 바로 열 수 있습니다.

### 4. MCP 서버 (`apps/kflow-mcp`)
- `stdio` JSON-RPC 2.0 및 Streamable HTTP(`--http 127.0.0.1:8095`) 지원
- KFlow GUI가 열려 있으면 `bridge.json` 소켓을 통해 화면에 열린 시뮬레이션을 실시간 조작하고, GUI가 닫혀 있으면 내장 헤드리스 솔버 + 오프스크린 3D PNG 렌더러로 즉시 실행됩니다.

```json
{
  "mcpServers": {
    "kflow": {
      "command": "/path/to/kflow-mcp"
    }
  }
}
```

제공 도구(21종): `get_status`, `list_presets`, `load_preset`, `list_materials`, `open_file`, `save_project`, `kreate_import_live`, `kreate_export_streamlines`, `configure_domain`, `set_boundary`, `add_box_part`, `configure_part`, `run_simulation`, `reset_simulation`, `get_summary`, `probe_point`, `manage_probes`, `run_parametric_sweep`, `set_view`, `capture_viewport`, `export_results`

---

## 빌드 방법 (Windows · macOS · Linux · Android)

```bash
# 1. 데스크톱 앱 + MCP 서버 + 헤드리스 CLI 빌드
cargo build --release -p kflow -p kflow-mcp -p kflowc

# 2. 테스트 · 이론해 검증 · 파라메트릭 스윕 CLI 실행
cargo test --workspace
cargo run --release -p kflowc -- validate
cargo run --release -p kflowc -- sweep --preset cpu_heatsink --param inlet_velocity --values 1.0,2.5,4.5 --steps 90 --csv sweep.csv

# 3. Android arm64 APK 빌드 (Vulkan NativeActivity)
./scripts/build-android.sh

# 4. Windows x86_64 크로스 컴파일 (Linux 호스트)
cargo build --release -p kflow -p kflow-mcp -p kflowc --target x86_64-pc-windows-gnu
```

macOS(`aarch64-apple-darwin`, `x86_64-apple-darwin`) 및 Windows MSVC 빌드는 `.github/workflows/release.yml`에서 자동 패키징됩니다.

---

## 라이선스
Dual-licensed under **MIT** or **Apache-2.0**.
