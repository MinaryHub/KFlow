# KFlow

**Kreate 연동 순수 3D 유체역학(CFD) 시뮬레이터** — 순수 Rust (`wgpu` GPU 컴퓨트·스튜디오 3D 뷰포트 + `egui` 한글 UI)로 작성되어 **Windows · macOS · Linux · Android**를 단일 코드베이스로 지원하며, AI 에이전트(Claude, Cursor, Antigravity 등)가 직접 유체 시뮬레이션을 실행·검증할 수 있는 **MCP 서버(`kflow-mcp`)**를 내장합니다.

---

## 핵심 기능

### 1. 전문가 수준의 순수 3D 유체역학(CFD) 솔버 (`crates/kflow-solver`)
- **유체 운동량 & 난류**: 3D **D3Q19 Regularized Lattice Boltzmann Method (LBM)** + **Smagorinsky SGS LES 난류 모델** + **Guo 외력 정밀 보정**
- **회전 축류팬 / 임펠러 액추에이터 디스크 (`PartRole::AxialFan`)**: 실제 팬 **2차 P-Q 성능 곡선**(`ΔP_max`, `Q_max`)으로 시스템 저항(다공성 필터·장애물)에 따라 작동 풍량(`CFM`)이 자동 결정되며, 블레이드 회전(RPM)에 따른 **나선형 스월(Helical Swirl `ω × r`)** 부여
- **다공성 매질 / 필터 저항 (`PartRole::PorousFilter`)**: Darcy-Forchheimer 저항 계수(`K [1/m]`)로 HEPA 필터·메쉬 스크린·라디에이터 코어의 정압 강하(`ΔP`) 계산
- **자유표면 다상 유동 (3D VOF + CSF)**: MULES 플럭스 제한 보존형 VOF(`α ∈ [0, 1]`, 질량 오차 < 1%)로 물-공기 자유표면 붕괴·슬로싱·표면장력(Brackbill CSF `σ`)을 추적하고 실시간 3D 반투명 수면 메시로 시각화
- **가스 / CO₂ 확산 & 실내 환기 해석 (Passive Scalar Species)**: 난류 슈미트 수(`Sc_t = 0.7`) 기반 3D 이류-확산 방정식으로 실내 CO₂(ppm)·연기 확산을 해석하고 **공기 연령(Mean Age of Air `τ`)**, **시간당 환기 횟수(ACH)**, **정체 구역(Dead-zone %)**, ASHRAE IAQ 판정 자동 수행
- **고도별 기체 밀도 보정 (ICAO 표준 대기)**: 해발고도(`0~10,000 m`) 입력 시 대기 밀도 감소를 자동 적용해 고산·항공 공력 및 팬 성능 변화 평가
- **자동 수렴 정지 & 질량 보존성 감사**: 입·출구 질량 유량 보존 오차(`%`) 실시간 모니터링 및 속도 잔차 기준 충족 시 자동 일시정지
- **백그라운드 파라메트릭 스윕 & 격자 독립성 검증 (GCI)**: GUI 멈춤 없이 백그라운드 스레드에서 진행률 바·취소 버튼과 함께 A/B 유동 설계 스윕(`inlet_velocity`, `fan_pressure`, `porous_resistance`, `altitude_m`) 및 `Fast → Standard → Fine` 3단계 Roache GCI(%) 격자 독립성 검증 자동 수행 (`kflowc grid-study` · MCP `run_grid_independence`)
- **`.kflow` 압축 체크포인트 저장 & 즉시 재개**: 3D 계산 결과(`fields.bin`), 수렴·유속 센서 이력을 `.kflow` ZIP 안에 함께 압축 저장하여 재오픈 시 즉시 복원 및 이어서 계산 가능
- **유체 공학 지표**: 최대/평균 유속 `|u| (m/s)`, 정압 강하 `ΔP (Pa)`, 공력 항력/양력 계수 `Cd / Cl` 및 공력 힘 `(Fx, Fy, Fz) [N]`, 부품별 표면 압력 및 하중, `Reynolds (Re)`, 축류팬 작동 풍량 `CFM`, VOF 액체 체적 `L`, CO₂ 평균/최고 `ppm`, `ACH` & 공기연령 `τ (s)`
- **GPU & CPU 하이브리드 가속**: Vulkan / Metal / DX12 기반 `wgpu` WGSL Compute Shader를 우선 사용하며, 헤드리스/저사양 환경에서는 멀티스레드 `rayon` CPU 솔버로 자동 폴백

### 2. 실무·초보자 겸용 6단계 가이드 UI & 스튜디오 3D 시각화 (`apps/kflow`)
- **원클릭 6종 순수 유체 프리셋**:
  1. `wind_tunnel` — 3D 외부 공력 풍동 (유선형 바디 항력 `Cd`·양력 `Cl`·후류 와류)
  2. `axial_fan_duct` — 회전 축류팬(4200 RPM P-Q + 스월) + 다공성 필터 + 배플 덕트 차압 해석
  3. `dam_break_tank` — 3D 댐 붕괴 수조 자유표면 수류 (물-공기 VOF + CSF 표면장력 + 교각 장애물)
  4. `room_ventilation` — 실내 사무실 급·배기 환기(ACH)·공기연령·CO₂ 확산(IAQ) + 호흡 높이 유동 센서
  5. `pipe_manifold` — 물(Water) 배관 매니폴드 · 장애물 유동 분배 & 차압 해석
  6. `urban_wind` — 도심 빌딩군 외부 풍환경 · 보행자 높이 강풍/정체 구역 해석
- **스튜디오급 3D 시각화 (`crates/kflow-render`)**:
  - **4× MSAA 멀티샘플 안티앨리어싱** + **Linear PBR 3점 조명** + **ACES Filmic 톤매핑**
  - **깊이 안개(Depth Fog)** + **바닥 접촉 그림자** + **1/2/5 적응형 바닥 격자(방사형 페이드)** + **디더링 배경(밴딩 제거)** + 그라디언트 컬러바 눈금·호버 값 표시
  - **표면 압력 CAD 매핑(`PressureSurface`)**: 고체 장애물 외벽의 정체압/부압 분포를 실시간 컬러 매핑
  - **그라디언트 가드 등고선(Iso-Contours)** + **3D 속도 벡터 화살표(`→`)** + **3D 입·출구 원뿔 글리프** + **활성 필드 최댓값 3D 비콘(`Peak`)**
  - **인터랙티브 3D XYZ 방향 축 기즈모(Orientation Triad)**, 클릭 프로브(`|u|`, `Δp`, `τ_age`, `CO₂`, `α`), 가상 유동 센서 실시간 라벨 및 `|u|(t)` 다중 시계열 그래프, 컬러바 수동 범위 잠금(`🔒`)
- **사전 설정 진단 & CAD 편집**: mm→m 단위 오입력 자동 경고 및 원클릭 `×0.001` 보정, 얇은 부품·유출구 누락 경고, 부품 mm 정밀 위치/크기/90° Z회전/복제(`📋`), `Ctrl+Z`/`Ctrl+Y` 실행 취소/다시 실행
- **슬로모션 재생 & 타임라인 (v0.9.0)** — 뷰포트 하단 재생 바:
  - **재생 속도** `0.05× · 0.1× · 0.25× · 0.5× · 1× · 2×` 프리셋 + 연속 슬라이더(0.02~4×), 기본값 **0.5×**, 설정은 자동 저장
  - 입자·흐름결은 **실제 물리 유속에 비례**해 움직이며(실제 대비 1/N 속도 표시), 프레임레이트·솔버 속도와 분리된 `dt × 속도` 시간축으로 끊김 없이 느려짐
  - `솔버 연동` 시 해석(유동 발달·VOF 자유수면) 진행도 같은 비율로 감속
  - **기록 타임라인**: 해석 전 구간을 메모리 한도 내에서 자동 기록 → 스크럽, `,`/`.` 한 프레임 뒤로/앞으로, 기록 재생(프레임 사이 선형 보간), `End`/`LIVE`로 실시간 복귀
- **세밀한 유동 시각화 (v0.9.0)**: 유선 최대 256개(밀도에 따라 자동으로 가늘어짐), 유선당 입자 밀도·꼬리 길이 조절(속도에 따라 굵기·불투명도 변화, 서서히 사라지는 꼬리), 단면 위 **LIC 스타일 흐름결**, 유선·입자 색을 현재 필드(컬러바)와 일치 — 와도 `|ω|`·Q-기준 선택 시 와류 강조, 모바일 자동 LOD
- **단축키 & 편의 기능** — `F1` 또는 상단 `⌨` 버튼으로 전체 목록 확인:
  - `[`/`]` 재생 속도 느리게/빠르게 · `,`/`.` 프레임 뒤로/앞으로 · `End` 실시간 복귀
  - `Space` 실행/일시정지 · `N` +50 스텝 · `F`/`Home` 카메라 맞춤 · `0`/`1`/`3`/`7` ISO·정면·우측·상단 뷰 · `P` 프로브 추가 · `A` 유동 애니메이션 · `H` 시각화 HUD 접기
  - `Ctrl+1…6` 작업 단계 이동 · `Ctrl+B` 사이드바 · `Ctrl+O` 열기 · `Ctrl+S` 저장 · `Ctrl+Z`/`Ctrl+Y` 실행 취소/다시 실행 (텍스트 입력 중에는 비활성)
  - 접이식 카드, 하단 고정 `이전/다음` 단계 버튼, 좁은 창에서 자동 축약되는 상단 리본, 실행 상태·fps·steps/s·작업 진행률 상태 표시줄
- **성능**: 이벤트 기반 다시 그리기(유휴 시 CPU/GPU 사용 최소화), 정적 장면과 애니메이션 입자 분리 갱신, GPU 입자 버퍼 재사용, 슬라이더 드래그 중 솔버 재구성 디바운스
- **모바일 · 터치 전용 UI (`Android` & 좁은 화면 / 데스크톱 `📱` 전환)**:
  - **하단 5탭 네비게이션 바(`뷰 · 모델 · 경계 · 실행 · 결과`)** + **확장형 바텀 시트(절반 44% ↔ 전체 78%)** + Android 노치/제스처 내비게이션 안전 영역(Safe-Area) 자동 여백
  - **멀티터치 3D 제스처**: 1손가락 회전(Orbit)/이동(Pan) 전환, 2손가락 핀치 줌 & 2손가락 팬 동시 지원, 더블탭 카메라 자동 맞춤(`Fit`)
  - **우측 썸 액션 레일(`👁` 접이식 시각화 시트 · `✋/🔄` 이동/회전 · `📍` 터치 프로브 · `🎯` 맞춤 · `🧭` 시점 순환)** + 상단 컴팩트 텔레메트리 배지 & `⋮` 오버플로 메뉴 + 터치 확대 히트 타깃(`42×36 dp`)

### 3. Kreate 실시간 양방향 연동 (`crates/kflow-kreate`)
1. **실시간 브리지(`bridge.json`)**: 실행 중인 Kreate에서 전체 씬 또는 선택한 부품만 원클릭으로 가져오고, 계산된 **3D 컬러 유선(Streamlines)**을 Kreate 뷰포트로 즉시 되돌려 보냅니다.
2. **공동 편집 세션(`kreate-collab`, TCP 7878)**: Kreate의 공동 편집 세션에 읽기 전용 참여자로 붙어, Kreate에서 형상을 수정할 때마다 KFlow의 CFD 격자가 실시간 자동 갱신됩니다.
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

제공 도구(22종): `get_status`, `list_presets`, `load_preset`, `list_materials`, `open_file`, `save_project`, `kreate_import_live`, `kreate_export_streamlines`, `configure_domain`, `set_boundary`, `add_box_part`, `configure_part`, `run_simulation`, `reset_simulation`, `get_summary`, `probe_point`, `manage_probes`, `run_parametric_sweep`, `run_grid_independence`, `set_view`, `capture_viewport`, `export_results`

### 5. 설치 파일 & 백그라운드 자동 업데이트 (`crates/kflow-updater`)
- **최신 릴리스 다운로드**: [GitHub Releases (`MinaryHub/KFlow`)](https://github.com/MinaryHub/KFlow/releases/latest)
  - **Windows x86_64**: **`kflow-<VER>-windows-x86_64-setup.exe`** (한국어/영어 설치 마법사 · 무권한 사용자 설치 · 시작 메뉴/바탕화면 바로가기 · `.kflow` 파일 연결 · CLI PATH 옵션) 및 포터블 `.zip`
  - **macOS**: Apple Silicon / Intel `.dmg` · `.zip` (`KFlow.app`)
  - **Linux x86_64**: `.tar.gz`
  - **Android arm64 (Vulkan)**: `.apk` (영구 키스토어 서명 + SemVer `versionCode`로 기존 앱 위 인플레이스 업데이트)
- **완전 자동 백그라운드 업데이트**: 앱 시작 시 및 4시간마다(유휴 시 CPU 0%) 최신 릴리스를 자동 확인하고, 새 버전이 있으면 **백그라운드에서 자동 다운로드 → `SHA256SUMS.txt` 무결성 검증 → 안전 교체** 후 비차단 플로팅 토스트(**`지금 재시작`** / Android **`📲 지금 설치`**)로 안내합니다.
- **순수 Rust TLS**: 외부 OpenSSL 없이 `rustls` + `ring` 기반으로 동작하며, Android 14+ APEX Conscrypt CA 저장소(`/apex/com.android.conscrypt/cacerts`)까지 지원합니다. CLI `kflowc update [--check]`도 함께 제공합니다.

---

## 빌드 방법 (Windows · macOS · Linux · Android)

```bash
# 1. 데스크톱 앱 + MCP 서버 + 헤드리스 CLI 빌드
cargo build --release -p kflow -p kflow-mcp -p kflowc

# 2. 테스트 · 유체 검증 · 스윕 · 격자 독립성 · 자동 업데이트 CLI 실행
cargo test --workspace
cargo run --release -p kflowc -- validate
cargo run --release -p kflowc -- sweep --preset wind_tunnel --param inlet_velocity --values 5.0,10.0,15.0 --steps 90 --csv sweep.csv
cargo run --release -p kflowc -- grid-study --preset wind_tunnel --steps 80 --csv grid_study.csv
cargo run --release -p kflowc -- update --check

# 3. Android arm64 APK 빌드 (Vulkan NativeActivity)
./scripts/build-android.sh

# 4. Windows x86_64 크로스 컴파일 (Linux 호스트)
cargo build --release -p kflow -p kflow-mcp -p kflowc --target x86_64-pc-windows-gnu
```

macOS(`aarch64-apple-darwin`, `x86_64-apple-darwin`) 및 Windows MSVC 빌드는 `.github/workflows/release.yml`에서 자동 패키징되며, 모든 푸시/PR은 `.github/workflows/ci.yml`에서 자동 검증됩니다.

---

## 라이선스
Dual-licensed under **MIT** or **Apache-2.0**.
