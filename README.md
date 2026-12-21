# KFlow

**Kreate 연동 순수 3D 유체역학(CFD) 시뮬레이터** — 순수 Rust (`wgpu` GPU 컴퓨트·스튜디오 3D 뷰포트 + `egui` 한글 UI)로 작성되어 **Windows · macOS · Linux · Android**를 단일 코드베이스로 지원하며, AI 에이전트(Claude, Cursor, Antigravity 등)가 직접 유체 시뮬레이션을 실행·검증할 수 있는 **MCP 서버(`kflow-mcp`)**를 내장합니다.

---

## 핵심 기능

### 1. 초정밀 이중 엔진 3D 유체·복합열전달(CFD/CHT) 솔버 (`crates/kflow-solver`)
- **이중 정밀도 GPU/CPU 엔진 (`D3Q19 FP16S` 고속 모드 & `D3Q27 Cumulant FP32` 초정밀 모드)**:
  - **균형 고속 모드(`Balanced`)**: `pack2x16float` shifted FP16(`10 × u32`/cell, **VRAM 47.4% 절감**) + **3차 Recursive-Regularized LBM (`RR-LBM`)**
  - **학술·수주 검증 초정밀 모드(`HighPrecisionFp32`)**: **27방향 분리형 1D Chimera `D3Q27 Parametrized Cumulant LBM` (Geier et al. 2015) + 단정밀도 `FP32`** — 비클램프 분자 점성($\tau_0 \ge 0.5000005$, **$Re > 10^7$** 무발산), 100% 갈릴레이 불변성·격자 등방성 달성 (WGSL GPU & Rayon CPU 완전 동기화)
- **서브복셀 곡면 기하 & 무비대화 박판(`Cut-Link`) & 탈계단화 표면적분**:
  - **`FlatBvh` (`O(N log N)`) + 26방향 정확 광선 교차(`link_q`) + 2차 Quadratic Bouzidi (`O(Δx²)`)**: 50만+ 폴리곤 CAD 메쉬도 계단화 폴백 없이 곡면 경계층을 2차 정확도로 복원
  - **두께 비대화 0% 박판 배플/핀(`thin_baffle`, `cut_links`)**: 격자 크기(`Δx`)보다 얇은 0.2mm 방열핀·가이드 베인도 유로를 막지 않고 100% 무누설 링크 차단으로 해석
  - **탈계단화(`De-Staircased`) 실제 CAD 표면 6자유도 공력 적분**: 복셀 계단 면적 오차(`4/π ≈ +27.3%`)를 원천 제거하여 원기둥·구·3D 메쉬 항력(`Cd`)·양력(`Cl`)·토크(`N·m`) 정밀 산출
- **2차 정확도 TVD 스칼라 수송 & 고정밀 3D 복합열전달 (`CHT`)**:
  - **2차 Van Leer TVD 이류** + **Kader (1981) 보편 열벽함수 $T^+(y^+, Pr)$** + **스테판-볼츠만 표면 복사($\varepsilon \sigma (T_s^4 - T_{\text{amb}}^4)$)** + **이종 부품 간 접촉 열저항(`TIM` `[°C·cm²/W]`)** + **온도 의존 유체 물성 $\nu(T), k_f(T)$ (Sutherland / NIST)**
- **양방향 응력 보존 다단계 `2:1` / `4:1` Lagrava AMR & 실형상 3D 블레이드 회전(`RotatingZoneMrf`)**:
  - **Lagrava et al. (2012) 비평형 응력 텐서($\Pi^{(1)}$) 복원 + `2×2×2` 체적 제한 양방향 커플링**으로 관심 영역(ROI)을 `2:1` 또는 `4:1` 다단계 중첩 격자로 정밀 해석
  - **`RotatingZoneMrf` 다중 회전 좌표계**: 회전 영역 내부의 실제 3D CAD 임펠러/팬 블레이드를 지정 `RPM`으로 회전($\mathbf{u}_w = \boldsymbol{\omega}\times\mathbf{r}$ + 코리올리 선회력)시키고 **로터 축 토크(`N·m`) 및 축동력(`W`)** 산출
- **계면 압축형 `THINC/SW` VOF 자유표면 · 합성 난류 유입 · 프로브 FFT 주파수(`St`) · 8종 정량 V&V 벤치마크**:
  - 다차원 대수적 계면 압축 **`THINC/SW` ($\beta = 1.35$) VOF** + `3×3×3` 평활 CSF 곡률 표면장력, Kraichnan 무발산 합성 난류 유입(`Tu %`), 출구 무반사 점성 스펀지 + LODI 특성 경계, 가상 센서 **FFT 와류 방출 주파수(`Hz`)·스트로할 수(`St`)·`±95% CI`**, **8종 학술·문헌 정량 V&V 벤치마크(`kflowc validate`) 100% 자동 통과**
- **3D 병목 핀 · 자동 설계 최적화 · 원클릭 납품 보고서 · `.kflow` 체크포인트**: 3D 뷰포트 Top-3 병목 진단 핀, **자동 설계 개선안 탐색(`Auto-Design Optimizer`)**, Roache GCI(%) 3단계 격자 독립성 검증, 단일 파일 **고객 납품용 HTML5 / A4 PDF 보고서**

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
