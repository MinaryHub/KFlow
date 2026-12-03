# kflow-mcp

KFlow 순수 **3D 유체역학(CFD) 시뮬레이터**를 **Claude Code · Claude Desktop · Cursor · Google Antigravity** 등 모든 MCP 호환 AI 에이전트에서 직접 제어하는 Model Context Protocol 서버입니다.

## 동작 모드

1. **실시간 GUI 연동 모드 (기본)**: KFlow 데스크톱 앱이 실행 중이면 설정 폴더의 `bridge.json` 소켓에 자동 연결되어, 화면에 열린 3D 시뮬레이션과 실시간으로 동기화됩니다.
2. **헤드리스 자동 폴백 모드**: KFlow 앱이 꺼져 있거나 `--standalone` 플래그를 주면, `kflow-mcp` 자체가 내장 GPU/CPU 솔버와 오프스크린 3D 렌더러로 즉시 해석하고 PNG 이미지를 반환합니다.
3. **Streamable HTTP 모드**: `kflow-mcp --http 127.0.0.1:8095`

## 클라이언트 등록 예시

### Claude Code
```bash
claude mcp add kflow -- /path/to/kflow-mcp
```

### Claude Desktop / Cursor (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "kflow": {
      "command": "/path/to/kflow-mcp"
    }
  }
}
```

## 주요 MCP 도구 (22종)

| 도구 | 설명 |
|---|---|
| `get_status` | 현재 프로젝트, 격자 크기, 유체, 부품 목록, GPU/CPU 백엔드 조회 |
| `list_presets` / `load_preset` | 6종 유체 프리셋(외부 풍동, 축류팬 덕트, 댐 붕괴 수조, 실내 환기·CO₂, 배관 매니폴드, 도심 빌딩풍) 로드 |
| `list_materials` | 내장 작동 유체(6종: 공기, 물, 해수, 글리콜, 유압유, 헬륨) 물성치 조회 |
| `open_file` / `save_project` | `.kflow`, `.kreate`, `.step`, `.stl`, `.obj`, `.glb`, `.3mf`, `.ply`, `.fbx` 열기 및 체크포인트 저장 |
| `kreate_import_live` | 실행 중인 Kreate에서 전체 또는 선택 부품 3D 형상 가져오기 |
| `kreate_export_streamlines` | 계산된 3D 컬러 유선(Streamlines)을 Kreate 씬으로 전송 |
| `configure_domain` / `set_boundary` | 유체, 고도(ICAO), 격자 해상도, 난류 LES, VOF/CO₂, 외곽 6면 유동 경계조건 설정 |
| `add_box_part` / `configure_part` | 장애물, 급기구, 회전 축류팬(P-Q + RPM), 배기구, 다공성 필터, VOF 액체, CO₂ 발생원 설정 |
| `run_simulation` / `reset_simulation` | 3D D3Q19 LBM + Smagorinsky LES 유체 솔버 실행 및 잔차/요약 반환 |
| `get_summary` / `probe_point` / `manage_probes` | 최대 유속, 정압 강하 `ΔP`, `Cd/Cl`, `Re`, `CFM`, `ACH`, 공기연령, CO₂, VOF, 가상 유동 센서 제어 |
| `run_parametric_sweep` / `run_grid_independence` | 파라메트릭 유동 스윕(`inlet_velocity`, `fan_pressure`, `porous_resistance`, `altitude_m`) 및 Roache GCI 격자 검증 |
| `set_view` / `capture_viewport` | 3D 뷰포트 필드(`velocity`, `pressure`, `vorticity`, `q_criterion`, `eddy_viscosity`, `air_age`, `vof`, `species`), 벡터, 표면 압력, 카메라 제어 및 PNG 반환 |
| `export_results` | `.vtk` (ParaView), `.csv`, `.obj`, `.md` 유체 공학 보고서 내보내기 |
