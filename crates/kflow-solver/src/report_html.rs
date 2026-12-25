//! Standalone Client-Ready HTML5 & Print-to-PDF (`@media print` A4) CFD Engineering Report Generator.
//!
//! Produces a zero-dependency, single-file `.html` engineering deliverable with:
//! - Page 1: Executive Summary (Traffic-light verdict, QA Sign-Off grade, KPI cards, Baseline A/B delta,
//!   embedded 2×2 base64 3D studio renders, and Top-3 3D bottleneck recommendations).
//! - Page 2: Technical CFD Appendix (Governing equations, mesh & boundary specs, inline SVG residual
//!   and probe time-history charts, 6-DOF part forces/moments/CoP/CHT `R_th` table, and multi-outlet flow split table).

use std::fmt::Write as _;

use kflow_model::{display_name, FaceId, Language, Project};

use crate::{ProbeHistoryPoint, ResidualPoint, SafetyVerdict, SimulationSummary};

fn esc_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Generates a complete standalone HTML5 / Print-PDF report.
/// `renders_b64_png` is an optional slice of `(caption, raw_base64_png_without_prefix)` pairs.
pub fn export_client_html_report(
    project: &Project,
    sum: &SimulationSummary,
    history: &[ResidualPoint],
    probe_history: &[ProbeHistoryPoint],
    baseline: Option<&SimulationSummary>,
    renders_b64_png: &[(&str, String)],
    lang: Language,
) -> String {
    let ko = lang.is_ko();
    let fluid = project.domain.fluid();
    let (verdict_bg, verdict_fg, verdict_border) = match sum.overall_verdict {
        SafetyVerdict::Safe => ("#ecfdf5", "#065f46", "#10b981"),
        SafetyVerdict::Caution => ("#fffbeb", "#92400e", "#f59e0b"),
        SafetyVerdict::Critical => ("#fef2f2", "#991b1b", "#ef4444"),
    };

    let mut html = String::with_capacity(48_000);
    let doc_lang = if ko { "ko" } else { "en" };
    let name = esc_html(&display_name(&project.name, ko));
    let title = if ko {
        format!("KFlow 3D CFD 엔지니어링 납품 보고서 — {name}")
    } else {
        format!("KFlow 3D CFD Engineering Report — {name}")
    };

    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="{doc_lang}">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{}</title>
<style>
  :root {{
    --ink: #0f172a;
    --muted: #475569;
    --line: #cbd5e1;
    --bg: #f1f5f9;
    --card: #ffffff;
    --brand: #0284c7;
    --brand-dark: #0369a1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Pretendard", "Malgun Gothic", "Segoe UI", Roboto, sans-serif;
    color: var(--ink);
    background: var(--bg);
    line-height: 1.5;
    font-size: 13px;
  }}
  .toolbar {{
    max-width: 980px;
    margin: 0 auto 14px auto;
    display: flex;
    justify-content: flex-end;
    gap: 10px;
  }}
  .print-btn {{
    background: var(--brand);
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 9px 16px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    box-shadow: 0 2px 8px rgba(2,132,199,0.28);
  }}
  .print-btn:hover {{ background: var(--brand-dark); }}
  .sheet {{
    max-width: 980px;
    margin: 0 auto 24px auto;
    background: var(--card);
    border-radius: 12px;
    padding: 32px 36px;
    box-shadow: 0 6px 24px rgba(15,23,42,0.08);
    border: 1px solid #e2e8f0;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 2px solid var(--ink);
    padding-bottom: 16px;
    margin-bottom: 18px;
    gap: 16px;
  }}
  .brand-tag {{
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--brand);
  }}
  h1 {{ margin: 4px 0 6px 0; font-size: 22px; line-height: 1.25; }}
  h2 {{
    font-size: 15px;
    margin: 20px 0 10px 0;
    padding-bottom: 5px;
    border-bottom: 1px solid var(--line);
    color: #0f172a;
  }}
  .meta-line {{ color: var(--muted); font-size: 12px; }}
  .stamp {{
    text-align: right;
    background: #f8fafc;
    border: 1.5px solid var(--brand);
    border-radius: 10px;
    padding: 8px 14px;
    min-width: 190px;
  }}
  .stamp-grade {{ font-size: 15px; font-weight: 800; color: var(--brand-dark); }}
  .stamp-sub {{ font-size: 11px; color: var(--muted); }}
  .verdict-box {{
    border-radius: 10px;
    padding: 13px 16px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    border: 1px solid #e2e8f0;
    border-radius: 9px;
    padding: 11px 14px;
    background: #f8fafc;
  }}
  .kpi-label {{ font-size: 11px; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 19px; font-weight: 800; margin: 3px 0 2px 0; color: var(--ink); }}
  .kpi-sub {{ font-size: 11px; color: var(--muted); }}
  .gallery {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin: 12px 0 18px 0;
  }}
  .shot {{
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    overflow: hidden;
    background: #0b1120;
  }}
  .shot img {{ width: 100%; height: auto; display: block; }}
  .shot-cap {{
    padding: 6px 10px;
    font-size: 11px;
    font-weight: 600;
    background: #f8fafc;
    color: #1e293b;
    border-top: 1px solid #e2e8f0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 14px;
    font-size: 12px;
  }}
  th, td {{
    border: 1px solid #e2e8f0;
    padding: 7px 9px;
    text-align: left;
  }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pin-list {{ display: grid; grid-template-columns: 1fr; gap: 8px; margin-bottom: 14px; }}
  .pin-item {{
    border: 1px solid #fed7aa;
    background: #fff7ed;
    border-left: 4px solid #ea580c;
    border-radius: 8px;
    padding: 9px 12px;
  }}
  .pin-head {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 3px; }}
  .pin-coord {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #7c2d12; }}
  .charts-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  .chart-box {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; background: #fff; }}
  .check-ok {{ color: #059669; font-weight: 700; }}
  .check-warn {{ color: #d97706; font-weight: 700; }}
  .footer {{
    margin-top: 18px;
    padding-top: 10px;
    border-top: 1px solid #e2e8f0;
    font-size: 11px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }}
  @media print {{
    body {{ background: #fff; padding: 0; font-size: 11.5px; }}
    .toolbar {{ display: none !important; }}
    .sheet {{
      box-shadow: none;
      border: none;
      margin: 0;
      padding: 12mm 14mm;
      max-width: 100%;
    }}
    .page-break {{ page-break-before: always; break-before: page; }}
    @page {{ size: A4; margin: 8mm; }}
  }}
</style>
</head>
<body>
<div class="toolbar">
  <button class="print-btn" onclick="window.print()">🖨️ {}</button>
</div>
"#,
        esc_html(&title),
        if ko {
            "PDF로 인쇄 / 저장 (A4 최적화)"
        } else {
            "Print / Save as A4 PDF"
        }
    );

    // ==================== PAGE 1: EXECUTIVE SUMMARY ====================
    let _ = write!(
        html,
        r#"<div class="sheet">
  <div class="header">
    <div>
      <div class="brand-tag">KFlow Contract-Grade 3D CFD Deliverable · v{}</div>
      <h1>{}</h1>
      <div class="meta-line">{} · {} (`ρ = {:.3} kg/m³`, `ν = {:.2e} m²/s`) · {} `{}×{}×{}` (`dx = {:.2} mm`)</div>
    </div>
    <div class="stamp">
      <div class="stamp-grade">QA {}</div>
      <div class="stamp-sub">{} {}/{} · {} {:.0}%</div>
    </div>
  </div>

  <div class="verdict-box" style="background:{verdict_bg}; color:{verdict_fg}; border:1.5px solid {verdict_border};">
    <div>
      <div style="font-size:15px; font-weight:800;">{}</div>
      <div style="font-size:12.5px; margin-top:2px;">{}</div>
    </div>
    <div style="text-align:right; font-size:11.5px; font-weight:700;">
      {}<br>`{}` ({} steps)
    </div>
  </div>
"#,
        env!("CARGO_PKG_VERSION"),
        name,
        esc_html(project.category.label(ko)),
        esc_html(if ko { &fluid.name_ko } else { &fluid.name_en }),
        fluid.density,
        fluid.kinematic_viscosity,
        if ko { "격자" } else { "Mesh" },
        sum.grid_dims[0],
        sum.grid_dims[1],
        sum.grid_dims[2],
        sum.cell_size_mm,
        esc_html(&sum.sign_off.grade),
        if ko { "검증 통과" } else { "Checks" },
        sum.sign_off.passed_checks,
        sum.sign_off.total_checks,
        if ko { "신뢰도" } else { "Confidence" },
        sum.confidence_pct,
        esc_html(sum.overall_verdict.label(ko)),
        esc_html(if ko {
            &sum.headline_ko
        } else {
            &sum.headline_en
        }),
        if sum.converged {
            if ko {
                "정상상태 수렴 완료"
            } else {
                "Steady-State Converged"
            }
        } else if ko {
            "과도/준정상 해석 완료"
        } else {
            "Transient / Developed State"
        },
        esc_html(&sum.backend_name),
        sum.steps
    );

    // 6-Card Executive KPI Grid
    let vol_cmh = if fluid.density > 1e-4 {
        (sum.inlet_mass_flow_kg_s.max(sum.outlet_mass_flow_kg_s) / fluid.density) * 3600.0
    } else {
        0.0
    };
    let aero_or_cv_val = if sum.flow_coeff_cv > 0.01 && sum.pressure_drop_pa > 5.0 {
        format!("Cv {:.2} / Kv {:.2}", sum.flow_coeff_cv, sum.flow_coeff_kv)
    } else {
        format!("Cd {:.3} / Cl {:.3}", sum.drag_coeff_cd, sum.lift_coeff_cl)
    };
    let thermal_or_iaq_title = if project.domain.thermal_enabled {
        if ko {
            "최고 / 평균 온도"
        } else {
            "Peak / Mean Temp"
        }
    } else if project.domain.species_enabled {
        if ko {
            "CO₂ 최고 / 평균"
        } else {
            "CO₂ Peak / Mean"
        }
    } else if ko {
        "환기 효율 / 사각지대"
    } else {
        "Ventilation / Dead-Zone"
    };
    let thermal_or_iaq_val = if project.domain.thermal_enabled {
        format!("{:.1} / {:.1} °C", sum.max_temp_c, sum.mean_temp_c)
    } else if project.domain.species_enabled {
        format!("{:.0} / {:.0} ppm", sum.peak_species_ppm, sum.mean_species_ppm)
    } else {
        format!("{:.1} ACH · {:.1}%", sum.air_changes_per_hour, sum.dead_zone_pct)
    };

    let _ = write!(
        html,
        r#"  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">{:.2} m/s</div>
      <div class="kpi-sub">{} {:.2} m/s ({:.1} km/h)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">{:.1} Pa</div>
      <div class="kpi-sub">{:.1} ~ {:.1} Pa</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">{}</div>
      <div class="kpi-sub">Fx = {:.3} N · A_ref = {:.4} m²</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">{:.1} CMH</div>
      <div class="kpi-sub">{:.4} kg/s · {} {:.1}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">{}</div>
      <div class="kpi-sub">{} {:.1} s</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">{}</div>
      <div class="kpi-val">Re {:.0}</div>
      <div class="kpi-sub">y+ = {:.1} · τ_w,max = {:.2} Pa</div>
    </div>
  </div>
"#,
        if ko { "최대 유속 |u|_max" } else { "Peak Velocity |u|_max" },
        sum.max_velocity_m_s,
        if ko { "평균" } else { "Mean" },
        sum.mean_velocity_m_s,
        sum.max_velocity_m_s * 3.6,
        if ko { "정압 손실 ΔP" } else { "Static Pressure Drop ΔP" },
        sum.pressure_drop_pa,
        sum.min_pressure_pa,
        sum.max_pressure_pa,
        if ko { "공력 계수 / 밸브 용량" } else { "Aero / Flow Coefficient" },
        esc_html(&aero_or_cv_val),
        sum.aero_force_n[0],
        sum.projected_area_m2,
        if ko { "체적 유량 / 질량 보존" } else { "Flow Rate & Mass Balance" },
        vol_cmh,
        sum.inlet_mass_flow_kg_s.max(sum.outlet_mass_flow_kg_s),
        if ko { "보존오차" } else { "Mass err" },
        sum.mass_balance_err_pct,
        thermal_or_iaq_title,
        esc_html(&thermal_or_iaq_val),
        if ko { "평균 공기연령" } else { "Mean air age" },
        sum.mean_air_age_s,
        if ko { "레이놀즈수 & 벽면 해상도" } else { "Reynolds & Wall Resolution" },
        sum.reynolds_number,
        sum.mean_y_plus,
        sum.max_wss_pa,
    );

    // Optional A/B Baseline Delta Table
    if let Some(base) = baseline {
        let _ = writeln!(
            html,
            "  <h2>{}</h2>",
            if ko {
                "설계 변경 전·후(A/B) 정량 비교"
            } else {
                "Baseline vs. Current Design (A/B Comparison)"
            }
        );
        let _ = writeln!(
            html,
            "  <table><thead><tr><th>{}</th><th class=\"num\">Baseline (A)</th><th class=\"num\">Current (B)</th><th class=\"num\">Δ</th></tr></thead><tbody>",
            if ko { "핵심 지표" } else { "Metric" }
        );
        let rows = [
            (
                if ko { "정압 강하 ΔP (Pa)" } else { "Pressure Drop ΔP (Pa)" },
                base.pressure_drop_pa,
                sum.pressure_drop_pa,
            ),
            (
                if ko { "최대 유속 (m/s)" } else { "Peak Velocity (m/s)" },
                base.max_velocity_m_s,
                sum.max_velocity_m_s,
            ),
            (
                if ko { "항력 계수 Cd" } else { "Drag Coefficient Cd" },
                base.drag_coeff_cd,
                sum.drag_coeff_cd,
            ),
            (
                if ko { "사각지대 비율 (%)" } else { "Dead-Zone (%)" },
                base.dead_zone_pct,
                sum.dead_zone_pct,
            ),
            (
                if ko { "최고 온도 (°C)" } else { "Peak Temp (°C)" },
                base.max_temp_c,
                sum.max_temp_c,
            ),
        ];
        for (lbl, va, vb) in rows {
            let diff = vb - va;
            let pct = if va.abs() > 1e-4 {
                format!(" ({:+.1}%)", diff / va.abs() * 100.0)
            } else {
                String::new()
            };
            let _ = writeln!(
                html,
                "    <tr><td>{}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:+.2}{}</td></tr>",
                esc_html(lbl),
                va,
                vb,
                diff,
                pct
            );
        }
        let _ = writeln!(html, "  </tbody></table>");
    }

    // Embedded 2x2 3D Studio Renders
    if !renders_b64_png.is_empty() {
        let _ = writeln!(
            html,
            "  <h2>{}</h2>\n  <div class=\"gallery\">",
            if ko {
                "3D 유동/압력/온도 스튜디오 시각화"
            } else {
                "3D Studio Flow & Thermal Visualizations"
            }
        );
        for (cap, b64) in renders_b64_png.iter().take(4) {
            let src = if b64.starts_with("data:image") {
                b64.clone()
            } else {
                format!("data:image/png;base64,{b64}")
            };
            let _ = writeln!(
                html,
                r#"    <div class="shot"><img src="{src}" alt="{}"><div class="shot-cap">{}</div></div>"#,
                esc_html(cap),
                esc_html(cap)
            );
        }
        let _ = writeln!(html, "  </div>");
    }

    // Top-3 3D Bottleneck Diagnostic Pins & Actionable Engineering Advice
    let _ = writeln!(
        html,
        "  <h2>{}</h2>",
        if ko {
            "핵심 3D 병목 위치 진단 및 설계 개선 권고"
        } else {
            "Top 3D Bottleneck Diagnostics & Design Recommendations"
        }
    );
    if !sum.bottlenecks.is_empty() {
        let _ = writeln!(html, "  <div class=\"pin-list\">");
        for (idx, pin) in sum.bottlenecks.iter().enumerate() {
            let _ = writeln!(
                html,
                r#"    <div class="pin-item">
      <div class="pin-head">
        <span>#{} {} — {}</span>
        <span class="pin-coord">XYZ = ({:.3}, {:.3}, {:.3}) m · {:.0}%</span>
      </div>
      <div>💡 {}</div>
    </div>"#,
                idx + 1,
                esc_html(pin.kind.badge(ko)),
                esc_html(if ko { &pin.title_ko } else { &pin.title_en }),
                pin.position[0],
                pin.position[1],
                pin.position[2],
                pin.severity_pct,
                esc_html(if ko { &pin.fix_ko } else { &pin.fix_en })
            );
        }
        let _ = writeln!(html, "  </div>");
    }
    let _ = writeln!(html, "  <ul>");
    let tips = if ko { &sum.advice_ko } else { &sum.advice_en };
    for tip in tips {
        let _ = writeln!(html, "    <li>{}</li>", esc_html(tip));
    }
    let _ = writeln!(html, "  </ul>");
    let _ = writeln!(
        html,
        r#"  <div class="footer"><span>KFlow 3D CFD Executive Summary</span><span>Page 1 / 2</span></div>
</div>"#
    );

    // ==================== PAGE 2: TECHNICAL CFD APPENDIX ====================
    let _ = write!(
        html,
        r#"
<div class="sheet page-break">
  <div class="header">
    <div>
      <div class="brand-tag">Technical Verification Appendix</div>
      <h1>{}</h1>
      <div class="meta-line">{}</div>
    </div>
    <div class="stamp">
      <div class="stamp-grade">{}</div>
      <div class="stamp-sub">{}</div>
    </div>
  </div>
"#,
        if ko {
            format!("기술 검증 부록 — {name}")
        } else {
            format!("Technical CFD Appendix — {name}")
        },
        if ko {
            "지배 방정식, 경계조건 명세, 수렴 이력·FFT 스펙트럼, 6자유도(6-DOF) 하중/열저항 및 다중 출구 유량 분배표"
        } else {
            "Governing equations, boundary specifications, convergence & FFT plots, 6-DOF loads/CHT & multi-outlet flow balance"
        },
        if sum.precision_tier_label.is_empty() {
            "RR-LBM D3Q19"
        } else {
            &sum.precision_tier_label
        },
        esc_html(&sum.grid_quality_en),
    );

    // 1. Governing Physics & Boundary Spec Table
    let d_size = project.domain.size();
    let solver_desc = if project.domain.precision_mode.is_d3q27_cumulant() {
        "D3Q27 Parametrized Cumulant LBM (Geier et al. 2015 · FP32)"
    } else {
        "D3Q19 3rd-Order Recursive-Regularized LBM (Malaspinas 2015 · FP16S)"
    };
    let _ = writeln!(
        html,
        "  <h2>{}</h2>\n  <table><tbody>",
        if ko {
            "1. 수치해석 지배 모델 및 6면 경계조건 명세"
        } else {
            "1. Numerical Solver Models & Domain Boundary Conditions"
        }
    );
    let _ = writeln!(
        html,
        "    <tr><th>{}</th><td>{} · Turbulence: `{:?}` · Wall: 2nd-Order Quadratic Bouzidi (`link_q` + `cut_links`) + Werner-Wengle · Latt-Chopard Non-Eq BCs + Sponge (`{} cells`)</td></tr>",
        if ko { "유체 운동량 솔버" } else { "Momentum & LES Solver" },
        solver_desc,
        project.domain.turbulence,
        project.domain.outlet_sponge_cells
    );
    let _ = writeln!(
        html,
        "    <tr><th>{}</th><td>Domain `{:.3} × {:.3} × {:.3} m` · Thermal CHT: `{}` (T_amb = {:.1}°C, Kader T⁺ + Radiation `{}` + ν(T)/k(T) `{}`) · VOF: `{}` · Species/CO₂: `{}`{}</td></tr>",
        if ko { "해석 영역 및 다중물리" } else { "Domain & Multiphysics" },
        d_size[0],
        d_size[1],
        d_size[2],
        if project.domain.thermal_enabled { "ON (2nd-Order TVD + Solid CHT)" } else { "OFF" },
        project.domain.ambient_temp_c,
        if project.domain.thermal_radiation_enabled { "ON" } else { "OFF" },
        if project.domain.temp_dependent_fluid { "ON" } else { "OFF" },
        if project.domain.multiphase_vof { "ON (THINC β=2.3)" } else { "OFF" },
        if project.domain.species_enabled { "ON (TVD)" } else { "OFF" },
        if sum.mrf_torque_nm > 1e-5 {
            format!(" · MRF Rotor Torque `{:.4} N·m` (`{:.2} W`)", sum.mrf_torque_nm, sum.mrf_shaft_power_w)
        } else {
            String::new()
        },
    );
    let mut bc_desc = String::new();
    for fid in FaceId::ALL {
        if !bc_desc.is_empty() {
            bc_desc.push_str(" · ");
        }
        let _ = write!(
            bc_desc,
            "{}: {}",
            fid.short_label(),
            project.domain.boundaries.get(fid).kind_label(ko)
        );
    }
    let _ = writeln!(
        html,
        "    <tr><th>{}</th><td>{}</td></tr>\n  </tbody></table>",
        if ko { "6면 경계조건" } else { "6-Face Boundaries" },
        esc_html(&bc_desc)
    );

    // 2. Inline SVG Convergence & Probe History Charts
    let _ = writeln!(
        html,
        "  <h2>{}</h2>\n  <div class=\"charts-row\">",
        if ko {
            "2. 수렴 잔차(Residual) 및 가상 프로브 시간 이력"
        } else {
            "2. Convergence Residual & Virtual Probe Time-History"
        }
    );
    html.push_str(&render_residual_svg(history, ko));
    html.push_str(&render_probe_or_dp_svg(project, history, probe_history, ko));
    let _ = writeln!(html, "  </div>");

    // 3. 6-DOF Part Forces, Moments, CoP & CHT Thermal Table
    if !sum.part_summaries.is_empty() {
        let _ = writeln!(
            html,
            "  <h2>{}</h2>\n  <table><thead><tr><th>{}</th><th class=\"num\">Area (m²)</th><th class=\"num\">Fx, Fy, Fz (N)</th><th class=\"num\">Mx, My, Mz (N·m)</th><th class=\"num\">CoP (m)</th><th class=\"num\">T_max / R_th</th></tr></thead><tbody>",
            if ko {
                "3. 부품별 6자유도(6-DOF) 유체 하중·모멘트 및 CHT 열저항"
            } else {
                "3. Per-Part 6-DOF Forces, Moments, Center of Pressure & CHT Thermal Resistance"
            },
            if ko { "부품명" } else { "Part Name" }
        );
        for p in &sum.part_summaries {
            let th_col = if project.domain.thermal_enabled {
                if p.power_watts > 0.01 {
                    format!(
                        "{:.1}°C ({:.1}W, {:.2}°C/W)",
                        p.max_temp_c, p.power_watts, p.thermal_resistance_c_w
                    )
                } else {
                    format!("{:.1}°C", p.max_temp_c)
                }
            } else {
                "—".into()
            };
            let _ = writeln!(
                html,
                "    <tr><td>{}</td><td class=\"num\">{:.4}</td><td class=\"num\">({:.3}, {:.3}, {:.3})</td><td class=\"num\">({:.3}, {:.3}, {:.3})</td><td class=\"num\">({:.3}, {:.3}, {:.3})</td><td class=\"num\">{}</td></tr>",
                esc_html(&display_name(&p.name, ko)),
                p.wetted_area_m2,
                p.force_n[0],
                p.force_n[1],
                p.force_n[2],
                p.moment_nm[0],
                p.moment_nm[1],
                p.moment_nm[2],
                p.center_of_pressure[0],
                p.center_of_pressure[1],
                p.center_of_pressure[2],
                esc_html(&th_col),
            );
        }
        let _ = writeln!(html, "  </tbody></table>");
    }

    // 4. Multi-Outlet Flow Split Table
    if !sum.outlet_splits.is_empty() {
        let _ = writeln!(
            html,
            "  <h2>{}</h2>\n  <table><thead><tr><th>{}</th><th class=\"num\">Share (%)</th><th class=\"num\">CMH (m³/h)</th><th class=\"num\">L/min</th><th class=\"num\">kg/s</th><th class=\"num\">p_mean (Pa)</th></tr></thead><tbody>",
            if ko {
                "4. 다중 출구(Multi-Outlet) 유량 분배 및 압력 균형"
            } else {
                "4. Multi-Outlet Flow Distribution & Pressure Balance"
            },
            if ko { "출구 / 포트" } else { "Outlet / Port" }
        );
        for o in &sum.outlet_splits {
            let _ = writeln!(
                html,
                "    <tr><td>{}</td><td class=\"num\">{:.1}%</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.2}</td><td class=\"num\">{:.5}</td><td class=\"num\">{:.2}</td></tr>",
                esc_html(&o.label),
                o.share_pct,
                o.flow_cmh,
                o.flow_lpm,
                o.mass_flow_kg_s,
                o.mean_pressure_pa
            );
        }
        let _ = writeln!(html, "  </tbody></table>");
    }

    // 5. Engineering QA Sign-Off Checklist
    let _ = writeln!(
        html,
        "  <h2>{}</h2>\n  <table><tbody>",
        if ko {
            "5. 엔지니어링 품질 보증(QA Sign-Off) 자동 검증 체크리스트"
        } else {
            "5. Engineering QA Sign-Off Verification Checklist"
        }
    );
    let checks = if ko {
        &sum.sign_off.checks_ko
    } else {
        &sum.sign_off.checks_en
    };
    for (ok, msg) in checks {
        let badge = if *ok {
            r#"<span class="check-ok">✔ PASS</span>"#
        } else {
            r#"<span class="check-warn">⚠ CHECK</span>"#
        };
        let _ = writeln!(
            html,
            "    <tr><td style=\"width:95px;\">{badge}</td><td>{}</td></tr>",
            esc_html(msg)
        );
    }
    let _ = writeln!(html, "  </tbody></table>");

    let disclaimer = if ko {
        "면책 고지: 본 수치해석(CFD) 보고서는 설계 최적화 및 공학적 의사결정 지원을 위해 생성되었으며, 법적 인허가·최종 안전 인증 시에는 책임 기술자의 검토 및 실측 검증을 병행하시기 바랍니다."
    } else {
        "Disclaimer: This numerical CFD report supports engineering design optimization and contract review. Final statutory safety certification should be verified by a licensed professional engineer."
    };
    let _ = writeln!(
        html,
        r#"  <div style="font-size:11px; color:#64748b; margin-top:10px;">{}</div>
  <div class="footer"><span>KFlow Technical CFD Appendix</span><span>Page 2 / 2</span></div>
</div>
</body>
</html>"#,
        esc_html(disclaimer)
    );

    html
}

fn render_residual_svg(history: &[ResidualPoint], ko: bool) -> String {
    let title = if ko {
        "속도 수렴 잔차 log₁₀(Residual)"
    } else {
        "Velocity Residual log₁₀(||Δu||/||u||)"
    };
    if history.len() < 2 {
        return format!(
            r#"<div class="chart-box"><div style="font-weight:700;font-size:12px;margin-bottom:6px;">{title}</div><div style="color:#64748b;font-size:11px;">No history recorded</div></div>"#
        );
    }
    let (w, h, pad_l, pad_r, pad_t, pad_b) = (420.0f32, 165.0f32, 42.0f32, 14.0f32, 14.0f32, 26.0f32);
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;
    let s_min = history.first().map(|p| p.step).unwrap_or(0) as f32;
    let s_max = (history.last().map(|p| p.step).unwrap_or(1) as f32).max(s_min + 1.0);

    let logs: Vec<f32> = history
        .iter()
        .map(|p| p.velocity_residual.max(1e-6).log10())
        .collect();
    let y_min = logs.iter().copied().fold(-5.0f32, f32::min).floor();
    let y_max = logs.iter().copied().fold(-1.0f32, f32::max).ceil().max(y_min + 1.0);

    let mut poly = String::new();
    for (pt, &ly) in history.iter().zip(logs.iter()) {
        let tx = (pt.step as f32 - s_min) / (s_max - s_min);
        let ty = (ly - y_min) / (y_max - y_min);
        let x = pad_l + tx * pw;
        let y = pad_t + (1.0 - ty.clamp(0.0, 1.0)) * ph;
        let _ = write!(poly, "{x:.1},{y:.1} ");
    }

    format!(
        r##"<div class="chart-box">
  <div style="font-weight:700;font-size:12px;margin-bottom:4px;">{title}</div>
  <svg viewBox="0 0 {w} {h}" width="100%" height="150">
    <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
    <polyline fill="none" stroke="#0284c7" stroke-width="2" points="{poly}"/>
    <text x="6" y="{:.1}" font-size="10" fill="#475569">10^{:.0}</text>
    <text x="6" y="{:.1}" font-size="10" fill="#475569">10^{:.0}</text>
    <text x="{pad_l}" y="{:.1}" font-size="10" fill="#475569">{:.0}</text>
    <text x="{:.1}" y="{:.1}" font-size="10" fill="#475569" text-anchor="end">{:.0} steps</text>
  </svg>
</div>"##,
        pad_t + 10.0,
        y_max,
        pad_t + ph,
        y_min,
        h - 6.0,
        s_min,
        w - pad_r,
        h - 6.0,
        s_max
    )
}

fn render_probe_or_dp_svg(
    project: &Project,
    history: &[ResidualPoint],
    probe_history: &[ProbeHistoryPoint],
    ko: bool,
) -> String {
    let (w, h, pad_l, pad_r, pad_t, pad_b) = (420.0f32, 165.0f32, 44.0f32, 14.0f32, 14.0f32, 26.0f32);
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;

    if probe_history.len() >= 2 && !project.probes.is_empty() {
        let title = if ko {
            "가상 프로브 유속 이력 |u|(t) [m/s]"
        } else {
            "Virtual Flow Probe |u|(t) [m/s]"
        };
        let t_min = probe_history.first().map(|p| p.step).unwrap_or(0) as f32;
        let t_max = (probe_history.last().map(|p| p.step).unwrap_or(1) as f32).max(t_min + 1.0);
        let mut v_max = 0.1f32;
        for pt in probe_history {
            for &(_, v) in &pt.readings {
                v_max = v_max.max(v);
            }
        }
        let colors = ["#059669", "#dc2626", "#7c3aed", "#d97706"];
        let mut lines_svg = String::new();
        for (pi, probe) in project.probes.iter().take(4).enumerate() {
            let mut poly = String::new();
            for pt in probe_history {
                if let Some(&(_, v)) = pt.readings.iter().find(|(id, _)| *id == probe.id) {
                    let tx = (pt.step as f32 - t_min) / (t_max - t_min);
                    let ty = (v / v_max).clamp(0.0, 1.0);
                    let x = pad_l + tx * pw;
                    let y = pad_t + (1.0 - ty) * ph;
                    let _ = write!(poly, "{x:.1},{y:.1} ");
                }
            }
            if !poly.is_empty() {
                let col = colors[pi % colors.len()];
                let _ = writeln!(
                    lines_svg,
                    r##"<polyline fill="none" stroke="{col}" stroke-width="1.8" points="{poly}"/>"##
                );
            }
        }
        return format!(
            r##"<div class="chart-box">
  <div style="font-weight:700;font-size:12px;margin-bottom:4px;">{title}</div>
  <svg viewBox="0 0 {w} {h}" width="100%" height="150">
    <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
    {lines_svg}
    <text x="4" y="{:.1}" font-size="10" fill="#475569">{:.2}</text>
    <text x="4" y="{:.1}" font-size="10" fill="#475569">0.0</text>
    <text x="{:.1}" y="{:.1}" font-size="10" fill="#475569" text-anchor="end">{:.0} steps</text>
  </svg>
</div>"##,
            pad_t + 10.0,
            v_max,
            pad_t + ph,
            w - pad_r,
            h - 6.0,
            t_max
        );
    }

    let title = if ko {
        "정압 강하 수렴 추이 ΔP(step) [Pa]"
    } else {
        "Pressure Drop Evolution ΔP(step) [Pa]"
    };
    if history.len() < 2 {
        return format!(
            r##"<div class="chart-box"><div style="font-weight:700;font-size:12px;margin-bottom:6px;">{title}</div><div style="color:#64748b;font-size:11px;">No history recorded</div></div>"##
        );
    }
    let s_min = history.first().map(|p| p.step).unwrap_or(0) as f32;
    let s_max = (history.last().map(|p| p.step).unwrap_or(1) as f32).max(s_min + 1.0);
    let dp_max = history
        .iter()
        .map(|p| p.pressure_drop_pa)
        .fold(1.0f32, f32::max);
    let mut poly = String::new();
    for pt in history {
        let tx = (pt.step as f32 - s_min) / (s_max - s_min);
        let ty = (pt.pressure_drop_pa / dp_max).clamp(0.0, 1.0);
        let x = pad_l + tx * pw;
        let y = pad_t + (1.0 - ty) * ph;
        let _ = write!(poly, "{x:.1},{y:.1} ");
    }
    format!(
        r##"<div class="chart-box">
  <div style="font-weight:700;font-size:12px;margin-bottom:4px;">{title}</div>
  <svg viewBox="0 0 {w} {h}" width="100%" height="150">
    <rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>
    <polyline fill="none" stroke="#ea580c" stroke-width="2" points="{poly}"/>
    <text x="4" y="{:.1}" font-size="10" fill="#475569">{:.1}</text>
    <text x="4" y="{:.1}" font-size="10" fill="#475569">0</text>
    <text x="{:.1}" y="{:.1}" font-size="10" fill="#475569" text-anchor="end">{:.0} steps</text>
  </svg>
</div>"##,
        pad_t + 10.0,
        dp_max,
        pad_t + ph,
        w - pad_r,
        h - 6.0,
        s_max
    )
}

/// Encodes raw PNG bytes into a standard Base64 string for embedding in `export_client_html_report`.
pub fn encode_png_base64(png_bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(png_bytes)
}

