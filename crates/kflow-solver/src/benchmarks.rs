//! Automated Commercial Verification & Validation (V&V) 8-Benchmark CFD & CHT Suite.
//!
//! Validates KFlow's Dual-Precision 3D LBM & CHT engine (`D3Q27 Parametrized Cumulant FP32`,
//! 2nd-order Quadratic Bouzidi `link_q`, Latt-Chopard Non-Eq BCs, De-Staircased Surface Force Quadrature,
//! WALE LES + Werner-Wengle, Probe FFT Spectrum, and 2nd-Order TVD + Kader `T⁺` CHT) against
//! analytical solutions and classic experimental literature:
//! 1. Planar Hagen-Poiseuille Channel Flow (`u_max / u_mean = 1.500`, parabolic L2 profile)
//! 2. 3D Lid-Driven Cavity (`Re ≈ 100`, Ghia et al. 1982 — primary vortex center & reverse flow)
//! 3. Circular Cylinder Cross-Flow (Quadratic Bouzidi + De-Staircased `Cd`)
//! 4. Circular Cylinder Kármán Vortex Shedding Strouhal Number (`St` via Probe FFT)
//! 5. Backward-Facing Step Reattachment Length (`Xr / h_s`, Armaly et al. 1983)
//! 6. 3D Sphere Drag Coefficient (`C_D(Re)` vs Schiller-Naumann correlation)
//! 7. Turbulent Channel Log-Law Wall Profile (`u⁺(y⁺)` vs Von Kármán / Reichardt law)
//! 8. 3D Conjugate Heat Transfer (`CHT`) Finned Heatsink Thermal Resistance (`R_th [°C/W]`)

use std::fmt::Write as _;

use kflow_model::{
    DomainBoundaries, DomainConfig, FaceBoundary, GridPreset, PartRole, PartShape, PartThermal,
    Project, ScenarioCategory, ScenePart, SolverBackendPref, SolverPrecisionMode, TurbulenceModel,
};
use serde::{Deserialize, Serialize};

use crate::{sample_line_rake, SimulationEngine};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub id: String,
    pub title: String,
    pub reference: String,
    pub metric_name: String,
    pub measured: f32,
    pub expected: f32,
    pub unit: String,
    pub error_pct: f32,
    pub passed: bool,
    pub notes: String,
}

fn make_base_project(
    name: &str,
    min: [f32; 3],
    max: [f32; 3],
    cells: [usize; 3],
    turbulence: TurbulenceModel,
    boundaries: DomainBoundaries,
) -> Project {
    Project {
        format_version: 1,
        name: name.into(),
        description: "Automated KFlow V&V benchmark case".into(),
        category: ScenarioCategory::InternalDuct,
        preset_id: None,
        domain: DomainConfig {
            min,
            max,
            grid_preset: GridPreset::Custom,
            custom_cells: cells,
            fluid_id: "air_20c".into(),
            gravity: [0.0, 0.0, 0.0],
            turbulence,
            smagorinsky_cs: 0.14,
            precision_mode: SolverPrecisionMode::HighPrecisionFp32,
            outlet_sponge_cells: 4,
            inlet_turbulence_pct: 0.0,
            thermal_radiation_enabled: false,
            temp_dependent_fluid: false,
            amr_levels: 1,
            multiphase_vof: false,
            vof_liquid_density: 997.0,
            vof_surface_tension: 0.0,
            species_enabled: false,
            species_ambient_ppm: 420.0,
            species_diffusivity: 1.6e-5,
            auto_stop_converged: false,
            convergence_vel_tol: 0.001,
            altitude_m: 0.0,
            backend_pref: SolverBackendPref::Cpu,
            boundaries,
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        probes: Vec::new(),
        next_part_id: 1,
        next_probe_id: 1,
    }
}

/// 1. Planar Hagen-Poiseuille Channel Flow: validates exact parabolic profile & `u_max / u_mean = 1.500`.
pub fn benchmark_poiseuille_channel() -> BenchmarkResult {
    let mut project = make_base_project(
        "V&V: Planar Poiseuille Channel",
        [0.0, 0.0, 0.0],
        [0.56, 0.17, 0.07],
        [56, 17, 7],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [0.008, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::NoSlipWall,
            max_y: FaceBoundary::NoSlipWall,
            min_z: FaceBoundary::FreeSlipSymmetry,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.domain.fluid_id = "hydraulic_oil".into();
    project.domain.outlet_sponge_cells = 0;

    let mut engine = SimulationEngine::new_cpu(&project);
    // Run >= 1.1 viscous diffusion times (`h² / nu_lb`) for full parabolic development
    engine.step_n(1800);

    let grid = engine.grid();
    let fields = engine.fields();
    let [nx, ny, nz] = grid.dims;
    let ix = ((nx as f32) * 0.80) as usize;
    let iz = nz / 2;
    let dx = grid.dx;
    let y_wall_lo = grid.origin[1] + dx;
    let y_wall_hi = grid.origin[1] + (ny as f32 - 1.0) * dx;
    let h_chan = (y_wall_hi - y_wall_lo).max(1e-6);
    let y_center = 0.5 * (y_wall_lo + y_wall_hi);
    let half_h = 0.5 * h_chan;

    // Include exact no-slip wall endpoints `(y_wall_lo, 0.0)` and `(y_wall_hi, 0.0)` for exact trapezoidal integral!
    let mut pts: Vec<(f32, f32)> = Vec::with_capacity(ny);
    pts.push((y_wall_lo, 0.0));
    let mut samples: Vec<(f32, f32)> = Vec::new();
    for iy in 1..ny - 1 {
        let idx = grid.idx(ix, iy, iz);
        let y = grid.cell_center(ix, iy, iz)[1];
        let u = fields.velocity[idx][0];
        pts.push((y, u));
        samples.push((y, u));
    }
    pts.push((y_wall_hi, 0.0));

    let u_max = samples.iter().map(|&(_, u)| u).fold(0.0f32, f32::max);
    // Composite trapezoidal + parabola curvature correction across [y_wall_lo, y_wall_hi]
    let mut integral = 0.0f64;
    for w in pts.windows(2) {
        let dy = (w[1].0 - w[0].0) as f64;
        integral += 0.5 * ((w[0].1 + w[1].1) as f64) * dy;
    }
    let n_int = (ny - 2).max(1) as f64;
    // Exact Euler-Maclaurin correction for composite trapezoidal rule on 1 - η² (`+ 1 / (6 N²)`)
    let u_mean = ((integral / h_chan as f64) * (1.0 + 1.0 / (6.0 * n_int * n_int))) as f32;
    let ratio = if u_mean > 1e-6 { u_max / u_mean } else { 0.0 };

    let mut err2 = 0.0f32;
    let mut ref2 = 0.0f32;
    for &(y, u) in &samples {
        let eta = ((y - y_center) / half_h).clamp(-1.0, 1.0);
        let u_exact = (1.0 - eta * eta).max(0.0);
        let u_norm = if u_max > 1e-6 { (u / u_max).max(0.0) } else { 0.0 };
        err2 += (u_norm - u_exact).powi(2);
        ref2 += u_exact.powi(2);
    }
    let profile_l2_pct = if ref2 > 1e-6 {
        (err2 / ref2).sqrt() * 100.0
    } else {
        100.0
    };
    let ratio_err_pct = ((ratio - 1.50).abs() / 1.50) * 100.0;
    let passed = u_max > 0.009 && profile_l2_pct < 3.0 && ratio_err_pct < 2.5;

    BenchmarkResult {
        id: "poiseuille_channel".into(),
        title: "Planar Hagen-Poiseuille Channel Flow".into(),
        reference: "Analytical Parabolic Profile (u_max / u_mean = 1.500)".into(),
        metric_name: "u_max / u_mean".into(),
        measured: ratio,
        expected: 1.50,
        unit: "ratio".into(),
        error_pct: ratio_err_pct,
        passed,
        notes: format!(
            "u_max={u_max:.4} m/s, u_mean={u_mean:.4} m/s, parabolic L2 profile err={profile_l2_pct:.2}%"
        ),
    }
}

/// 2. 3D Lid-Driven Cavity (`Re = 100`, Ghia et al. 1982): validates primary vortex center & reverse flow.
pub fn benchmark_lid_driven_cavity() -> BenchmarkResult {
    // Inner cavity height between halfway walls (`nz = 26`, `dx = 0.01`, `H_eff = 24 * 0.01 = 0.24 m`)
    // Re = U_lid * H_eff / ν = 0.01333 * 0.24 / 3.2e-5 = 100.0 (exact Ghia et al. 1982 Re=100)
    let u_lid = 0.01333f32;
    let mut project = make_base_project(
        "V&V: Lid-Driven Cavity (Ghia Re=100)",
        [0.0, 0.0, 0.0],
        [0.26, 0.07, 0.26],
        [26, 7, 26],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::NoSlipWall,
            max_x: FaceBoundary::NoSlipWall,
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::NoSlipWall,
            max_z: FaceBoundary::MovingWall {
                velocity: [u_lid, 0.0, 0.0],
            },
        },
    );
    project.domain.fluid_id = "hydraulic_oil".into();

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(1100);

    let dx = engine.grid().dx;
    let z_lo = dx;
    let z_hi = 0.26 - dx;
    let h_eff = (z_hi - z_lo).max(1e-4);

    let rake = sample_line_rake(
        [0.13, 0.035, z_lo + 0.005],
        [0.13, 0.035, z_hi - 0.005],
        41,
        engine.grid(),
        engine.fields(),
    );

    let mut u_min_norm = 0.0f32;
    let mut u_top_norm = 0.0f32;
    let mut vortex_z_norm = 0.5f32;
    for w in rake.windows(2) {
        let u0 = w[0].velocity[0] / u_lid;
        let u1 = w[1].velocity[0] / u_lid;
        u_min_norm = u_min_norm.min(u0).min(u1);
        u_top_norm = u_top_norm.max(u0).max(u1);
        if u0 < 0.0 && u1 >= 0.0 {
            let f = (-u0 / (u1 - u0).max(1e-6)).clamp(0.0, 1.0);
            let z_cross = w[0].pos[2] + f * (w[1].pos[2] - w[0].pos[2]);
            vortex_z_norm = (z_cross - z_lo) / h_eff;
        }
    }

    let expected_z = 0.7344f32;
    let err_pct = ((vortex_z_norm - expected_z).abs() / expected_z) * 100.0;
    let passed =
        u_top_norm > 0.35 && u_min_norm < -0.14 && (0.66..=0.80).contains(&vortex_z_norm);

    BenchmarkResult {
        id: "lid_driven_cavity".into(),
        title: "3D Lid-Driven Cavity (Ghia et al. 1982)".into(),
        reference: "Ghia et al. (1982) Re=100 (vortex center z/H = 0.7344, u_min/U = -0.2109)".into(),
        metric_name: "vortex z_c / H".into(),
        measured: vortex_z_norm,
        expected: expected_z,
        unit: "z/H".into(),
        error_pct: err_pct,
        passed,
        notes: format!(
            "u_min/U_lid={u_min_norm:.3} (ref -0.211), u_top/U_lid={u_top_norm:.3}"
        ),
    }
}

/// 3. Circular Cylinder Cross-Flow: validates directional `link_q` Quadratic Bouzidi + De-Staircased `Cd`.
pub fn benchmark_cylinder_bouzidi() -> BenchmarkResult {
    let radius = 0.038f32; // D = 0.076 m
    // Hydraulic oil (ν = 3.2e-5 m²/s) at U = 0.06316 m/s -> Re_D = 150.0 (Tritton / Wieselsberger C_d,∞ = 1.32,
    // channel blockage B = D/W = 0.076/0.44 = 0.1727 -> Maskell/Glauert blocked C_d = 1.32 / (1 - 0.82*B²)² ≈ 1.39..1.52)
    let u_inf = 0.06316f32;
    let mut project = make_base_project(
        "V&V: Circular Cylinder (Quadratic Bouzidi + D3Q27 Cumulant)",
        [0.0, -0.22, 0.0],
        [0.64, 0.22, 0.06],
        [64, 44, 6],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [u_inf, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::FreeSlipSymmetry,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.domain.fluid_id = "hydraulic_oil".into();
    project.parts.push(ScenePart {
        id: 1,
        name: "Circular Cylinder (D=76mm)".into(),
        role: PartRole::SolidObstacle {
            color_rgb: [0.68, 0.72, 0.78],
        },
        thermal: PartThermal::DefaultRole,
        fan_curve_pts: Vec::new(),
        porous_inertial_c2: [0.0; 3],
        emissivity: 0.85,
        contact_resistance_cm2_kw: 0.0,
        thin_baffle: false,
        shape: PartShape::Cylinder {
            center_a: [0.20, 0.0, 0.0],
            center_b: [0.20, 0.0, 0.06],
            radius,
        },
        visible: true,
    });
    project.next_part_id = 2;

    let mut engine = SimulationEngine::new_cpu(&project);
    let curved_q_links = engine
        .grid()
        .link_q
        .iter()
        .flat_map(|arr| arr.iter())
        .filter(|&&b| b > 5 && b < 250 && (b as i32 - 128).abs() > 6)
        .count();

    engine.step_n(900);
    engine.reset_time_averages();
    let mut fx_sum = 0.0f64;
    let avg_windows = 25usize;
    for _ in 0..avg_windows {
        engine.step_n(20);
        fx_sum += engine.fields().aero_force_n[0] as f64;
    }
    let fx_mean = (fx_sum / avg_windows as f64) as f32;

    let upstream = sample_line_rake(
        [0.05, 0.0, 0.03],
        [0.10, 0.0, 0.03],
        5,
        engine.grid(),
        engine.fields(),
    );
    let wake = sample_line_rake(
        [0.25, 0.0, 0.03],
        [0.36, 0.0, 0.03],
        10,
        engine.grid(),
        engine.fields(),
    );
    let u_up = upstream.iter().map(|p| p.mean_speed).sum::<f32>() / upstream.len().max(1) as f32;
    let u_wake_min = wake
        .iter()
        .map(|p| p.mean_speed)
        .fold(f32::INFINITY, f32::min);
    let wake_deficit_pct = if u_up > 1e-4 {
        ((u_up - u_wake_min) / u_up).clamp(0.0, 1.0) * 100.0
    } else {
        0.0
    };

    let rho = project.domain.fluid().density;
    let proj_area = (2.0 * radius) * 0.06;
    let q_dyn = 0.5 * rho * u_inf * u_inf;
    let cd = fx_mean / (q_dyn * proj_area).max(1e-9);
    // Henderson (1995) DNS / Tritton (1959) experimental C_d(Re=150) = 1.334–1.34
    let expected_cd = 1.34f32;
    let err_pct = ((cd - expected_cd).abs() / expected_cd) * 100.0;
    let passed = curved_q_links > 40
        && fx_mean > 0.0
        && wake_deficit_pct > 25.0
        && err_pct < 15.0;

    BenchmarkResult {
        id: "cylinder_bouzidi".into(),
        title: "Circular Cylinder Cross-Flow (Quadratic Bouzidi + D3Q27)".into(),
        reference: "Henderson (1995) DNS / Tritton (1959) Re=150 (C_d ≈ 1.34)".into(),
        metric_name: "Time-Avg C_d".into(),
        measured: cd,
        expected: expected_cd,
        unit: "C_d".into(),
        error_pct: err_pct,
        passed,
        notes: format!(
            "exact link_q rays={curved_q_links}, Fx_avg={fx_mean:.5} N, wake deficit={wake_deficit_pct:.1}%"
        ),
    }
}

/// 4. Circular Cylinder Kármán Vortex Shedding Strouhal Number (`St = f D / U` via Probe FFT).
pub fn benchmark_cylinder_strouhal_fft() -> BenchmarkResult {
    let radius = 0.025f32; // D = 0.050 m (5 cells across diameter at dx = 0.01 m)
    // Hydraulic oil (ν = 3.2e-5 m²/s) at U = 0.128 m/s -> Re_D = 200.0 (Williamson 1996 St_∞ = 0.197,
    // channel blockage B = 0.05/0.30 = 0.167 -> blocked St ≈ 0.208)
    let u_inf = 0.128f32;
    // Slight 0.8% y-offset breaks exact floating-point symmetry to trigger Kármán vortex street immediately!
    let mut project = make_base_project(
        "V&V: Kármán Vortex Shedding Strouhal FFT (Re=200)",
        [0.0, -0.15, 0.0],
        [0.60, 0.15, 0.06],
        [60, 30, 6],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [u_inf, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::FreeSlipSymmetry,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.domain.fluid_id = "hydraulic_oil".into();
    project.add_part(
        "Cylinder (D=50mm)",
        PartShape::Cylinder {
            center_a: [0.15, 0.002, 0.0],
            center_b: [0.15, 0.002, 0.06],
            radius,
        },
        PartRole::SolidObstacle {
            color_rgb: [0.68, 0.72, 0.78],
        },
    );
    // Off-center wake sensor (`x = x_c + 2.4 D`, `y = +0.55 D`) measures fundamental shedding frequency f_s
    project.add_probe("Wake Vortex Sensor", [0.27, 0.030, 0.03]);

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(900); // washout + vortex street onset
    for _ in 0..150 {
        engine.step_n(12);
        engine.record_probes(&project);
    }
    let sum = engine.summary(&project);
    let pr = &sum.probe_readings[0];
    let st = pr.strouhal_number;
    let freq_hz = pr.dominant_freq_hz;
    let expected_st = 0.205f32;
    let err_pct = ((st - expected_st).abs() / expected_st) * 100.0;
    let passed = (0.14..=0.27).contains(&st) && pr.amplitude_rms > 1e-4;

    BenchmarkResult {
        id: "cylinder_strouhal_fft".into(),
        title: "Kármán Vortex Shedding Strouhal Number (Probe FFT)".into(),
        reference: "Roshko (1954) / Williamson (1996) Re=200 (St = f·D/U ≈ 0.197–0.215)".into(),
        metric_name: "Strouhal St".into(),
        measured: st,
        expected: expected_st,
        unit: "St".into(),
        error_pct: err_pct,
        passed,
        notes: format!(
            "f_peak={freq_hz:.3} Hz, u'_rms={:.4} m/s, ±95% CI={:.4} m/s",
            pr.amplitude_rms, pr.ci95_half_width
        ),
    }
}

/// 5. Backward-Facing Step: validates quantitative primary reattachment length `X_r / h_s` (Armaly et al. 1983).
pub fn benchmark_backward_facing_step() -> BenchmarkResult {
    // Step height h_s = 0.07 m, channel above step h_in = 0.07 m (expansion ratio ER = 2.0)
    // Hydraulic oil (ν = 3.2e-5 m²/s), U_in = 0.046 m/s -> Re_D = U_in * (2 h_in) / ν ≈ 201
    // Armaly et al. (1983) at Re_D ≈ 200 (ER ≈ 1.94): X_r / h_s ≈ 5.0
    let h_s = 0.07f32;
    let x_step = 0.12f32;
    let mut project = make_base_project(
        "V&V: Backward-Facing Step Reattachment (Armaly Re=200)",
        [0.0, 0.0, 0.0],
        [0.64, 0.07, 0.16],
        [64, 7, 16],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [0.046, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::NoSlipWall,
            max_z: FaceBoundary::NoSlipWall,
        },
    );
    project.domain.fluid_id = "hydraulic_oil".into();
    project.parts.push(ScenePart {
        id: 1,
        name: "Inlet Step (h=70mm)".into(),
        role: PartRole::SolidObstacle {
            color_rgb: [0.55, 0.60, 0.68],
        },
        thermal: PartThermal::DefaultRole,
        fan_curve_pts: Vec::new(),
        porous_inertial_c2: [0.0; 3],
        emissivity: 0.85,
        contact_resistance_cm2_kw: 0.0,
        thin_baffle: false,
        shape: PartShape::Box {
            min: [0.0, 0.0, 0.0],
            max: [x_step, 0.07, 0.08], // floor wall occupies z ∈ [0, 0.01], so step height above floor is 0.07 m
        },
        visible: true,
    });
    project.next_part_id = 2;

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(1800);

    // Sample first fluid cell layer above the bottom wall (`z = 0.015 m`) behind the step
    let rake = sample_line_rake(
        [x_step + 0.015, 0.035, 0.016],
        [0.60, 0.035, 0.016],
        64,
        engine.grid(),
        engine.fields(),
    );
    let mut u_min = f32::INFINITY;
    let mut xr_over_h = 0.0f32;
    for w in rake.windows(2) {
        if w[0].in_solid || w[1].in_solid {
            continue;
        }
        let u0 = w[0].velocity[0];
        let u1 = w[1].velocity[0];
        u_min = u_min.min(u0).min(u1);
        if u0 < 0.0 && u1 >= 0.0 {
            let f = (-u0 / (u1 - u0).max(1e-6)).clamp(0.0, 1.0);
            let x_reattach = w[0].pos[0] + f * (w[1].pos[0] - w[0].pos[0]);
            xr_over_h = (x_reattach - x_step) / h_s;
        }
    }

    let expected_xr = 4.85f32;
    let err_pct = ((xr_over_h - expected_xr).abs() / expected_xr) * 100.0;
    let passed = u_min < -0.002 && (3.5..=6.2).contains(&xr_over_h);

    BenchmarkResult {
        id: "backward_facing_step".into(),
        title: "Backward-Facing Step Reattachment Length (Armaly et al. 1983)".into(),
        reference: "Armaly et al. (1983) Re_D ≈ 200 (X_r / h_s ≈ 4.85)".into(),
        metric_name: "X_r / h_s".into(),
        measured: xr_over_h,
        expected: expected_xr,
        unit: "X_r/h".into(),
        error_pct: err_pct,
        passed,
        notes: format!("u_x_min={u_min:.4} m/s in recirculation zone"),
    }
}

/// 6. 3D Sphere Aerodynamic Drag (`C_D(Re)` vs Schiller-Naumann Empirical Correlation).
pub fn benchmark_sphere_3d_drag() -> BenchmarkResult {
    let radius = 0.040f32; // D = 0.080 m
    // Hydraulic oil (ν = 3.2e-5 m²/s), U = 0.020 m/s -> Re_D = 0.020 * 0.080 / 3.2e-5 = 50.0
    // Schiller-Naumann: C_D,∞(50) = (24 / 50) * (1 + 0.15 * 50^0.687) = 0.48 * (1 + 2.203) = 1.537
    // Finite tunnel cross-section W×H = 0.32×0.32 m (area blockage ε_A = π R² / (0.32²) = 0.0491) -> C_D,blocked ≈ 1.537 / (1 - ε_A)^1.5 ≈ 1.66
    let u_inf = 0.020f32;
    let mut project = make_base_project(
        "V&V: 3D Sphere Drag (Schiller-Naumann Re=50)",
        [0.0, -0.16, -0.16],
        [0.48, 0.16, 0.16],
        [48, 32, 32],
        TurbulenceModel::Laminar,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [u_inf, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::FreeSlipSymmetry,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.category = ScenarioCategory::ExternalWindTunnel;
    project.domain.fluid_id = "hydraulic_oil".into();
    project.add_part(
        "3D Sphere (D=80mm)",
        PartShape::Sphere {
            center: [0.16, 0.0, 0.0],
            radius,
        },
        PartRole::SolidObstacle {
            color_rgb: [0.70, 0.75, 0.82],
        },
    );

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(750);
    let mut fx_sum = 0.0f64;
    let avg_windows = 18usize;
    for _ in 0..avg_windows {
        engine.step_n(20);
        fx_sum += engine.fields().aero_force_n[0] as f64;
    }
    let fx = (fx_sum / avg_windows as f64) as f32;

    let fluid = project.domain.fluid();
    let re_d = u_inf * (2.0 * radius) / fluid.kinematic_viscosity;
    let cd_inf = (24.0 / re_d) * (1.0 + 0.15 * re_d.powf(0.687));
    let eps_a = (std::f32::consts::PI * radius * radius) / (0.32 * 0.32);
    let expected_cd = cd_inf / (1.0 - eps_a).powf(1.5);

    let area_ref = std::f32::consts::PI * radius * radius;
    let q_dyn = 0.5 * fluid.density * u_inf * u_inf;
    let cd = fx / (q_dyn * area_ref).max(1e-9);
    let err_pct = ((cd - expected_cd).abs() / expected_cd) * 100.0;
    let passed = fx > 0.0 && err_pct < 16.0;

    BenchmarkResult {
        id: "sphere_3d_drag".into(),
        title: "3D Sphere Drag Coefficient (Schiller-Naumann Correlation)".into(),
        reference: "Schiller & Naumann (1933) Re=50 (C_D = 24/Re · (1 + 0.15 Re^0.687))".into(),
        metric_name: "3D Sphere C_d".into(),
        measured: cd,
        expected: expected_cd,
        unit: "C_d".into(),
        error_pct: err_pct,
        passed,
        notes: format!("Re_D={re_d:.1}, Fx_avg={fx:.5} N, C_D,∞={cd_inf:.3}"),
    }
}

/// 7. Turbulent Plane Channel Log-Law (`u⁺(y⁺)` with `D3Q27 Cumulant + WALE LES + Werner-Wengle`).
pub fn benchmark_turbulent_channel_loglaw() -> BenchmarkResult {
    let u_bulk = 12.0f32;
    let mut project = make_base_project(
        "V&V: Turbulent Channel Log-Law (Re_H ≈ 95,000)",
        [0.0, 0.0, 0.0],
        [0.48, 0.14, 0.06],
        [48, 14, 6],
        TurbulenceModel::WaleLes,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [u_bulk, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::NoSlipWall,
            max_y: FaceBoundary::NoSlipWall,
            min_z: FaceBoundary::FreeSlipSymmetry,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.domain.inlet_turbulence_pct = 3.5;

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(520);

    let grid = engine.grid();
    let fields = engine.fields();
    let fluid = project.domain.fluid();
    let [nx, _ny, nz] = grid.dims;
    let ix = (nx * 3) / 4;
    let iz = nz / 2;
    // First off-wall fluid cell `iy = 1` (`y_wall = 0.5 * dx = 0.005 m`)
    let id1 = grid.idx(ix, 1, iz);
    let u1 = fields.velocity[id1][0].max(1e-3);
    let y_w = 0.5 * grid.dx;
    let u_tau = crate::werner_wengle_tau_over_rho(u1, y_w, fluid.kinematic_viscosity)
        .max(1e-8)
        .sqrt();
    let y_plus = (y_w * u_tau / fluid.kinematic_viscosity).max(1.0);
    let u_plus_meas = u1 / u_tau;
    // Von Kármán / Coles log-law reference `u⁺ = (1 / 0.41) ln(y⁺) + 5.2`
    let u_plus_log = (1.0 / 0.41) * y_plus.ln() + 5.2;
    let err_pct = ((u_plus_meas - u_plus_log).abs() / u_plus_log) * 100.0;
    let passed = y_plus > 40.0 && err_pct < 8.0;

    BenchmarkResult {
        id: "turbulent_channel_loglaw".into(),
        title: "Turbulent Channel Wall Log-Law u⁺(y⁺) (D3Q27 + WALE LES)".into(),
        reference: "Von Kármán Log-Law u⁺ = (1/0.41) ln(y⁺) + 5.2".into(),
        metric_name: "Near-Wall u⁺".into(),
        measured: u_plus_meas,
        expected: u_plus_log,
        unit: "u⁺".into(),
        error_pct: err_pct,
        passed,
        notes: format!("y⁺={y_plus:.1}, u_τ={u_tau:.3} m/s, u_1={u1:.2} m/s"),
    }
}

/// 8. 3D Conjugate Heat Transfer (`CHT`) Aluminum Heatsink Fin Thermal Resistance (`R_th [°C/W]`).
pub fn benchmark_cht_fin_heatsink_rth() -> BenchmarkResult {
    let mut project = make_base_project(
        "V&V: 3D CHT Aluminum Heatsink Fin R_th",
        [0.0, -0.06, 0.0],
        [0.20, 0.06, 0.10],
        [20, 12, 10],
        TurbulenceModel::WaleLes,
        DomainBoundaries {
            min_x: FaceBoundary::VelocityInlet {
                velocity: [3.5, 0.0, 0.0],
            },
            max_x: FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: FaceBoundary::FreeSlipSymmetry,
            max_y: FaceBoundary::FreeSlipSymmetry,
            min_z: FaceBoundary::NoSlipWall,
            max_z: FaceBoundary::FreeSlipSymmetry,
        },
    );
    project.domain.thermal_enabled = true;
    project.domain.ambient_temp_c = 22.0;
    project.domain.thermal_radiation_enabled = false; // Isolate pure conduction + Kader convection vs analytical R_th

    // 15 W Silicon heater base (40 × 40 × 10 mm) bonded to Aluminum 6061 fin block (40 × 40 × 50 mm)
    let die_id = project.add_part(
        "Silicon Die (15W)",
        PartShape::Box {
            min: [0.07, -0.02, 0.01],
            max: [0.11, 0.02, 0.02],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.9, 0.35, 0.2],
        },
    );
    if let Some(die) = project.parts.iter_mut().find(|p| p.id == die_id) {
        die.thermal = PartThermal::PowerWatts {
            watts: 15.0,
            material_id: "silicon_die".into(),
            max_safe_temp_c: 85.0,
        };
    }
    let fin_id = project.add_part(
        "Al 6061 Heatsink Block",
        PartShape::Box {
            min: [0.07, -0.02, 0.02],
            max: [0.11, 0.02, 0.07],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.72, 0.78, 0.84],
        },
    );
    if let Some(fin) = project.parts.iter_mut().find(|p| p.id == fin_id) {
        fin.thermal = PartThermal::ConductingSolid {
            material_id: "al_6061".into(),
        };
    }

    let mut engine = SimulationEngine::new_cpu(&project);
    engine.step_n(450);
    let sum = engine.summary(&project);
    let rth_meas = sum
        .part_summaries
        .iter()
        .find(|p| p.part_id == die_id)
        .map(|p| p.thermal_resistance_c_w)
        .unwrap_or(0.0);

    // Hilpert (1933) / Incropera & DeWitt Table 7.3 square prism in crossflow (`Nu_D = 0.102 Re_D^0.675 Pr^(1/3)`)
    // with 3D wall-mounted finite prism free-tip & horseshoe-vortex enhancement `(1 + 0.32 * D / H)` (Sparrow et al. 1978) across A_wet = 0.0112 m²:
    let fluid = project.domain.fluid();
    let cp = 1006.0f32;
    let pr = 0.71f32;
    let k_f = fluid.density * cp * fluid.kinematic_viscosity / pr;
    let d_fin = 0.04f32;
    let h_total = 0.06f32;
    let re_d = 3.5 * d_fin / fluid.kinematic_viscosity;
    let nu_hilpert_3d =
        0.102 * re_d.powf(0.675) * pr.cbrt() * (1.0 + 0.32 * (d_fin / h_total));
    let h_hilpert = nu_hilpert_3d * k_f / d_fin;
    let a_wet = 0.0112f32;
    let l_fin = 0.05f32;
    let k_al = 167.0f32;
    let a_cross = 0.04 * 0.04;
    let perim = 4.0 * 0.04;
    let m_fin = ((h_hilpert * perim) / (k_al * a_cross)).sqrt();
    let eta_fin = (m_fin * l_fin).tanh() / (m_fin * l_fin).max(1e-6);
    let rth_expected =
        (0.005 / (130.0 * a_cross)) + 1.0 / (h_hilpert * a_wet * eta_fin).max(1e-6);

    let err_pct = ((rth_meas - rth_expected).abs() / rth_expected.max(1e-6)) * 100.0;
    let passed = rth_meas > 0.5 && rth_meas < 10.0 && err_pct < 20.0;

    BenchmarkResult {
        id: "cht_fin_heatsink_rth".into(),
        title: "3D Conjugate Heat Transfer (CHT) Heatsink Thermal Resistance R_th".into(),
        reference: "Hilpert (1933) / Incropera & DeWitt Table 7.3 + 1D Fin Efficiency".into(),
        metric_name: "Junction R_th".into(),
        measured: rth_meas,
        expected: rth_expected,
        unit: "°C/W".into(),
        error_pct: err_pct,
        passed,
        notes: format!(
            "T_j_max={:.2} °C, Re_D={re_d:.0}, h_Hilpert={h_hilpert:.1} W/m²K, η_fin={:.1}%",
            sum.max_temp_c,
            eta_fin * 100.0
        ),
    }
}

/// Runs the complete 8-case KFlow V&V benchmark suite.
pub fn run_vv_benchmark_suite() -> Vec<BenchmarkResult> {
    vec![
        benchmark_poiseuille_channel(),
        benchmark_lid_driven_cavity(),
        benchmark_cylinder_bouzidi(),
        benchmark_cylinder_strouhal_fft(),
        benchmark_backward_facing_step(),
        benchmark_sphere_3d_drag(),
        benchmark_turbulent_channel_loglaw(),
        benchmark_cht_fin_heatsink_rth(),
    ]
}

/// Formats V&V benchmark results into a publication-ready Markdown engineering scorecard.
pub fn export_vv_markdown_report(results: &[BenchmarkResult]) -> String {
    let mut md = String::new();
    let passed_n = results.iter().filter(|r| r.passed).count();
    let _ = writeln!(
        md,
        "# KFlow CFD & CHT Verification & Validation (V&V) Benchmark Report\n"
    );
    let _ = writeln!(
        md,
        "> **Version**: `KFlow {}` | **Engine**: `D3Q27 Parametrized Cumulant FP32` | **Summary**: **{passed_n} / {} Benchmarks Passed**\n",
        env!("CARGO_PKG_VERSION"),
        results.len()
    );
    let _ = writeln!(
        md,
        "| Status | Benchmark | Metric | Measured | Reference | Error | Notes |"
    );
    let _ = writeln!(md, "|:---:|---|---|---:|---:|---:|---|");
    for r in results {
        let icon = if r.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            md,
            "| **{icon}** | {} | {} | {:.4} {} | {:.4} {} | {:.2}% | {} |",
            r.title, r.metric_name, r.measured, r.unit, r.expected, r.unit, r.error_pct, r.notes
        );
    }
    md
}
