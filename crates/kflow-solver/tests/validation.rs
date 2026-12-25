use std::sync::atomic::AtomicBool;

use kflow_model::{
    preset_by_id, FaceBoundary, FlowDirection, GridPreset, PartRole, PartShape, Project,
    SimulationGoal, SolverBackendPref,
};
use kflow_solver::{
    export_sweep_csv, load_checkpoint_bytes, run_grid_independence_study, run_parametric_sweep,
    save_checkpoint_bytes, CpuSolver, GpuSolver, SimulationEngine, SweepParam, VoxelGrid,
};

#[test]
fn test_gpu_cpu_solver_parity() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];

    let grid = VoxelGrid::build(&proj);
    let Ok(mut gpu) = GpuSolver::try_new_headless(&proj, grid.clone()) else {
        return;
    };
    let mut cpu = CpuSolver::new(&proj, grid);

    gpu.step_n(30);
    cpu.step_n(30);

    let mut max_vel_diff = 0.0f32;
    let mut max_p_diff = 0.0f32;
    for i in 0..cpu.fields.velocity.len() {
        let dv = (gpu.fields.velocity[i][0] - cpu.fields.velocity[i][0]).abs();
        let dp = (gpu.fields.pressure_pa[i] - cpu.fields.pressure_pa[i]).abs();
        max_vel_diff = max_vel_diff.max(dv);
        max_p_diff = max_p_diff.max(dp);
    }
    assert!(
        max_vel_diff < 0.35,
        "GPU and CPU velocities diverged by {max_vel_diff} m/s"
    );
    assert!(
        max_p_diff < 15.0,
        "GPU and CPU pressures diverged by {max_p_diff} Pa"
    );
}

#[test]
fn test_axial_fan_pq_and_swirl() {
    let mut proj = preset_by_id("axial_fan_duct");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [36, 22, 20];

    let mut sim = SimulationEngine::new_cpu(&proj);
    // Long enough for the duct flow to develop; it then stays at the fan's operating point.
    sim.step_n(1000);
    let sum = sim.summary(&proj);
    assert!(
        (7.0..9.5).contains(&sum.fan_flow_cfm),
        "Rotating axial fan should settle near 8 CFM through the duct, got {:.2} CFM",
        sum.fan_flow_cfm
    );
    sim.step_n(500);
    let later = sim.summary(&proj).fan_flow_cfm;
    assert!(
        (later - sum.fan_flow_cfm).abs() < 0.05 * sum.fan_flow_cfm,
        "Fan flow must not keep oscillating: {:.2} -> {later:.2} CFM",
        sum.fan_flow_cfm
    );

    let mut max_swirl = 0.0f32;
    let [nx, ny, nz] = sim.grid().dims;
    for iz in 2..nz - 2 {
        for iy in 2..ny - 2 {
            for ix in 4..14.min(nx - 2) {
                let idx = sim.grid().idx(ix, iy, iz);
                let v = sim.fields().velocity[idx];
                max_swirl = max_swirl.max((v[1] * v[1] + v[2] * v[2]).sqrt());
            }
        }
    }
    assert!(
        max_swirl > 0.25,
        "Expected helical tangential swirl downstream of rotating fan, got {max_swirl:.3} m/s"
    );
}

#[test]
fn test_vof_dam_break_gravity_collapse() {
    let mut proj = preset_by_id("dam_break_tank");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [32, 14, 20];

    let mut sim = SimulationEngine::new_cpu(&proj);
    let initial_vol = sim.summary(&proj).liquid_volume_liters;
    let initial_cx = liquid_centroid_x(sim.grid(), sim.fields());

    sim.step_n(160);
    let final_vol = sim.summary(&proj).liquid_volume_liters;
    let final_cx = liquid_centroid_x(sim.grid(), sim.fields());

    assert!(
        initial_vol > 1.0 && (final_vol - initial_vol).abs() / initial_vol < 0.05,
        "MULES VOF should conserve liquid volume within 5%: init={initial_vol:.3} L, final={final_vol:.3} L"
    );
    assert!(
        final_cx > initial_cx + 0.010,
        "Gravity dam break should collapse rightward (+X): init_cx={initial_cx:.4}, final_cx={final_cx:.4}"
    );
}

fn liquid_centroid_x(grid: &VoxelGrid, fields: &kflow_solver::MacroFields) -> f32 {
    let [nx, ny, nz] = grid.dims;
    let mut sum_ax = 0.0f64;
    let mut sum_a = 0.0f64;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = grid.idx(ix, iy, iz);
                let a = fields.liquid_alpha[idx].clamp(0.0, 1.0) as f64;
                let x = grid.cell_center(ix, iy, iz)[0] as f64;
                sum_ax += a * x;
                sum_a += a;
            }
        }
    }
    if sum_a > 1e-9 {
        (sum_ax / sum_a) as f32
    } else {
        0.0
    }
}

#[test]
fn test_co2_species_ventilation_dilution() {
    let mut low = preset_by_id("room_ventilation");
    low.domain.grid_preset = GridPreset::Custom;
    low.domain.custom_cells = [28, 22, 18];
    for p in &mut low.parts {
        if let PartRole::SupplyFan { velocity } = &mut p.role {
            *velocity = [0.2, 0.0, -0.5];
        }
    }

    let mut high = low.clone();
    for p in &mut high.parts {
        if let PartRole::SupplyFan { velocity } = &mut p.role {
            *velocity = [0.8, 0.0, -2.0];
        }
    }

    let mut sim_low = SimulationEngine::new_cpu(&low);
    sim_low.step_n(120);
    let sum_low = sim_low.summary(&low);

    let mut sim_high = SimulationEngine::new_cpu(&high);
    sim_high.step_n(120);
    let sum_high = sim_high.summary(&high);

    assert!(
        sum_low.peak_species_ppm > low.domain.species_ambient_ppm + 20.0,
        "CO2 emitter should elevate indoor CO2 above ambient: got {:.1} ppm",
        sum_low.peak_species_ppm
    );
    assert!(
        sum_high.mean_species_ppm < sum_low.mean_species_ppm,
        "Higher ventilation supply should dilute mean CO2: low={:.1}, high={:.1} ppm",
        sum_low.mean_species_ppm,
        sum_high.mean_species_ppm
    );
}

/// A filter across a frictionless duct costs `K · L · ½ρu²`, whatever the numerical time step.
#[test]
fn test_porous_filter_pressure_drop_matches_its_loss_coefficient() {
    let mut duct = preset_by_id("pipe_manifold");
    duct.domain.fluid_id = "air_20c".into();
    duct.domain.grid_preset = GridPreset::Custom;
    duct.domain.custom_cells = [48, 16, 12];
    let b = &mut duct.domain.boundaries;
    for wall in [&mut b.min_y, &mut b.max_y, &mut b.min_z, &mut b.max_z] {
        *wall = FaceBoundary::FreeSlipSymmetry;
    }
    duct.parts.retain(|p| matches!(p.role, PartRole::PorousFilter { .. }));
    let filter = &mut duct.parts[0];
    // Eight cells thick and across the whole duct
    let (lo, hi) = (duct.domain.min, duct.domain.max);
    let dx = (hi[0] - lo[0]) / 48.0;
    let length = 8.0 * dx;
    filter.shape = PartShape::Box {
        min: [lo[0] + 16.0 * dx, lo[1] - dx, lo[2] - dx],
        max: [lo[0] + 24.0 * dx, hi[1] + dx, hi[2] + dx],
    };

    let speed = 0.65f32;
    let mut drop = |k: f32, c2: f32| {
        duct.parts[0].role = PartRole::PorousFilter { loss_coeff: k };
        duct.parts[0].porous_inertial_c2 = [c2, 0.0, 0.0];
        let mut sim = SimulationEngine::new_cpu(&duct);
        sim.step_n(1500);
        sim.summary(&duct).pressure_drop_pa
    };
    let clean = drop(0.0, 0.0);
    let expected = 1500.0 * length * 0.5 * 1.204 * speed * speed;
    for (k, c2) in [(1500.0, 0.0), (500.0, 1000.0)] {
        let dp = drop(k, c2) - clean;
        assert!(
            (dp / expected - 1.0).abs() < 0.10,
            "K = {k}, C2 = {c2}: {dp:.2} Pa, expected {expected:.2} Pa"
        );
    }
}

#[test]
fn test_parametric_sweep_velocity_pressure_drop() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];

    let limit = kflow_solver::MAX_CASE_STEPS;
    let rows = run_parametric_sweep(&proj, SweepParam::InletVelocity, &[4.0, 12.0], limit, false);
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.steady), "every case is solved to a steady flow: {rows:?}");
    // Three times the speed: three times the peak speed, nine times the losses, the same Cd
    let ratio = |f: fn(&kflow_solver::SweepRow) -> f32| f(&rows[1]) / f(&rows[0]);
    let (speed, drop, cd) =
        (ratio(|r| r.max_velocity_m_s), ratio(|r| r.pressure_drop_pa), ratio(|r| r.drag_coeff_cd));
    assert!((speed / 3.0 - 1.0).abs() < 0.05, "peak speed grew {speed:.2} times");
    assert!((drop / 9.0 - 1.0).abs() < 0.10, "pressure drop grew {drop:.2} times");
    assert!((cd - 1.0).abs() < 0.05, "Cd changed {cd:.2} times");
    let csv = export_sweep_csv(SweepParam::InletVelocity, &rows);
    assert!(csv.contains("inlet_velocity (m/s),max_velocity_m_s,pressure_drop_Pa"));
}

#[test]
fn test_altitude_air_density_derating() {
    let sea = preset_by_id("wind_tunnel");
    let mut high = sea.clone();
    high.domain.altitude_m = 3000.0;
    let rho_sea = sea.domain.fluid().density;
    let rho_high = high.domain.fluid().density;
    assert!(
        rho_high < rho_sea * 0.78 && rho_high > rho_sea * 0.68,
        "3000 m ICAO air density should be ~0.736x sea level: sea={rho_sea:.3}, high={rho_high:.3}"
    );
}

#[test]
fn test_checkpoint_save_and_restore_roundtrip() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [24, 14, 12];

    let mut sim = SimulationEngine::new_cpu(&proj);
    sim.step_n(45);
    sim.record_probes(&proj);
    let sum_before = sim.summary(&proj);

    let bytes = save_checkpoint_bytes(&proj, &sim).expect("checkpoint save succeeds");
    let (loaded_proj, ckpt_opt) = load_checkpoint_bytes(&bytes).expect("checkpoint load succeeds");
    let ckpt = ckpt_opt.expect("checkpoint should contain embedded 3D fluid fields");
    assert_eq!(ckpt.step_count, 45);
    assert!(!ckpt.probe_history.is_empty());

    let mut restored = SimulationEngine::new_cpu(&loaded_proj);
    restored.restore_checkpoint(ckpt);
    let sum_after = restored.summary(&loaded_proj);
    assert!(
        (sum_before.max_velocity_m_s - sum_after.max_velocity_m_s).abs() < 1e-4,
        "Restored checkpoint max velocity should match exactly"
    );
    assert!(
        (sum_before.pressure_drop_pa - sum_after.pressure_drop_pa).abs() < 1e-3,
        "Restored checkpoint ΔP should match exactly"
    );
}

#[test]
fn test_checkpoint_keeps_temperature_and_time_averages() {
    let mut proj = preset_by_id("room_ventilation");
    proj.domain.thermal_enabled = true;
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [20, 16, 12];
    let mut sim = SimulationEngine::new_cpu(&proj);
    sim.step_n(30);
    // Give every cell its own temperature
    let bytes = save_checkpoint_bytes(&proj, &sim).expect("saved");
    let mut ckpt = load_checkpoint_bytes(&bytes).expect("loaded").1.expect("fields");
    let n = ckpt.fields.temperature_c.len();
    for (i, t) in ckpt.fields.temperature_c.iter_mut().enumerate() {
        *t = 20.0 + 30.0 * i as f32 / n as f32;
    }
    sim.restore_checkpoint(ckpt);
    let before = sim.fields().clone();
    assert!(before.avg_samples > 0, "the run collects time averages");

    let bytes = save_checkpoint_bytes(&proj, &sim).expect("saved");
    let after = load_checkpoint_bytes(&bytes).expect("loaded").1.expect("fields").fields;
    assert_eq!(after.temperature_c, before.temperature_c);
    assert_eq!(after.mean_velocity, before.mean_velocity);
    assert_eq!(after.mean_pressure_pa, before.mean_pressure_pa);
    assert_eq!(after.avg_samples, before.avg_samples);
    for (a, b) in after.vel_rms.iter().zip(&before.vel_rms) {
        assert!((a - b).abs() < 1e-4, "fluctuation {a} vs {b}");
    }
}

#[test]
fn test_grid_independence_study_gci() {
    let proj = preset_by_id("pipe_manifold");
    let cancel = AtomicBool::new(false);
    let rows = run_grid_independence_study(&proj, 30, &cancel, |_, _| {});
    assert_eq!(rows.len(), 3);
    assert!(rows[0].gci_pct.is_none());
    assert!(rows[1].gci_pct.is_some());
    assert!(rows[2].gci_pct.is_some());
}

#[test]
fn test_vv_benchmark_suite_passes() {
    let results = kflow_solver::run_vv_benchmark_suite();
    assert_eq!(results.len(), 8);
    for b in &results {
        assert!(
            b.passed,
            "V&V benchmark `{}` ({}) failed: measured={:.4}, expected={:.4} {}, err={:.2}% — {}",
            b.id, b.title, b.measured, b.expected, b.unit, b.error_pct, b.notes
        );
    }
    let md = kflow_solver::export_vv_markdown_report(&results);
    assert!(md.contains("Poiseuille"));
    assert!(md.contains("Ghia"));
    assert!(md.contains("PASS"));
}

#[test]
fn test_vti_xml_line_rake_and_welford_averages() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];
    proj.domain.turbulence = kflow_model::TurbulenceModel::WaleLes;

    let mut sim = SimulationEngine::new_cpu(&proj);
    for _ in 0..5 {
        sim.step_n(12);
    }
    let sum = sim.summary(&proj);
    assert_eq!(sum.avg_samples, 5, "Welford time-averaging should record 5 snapshots");
    assert!(sum.mean_y_plus > 0.0 && sum.mean_y_plus.is_finite());
    assert!(sum.max_wss_pa > 0.0 && sum.max_wss_pa.is_finite());

    let fluid = proj.domain.fluid();
    let vti = kflow_solver::export_vti_xml(
        sim.grid(),
        sim.fields(),
        fluid.kinematic_viscosity,
        fluid.density,
    );
    assert!(vti.starts_with("<?xml version=\"1.0\"?>"));
    assert!(vti.contains("compressor=\"vtkZLibDataCompressor\""));
    assert!(vti.contains("Name=\"MeanVelocity\""));
    assert!(vti.contains("Name=\"VelRMS_m_s\""));
    assert!(vti.contains("Name=\"WSS_Pa\""));
    assert!(vti.contains("Name=\"YPlus\""));

    let a = [
        proj.domain.min[0] + 0.05 * proj.domain.size()[0],
        proj.domain.center()[1],
        proj.domain.center()[2],
    ];
    let b = [
        proj.domain.min[0] + 0.95 * proj.domain.size()[0],
        proj.domain.center()[1],
        proj.domain.center()[2],
    ];
    let rake = kflow_solver::sample_line_rake(a, b, 48, sim.grid(), sim.fields());
    assert_eq!(rake.len(), 48);
    assert!(rake.iter().any(|p| !p.in_solid && p.speed > 0.5));
    let csv = kflow_solver::export_line_rake_csv(&rake);
    assert!(csv.starts_with("s_m,x_m,y_m,z_m,in_solid,"));

    sim.reset_time_averages();
    assert_eq!(sim.fields().avg_samples, 0);
}

#[test]
fn test_multigrid_warm_start_prolongation() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [24, 14, 12];
    proj.domain.backend_pref = kflow_model::SolverBackendPref::Cpu;

    let mut sim = SimulationEngine::new(&proj, None);
    sim.step_n(45);
    let coarse_dims = sim.grid().dims;
    let coarse_max = sim.summary(&proj).max_velocity_m_s;
    assert!(coarse_max > 2.0, "Coarse wind tunnel should develop flow: {coarse_max}");

    // Upgrade to a finer grid using Multi-Grid Warm-Start
    proj.domain.custom_cells = [36, 20, 18];
    sim.refine_with_warm_start(&proj, None);
    assert_ne!(sim.grid().dims, coarse_dims);
    assert_eq!(sim.grid().dims[0], 36);
    assert!(sim.grid().dx < 0.9 * (proj.domain.size()[0] / coarse_dims[0] as f32));

    // Immediately after prolongation (before stepping), flow field must already be populated
    let fine_init_sum = sim.summary(&proj);
    assert!(
        fine_init_sum.max_velocity_m_s > 1.5,
        "Warm-start prolongation should preserve developed flow velocity, got {}",
        fine_init_sum.max_velocity_m_s
    );
    assert!(sim.step_count() >= 45);

    // Stepping further on the refined grid stays finite and stable
    sim.step_n(20);
    let fine_sum = sim.summary(&proj);
    assert!(fine_sum.max_velocity_m_s.is_finite() && fine_sum.max_velocity_m_s > 1.5);
    // Confidence stays low until the flow on the refined grid has settled
    assert!(!fine_sum.settled && fine_sum.confidence_pct <= 55.0);
    sim.run_until_steady(&proj, 4000, &mut |_| true);
    let settled = sim.summary(&proj);
    assert!(
        settled.settled
            && settled.confidence_pct > 60.0
            && settled.confidence_pct > fine_sum.confidence_pct,
        "confidence {:.0}% -> {:.0}%",
        fine_sum.confidence_pct,
        settled.confidence_pct
    );
}

#[test]
fn test_thermal_buoyancy_rising_plume() {
    let mut proj = kflow_model::Project::default();
    proj.parts.clear();
    // Place a heated solid block near the lower center of a quiescent box
    proj.add_part(
        "HeatedBlock",
        kflow_model::PartShape::Box {
            min: [0.22, 0.22, 0.08],
            max: [0.38, 0.38, 0.18],
        },
        kflow_model::PartRole::SolidObstacle {
            color_rgb: [0.9, 0.3, 0.2],
        },
    );
    proj.domain.min = [0.0, 0.0, 0.0];
    proj.domain.max = [0.6, 0.6, 0.6];
    proj.domain.boundaries = kflow_model::DomainBoundaries {
        min_x: kflow_model::FaceBoundary::NoSlipWall,
        max_x: kflow_model::FaceBoundary::NoSlipWall,
        min_y: kflow_model::FaceBoundary::NoSlipWall,
        max_y: kflow_model::FaceBoundary::NoSlipWall,
        min_z: kflow_model::FaceBoundary::NoSlipWall,
        max_z: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
    };
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [20, 20, 20];
    proj.domain.thermal_enabled = true;
    proj.domain.ambient_temp_c = 20.0;
    proj.domain.heat_source_temp_c = 85.0;
    proj.domain.thermal_expansion_beta = 0.0034;

    let mut sim = SimulationEngine::new(&proj, None);
    sim.step_n(150);

    let sum = sim.summary(&proj);
    assert!(
        sum.max_temp_c > 30.0,
        "Heat from obstacle should warm surrounding air: max_temp_c = {}",
        sum.max_temp_c
    );

    // Verify Boussinesq buoyancy induces a genuine upward (+Z) plume above & beside the heated block
    let mut max_uz_plume = f32::NEG_INFINITY;
    for iz in 4..sim.grid().dims[2].saturating_sub(1) {
        for iy in 5..15 {
            for ix in 5..15 {
                let idx = sim.grid().idx(ix, iy, iz);
                if sim.grid().cell_type[idx] != kflow_solver::CELL_SOLID {
                    max_uz_plume = max_uz_plume.max(sim.fields().velocity[idx][2]);
                }
            }
        }
    }
    assert!(
        max_uz_plume > 0.02,
        "Expected upward buoyant plume (+uz > 0.02 m/s) around/above heated block, got max_uz = {max_uz_plume}, max_speed = {}, max_temp = {}",
        sum.max_velocity_m_s,
        sum.max_temp_c
    );
}

#[test]
fn test_goal_wizard_blockage_and_wall_model() {
    // 1. Soft inlet ramp monotonicity & bounds
    let r0 = kflow_solver::inlet_ramp_factor(0);
    let r16 = kflow_solver::inlet_ramp_factor(16);
    let r32 = kflow_solver::inlet_ramp_factor(32);
    assert!((r0 - 0.25).abs() < 1e-5);
    assert!(r16 > r0 && r16 < r32);
    assert!((r32 - 1.0).abs() < 1e-5);

    // 2. Werner-Wengle continuity at y+ = 11.81 (u_c = 139.476 * nu / y)
    let nu = 1.5e-5_f32;
    let y = 0.005_f32;
    let u_c = 139.476 * nu / y;
    let tau_lo = kflow_solver::werner_wengle_tau_over_rho(u_c * 0.999, y, nu);
    let tau_hi = kflow_solver::werner_wengle_tau_over_rho(u_c * 1.001, y, nu);
    let rel_jump = (tau_hi - tau_lo).abs() / tau_lo.max(1e-12);
    assert!(
        rel_jump < 0.01,
        "Werner-Wengle must be continuous across y+=11.81, rel_jump={rel_jump}"
    );

    // 3. Blockage diagnostic + 1-click Goal Wizard
    let mut proj = preset_by_id("wind_tunnel");
    // Shrink domain tightly around parts to trigger blockage > 24%
    proj.fit_domain_around_parts(0.15, 0.15, 0.08);
    let diags = proj.diagnose_setup();
    assert!(
        diags.iter().any(|w| w.suggest_expand_domain),
        "Tight wind-tunnel domain should warn about high blockage and suggest_expand_domain"
    );

    proj.apply_goal_wizard(
        kflow_model::SimulationGoal::ThermalCooling,
        kflow_model::FlowDirection::PlusX,
        2.0,
        GridPreset::Fast,
    );
    assert!(proj.domain.thermal_enabled);
    assert_eq!(proj.domain.grid_preset, GridPreset::Fast);
}

#[test]
fn test_cht_power_watts_copper_vs_fr4_and_gpu_parity() {
    let build_cht_case = |spreader_material: &str| -> kflow_model::Project {
        let mut proj = kflow_model::Project::default();
        proj.parts.clear();
        proj.domain.min = [0.0, 0.0, 0.0];
        proj.domain.max = [0.16, 0.12, 0.10];
        proj.domain.grid_preset = GridPreset::Custom;
        proj.domain.custom_cells = [32, 24, 20];
        proj.domain.thermal_enabled = true;
        proj.domain.ambient_temp_c = 25.0;
        proj.domain.boundaries = kflow_model::DomainBoundaries {
            min_x: kflow_model::FaceBoundary::VelocityInlet {
                velocity: [2.2, 0.0, 0.0],
            },
            max_x: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
            min_y: kflow_model::FaceBoundary::NoSlipWall,
            max_y: kflow_model::FaceBoundary::NoSlipWall,
            min_z: kflow_model::FaceBoundary::NoSlipWall,
            max_z: kflow_model::FaceBoundary::NoSlipWall,
        };

        // 45W Silicon Die mounted at bottom-center, flush against an upper heat-spreader block
        let chip_id = proj.add_part(
            "CPU_Die_45W",
            kflow_model::PartShape::Box {
                min: [0.055, 0.045, 0.015],
                max: [0.095, 0.075, 0.032],
            },
            PartRole::SolidObstacle {
                color_rgb: [0.85, 0.25, 0.20],
            },
        );
        if let Some(p) = proj.parts.iter_mut().find(|p| p.id == chip_id) {
            p.thermal = kflow_model::PartThermal::PowerWatts {
                watts: 45.0,
                material_id: "silicon_die".into(),
                max_safe_temp_c: 85.0,
            };
        }

        let hs_id = proj.add_part(
            "HeatSpreader",
            kflow_model::PartShape::Box {
                min: [0.035, 0.025, 0.032],
                max: [0.115, 0.095, 0.068],
            },
            PartRole::SolidObstacle {
                color_rgb: [0.78, 0.52, 0.30],
            },
        );
        if let Some(p) = proj.parts.iter_mut().find(|p| p.id == hs_id) {
            p.thermal = kflow_model::PartThermal::ConductingSolid {
                material_id: spreader_material.into(),
            };
        }
        proj
    };

    let proj_cu = build_cht_case("copper_c1100");
    let proj_fr4 = build_cht_case("pcb_fr4");

    let mut cpu_cu = SimulationEngine::new_cpu(&proj_cu);
    cpu_cu.step_n(120);
    let sum_cu = cpu_cu.summary(&proj_cu);

    let mut cpu_fr4 = SimulationEngine::new_cpu(&proj_fr4);
    cpu_fr4.step_n(120);
    let sum_fr4 = cpu_fr4.summary(&proj_fr4);

    let chip_cu = &sum_cu.part_summaries[0];
    let chip_fr4 = &sum_fr4.part_summaries[0];
    assert!(
        chip_cu.max_temp_c > 27.0 && chip_cu.thermal_resistance_c_w > 0.01,
        "45W chip must heat above 25°C ambient and report positive R_th: T_max={:.2}°C, R_th={:.4}",
        chip_cu.max_temp_c,
        chip_cu.thermal_resistance_c_w
    );
    assert!(
        chip_cu.max_temp_c + 0.5 < chip_fr4.max_temp_c
            && chip_cu.thermal_resistance_c_w < chip_fr4.thermal_resistance_c_w,
        "High-k Copper C1100 spreader (398 W/m·K) must cool 45W die better than FR-4 insulator (0.35 W/m·K): T_cu={:.2}°C (Rth={:.3}) vs T_fr4={:.2}°C (Rth={:.3})",
        chip_cu.max_temp_c,
        chip_cu.thermal_resistance_c_w,
        chip_fr4.max_temp_c,
        chip_fr4.thermal_resistance_c_w
    );

    // Verify GPU executes 3D CHT natively (no CPU fallback!) and matches CPU CHT closely
    let grid = VoxelGrid::build(&proj_cu);
    if let Ok(gpu) = GpuSolver::try_new_headless(&proj_cu, grid) {
        let mut auto_eng = SimulationEngine::new(&proj_cu, Some(gpu.shared_device()));
        assert!(
            auto_eng.is_gpu(),
            "SimulationEngine::new with thermal_enabled=true must stay on GPU (got {})",
            auto_eng.backend_label()
        );
        auto_eng.step_n(120);
        let gpu_sum = auto_eng.summary(&proj_cu);
        let dt = (gpu_sum.max_temp_c - sum_cu.max_temp_c).abs();
        assert!(
            dt < 4.5,
            "GPU and CPU 3D CHT max temperatures diverged: gpu={:.2}°C vs cpu={:.2}°C",
            gpu_sum.max_temp_c,
            sum_cu.max_temp_c
        );
    }
}

#[test]
fn test_field_flow_units_abl_and_open_cad_port_snapper() {
    // 1. Verify ABL power-law wind inlet + MovingWall ground belt voxelization
    let mut abl_proj = preset_by_id("wind_tunnel");
    abl_proj.domain.grid_preset = GridPreset::Custom;
    abl_proj.domain.custom_cells = [24, 14, 16];
    abl_proj.domain.boundaries.min_x = kflow_model::FaceBoundary::AblWindInlet {
        ref_speed_m_s: 12.0,
        ref_height_m: 0.5,
        terrain: kflow_model::AblTerrain::Urban,
    };
    abl_proj.domain.boundaries.min_z = kflow_model::FaceBoundary::MovingWall {
        velocity: [12.0, 0.0, 0.0],
    };
    let abl_grid = VoxelGrid::build(&abl_proj);
    let iy_mid = abl_grid.dims[1] / 2;
    let iz_hi = abl_grid.dims[2].saturating_sub(2);
    let i_low = abl_grid.idx(0, iy_mid, 1);
    let i_high = abl_grid.idx(0, iy_mid, iz_hi);
    assert!(
        abl_grid.prescribed_vel[i_high][0] > abl_grid.prescribed_vel[i_low][0] * 1.25,
        "ABL Urban profile must increase wind speed with height Z: low={:.2}, high={:.2}",
        abl_grid.prescribed_vel[i_low][0],
        abl_grid.prescribed_vel[i_high][0]
    );
    assert!(
        abl_grid
            .cell_type
            .iter()
            .any(|&c| c == kflow_solver::CELL_MOVING_WALL),
        "MovingWall boundary should mark floor cells as CELL_MOVING_WALL"
    );

    // 2. Build an open-ended cylindrical pipe CAD TriMesh (uncapped at x=0.05 and x=0.35)
    let n_seg = 16usize;
    let r = 0.045f32;
    let cy = 0.12f32;
    let cz = 0.12f32;
    let mut vertices = Vec::with_capacity(n_seg * 2);
    let mut indices = Vec::with_capacity(n_seg * 2);
    for k in 0..n_seg {
        let th = (k as f32) * std::f32::consts::TAU / (n_seg as f32);
        let y = cy + r * th.cos();
        let z = cz + r * th.sin();
        vertices.push([0.05, y, z]);
        vertices.push([0.35, y, z]);
    }
    for k in 0..n_seg {
        let kn = (k + 1) % n_seg;
        let a0 = (2 * k) as u32;
        let a1 = (2 * k + 1) as u32;
        let b0 = (2 * kn) as u32;
        let b1 = (2 * kn + 1) as u32;
        indices.push([a0, b0, a1]);
        indices.push([b0, b1, a1]);
    }

    let mut pipe_proj = kflow_model::Project::default();
    pipe_proj.parts.clear();
    pipe_proj.add_part(
        "OpenDuctCAD",
        kflow_model::PartShape::tri_mesh(vertices, indices, "open_duct.stl"),
        PartRole::SolidObstacle {
            color_rgb: [0.6, 0.65, 0.72],
        },
    );
    pipe_proj.fit_domain_around_parts(0.2, 0.2, 0.2);

    let ports = pipe_proj.detect_cad_open_ports();
    assert!(
        ports.len() >= 2,
        "Uncapped cylindrical CAD mesh must expose 2 open port rim loops, got {}",
        ports.len()
    );

    // Snap Port 0 as 180 CMH Inlet and Port 1 as 0 Pa Exhaust Outlet
    pipe_proj.snap_cad_port_boundary(&ports[0], true, 180.0, Some(kflow_model::FlowRateUnit::Cmh));
    pipe_proj.snap_cad_port_boundary(&ports[1], false, 0.0, None);
    pipe_proj.domain.grid_preset = GridPreset::Custom;
    pipe_proj.domain.custom_cells = [30, 18, 18];

    let mut sim = SimulationEngine::new_cpu(&pipe_proj);
    sim.step_n(60);
    let sum = sim.summary(&pipe_proj);
    assert!(
        sum.max_velocity_m_s > 0.5 && sum.max_velocity_m_s.is_finite(),
        "Snapped CAD ports should drive internal duct flow, got |u|_max = {}",
        sum.max_velocity_m_s
    );
}

#[test]
fn test_coupled_2_to_1_roi_auto_focus_refinement() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];
    proj.domain.backend_pref = kflow_model::SolverBackendPref::Cpu;

    let mut sim = SimulationEngine::new(&proj, None);
    sim.step_n(40);
    let coarse_dx_mm = sim.grid().dx * 1000.0;

    let roi = sim
        .run_roi_focus_pass(&proj, 45, None, &|_| true)
        .expect("2:1 ROI Auto-Focus pass should succeed around wind-tunnel obstacle");
    assert!(
        roi.fine_dx_mm < coarse_dx_mm * 0.70,
        "ROI fine dx ({:.2} mm) must refine coarse dx ({:.2} mm)",
        roi.fine_dx_mm,
        coarse_dx_mm
    );
    assert!(
        roi.fine_max_speed_m_s > 1.5 && roi.fine_max_speed_m_s.is_finite(),
        "ROI fine sub-grid must develop physical wake flow: {:.2} m/s",
        roi.fine_max_speed_m_s
    );
    let sum = sim.summary(&proj);
    assert!(sum.max_velocity_m_s.is_finite() && sum.aero_force_n[0].is_finite());
}

/// The refinement must improve a steady solution, not replace it by a start-up transient or let the
/// flow at the edges of the fine grid run away (this once reported 66 m/s in a 15 m/s wind tunnel).
#[test]
fn test_focus_refinement_is_steady_and_agrees_on_cpu_and_gpu() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Fast;
    let mut sim = SimulationEngine::new_cpu(&proj);
    let coarse = sim.run_until_steady(&proj, 4000, &mut |_| true).expect("not cancelled");
    assert!(coarse.steady);
    let before = sim.fields().clone();

    // Cancelling leaves the solution alone
    assert!(sim.run_roi_focus_pass(&proj, 4000, None, &|p| p < 0.2).is_none());
    assert_eq!(sim.fields().velocity, before.velocity);

    let roi = sim.run_roi_focus_pass(&proj, 4000, None, &|_| true).expect("has parts");
    assert!(roi.steady && roi.fine_dx_mm < 0.55 * roi.coarse_dx_mm);
    let peak = roi.fine_max_speed_m_s;
    assert!(
        peak < 1.2 * coarse.max_speed_m_s && peak > 0.8 * coarse.max_speed_m_s,
        "peak speed {peak:.1} m/s on the fine grid, {:.1} m/s before",
        coarse.max_speed_m_s
    );
    // A grid of 35 mm cells everywhere gives 25.6 N drag and 23.4 N lift, the coarse one -7.6 N lift
    let sum = sim.summary(&proj);
    assert!((sum.drag_force_n - 25.6).abs() < 4.0, "drag {:.1} N", sum.drag_force_n);
    assert!((sum.lift_force_n - 23.4).abs() < 6.0, "lift {:.1} N", sum.lift_force_n);

    let grid = VoxelGrid::build(&proj);
    if let Ok(gpu) = GpuSolver::try_new_headless(&proj, grid) {
        let mut twin = SimulationEngine::new_cpu(&proj);
        twin.step_n(200);
        let mut cpu = SimulationEngine::new_cpu(&proj);
        cpu.step_n(200);
        let on_gpu = twin
            .run_roi_focus_pass(&proj, 80, Some(gpu.shared_device()), &|_| true)
            .expect("has parts");
        let on_cpu = cpu.run_roi_focus_pass(&proj, 80, None, &|_| true).expect("has parts");
        for k in 0..3 {
            let (g, c) = (on_gpu.fine_aero_force_n[k], on_cpu.fine_aero_force_n[k]);
            assert!((g - c).abs() < 1.5, "force {k}: {g:.2} N on the GPU, {c:.2} N on the CPU");
        }
    }
}

/// A run that is still starting up must not be signed off, however many steps it took.
#[test]
fn test_no_sign_off_before_the_flow_has_settled() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Fast;
    let mut sim = SimulationEngine::new_cpu(&proj);
    sim.step_n(150);
    let early = sim.summary(&proj);
    assert!(!early.settled && !early.converged, "{:.2} crossings", early.flow_throughs);
    assert!(early.sign_off.grade.starts_with('C'), "{}", early.sign_off.grade);
    assert!(early.confidence_pct <= 55.0, "{}", early.confidence_pct);

    sim.run_until_steady(&proj, 4000, &mut |_| true);
    let late = sim.summary(&proj);
    assert!(late.settled && late.converged);
    assert!(!late.sign_off.grade.starts_with('C'), "{}", late.sign_off.grade);
    assert!(late.confidence_pct > early.confidence_pct + 20.0);
}

/// Drag is the force along the wind, whichever way it blows.
#[test]
fn test_drag_follows_the_wind_direction() {
    let mut proj = Project::default();
    proj.parts.clear();
    proj.add_part(
        "Cube",
        PartShape::Box { min: [-0.1; 3], max: [0.1; 3] },
        PartRole::SolidObstacle { color_rgb: [0.5; 3] },
    );
    let run = |dir: FlowDirection| {
        let mut p = proj.clone();
        p.apply_goal_wizard(SimulationGoal::WindTunnel, dir, 10.0, GridPreset::Fast);
        p.domain.min = [-0.5; 3];
        p.domain.max = [0.5; 3];
        p.domain.boundaries.min_z = FaceBoundary::FreeSlipSymmetry;
        p.domain.grid_preset = GridPreset::Custom;
        p.domain.custom_cells = [25; 3];
        let mut sim = SimulationEngine::new_cpu(&p);
        sim.run_until_steady(&p, 1500, &mut |_| true);
        sim.summary(&p)
    };
    let along_x = run(FlowDirection::PlusX);
    assert!(along_x.drag_force_n > 1.0 && along_x.drag_coeff_cd > 0.5);
    for dir in [FlowDirection::MinusX, FlowDirection::PlusY, FlowDirection::MinusY] {
        let sum = run(dir);
        let ratio = sum.drag_force_n / along_x.drag_force_n;
        assert!((0.95..1.05).contains(&ratio), "{dir:?}: {ratio:.3} of the drag along +X");
        assert!((sum.projected_area_m2 - along_x.projected_area_m2).abs() < 1e-3);
    }
}

#[test]
fn test_bottlenecks_auto_optimizer_and_client_html_report() {
    let mut proj = preset_by_id("pipe_manifold");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [30, 18, 14];

    let mut sim = SimulationEngine::new_cpu(&proj);
    for _ in 0..4 {
        sim.step_n(18);
        sim.record_probes(&proj);
    }
    let sum = sim.summary(&proj);

    assert!(
        !sum.bottlenecks.is_empty(),
        "3D bottleneck detector should identify at least 1 hotspot/choke pin"
    );
    assert!(
        !sum.sign_off.grade.is_empty() && sum.sign_off.total_checks >= 4,
        "Engineering QA Sign-Off checklist must assign a valid grade"
    );

    let cancel = AtomicBool::new(false);
    let cands = kflow_solver::run_auto_design_optimizer(&proj, 60, &cancel, |_, _| {});
    assert!(
        cands.len() >= 3 && cands[0].is_baseline,
        "Auto-Design Optimizer should return Baseline at [0] followed by ranked modifications"
    );
    assert!(
        cands[1].improvement_pct > 0.0,
        "Top ranked non-baseline candidate should improve objective over baseline, got {:+.2}%",
        cands[1].improvement_pct
    );

    let dummy_png = kflow_solver::encode_png_base64(b"\x89PNG\r\n\x1a\n");
    let html = kflow_solver::export_client_html_report(
        &proj,
        &sum,
        &sim.history,
        &sim.probe_history,
        Some(&sum),
        &[("1. 3D Isometric View", dummy_png)],
        kflow_model::Language::Ko,
    );
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("<svg"));
    assert!(html.contains("data:image/png;base64,"));
    assert!(html.contains(&sum.sign_off.grade));
}

#[test]
fn test_d3q27_cumulant_fp32_ultra_high_re_and_gpu_cpu_parity() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];
    proj.domain.precision_mode = kflow_model::SolverPrecisionMode::HighPrecisionFp32;
    proj.domain.outlet_sponge_cells = 4;
    proj.domain.inlet_turbulence_pct = 4.0;
    proj.domain.boundaries.min_x = kflow_model::FaceBoundary::VelocityInlet {
        velocity: [55.0, 0.0, 0.0],
    };

    let grid = VoxelGrid::build(&proj);
    let mut cpu = CpuSolver::new(&proj, grid.clone());
    assert!(
        cpu.scaling.tau0 < 0.5005,
        "Ultra-high Re should operate near tau -> 0.5000 without artificial clamping, got {}",
        cpu.scaling.tau0
    );
    let res_cpu = cpu.step_n(40);
    let max_u_cpu = cpu
        .fields
        .velocity
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
        .fold(0.0f32, f32::max);
    assert!(
        max_u_cpu.is_finite() && res_cpu.is_finite() && max_u_cpu > 35.0,
        "D3Q27 Parametrized Cumulant FP32 must stay stable at ultra-high Re: |u|_max={max_u_cpu}, res={res_cpu}"
    );

    if let Ok(mut gpu) = GpuSolver::try_new_headless(&proj, grid) {
        let res_gpu = gpu.step_n(40);
        let max_u_gpu = gpu
            .fields
            .velocity
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f32, f32::max);
        assert!(
            max_u_gpu.is_finite() && res_gpu.is_finite(),
            "GPU D3Q27 Cumulant FP32 shader must produce finite fields"
        );
        let rel_speed_diff = (max_u_gpu - max_u_cpu).abs() / max_u_cpu.max(1.0);
        assert!(
            rel_speed_diff < 0.25,
            "GPU and CPU D3Q27 Cumulant FP32 solvers should agree closely: gpu={max_u_gpu:.2} vs cpu={max_u_cpu:.2} m/s"
        );
    }

    let mut engine = SimulationEngine::new_cpu(&proj);
    engine.step_n(12);
    let sum = engine.summary(&proj);
    assert!(
        sum.precision_tier_label.contains("D3Q27"),
        "Summary must report D3Q27 Cumulant precision tier, got `{}`",
        sum.precision_tier_label
    );
}

#[test]
fn test_flat_bvh_trimesh_link_q_and_zero_bloat_thin_baffle() {
    // 1. Procedural UV-sphere TriMesh (32 x 16 x 2 = 1024 triangles) validating FlatBvh + directional link_q
    let n_lon = 32usize;
    let n_lat = 16usize;
    let center = [0.16f32, 0.0, 0.0];
    let rad = 0.045f32;
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for ilat in 0..=n_lat {
        let theta = std::f32::consts::PI * (ilat as f32 / n_lat as f32);
        let (st, ct) = theta.sin_cos();
        for ilon in 0..n_lon {
            let phi = std::f32::consts::TAU * (ilon as f32 / n_lon as f32);
            let (sp, cp) = phi.sin_cos();
            verts.push([
                center[0] + rad * st * cp,
                center[1] + rad * st * sp,
                center[2] + rad * ct,
            ]);
        }
    }
    for ilat in 0..n_lat {
        for ilon in 0..n_lon {
            let next_lon = (ilon + 1) % n_lon;
            let a = (ilat * n_lon + ilon) as u32;
            let b = ((ilat + 1) * n_lon + ilon) as u32;
            let c = ((ilat + 1) * n_lon + next_lon) as u32;
            let d = (ilat * n_lon + next_lon) as u32;
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }

    let mut mesh_proj = kflow_model::Project::default();
    mesh_proj.domain.min = [0.0, -0.14, -0.14];
    mesh_proj.domain.max = [0.42, 0.14, 0.14];
    mesh_proj.domain.grid_preset = GridPreset::Custom;
    mesh_proj.domain.custom_cells = [30, 20, 20];
    mesh_proj.domain.precision_mode = kflow_model::SolverPrecisionMode::HighPrecisionFp32;
    mesh_proj.domain.boundaries.min_x = kflow_model::FaceBoundary::VelocityInlet {
        velocity: [4.0, 0.0, 0.0],
    };
    mesh_proj.domain.boundaries.max_x = kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 };
    mesh_proj.parts.clear();
    mesh_proj.add_part(
        "High-Poly TriMesh Sphere",
        kflow_model::PartShape::tri_mesh(verts, tris, ""),
        PartRole::SolidObstacle {
            color_rgb: [0.65, 0.72, 0.80],
        },
    );

    let mesh_grid = VoxelGrid::build(&mesh_proj);
    let curved_rays = mesh_grid
        .link_q
        .iter()
        .flat_map(|q| q.iter())
        .filter(|&&b| b > 8 && b < 248 && (b as i32 - 128).abs() > 8)
        .count();
    assert!(
        curved_rays > 80 && mesh_grid.aero_patches.len() > 200,
        "FlatBvh TriMesh must populate exact directional link_q rays ({curved_rays}) and de-staircased patches ({})",
        mesh_grid.aero_patches.len()
    );
    let mut mesh_sim = SimulationEngine::new_cpu(&mesh_proj);
    mesh_sim.step_n(50);
    assert!(
        mesh_sim.fields().aero_force_n[0] > 1e-4,
        "De-staircased surface quadrature on TriMesh sphere must yield positive drag Fx, got {}",
        mesh_sim.fields().aero_force_n[0]
    );

    // 2. Zero-bloat thin_baffle = true (0.3 mm << dx sheet blocks flow via cut_links without adding solid voxels)
    let mut empty_duct = kflow_model::Project::default();
    empty_duct.domain.min = [0.0, 0.0, 0.0];
    empty_duct.domain.max = [0.30, 0.12, 0.12];
    empty_duct.domain.grid_preset = GridPreset::Custom;
    empty_duct.domain.custom_cells = [30, 12, 12];
    empty_duct.domain.boundaries = kflow_model::DomainBoundaries {
        min_x: kflow_model::FaceBoundary::VelocityInlet {
            velocity: [3.0, 0.0, 0.0],
        },
        max_x: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
        min_y: kflow_model::FaceBoundary::NoSlipWall,
        max_y: kflow_model::FaceBoundary::NoSlipWall,
        min_z: kflow_model::FaceBoundary::NoSlipWall,
        max_z: kflow_model::FaceBoundary::NoSlipWall,
    };
    empty_duct.parts.clear();

    let mut baffle_duct = empty_duct.clone();
    let bid = baffle_duct.add_part(
        "0.3mm Sub-Voxel Thin Baffle",
        kflow_model::PartShape::Box {
            min: [0.1450, 0.01, 0.01],
            max: [0.1453, 0.11, 0.085],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.5, 0.6, 0.7],
        },
    );
    baffle_duct
        .parts
        .iter_mut()
        .find(|p| p.id == bid)
        .unwrap()
        .thin_baffle = true;

    let g_empty = VoxelGrid::build(&empty_duct);
    let g_baffle = VoxelGrid::build(&baffle_duct);
    let solid_empty = g_empty
        .cell_type
        .iter()
        .filter(|&&c| c == kflow_solver::CELL_SOLID)
        .count();
    let solid_baffle = g_baffle
        .cell_type
        .iter()
        .filter(|&&c| c == kflow_solver::CELL_SOLID)
        .count();
    let cut_cells = g_baffle.cut_links.iter().filter(|&&m| m != 0).count();
    assert_eq!(
        solid_baffle, solid_empty,
        "Zero-bloat thin_baffle must add 0 bloated CELL_SOLID voxels"
    );
    assert!(
        cut_cells > 30,
        "Zero-bloat thin_baffle must sever fluid-to-fluid links across the sheet, got {cut_cells}"
    );

    let mut sim_empty = SimulationEngine::new_cpu(&empty_duct);
    sim_empty.step_n(90);
    let dp_empty = sim_empty.summary(&empty_duct).pressure_drop_pa;

    let mut sim_baffle = SimulationEngine::new_cpu(&baffle_duct);
    sim_baffle.step_n(90);
    let dp_baffle = sim_baffle.summary(&baffle_duct).pressure_drop_pa;
    assert!(
        dp_baffle > dp_empty + 0.5,
        "Leak-proof cut-link thin baffle must increase duct ΔP: empty={dp_empty:.2} Pa, baffle={dp_baffle:.2} Pa"
    );
}

#[test]
fn test_high_precision_cht_radiation_tim_and_temp_dependent_fluid() {
    let mut base = kflow_model::Project::default();
    base.domain.min = [0.0, -0.05, 0.0];
    base.domain.max = [0.18, 0.05, 0.09];
    base.domain.grid_preset = GridPreset::Custom;
    base.domain.custom_cells = [18, 10, 9];
    base.domain.thermal_enabled = true;
    base.domain.ambient_temp_c = 22.0;
    base.domain.thermal_radiation_enabled = false;
    base.domain.temp_dependent_fluid = true;
    base.domain.boundaries = kflow_model::DomainBoundaries {
        min_x: kflow_model::FaceBoundary::VelocityInlet {
            velocity: [0.6, 0.0, 0.0],
        },
        max_x: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
        min_y: kflow_model::FaceBoundary::FreeSlipSymmetry,
        max_y: kflow_model::FaceBoundary::FreeSlipSymmetry,
        min_z: kflow_model::FaceBoundary::NoSlipWall,
        max_z: kflow_model::FaceBoundary::FreeSlipSymmetry,
    };
    base.parts.clear();
    let die_id = base.add_part(
        "Power Die 25W",
        kflow_model::PartShape::Box {
            min: [0.06, -0.02, 0.01],
            max: [0.10, 0.02, 0.02],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.9, 0.3, 0.2],
        },
    );
    {
        let die = base.parts.iter_mut().find(|p| p.id == die_id).unwrap();
        die.thermal = kflow_model::PartThermal::PowerWatts {
            watts: 25.0,
            material_id: "silicon_die".into(),
            max_safe_temp_c: 100.0,
        };
        die.emissivity = 0.92;
        die.contact_resistance_cm2_kw = 0.0;
    }
    let sink_id = base.add_part(
        "Al Heatsink",
        kflow_model::PartShape::Box {
            min: [0.06, -0.02, 0.02],
            max: [0.10, 0.02, 0.06],
        },
        PartRole::SolidObstacle {
            color_rgb: [0.7, 0.76, 0.82],
        },
    );
    {
        let sink = base.parts.iter_mut().find(|p| p.id == sink_id).unwrap();
        sink.thermal = kflow_model::PartThermal::ConductingSolid {
            material_id: "al_6061".into(),
        };
        sink.emissivity = 0.92;
    }

    let mut sim_base = SimulationEngine::new_cpu(&base);
    sim_base.step_n(220);
    let t_base = sim_base.summary(&base).max_temp_c;

    let mut with_rad = base.clone();
    with_rad.domain.thermal_radiation_enabled = true;
    let mut sim_rad = SimulationEngine::new_cpu(&with_rad);
    sim_rad.step_n(220);
    let t_rad = sim_rad.summary(&with_rad).max_temp_c;

    let mut with_tim = base.clone();
    with_tim
        .parts
        .iter_mut()
        .find(|p| p.id == die_id)
        .unwrap()
        .contact_resistance_cm2_kw = 12.0;
    let mut sim_tim = SimulationEngine::new_cpu(&with_tim);
    sim_tim.step_n(220);
    let t_tim = sim_tim.summary(&with_tim).max_temp_c;

    assert!(
        t_rad < t_base - 0.10,
        "Stefan-Boltzmann radiation (ε=0.92) should reduce peak CHT temperature: rad={t_rad:.2} °C vs no-rad={t_base:.2} °C"
    );
    assert!(
        t_tim > t_base + 0.25,
        "TIM contact resistance across Die-Heatsink interface must elevate junction T_max: tim={t_tim:.2} °C vs ideal={t_base:.2} °C"
    );
}

#[test]
fn test_rotating_zone_mrf_real_blades_4to1_amr_and_probe_fft() {
    // 1. RotatingZoneMrf enclosing pitched 3D rotor blade paddles
    let mut mrf_proj = kflow_model::Project::default();
    mrf_proj.domain.min = [0.0, -0.10, -0.10];
    mrf_proj.domain.max = [0.24, 0.10, 0.10];
    mrf_proj.domain.grid_preset = GridPreset::Custom;
    mrf_proj.domain.custom_cells = [24, 20, 20];
    mrf_proj.domain.boundaries = kflow_model::DomainBoundaries {
        min_x: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
        max_x: kflow_model::FaceBoundary::PressureOutlet { gauge_pa: 0.0 },
        min_y: kflow_model::FaceBoundary::NoSlipWall,
        max_y: kflow_model::FaceBoundary::NoSlipWall,
        min_z: kflow_model::FaceBoundary::NoSlipWall,
        max_z: kflow_model::FaceBoundary::NoSlipWall,
    };
    mrf_proj.parts.clear();
    // Pitched 3D impeller blade (TriMesh with 45-degree blade pitch) inside MRF cylinder
    let blade_verts = vec![
        [0.105, 0.012, -0.012],
        [0.135, 0.012, 0.012],
        [0.135, 0.072, 0.018],
        [0.105, 0.072, -0.018],
        [0.105, -0.012, 0.012],
        [0.135, -0.012, -0.012],
        [0.135, -0.072, -0.018],
        [0.105, -0.072, 0.018],
    ];
    let blade_tris = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let bid = mrf_proj.add_part(
        "Pitched 3D Impeller Blades",
        kflow_model::PartShape::tri_mesh(blade_verts, blade_tris, ""),
        PartRole::SolidObstacle {
            color_rgb: [0.75, 0.78, 0.84],
        },
    );
    mrf_proj
        .parts
        .iter_mut()
        .find(|p| p.id == bid)
        .unwrap()
        .thin_baffle = true;
    mrf_proj.add_part(
        "MRF Rotor Shroud (3600 RPM)",
        kflow_model::PartShape::Cylinder {
            center_a: [0.09, 0.0, 0.0],
            center_b: [0.15, 0.0, 0.0],
            radius: 0.082,
        },
        PartRole::RotatingZoneMrf {
            axis: [1.0, 0.0, 0.0],
            center: [0.12, 0.0, 0.0],
            rpm: 3600.0,
        },
    );
    // Solid hub inside MRF zone to verify CELL_MOVING_WALL upgrade
    mrf_proj.add_part(
        "Rotor Hub",
        kflow_model::PartShape::Cylinder {
            center_a: [0.10, 0.0, 0.0],
            center_b: [0.14, 0.0, 0.0],
            radius: 0.022,
        },
        PartRole::SolidObstacle {
            color_rgb: [0.5, 0.55, 0.62],
        },
    );

    let mut mrf_sim = SimulationEngine::new_cpu(&mrf_proj);
    let moving_wall_cells = mrf_sim
        .grid()
        .cell_type
        .iter()
        .filter(|&&c| c == kflow_solver::CELL_MOVING_WALL)
        .count();
    assert!(
        moving_wall_cells > 5,
        "Solid rotor parts inside RotatingZoneMrf must be upgraded to CELL_MOVING_WALL, got {moving_wall_cells}"
    );
    mrf_sim.step_n(90);
    let mrf_sum = mrf_sim.summary(&mrf_proj);
    assert!(
        mrf_sum.max_velocity_m_s > 0.4
            && mrf_sum.mrf_torque_nm > 1e-6
            && mrf_sum.mrf_shaft_power_w > 1e-4,
        "Spinning 3D MRF blades must induce swirl/flow ({:.2} m/s) and positive shaft torque ({:.6} N*m / {:.4} W)",
        mrf_sum.max_velocity_m_s,
        mrf_sum.mrf_torque_nm,
        mrf_sum.mrf_shaft_power_w
    );

    // 2. 2-Way 4:1 Multi-Level Lagrava AMR (amr_levels = 2)
    let mut amr_proj = preset_by_id("wind_tunnel");
    amr_proj.domain.grid_preset = GridPreset::Custom;
    amr_proj.domain.custom_cells = [24, 14, 12];
    amr_proj.domain.amr_levels = 2;
    let mut amr_sim = SimulationEngine::new_cpu(&amr_proj);
    amr_sim.step_n(30);
    let coarse_dx = amr_sim.grid().dx * 1000.0;
    let roi = amr_sim
        .run_roi_focus_pass(&amr_proj, 36, None, &|_| true)
        .expect("4:1 Multi-Level Lagrava AMR should succeed");
    assert_eq!(roi.amr_levels_used, 2);
    assert!(
        roi.fine_dx_mm < coarse_dx * 0.30,
        "Level-2 (4:1) AMR fine dx ({:.3} mm) must be ~0.25x coarse dx ({:.3} mm)",
        roi.fine_dx_mm,
        coarse_dx
    );

    // 3. Virtual Probe FFT Spectrum & Strouhal Accuracy
    let f_target = 12.5f32;
    let dt = 0.004f32;
    let mut times = Vec::with_capacity(200);
    let mut vals = Vec::with_capacity(200);
    for k in 0..200 {
        let t = k as f32 * dt;
        times.push(t);
        vals.push(3.0 + 0.45 * (std::f32::consts::TAU * f_target * t).sin());
    }
    let (freq, st, rms, ci95) = kflow_solver::analyze_probe_spectrum(&times, &vals, 0.05, 3.0);
    assert!(
        (freq - f_target).abs() < 0.25
            && (st - (12.5 * 0.05 / 3.0)).abs() < 0.01
            && rms > 0.25
            && ci95 > 0.0,
        "Probe FFT must recover f={f_target} Hz accurately: got f={freq:.3} Hz, St={st:.4}, rms={rms:.3}, ci95={ci95:.4}"
    );
}

/// The default wind tunnel must settle: no two-step oscillation of the cells next to the walls, and
/// "converged" only once the pressure wave of the start-up has faded.
#[test]
fn test_wind_tunnel_settles_without_wall_or_outlet_oscillation() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.backend_pref = SolverBackendPref::Cpu;
    let mut sim = SimulationEngine::new_cpu(&proj);
    let run = |sim: &mut SimulationEngine| sim.step_n_fast(20, true).expect("CPU steps report");
    while !sim.is_converged(&proj) {
        assert!(sim.step_count() < 4000, "the default case never converges");
        run(&mut sim);
    }
    assert!(sim.summary(&proj).flow_throughs >= 1.0);

    let before: Vec<[f32; 3]> = sim.fields().velocity.clone();
    sim.step_n(1);
    let jump = sim
        .fields()
        .velocity
        .iter()
        .zip(&before)
        .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
        .fold(0.0f32, f32::max);
    assert!(jump < 1.0, "a cell changes by {jump:.1} m/s in one step");

    // What was reported as converged stays that way
    let drops: Vec<f32> = (0..30).map(|_| run(&mut sim).pressure_drop_pa).collect();
    let lo = drops.iter().copied().fold(f32::MAX, f32::min);
    let hi = drops.iter().copied().fold(f32::MIN, f32::max);
    let dynamic = 0.5 * sim.scaling().rho_phys * 15.0 * 15.0;
    assert!(
        hi - lo < 0.25 * dynamic,
        "pressure drop still rings: {lo:.0} .. {hi:.0} Pa (dynamic pressure {dynamic:.0} Pa)"
    );
}

/// The high-Reynolds pin channel used to grow a two-step oscillation in its free shear layers.
#[test]
fn test_pin_channel_stays_free_of_two_step_oscillation() {
    let mut proj = preset_by_id("pipe_manifold");
    proj.domain.backend_pref = SolverBackendPref::Cpu;
    let mut sim = SimulationEngine::new_cpu(&proj);
    let last = sim.step_n(5000);
    assert!(last.velocity_residual < 1e-3, "residual {:.1e}", last.velocity_residual);
    let sum = sim.summary(&proj);
    let limit = kflow_solver::MAX_U_LB * sim.scaling().vel_scale;
    assert!(
        sum.max_velocity_m_s < 0.98 * limit,
        "peak speed {:.2} m/s is cut off at {limit:.2} m/s",
        sum.max_velocity_m_s
    );
}
