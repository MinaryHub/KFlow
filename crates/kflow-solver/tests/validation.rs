use std::sync::atomic::AtomicBool;

use kflow_model::{preset_by_id, GridPreset, PartRole};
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
    sim.step_n(160);
    let sum = sim.summary(&proj);

    assert!(
        sum.fan_flow_cfm > 5.0,
        "Rotating axial fan should generate positive airflow through duct, got {:.2} CFM",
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

#[test]
fn test_porous_filter_increases_pressure_drop() {
    let mut clean = preset_by_id("pipe_manifold");
    clean.domain.fluid_id = "air_20c".into();
    clean.domain.grid_preset = GridPreset::Custom;
    clean.domain.custom_cells = [32, 16, 12];
    clean.parts.retain(|p| matches!(p.role, PartRole::PorousFilter { .. }));
    for p in &mut clean.parts {
        if let PartRole::PorousFilter { loss_coeff } = &mut p.role {
            *loss_coeff = 0.0;
        }
    }

    let mut dense = clean.clone();
    for p in &mut dense.parts {
        if let PartRole::PorousFilter { loss_coeff } = &mut p.role {
            *loss_coeff = 180.0;
        }
    }

    let mut sim_clean = SimulationEngine::new_cpu(&clean);
    sim_clean.step_n(100);
    let dp_clean = sim_clean.summary(&clean).pressure_drop_pa;

    let mut sim_dense = SimulationEngine::new_cpu(&dense);
    sim_dense.step_n(100);
    let dp_dense = sim_dense.summary(&dense).pressure_drop_pa;

    assert!(
        dp_dense > dp_clean + 0.05,
        "Dense porous filter should increase static pressure drop: clean={dp_clean:.3} Pa, dense={dp_dense:.3} Pa"
    );
}

#[test]
fn test_parametric_sweep_velocity_pressure_drop() {
    let mut proj = preset_by_id("wind_tunnel");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 16, 14];

    let rows = run_parametric_sweep(&proj, SweepParam::InletVelocity, &[4.0, 12.0], 70, false);
    assert_eq!(rows.len(), 2);
    assert!(
        rows[1].max_velocity_m_s > rows[0].max_velocity_m_s * 1.8,
        "Higher inlet velocity should scale peak flow speed: {:.2} vs {:.2} m/s",
        rows[0].max_velocity_m_s,
        rows[1].max_velocity_m_s
    );
    assert!(
        rows[1].pressure_drop_pa >= rows[0].pressure_drop_pa,
        "Higher velocity should yield higher ΔP: {:.2} vs {:.2} Pa",
        rows[0].pressure_drop_pa,
        rows[1].pressure_drop_pa
    );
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
    assert_eq!(results.len(), 4);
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
    assert!(fine_sum.confidence_pct > 40.0);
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


