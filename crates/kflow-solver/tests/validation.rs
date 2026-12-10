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
    if GpuSolver::try_new_headless(&proj_cu, grid).is_ok() {
        let mut auto_eng = SimulationEngine::new(&proj_cu, None);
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
        kflow_model::PartShape::TriMesh {
            vertices,
            indices,
            source_label: "open_duct.stl".into(),
        },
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
        .run_roi_focus_pass(&proj, 45, None)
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



