use kflow_model::{
    preset_by_id, DomainBoundaries, DomainConfig, FaceBoundary, GridPreset, PartRole, PartShape,
    PartThermalMode, Project, ScenarioCategory, SolverBackendPref, TurbulenceModel,
};
use kflow_solver::{
    export_sweep_csv, load_checkpoint_bytes, run_parametric_sweep, save_checkpoint_bytes,
    CpuSolver, GpuSolver, SimulationEngine, SweepParam, VoxelGrid,
};

#[test]
fn test_composite_cht_conduction() {
    // Composite bar along X: x in [0, 0.05] is Copper (k=391), x in [0.05, 0.10] is Concrete (k=1.35)
    // T(x=0) = 100 °C, T(x=L) = 20 °C, adiabatic Y/Z walls, zero velocity.
    let mut proj = Project {
        format_version: 1,
        name: "Composite Slab CHT".into(),
        description: String::new(),
        preset_id: None,
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.10, 0.03, 0.03],
            grid_preset: GridPreset::Custom,
            custom_cells: [40, 12, 12],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, 0.0],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::Laminar,
            smagorinsky_cs: 0.0,
            turbulent_prandtl: 0.85,
            backend_pref: SolverBackendPref::Cpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipIsothermal {
                    temperature_c: 100.0,
                },
                max_x: FaceBoundary::NoSlipIsothermal {
                    temperature_c: 20.0,
                },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };

    proj.add_part(
        "Left Copper",
        PartShape::Box {
            min: [0.0025, 0.0, 0.0],
            max: [0.050, 0.03, 0.03],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    proj.add_part(
        "Right Concrete",
        PartShape::Box {
            min: [0.050, 0.0, 0.0],
            max: [0.0975, 0.03, 0.03],
        },
        PartRole::Solid {
            material_id: "concrete_wall".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    let grid = VoxelGrid::build(&proj);
    let mut solver = CpuSolver::new(&proj, grid);
    solver.set_wall_bl_enhancement(false);
    solver.step_n(120, 12);

    // Analytical midpoint interface temperature: `(k1*100 + k2*20) / (k1 + k2)` ~ 99.72 °C!
    // Because Copper has ~290x higher conductivity than Concrete, almost the entire temperature drop happens in Concrete!
    let mid_left = solver.grid.idx(18, 6, 6);
    let mid_right = solver.grid.idx(30, 6, 6);
    let t_cu = solver.fields.temperature_c[mid_left];
    let t_conc = solver.fields.temperature_c[mid_right];
    assert!(
        t_cu > 94.0 && t_cu <= 100.01,
        "Copper half should stay near 100 °C due to high k, got {t_cu}"
    );
    assert!(
        t_conc < 68.0 && t_conc > 25.0,
        "Concrete half should carry steep linear drop, got {t_conc}"
    );
}

#[test]
fn test_boussinesq_buoyant_plume() {
    let mut proj = preset_by_id("rayleigh_benard");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [24, 24, 24];
    proj.domain.backend_pref = SolverBackendPref::Cpu;

    let mut sim = SimulationEngine::new_cpu(&proj);
    sim.step_n(90, 4);

    // Directly above the heated center block (`ix=12, iy=12, iz=8`), vertical velocity `uz` must be positive!
    let idx = sim.grid().idx(12, 12, 8);
    let uz = sim.fields().velocity[idx][2];
    let temp = sim.fields().temperature_c[idx];
    assert!(
        uz > 0.002,
        "Expected upward buoyant plume velocity uz > 0 above hot plate, got uz = {uz}"
    );
    assert!(
        temp > 20.1 && temp <= 60.1,
        "Expected bounded thermal plume temperature in (20, 60], got {temp}"
    );
}

#[test]
fn test_forced_convection_reduces_thermal_resistance() {
    let mut low = preset_by_id("cpu_heatsink");
    low.domain.grid_preset = GridPreset::Custom;
    low.domain.custom_cells = [32, 22, 18];
    low.domain.boundaries.min_x = FaceBoundary::VelocityInlet {
        velocity: [0.8, 0.0, 0.0],
        temperature_c: 25.0,
    };

    let mut high = low.clone();
    high.domain.boundaries.min_x = FaceBoundary::VelocityInlet {
        velocity: [4.5, 0.0, 0.0],
        temperature_c: 25.0,
    };

    let mut sim_low = SimulationEngine::new_cpu(&low);
    sim_low.step_n(90, 6);
    let sum_low = sim_low.summary(&low);

    let mut sim_high = SimulationEngine::new_cpu(&high);
    sim_high.step_n(90, 6);
    let sum_high = sim_high.summary(&high);

    assert!(
        sum_high.max_temp_c < sum_low.max_temp_c,
        "Higher airflow should cool CPU die more effectively: low={:.2} °C, high={:.2} °C",
        sum_low.max_temp_c,
        sum_high.max_temp_c
    );
}

#[test]
fn test_gpu_cpu_solver_parity() {
    let mut proj = preset_by_id("cpu_heatsink");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [28, 20, 16];

    let grid = VoxelGrid::build(&proj);
    let Ok(mut gpu) = GpuSolver::try_new_headless(&proj, grid.clone()) else {
        // Headless CI without Vulkan skips gracefully
        return;
    };
    let mut cpu = CpuSolver::new(&proj, grid);

    gpu.step_n(30, 4);
    cpu.step_n(30, 4);

    let mut max_temp_diff = 0.0f32;
    let mut max_vel_diff = 0.0f32;
    for i in 0..cpu.fields.temperature_c.len() {
        max_temp_diff =
            max_temp_diff.max((gpu.fields.temperature_c[i] - cpu.fields.temperature_c[i]).abs());
        let dv = (gpu.fields.velocity[i][0] - cpu.fields.velocity[i][0]).abs();
        max_vel_diff = max_vel_diff.max(dv);
    }
    assert!(
        max_temp_diff < 1.5,
        "GPU and CPU temperatures diverged by {max_temp_diff} °C"
    );
    assert!(
        max_vel_diff < 0.35,
        "GPU and CPU velocities diverged by {max_vel_diff} m/s"
    );
}

#[test]
fn test_stefan_boltzmann_radiation_cools_hot_block() {
    let mut no_rad = preset_by_id("pcb_enclosure");
    no_rad.domain.grid_preset = GridPreset::Custom;
    no_rad.domain.custom_cells = [26, 22, 18];
    no_rad.domain.radiation_enabled = false;
    no_rad.domain.radiation_ambient_c = 25.0;
    // Upgrade parts to black-anodized Al (ε = 0.85) so radiative heat loss is prominent
    for p in &mut no_rad.parts {
        if let PartRole::Solid { material_id, .. } = &mut p.role {
            *material_id = "al_6061_anodized".into();
        }
    }

    let mut with_rad = no_rad.clone();
    with_rad.domain.radiation_enabled = true;

    let mut sim_off = SimulationEngine::new_cpu(&no_rad);
    sim_off.step_n(80, 8);
    let sum_off = sim_off.summary(&no_rad);

    let mut sim_on = SimulationEngine::new_cpu(&with_rad);
    sim_on.step_n(80, 8);
    let sum_on = sim_on.summary(&with_rad);

    assert!(
        sum_on.radiation_heat_watts > 0.5,
        "Expected positive Stefan-Boltzmann radiative heat loss, got {:.3} W",
        sum_on.radiation_heat_watts
    );
    assert!(
        sum_on.max_temp_c < sum_off.max_temp_c - 1.0,
        "Surface radiation should significantly cool hot enclosure: off={:.2} °C, on={:.2} °C",
        sum_off.max_temp_c,
        sum_on.max_temp_c
    );
}

#[test]
fn test_axial_fan_pq_and_swirl() {
    let mut proj = preset_by_id("axial_fan_server");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [36, 22, 22];

    let mut sim = SimulationEngine::new_cpu(&proj);
    sim.step_n(160, 4);
    let sum = sim.summary(&proj);

    assert!(
        sum.fan_flow_cfm > 5.0,
        "Rotating axial fan should generate positive airflow through server chassis, got {:.2} CFM",
        sum.fan_flow_cfm
    );

    // Check tangential swirl velocity downstream of the rotating impeller (around ix = 8..12)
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
        max_swirl > 0.08,
        "Expected helical blade swirl downstream of axial fan (>0.08 m/s), got {:.4} m/s",
        max_swirl
    );
}

#[test]
fn test_vof_dam_break_gravity_collapse() {
    let mut proj = preset_by_id("dam_break_tank");
    proj.domain.grid_preset = GridPreset::Custom;
    proj.domain.custom_cells = [34, 14, 22];

    let mut sim = SimulationEngine::new_cpu(&proj);
    let com = |sim: &SimulationEngine| -> (f64, f64, f64) {
        let g = sim.grid();
        let f = sim.fields();
        let [nx, ny, nz] = g.dims;
        let mut mass = 0.0f64;
        let mut sx = 0.0f64;
        let mut sz = 0.0f64;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = g.idx(ix, iy, iz);
                    let a = f.liquid_alpha[i].clamp(0.0, 1.0) as f64;
                    if a > 0.0 {
                        let c = g.cell_center(ix, iy, iz);
                        mass += a;
                        sx += a * c[0] as f64;
                        sz += a * c[2] as f64;
                    }
                }
            }
        }
        (mass, sx / mass.max(1e-12), sz / mass.max(1e-12))
    };

    let (m0, cx0, cz0) = com(&sim);
    assert!(m0 > 50.0, "Initial liquid column should have >50 voxels, got {m0}");

    sim.step_n(120, 2);
    let (m1, cx1, cz1) = com(&sim);

    let rel_err = (m1 - m0).abs() / m0;
    assert!(
        rel_err < 0.015,
        "MULES VOF should conserve liquid volume within 1.5%: m0={m0:.2}, m1={m1:.2}, err={:.3}%",
        rel_err * 100.0
    );
    assert!(
        cz1 < cz0 - 0.005,
        "Water column center-of-mass should collapse downward under gravity: cz0={cz0:.4}, cz1={cz1:.4}"
    );
    assert!(
        cx1 > cx0 + 0.005,
        "Water column should surge rightward across tank floor: cx0={cx0:.4}, cx1={cx1:.4}"
    );
}

#[test]
fn test_co2_species_ventilation_dilution() {
    let mut low_vent = preset_by_id("room_hvac");
    low_vent.domain.grid_preset = GridPreset::Custom;
    low_vent.domain.custom_cells = [28, 22, 18];
    low_vent.domain.species_enabled = true;
    for p in &mut low_vent.parts {
        if let PartRole::SupplyFan { velocity, .. } = &mut p.role {
            *velocity = [0.25, 0.0, -0.35];
        }
    }

    let mut high_vent = low_vent.clone();
    for p in &mut high_vent.parts {
        if let PartRole::SupplyFan { velocity, .. } = &mut p.role {
            *velocity = [1.2, 0.0, -2.2];
        }
    }

    let mut sim_low = SimulationEngine::new_cpu(&low_vent);
    sim_low.step_n(110, 3);
    let sum_low = sim_low.summary(&low_vent);

    let mut sim_high = SimulationEngine::new_cpu(&high_vent);
    sim_high.step_n(110, 3);
    let sum_high = sim_high.summary(&high_vent);

    assert!(
        sum_low.peak_species_ppm > 450.0,
        "CO2 source should raise concentration above ambient 420 ppm, got {:.1} ppm",
        sum_low.peak_species_ppm
    );
    assert!(
        sum_high.mean_species_ppm < sum_low.mean_species_ppm,
        "Higher ventilation should dilute indoor CO2: low={:.1} ppm, high={:.1} ppm",
        sum_low.mean_species_ppm,
        sum_high.mean_species_ppm
    );
}

#[test]
fn test_tim_contact_resistance_temperature_jump() {
    // 1D steady conduction across two aluminum slabs (x in [0, 0.05] & [0.05, 0.10], k = 167 W/(m·K)).
    // Without TIM (R''_c = 0), T is linear across the interface (minimal jump between ix=19 and ix=20).
    // With dry contact / pad TIM (R''_c = 5.0 K·cm²/W = 5e-4 m²·K/W), interface thermal resistance
    // equals R_slab = 0.05 / 167 = 2.99e-4 m²·K/W on each side, so ~45% of the total 80 °C drop occurs RIGHT at the interface!
    let make_bar = |r_tim_k_cm2_w: f32| -> Project {
        let mut proj = Project {
            format_version: 1,
            name: "TIM Bar".into(),
            description: String::new(),
            preset_id: None,
            category: ScenarioCategory::ElectronicsCooling,
            domain: DomainConfig {
                min: [0.0, 0.0, 0.0],
                max: [0.10, 0.025, 0.025],
                grid_preset: GridPreset::Custom,
                custom_cells: [40, 10, 10],
                fluid_id: "air_20c".into(),
                ambient_temp_c: 20.0,
                gravity: [0.0, 0.0, 0.0],
                buoyancy_enabled: false,
                turbulence: TurbulenceModel::Laminar,
                smagorinsky_cs: 0.0,
                turbulent_prandtl: 0.85,
                backend_pref: SolverBackendPref::Cpu,
                boundaries: DomainBoundaries {
                    min_x: FaceBoundary::NoSlipIsothermal {
                        temperature_c: 100.0,
                    },
                    max_x: FaceBoundary::NoSlipIsothermal {
                        temperature_c: 20.0,
                    },
                    min_y: FaceBoundary::NoSlipAdiabatic,
                    max_y: FaceBoundary::NoSlipAdiabatic,
                    min_z: FaceBoundary::NoSlipAdiabatic,
                    max_z: FaceBoundary::NoSlipAdiabatic,
                },
                ..DomainConfig::default()
            },
            parts: Vec::new(),
            next_part_id: 1,
            probes: Vec::new(),
            next_probe_id: 1,
            custom_solids: Vec::new(),
        };
        let p1 = proj.add_part(
            "Left Al",
            PartShape::Box {
                min: [0.0025, 0.0, 0.0],
                max: [0.050, 0.025, 0.025],
            },
            PartRole::Solid {
                material_id: "al_6061".into(),
                thermal: PartThermalMode::Conduction,
            },
        );
        proj.add_part(
            "Right Al",
            PartShape::Box {
                min: [0.050, 0.0, 0.0],
                max: [0.0975, 0.025, 0.025],
            },
            PartRole::Solid {
                material_id: "al_6061".into(),
                thermal: PartThermalMode::Conduction,
            },
        );
        if let Some(p) = proj.parts.iter_mut().find(|p| p.id == p1) {
            p.contact_resistance_k_cm2_w = r_tim_k_cm2_w;
        }
        proj
    };

    let proj_ideal = make_bar(0.0);
    let mut sim_ideal = CpuSolver::new(&proj_ideal, VoxelGrid::build(&proj_ideal));
    sim_ideal.set_wall_bl_enhancement(false);
    sim_ideal.step_n(120, 12);
    let jump_ideal = sim_ideal.fields.temperature_c[sim_ideal.grid.idx(19, 5, 5)]
        - sim_ideal.fields.temperature_c[sim_ideal.grid.idx(20, 5, 5)];

    let proj_tim = make_bar(5.0);
    let mut sim_tim = CpuSolver::new(&proj_tim, VoxelGrid::build(&proj_tim));
    sim_tim.set_wall_bl_enhancement(false);
    sim_tim.step_n(120, 12);
    let jump_tim = sim_tim.fields.temperature_c[sim_tim.grid.idx(19, 5, 5)]
        - sim_tim.fields.temperature_c[sim_tim.grid.idx(20, 5, 5)];

    assert!(
        jump_ideal < 4.0,
        "Ideal bonded bar should have smooth linear gradient (~2.1 °C/cell), got jump={jump_ideal:.2} °C"
    );
    assert!(
        jump_tim > 30.0 && jump_tim < 50.0,
        "TIM R''_c = 5 K·cm²/W should produce ~37 °C interface temperature jump, got {jump_tim:.2} °C"
    );
}

#[test]
fn test_transient_thermal_inertia_ramp() {
    // Adiabatic copper cube heated at Q = 50 W with transient_thermal = true, thermal_dt_s = 1.0 s.
    // Analytical lumped ramp: ΔT = Q * t / (ρ * cp * V).
    let mut proj = Project {
        format_version: 1,
        name: "Transient Adiabatic Block".into(),
        description: String::new(),
        preset_id: None,
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.04, 0.04, 0.04],
            grid_preset: GridPreset::Custom,
            custom_cells: [10, 10, 10],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, 0.0],
            buoyancy_enabled: false,
            transient_thermal: true,
            thermal_dt_s: 1.0,
            turbulence: TurbulenceModel::Laminar,
            smagorinsky_cs: 0.0,
            backend_pref: SolverBackendPref::Cpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipAdiabatic,
                max_x: FaceBoundary::NoSlipAdiabatic,
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };
    // Fill entire interior with copper solid generating 50 W
    proj.add_part(
        "Heated Copper Block",
        PartShape::Box {
            min: [-0.01, -0.01, -0.01],
            max: [0.05, 0.05, 0.05],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::HeatPower { watts: 50.0 },
        },
    );

    let grid = VoxelGrid::build(&proj);
    let mut solver = CpuSolver::new(&proj, grid);
    solver.set_wall_bl_enhancement(false);
    solver.step_n(20, 8);

    // Copper: ρ = 8940 kg/m³, cp = 385 J/(kg·K), V = 0.04³ = 6.4e-5 m³ => C_th = 220.28 J/K
    // After t = 20 s at Q = 50 W => ΔT_exact = 1000 / 220.28 = 4.540 °C => T_exact = 24.54 °C
    let t_center = solver.fields.temperature_c[solver.grid.idx(5, 5, 5)];
    let dt_num = t_center - 20.0;
    let dt_exact = 50.0 * 20.0 / (8940.0 * 385.0 * 0.04f32.powi(3));
    let rel_err = (dt_num - dt_exact).abs() / dt_exact;
    assert!(
        (solver.fields.sim_time_s - 20.0).abs() < 1e-3,
        "Expected physical time t = 20.0 s, got {:.3} s",
        solver.fields.sim_time_s
    );
    assert!(
        rel_err < 0.05,
        "Transient adiabatic heating should match analytical ΔT={dt_exact:.3} °C within 5%, got ΔT={dt_num:.3} °C (err={:.2}%)",
        rel_err * 100.0
    );
}

#[test]
fn test_parametric_sweep_monotonic_cooling() {
    let proj = preset_by_id("cpu_heatsink");
    let rows = run_parametric_sweep(&proj, SweepParam::InletVelocity, &[1.0, 2.5, 4.5], 70, true);
    assert_eq!(rows.len(), 3);
    assert!(
        rows[0].max_temp_c > rows[1].max_temp_c && rows[1].max_temp_c > rows[2].max_temp_c,
        "Increasing airflow in parametric sweep must monotonically cool CPU die: {:?}",
        rows.iter().map(|r| r.max_temp_c).collect::<Vec<_>>()
    );
    let csv = export_sweep_csv(SweepParam::InletVelocity, &rows);
    assert!(csv.contains("inlet_velocity (m/s),max_temp_C"));
    assert_eq!(csv.lines().count(), 4);
}

#[test]
fn test_orthotropic_pcb_anisotropic_conduction() {
    // 4-layer FR-4 PCB (`fr4_pcb_multilayer`) has k_xy = 28 W/(m·K), k_z = 0.45 W/(m·K) (~62x anisotropy!).
    // Place a small fixed-temperature hotspot at the center of a cubic PCB block with isothermal 20 °C outer walls.
    // Heat must spread far more strongly laterally (+X) than vertically (+Z) at equal distance from center!
    let mut proj = Project {
        format_version: 1,
        name: "Orthotropic PCB Cube".into(),
        description: String::new(),
        preset_id: None,
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.05, 0.05, 0.05],
            grid_preset: GridPreset::Custom,
            custom_cells: [19, 19, 19],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, 0.0],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::Laminar,
            smagorinsky_cs: 0.0,
            backend_pref: SolverBackendPref::Cpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
                max_x: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
                min_y: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
                max_y: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
                min_z: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
                max_z: FaceBoundary::NoSlipIsothermal { temperature_c: 20.0 },
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };
    // Fill interior with orthotropic 4-layer PCB
    proj.add_part(
        "4-Layer PCB",
        PartShape::Box {
            min: [0.002, 0.002, 0.002],
            max: [0.048, 0.048, 0.048],
        },
        PartRole::Solid {
            material_id: "fr4_pcb_multilayer".into(),
            thermal: PartThermalMode::Conduction,
        },
    );
    // Center 100 °C heat source
    proj.add_part(
        "Hotspot",
        PartShape::Box {
            min: [0.022, 0.022, 0.022],
            max: [0.028, 0.028, 0.028],
        },
        PartRole::Solid {
            material_id: "copper_c11000".into(),
            thermal: PartThermalMode::FixedTemperature { temperature_c: 100.0 },
        },
    );

    let mut solver = CpuSolver::new(&proj, VoxelGrid::build(&proj));
    solver.set_wall_bl_enhancement(false);
    solver.step_n(90, 10);

    // Sample 4 cells away along +X (in-plane) vs +Z (through-plane) from center (9,9,9)
    let t_lateral = solver.fields.temperature_c[solver.grid.idx(13, 9, 9)];
    let t_through = solver.fields.temperature_c[solver.grid.idx(9, 9, 13)];
    assert!(
        t_lateral > t_through + 12.0,
        "Orthotropic PCB (k_xy=28, k_z=0.45) must conduct much hotter laterally than through-thickness: T_x={t_lateral:.2} °C, T_z={t_through:.2} °C"
    );
}

#[test]
fn test_robin_external_convection_and_heat_flux_walls() {
    // 1D steady wall slab along X (concrete k = 1.35 W/(m·K), Bi ~ 0.9):
    // min_x: Neumann heat flux q'' = 1000 W/m²
    // max_x: Robin external convection h = 25 W/(m²·K), T_amb = 20 °C
    // Analytical steady-state solution:
    //   T_wall_out = T_amb + q'' / h = 20 + 1000 / 25 = 60.0 °C
    //   T(ix = nx-2, half-cell inward) = 60.0 + q'' * (0.5 * dx) / k
    //   T(ix = 1) - T(ix = nx-2) = q'' * ((nx - 3) * dx) / k
    let mut proj = Project {
        format_version: 1,
        name: "Robin + Neumann Slab".into(),
        description: String::new(),
        preset_id: None,
        category: ScenarioCategory::ElectronicsCooling,
        domain: DomainConfig {
            min: [0.0, 0.0, 0.0],
            max: [0.048, 0.048, 0.048],
            grid_preset: GridPreset::Custom,
            custom_cells: [12, 12, 12],
            fluid_id: "air_20c".into(),
            ambient_temp_c: 20.0,
            gravity: [0.0, 0.0, 0.0],
            buoyancy_enabled: false,
            turbulence: TurbulenceModel::Laminar,
            smagorinsky_cs: 0.0,
            backend_pref: SolverBackendPref::Cpu,
            boundaries: DomainBoundaries {
                min_x: FaceBoundary::NoSlipHeatFlux { flux_w_m2: 1000.0 },
                max_x: FaceBoundary::NoSlipConvection {
                    h_w_m2k: 25.0,
                    ambient_temp_c: 20.0,
                },
                min_y: FaceBoundary::NoSlipAdiabatic,
                max_y: FaceBoundary::NoSlipAdiabatic,
                min_z: FaceBoundary::NoSlipAdiabatic,
                max_z: FaceBoundary::NoSlipAdiabatic,
            },
            ..DomainConfig::default()
        },
        parts: Vec::new(),
        next_part_id: 1,
        probes: Vec::new(),
        next_probe_id: 1,
        custom_solids: Vec::new(),
    };
    // Interior slab (ix = 1..10, iy = 1..10, iz = 1..10) leaving outer boundary shell intact
    proj.add_part(
        "Concrete Wall Slab",
        PartShape::Box {
            min: [0.004, 0.004, 0.004],
            max: [0.044, 0.044, 0.044],
        },
        PartRole::Solid {
            material_id: "concrete_wall".into(),
            thermal: PartThermalMode::Conduction,
        },
    );

    let mut solver = CpuSolver::new(&proj, VoxelGrid::build(&proj));
    solver.set_wall_bl_enhancement(false);
    solver.step_n(220, 12);

    let dx = solver.grid.dx;
    let k = 1.35f32;
    let t_hot = solver.fields.temperature_c[solver.grid.idx(1, 6, 6)];
    let t_conv = solver.fields.temperature_c[solver.grid.idx(10, 6, 6)];
    let t_conv_exact = 20.0 + 1000.0 * (1.0 / 25.0 + 0.5 * dx / k);
    let dt_slab_exact = 1000.0 * (9.0 * dx) / k;
    let dt_slab_num = t_hot - t_conv;

    assert!(
        (t_conv - t_conv_exact).abs() < 1.5,
        "Robin convection cell should match analytical T = {t_conv_exact:.2} °C within 1.5 °C, got {t_conv:.2} °C"
    );
    assert!(
        (dt_slab_num - dt_slab_exact).abs() < 1.5,
        "Fourier slab drop should match analytical ΔT = {dt_slab_exact:.2} °C within 1.5 °C, got {dt_slab_num:.2} °C"
    );
}

#[test]
fn test_checkpoint_save_and_restore_roundtrip() {
    let mut proj = preset_by_id("cpu_heatsink");
    proj.domain.grid_preset = GridPreset::Fast;
    proj.add_probe("CPU TC", proj.domain.center());

    let mut engine = SimulationEngine::new_cpu(&proj);
    engine.step_n(35, 4);
    engine.record_probes(&proj);

    let orig_step = engine.step_count();
    let orig_time = engine.fields().sim_time_s;
    let orig_temps = engine.fields().temperature_c.clone();
    let orig_vels = engine.fields().velocity.clone();

    let bytes = save_checkpoint_bytes(&proj, &engine).expect("save checkpoint");
    let (loaded_proj, ckpt_opt) = load_checkpoint_bytes(&bytes).expect("load checkpoint");
    let ckpt = ckpt_opt.expect("checkpoint payload present");
    assert_eq!(ckpt.step_count, orig_step);
    assert!((ckpt.fields.sim_time_s - orig_time).abs() < 1e-6);
    assert_eq!(ckpt.probe_history.len(), 1);

    let mut restored = SimulationEngine::new_cpu(&loaded_proj);
    restored.restore_checkpoint(ckpt);
    assert_eq!(restored.step_count(), orig_step);
    assert_eq!(restored.fields().temperature_c, orig_temps);
    assert_eq!(restored.fields().velocity, orig_vels);

    // Stepping further from the restored checkpoint must advance smoothly without NaNs
    let res = restored.step_n(10, 4);
    assert_eq!(restored.step_count(), orig_step + 10);
    assert!(res.max_temp_c.is_finite() && res.max_speed_m_s.is_finite());
}

#[test]
fn test_altitude_air_density_derating() {
    let mut sea = preset_by_id("cpu_heatsink");
    sea.domain.grid_preset = GridPreset::Custom;
    sea.domain.custom_cells = [30, 20, 16];
    sea.domain.altitude_m = 0.0;

    let mut high_alt = sea.clone();
    high_alt.domain.altitude_m = 3000.0;

    let rho_sea = sea.domain.fluid().density;
    let rho_alt = high_alt.domain.fluid().density;
    assert!(
        rho_alt < rho_sea * 0.78 && rho_alt > rho_sea * 0.70,
        "Expected ~26% air density reduction at 3000 m ASL: sea={rho_sea:.3}, alt={rho_alt:.3}"
    );

    let mut sim_sea = SimulationEngine::new_cpu(&sea);
    sim_sea.step_n(90, 6);
    let t_sea = sim_sea.summary(&sea).max_temp_c;

    let mut sim_alt = SimulationEngine::new_cpu(&high_alt);
    sim_alt.step_n(90, 6);
    let t_alt = sim_alt.summary(&high_alt).max_temp_c;

    assert!(
        t_alt > t_sea + 0.5,
        "Thinner high-altitude air (3000 m) must yield higher CPU die temperature: sea={t_sea:.2} °C, 3000m={t_alt:.2} °C"
    );
}
