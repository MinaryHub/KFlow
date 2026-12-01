use kflow_model::{
    preset_by_id, DomainBoundaries, DomainConfig, FaceBoundary, GridPreset, PartRole, PartShape,
    PartThermalMode, Project, ScenarioCategory, SolverBackendPref, TurbulenceModel,
};
use kflow_solver::{CpuSolver, GpuSolver, SimulationEngine, VoxelGrid};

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
