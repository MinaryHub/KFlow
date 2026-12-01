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
