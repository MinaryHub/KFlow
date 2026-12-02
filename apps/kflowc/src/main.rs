//! `kflowc`: Headless command-line companion for batch CFD/CHT runs, file conversion,
//! PNG rendering, VTK/CSV/Report export, and analytical validation.

use std::path::Path;

use kflow_kreate::read_kreate_or_cad_file;
use kflow_model::{list_presets, preset_by_id, GridPreset, Language, Project, SolverBackendPref};
use kflow_render::{render_headless_png, OrbitCamera, ViewportSettings};
use kflow_solver::{
    export_grid_study_csv, export_markdown_report, export_slice_csv, export_sweep_csv, export_vtk,
    load_checkpoint_file, run_grid_independence_study, run_parametric_sweep, save_checkpoint_file,
    FieldKind, SimulationEngine, SweepParam,
};

fn print_help() {
    println!(
        "kflowc {} — KFlow Headless CFD & Conjugate Heat Transfer CLI\n\
         \n\
         USAGE:\n\
           kflowc presets\n\
           kflowc validate\n\
           kflowc run [--preset <ID> | --file <PATH>] [--steps <N>] [--grid fast|standard|fine|ultra]\n\
                      [--cpu] [--vectors] [--no-contours] [--save <OUT.kflow>] [--vtk <OUT.vtk>] [--csv <OUT.csv>] [--report <OUT.md>] [--png <OUT.png>]\n\
           kflowc sweep [--preset <ID> | --file <PATH>] --param <inlet_velocity|heat_scale|ambient_temp_c|contact_resistance>\n\
                        --values <v1,v2,...> [--steps <N>] [--full-grid] [--csv <OUT.csv>]\n\
           kflowc grid-study [--preset <ID> | --file <PATH>] [--steps <N>] [--csv <OUT.csv>]\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return;
    }
    if args[0] == "-V" || args[0] == "--version" {
        println!("kflowc {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    match args[0].as_str() {
        "presets" => {
            for p in list_presets() {
                println!("{:<18}  {} ({})", p.id, p.title_ko, p.title_en);
            }
        }
        "validate" => {
            if let Err(e) = run_validation_suite() {
                eprintln!("VALIDATION FAILED: {e}");
                std::process::exit(1);
            }
        }
        "run" => {
            if let Err(e) = cmd_run(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "sweep" => {
            if let Err(e) = cmd_sweep(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        "grid-study" => {
            if let Err(e) = cmd_grid_study(&args[1..]) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("unknown subcommand `{other}`");
            print_help();
            std::process::exit(2);
        }
    }
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut preset = "cpu_heatsink".to_string();
    let mut file_path: Option<String> = None;
    let mut steps = 160usize;
    let mut grid_override: Option<GridPreset> = None;
    let mut force_cpu = false;
    let mut out_save: Option<String> = None;
    let mut out_vtk: Option<String> = None;
    let mut out_csv: Option<String> = None;
    let mut out_report: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut field_str = "temperature".to_string();
    let mut show_vectors = false;
    let mut show_contours = true;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--preset" => preset = it.next().ok_or("--preset needs ID")?.clone(),
            "--file" => file_path = Some(it.next().ok_or("--file needs PATH")?.clone()),
            "--steps" => {
                steps = it
                    .next()
                    .ok_or("--steps needs N")?
                    .parse()
                    .map_err(|_| "invalid --steps")?
            }
            "--grid" => {
                let g = it.next().ok_or("--grid needs value")?;
                grid_override = Some(match g.as_str() {
                    "fast" => GridPreset::Fast,
                    "fine" => GridPreset::Fine,
                    "ultra" => GridPreset::Ultra,
                    _ => GridPreset::Standard,
                });
            }
            "--cpu" => force_cpu = true,
            "--vectors" => show_vectors = true,
            "--no-contours" => show_contours = false,
            "--save" => out_save = Some(it.next().ok_or("--save needs PATH")?.clone()),
            "--field" => field_str = it.next().ok_or("--field needs name")?.clone(),
            "--vtk" => out_vtk = Some(it.next().ok_or("--vtk needs PATH")?.clone()),
            "--csv" => out_csv = Some(it.next().ok_or("--csv needs PATH")?.clone()),
            "--report" => out_report = Some(it.next().ok_or("--report needs PATH")?.clone()),
            "--png" => out_png = Some(it.next().ok_or("--png needs PATH")?.clone()),
            other => return Err(format!("unknown option `{other}`")),
        }
    }

    let mut restored_ckpt = None;
    let mut project = if let Some(fp) = &file_path {
        let p = Path::new(fp);
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if ext == "kflow" || ext == "json" {
            let (proj, ckpt) = load_checkpoint_file(p)?;
            restored_ckpt = ckpt;
            proj
        } else {
            let mut base = Project::default();
            base.parts = read_kreate_or_cad_file(p, None, 1)?;
            base.name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Model")
                .to_string();
            base.fit_domain_around_parts(0.6, 1.4, 0.5);
            base
        }
    } else {
        preset_by_id(&preset)
    };

    if let Some(gp) = grid_override {
        project.domain.grid_preset = gp;
        restored_ckpt = None;
    }
    if force_cpu {
        project.domain.backend_pref = SolverBackendPref::Cpu;
    }

    let mut engine = SimulationEngine::new(&project, None);
    if let Some(ckpt) = restored_ckpt {
        let step0 = ckpt.step_count;
        engine.restore_checkpoint(ckpt);
        println!("[KFlow] Restored checkpoint at step {step0}");
    }
    println!(
        "[KFlow] Project: {} | Grid: {:?} ({:.2} mm) | Backend: {}",
        project.name,
        engine.grid().dims,
        engine.grid().dx * 1000.0,
        engine.backend_label()
    );

    let chunk = 40usize;
    let mut done = 0usize;
    while done < steps {
        let c = (steps - done).min(chunk);
        let res = engine.step_n(c, 5);
        engine.record_probes(&project);
        done += c;
        println!(
            "  step {:>4}/{} | vel_res={:.4e} | dT={:.4} °C | T_max={:.2} °C | |u|_max={:.2} m/s",
            res.step, steps, res.velocity_residual, res.thermal_delta_c, res.max_temp_c, res.max_speed_m_s
        );
    }

    let sum = engine.summary(&project);
    println!(
        "[Result] Verdict: {} | Peak Temp: {:.2} °C | R_theta: {} | Nu: {:.2} | dP: {:.2} Pa | Q_rad: {:.2} W | Fan: {:.1} CFM | CO2: {:.0}/{:.0} ppm | VOF: {:.2} L",
        sum.overall_verdict.label(false),
        sum.max_temp_c,
        sum.thermal_resistance_k_w
            .map(|r| format!("{r:.4} K/W"))
            .unwrap_or_else(|| "-".into()),
        sum.nusselt_number,
        sum.pressure_drop_pa,
        sum.radiation_heat_watts,
        sum.fan_flow_cfm,
        sum.mean_species_ppm,
        sum.peak_species_ppm,
        sum.liquid_volume_liters,
    );

    if let Some(sp) = out_save {
        save_checkpoint_file(Path::new(&sp), &project, &engine)?;
        println!("  wrote Checkpoint -> {sp}");
    }
    if let Some(vp) = out_vtk {
        std::fs::write(&vp, export_vtk(engine.grid(), engine.fields()))
            .map_err(|e| e.to_string())?;
        println!("  wrote VTK -> {vp}");
    }
    if let Some(cp) = out_csv {
        let mid_y = engine.grid().dims[1] / 2;
        std::fs::write(&cp, export_slice_csv(engine.grid(), engine.fields(), 1, mid_y))
            .map_err(|e| e.to_string())?;
        println!("  wrote CSV -> {cp}");
    }
    if let Some(rp) = out_report {
        std::fs::write(&rp, export_markdown_report(&project, &sum, Language::Ko))
            .map_err(|e| e.to_string())?;
        println!("  wrote Report -> {rp}");
    }
    if let Some(pp) = out_png {
        let mut vs = ViewportSettings::default();
        vs.show_vectors = show_vectors;
        vs.show_contours = show_contours;
        vs.field = match field_str.as_str() {
            "velocity" => FieldKind::VelocityMag,
            "pressure" => FieldKind::Pressure,
            "vorticity" => FieldKind::Vorticity,
            "air_age" => FieldKind::AirAge,
            "liquid_alpha" => FieldKind::LiquidFraction,
            "species_ppm" => FieldKind::SpeciesConc,
            _ => {
                if project.domain.multiphase_vof {
                    FieldKind::LiquidFraction
                } else {
                    FieldKind::Temperature
                }
            }
        };
        if vs.field == FieldKind::LiquidFraction {
            vs.colormap = kflow_solver::ColormapKind::Turbo;
            vs.show_streamlines = false;
            vs.show_particles = false;
        } else if vs.field == FieldKind::SpeciesConc {
            vs.colormap = kflow_solver::ColormapKind::Viridis;
        }
        let mut cam = OrbitCamera::default();
        cam.fit_bounds(project.domain.min, project.domain.max);
        let png = render_headless_png(
            &project,
            engine.grid(),
            engine.fields(),
            &vs,
            &cam,
            1280,
            760,
        )?;
        std::fs::write(&pp, png).map_err(|e| e.to_string())?;
        println!("  wrote PNG -> {pp}");
    }

    Ok(())
}

fn run_validation_suite() -> Result<(), String> {
    println!("Running KFlow Multiphysics CFD & Conjugate Heat Transfer Validation Suite...");
    for id in [
        "cpu_heatsink",
        "pcb_enclosure",
        "room_hvac",
        "wind_tunnel",
        "axial_fan_server",
        "dam_break_tank",
    ] {
        let mut p = preset_by_id(id);
        p.domain.grid_preset = GridPreset::Fast;
        let mut sim = SimulationEngine::new(&p, None);
        let res = sim.step_n(80, 4);
        let sum = sim.summary(&p);
        if !res.max_temp_c.is_finite() || !res.max_speed_m_s.is_finite() {
            return Err(format!("preset `{id}` produced non-finite fields"));
        }
        println!(
            "  [PASS] {:<18} | backend={} | T_max={:.2} °C | |u|_max={:.2} m/s | Q_rad={:.2} W | Fan={:.1} CFM | CO2={:.0} ppm | VOF={:.2} L",
            id,
            sim.backend_label(),
            sum.max_temp_c,
            sum.max_velocity_m_s,
            sum.radiation_heat_watts,
            sum.fan_flow_cfm,
            sum.peak_species_ppm,
            sum.liquid_volume_liters,
        );
    }
    println!("All validation checks passed.");
    Ok(())
}

fn cmd_sweep(args: &[String]) -> Result<(), String> {
    let mut preset = "cpu_heatsink".to_string();
    let mut file_path: Option<String> = None;
    let mut param_str = "inlet_velocity".to_string();
    let mut values_str = "1.0,2.5,4.5".to_string();
    let mut steps = 90usize;
    let mut fast_grid = true;
    let mut out_csv: Option<String> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--preset" => preset = it.next().ok_or("--preset needs ID")?.clone(),
            "--file" => file_path = Some(it.next().ok_or("--file needs PATH")?.clone()),
            "--param" => param_str = it.next().ok_or("--param needs name")?.clone(),
            "--values" => values_str = it.next().ok_or("--values needs v1,v2,...")?.clone(),
            "--steps" => {
                steps = it
                    .next()
                    .ok_or("--steps needs N")?
                    .parse()
                    .map_err(|_| "invalid --steps")?
            }
            "--full-grid" => fast_grid = false,
            "--csv" => out_csv = Some(it.next().ok_or("--csv needs PATH")?.clone()),
            other => return Err(format!("unknown option `{other}`")),
        }
    }

    let param = SweepParam::from_id(&param_str)
        .ok_or_else(|| format!("unknown --param `{param_str}` (use inlet_velocity|heat_scale|ambient_temp_c|contact_resistance)"))?;
    let values: Vec<f32> = values_str
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .collect();
    if values.is_empty() {
        return Err("no numeric values parsed from --values".into());
    }

    let project = if let Some(fp) = &file_path {
        Project::load_file(Path::new(fp))?
    } else {
        preset_by_id(&preset)
    };

    println!(
        "[KFlow Sweep] Project: {} | Param: {} ({}) | Points: {:?} | Steps: {}",
        project.name,
        param.id(),
        param.unit(),
        values,
        steps
    );
    let rows = run_parametric_sweep(&project, param, &values, steps, fast_grid);
    println!(
        "  {:>10} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8} | {:>8} | {}",
        param.unit(),
        "T_max °C",
        "T_fl °C",
        "R_th K/W",
        "dP Pa",
        "Q_rad W",
        "Fan CFM",
        "Verdict"
    );
    println!("  {}", "-".repeat(86));
    for r in &rows {
        let rt = r
            .thermal_resistance_k_w
            .map(|v| format!("{v:>9.4}"))
            .unwrap_or_else(|| format!("{:>9}", "-"));
        println!(
            "  {:>10.3} | {:>9.2} | {:>9.2} | {} | {:>9.2} | {:>8.2} | {:>8.1} | {}",
            r.param_value,
            r.max_temp_c,
            r.mean_fluid_temp_c,
            rt,
            r.pressure_drop_pa,
            r.radiation_heat_watts,
            r.fan_flow_cfm,
            r.verdict.label(false)
        );
    }

    if let Some(cp) = out_csv {
        std::fs::write(&cp, export_sweep_csv(param, &rows)).map_err(|e| e.to_string())?;
        println!("  wrote Sweep CSV -> {cp}");
    }
    Ok(())
}

fn cmd_grid_study(args: &[String]) -> Result<(), String> {
    let mut preset = "cpu_heatsink".to_string();
    let mut file_path: Option<String> = None;
    let mut steps = 80usize;
    let mut out_csv: Option<String> = None;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--preset" => preset = it.next().ok_or("--preset needs ID")?.clone(),
            "--file" => file_path = Some(it.next().ok_or("--file needs PATH")?.clone()),
            "--steps" => {
                steps = it
                    .next()
                    .ok_or("--steps needs N")?
                    .parse()
                    .map_err(|_| "invalid --steps")?
            }
            "--csv" => out_csv = Some(it.next().ok_or("--csv needs PATH")?.clone()),
            other => return Err(format!("unknown option `{other}`")),
        }
    }

    let project = if let Some(fp) = &file_path {
        Project::load_file(Path::new(fp))?
    } else {
        preset_by_id(&preset)
    };

    println!(
        "[KFlow Grid-Independence Study] Project: {} | Levels: Fast -> Standard -> Fine | Steps: {}",
        project.name, steps
    );
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let rows = run_grid_independence_study(&project, steps, &cancel, |done, total| {
        if done > 0 {
            println!("  completed level {done}/{total}");
        }
    });
    println!(
        "  {:<10} | {:>14} | {:>8} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Preset", "Grid", "dx (mm)", "T_max °C", "R_th K/W", "dP Pa", "GCI (%)"
    );
    println!("  {}", "-".repeat(82));
    for r in &rows {
        let rt = r
            .thermal_resistance_k_w
            .map(|v| format!("{v:>9.4}"))
            .unwrap_or_else(|| format!("{:>9}", "-"));
        let gci = r
            .gci_pct
            .map(|v| format!("{v:>7.2}%"))
            .unwrap_or_else(|| format!("{:>8}", "-"));
        println!(
            "  {:<10} | {:>3}x{:>3}x{:<4} | {:>8.2} | {:>9.2} | {} | {:>9.2} | {}",
            r.preset_label,
            r.dims[0],
            r.dims[1],
            r.dims[2],
            r.cell_size_mm,
            r.max_temp_c,
            rt,
            r.pressure_drop_pa,
            gci
        );
    }
    if let Some(cp) = out_csv {
        std::fs::write(&cp, export_grid_study_csv(&rows)).map_err(|e| e.to_string())?;
        println!("  wrote Grid Study CSV -> {cp}");
    }
    Ok(())
}
