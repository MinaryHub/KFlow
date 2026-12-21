//! `kflowc`: Headless command-line companion for pure 3D Fluid Dynamics (CFD) batch runs,
//! file conversion, PNG rendering, VTK/CSV/Report export, and validation.

use std::path::Path;

use kflow_kreate::read_kreate_or_cad_file;
use kflow_model::{
    list_presets, preset_by_id, GridPreset, Language, Project, SolverBackendPref,
    SolverPrecisionMode,
};
use kflow_render::{render_headless_png, OrbitCamera, ViewportSettings};
use kflow_solver::{
    encode_png_base64, export_client_html_report, export_grid_study_csv, export_markdown_report,
    export_slice_csv, export_sweep_csv, export_vti_xml, export_vtk, export_vv_markdown_report,
    load_checkpoint_file, run_grid_independence_study, run_parametric_sweep,
    run_vv_benchmark_suite, save_checkpoint_file, FieldKind, SimulationEngine, SweepParam,
};
use kflow_updater::{
    check_for_update, cleanup_previous_update, download_and_install_update, InstallOutcome,
    TargetPlatform, UpdateCheck,
};

fn print_help() {
    println!(
        "kflowc {} — KFlow Headless 3D Fluid Dynamics (CFD) CLI\n\
         \n\
         USAGE:\n\
           kflowc presets\n\
           kflowc validate [--report <OUT.md>]\n\
           kflowc update [--check] [--force]\n\
           kflowc run [--preset <ID> | --file <PATH>] [--steps <N>] [--grid fast|standard|fine|ultra|contract]\n\
                      [--precision balanced|high] [--cpu] [--field velocity|mean_velocity|pressure|vorticity|q_criterion|vel_rms|wss|y_plus|nut|air_age|liquid_alpha|species_ppm|temperature]\n\
                      [--vectors] [--no-contours] [--save <OUT.kflow>] [--vti <OUT.vti>] [--vtk <OUT.vtk>] [--csv <OUT.csv>] [--report <OUT.md>] [--html-report <OUT.html>] [--png <OUT.png>]\n\
           kflowc sweep [--preset <ID> | --file <PATH>] --param <inlet_velocity|fan_pressure|porous_resistance|altitude_m>\n\
                        --values <v1,v2,...> [--steps <N>] [--full-grid] [--csv <OUT.csv>]\n\
           kflowc grid-study [--preset <ID> | --file <PATH>] [--steps <N>] [--csv <OUT.csv>]\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    cleanup_previous_update();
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
            if let Err(e) = run_validation_suite(&args[1..]) {
                eprintln!("VALIDATION FAILED: {e}");
                std::process::exit(1);
            }
        }
        "update" => {
            if let Err(e) = cmd_update(&args[1..]) {
                eprintln!("update error: {e}");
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
    let mut preset = "wind_tunnel".to_string();
    let mut file_path: Option<String> = None;
    let mut steps = 160usize;
    let mut grid_override: Option<GridPreset> = None;
    let mut precision_override: Option<SolverPrecisionMode> = None;
    let mut force_cpu = false;
    let mut out_save: Option<String> = None;
    let mut out_vti: Option<String> = None;
    let mut out_vtk: Option<String> = None;
    let mut out_csv: Option<String> = None;
    let mut out_report: Option<String> = None;
    let mut out_html_report: Option<String> = None;
    let mut out_png: Option<String> = None;
    let mut field_str = "auto".to_string();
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
                    "contract" => GridPreset::Contract,
                    _ => GridPreset::Standard,
                });
            }
            "--precision" => {
                let pm = it.next().ok_or("--precision needs balanced|high")?;
                precision_override = Some(match pm.to_ascii_lowercase().as_str() {
                    "high" | "fp32" | "d3q27" | "cumulant" => {
                        SolverPrecisionMode::HighPrecisionFp32
                    }
                    "balanced" | "fp16" | "d3q19" => SolverPrecisionMode::Balanced,
                    other => return Err(format!("unknown --precision `{other}` (expected balanced|high)")),
                });
            }
            "--cpu" => force_cpu = true,
            "--vectors" => show_vectors = true,
            "--no-contours" => show_contours = false,
            "--save" => out_save = Some(it.next().ok_or("--save needs PATH")?.clone()),
            "--field" => field_str = it.next().ok_or("--field needs name")?.clone(),
            "--vti" => out_vti = Some(it.next().ok_or("--vti needs PATH")?.clone()),
            "--vtk" => out_vtk = Some(it.next().ok_or("--vtk needs PATH")?.clone()),
            "--csv" => out_csv = Some(it.next().ok_or("--csv needs PATH")?.clone()),
            "--report" => out_report = Some(it.next().ok_or("--report needs PATH")?.clone()),
            "--html-report" => {
                out_html_report = Some(it.next().ok_or("--html-report needs PATH")?.clone())
            }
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
    if let Some(pm) = precision_override {
        project.domain.precision_mode = pm;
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
        "[KFlow] Project: {} | Grid: {:?} ({:.2} mm) | Backend: {} | Tier: {} | Turb: {:?}",
        project.name,
        engine.grid().dims,
        engine.grid().dx * 1000.0,
        engine.backend_label(),
        project.domain.precision_mode.label(false),
        project.domain.turbulence
    );

    let chunk = 40usize;
    let mut done = 0usize;
    while done < steps {
        let c = (steps - done).min(chunk);
        let res = engine.step_n(c);
        engine.record_probes(&project);
        done += c;
        println!(
            "  step {:>4}/{} | vel_res={:.4e} | |u|_max={:.2} m/s | dP={:.2} Pa",
            res.step, steps, res.velocity_residual, res.max_speed_m_s, res.pressure_drop_pa
        );
    }

    let sum = engine.summary(&project);
    println!(
        "[Result] Verdict: {} | |u|_max: {:.2} m/s | dP: {:.2} Pa | Cd: {:.3} | Re: {:.0} | y+: {:.1} | WSS_max: {:.3} Pa | Fan: {:.1} CFM | CO2: {:.0}/{:.0} ppm | VOF: {:.2} L",
        sum.overall_verdict.label(false),
        sum.max_velocity_m_s,
        sum.pressure_drop_pa,
        sum.drag_coeff_cd,
        sum.reynolds_number,
        sum.mean_y_plus,
        sum.max_wss_pa,
        sum.fan_flow_cfm,
        sum.mean_species_ppm,
        sum.peak_species_ppm,
        sum.liquid_volume_liters,
    );
    if sum.mrf_torque_nm > 1e-5 {
        println!(
            "  [MRF Rotor] Torque: {:.4} N*m | Shaft Power: {:.2} W",
            sum.mrf_torque_nm, sum.mrf_shaft_power_w
        );
    }

    if let Some(sp) = out_save {
        save_checkpoint_file(Path::new(&sp), &project, &engine)?;
        println!("  wrote Checkpoint -> {sp}");
    }
    if let Some(vp) = out_vti {
        let fluid = project.domain.fluid();
        std::fs::write(
            &vp,
            export_vti_xml(
                engine.grid(),
                engine.fields(),
                fluid.kinematic_viscosity,
                fluid.density,
            ),
        )
        .map_err(|e| e.to_string())?;
        println!("  wrote ParaView VTI -> {vp}");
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
    if let Some(hp) = out_html_report {
        let mut shots: Vec<(&str, String)> = Vec::new();
        let mut cam_iso = OrbitCamera::default();
        cam_iso.fit_bounds(project.domain.min, project.domain.max);
        let vs_vel = ViewportSettings::default();
        if let Ok(png) = render_headless_png(
            &project,
            engine.grid(),
            engine.fields(),
            &vs_vel,
            &cam_iso,
            960,
            560,
        ) {
            shots.push(("1. 3D Isometric Velocity Streamlines", encode_png_base64(&png)));
        }
        let mut vs_p = ViewportSettings::default();
        vs_p.field = if project.domain.thermal_enabled {
            FieldKind::TemperatureC
        } else {
            FieldKind::Pressure
        };
        vs_p.colormap = if project.domain.thermal_enabled {
            kflow_solver::ColormapKind::Inferno
        } else {
            kflow_solver::ColormapKind::Coolwarm
        };
        let mut cam_side = cam_iso.clone();
        cam_side.yaw = -std::f32::consts::FRAC_PI_2;
        cam_side.pitch = 0.08;
        if let Ok(png) = render_headless_png(
            &project,
            engine.grid(),
            engine.fields(),
            &vs_p,
            &cam_side,
            960,
            560,
        ) {
            let cap = if project.domain.thermal_enabled {
                "2. Side Section — Temperature & CHT (°C)"
            } else {
                "2. Side Section — Static Pressure Δp (Pa)"
            };
            shots.push((cap, encode_png_base64(&png)));
        }
        let html = export_client_html_report(
            &project,
            &sum,
            &engine.history,
            &engine.probe_history,
            None,
            &shots,
            Language::Ko,
        );
        std::fs::write(&hp, html).map_err(|e| e.to_string())?;
        println!("  wrote Client HTML/PDF Report -> {hp}");
    }
    if let Some(pp) = out_png {
        let mut vs = ViewportSettings::default();
        vs.show_vectors = show_vectors;
        vs.show_contours = show_contours;
        vs.field = match field_str.as_str() {
            "velocity" => FieldKind::VelocityMag,
            "mean_velocity" => FieldKind::MeanVelocityMag,
            "pressure" => FieldKind::Pressure,
            "vorticity" => FieldKind::Vorticity,
            "q_criterion" => FieldKind::QCriterion,
            "vel_rms" => FieldKind::TurbulenceRms,
            "wss" => FieldKind::WallShearStress,
            "y_plus" => FieldKind::YPlus,
            "nut" => FieldKind::TurbulentViscosity,
            "air_age" => FieldKind::AirAge,
            "liquid_alpha" => FieldKind::LiquidFraction,
            "species_ppm" => FieldKind::SpeciesConc,
            "temperature" | "temp" => FieldKind::TemperatureC,
            _ => {
                if project.domain.multiphase_vof {
                    FieldKind::LiquidFraction
                } else if project.domain.thermal_enabled {
                    FieldKind::TemperatureC
                } else if project.domain.species_enabled {
                    FieldKind::SpeciesConc
                } else {
                    FieldKind::VelocityMag
                }
            }
        };
        if vs.field == FieldKind::LiquidFraction {
            vs.colormap = kflow_solver::ColormapKind::Turbo;
            vs.show_streamlines = false;
            vs.show_particles = false;
        } else if matches!(
            vs.field,
            FieldKind::SpeciesConc | FieldKind::TurbulenceRms | FieldKind::YPlus
        ) {
            vs.colormap = kflow_solver::ColormapKind::Viridis;
        } else if vs.field == FieldKind::Pressure {
            vs.colormap = kflow_solver::ColormapKind::Coolwarm;
        } else if matches!(vs.field, FieldKind::WallShearStress | FieldKind::TemperatureC) {
            vs.colormap = kflow_solver::ColormapKind::Inferno;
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

fn run_validation_suite(args: &[String]) -> Result<(), String> {
    let mut out_report: Option<String> = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--report" => out_report = Some(it.next().ok_or("--report needs PATH")?.clone()),
            other => return Err(format!("unknown validate option `{other}`")),
        }
    }

    println!("Running KFlow Pure 3D Fluid Dynamics (CFD) Validation Suite...");
    for id in [
        "wind_tunnel",
        "axial_fan_duct",
        "dam_break_tank",
        "room_ventilation",
        "pipe_manifold",
        "urban_wind",
    ] {
        let mut p = preset_by_id(id);
        p.domain.grid_preset = GridPreset::Fast;
        let mut sim = SimulationEngine::new(&p, None);
        let res = sim.step_n(80);
        let sum = sim.summary(&p);
        if !res.max_speed_m_s.is_finite() || !res.pressure_drop_pa.is_finite() {
            return Err(format!("preset `{id}` produced non-finite fields"));
        }
        println!(
            "  [PASS] {:<18} | backend={} | |u|_max={:.2} m/s | dP={:.2} Pa | Cd={:.3} | y+={:.1} | Fan={:.1} CFM | CO2={:.0} ppm | VOF={:.2} L",
            id,
            sim.backend_label(),
            sum.max_velocity_m_s,
            sum.pressure_drop_pa,
            sum.drag_coeff_cd,
            sum.mean_y_plus,
            sum.fan_flow_cfm,
            sum.peak_species_ppm,
            sum.liquid_volume_liters,
        );
    }

    println!("\nRunning Commercial V&V Analytical & Literature Benchmarks...");
    let vv = run_vv_benchmark_suite();
    let mut failed = Vec::new();
    for b in &vv {
        let tag = if b.passed { "PASS" } else { "FAIL" };
        println!(
            "  [{tag}] {:<20} | {} | {}: meas={:.4} exp={:.4} {} (err={:.2}%) | {}",
            b.id,
            b.title,
            b.metric_name,
            b.measured,
            b.expected,
            b.unit,
            b.error_pct,
            b.notes,
        );
        if !b.passed {
            failed.push(b.id.clone());
        }
    }

    if let Some(rp) = out_report {
        std::fs::write(&rp, export_vv_markdown_report(&vv)).map_err(|e| e.to_string())?;
        println!("  wrote V&V Report -> {rp}");
    }

    if !failed.is_empty() {
        return Err(format!("V&V benchmarks failed: {}", failed.join(", ")));
    }
    println!("All fluid CFD & V&V benchmark checks passed.");
    Ok(())
}

fn cmd_sweep(args: &[String]) -> Result<(), String> {
    let mut preset = "wind_tunnel".to_string();
    let mut file_path: Option<String> = None;
    let mut param_str = "inlet_velocity".to_string();
    let mut values_str = "5.0,10.0,15.0".to_string();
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

    let param = SweepParam::from_id(&param_str).ok_or_else(|| {
        format!("unknown --param `{param_str}` (use inlet_velocity|fan_pressure|porous_resistance|altitude_m)")
    })?;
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
        "  {:>10} | {:>9} | {:>9} | {:>8} | {:>8} | {:>8} | {}",
        param.unit(),
        "|u|_max",
        "dP Pa",
        "Cd",
        "Fan CFM",
        "Dead %",
        "Verdict"
    );
    println!("  {}", "-".repeat(78));
    for r in &rows {
        println!(
            "  {:>10.3} | {:>9.2} | {:>9.2} | {:>8.3} | {:>8.1} | {:>7.1}% | {}",
            r.param_value,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            r.fan_flow_cfm,
            r.dead_zone_pct,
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
    let mut preset = "wind_tunnel".to_string();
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
        "  {:<10} | {:>14} | {:>8} | {:>9} | {:>9} | {:>8} | {:>8}",
        "Preset", "Grid", "dx (mm)", "|u|_max", "dP Pa", "Cd", "GCI (%)"
    );
    println!("  {}", "-".repeat(80));
    for r in &rows {
        let gci = r
            .gci_pct
            .map(|v| format!("{v:>7.2}%"))
            .unwrap_or_else(|| format!("{:>8}", "-"));
        println!(
            "  {:<10} | {:>3}x{:>3}x{:<4} | {:>8.2} | {:>9.2} | {:>9.2} | {:>8.3} | {}",
            r.preset_label,
            r.dims[0],
            r.dims[1],
            r.dims[2],
            r.cell_size_mm,
            r.max_velocity_m_s,
            r.pressure_drop_pa,
            r.drag_coeff_cd,
            gci
        );
    }
    if let Some(cp) = out_csv {
        std::fs::write(&cp, export_grid_study_csv(&rows)).map_err(|e| e.to_string())?;
        println!("  wrote Grid Study CSV -> {cp}");
    }
    Ok(())
}

fn cmd_update(args: &[String]) -> Result<(), String> {
    let mut check_only = false;
    let mut force = false;
    for a in args {
        match a.as_str() {
            "--check" => check_only = true,
            "--force" => force = true,
            other => return Err(format!("unknown update flag `{other}`")),
        }
    }

    let plat = TargetPlatform::current()
        .map(TargetPlatform::label)
        .unwrap_or("Unknown platform");
    println!(
        "[KFlow Updater] Current: v{} | Platform: {plat}",
        env!("CARGO_PKG_VERSION")
    );
    println!("  Checking GitHub Releases...");

    let check = check_for_update()?;
    let release = match check {
        UpdateCheck::UpToDate {
            current,
            latest,
            html_url,
        } => {
            println!("  Already up to date (current v{current}, latest v{latest}).");
            println!("  Release page: {html_url}");
            if !force {
                return Ok(());
            }
            // Re-fetch with synthetic 0.0.0 current version when --force is requested
            let api = kflow_updater::release_api_url();
            match kflow_updater::check_for_update_from_url(&api, "0.0.0", TargetPlatform::current())?
            {
                UpdateCheck::UpdateAvailable { release, .. } => release,
                UpdateCheck::UpToDate { .. } => return Ok(()),
            }
        }
        UpdateCheck::UpdateAvailable { current, release } => {
            println!(
                "  Update available: v{current} -> {} ({})",
                release.tag_name, release.title
            );
            if let Some(asset) = &release.asset {
                println!(
                    "  Asset: {} ({:.1} MB)",
                    asset.name,
                    asset.size_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            println!("  Release URL: {}", release.html_url);
            release
        }
    };

    if check_only {
        return Ok(());
    }

    println!("  Downloading & verifying SHA-256...");
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut last_pct = 200u64;
    let outcome = download_and_install_update(&release, &cancel, |dl, total| {
        if let Some(tot) = total.filter(|&t| t > 0) {
            let pct = (dl * 100) / tot;
            if pct != last_pct && (pct % 10 == 0 || pct == 100) {
                last_pct = pct;
                println!(
                    "    {:>3}%  ({:.1} / {:.1} MB)",
                    pct,
                    dl as f64 / (1024.0 * 1024.0),
                    tot as f64 / (1024.0 * 1024.0)
                );
            }
        }
    })?;

    match outcome {
        InstallOutcome::RestartReady {
            launch_exe,
            updated_files,
            sha256,
        } => {
            println!("  SHA-256 verified: {sha256}");
            println!("  Updated binaries: {}", updated_files.join(", "));
            println!("  Installed at: {}", launch_exe.display());
            println!("  Update complete!");
        }
        InstallOutcome::ApkDownloaded { apk_path, sha256 } => {
            println!("  SHA-256 verified: {sha256}");
            println!("  Saved APK to: {}", apk_path.display());
        }
        InstallOutcome::ManualInstallNeeded {
            archive_path,
            reason,
            sha256,
        } => {
            println!("  SHA-256 verified: {sha256}");
            println!("  Note: {reason}");
            println!("  Verified archive saved to: {}", archive_path.display());
        }
    }
    Ok(())
}

