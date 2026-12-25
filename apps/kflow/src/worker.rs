//! Solver worker thread.
//!
//! Stepping the solver, summarising the result and building the 3D scene geometry take tens to
//! hundreds of milliseconds per batch. The app therefore lends its [`SimulationEngine`] to this
//! thread for one batch at a time and gets it back together with everything the UI shows, so the
//! window keeps responding while the simulation runs.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use kflow_model::Project;
use kflow_render::{build_scene_geometry, SceneGeometryBuffers, ViewportSettings};
use kflow_solver::{
    probe_at_point, sample_line_rake, LineRakePoint, MacroFields, PointProbe,
    RoiRefinementResult, SimulationEngine, SimulationSummary, MAX_CASE_STEPS,
};

/// wgpu device shared between the viewport and the GPU solver, with the adapter name.
pub type SharedGpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>, String);

/// The app's solver, which is away while the worker thread is using it.
///
/// Code that needs the engine calls `KFlowApp::settle` first; dereferencing an empty slot is a bug.
#[derive(Default)]
pub struct EngineSlot(Option<SimulationEngine>);

impl EngineSlot {
    pub fn new(engine: SimulationEngine) -> Self {
        Self(Some(engine))
    }

    pub fn put(&mut self, engine: SimulationEngine) {
        self.0 = Some(engine);
    }

    pub fn take(&mut self) -> Option<SimulationEngine> {
        self.0.take()
    }

    pub fn get(&self) -> Option<&SimulationEngine> {
        self.0.as_ref()
    }
}

impl Deref for EngineSlot {
    type Target = SimulationEngine;
    fn deref(&self) -> &SimulationEngine {
        self.0.as_ref().expect("solver is still on the worker thread")
    }
}

impl DerefMut for EngineSlot {
    fn deref_mut(&mut self) -> &mut SimulationEngine {
        self.0.as_mut().expect("solver is still on the worker thread")
    }
}

/// Progress of a running focus refinement, and the switch that stops it.
#[derive(Debug, Default)]
pub struct RoiWatch {
    cancelled: AtomicBool,
    /// Bits of an `f32` in 0..1.
    progress: AtomicU32,
}

impl RoiWatch {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }

    /// Takes the progress from the solver; `false` tells it to stop.
    fn report(&self, progress: f32) -> bool {
        self.progress.store(progress.to_bits(), Ordering::Relaxed);
        !self.cancelled()
    }
}

/// One batch of work for the solver thread.
pub struct BatchJob {
    pub engine: SimulationEngine,
    pub project: Project,
    pub view: ViewportSettings,
    /// Solver steps to advance (0 = only rebuild geometry).
    pub steps: usize,
    /// Clears the running time averages before stepping.
    pub reset_averages: bool,
    /// Runs a 2:1 / 4:1 focus refinement after stepping.
    pub roi: Option<(Arc<RoiWatch>, Option<SharedGpu>)>,
    /// Samples the line profile between these points.
    pub rake: Option<([f32; 3], [f32; 3])>,
    /// Builds the scene geometry for this animation clock.
    pub geometry: Option<f32>,
    /// Recorded frame to draw instead of the live fields.
    pub replay: Option<MacroFields>,
    /// Copies the fields for the timeline once the solver has reached this step.
    pub capture_from_step: Option<u64>,
}

/// Everything the UI needs from a finished [`BatchJob`].
pub struct BatchDone {
    pub engine: SimulationEngine,
    pub steps: usize,
    /// Time spent stepping, without summary and geometry.
    pub step_time: Duration,
    pub finished_at: Instant,
    /// Present when the solver state changed.
    pub summary: Option<SimulationSummary>,
    pub probe: Option<PointProbe>,
    pub rake: Option<Vec<LineRakePoint>>,
    pub frame: Option<(u64, MacroFields)>,
    /// `Some(None)` when a focus refinement was cancelled or had nothing to refine.
    pub roi: Option<Option<RoiRefinementResult>>,
    pub geometry: Option<(SceneGeometryBuffers, Duration)>,
}

/// The worker thread ended without returning the engine (it panicked).
#[derive(Debug)]
pub struct WorkerLost;

pub struct SolverWorker {
    tx: Option<mpsc::Sender<Box<BatchJob>>>,
    rx: mpsc::Receiver<Box<BatchDone>>,
    thread: Option<JoinHandle<()>>,
    busy: bool,
}

impl SolverWorker {
    /// Starts the thread; `notify` is called from it after every finished batch.
    pub fn spawn(notify: impl Fn() + Send + 'static) -> Self {
        let (tx, jobs) = mpsc::channel::<Box<BatchJob>>();
        let (done, rx) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("kflow-solver".into())
            .spawn(move || {
                /// Wakes the UI even when a batch panics, so that it notices the lost engine.
                struct Notify<F: Fn()>(F);
                impl<F: Fn()> Drop for Notify<F> {
                    fn drop(&mut self) {
                        (self.0)();
                    }
                }
                let on_exit = Notify(notify);
                // Moved in so that it is closed before the final notification
                let done = done;
                // A pool of its own keeps the window's parallel work out of the solver's queue. One
                // core is left to the window where there are enough of them.
                let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(if cores > 4 { cores - 1 } else { cores })
                    .thread_name(|i| format!("kflow-solver-{i}"))
                    .build();
                while let Ok(job) = jobs.recv() {
                    let res = match &pool {
                        Ok(pool) => pool.install(|| run_batch(*job)),
                        Err(_) => run_batch(*job),
                    };
                    if done.send(Box::new(res)).is_err() {
                        break;
                    }
                    (on_exit.0)();
                }
            })
            .expect("start solver thread");
        Self {
            tx: Some(tx),
            rx,
            thread: Some(thread),
            busy: false,
        }
    }

    /// `true` while the engine is away.
    pub fn busy(&self) -> bool {
        self.busy
    }

    pub fn submit(&mut self, job: BatchJob) {
        debug_assert!(!self.busy);
        self.busy = true;
        if let Some(tx) = &self.tx {
            // A send error means the thread is gone; the next poll reports it as lost
            let _ = tx.send(Box::new(job));
        }
    }

    /// The finished batch, if there is one.
    pub fn poll(&mut self) -> Option<Result<Box<BatchDone>, WorkerLost>> {
        if !self.busy {
            return None;
        }
        let res = match self.rx.try_recv() {
            Ok(done) => Ok(done),
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err(WorkerLost),
        };
        self.busy = false;
        Some(res)
    }

    /// Blocks until the running batch is finished.
    pub fn wait(&mut self) -> Option<Result<Box<BatchDone>, WorkerLost>> {
        if !self.busy {
            return None;
        }
        self.busy = false;
        Some(self.rx.recv().map_err(|_| WorkerLost))
    }
}

impl Drop for SolverWorker {
    fn drop(&mut self) {
        // Leaving a GPU submission behind while the process exits can crash the driver
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run_batch(job: BatchJob) -> BatchDone {
    let BatchJob {
        mut engine,
        project,
        view,
        steps,
        reset_averages,
        roi,
        rake,
        geometry,
        replay,
        capture_from_step,
    } = job;

    if reset_averages {
        engine.reset_time_averages();
    }
    let t0 = Instant::now();
    // Sensors, time averages and the residual history are sampled every few steps; on the GPU each
    // sample is a read-back, so they are taken less often there.
    let chunk = if engine.is_gpu() { 32 } else { 8 };
    let mut left = steps;
    while left > 0 {
        let n = left.min(chunk);
        engine.step_n(n);
        engine.record_probes(&project);
        left -= n;
    }
    let step_time = t0.elapsed();
    let roi = roi.map(|(watch, gpu)| {
        engine.run_roi_focus_pass(&project, MAX_CASE_STEPS, gpu, &|p| watch.report(p))
    });

    let changed = steps > 0 || reset_averages || roi.is_some();
    let summary = changed.then(|| engine.summary(&project));
    let probe = view
        .active_probe
        .filter(|_| changed)
        .map(|p| probe_at_point(p, engine.grid(), engine.fields()));
    let rake = rake.map(|(a, b)| sample_line_rake(a, b, 64, engine.grid(), engine.fields()));
    let step = engine.step_count();
    let frame = capture_from_step
        .filter(|&due| changed && step >= due)
        .map(|_| (step, engine.fields().clone()));

    let geometry = geometry.map(|clock| {
        let t0 = Instant::now();
        let fields = replay.as_ref().unwrap_or_else(|| engine.fields());
        let geom = build_scene_geometry(&project, engine.grid(), fields, &view, clock);
        (geom, t0.elapsed())
    });

    BatchDone {
        engine,
        steps,
        step_time,
        finished_at: Instant::now(),
        summary,
        probe,
        rake,
        frame,
        roi,
        geometry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn small_project() -> Project {
        let mut p = Project::default();
        p.domain.grid_preset = kflow_model::GridPreset::Custom;
        p.domain.custom_cells = [24, 12, 10];
        p
    }

    fn job(engine: SimulationEngine, project: &Project, steps: usize) -> BatchJob {
        BatchJob {
            engine,
            project: project.clone(),
            view: ViewportSettings::default(),
            steps,
            reset_averages: false,
            roi: None,
            rake: Some(([0.0; 3], [1.0; 3])),
            geometry: Some(0.0),
            replay: None,
            capture_from_step: Some(4),
        }
    }

    #[test]
    fn batches_match_direct_stepping_and_wake_the_ui() {
        let project = small_project();
        let wakes = Arc::new(AtomicUsize::new(0));
        let n = wakes.clone();
        let mut worker = SolverWorker::spawn(move || {
            n.fetch_add(1, Ordering::SeqCst);
        });
        assert!(worker.poll().is_none() && worker.wait().is_none());

        worker.submit(job(SimulationEngine::new_cpu(&project), &project, 3));
        assert!(worker.busy());
        let first = worker.wait().unwrap().unwrap();
        assert!(first.frame.is_none(), "step 3 is before the capture is due");
        worker.submit(job(first.engine, &project, 5));
        let second = worker.wait().unwrap().unwrap();
        assert_eq!(second.frame.as_ref().map(|f| f.0), Some(8));
        assert!(second.geometry.is_some() && second.rake.is_some());
        assert_eq!(second.summary.as_ref().map(|s| s.steps), Some(8));

        let mut direct = SimulationEngine::new_cpu(&project);
        direct.step_n(3);
        direct.step_n(5);
        assert_eq!(direct.fields().velocity, second.engine.fields().velocity);
        drop(worker);
        assert!(wakes.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn a_panicking_batch_is_reported_as_lost() {
        let project = small_project();
        let mut worker = SolverWorker::spawn(|| {});
        let mut bad = job(SimulationEngine::new_cpu(&project), &project, 1);
        // Fields that do not belong to the grid
        let mut replay = bad.engine.fields().clone();
        replay.velocity.clear();
        replay.pressure_pa.clear();
        bad.replay = Some(replay);
        worker.submit(bad);
        assert!(matches!(worker.wait(), Some(Err(WorkerLost))));
        assert!(!worker.busy());
    }
}
