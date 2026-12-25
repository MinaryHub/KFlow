//! Shared KFlow desktop & Android UI shell library.

pub mod app;
pub mod playback;
pub mod theme;
pub mod ui;
pub mod worker;

pub use app::{run_event_loop, KFlowApp, UserWake};
