//! ironlab — develop, load, and occupy AMD AI Engine NPUs.

use clap::{Parser, Subcommand};
use ironlab_device::doctor::{self, Check, CheckStatus};
use ironlab_device::{scan_npus, DetectedNpu, Occupancy, OccupancyState, XrtDevice};
use std::io::IsTerminal;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "ironlab",
    about = "IRON kernel lab: doctor, occupy, and load tile programs on AMD NPUs",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Probe NPU, firmware, driver, memlock, XRT (distro-agnostic)
    Doctor {
        /// Text even when stdout is a tty
        #[arg(long)]
        plain: bool,
    },
    /// Who holds the NPU and which bundle was last claimed
    Status {
        #[arg(long)]
        plain: bool,
    },
    /// Exclusive-claim the NPU and load an xclbin; holds until Ctrl-C
    Load {
        /// Path to .xclbin (or a directory containing one)
        path: PathBuf,
        /// Program and exit without holding the occupancy lock
        #[arg(long)]
        once: bool,
    },
    /// Drop a live occupancy claim if we are the holder (no-op if idle)
    Unload,
    /// Installed / last-known bundle (occupancy state)
    List,
    /// Scaffold an operator directory (amd/IRON layout)
    Init {
        name: String,
        #[arg(long, default_value = "operators")]
        dir: PathBuf,
    },
    /// Placeholder: compile an operator dir (Python IRON / Peano)
    Build { dir: PathBuf },
    /// Placeholder: run operator tests
    Test { dir: PathBuf },
}

fn main() {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Command::Status { plain: false });
    let code = match cmd {
        Command::Doctor { plain } => cmd_doctor(plain),
        Command::Status { plain } => cmd_status(plain),
        Command::Load { path, once } => cmd_load(&path, once),
        Command::Unload => cmd_unload(),
        Command::List => cmd_list(),
        Command::Init { name, dir } => cmd_init(&name, &dir),
        Command::Build { dir } => {
            eprintln!(
                "ironlab build is not wired yet. Compile with:\n  just run operators/<name>/design.py --no-run\n  (dir: {})",
                dir.display()
            );
            2
        }
        Command::Test { dir } => {
            eprintln!(
                "ironlab test is not wired yet. Run:\n  just test tests/correctness/\n  (dir: {})",
                dir.display()
            );
            2
        }
    };
    std::process::exit(code);
}

fn cmd_doctor(plain: bool) -> i32 {
    let report = doctor::run();
    if !plain && std::io::stdout().is_terminal() {
        if let Err(e) = tui_checks("ironlab doctor", &report.checks, report.pkg_manager) {
            eprintln!("tui: {e}");
            print_checks_plain(&report.checks, report.pkg_manager);
        }
    } else {
        print_checks_plain(&report.checks, report.pkg_manager);
    }
    report.exit_code()
}

fn cmd_status(plain: bool) -> i32 {
    let npus = scan_npus();
    let occ = Occupancy::open().ok();
    let state = occ.as_ref().and_then(|o| o.status().ok().flatten());
    if !plain && std::io::stdout().is_terminal() {
        let _ = tui_status(&npus, state.as_ref());
    } else {
        if npus.is_empty() {
            println!("npu: none");
        } else {
            for n in &npus {
                println!(
                    "npu: {} at {} ({})",
                    n.kind.label(),
                    n.bdf,
                    if n.kind.is_supported() {
                        "supported"
                    } else {
                        "detected, unsupported"
                    }
                );
            }
        }
        match state {
            None => println!("occupancy: idle"),
            Some(s) => {
                let age = now_unix().saturating_sub(s.started_unix);
                println!(
                    "occupancy: pid {} bundle {:?} for {age}s exe {:?}",
                    s.pid, s.bundle, s.exe
                );
            }
        }
    }
    0
}

fn cmd_load(path: &std::path::Path, once: bool) -> i32 {
    let xclbin = resolve_xclbin(path);
    let xclbin = match xclbin {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let occ = match Occupancy::open() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("occupancy dir: {e}");
            return 1;
        }
    };
    let bundle = Some(xclbin.display().to_string());
    let guard = match occ.claim(bundle.clone()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("load refused: {e}");
            return 1;
        }
    };
    println!(
        "claimed NPU (pid {}) — loading {}",
        guard.pid(),
        xclbin.display()
    );
    match XrtDevice::open_index(0) {
        Ok(dev) => match dev.load_xclbin_file(&xclbin) {
            Ok(()) => println!("xclbin loaded via xrtDeviceLoadXclbinFile"),
            Err(e) => {
                // XDNA returns ENOTSUP for FPGA-style load_axlf. IRON programs
                // the array through a hw-context + instruction stream instead.
                // Occupancy still serializes clients.
                eprintln!("xclbin bitstream load: {e}");
                eprintln!("on XDNA this is expected (load_axlf ENOTSUP). occupancy is held.");
            }
        },
        Err(e) => {
            eprintln!("XRT open skipped/failed: {e}");
            eprintln!("occupancy is still held.");
        }
    }
    if once {
        println!("--once: releasing occupancy on exit");
        return 0;
    }
    println!("holding occupancy. Ctrl-C to unload.");
    wait_sigint();
    drop(guard);
    println!("released");
    0
}

fn cmd_unload() -> i32 {
    match Occupancy::open() {
        Ok(o) => match o.status() {
            Ok(Some(s)) if s.pid == std::process::id() => {
                println!("this process is not the holder; stop the `ironlab load` that claimed it");
                1
            }
            Ok(Some(s)) => {
                eprintln!(
                    "held by pid {}. send SIGINT to that ironlab, or kill {} if stale",
                    s.pid, s.pid
                );
                1
            }
            Ok(None) => {
                println!("idle");
                0
            }
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

fn cmd_list() -> i32 {
    cmd_status(true)
}

fn cmd_init(name: &str, dir: &std::path::Path) -> i32 {
    let root = dir.join(name);
    if root.exists() {
        eprintln!("{} already exists", root.display());
        return 1;
    }
    let files = [
        ("op.py", OP_PY),
        ("design.py", DESIGN_PY),
        ("reference.py", REFERENCE_PY),
        ("test.py", TEST_PY),
    ];
    if let Err(e) = std::fs::create_dir_all(&root) {
        eprintln!("{e}");
        return 1;
    }
    for (fname, body) in files {
        let body = body.replace("{NAME}", name);
        if let Err(e) = std::fs::write(root.join(fname), body) {
            eprintln!("{e}");
            return 1;
        }
    }
    println!(
        "scaffolded {}  (add aie_kernels/aie2p/{name}.cc next)",
        root.display()
    );
    0
}

fn resolve_xclbin(path: &std::path::Path) -> Result<PathBuf, String> {
    if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("xclbin") {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let mut found = Vec::new();
        if let Ok(rd) = std::fs::read_dir(path) {
            for e in rd.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("xclbin") {
                    found.push(e.path());
                }
            }
        }
        match found.len() {
            1 => return Ok(found.remove(0)),
            0 => {
                return Err(format!(
                    "no .xclbin in {}",
                    path.display()
                ))
            }
            _ => {
                return Err(format!(
                    "multiple .xclbin in {}; pass a file path",
                    path.display()
                ))
            }
        }
    }
    Err(format!("not an xclbin or directory: {}", path.display()))
}

fn print_checks_plain(checks: &[Check], pkg: Option<&str>) {
    if let Some(p) = pkg {
        println!("package manager: {p}");
    } else {
        println!("package manager: (none detected)");
    }
    for c in checks {
        let tag = match c.status {
            CheckStatus::Pass => "PASS",
            CheckStatus::Warn => "WARN",
            CheckStatus::Fail => "FAIL",
        };
        println!("  [{tag}] {}  {}", c.name, c.detail);
        if let Some(h) = &c.hint {
            println!("         hint: {h}");
        }
    }
}

fn tui_checks(
    title: &str,
    checks: &[Check],
    pkg: Option<&str>,
) -> std::io::Result<()> {
    use crossterm::event::{self, Event, KeyCode};
    use ratatui::layout::{Constraint, Direction, Layout};
    use ratatui::style::{Color, Style};
    use ratatui::text::{Line, Span};
    use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph};

    let mut term = ratatui::init();
    let result = loop {
        term.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(3)])
                .split(f.area());
            let items: Vec<ListItem> = checks
                .iter()
                .map(|c| {
                    let (tag, style) = match c.status {
                        CheckStatus::Pass => ("PASS", Style::default().fg(Color::Green)),
                        CheckStatus::Warn => ("WARN", Style::default().fg(Color::Yellow)),
                        CheckStatus::Fail => ("FAIL", Style::default().fg(Color::Red)),
                    };
                    let mut lines = vec![Line::from(vec![
                        Span::styled(format!("[{tag}] "), style),
                        Span::raw(format!("{}  {}", c.name, c.detail)),
                    ])];
                    if let Some(h) = &c.hint {
                        lines.push(Line::from(Span::styled(
                            format!("       {h}"),
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                    ListItem::new(lines)
                })
                .collect();
            let list = List::new(items).block(
                Block::default()
                    .title(format!(
                        "{title}   pkg={}",
                        pkg.unwrap_or("none")
                    ))
                    .borders(Borders::ALL),
            );
            f.render_widget(list, chunks[0]);
            f.render_widget(
                Paragraph::new("q / Esc to quit").block(Block::default().borders(Borders::ALL)),
                chunks[1],
            );
        })?;
        if event::poll(Duration::from_millis(200))? {
            if let Event::Key(k) = event::read()? {
                if matches!(k.code, KeyCode::Char('q') | KeyCode::Esc) {
                    break Ok(());
                }
            }
        }
    };
    ratatui::restore();
    result
}

fn tui_status(
    npus: &[DetectedNpu],
    state: Option<&OccupancyState>,
) -> std::io::Result<()> {
    use crossterm::event::{self, Event, KeyCode};
    use ratatui::widgets::{Block, Borders, Paragraph};

    let mut term = ratatui::init();
    let text = {
        let mut s = String::new();
        if npus.is_empty() {
            s.push_str("NPU: none detected\n");
        } else {
            for n in npus {
                s.push_str(&format!(
                    "NPU: {}  bdf={}  {}\n",
                    n.kind.label(),
                    n.bdf,
                    if n.kind.is_supported() {
                        "supported"
                    } else {
                        "unsupported target"
                    }
                ));
            }
        }
        match state {
            None => s.push_str("occupancy: idle\n"),
            Some(st) => {
                let age = now_unix().saturating_sub(st.started_unix);
                s.push_str(&format!(
                    "occupancy: pid {}  bundle {:?}  {age}s\n",
                    st.pid, st.bundle
                ));
            }
        }
        s
    };
    let result = loop {
        term.draw(|f| {
            let p = Paragraph::new(text.clone()).block(
                Block::default()
                    .title("ironlab status")
                    .borders(Borders::ALL),
            );
            f.render_widget(p, f.area());
        })?;
        if event::poll(Duration::from_millis(200))? {
            if let Event::Key(k) = event::read()? {
                if matches!(k.code, KeyCode::Char('q') | KeyCode::Esc) {
                    break Ok(());
                }
            }
        }
    };
    ratatui::restore();
    result
}

fn wait_sigint() {
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = ctrlc::set_handler(move || {
        let _ = tx.send(());
    });
    let _ = rx.recv();
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

const OP_PY: &str = r#""""Operator contract for {NAME}."""

NAME = "{NAME}"
TARGET = "npu2"  # Krackan / Strix family
GEOMETRY = "smoke"  # or "parakeet"
"#;

const DESIGN_PY: &str = r#""""IRON design for {NAME}. Emit MLIR / compile via common.compile."""
from pathlib import Path

KERNEL_CC = Path(__file__).resolve().parents[2] / "aie_kernels" / "aie2p" / "{NAME}.cc"


def build_program():
    raise NotImplementedError("fill in ObjectFifos + Worker")
"#;

const REFERENCE_PY: &str = r#""""CPU reference for {NAME}."""
"#;

const TEST_PY: &str = r#""""NPU vs reference for {NAME}."""
import pytest

pytestmark = pytest.mark.npu_required
"#;
