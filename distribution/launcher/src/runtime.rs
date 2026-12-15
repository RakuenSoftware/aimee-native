//! Owned model-broker and vLLM worker process supervision.
use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::{fs::FileTypeExt, net::UnixStream, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

fn terminate(child: &mut Child) {
    if child.try_wait().ok().flatten().is_some() {
        return;
    }
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if child.try_wait().ok().flatten().is_some() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub fn lock(root: &Path) -> Result<fs::File> {
    crate::private_dir(root)?;
    let f = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(".runtime.lock"))?;
    f.try_lock_exclusive()
        .context("another aimee-native runtime is active for this root")?;
    Ok(f)
}

pub fn clean_sockets(memory_root: &Path) -> Result<()> {
    for name in ["selection.sock", "control.sock"] {
        let p = memory_root.join(name);
        if let Ok(m) = fs::symlink_metadata(&p) {
            ensure!(
                m.file_type().is_socket(),
                "refusing to replace non-socket {}",
                p.display()
            );
            fs::remove_file(&p)?;
        }
    }
    Ok(())
}

fn requires_restart(path: &Path) -> Result<bool> {
    let mut stream = UnixStream::connect(path)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    serde_json::to_writer(&mut stream, &json!({"op": "status"}))?;
    stream.write_all(b"\n")?;
    let mut line = String::new();
    BufReader::new(stream).take(4097).read_line(&mut line)?;
    ensure!(line.len() <= 4096 && line.ends_with('\n'), "invalid native health response");
    let response: Value = serde_json::from_str(&line)?;
    ensure!(response.get("error").is_none(), "native health check error");
    match response["state"].as_str() {
        Some("restart_required") => Ok(true),
        Some("active" | "paused") => Ok(false),
        _ => anyhow::bail!("invalid native health state"),
    }
}

/// Supervise the local selection broker and model runtime together.
pub fn supervise(
    root: &Path,
    runtime: &mut Command,
    model: &str,
    disk_budget: u64,
    socket: PathBuf,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    STOP.store(false, Ordering::Relaxed);
    unsafe {
        libc::signal(libc::SIGINT, stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
    }
    let mut restarts = 0u32;
    loop {
        let memory_root = socket.parent().context("invalid selection socket")?;
        clean_sockets(memory_root)?;
        let mut broker = Command::new(&exe);
        broker
            .args(["--root"])
            .arg(root)
            .args(["memory-agent", "--serving"])
            .arg(root.join("serving.json"))
            .args([
                "--model",
                model,
                "--disk-budget",
                &disk_budget.to_string(),
            ]);
        let restart = supervise_children(runtime, &mut broker, &socket)?;
        if !restart {
            return Ok(());
        }
        restarts += 1;
        ensure!(
            restarts <= 3,
            "native runtime exceeded clean recovery restart limit"
        );
    }
}

fn supervise_children(
    runtime: &mut Command,
    broker: &mut Command,
    socket: &Path,
) -> Result<bool> {
    let memory_root = socket.parent().context("invalid selection socket")?;
    clean_sockets(memory_root)?;
    unsafe {
        let set_pdeath = || -> std::io::Result<()> {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        };
        broker.pre_exec(set_pdeath);
        runtime.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut broker = broker.spawn()?;
    let outcome = (|| -> Result<bool> {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !socket.exists() {
            ensure!(
                !STOP.load(Ordering::Relaxed)
                    && broker.try_wait()?.is_none()
                    && Instant::now() < deadline,
                "native broker did not start"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let mut model = runtime.spawn()?;
        let result = (|| -> Result<bool> {
            let control = socket.with_file_name("control.sock");
            let mut next_health = Instant::now();
            loop {
                if STOP.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                if let Some(status) = model.try_wait()? {
                    ensure!(status.success(), "native runtime exited unsuccessfully");
                    return Ok(false);
                }
                ensure!(
                    broker.try_wait()?.is_none(),
                    "native broker exited; stopping runtime"
                );
                if Instant::now() >= next_health {
                    if requires_restart(&control).unwrap_or(false) {
                        return Ok(true);
                    }
                    next_health = Instant::now() + Duration::from_secs(2);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })();
        terminate(&mut model);
        result
    })();
    terminate(&mut broker);
    let _ = fs::remove_file(socket);
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_poison_stops_both_owned_children_before_recovery() {
        let tmp = tempfile::tempdir().unwrap();
        let socket = tmp.path().join("selection.sock");
        let broker_script = r#"import socket,sys,pathlib,os,time
p=pathlib.Path(sys.argv[1]);p.with_name('broker.pid').write_text(str(os.getpid()))
s=socket.socket(socket.AF_UNIX);s.bind(str(p));s.listen();time.sleep(10)
"#;
        let runtime_script = r#"import socket,sys,pathlib,os,json,time
p=pathlib.Path(sys.argv[1]);p.with_name('model.pid').write_text(str(os.getpid()))
s=socket.socket(socket.AF_UNIX);s.bind(str(p));s.listen();s.settimeout(8)
c,_=s.accept();q=json.loads(c.makefile('rb').readline());assert q=={'op':'status'}
c.sendall(b'{"state":"restart_required"}\n');c.close();time.sleep(8)
"#;
        let mut broker = Command::new("python3");
        broker.args(["-c", broker_script]).arg(&socket);
        let mut runtime = Command::new("python3");
        runtime
            .args(["-c", runtime_script])
            .arg(socket.with_file_name("control.sock"));
        assert!(supervise_children(&mut runtime, &mut broker, &socket).unwrap());
        for name in ["broker.pid", "model.pid"] {
            let pid: i32 = fs::read_to_string(tmp.path().join(name))
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "owned child survived recovery");
        }
        clean_sockets(tmp.path()).unwrap();
        assert!(!socket.exists());
        assert!(!socket.with_file_name("control.sock").exists());
    }

    #[test]
    fn exclusive_runtime_lock_and_socket_cleanup_reject_files() {
        let tmp = tempfile::tempdir().unwrap();
        let guard = lock(tmp.path()).unwrap();
        assert!(lock(tmp.path()).is_err());
        drop(guard);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match lock(tmp.path()) {
                Ok(_) => break,
                Err(error) if Instant::now() >= deadline => {
                    panic!("released lock unavailable: {error}")
                }
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
        fs::write(tmp.path().join("control.sock"), b"keep").unwrap();
        assert!(clean_sockets(tmp.path()).is_err());
        assert_eq!(fs::read(tmp.path().join("control.sock")).unwrap(), b"keep");
    }
}
