// SPDX-License-Identifier: Apache-2.0

//! `excellentdb setup`: connect Claude Code and Codex through their own `mcp add` commands, then offer to import.

use std::env;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use excellentdb::{Error, Result};

use super::import::{self, Provider};

const NAME: &str = "excellentdb";
const HELP: &str = "\
excellentdb setup: connect your agents, and import the sessions they already have

USAGE:
  excellentdb setup [claude] [codex] [--yes] [--import] [--read-only] [--store DIR]

With no agent named, it offers each one it finds. It asks before every change.

OPTIONS:
  --yes          Connect without asking. Imports nothing unless --import is also given
  --import       Also import past sessions from the agents it connects
  --read-only    Let agents search the log and never write to it
  --store DIR    Use this folder for the log (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --dry-run      Show the commands it would run, and change nothing";

struct Agent {
    provider: Provider,
    program: PathBuf,
}

impl Agent {
    fn find(provider: Provider) -> Option<Self> {
        Some(Self { provider, program: on_path(provider.arg())? })
    }

    fn connected(&self) -> bool {
        Command::new(&self.program)
            .args(["mcp", "get", NAME])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }

    fn add_args(&self, server: &[String]) -> Vec<String> {
        let mut args: Vec<String> = vec!["mcp".into(), "add".into()];
        if self.provider == Provider::Claude {
            args.extend(["--scope".into(), "user".into()]); // every project, not only this folder
        }
        args.extend([NAME.into(), "--".into()]);
        args.extend_from_slice(server);
        args
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut named, mut store) = (Vec::new(), None);
    let (mut yes, mut import, mut read_only, mut dry_run) = (false, false, false, false);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "-y" | "--yes" => yes = true,
            "--import" => import = true,
            "--read-only" => read_only = true,
            "--dry-run" => dry_run = true,
            "--store" => {
                let dir = args.next().ok_or_else(|| Error::InvalidInput("--store needs a value".into()))?;
                store = Some(std::path::absolute(dir)?.to_string_lossy().into_owned());
            }
            "claude" => named.push(Provider::Claude),
            "codex" => named.push(Provider::Codex),
            _ if a.starts_with('-') => return Err(super::unknown(a, "setup")),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "setup connects claude and codex. For {a}, add an MCP server that runs: {}",
                    server_command(&[]).join(" ")
                )))
            }
        }
    }
    if !yes && !dry_run && !io::stdin().is_terminal() {
        return Err(Error::InvalidInput("setup asks questions; in a script, add --yes or --dry-run".into()));
    }

    let mut extra = Vec::new();
    if let Some(dir) = store.clone().or_else(|| env::var("EXCELLENTDB_STORE").ok().filter(|s| !s.is_empty())) {
        extra.extend(["--store".to_owned(), dir]); // agents don't always pass our environment on
    }
    if read_only {
        extra.push("--read-only".into());
    }
    let server = server_command(&extra);

    let wanted = if named.is_empty() { vec![Provider::Claude, Provider::Codex] } else { named.clone() };
    let mut agents = Vec::new();
    for p in wanted {
        match Agent::find(p) {
            Some(a) => agents.push(a),
            None if named.contains(&p) => {
                return Err(Error::InvalidInput(format!("{} isn't installed: no `{}` command", p.title(), p.arg())))
            }
            None => {}
        }
    }
    if agents.is_empty() {
        println!("No Claude Code or Codex found. In any other agent, add an MCP server that runs:\n  {}", server.join(" "));
        return Ok(());
    }

    let (mut ready, mut failed) = (Vec::new(), false);
    for a in &agents {
        let title = a.provider.title();
        let add = a.add_args(&server);
        if dry_run {
            println!("{} {}", a.provider.arg(), add.join(" "));
            continue;
        }
        if a.connected() {
            println!("{title} already has ExcellentDB. To change it, run `{} mcp remove {NAME}` first.", a.provider.arg());
            ready.push(a.provider);
            continue;
        }
        if !yes && !ask(&format!("Connect {title}?"), true)? {
            continue;
        }
        let done = Command::new(&a.program).args(&add).stdin(Stdio::null()).output()?;
        if done.status.success() {
            println!("Connected {title}.");
            ready.push(a.provider);
        } else {
            failed = true;
            eprintln!("{title} said no: {}", String::from_utf8_lossy(&done.stderr).trim());
            eprintln!("Run it yourself: {} {}", a.provider.arg(), add.join(" "));
        }
    }

    let found: Vec<_> = agents.iter().map(|a| a.provider).filter(|p| p.folder().is_some()).collect();
    if dry_run {
        if import {
            found.iter().for_each(|p| println!("excellentdb import {}", p.arg()));
        }
        return Ok(());
    }
    if !import && !yes && !found.is_empty() {
        println!("\nYou can import the sessions these agents already have. Logs can hold passwords, keys and private code,");
        println!("and they're stored as they are, unencrypted, in a folder only you can read.");
    }
    for p in found.into_iter().filter(|p| !import || ready.contains(p)) {
        if import || (!yes && ask(&format!("Import past {} sessions?", p.title()), false)?) {
            println!("Importing {} sessions...", p.title());
            let mut args = vec![p.arg().to_owned()];
            if let Some(dir) = &store {
                args.extend(["--store".to_owned(), dir.clone()]);
            }
            import::run(&args)?;
        }
    }
    if failed {
        return Err(Error::InvalidInput("not every agent was connected".into()));
    }
    if !ready.is_empty() {
        println!("\nStart a new session, then ask your agent to log its work or look up an earlier session.");
    }
    Ok(())
}

/// How an agent should start the server. An npx copy sits in a cache that npm may clear, so it's started through npx.
fn server_command(extra: &[String]) -> Vec<String> {
    let mut cmd: Vec<String> = match env::var_os("EXCELLENTDB_NPM") {
        Some(_) if cfg!(windows) => ["cmd", "/c", "npx", "-y", NAME].map(String::from).to_vec(),
        Some(_) => ["npx", "-y", NAME].map(String::from).to_vec(),
        None => vec![env::current_exe().map_or_else(|_| NAME.into(), |p| p.to_string_lossy().into_owned())],
    };
    cmd.push("mcp".into());
    cmd.extend_from_slice(extra);
    cmd
}

fn on_path(name: &str) -> Option<PathBuf> {
    let ends: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat"] } else { &[""] };
    env::split_paths(&env::var_os("PATH")?)
        .flat_map(|dir| ends.iter().map(move |e| dir.join(format!("{name}{e}"))))
        .find(|p| p.is_file())
}

fn ask(question: &str, default: bool) -> Result<bool> {
    print!("{question} [{}] ", if default { "Y/n" } else { "y/N" });
    io::stdout().flush()?;
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 {
        return Ok(false);
    }
    Ok(match line.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "y" | "yes" => true,
        _ => false,
    })
}
