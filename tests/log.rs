// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{json, Value};
use excellentdb::log::LogStore;
use excellentdb::{Mode, Step};

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("excellentdb-log-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

fn turn(role: &str, text: &str) -> Step {
    Step { role: role.into(), text: text.into() }
}

fn ids(log: &mut LogStore, q: &str) -> Vec<String> {
    log.search(q, Mode::Keyword, 5, None).unwrap().into_iter().map(|h| h.entry.id).collect()
}

#[test]
fn appended_turns_are_searchable_and_come_back_exactly() {
    let d = dir("exact");
    let mut log = LogStore::open(&d).unwrap();
    let turns = vec![
        turn("user", "Why does the zebrafish importer time out?\n\nTwo\nlines, and naïve ünïcode 🐟"),
        turn("tool", ""),
        turn("assistant", "The retry limit was 5; raised it to 9."),
    ];
    assert_eq!(log.append("s1", "aquarium", &turns).unwrap().id, "s1#1");
    log.append("s2", "garden", &[turn("user", "Water the tomatoes on Tuesday")]).unwrap();
    assert_eq!(ids(&mut log, "zebrafish"), ["s1#1"]);
    let hit = &log.search("retry limit", Mode::Hybrid, 1, None).unwrap()[0];
    assert_eq!((hit.role.as_str(), hit.entry.project.as_str()), ("assistant", "aquarium"));
    assert_eq!(log.session_turns("s1").unwrap(), turns);
    // A turn appended after a search is found by the next one, and a fresh open sees it all.
    log.append("s1", "aquarium", &[turn("user", "and the quokka test?")]).unwrap();
    assert_eq!(ids(&mut log, "quokka"), ["s1#2"]);
    let mut again = LogStore::open(&d).unwrap();
    assert_eq!(ids(&mut again, "quokka"), ["s1#2"]);
    assert_eq!(again.session_turns("s1").unwrap().len(), 4);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn sealed_shards_keep_every_entry() {
    let d = dir("seal");
    let mut log = LogStore::open_with(&d, 400).unwrap();
    for i in 0..12 {
        log.append(&format!("s{i}"), "p", &[turn("user", &format!("needle{i} shared words for every entry"))]).unwrap();
        assert_eq!(ids(&mut log, &format!("needle{i}")), [format!("s{i}#1")]);
    }
    let state: Value = serde_json::from_slice(&fs::read(d.join("state.json")).unwrap()).unwrap();
    assert!(state["sealed"].as_array().unwrap().len() >= 3, "{state}");
    let mut again = LogStore::open_with(&d, 400).unwrap();
    for i in 0..12 {
        assert_eq!(ids(&mut again, &format!("needle{i}")), [format!("s{i}#1")]);
        assert_eq!(again.session_turns(&format!("s{i}")).unwrap().len(), 1);
    }
    assert_eq!(again.sessions(None).unwrap().len(), 12);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn two_open_logs_see_each_other() {
    let d = dir("shared");
    let (mut a, mut b) = (LogStore::open_with(&d, 300).unwrap(), LogStore::open_with(&d, 300).unwrap());
    for i in 0..8 {
        let w = if i % 2 == 0 { &mut a } else { &mut b };
        assert_eq!(w.append("s", "p", &[turn("user", &format!("marker{i} text"))]).unwrap().seq, i + 1);
        assert_eq!(ids(&mut a, &format!("marker{i}")), [format!("s#{}", i + 1)]);
        assert_eq!(ids(&mut b, &format!("marker{i}")), [format!("s#{}", i + 1)]);
    }
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_crash_leaves_a_readable_log() {
    let d = dir("crash");
    let mut log = LogStore::open(&d).unwrap();
    log.append("s", "p", &[turn("user", "first walrus")]).unwrap();
    assert_eq!(ids(&mut log, "walrus"), ["s#1"]);
    log.append("s", "p", &[turn("user", "second narwhal")]).unwrap();
    drop(log);
    // The entries line was never written, the pending file has a torn line, and the published files are gone.
    let entries = d.join("entries-000001.jsonl");
    let first = fs::read_to_string(&entries).unwrap().lines().next().unwrap().to_owned();
    fs::write(&entries, format!("{first}\n[\"s#2\",\"s")).unwrap();
    fs::OpenOptions::new().append(true).open(d.join("pending-000001.jsonl")).unwrap().write_all(b"{\"id\":\"s#3\",\"re").unwrap();
    fs::remove_file(d.join("manifest.json")).unwrap();
    let mut log = LogStore::open(&d).unwrap();
    assert_eq!(ids(&mut log, "narwhal"), ["s#2"]);
    assert_eq!(log.append("s", "p", &[turn("user", "third beluga")]).unwrap().id, "s#3");
    assert_eq!(ids(&mut log, "beluga"), ["s#3"]);
    assert_eq!(ids(&mut LogStore::open(&d).unwrap(), "walrus"), ["s#1"]);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_long_import_seals_as_it_goes() {
    let d = dir("long");
    let mut log = LogStore::open_with(&d, 2000).unwrap();
    for i in 0..40 {
        log.sync_session(&format!("s{i}"), "p", &[turn("user", &format!("import{i} {}", "filler words ".repeat(20)))]).unwrap();
    }
    let pending: u64 = fs::read_dir(&d).unwrap().map(|e| e.unwrap()).filter(|e| e.file_name().to_string_lossy().starts_with("pending-")).map(|e| e.metadata().unwrap().len()).sum();
    assert!(pending < 2000, "{pending} bytes pending");
    assert!(log.sync_session("s3", "p", &[turn("user", "other text")]).is_err());
    let mut again = LogStore::open(&d).unwrap();
    assert_eq!(ids(&mut again, "import0"), ["s0#1"]);
    assert_eq!(ids(&mut again, "import39"), ["s39#1"]);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_directory_with_other_files_is_refused() {
    let d = dir("foreign");
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join("notes.txt"), "mine").unwrap();
    assert!(LogStore::open(&d).is_err());
    assert_eq!(fs::read_dir(&d).unwrap().count(), 1);
    fs::remove_dir_all(&d).unwrap();
}

fn mcp(d: &PathBuf, extra: &[&str], stdin: &str) -> Vec<Value> {
    run(d, &[&["mcp"], extra].concat(), stdin)
}

fn run(d: &PathBuf, extra: &[&str], stdin: &str) -> Vec<Value> {
    let mut c = Command::new(env!("CARGO_BIN_EXE_excellentdb"))
        .args(extra)
        .arg("--store")
        .arg(d)
        .env_remove("EXCELLENTDB_STORE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    let out = c.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn call(id: u64, tool: &str, args: Value) -> String {
    format!("{}\n", json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": tool, "arguments": args}}))
}

#[test]
fn the_mcp_server_logs_searches_and_scopes() {
    let d = dir("mcp");
    let init = json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}});
    let input = [
        format!("{init}\n{}\n", json!({"jsonrpc": "2.0", "method": "notifications/initialized"})),
        call(1, "log_append", json!({"session": "a", "project": "alpha", "turns": [{"role": "user", "text": "deploy the pangolin service"}]})),
        call(2, "log_append", json!({"session": "b", "project": "beta", "turns": [{"role": "user", "text": "pangolin budget"}]})),
        call(3, "log_search", json!({"query": "pangolin", "project": "alpha"})),
        call(4, "log_read", json!({"id": "a#1"})),
        call(5, "log_append", json!({"session": "bad#id", "turns": [{"role": "user", "text": "x"}]})),
        call(6, "log_sessions", json!({})),
    ]
    .concat();
    let r = mcp(&d, &[], &input);
    assert_eq!(r.len(), 7, "the notification gets no reply");
    assert_eq!(r[0]["result"]["protocolVersion"], "2025-06-18");
    let hits = r[3]["result"]["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!((hits.len(), &hits[0]["id"]), (1, &json!("a#1")));
    assert_eq!(r[4]["result"]["structuredContent"]["turns"][0]["text"], "deploy the pangolin service");
    assert_eq!(r[5]["result"]["isError"], true);
    assert_eq!(r[6]["result"]["structuredContent"]["total_sessions"], 2);

    // Pinned to beta and read-only: alpha is invisible and there is no write tool.
    let input = [
        format!("{}\n", json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})),
        call(2, "log_read", json!({"id": "a#1"})),
        call(3, "log_search", json!({"query": "pangolin"})),
        call(4, "log_search", json!({"query": "pangolin", "project": "alpha"})),
        call(5, "log_append", json!({"session": "b", "turns": [{"role": "user", "text": "x"}]})),
    ]
    .concat();
    let r = mcp(&d, &["--project", "beta", "--read-only"], &input);
    assert_eq!(r[0]["result"]["tools"].as_array().unwrap().len(), 3);
    assert_eq!(r[1]["result"]["isError"], true);
    let hits = r[2]["result"]["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!((hits.len(), &hits[0]["id"]), (1, &json!("b#1")));
    assert_eq!(r[3]["result"]["isError"], true);
    assert_eq!(r[4]["error"]["code"], -32602);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn import_adds_only_new_turns() {
    let d = dir("import");
    let trace = |n: usize| {
        let steps: Vec<Value> = (0..n).map(|i| json!({"r": "user", "t": format!("turn {i} ocelot{i}")})).collect();
        format!("{}\n", json!({"id": "claude-1", "repo": "p", "steps": steps}))
    };
    assert_eq!(run(&d, &["import", "--jsonl", "-"], &trace(2))[0], json!({"added": 1, "unchanged": 0, "skipped": 0}));
    assert_eq!(run(&d, &["import", "--jsonl", "-"], &trace(2))[0]["unchanged"], 1);
    assert_eq!(run(&d, &["import", "--jsonl", "-"], &trace(3))[0]["added"], 1);
    let mut log = LogStore::open(&d).unwrap();
    assert_eq!(log.session_turns("claude-1").unwrap().len(), 3);
    assert_eq!(ids(&mut log, "ocelot2"), ["claude-1#2"]);
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn import_reads_agent_folders_and_names_projects() {
    let (home, d) = (dir("home"), dir("agents"));
    let write = |path: &str, lines: &[Value]| {
        let p = home.join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, lines.iter().map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    };
    write(
        ".claude/projects/x/one.jsonl",
        &[json!({"type": "user", "cwd": "/work/checkout", "message": {"role": "user", "content": "why does the wombat test fail"}})],
    );
    write(
        ".codex/sessions/2026/two.jsonl",
        &[
            json!({"type": "session_meta", "payload": {"cwd": "C:\\work\\billing"}}),
            json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "wombat invoices"}]}}),
        ],
    );
    let import = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_excellentdb"))
            .arg("import")
            .args(args)
            .args(["--store", d.to_str().unwrap()])
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env_remove("CLAUDE_CONFIG_DIR")
            .env_remove("CODEX_HOME")
            .output()
            .unwrap()
    };
    // Naming no agent imports nothing and lists what's there.
    let none = import(&[]);
    assert!(!none.status.success() && String::from_utf8_lossy(&none.stdout).contains("Claude Code"));
    assert!(!d.exists());
    let both = import(&["claude", "codex"]);
    assert_eq!(String::from_utf8_lossy(&both.stdout).trim(), r#"{"added":2,"skipped":0,"unchanged":0}"#, "{both:?}");
    assert!(String::from_utf8_lossy(&import(&["claude", "codex"]).stdout).contains(r#""unchanged":2"#));
    let mut log = LogStore::open(&d).unwrap();
    for project in ["checkout", "billing"] {
        assert_eq!(log.search("wombat", Mode::Keyword, 5, Some(project)).unwrap().len(), 1, "{project}");
    }
    fs::remove_dir_all(&home).unwrap();
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_new_log_can_be_opened_by_several_at_once() {
    for round in 0..100 {
        let d = dir(&format!("first-{round}"));
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    start.wait();
                    LogStore::open(&d).unwrap();
                });
            }
        });
        fs::remove_dir_all(&d).unwrap();
    }
}

/// Agents each start their own server on one log, so several programs write and search it at once.
#[test]
fn programs_share_a_log_at_the_same_time() {
    let d = dir("programs");
    let (programs, rounds) = (4, 6);
    let servers: Vec<_> = (0..programs)
        .map(|p| {
            let mut c = Command::new(env!("CARGO_BIN_EXE_excellentdb"))
                .args(["mcp", "--store", d.to_str().unwrap()])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let call = |id: usize, name: &str, args: Value| {
                json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}})
            };
            let mut lines = format!(
                "{}\n",
                json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
            );
            for r in 0..rounds {
                let turns = json!([{"role": "user", "text": format!("lemur{p}x{r} from a program")}]);
                lines += &format!("{}\n", call(2 * r + 1, "log_append", json!({"session": format!("p{p}"), "turns": turns})));
                lines += &format!("{}\n", call(2 * r + 2, "log_search", json!({"query": format!("lemur{p}x{r}")})));
            }
            c.stdin.take().unwrap().write_all(lines.as_bytes()).unwrap();
            c
        })
        .collect();
    for (p, c) in servers.into_iter().enumerate() {
        let out = c.wait_with_output().unwrap();
        let replies: Vec<Value> = String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(replies.len(), 2 * rounds + 1);
        for (i, r) in replies.iter().enumerate() {
            assert!(r["error"].is_null() && r["result"]["isError"] != true, "program {p}: {r}");
            if i > 0 && i % 2 == 0 {
                assert!(r.to_string().contains(&format!("p{p}#{}", i / 2)), "program {p} can't find its entry: {r}");
            }
        }
    }
    let mut log = LogStore::open(&d).unwrap();
    for p in 0..programs {
        assert_eq!(log.session_turns(&format!("p{p}")).unwrap().len(), rounds);
    }
    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn setup_connects_agents_through_their_own_commands() {
    let d = dir("setup");
    let bin = d.join("bin");
    fs::create_dir_all(&bin).unwrap();
    // Stand-ins that record their arguments; `mcp get` fails until the server was added.
    for name in ["claude", "codex"] {
        let seen = d.join(name);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let p = bin.join(name);
            let script = format!(
                "#!/bin/sh\nif [ \"$2\" = get ]; then test -f '{0}'; exit; fi\nprintf '%s\\n' \"$*\" >> '{0}'\n",
                seen.display()
            );
            fs::write(&p, script).unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
        }
        #[cfg(windows)] // npm installs agents as .cmd files there
        fs::write(
            bin.join(format!("{name}.cmd")),
            format!(
                "@echo off\r\nif \"%~2\"==\"get\" goto get\r\n>>\"{0}\" echo %*\r\nexit /b 0\r\n:get\r\nif exist \"{0}\" exit /b 0\r\nexit /b 1\r\n",
                seen.display()
            ),
        )
        .unwrap();
    }
    let npx = if cfg!(windows) { "cmd /c npx -y excellentdb mcp" } else { "npx -y excellentdb mcp" };
    // What a stand-in was called with. A .cmd file sees the quotes too.
    let seen = |name: &str| fs::read_to_string(d.join(name)).unwrap().replace('"', "").trim_end().to_owned();
    let path = std::env::join_paths(
        std::iter::once(bin.clone()).chain(["/bin", "/usr/bin"].map(PathBuf::from)),
    )
    .unwrap();
    let setup = |args: &[&str], npm: bool| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_excellentdb"));
        c.arg("setup").args(args).env("PATH", &path).env("HOME", &d).env("USERPROFILE", &d);
        c.env_remove("EXCELLENTDB_STORE").env_remove("EXCELLENTDB_NPM").stdin(Stdio::null());
        if npm {
            c.env("EXCELLENTDB_NPM", "1");
        }
        let o = c.output().unwrap();
        (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned())
    };
    assert!(!setup(&[], true).0, "a script has to say --yes");
    assert!(setup(&["--dry-run"], true).1.contains(&format!("claude mcp add --scope user excellentdb -- {npx}")));
    assert!(!d.join("claude").exists());

    assert!(setup(&["claude", "--yes"], true).0);
    assert_eq!(seen("claude"), format!("mcp add --scope user excellentdb -- {npx}"));
    assert!(!d.join("codex").exists() && !d.join(".excellentdb").exists(), "nothing else was touched");
    let (ok, said) = setup(&["--yes", "--read-only", "--store", "/logs"], false);
    assert!(ok && said.contains("Claude Code already has ExcellentDB"));
    let exe = env!("CARGO_BIN_EXE_excellentdb");
    let logs = std::path::absolute("/logs").unwrap(); // on Windows, with the drive
    assert_eq!(seen("codex"), format!("mcp add excellentdb -- {exe} mcp --store {} --read-only", logs.display()));
    fs::remove_dir_all(&d).unwrap();
}
