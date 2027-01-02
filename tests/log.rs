// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde_json::{json, Value};
use excellentdb::log::{
    parse_time_ms, parse_until_ms, CompactOptions, EntryMeta, ForgetOptions, ForgetTarget,
    LogStore, RedactRequest, SearchOptions, SessionFilter, TtlScope, REDACTED_MARKER,
};
use excellentdb::{Mode, MultiStore, Query, SqlOptions, Step};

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
    let ro_tools: Vec<&str> = r[0]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        ro_tools,
        vec![
            "log_search",
            "log_read",
            "log_sessions",
            "log_sql",
            "log_schema",
            "log_stats",
            "log_health"
        ]
    );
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
        let replies: Vec<Value> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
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

/// Recursively scan every file under `root` and return relative paths containing `needle` bytes.
fn scan_dir_for_bytes(root: &std::path::Path, needle: &[u8]) -> Vec<String> {
    fn walk(base: &std::path::Path, cur: &std::path::Path, needle: &[u8], hits: &mut Vec<String>) {
        let Ok(rd) = fs::read_dir(cur) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(base, &p, needle, hits);
            } else if let Ok(bytes) = fs::read(&p) {
                if bytes.windows(needle.len()).any(|w| w == needle) {
                    let rel = p.strip_prefix(base).unwrap_or(&p).display().to_string();
                    hits.push(rel);
                }
            }
        }
    }
    let mut hits = Vec::new();
    walk(root, root, needle, &mut hits);
    hits
}

#[test]
fn forget_hides_immediately_across_search_get_sessions_and_mcp() {
    let d = dir("forget");
    let mut log = LogStore::open_with(&d, 350).unwrap();
    for i in 0..8 {
        let proj = if i % 2 == 0 { "alpha" } else { "beta" };
        log.append(
            &format!("sess-{i}"),
            proj,
            &[turn(
                "user",
                &format!("shared_topic uniqtok{i} payload filler words for sealing shards"),
            )],
        )
        .unwrap();
    }
    // Add a second entry to sess-0 and a prefix group to test id, session, prefix, and query forget.
    log.append("sess-0", "alpha", &[turn("assistant", "second turn in sess-0")]).unwrap();
    log.append("ephem-a", "alpha", &[turn("user", "ephemeral alpha note")]).unwrap();
    log.append("ephem-b", "alpha", &[turn("user", "ephemeral beta note")]).unwrap();
    log.append("needle-sess", "beta", &[turn("user", "contains literal_needle_99! token")]).unwrap();

    // Force indexing into sealed + tail shards.
    assert!(!log.search("shared_topic", Mode::Keyword, 10, None).unwrap().is_empty());

    // 1. Forget entire session sess-0 (2 entries).
    let r_sess = log
        .forget(ForgetTarget::Session("sess-0".into()), &ForgetOptions::default())
        .unwrap();
    assert_eq!((r_sess.affected_entries, r_sess.affected_sessions), (2, 1));
    assert_eq!(r_sess.matched_ids, vec!["sess-0#1", "sess-0#2"]);
    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        assert!(
            log.search("uniqtok0", mode, 5, None)
                .unwrap()
                .iter()
                .all(|h| h.entry.session != "sess-0"),
            "sess-0 leaked in mode={mode:?}"
        );
    }
    assert!(log.search("uniqtok0", Mode::Keyword, 5, None).unwrap().is_empty());
    assert!(log.get("sess-0#1").unwrap().is_none());
    assert!(log.get("sess-0#2").unwrap().is_none());
    assert!(log.session_turns("sess-0").unwrap().is_empty());
    assert!(!log.sessions(None).unwrap().iter().any(|s| s.session == "sess-0"));

    // 2. Forget exact entry ID sess-2#1.
    let r_id = log
        .forget(ForgetTarget::Id("sess-2#1".into()), &ForgetOptions::default())
        .unwrap();
    assert_eq!(r_id.matched_ids, vec!["sess-2#1"]);
    assert!(log.get("sess-2#1").unwrap().is_none());
    assert!(log.search("uniqtok2", Mode::Keyword, 5, None).unwrap().is_empty());

    // 3. Forget by prefix "ephem-".
    let r_pfx = log
        .forget(ForgetTarget::Prefix("ephem-".into()), &ForgetOptions::default())
        .unwrap();
    assert_eq!(r_pfx.affected_sessions, 2);
    assert!(log.search("ephemeral", Mode::Keyword, 5, None).unwrap().is_empty());

    // 4. Forget by query (literal substring with punctuation).
    let r_q = log
        .forget(ForgetTarget::Query("literal_needle_99!".into()), &ForgetOptions::default())
        .unwrap();
    assert_eq!(r_q.matched_ids, vec!["needle-sess#1"]);
    assert!(log.get("needle-sess#1").unwrap().is_none());
    assert!(log.search("literal_needle_99", Mode::Keyword, 5, None).unwrap().is_empty());

    // Surviving sessions still fill k results cleanly across reopened LogStore AND raw MultiStore!
    let mut reopened = LogStore::open_with(&d, 350).unwrap();
    assert_eq!(reopened.search("uniqtok1", Mode::Keyword, 5, None).unwrap().len(), 1);
    assert!(reopened.search("uniqtok0", Mode::Keyword, 5, None).unwrap().is_empty());
    let shared_hits = reopened.search("shared_topic", Mode::Keyword, 6, None).unwrap();
    assert_eq!(shared_hits.len(), 6);
    assert!(shared_hits.iter().all(|h| h.entry.session != "sess-0" && h.entry.session != "sess-2"));

    let raw_ms = MultiStore::open(&d).unwrap();
    assert!(raw_ms.get("sess-0#1").unwrap().is_none());
    assert!(raw_ms.get("sess-2#1").unwrap().is_none());
    assert!(raw_ms.search(&Query::new("uniqtok0", Mode::Keyword, 5)).unwrap().is_empty());
    assert_eq!(raw_ms.search(&Query::new("uniqtok1", Mode::Keyword, 5)).unwrap().len(), 1);

    // MCP scoping: pinned to beta cannot forget alpha session sess-4, CAN forget beta session sess-3!
    let input = [
        call(1, "log_forget", json!({"session": "sess-4"})),
        call(2, "log_forget", json!({"session": "sess-3", "reason": "cleanup"})),
        call(3, "log_search", json!({"query": "uniqtok3", "mode": "keyword"})),
        call(4, "log_search", json!({"query": "uniqtok3", "mode": "hybrid"})),
        call(5, "log_read", json!({"id": "sess-3#1"})),
    ]
    .concat();
    let r = mcp(&d, &["--project", "beta"], &input);
    assert_eq!(r[0]["result"]["structuredContent"]["affected_entries"], 0);
    assert_eq!(r[1]["result"]["structuredContent"]["affected_entries"], 1);
    assert!(r[2]["result"]["structuredContent"]["hits"].as_array().unwrap().is_empty());
    assert!(r[3]["result"]["structuredContent"]["hits"]
        .as_array()
        .unwrap()
        .iter()
        .all(|h| h["id"] != "sess-3#1"));
    assert_eq!(r[4]["result"]["isError"], true);
    assert!(reopened.get("sess-4#1").unwrap().is_some(), "alpha entry must remain untouched");

    // Signed lifecycle hash chain verifies cleanly, and tampering breaks verification.
    let audit = reopened.verify_lifecycle().unwrap();
    assert!(audit.valid && audit.records >= 6, "{audit:?}");
    let lc_path = d.join("lifecycle.jsonl");
    let orig = fs::read_to_string(&lc_path).unwrap();
    let tampered = orig.replacen("cleanup", "altered", 1);
    fs::write(&lc_path, tampered).unwrap();
    assert!(!reopened.verify_lifecycle().unwrap().valid);

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn redact_hides_secrets_immediately_and_compact_purges_all_bytes_on_disk() {
    let d = dir("redact-compact");
    let secret_a = "tokalpha_Zx9Qm7Kp4Rv2Lw8Nt5Yb3Hj6";
    let secret_b = "tokbeta_VaultQ8W4E6R2T9Y1U3I5O7";
    let forgotten_secret = "tokgamma_Forgotten998877665544";

    let mut log = LogStore::open_with(&d, 350).unwrap();
    let mut peer = LogStore::open_with(&d, 350).unwrap();

    log.append(
        "billing-run",
        "payments",
        &[
            turn("user", &format!("Configure billing webhook using secret key {secret_a} in prod")),
            turn("assistant", &format!("Loaded {secret_a} and verified webhook signature successfully")),
            turn("tool", &format!("export GITHUB_TOKEN={secret_b}")),
        ],
    )
    .unwrap();
    log.append(
        "secret-session-to-forget",
        "payments",
        &[turn("user", &format!("Emergency credentials {forgotten_secret} delete immediately"))],
    )
    .unwrap();
    for i in 0..4 {
        log.append(
            &format!("normal-{i}"),
            "payments",
            &[turn("user", &format!("Routine deployment note {i} with padding words to trigger shard sealing"))],
        )
        .unwrap();
    }
    // Index everything into sealed + tail shards so secrets exist across shards, sidecars, routing.
    assert_eq!(log.search(secret_a, Mode::Keyword, 5, None).unwrap().len(), 1);
    assert_eq!(log.search(secret_b, Mode::Keyword, 5, None).unwrap().len(), 1);
    assert_eq!(log.search(forgotten_secret, Mode::Keyword, 5, None).unwrap().len(), 1);

    // 1. Redact exact secret pattern `secret_a` across store.
    let red_a = log
        .redact(&RedactRequest {
            pattern: Some(secret_a.into()),
            reason: Some("leaked stripe key".into()),
            ..RedactRequest::default()
        })
        .unwrap();
    assert_eq!(red_a.affected_entries, 1);
    assert_eq!(red_a.affected_turns, 2);
    assert_eq!(red_a.replacements, 2);

    // 2. Redact entire turn 2 (holding `secret_b`) by entry id + turn index.
    let red_b = log
        .redact(&RedactRequest {
            id: Some("billing-run#1".into()),
            turn: Some(2),
            reason: Some("github token env dump".into()),
            ..RedactRequest::default()
        })
        .unwrap();
    assert_eq!((red_b.affected_entries, red_b.affected_turns), (1, 1));

    // 3. Forget the entire `secret-session-to-forget` session.
    let fgt = log
        .forget(ForgetTarget::Session("secret-session-to-forget".into()), &ForgetOptions::default())
        .unwrap();
    assert_eq!(fgt.affected_entries, 1);

    // BEFORE COMPACT: lifecycle.jsonl must NEVER store raw secret bytes!
    let lc_bytes = fs::read(d.join("lifecycle.jsonl")).unwrap();
    assert!(!lc_bytes.windows(secret_a.len()).any(|w| w == secret_a.as_bytes()));
    assert!(!lc_bytes.windows(secret_b.len()).any(|w| w == secret_b.as_bytes()));
    assert!(!lc_bytes.windows(forgotten_secret.len()).any(|w| w == forgotten_secret.as_bytes()));

    // BEFORE COMPACT: search must return 0 hits for all redacted/forgotten secrets across ALL modes!
    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        assert!(
            log.search(secret_a, mode, 5, None)
                .unwrap()
                .iter()
                .all(|h| h.entry.id != "billing-run#1"),
            "secret_a leaked billing-run#1 in mode={mode:?}"
        );
        assert!(
            log.search(secret_b, mode, 5, None)
                .unwrap()
                .iter()
                .all(|h| h.entry.id != "billing-run#1"),
            "secret_b leaked billing-run#1 in mode={mode:?}"
        );
        assert!(
            log.search(forgotten_secret, mode, 5, None)
                .unwrap()
                .iter()
                .all(|h| h.entry.session != "secret-session-to-forget"),
            "forgotten session leaked in mode={mode:?}"
        );
    }
    assert!(log.search(secret_a, Mode::Keyword, 5, None).unwrap().is_empty());
    assert!(log.search(secret_b, Mode::Keyword, 5, None).unwrap().is_empty());
    assert!(log.search(forgotten_secret, Mode::Keyword, 5, None).unwrap().is_empty());

    // BEFORE COMPACT: non-secret terms in the redacted entry still match, with [REDACTED] snippet!
    let hits = log.search("billing webhook signature", Mode::Keyword, 5, None).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].entry.id, "billing-run#1");
    assert!(hits[0].snippet.contains(REDACTED_MARKER), "snippet: {}", hits[0].snippet);
    assert!(!hits[0].snippet.contains(secret_a));

    // BEFORE COMPACT: get / session_turns return exact [REDACTED] replacement.
    let (_, turns) = log.get("billing-run#1").unwrap().unwrap();
    assert_eq!(turns[0].text, "Configure billing webhook using secret key [REDACTED] in prod");
    assert_eq!(turns[1].text, "Loaded [REDACTED] and verified webhook signature successfully");
    assert_eq!(turns[2].text, REDACTED_MARKER);

    // 4. PHYSICAL COMPACT: rewrite shards, entries, pending, routing, sidecars, lifecycle atomically!
    let compact = log.compact().unwrap();
    assert_eq!(compact.generation, 1);
    assert_eq!(compact.entries_dropped, 1);
    assert_eq!(compact.sessions_dropped, 1);
    assert!(compact.redactions_materialized >= 2);
    assert!(log.verify_lifecycle().unwrap().valid);

    // BYTE-SCAN PROOF ON DISK: zero raw bytes of any redacted secret or forgotten session anywhere!
    assert_eq!(
        scan_dir_for_bytes(&d, secret_a.as_bytes()),
        Vec::<String>::new(),
        "raw secret_a bytes leaked on disk after compact!"
    );
    assert_eq!(
        scan_dir_for_bytes(&d, secret_b.as_bytes()),
        Vec::<String>::new(),
        "raw secret_b bytes leaked on disk after compact!"
    );
    assert_eq!(
        scan_dir_for_bytes(&d, forgotten_secret.as_bytes()),
        Vec::<String>::new(),
        "forgotten secret bytes leaked on disk after compact!"
    );
    assert_eq!(
        scan_dir_for_bytes(&d, b"secret-session-to-forget"),
        Vec::<String>::new(),
        "forgotten session id leaked on disk after compact!"
    );

    // DECOMPRESSED CORPUS PROOF: open raw MultiStore directly and inspect every surviving doc!
    let ms = MultiStore::open(&d).unwrap();
    assert_eq!(ms.total_docs() as usize, compact.entries_after);
    assert!(ms.get("secret-session-to-forget#1").unwrap().is_none());
    let billing_raw = ms.get("billing-run#1").unwrap().unwrap();
    assert!(!billing_raw.contains(secret_a));
    assert!(!billing_raw.contains(secret_b));
    assert!(billing_raw.contains(REDACTED_MARKER));

    // Existing peer handle opened BEFORE compact detects new generation and refreshes seamlessly!
    assert!(peer.search(secret_a, Mode::Keyword, 5, None).unwrap().is_empty());
    let peer_turns = peer.session_turns("billing-run").unwrap();
    assert_eq!(peer_turns[0].text, "Configure billing webhook using secret key [REDACTED] in prod");
    assert_eq!(peer_turns[2].text, REDACTED_MARKER);

    // Appending AFTER compact continues working cleanly without seq collision!
    let post = log.append("billing-run", "payments", &[turn("user", "post_compact_marker verified")]).unwrap();
    assert_eq!(post.id, "billing-run#2");
    assert_eq!(ids(&mut log, "post_compact_marker"), ["billing-run#2"]);
    assert_eq!(ids(&mut peer, "post_compact_marker"), ["billing-run#2"]);

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn supersede_hides_stale_facts_by_default_and_preserves_provenance_across_compact() {
    let d = dir("supersede");
    let mut log = LogStore::open(&d).unwrap();
    log.append("fact-v1", "infra", &[turn("assistant", "Primary checkout database region is us-east-1")]).unwrap();
    log.append("fact-v2", "infra", &[turn("assistant", "Primary checkout database region is eu-central-1")]).unwrap();
    log.append("fact-v3", "infra", &[turn("assistant", "Primary checkout database region is ap-northeast-1")]).unwrap();

    let s1 = log.supersede("fact-v1", "fact-v2", Some("migrated to EU")).unwrap();
    assert_eq!(s1.superseded_ids, vec!["fact-v1#1"]);
    let s2 = log.supersede("fact-v2", "fact-v3", Some("migrated to Tokyo")).unwrap();
    assert_eq!(s2.superseded_ids, vec!["fact-v2#1"]);

    // Default search excludes stale v1 and v2; replacement v3 wins!
    let default_hits = log.search("Primary checkout database region", Mode::Keyword, 5, None).unwrap();
    assert_eq!(default_hits.len(), 1);
    assert_eq!(default_hits[0].entry.id, "fact-v3#1");
    assert_eq!(default_hits[0].superseded_by, None);
    assert_eq!(default_hits[0].supersedes, vec!["fact-v2"]);

    // --include-superseded returns all 3 with provenance links!
    let all_hits = log
        .search_with_options(
            "Primary checkout database region",
            Mode::Keyword,
            5,
            &SearchOptions {
                include_superseded: true,
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(all_hits.len(), 3);
    let h1 = all_hits.iter().find(|h| h.entry.id == "fact-v1#1").unwrap();
    assert_eq!(h1.superseded_by.as_deref(), Some("fact-v2"));

    // Provenance chain resolution: v1 -> v2 -> v3!
    let p1 = log.provenance("fact-v1").unwrap();
    assert_eq!(p1.superseded_by.as_deref(), Some("fact-v2"));
    assert_eq!(p1.latest_id.as_deref(), Some("fact-v3"));
    assert_eq!(p1.superseded_reason.as_deref(), Some("migrated to EU"));
    assert!(log.get("fact-v1#1").unwrap().is_some(), "superseded doc remains inspectable");

    // Compact preserves superseded traces and provenance links!
    let c = log.compact().unwrap();
    assert_eq!(c.entries_dropped, 0);
    assert_eq!(c.entries_after, 3);
    let mut reopened = LogStore::open(&d).unwrap();
    let post_default = reopened.search("Primary checkout database region", Mode::Keyword, 5, None).unwrap();
    assert_eq!(post_default.len(), 1);
    assert_eq!(post_default[0].entry.id, "fact-v3#1");
    let post_prov = reopened.provenance("fact-v1").unwrap();
    assert_eq!(post_prov.superseded_by.as_deref(), Some("fact-v2"));
    assert_eq!(post_prov.latest_id.as_deref(), Some("fact-v3"));
    assert!(reopened.verify_lifecycle().unwrap().valid);

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn ttl_expiry_filters_search_get_and_purges_on_compact() {
    let d = dir("ttl");
    let mut log = LogStore::open(&d).unwrap();
    let e_ephem = log
        .append("temp-s", "ephemeral", &[turn("user", "shortlived_token_alpha expires soon")])
        .unwrap();
    let e_keep = log
        .append("keep-s", "permanent", &[turn("user", "shortlived_token_alpha stays forever")])
        .unwrap();
    let base_ms = e_ephem.at_ms.max(e_keep.at_ms);
    let day_ms: u64 = 86_400_000;

    // Ad-hoc ttl_days search filter: alive at +3 days, expired at +8 days.
    let alive = log
        .search_with_options(
            "shortlived_token_alpha",
            Mode::Keyword,
            5,
            &SearchOptions {
                ttl_days: Some(7),
                as_of_ms: Some(base_ms + 3 * day_ms),
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(alive.len(), 2);

    let expired = log
        .search_with_options(
            "shortlived_token_alpha",
            Mode::Keyword,
            5,
            &SearchOptions {
                ttl_days: Some(7),
                as_of_ms: Some(base_ms + 8 * day_ms),
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert!(expired.is_empty());

    // Persistent project TTL policy (14 days on "ephemeral").
    log.set_ttl(TtlScope::Project("ephemeral".into()), 14, Some("policy")).unwrap();
    let hits_at_15d = log
        .search_with_options(
            "shortlived_token_alpha",
            Mode::Keyword,
            5,
            &SearchOptions {
                as_of_ms: Some(base_ms + 15 * day_ms),
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(hits_at_15d.len(), 1);
    assert_eq!(hits_at_15d[0].entry.id, "keep-s#1");
    assert!(log.get_as_of("temp-s#1", base_ms + 15 * day_ms).unwrap().is_none());

    // Compact at +15 days physically purges expired "ephemeral" entry while keeping "permanent".
    let c = log
        .compact_with_options(&CompactOptions {
            as_of_ms: Some(base_ms + 15 * day_ms),
            ..CompactOptions::default()
        })
        .unwrap();
    assert_eq!((c.entries_before, c.entries_after, c.entries_dropped), (2, 1, 1));
    assert_eq!(scan_dir_for_bytes(&d, b"temp-s"), Vec::<String>::new());
    assert!(log.get("keep-s#1").unwrap().is_some());

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn cli_and_mcp_lifecycle_end_to_end() {
    let d = dir("cli-mcp-lifecycle");
    let secret = "tok_CliMcpSecret_9182736455";

    // 1. Populate & operate via MCP server.
    let input = [
        call(1, "log_append", json!({"session": "s-old", "project": "app", "turns": [{"role": "user", "text": "cache backend is memcached"}]})),
        call(2, "log_append", json!({"session": "s-new", "project": "app", "turns": [{"role": "user", "text": "cache backend is redis cluster"}]})),
        call(3, "log_append", json!({"session": "s-sec", "project": "app", "turns": [{"role": "user", "text": format!("auth header uses {secret} for staging")}]})),
        call(4, "log_append", json!({"session": "s-drop", "project": "app", "turns": [{"role": "user", "text": "disposable_scratch_note_xyz"}]})),
        call(5, "log_supersede", json!({"old_id": "s-old", "new_id": "s-new", "reason": "migrated"})),
        call(6, "log_search", json!({"query": "cache backend", "mode": "keyword"})),
        call(7, "log_search", json!({"query": "cache backend", "mode": "keyword", "include_superseded": true})),
        call(8, "log_redact", json!({"pattern": secret, "reason": "staging secret"})),
        call(9, "log_read", json!({"id": "s-sec#1"})),
        call(10, "log_forget", json!({"session": "s-drop"})),
        call(11, "log_read", json!({"id": "s-drop#1"})),
    ]
    .concat();
    let r = mcp(&d, &[], &input);
    assert_eq!(r[4]["result"]["structuredContent"]["ok"], true);
    let default_hits = r[5]["result"]["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!(default_hits.len(), 1);
    assert_eq!(default_hits[0]["id"], "s-new#1");
    let all_hits = r[6]["result"]["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!(all_hits.len(), 2);
    assert_eq!(r[7]["result"]["structuredContent"]["replacements"], 1);
    assert_eq!(
        r[8]["result"]["structuredContent"]["turns"][0]["text"],
        "auth header uses [REDACTED] for staging"
    );
    assert_eq!(r[9]["result"]["structuredContent"]["affected_entries"], 1);
    assert_eq!(r[10]["result"]["isError"], true);

    // 2. Verify CLI `search`, `search --include-superseded`, `get`, `forget`, `redact`, `supersede`, `compact`.
    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let cli = |args: &[&str]| -> Value {
        let out = Command::new(bin)
            .args(args)
            .args(["--store", d.to_str().unwrap()])
            .env_remove("EXCELLENTDB_STORE")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "cmd {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };

    let s_def = cli(&["search", "--q", "cache backend", "--mode", "kw", "--json"]);
    assert_eq!(s_def["ids"], json!(["s-new#1"]));
    let s_inc = cli(&["search", "--q", "cache backend", "--mode", "kw", "--include-superseded", "--json"]);
    assert_eq!(s_inc["ids"].as_array().unwrap().len(), 2);

    let comp = cli(&["compact"]);
    assert_eq!(comp["ok"], true);
    assert_eq!(comp["entries_dropped"], 1);
    assert_eq!(comp["redactions_materialized"], 1);

    // Byte-scan proof after CLI compact!
    assert_eq!(scan_dir_for_bytes(&d, secret.as_bytes()), Vec::<String>::new());
    assert_eq!(scan_dir_for_bytes(&d, b"disposable_scratch_note_xyz"), Vec::<String>::new());

    // CLI `get` shows redacted content for s-sec#1 and rejects forgotten s-drop#1.
    let get_sec = Command::new(bin)
        .args(["get", "--store", d.to_str().unwrap(), "--id", "s-sec#1"])
        .output()
        .unwrap();
    assert!(get_sec.status.success());
    let sec_txt = String::from_utf8_lossy(&get_sec.stdout);
    assert!(sec_txt.contains(REDACTED_MARKER) && !sec_txt.contains(secret));

    let get_drop = Command::new(bin)
        .args(["get", "--store", d.to_str().unwrap(), "--id", "s-drop#1"])
        .output()
        .unwrap();
    assert!(!get_drop.status.success());

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn metadata_filters_work_across_api_cli_and_mcp() {
    let d = dir("meta-filters");
    let mut log = LogStore::open(&d).unwrap();

    let t_nov = parse_time_ms("2026-11-15T10:00:00Z", 0).unwrap();
    let t_dec1 = parse_time_ms("2026-12-05T12:00:00Z", 0).unwrap();
    let t_dec2 = parse_time_ms("2026-12-20T18:30:00Z", 0).unwrap();
    // Relative parser sanity checks
    assert_eq!(parse_time_ms("24h", t_dec2).unwrap(), t_dec2 - 86_400_000);
    assert_eq!(parse_time_ms("7d", t_dec2).unwrap(), t_dec2 - 7 * 86_400_000);
    assert_eq!(parse_time_ms(&t_dec1.to_string(), 0).unwrap(), t_dec1);
    assert!(parse_until_ms("2026-12-05", 0).unwrap() > t_dec1);

    log.append_with_meta(
        "s-old",
        "excellent",
        &[turn("user", "database migration checklist for postgres")],
        &EntryMeta {
            repo: Some("acme/backend".into()),
            author: Some("alice".into()),
            agent: Some("claude".into()),
            tags: vec!["migration".into(), "db".into()],
            at_ms: Some(t_nov),
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-mid",
        "excellent",
        &[turn("user", "database migration checklist for sqlite")],
        &EntryMeta {
            repo: Some("acme/frontend".into()),
            author: Some("bob".into()),
            agent: Some("codex".into()),
            tags: vec!["migration".into(), "ui".into()],
            at_ms: Some(t_dec1),
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-new",
        "otherproj",
        &[turn("user", "database migration checklist for rust")],
        &EntryMeta {
            repo: Some("beta/cli".into()),
            author: Some("alice".into()),
            agent: Some("gemini".into()),
            tags: vec!["migration".into(), "rust".into()],
            at_ms: Some(t_dec2),
        },
    )
    .unwrap();
    // Legacy entry with no optional metadata must remain 100% backwards-compatible.
    log.append("s-legacy", "legacyproj", &[turn("user", "database migration legacy note")])
        .unwrap();

    // API search filters: repo prefix, author, agent, tag, since/until.
    let acme_hits = log
        .search_with_options(
            "database migration",
            Mode::Keyword,
            10,
            &SearchOptions {
                repo: Some("acme".into()),
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(acme_hits.len(), 2);

    let exact_hit = log
        .search_with_options(
            "database migration",
            Mode::Keyword,
            10,
            &SearchOptions {
                repo: Some("acme/frontend".into()),
                author: Some("BOB".into()),
                agent: Some("codex".into()),
                tags: vec!["migration".into(), "ui".into()],
                since_ms: Some(parse_time_ms("2026-12-01", 0).unwrap()),
                until_ms: Some(parse_until_ms("2026-12-10", 0).unwrap()),
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(exact_hit.len(), 1);
    assert_eq!(exact_hit[0].entry.id, "s-mid#1");

    // API sessions_with_options filters
    let sess = log
        .sessions_with_options(&SessionFilter {
            author: Some("alice".into()),
            since_ms: Some(parse_time_ms("2026-12-01", 0).unwrap()),
            ..SessionFilter::default()
        })
        .unwrap();
    assert_eq!(sess.len(), 1);
    assert_eq!(sess[0].session, "s-new");

    // Compaction preserves all optional metadata.
    log.compact().unwrap();
    let mut reopened = LogStore::open(&d).unwrap();
    let (e_mid, _) = reopened.get("s-mid#1").unwrap().unwrap();
    assert_eq!(e_mid.repo.as_deref(), Some("acme/frontend"));
    assert_eq!(e_mid.author.as_deref(), Some("bob"));
    assert_eq!(e_mid.agent.as_deref(), Some("codex"));
    assert_eq!(e_mid.tags, vec!["migration", "ui"]);
    drop(reopened);

    // CLI `search`, `sessions`, and `query` with metadata filters.
    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let run_json = |args: &[&str]| -> Value {
        let out = Command::new(bin)
            .args(args)
            .args(["--store", d.to_str().unwrap()])
            .env_remove("EXCELLENTDB_STORE")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "cmd {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };

    let s_out = run_json(&[
        "search", "--q", "database migration", "--mode", "kw", "--repo", "acme/*", "--agent",
        "claude", "--tag", "db", "--until", "2026-11-30", "--json",
    ]);
    assert_eq!(s_out["ids"], json!(["s-old#1"]));

    let sess_out = run_json(&[
        "sessions", "--project", "excellent", "--since", "2026-12-01", "--json",
    ]);
    assert_eq!(sess_out["total_sessions"], 1);
    assert_eq!(sess_out["sessions"][0]["session"], "s-mid");

    // CLI `query` batch mode against live LogStore with metadata filters.
    let q_file = d.join("batch_queries.jsonl");
    let out_file = d.join("batch_out.json");
    fs::write(
        &q_file,
        format!("{}\n", json!({"qid": 1, "split": "dev", "q": "database migration"})),
    )
    .unwrap();
    let q_status = Command::new(bin)
        .args([
            "query",
            "--store",
            d.to_str().unwrap(),
            "--queries",
            q_file.to_str().unwrap(),
            "--split",
            "dev",
            "--mode",
            "kw",
            "--agent",
            "gemini",
            "--out",
            out_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(q_status.status.success(), "{}", String::from_utf8_lossy(&q_status.stderr));
    let q_res: Value = serde_json::from_slice(&fs::read(&out_file).unwrap()).unwrap();
    assert_eq!(q_res["results"][0]["ids"], json!(["s-new#1"]));

    // MCP `log_append`, `log_search`, and `log_sessions` with metadata filters.
    let mcp_in = [
        call(
            1,
            "log_append",
            json!({
                "session": "s-mcp",
                "project": "excellent",
                "repo": "acme/mcp",
                "author": "matt",
                "agent": "claude",
                "tags": ["ux", "release"],
                "turns": [{"role": "user", "text": "database migration via mcp tool"}]
            }),
        ),
        call(
            2,
            "log_search",
            json!({
                "query": "database migration",
                "mode": "keyword",
                "repo": "acme/mcp",
                "author": "matt",
                "tag": "ux"
            }),
        ),
        call(
            3,
            "log_sessions",
            json!({"agent": "claude", "tags": ["release"]}),
        ),
    ]
    .concat();
    let r = mcp(&d, &[], &mcp_in);
    assert_eq!(r[0]["result"]["isError"], false);
    let hits = r[1]["result"]["structuredContent"]["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["id"], "s-mcp#1");
    assert_eq!(hits[0]["repo"], "acme/mcp");
    let mcp_sess = r[2]["result"]["structuredContent"]["sessions"].as_array().unwrap();
    assert_eq!(mcp_sess.len(), 1);
    assert_eq!(mcp_sess[0]["session"], "s-mcp");

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn readonly_sql_engine_analytics_safety_and_lifecycle() {
    let d = dir("sql-engine");
    let mut log = LogStore::open(&d).unwrap();

    let t_nov = parse_time_ms("2026-11-10T09:00:00Z", 0).unwrap();
    let t_dec1 = parse_time_ms("2026-12-02T09:00:00Z", 0).unwrap();
    let t_dec2 = parse_time_ms("2026-12-15T09:00:00Z", 0).unwrap();

    log.append_with_meta(
        "s1",
        "excellent",
        &[
            turn("user", "plan the schema migration carefully"),
            turn("assistant", "migration step 1 complete"),
        ],
        &EntryMeta {
            repo: Some("excellent/core".into()),
            author: Some("matt".into()),
            agent: Some("claude".into()),
            tags: vec!["sql".into(), "bug".into()],
            at_ms: Some(t_dec1),
        },
    )
    .unwrap();
    log.append_with_meta(
        "s2",
        "excellent",
        &[turn("user", "run second migration check")],
        &EntryMeta {
            repo: Some("excellent/core".into()),
            author: Some("matt".into()),
            agent: Some("claude".into()),
            tags: vec!["sql".into()],
            at_ms: Some(t_dec2),
        },
    )
    .unwrap();
    log.append_with_meta(
        "s3",
        "excellent",
        &[turn("user", "benchmark rust query latency")],
        &EntryMeta {
            repo: Some("excellent/db".into()),
            author: Some("astra".into()),
            agent: Some("codex".into()),
            tags: vec!["perf".into()],
            at_ms: Some(t_dec2),
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-old",
        "excellent",
        &[turn("user", "old november task")],
        &EntryMeta {
            agent: Some("codex".into()),
            at_ms: Some(t_nov),
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-secret",
        "excellent",
        &[turn("user", "deploy key EXDB_DUMMY_TOPSECRET_999 for migration")],
        &EntryMeta {
            agent: Some("gemini".into()),
            at_ms: Some(t_dec2),
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-forgot",
        "excellent",
        &[turn("user", "forgotten migration record should never show in sql")],
        &EntryMeta {
            agent: Some("gemini".into()),
            at_ms: Some(t_dec2),
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-other",
        "secret-other-proj",
        &[turn("user", "other project migration secret")],
        &EntryMeta {
            agent: Some("claude".into()),
            at_ms: Some(t_dec2),
            ..EntryMeta::default()
        },
    )
    .unwrap();

    // Tombstone s-forgot and redact secret in s-secret!
    log.forget(ForgetTarget::Session("s-forgot".into()), &ForgetOptions::default())
        .unwrap();
    log.redact(&RedactRequest {
        pattern: Some("EXDB_DUMMY_TOPSECRET_999".into()),
        ..RedactRequest::default()
    })
    .unwrap();

    // 1. Prompt analytical query: GROUP BY agent + date filter + ORDER BY count DESC + LIMIT.
    let res = log
        .sql(
            "SELECT agent, COUNT(*) FROM sessions WHERE project = 'excellent' AND ts >= '2026-12-01' GROUP BY agent ORDER BY count DESC LIMIT 10",
            &SqlOptions::default(),
        )
        .unwrap();
    assert_eq!(res.columns, vec!["agent", "count"]);
    // claude: 2 (s1, s2), codex: 1 (s3; s-old is Nov), gemini: 1 (s-secret; s-forgot tombstoned!).
    assert_eq!(res.rows[0], vec![json!("claude"), json!(2)]);
    assert_eq!(res.rows.len(), 3);

    // 2. Prompt turns query with LIKE + redaction enforcement + tombstone exclusion.
    let turns = log
        .sql(
            "SELECT id, session, text FROM turns WHERE text LIKE '%migration%' LIMIT 20",
            &SqlOptions::default(),
        )
        .unwrap();
    assert!(!turns.rows.is_empty());
    for r in &turns.rows {
        assert_ne!(r[1], json!("s-forgot"), "forgotten session leaked into SQL turns");
        assert!(
            !r[2].as_str().unwrap().contains("EXDB_DUMMY_TOPSECRET_999"),
            "redacted secret leaked into SQL turns"
        );
    }
    // Direct search for redacted secret in SQL returns 0 rows!
    let leaked = log
        .sql(
            "SELECT id FROM turns WHERE text LIKE '%EXDB_DUMMY_TOPSECRET_999%'",
            &SqlOptions::default(),
        )
        .unwrap();
    assert!(leaked.rows.is_empty());

    // 3. CONTAINS (exact tag vs substring), IN, AND/OR/NOT, SUM/MIN/MAX/AVG.
    let tag_res = log
        .sql(
            "SELECT id FROM entries WHERE tags CONTAINS 'bug' AND agent IN ('claude', 'codex') AND NOT (turns < 2)",
            &SqlOptions::default(),
        )
        .unwrap();
    assert_eq!(tag_res.rows, vec![vec![json!("s1#1")]]);

    let agg = log
        .sql(
            "SELECT COUNT(*), SUM(turns), MIN(turns), MAX(turns) FROM entries WHERE project = 'excellent'",
            &SqlOptions::default(),
        )
        .unwrap();
    assert_eq!(agg.rows, vec![vec![json!(5), json!(6), json!(1), json!(2)]]);

    // 4. Reject all write / DDL / multi-statement SQL.
    for bad in [
        "DROP TABLE entries",
        "DELETE FROM entries WHERE id = 's1#1'",
        "UPDATE entries SET project = 'hacked'",
        "INSERT INTO entries VALUES ('x')",
        "SELECT * FROM entries; DELETE FROM entries",
    ] {
        assert!(log.sql(bad, &SqlOptions::default()).is_err(), "must reject {bad}");
    }

    // 5. Project pinning hides other projects completely (API + MCP read-only server).
    let pinned = log
        .sql(
            "SELECT COUNT(*) FROM entries",
            &SqlOptions {
                project: Some("excellent".into()),
                ..SqlOptions::default()
            },
        )
        .unwrap();
    assert_eq!(pinned.rows, vec![vec![json!(5)]]);

    // CLI `sql --json` & MCP `log_sql` on a `--project excellent --read-only` server!
    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let cli_sql = Command::new(bin)
        .args([
            "sql",
            "--store",
            d.to_str().unwrap(),
            "--project",
            "excellent",
            "--json",
            "SELECT session FROM sessions WHERE project = 'secret-other-proj'",
        ])
        .output()
        .unwrap();
    assert!(cli_sql.status.success());
    let cli_val: Value = serde_json::from_slice(&cli_sql.stdout).unwrap();
    assert_eq!(cli_val["row_count"], 0);

    let mcp_sql = [
        call(
            1,
            "log_sql",
            json!({"sql": "SELECT agent, COUNT(*) FROM sessions WHERE ts >= '2026-12-01' GROUP BY agent ORDER BY count DESC"}),
        ),
        call(
            2,
            "log_sql",
            json!({"sql": "SELECT id FROM entries WHERE project = 'secret-other-proj'"}),
        ),
        call(3, "log_sql", json!({"sql": "DROP TABLE entries"})),
    ]
    .concat();
    let r = mcp(&d, &["--project", "excellent", "--read-only"], &mcp_sql);
    assert_eq!(r[0]["result"]["isError"], false);
    assert_eq!(r[0]["result"]["structuredContent"]["rows"][0], json!(["claude", 2]));
    assert_eq!(r[1]["result"]["structuredContent"]["row_count"], 0);
    assert_eq!(r[2]["result"]["isError"], true);

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn explain_score_breakdown_and_supersede_provenance() {
    let d = dir("explain");
    let mut log = LogStore::open(&d).unwrap();
    log.append_with_meta(
        "dec-v1",
        "arch",
        &[turn("user", "consensus protocol uses raft leader election")],
        &EntryMeta {
            agent: Some("claude".into()),
            tags: vec!["consensus".into()],
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "dec-v2",
        "arch",
        &[turn("user", "consensus protocol migrated to raft with pre-vote election")],
        &EntryMeta {
            agent: Some("claude".into()),
            tags: vec!["consensus".into()],
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "dec-v3",
        "arch",
        &[turn(
            "user",
            "consensus protocol finalized on raft leader election with lease reads",
        )],
        &EntryMeta {
            agent: Some("codex".into()),
            tags: vec!["consensus".into()],
            ..EntryMeta::default()
        },
    )
    .unwrap();
    // Add background docs so vector DF threshold (num_docs / 2) retains discriminative terms.
    for i in 0..4 {
        log.append("bg", "other", &[turn("user", &format!("unrelated css layout note {i}"))])
            .unwrap();
    }
    log.supersede("dec-v1", "dec-v2", Some("added pre-vote")).unwrap();
    log.supersede("dec-v2", "dec-v3", Some("added lease reads")).unwrap();

    // API explain (hybrid mode -> both bm25 and vector scores present + full supersede chain!).
    let exp = log
        .explain_search(
            "raft leader election",
            Mode::Hybrid,
            5,
            &SearchOptions {
                project: Some("arch".into()),
                include_superseded: true,
                ..SearchOptions::default()
            },
        )
        .unwrap();
    assert!(exp.shards_scanned >= 1);
    assert_eq!(exp.hits.len(), 3);
    let v3 = exp.hits.iter().find(|h| h.hit.entry.id == "dec-v3#1").unwrap();
    assert!(v3.bm25_score.is_some());
    assert!(v3.vector_score.is_some());
    assert!(!v3.matched_terms.is_empty());
    assert!(v3.matched_terms.iter().any(|t| t.term == "raft" && t.tf >= 1 && t.user_tf >= 1));
    assert!(v3.supersede_chain.contains(&"dec-v1".to_string()));
    assert!(v3.supersede_chain.contains(&"dec-v2".to_string()));
    assert!(v3.supersede_chain.contains(&"dec-v3#1".to_string()));

    // CLI `explain` + CLI `search --explain` + MCP `log_search(..., explain: true)`.
    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let exp_cli = Command::new(bin)
        .args([
            "explain",
            "raft leader election",
            "--store",
            d.to_str().unwrap(),
            "--project",
            "arch",
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(exp_cli.status.success(), "{}", String::from_utf8_lossy(&exp_cli.stderr));
    let exp_json: Value = serde_json::from_slice(&exp_cli.stdout).unwrap();
    assert_eq!(exp_json["ids"], json!(["dec-v3#1"]));
    assert!(exp_json["hits"][0]["score_breakdown"]["bm25"].is_number());
    assert!(exp_json["hits"][0]["provenance"]["supersede_chain"].as_array().unwrap().len() >= 3);

    let srch_exp = Command::new(bin)
        .args([
            "search",
            "--store",
            d.to_str().unwrap(),
            "--project",
            "arch",
            "--q",
            "raft leader election",
            "--explain",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(srch_exp.status.success());
    let srch_json: Value = serde_json::from_slice(&srch_exp.stdout).unwrap();
    assert_eq!(srch_json["ids"], json!(["dec-v3#1"]));
    assert!(srch_json["hits"][0]["matched_terms"].is_array());

    let mcp_in = call(
        1,
        "log_search",
        json!({"query": "raft leader election", "project": "arch", "explain": true}),
    );
    let r = mcp(&d, &["--read-only"], &mcp_in);
    assert_eq!(r[0]["result"]["isError"], false);
    assert_eq!(r[0]["result"]["structuredContent"]["ids"], json!(["dec-v3#1"]));
    assert!(r[0]["result"]["structuredContent"]["hits"][0]["score_breakdown"]["bm25"].is_number());

    fs::remove_dir_all(&d).unwrap();
}

#[test]
fn schema_stats_health_export_and_corruption_detection() {
    let d = dir("ops-ux");
    let mut log = LogStore::open(&d).unwrap();
    let secret = "EXDB_DUMMY_EXPORTSAFETY_SECRET_887766";

    log.append_with_meta(
        "s-keep",
        "alpha",
        &[turn("user", &format!("token is {secret} in config"))],
        &EntryMeta {
            repo: Some("acme/alpha".into()),
            agent: Some("claude".into()),
            tags: vec!["ops".into()],
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-drop",
        "alpha",
        &[turn("user", "forgotten_secret_never_export_5544")],
        &EntryMeta {
            agent: Some("codex".into()),
            ..EntryMeta::default()
        },
    )
    .unwrap();
    log.append_with_meta(
        "s-beta",
        "beta",
        &[turn("user", "beta project notes")],
        &EntryMeta {
            agent: Some("gemini".into()),
            ..EntryMeta::default()
        },
    )
    .unwrap();

    // Trigger indexing so shards + manifest exist.
    let _ = log.search("config", Mode::Keyword, 5, None).unwrap();
    log.forget(ForgetTarget::Session("s-drop".into()), &ForgetOptions::default())
        .unwrap();
    log.redact(&RedactRequest {
        pattern: Some(secret.into()),
        ..RedactRequest::default()
    })
    .unwrap();
    drop(log);

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let run_cli = |args: &[&str]| -> std::process::Output {
        Command::new(bin)
            .args(args)
            .env_remove("EXCELLENTDB_STORE")
            .output()
            .unwrap()
    };

    // 1. `--help --json`
    let help_out = run_cli(&["--help", "--json"]);
    assert!(help_out.status.success());
    let help_v: Value = serde_json::from_slice(&help_out.stdout).unwrap();
    assert_eq!(help_v["name"], "excellentdb");
    assert!(help_v["commands"].as_array().unwrap().iter().any(|c| c["name"] == "sql"));

    // 2. `schema --json`
    let sch_out = run_cli(&["schema", "--store", d.to_str().unwrap(), "--json"]);
    assert!(sch_out.status.success());
    let sch_v: Value = serde_json::from_slice(&sch_out.stdout).unwrap();
    assert_eq!(sch_v["sql"]["read_only"], true);
    assert!(sch_v["tables"]["entries"]["columns"].is_array());
    assert!(sch_v["tables"]["sessions"]["columns"].is_array());
    assert!(sch_v["tables"]["turns"]["columns"].is_array());
    assert_eq!(sch_v["store"]["entries_live"], 2);

    // 3. `stats --json` on live LogStore
    let st_out = run_cli(&["stats", "--store", d.to_str().unwrap(), "--json"]);
    assert!(st_out.status.success(), "{}", String::from_utf8_lossy(&st_out.stderr));
    let st_v: Value = serde_json::from_slice(&st_out.stdout).unwrap();
    assert_eq!(st_v["store_type"], "log");
    assert_eq!(st_v["entries_live"], 2);
    assert_eq!(st_v["sessions"], 2);
    assert_eq!(st_v["tombstones"], 1);
    assert_eq!(st_v["redacted_entries"], 1);
    assert_eq!(st_v["lifecycle_chain_len"], 2);
    assert_eq!(st_v["lifecycle_valid"], true);
    assert!(st_v["bytes_on_disk"].as_u64().unwrap() > 0);

    // 4. `export` honoring tombstones, redactions, and `--project`!
    let exp_file = d.join("exported.jsonl");
    let exp_out = run_cli(&[
        "export",
        "--store",
        d.to_str().unwrap(),
        "--format",
        "jsonl",
        "--project",
        "alpha",
        "--out",
        exp_file.to_str().unwrap(),
    ]);
    assert!(exp_out.status.success(), "{}", String::from_utf8_lossy(&exp_out.stderr));
    let exp_summary: Value = serde_json::from_slice(&exp_out.stdout).unwrap();
    assert_eq!(exp_summary["exported_entries"], 1);
    assert_eq!(exp_summary["skipped_forgotten"], 1);
    let exported_raw = fs::read_to_string(&exp_file).unwrap();
    assert!(exported_raw.contains(REDACTED_MARKER), "export must contain [REDACTED]");
    assert!(!exported_raw.contains(secret), "redacted secret leaked into export!");
    assert!(
        !exported_raw.contains("forgotten_secret_never_export_5544"),
        "forgotten session leaked into export!"
    );
    assert!(!exported_raw.contains("beta project notes"), "--project filter violated in export!");

    // Re-importing the exported JSONL into a fresh store preserves metadata cleanly.
    let reimp_dir = dir("ops-ux-reimport");
    let imp_out = run_cli(&[
        "import",
        "--jsonl",
        exp_file.to_str().unwrap(),
        "--store",
        reimp_dir.to_str().unwrap(),
    ]);
    assert!(imp_out.status.success(), "{}", String::from_utf8_lossy(&imp_out.stderr));
    let mut reimp_log = LogStore::open(&reimp_dir).unwrap();
    let (re_e, re_turns) = reimp_log.get("s-keep#1").unwrap().unwrap();
    assert_eq!(re_e.agent.as_deref(), Some("claude"));
    assert_eq!(re_e.tags, vec!["ops"]);
    assert_eq!(re_turns[0].text, "token is [REDACTED] in config");
    drop(reimp_log);
    fs::remove_dir_all(&reimp_dir).unwrap();

    // 5. MCP `log_schema`, `log_stats`, `log_health` under `--project alpha --read-only`!
    let mcp_in = [
        call(1, "log_schema", json!({})),
        call(2, "log_stats", json!({})),
        call(3, "log_health", json!({})),
    ]
    .concat();
    let r = mcp(&d, &["--project", "alpha", "--read-only"], &mcp_in);
    assert_eq!(r[0]["result"]["structuredContent"]["store"]["projects"], json!(["alpha"]));
    assert_eq!(r[1]["result"]["structuredContent"]["entries_live"], 1);
    assert_eq!(r[2]["result"]["structuredContent"]["ok"], true);

    // 6. `health --json`: healthy initially (with compaction warning), then corrupt lifecycle.jsonl -> non-zero exit!
    let h_ok = run_cli(&["health", "--store", d.to_str().unwrap(), "--json"]);
    assert!(h_ok.status.success());
    let h_ok_v: Value = serde_json::from_slice(&h_ok.stdout).unwrap();
    assert_eq!(h_ok_v["ok"], true);
    assert!(!h_ok_v["warnings"].as_array().unwrap().is_empty());

    // Tamper with lifecycle.jsonl to break the SHA-256 hash chain!
    let lc_path = d.join("lifecycle.jsonl");
    let orig = fs::read_to_string(&lc_path).unwrap();
    let tampered = orig.replacen("\"actor\":\"api\"", "\"actor\":\"tampered\"", 1);
    assert_ne!(orig, tampered);
    fs::write(&lc_path, tampered).unwrap();

    let h_bad = run_cli(&["health", "--store", d.to_str().unwrap(), "--json"]);
    assert!(
        !h_bad.status.success(),
        "corrupted lifecycle.jsonl MUST exit non-zero"
    );
    let h_bad_v: Value = serde_json::from_slice(&h_bad.stdout).unwrap();
    assert_eq!(h_bad_v["ok"], false);
    assert!(h_bad_v["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "lifecycle_chain" && c["ok"] == false));

    fs::remove_dir_all(&d).unwrap();
}
