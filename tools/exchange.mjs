// Checks that a store made on one platform reads the same on every other:
//   node tools/exchange.mjs write PROGRAM DIR      makes a log, a store and an encrypted store in DIR
//   node tools/exchange.mjs read PROGRAM DIR...    reads each one, and adds to a copy of its log
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const [mode, program, ...dirs] = process.argv.slice(2);
if (!["write", "read"].includes(mode) || !dirs.length) throw new Error("usage: exchange.mjs write|read PROGRAM DIR...");
const sample = join(dirname(dirname(fileURLToPath(import.meta.url))), "sample", "traces.jsonl");
const run = (args, input = "") => execFileSync(resolve(program), args, { input, encoding: "utf8", maxBuffer: 1 << 28 });
const text = "naïve ünïcode 🐟\r\nand a Windows line break, C:\\logs\\new";
const trace = (id) => JSON.stringify({ id, repo: "p", steps: [{ r: "user", t: text }] }) + "\n";

function call(store, name, args) {
  const ask = (id, method, params) => JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";
  const input = ask(0, "initialize", { protocolVersion: "2025-06-18" }) + ask(1, "tools/call", { name, arguments: args });
  const reply = JSON.parse(run(["mcp", "--store", store], input).trim().split("\n")[1]);
  assert.ok(reply.result && !reply.result.isError, JSON.stringify(reply));
  return JSON.stringify(reply.result);
}

for (const dir of dirs) {
  const [log, store, sealed, key] = ["log", "store", "sealed", "key"].map((n) => join(dir, n));
  if (mode === "write") {
    mkdirSync(dir, { recursive: true });
    run(["import", "--jsonl", sample, "--store", log]);
    run(["import", "--jsonl", "-", "--store", log], trace("exchange"));
    call(log, "log_search", { query: "ünïcode" }); // indexes it
    run(["ingest", "--input", sample, "--store", store]);
    run(["seal-store", "--src", store, "--dst", sealed, "--key-file", key, "--gen-key"]);
  }
  const plain = run(["get", "--store", store, "--id", "synth-0084"]);
  assert.ok(plain.length > 100);
  assert.equal(run(["get", "--store", sealed, "--id", "synth-0084", "--sealed", "--key-file", key]), plain);
  const q = ["--q", "storage_parser_state_084", "--mode", "kw"];
  assert.match(run(["search", "--store", store, ...q]), /synth-0084/);
  assert.match(run(["search", "--store", sealed, ...q, "--sealed", "--key-file", key]), /synth-0084/);
  const tmp = mkdtempSync(join(tmpdir(), "excellentdb-exchange-"));
  try {
    const copy = join(tmp, "log");
    cpSync(log, copy, { recursive: true });
    assert.match(call(copy, "log_read", { id: "exchange#1" }), /naïve ünïcode 🐟/);
    assert.match(call(copy, "log_search", { query: "storage_parser_state_084" }), /synth-0084/);
    assert.equal(JSON.parse(run(["import", "--jsonl", "-", "--store", copy], trace("exchange"))).unchanged, 1); // byte for byte
    call(copy, "log_append", { session: "added", turns: [{ role: "user", text: "a pangolin from another platform" }] });
    assert.match(call(copy, "log_search", { query: "pangolin" }), /added#1/);
  } finally {
    rmSync(tmp, { recursive: true, force: true, maxRetries: 5 });
  }
  console.log(`${dir}: ${mode === "write" ? "written" : "read"} on ${process.platform}-${process.arch}`);
}
