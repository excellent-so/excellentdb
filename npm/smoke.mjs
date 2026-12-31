// Installs the packed npm packages the way a person would, then writes, searches and reads a log with them:
//   node npm/smoke.mjs dist
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const dist = resolve(process.argv[2]);
const { version, optionalDependencies } = JSON.parse(readFileSync(new URL("package.json", import.meta.url), "utf8"));
const tgz = (name) => join(dist, `${name.replace("@", "").replace("/", "-")}-${version}.tgz`); // as npm pack names it
const program = Object.keys(optionalDependencies).find((n) => n.endsWith(`excellentdb-${process.platform}-${process.arch}`));
const dir = mkdtempSync(join(tmpdir(), "excellentdb-smoke-"));
const shell = process.platform === "win32"; // npm and npx are .cmd files there
const run = (cmd, args, input = "") => execFileSync(cmd, args, { cwd: dir, input, encoding: "utf8", shell });

const call = (id, name, args) => ({ jsonrpc: "2.0", id, method: "tools/call", params: { name, arguments: args } });
function mcp(...calls) {
  const init = { jsonrpc: "2.0", id: 0, method: "initialize", params: { protocolVersion: "2025-06-18" } };
  const input = [init, ...calls].map((m) => JSON.stringify(m) + "\n").join("");
  const out = run("npx", ["--no-install", "excellentdb", "mcp", "--store", "log"], input).trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(out.length, calls.length + 1);
  for (const r of out) assert.ok(r.result && !r.result.isError, JSON.stringify(r));
  return out.slice(1).map((r) => JSON.stringify(r.result));
}

try {
  writeFileSync(join(dir, "package.json"), "{}");
  run("npm", ["install", "--no-audit", "--no-fund", tgz(program), tgz("excellentdb")]);
  assert.match(run("npx", ["--no-install", "excellentdb", "--version"]), new RegExp(version.replaceAll(".", "\\.")));
  const turns = [{ role: "user", text: "deploy the pangolin service" }];
  const [, found] = mcp(call(1, "log_append", { session: "a", project: "alpha", turns }), call(2, "log_search", { query: "pangolin" }));
  assert.match(found, /pangolin/);
  // a second server on the same log: what the first one wrote is still there, and it can add more
  const [read, , both] = mcp(
    call(1, "log_read", { id: "a#1" }),
    call(2, "log_append", { session: "b", turns: [{ role: "assistant", text: "the pangolin is live" }] }),
    call(3, "log_search", { query: "pangolin" }),
  );
  assert.match(read, /deploy the pangolin service/);
  assert.match(both, /a#1/);
  assert.match(both, /b#1/);
  console.log(`excellentdb ${version} installs and works on ${process.platform}-${process.arch}`);
} finally {
  rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
}
