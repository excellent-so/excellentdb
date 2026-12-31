#!/usr/bin/env node
// Runs the ExcellentDB program for this computer. npm installs it as an optional dependency, one package per platform;
// nothing is downloaded here.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";

const platform = `${process.platform}-${process.arch}`;
// npm refuses the plain name for Windows, so that package is under our scope
const name = `${process.platform === "win32" ? "@excellent-so/" : ""}excellentdb-${platform}`;
const file = process.platform === "win32" ? "excellentdb.exe" : "excellentdb";

let program;
try {
  program = createRequire(import.meta.url).resolve(`${name}/${file}`);
} catch {
  console.error(
    `excellentdb: there's no build for ${platform} here. If npm skips optional dependencies, install again without ` +
      "--omit=optional. Otherwise build it with Rust: cargo install --git https://github.com/excellent-so/excellentdb",
  );
  process.exit(1);
}

const child = spawn(program, process.argv.slice(2), {
  stdio: "inherit",
  env: { ...process.env, EXCELLENTDB_NPM: "1" }, // so `setup` tells agents to start it through npx
});
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"]) process.on(signal, () => child.kill(signal));
child.on("error", (e) => {
  console.error(`excellentdb: ${e.message}`);
  process.exit(1);
});
child.on("exit", (code, signal) => {
  if (!signal) process.exit(code ?? 1);
  process.removeAllListeners(signal);
  process.kill(process.pid, signal);
});
