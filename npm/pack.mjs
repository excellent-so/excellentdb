// Builds the npm packages: node npm/pack.mjs OUT platform=path/to/program ...
//   node npm/pack.mjs dist darwin-arm64=target/release/excellentdb
// Writes OUT/<package>/ folders and packs each into OUT/*.tgz. Never publishes.
import { execFileSync } from "node:child_process";
import { chmodSync, copyFileSync, cpSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = dirname(here);
const [out, ...builds] = process.argv.slice(2);
if (!out || !builds.length) throw new Error("usage: node npm/pack.mjs OUT platform=program ...");

const main = JSON.parse(readFileSync(join(here, "package.json"), "utf8"));
const cargo = readFileSync(join(root, "Cargo.toml"), "utf8").match(/^version = "(.+)"/m)[1];
const wrong = Object.values(main.optionalDependencies).filter((v) => v !== main.version);
if (main.version !== cargo || wrong.length) throw new Error(`versions differ: Cargo ${cargo}, npm ${main.version}, ${wrong}`);

const legal = (dir, files) => files.forEach((f) => copyFileSync(join(root, f), join(dir, f)));
const dirs = [];
for (const build of builds) {
  const [platform, program] = build.split(/=(.*)/s);
  const name = Object.keys(main.optionalDependencies).find((n) => n.replace(/^@.+\//, "") === `excellentdb-${platform}`);
  if (!name) throw new Error(`excellentdb-${platform} isn't in optionalDependencies`);
  const [os, cpu] = platform.split("-");
  const file = os === "win32" ? "excellentdb.exe" : "excellentdb";
  const dir = join(resolve(out), name);
  mkdirSync(dir, { recursive: true });
  copyFileSync(program, join(dir, file));
  chmodSync(join(dir, file), 0o755);
  legal(dir, ["LICENSE", "NOTICE", "THIRD-PARTY-NOTICES"]);
  const { version, homepage, repository, author, license } = main;
  const description = `The ExcellentDB program for ${platform}. Install excellentdb, which picks the right one.`;
  const pkg = { name, version, description, os: [os], cpu: [cpu], files: [file, "NOTICE", "THIRD-PARTY-NOTICES"], homepage, repository, author, license };
  writeFileSync(join(dir, "package.json"), JSON.stringify(pkg, null, 2) + "\n");
  dirs.push(dir);
}
const dir = join(resolve(out), "excellentdb");
mkdirSync(dir, { recursive: true });
cpSync(join(here, "bin"), join(dir, "bin"), { recursive: true });
copyFileSync(join(here, "package.json"), join(dir, "package.json"));
legal(dir, ["LICENSE", "NOTICE", "README.md"]);
dirs.push(dir);
for (const d of dirs) {
  const npm = process.platform === "win32" ? "npm.cmd" : "npm";
  console.log(execFileSync(npm, ["pack", d, "--pack-destination", resolve(out), "--silent"], { encoding: "utf8" }).trim());
}
