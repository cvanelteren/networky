#!/usr/bin/env node
/**
 * Read the Docs build driver for the Networky Astro website.
 * Pure Node 22 ESM, zero external dependencies.
 *
 * Avoids multi-line /bin/sh (dash) quoting issues in .readthedocs.yaml.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_CANONICAL_URL = "https://networky.readthedocs.io/en/latest/";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const websiteDir = path.resolve(scriptDir, "..");

const site =
  process.env.READTHEDOCS_CANONICAL_URL?.trim() || DEFAULT_CANONICAL_URL;
const outputDir = process.env.READTHEDOCS_OUTPUT?.trim();

if (!outputDir) {
  console.error(
    "Error: READTHEDOCS_OUTPUT environment variable must be set to the target output directory.",
  );
  process.exit(1);
}

const base = new URL(site).pathname || "/";

const env = {
  ...process.env,
  ASTRO_SITE: site,
  ASTRO_BASE: base,
};

console.log(
  `Building Astro docs for RTD: ASTRO_SITE=${site} ASTRO_BASE=${base}`,
);

const run = (args) =>
  execFileSync("npm", args, { cwd: websiteDir, env, stdio: "inherit" });

run(["ci"]);
run(["run", "build"]);

const distDir = path.join(websiteDir, "dist");
const htmlDir = path.join(path.resolve(outputDir), "html");

fs.rmSync(htmlDir, { recursive: true, force: true });
fs.mkdirSync(htmlDir, { recursive: true });
fs.cpSync(distDir, htmlDir, { recursive: true });

// public/llms.txt is copied verbatim by Astro, so move its links under the base.
const llms = path.join(htmlDir, "llms.txt");
const prefix = base.replace(/\/*$/, "/");
fs.writeFileSync(
  llms,
  fs.readFileSync(llms, "utf8").replaceAll("](/", `](${prefix}`),
);

console.log(`Copied static site from ${distDir} to ${htmlDir}`);
