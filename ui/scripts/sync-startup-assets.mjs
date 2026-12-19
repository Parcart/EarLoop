import { copyFile, mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const uiRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const sourceDir = resolve(uiRoot, "startup-source");
const targetDirs = [
  resolve(uiRoot, "public", "startup"),
  resolve(uiRoot, "desktop", "startup"),
];
const assets = ["startup-preset.js", "startup.js", "startup.css"];

await Promise.all(targetDirs.map(async (targetDir) => {
  await mkdir(targetDir, { recursive: true });
  await Promise.all(assets.map((asset) => copyFile(resolve(sourceDir, asset), resolve(targetDir, asset))));
}));

console.log(`Synced ${assets.length} startup assets to ${targetDirs.length} runtime targets.`);
