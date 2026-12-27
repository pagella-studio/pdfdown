#!/usr/bin/env node
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, "..");
const manifest = JSON.parse(fs.readFileSync(path.join(repoRoot, "manifest.json"), "utf8"));

const id = String(manifest.id || "").trim();
const version = String(manifest.version || "").trim();
const repo = String(manifest.repository || `pagella-studio/${id}`).trim();
if (!id || !version) {
  console.error("manifest.json must declare non-empty id and version.");
  process.exit(1);
}

const EXCLUDE_TOP = new Set([
  ".git",
  ".github",
  "release",
  "release-assets",
  "scripts",
  "tests",
  "node_modules",
  ".gitignore",
  ".gitattributes",
  "AGENTS.md",
  "CONTRIBUTING.md",
  "README.md",
  "README.zh-CN.md",
  "THIRD_PARTY_NOTICES.md",
]);

function collectRuntimeFiles(dir, relBase = "", out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "__pycache__" || entry.name.endsWith(".pyc") || entry.name === ".DS_Store") continue;
    if (!relBase && EXCLUDE_TOP.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    const rel = relBase ? `${relBase}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      collectRuntimeFiles(full, rel, out);
    } else if (entry.isFile()) {
      out.push({ rel, full });
    }
  }
  return out.sort((a, b) => a.rel.localeCompare(b.rel, "en"));
}

// CRC-32 table for standard ZIP archives.
const crcTable = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  crcTable[i] = c >>> 0;
}
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function buildZip(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const { rel, full } of entries) {
    const nameBuf = Buffer.from(rel, "utf8");
    const raw = fs.readFileSync(full);
    const compressed = zlib.deflateRawSync(raw, { level: 9 });
    const crc = crc32(raw);

    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
    local.writeUInt16LE(8, 8); // deflate
    local.writeUInt16LE(0, 10);
    local.writeUInt16LE(0, 12);
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(compressed.length, 18);
    local.writeUInt32LE(raw.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28);
    localParts.push(local, nameBuf, compressed);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4);
    central.writeUInt16LE(20, 6);
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(8, 10);
    central.writeUInt16LE(0, 12);
    central.writeUInt16LE(0, 14);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(compressed.length, 20);
    central.writeUInt32LE(raw.length, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30);
    central.writeUInt16LE(0, 32);
    central.writeUInt16LE(0, 34);
    central.writeUInt16LE(0, 36);
    central.writeUInt32LE(0, 38);
    central.writeUInt32LE(offset, 42);
    centralParts.push(central, nameBuf);

    offset += local.length + nameBuf.length + compressed.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

const files = collectRuntimeFiles(repoRoot);
const zipBuffer = buildZip(files);
const releaseDir = path.join(repoRoot, "release");
fs.mkdirSync(releaseDir, { recursive: true });

const tag = `v${version}`;
const zipName = `${id}-${tag}.zip`;
const zipPath = path.join(releaseDir, zipName);
fs.writeFileSync(zipPath, zipBuffer);

const sha256 = crypto.createHash("sha256").update(zipBuffer).digest("hex");
const releaseManifest = {
  schemaVersion: 1,
  generatedAt: new Date().toISOString(),
  id,
  name: String(manifest.name || id),
  version,
  author: String(manifest.author || "Pagella Studio"),
  repository: repo,
  description: String(manifest.description || ""),
  releaseNotes: String(manifest.releaseNotes || manifest.changelog?.[0]?.summary || ""),
  changelog: Array.isArray(manifest.changelog) ? manifest.changelog : [],
  package: {
    filename: zipName,
    url: `https://github.com/${repo}/releases/download/${tag}/${zipName}`,
    sha256,
    size: zipBuffer.length,
  },
};

const outManifest = path.join(releaseDir, "plugin-manifest.json");
fs.writeFileSync(outManifest, JSON.stringify(releaseManifest, null, 2) + "\n", "utf8");
console.log(`[pack] ${zipName} (${zipBuffer.length} bytes, ${files.length} files, sha256=${sha256})`);
