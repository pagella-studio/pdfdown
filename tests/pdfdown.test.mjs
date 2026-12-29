import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(__dirname, "..");
const pluginDir = projectRoot;
const mainJsPath = path.join(pluginDir, "main.js");

function createFakeDom() {
  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase();
      this.className = "";
      this.textContent = "";
      this.title = "";
      this.type = "";
      this.value = "";
      this.placeholder = "";
      this.disabled = false;
      this.style = {};
      this.attrs = new Map();
      this.children = [];
      this.listeners = new Map();
      this.ownerDocument = doc;
      this._innerHTML = "";
    }
    set innerHTML(val) {
      this._innerHTML = String(val);
    }
    get innerHTML() {
      return this._innerHTML;
    }
    setAttribute(k, v) {
      this.attrs.set(k, String(v));
    }
    getAttribute(k) {
      return this.attrs.get(k) ?? null;
    }
    append(...nodes) {
      for (const n of nodes) this.children.push(n);
    }
    appendChild(node) {
      this.children.push(node);
      return node;
    }
    replaceChildren(...nodes) {
      this.children = [...nodes];
    }
    remove() {}
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    click() {
      for (const fn of this.listeners.get("click") || []) fn();
    }
    find(pred) {
      if (pred(this)) return this;
      for (const c of this.children) {
        if (c instanceof FakeElement) {
          const hit = c.find(pred);
          if (hit) return hit;
        }
      }
      return null;
    }
  }
  const doc = {
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (text) => ({ nodeType: 3, textContent: String(text) }),
  };
  return { doc, FakeElement };
}

function loadPlugin(overrides = {}) {
  const notifications = [];
  const openedFiles = [];
  const spawned = [];
  const toolbarItems = [];
  const settingsPages = [];
  const unloads = [];
  const storageMap = new Map();

  const api = {
    getPluginDir: () => pluginDir,
    notify: (msg) => notifications.push(msg),
    onUnload: (fn) => unloads.push(fn),
    workspace: {
      getFolders: () => overrides.folders ?? ["C:\\Work"],
      readFile: async (p) => fs.readFileSync(p, "utf8"),
      openFile: async (p, opts) => {
        openedFiles.push({ path: p, opts });
      },
    },
    git: {
      refreshWorkspace: async () => {},
    },
    storage: {
      get: async (k) => storageMap.get(k),
      set: async (k, v) => { storageMap.set(k, v); },
    },
    assets: {
      getDataDir: async () => "C:\\Data\\pdfdown",
      getState: async () => overrides.assetState ?? { dataDir: "C:\\Data\\pdfdown", bundles: {}, totalBytes: 0 },
      installBundles: async () => ({ dataDir: "C:\\Data\\pdfdown", installed: 3, skipped: 0 }),
      removeBundles: async () => ({ removed: 3 }),
    },
    process: {
      resolveHostPython: async () => overrides.pythonPath ?? "C:\\Python\\python.exe",
      spawn: async (opts) => {
        const record = {
          opts,
          written: [],
          killed: false,
          emit: (ev) => opts.onEvent?.(ev),
        };
        spawned.push(record);
        if (opts.args.includes("--probe")) {
          queueMicrotask(() => {
            record.emit({
              type: "stdout",
              line: JSON.stringify({
                type: "probe",
                modules: overrides.probeModules ?? { fitz: true, onnxruntime: true },
              }),
            });
            record.emit({ type: "exit", code: 0 });
          });
        }
        return {
          id: `p-${spawned.length}`,
          write: async (d) => record.written.push(d),
          writeLine: async (l) => record.written.push(l),
          closeStdin: async () => {},
          kill: async () => {
            record.killed = true;
            record.emit({ type: "exit", code: 1 });
          },
        };
      },
    },
    registerFileViewerToolbarItem: (item) => toolbarItems.push(item),
    registerSettingsPage: (page) => settingsPages.push(page),
  };

  const exportsObj = {};
  const code = fs.readFileSync(mainJsPath, "utf8");
  vm.runInNewContext(code, { exports: exportsObj, console, queueMicrotask, setTimeout, clearTimeout });
  exportsObj.activate(api);
  return { api, notifications, openedFiles, spawned, toolbarItems, settingsPages, unloads };
}

test("PDFdown registers PDF toolbar item and settings page", () => {
  const { toolbarItems, settingsPages } = loadPlugin();
  assert.equal(toolbarItems.length, 1);
  assert.deepEqual(Array.from(toolbarItems[0].extensions), ["pdf"]);
  assert.equal(settingsPages.length, 1);
  assert.equal(settingsPages[0].after, "plugins");
});

test("PDFdown shows toast when dependencies are missing", async () => {
  const { toolbarItems, notifications, spawned } = loadPlugin({
    probeModules: { fitz: false, pypdfium2: false, pdfminer: false },
  });
  const { doc } = createFakeDom();
  const host = doc.createElement("div");
  toolbarItems[0].render(host, { path: "C:\\Work\\paperA.pdf", ext: "pdf", visible: true });

  const btn = host.find((el) => el.className === "pdfdown-export-btn");
  assert.ok(btn);
  assert.match(btn.innerHTML, /<svg\b/);
  assert.doesNotMatch(btn.innerHTML, /<span>/);
  assert.equal(btn.getAttribute("aria-label"), "导出 Markdown");
  assert.ok(btn.title.includes("导出 Markdown"));
  btn.click();
  await new Promise((r) => setTimeout(r, 20));

  assert.equal(spawned.length, 1); // only --probe, never conversion
  assert.ok(notifications.some((m) => m.includes("尚未安装本地依赖")));
});

test("PDFdown isolates multi-tab toolbar state, supports cancel, and opens result in split pane", async () => {
  const { toolbarItems, openedFiles, notifications, spawned } = loadPlugin();
  const { doc } = createFakeDom();
  const hostA = doc.createElement("div");
  const hostB = doc.createElement("div");
  toolbarItems[0].render(hostA, { path: "C:\\Work\\paperA.pdf", ext: "pdf", visible: true });
  toolbarItems[0].render(hostB, { path: "C:\\Work\\paperB.pdf", ext: "pdf", visible: true });

  // Trigger export on paperA only.
  const btnA = hostA.find((el) => el.className === "pdfdown-export-btn");
  btnA.click();
  await new Promise((r) => setTimeout(r, 20));

  // paperA shows progress pill, paperB still shows normal export button.
  assert.ok(hostA.find((el) => el.className === "pdfdown-progress-pill"));
  assert.ok(hostB.find((el) => el.className === "pdfdown-export-btn"));

  // Emit progress and done on paperA's converter process.
  const convProc = spawned.find((p) => !p.opts.args.includes("--probe"));
  assert.ok(convProc);
  const task = JSON.parse(convProc.written[0]);
  assert.equal(task.pdfPath, "C:\\Work\\paperA.pdf");
  assert.equal(task.outputRoot, "C:\\Work");

  convProc.emit({
    type: "stdout",
    line: JSON.stringify({
      type: "progress",
      stage: "extracting",
      page: 2,
      total: 5,
      percent: 40,
    }),
  });
  const progressText = hostA.find((el) => el.className === "pdfdown-progress-text");
  assert.equal(progressText.textContent, "解析中 2/5 页");

  convProc.emit({
    type: "stdout",
    line: JSON.stringify({
      type: "done",
      mdPath: "C:\\Work\\paperA\\paperA.md",
      pages: 5,
      figures: 2,
      tables: 1,
      formulas: 4,
    }),
  });
  convProc.emit({ type: "exit", code: 0 });
  await new Promise((r) => setTimeout(r, 10));

  assert.equal(openedFiles.length, 1);
  assert.equal(openedFiles[0].path, "C:\\Work\\paperA\\paperA.md");
  assert.equal(openedFiles[0].opts?.targetGroup, "other");
  const savedDirEl = hostA.find((el) => el.className === "pdfdown-saved-dir");
  assert.ok(savedDirEl);
  assert.equal(savedDirEl.textContent, "C:\\Work\\paperA");

  // Now test cancel on paperB.
  const btnB = hostB.find((el) => el.className === "pdfdown-export-btn");
  btnB.click();
  await new Promise((r) => setTimeout(r, 20));
  const cancelBtn = hostB.find((el) => el.className === "pdfdown-cancel-btn");
  assert.ok(cancelBtn);
  cancelBtn.click();
  await new Promise((r) => setTimeout(r, 10));

  const procB = spawned[spawned.length - 1];
  assert.equal(procB.killed, true);
  assert.ok(notifications.some((m) => m.includes("已取消导出 Markdown")));
});
