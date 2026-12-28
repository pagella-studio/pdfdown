(function () {
  "use strict";

  const ICON_EXPORT =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>' +
    '<polyline points="7 10 12 15 17 10"/>' +
    '<line x1="12" y1="15" x2="12" y2="3"/>' +
    "</svg>";

  const ICON_CLOSE =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<line x1="18" y1="6" x2="6" y2="18"/>' +
    '<line x1="6" y1="6" x2="18" y2="18"/>' +
    "</svg>";

  const DEFAULT_MANIFEST = {
    schemaVersion: 1,
    releaseTag: "v1.0.0",
    defaultBaseUrl: "https://github.com/pagella-studio/pdfdown/releases/download/v1.0.0",
    bundles: [
      {
        id: "runtime-win64",
        label: "运行库（win-x64）",
        description: "onnxruntime、pypdfium2、pdfminer.six、numpy",
        filename: "pdfdown-runtime-win64.zip",
        targetSubdir: "runtime",
        expectedBytes: 62914560,
        maxBytes: 104857600,
        required: true,
        sha256: "",
      },
      {
        id: "layout-model",
        label: "版面模型",
        description: "DocLayout-YOLO ONNX，识别分栏、图表与公式区域",
        filename: "pdfdown-layout-model.zip",
        targetSubdir: "models/layout",
        expectedBytes: 41943040,
        maxBytes: 104857600,
        required: false,
        sha256: "",
      },
      {
        id: "formula-encoder",
        label: "公式编码模型",
        description: "Pix2Text-MFR ONNX 视觉编码器",
        filename: "pdfdown-formula-encoder.zip",
        targetSubdir: "models/formula/encoder",
        expectedBytes: 81000000,
        maxBytes: 104857600,
        required: true,
        sha256: "",
      },
      {
        id: "formula-decoder",
        label: "公式解码模型",
        description: "Pix2Text-MFR ONNX LaTeX 解码器与词表",
        filename: "pdfdown-formula-decoder.zip",
        targetSubdir: "models/formula/decoder",
        expectedBytes: 28000000,
        maxBytes: 104857600,
        required: true,
        sha256: "",
      },
    ],
  };

  function joinPath(base, ...parts) {
    const useBackslash = base.includes("\\");
    const sep = useBackslash ? "\\" : "/";
    let out = base.replace(/[\\/]+$/, "");
    for (const part of parts) {
      const cleaned = String(part || "").replace(/^[\\/]+|[\\/]+$/g, "").replace(/[\\/]+/g, sep);
      if (cleaned) out += sep + cleaned;
    }
    return out;
  }

  function dirname(filePath) {
    const normalized = String(filePath || "").replace(/[\\/]+$/, "");
    const idx = Math.max(normalized.lastIndexOf("\\"), normalized.lastIndexOf("/"));
    return idx >= 0 ? normalized.slice(0, idx) : ".";
  }

  function fileStem(filePath) {
    const normalized = String(filePath || "").replace(/[\\/]+$/, "");
    const idx = Math.max(normalized.lastIndexOf("\\"), normalized.lastIndexOf("/"));
    const base = idx >= 0 ? normalized.slice(idx + 1) : normalized;
    return base.replace(/\.pdf$/i, "") || "document";
  }

  function normKey(filePath) {
    return String(filePath || "").replace(/\\/g, "/").toLowerCase();
  }

  function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n <= 0) return "0 MB";
    if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(n / 1024))} KB`;
  }

  exports.activate = function activate(api) {
    const pluginDir = api.getPluginDir();
    const converterScript = joinPath(pluginDir, "py", "converter.py");
    const manifestPath = joinPath(pluginDir, "assets-manifest.json");

    // Per-PDF active job and last saved path state so multiple open PDF tabs stay completely isolated.
    const jobsByPath = new Map();
    const savedByPath = new Map();
    const toolbarListeners = new Set();
    const settingsListeners = new Set();

    let manifestCache = DEFAULT_MANIFEST;
    let cachedAssetState = null;
    let cachedProbe = null;
    let installing = false;
    let installProgress = null;
    let installError = "";

    function notifyToolbars() {
      for (const fn of toolbarListeners) {
        try {
          fn();
        } catch {}
      }
    }

    function notifySettings() {
      for (const fn of settingsListeners) {
        try {
          fn();
        } catch {}
      }
    }

    async function loadManifest() {
      try {
        const raw = await api.workspace.readFile(manifestPath);
        const parsed = JSON.parse(raw);
        if (parsed && Array.isArray(parsed.bundles) && parsed.bundles.length > 0) {
          manifestCache = parsed;
        }
      } catch {
        manifestCache = DEFAULT_MANIFEST;
      }
      return manifestCache;
    }

    async function getRuntimeEnv(dataDir) {
      const sitePackages = joinPath(dataDir, "runtime", "site-packages");
      const runtimeRoot = joinPath(dataDir, "runtime");
      const sep = dataDir.includes("\\") ? ";" : ":";
      return {
        PYTHONIOENCODING: "utf-8",
        PYTHONUTF8: "1",
        HF_HUB_OFFLINE: "1",
        TRANSFORMERS_OFFLINE: "1",
        DISABLE_MODEL_SOURCE_CHECK: "True",
        PDFDOWN_SITE_PACKAGES: `${sitePackages}${sep}${runtimeRoot}`,
        PYTHONPATH: `${sitePackages}${sep}${runtimeRoot}`,
      };
    }

    async function probeEnvironment() {
      const pythonPath = await api.process.resolveHostPython();
      const assetState = await api.assets.getState().catch(() => null);
      cachedAssetState = assetState;
      if (!pythonPath) {
        cachedProbe = { ready: false, pythonPath: null, modules: {}, reason: "未找到内置 Python 运行时" };
        notifySettings();
        return cachedProbe;
      }
      const dataDir = assetState?.dataDir || (await api.assets.getDataDir());
      const env = await getRuntimeEnv(dataDir);

      const probeResult = await new Promise((resolve) => {
        let settled = false;
        let modules = {};
        const finish = (val) => {
          if (settled) return;
          settled = true;
          resolve(val);
        };
        api.process
          .spawn({
            file: pythonPath,
            args: ["-B", converterScript, "--probe"],
            cwd: pluginDir,
            env,
            onEvent(ev) {
              if (ev.type === "stdout" && ev.line) {
                try {
                  const msg = JSON.parse(ev.line);
                  if (msg && msg.type === "probe" && msg.modules) {
                    modules = msg.modules;
                  }
                } catch {}
              } else if (ev.type === "exit") {
                const hasPdf = Boolean(modules.fitz || modules.pypdfium2 || modules.pdfminer);
                finish({
                  ready: hasPdf,
                  pythonPath,
                  modules,
                  reason: hasPdf ? "" : "尚未安装 PDF 解析依赖",
                });
              } else if (ev.type === "error") {
                finish({ ready: false, pythonPath, modules: {}, reason: ev.message || "环境检测失败" });
              }
            },
          })
          .then((proc) => proc.closeStdin().catch(() => {}))
          .catch((err) => {
            finish({ ready: false, pythonPath, modules: {}, reason: String(err) });
          });
      });

      cachedProbe = probeResult;
      notifySettings();
      return probeResult;
    }

    async function checkReadyForExport() {
      if (cachedProbe && cachedProbe.ready) return cachedProbe;
      return probeEnvironment();
    }

    function resolveOutputRoot(pdfPath) {
      return dirname(pdfPath);
    }

    async function startExport(pdfPath) {
      const key = normKey(pdfPath);
      if (jobsByPath.has(key)) return;

      const probe = await checkReadyForExport();
      if (!probe.ready || !probe.pythonPath) {
        api.notify("PDFdown 尚未安装本地依赖，请先前往「设置 → 扩展 → PDFdown」安装依赖");
        return;
      }

      const dataDir = cachedAssetState?.dataDir || (await api.assets.getDataDir());
      const modelsDir = joinPath(dataDir, "models");
      const outputRoot = resolveOutputRoot(pdfPath);
      const env = await getRuntimeEnv(dataDir);

      const job = {
        path: pdfPath,
        stage: "inspecting",
        message: "正在检查文字层…",
        percent: 2,
        cancelled: false,
        handle: null,
      };
      jobsByPath.set(key, job);
      notifyToolbars();

      let donePayload = null;
      let errorPayload = null;
      let stderrTail = "";

      try {
        const handle = await api.process.spawn({
          file: probe.pythonPath,
          args: ["-B", converterScript],
          cwd: pluginDir,
          env,
          onEvent(ev) {
            if (ev.type === "stdout" && ev.line) {
              try {
                const msg = JSON.parse(ev.line);
                if (msg.type === "progress") {
                  job.stage = msg.stage || job.stage;
                  if (msg.page > 0 && msg.total > 0) {
                    job.message = `解析中 ${msg.page}/${msg.total} 页`;
                  } else if (msg.message) {
                    job.message = msg.message;
                  }
                  if (typeof msg.percent === "number") job.percent = msg.percent;
                  notifyToolbars();
                } else if (msg.type === "done") {
                  donePayload = msg;
                } else if (msg.type === "error") {
                  errorPayload = msg;
                }
              } catch {}
            } else if (ev.type === "stderr" && ev.line) {
              stderrTail = ev.line;
            } else if (ev.type === "error") {
              errorPayload = { code: "SPAWN_ERROR", message: ev.message || "子进程启动失败" };
            } else if (ev.type === "exit") {
              jobsByPath.delete(key);
              notifyToolbars();
              if (job.cancelled) {
                api.notify("已取消导出 Markdown");
                return;
              }
              if (donePayload && donePayload.mdPath) {
                savedByPath.set(key, {
                  mdPath: donePayload.mdPath,
                  outputDir: dirname(donePayload.mdPath),
                });
                notifyToolbars();
                const summary = `已导出 Markdown（${donePayload.pages} 页，${donePayload.figures} 图，${donePayload.tables} 表，${donePayload.formulas} 公式）`;
                api.notify(summary);
                void api.git.refreshWorkspace().catch(() => {});
                void api.workspace.openFile(donePayload.mdPath, { targetGroup: "other" }).catch(() => {
                  void api.workspace.openFile(donePayload.mdPath).catch(() => {});
                });
              } else {
                const msg =
                  (errorPayload && errorPayload.message) ||
                  (stderrTail ? `转换失败：${stderrTail}` : "PDF 转换失败，请检查文件是否有效");
                api.notify(msg);
              }
            }
          },
        });

        job.handle = handle;
        const task = {
          pdfPath,
          outputRoot,
          stem: fileStem(pdfPath),
          modelsDir,
        };
        await handle.writeLine(JSON.stringify(task));
        await handle.closeStdin();
      } catch (err) {
        jobsByPath.delete(key);
        notifyToolbars();
        api.notify(`无法启动 PDFdown 转换进程：${err instanceof Error ? err.message : String(err)}`);
      }
    }

    async function cancelExport(pdfPath) {
      const key = normKey(pdfPath);
      const job = jobsByPath.get(key);
      if (!job) return;
      job.cancelled = true;
      job.message = "正在取消…";
      notifyToolbars();
      if (job.handle) {
        try {
          await job.handle.kill();
        } catch {}
      }
    }

    // 1. Register PDFView toolbar button on the right side.
    api.registerFileViewerToolbarItem({
      id: "export-markdown",
      extensions: ["pdf"],
      order: 100,
      render(container, ctx) {
        const root = container.ownerDocument.createElement("div");
        root.className = "pdfdown-toolbar";
        container.appendChild(root);

        const pdfPath = ctx.path;
        const key = normKey(pdfPath);

        function paint() {
          root.replaceChildren();
          const job = jobsByPath.get(key);
          if (job) {
            const pill = container.ownerDocument.createElement("div");
            pill.className = "pdfdown-progress-pill";
            pill.setAttribute("role", "status");
            pill.setAttribute("aria-live", "polite");

            const spinner = container.ownerDocument.createElement("span");
            spinner.className = "pdfdown-spinner";
            spinner.setAttribute("aria-hidden", "true");

            const text = container.ownerDocument.createElement("span");
            text.className = "pdfdown-progress-text";
            text.textContent = job.message || "正在转换…";
            text.title = job.message || "正在转换…";

            const cancelBtn = container.ownerDocument.createElement("button");
            cancelBtn.type = "button";
            cancelBtn.className = "pdfdown-cancel-btn";
            cancelBtn.title = "取消导出";
            cancelBtn.setAttribute("aria-label", "取消导出");
            cancelBtn.innerHTML = ICON_CLOSE;
            cancelBtn.addEventListener("click", () => {
              void cancelExport(pdfPath);
            });

            pill.append(spinner, text, cancelBtn);
            root.appendChild(pill);
            return;
          }

          const saved = savedByPath.get(key);
          if (saved && saved.outputDir) {
            const savedBtn = container.ownerDocument.createElement("button");
            savedBtn.type = "button";
            savedBtn.className = "pdfdown-saved-path";
            savedBtn.title = `已保存至：${saved.outputDir}\n点击打开 Markdown 文件`;
            const savedPrefix = container.ownerDocument.createElement("span");
            savedPrefix.className = "pdfdown-saved-prefix";
            savedPrefix.textContent = "已保存至";
            const savedDir = container.ownerDocument.createElement("span");
            savedDir.className = "pdfdown-saved-dir";
            savedDir.textContent = saved.outputDir;
            savedBtn.append(savedPrefix, savedDir);
            savedBtn.addEventListener("click", () => {
              void api.workspace.openFile(saved.mdPath, { targetGroup: "other" }).catch(() => {
                void api.workspace.openFile(saved.mdPath).catch(() => {});
              });
            });
            root.appendChild(savedBtn);
          }

          const btn = container.ownerDocument.createElement("button");
          btn.type = "button";
          btn.className = "pdfdown-export-btn";
          btn.title = "将当前文字型 PDF 导出为 Markdown";
          btn.setAttribute("aria-label", "导出 Markdown");
          btn.innerHTML = `${ICON_EXPORT}<span>导出 Markdown</span>`;
          btn.addEventListener("click", () => {
            void startExport(pdfPath);
          });
          root.appendChild(btn);
        }

        paint();
        toolbarListeners.add(paint);
        return function cleanup() {
          toolbarListeners.delete(paint);
          root.remove();
        };
      },
    });

    // 2. Register dedicated PDFdown settings page (unified with SettingsView).
    api.registerSettingsPage({
      id: "settings",
      label: "PDFdown",
      keywords: ["pdf", "markdown", "pdfdown", "onnx", "公式", "依赖", "模型"],
      after: "plugins",
      render(container) {
        const doc = container.ownerDocument;
        const root = doc.createElement("div");
        root.className = "pdfdown-settings";
        container.appendChild(root);

        let customMirror = "";
        void api.storage.get("mirrorBaseUrl").then((val) => {
          if (typeof val === "string") customMirror = val.trim();
          paint();
        });
        void loadManifest().then(() => probeEnvironment());

        async function handleInstall() {
          if (installing) return;
          installing = true;
          installError = "";
          installProgress = { message: "正在准备安装清单…", percent: 0, bundleIndex: 0, bundleTotal: 0 };
          notifySettings();
          try {
            const manifest = await loadManifest();
            const baseUrl = (customMirror || manifest.defaultBaseUrl || "").replace(/\/+$/, "");
            const validBundles = (manifest.bundles || []).filter((b) => b && b.filename);
            const readyBundles = validBundles.filter((b) => b.sha256 && b.sha256.length === 64);
            const missingRequired = validBundles.filter(
              (b) => b.required && (!b.sha256 || b.sha256.length !== 64)
            );
            if (missingRequired.length > 0 || readyBundles.length === 0) {
              throw new Error("当前依赖清单尚未配置有效的 SHA256 校验值。");
            }
            const specs = readyBundles.map((b) => ({
              id: b.id,
              label: b.label,
              url: `${baseUrl}/${b.filename}`,
              sha256: b.sha256,
              targetSubdir: b.targetSubdir,
              expectedBytes: b.expectedBytes || 0,
              maxBytes: b.maxBytes || 104857600,
            }));
            const result = await api.assets.installBundles(specs, (progress) => {
              installProgress = progress;
              notifySettings();
            });
            api.notify(`PDFdown 依赖补全完成（新装 ${result.installed} 项，跳过 ${result.skipped} 项）`);
          } catch (err) {
            installError = err instanceof Error ? err.message : String(err);
          } finally {
            installing = false;
            await probeEnvironment().catch(() => {});
            notifySettings();
          }
        }

        async function handleUninstall() {
          if (installing) return;
          installError = "";
          try {
            const manifest = await loadManifest();
            const subdirs = [...new Set((manifest.bundles || []).map((b) => b.targetSubdir).filter(Boolean))];
            if (!subdirs.includes("models")) subdirs.push("models");
            await api.assets.removeBundles(subdirs);
            await probeEnvironment();
            api.notify("已清理 PDFdown 离线依赖与模型");
          } catch (err) {
            installError = err instanceof Error ? err.message : String(err);
            notifySettings();
          }
        }

        function paint() {
          root.replaceChildren();

          const header = doc.createElement("div");
          header.className = "pdfdown-settings-header";
          const h1 = doc.createElement("h1");
          h1.textContent = "PDFdown";
          header.append(h1);
          root.appendChild(header);

          // Card 1: Local Runtime & Models
          const card = doc.createElement("section");
          card.className = "pdfdown-card";

          const head = doc.createElement("div");
          head.className = "pdfdown-card-head";
          const headText = doc.createElement("div");
          const h3 = doc.createElement("h3");
          h3.textContent = "本地依赖";
          const sub = doc.createElement("p");
          sub.textContent = "依赖保存在本地，下载完成后可离线使用。";
          headText.append(h3, sub);

          const badge = doc.createElement("span");
          const isReady = Boolean(cachedProbe && cachedProbe.ready);
          badge.className = `pdfdown-badge ${installing ? "warn" : isReady ? "ok" : "warn"}`;
          const dot = doc.createElement("span");
          dot.className = "pdfdown-badge-dot";
          const badgeLabel = doc.createElement("span");
          badgeLabel.textContent = installing
            ? "补全中"
            : isReady
            ? "已就绪"
            : "未就绪";
          badge.append(dot, badgeLabel);
          head.append(headText, badge);
          card.appendChild(head);

          // Bundle list
          const list = doc.createElement("div");
          list.className = "pdfdown-bundle-list";
          const installedMap = (cachedAssetState && cachedAssetState.bundles) || {};
          for (const b of manifestCache.bundles || []) {
            const row = doc.createElement("div");
            row.className = "pdfdown-bundle-row";

            const meta = doc.createElement("div");
            meta.className = "pdfdown-bundle-meta";
            const title = doc.createElement("div");
            title.className = "pdfdown-bundle-title";
            title.textContent = b.label;
            const bdesc = doc.createElement("div");
            bdesc.className = "pdfdown-bundle-desc";
            bdesc.textContent = b.description || "";
            meta.append(title, bdesc);

            const rec = installedMap[b.id];
            const status = doc.createElement("div");
            status.className = "pdfdown-bundle-status" + (rec && rec.exists ? " installed" : "");
            if (rec && rec.exists) {
              status.textContent = `已安装 · ${formatBytes(rec.sizeBytes)}`;
            } else if (!b.sha256 || b.sha256.length !== 64) {
              status.textContent = "待发布";
            } else {
              status.textContent = `约 ${formatBytes(b.expectedBytes)}`;
            }

            row.append(meta, status);
            list.appendChild(row);
          }
          card.appendChild(list);

          if (installing && installProgress) {
            const pWrap = doc.createElement("div");
            pWrap.className = "pdfdown-progress-wrap";
            const pMeta = doc.createElement("div");
            pMeta.className = "pdfdown-progress-meta";
            const pMsg = doc.createElement("span");
            const idxPrefix =
              installProgress.bundleTotal > 0 && installProgress.bundleIndex > 0
                ? `[${installProgress.bundleIndex}/${installProgress.bundleTotal}] `
                : "";
            pMsg.textContent = `${idxPrefix}${installProgress.message || "正在安装…"}`;
            const pPct = doc.createElement("span");
            pPct.textContent =
              typeof installProgress.percent === "number" ? `${installProgress.percent}%` : "";
            pMeta.append(pMsg, pPct);

            const track = doc.createElement("div");
            track.className = "pdfdown-progress-track";
            const fill = doc.createElement("div");
            fill.className = "pdfdown-progress-fill";
            fill.style.width = `${Math.max(4, Math.min(100, installProgress.percent || 10))}%`;
            track.appendChild(fill);
            pWrap.append(pMeta, track);
            card.appendChild(pWrap);
          }

          if (installError) {
            const errBox = doc.createElement("div");
            errBox.className = "pdfdown-error-box";
            errBox.textContent = installError;
            card.appendChild(errBox);
          }

          const actions = doc.createElement("div");
          actions.className = "pdfdown-actions";

          const installBtn = doc.createElement("button");
          installBtn.type = "button";
          installBtn.className = "pdfdown-btn pdfdown-btn-primary";
          installBtn.disabled = installing;
          installBtn.textContent = installing ? "正在补全…" : "补全依赖";
          installBtn.addEventListener("click", () => void handleInstall());

          const probeBtn = doc.createElement("button");
          probeBtn.type = "button";
          probeBtn.className = "pdfdown-btn";
          probeBtn.disabled = installing;
          probeBtn.textContent = "检测";
          probeBtn.addEventListener("click", () => {
            installError = "";
            void probeEnvironment().then((p) => {
              api.notify(p.ready ? "PDFdown 本地依赖已就绪" : p.reason || "尚未补全本地依赖");
            });
          });

          const removeBtn = doc.createElement("button");
          removeBtn.type = "button";
          removeBtn.className = "pdfdown-btn pdfdown-btn-danger";
          removeBtn.disabled = installing || !cachedAssetState || cachedAssetState.totalBytes <= 0;
          removeBtn.textContent = "清理";
          removeBtn.addEventListener("click", () => void handleUninstall());

          actions.append(installBtn, probeBtn, removeBtn);
          card.appendChild(actions);

          if (cachedAssetState && cachedAssetState.dataDir) {
            const note = doc.createElement("p");
            note.className = "pdfdown-note";
            note.append(doc.createTextNode("数据目录："));
            const code = doc.createElement("code");
            code.textContent = cachedAssetState.dataDir;
            note.append(code);
            if (cachedAssetState.totalBytes > 0) {
              note.append(doc.createTextNode(`（已占用 ${formatBytes(cachedAssetState.totalBytes)}）`));
            }
            card.appendChild(note);
          }

          root.appendChild(card);

          // Card 2: Mirror
          const advCard = doc.createElement("section");
          advCard.className = "pdfdown-card";
          const advHead = doc.createElement("div");
          advHead.className = "pdfdown-card-head";
          const advHeadText = doc.createElement("div");
          const advH3 = doc.createElement("h3");
          advH3.textContent = "下载源";
          const advSub = doc.createElement("p");
          advSub.textContent = "留空使用默认源，也可指定自定义镜像目录。";
          advHeadText.append(advH3, advSub);
          advHead.appendChild(advHeadText);
          advCard.appendChild(advHead);

          const field = doc.createElement("label");
          field.className = "pdfdown-field";
          field.textContent = "镜像地址";
          const input = doc.createElement("input");
          input.type = "url";
          input.placeholder = manifestCache.defaultBaseUrl || "https://...";
          input.value = customMirror;
          input.addEventListener("change", () => {
            customMirror = input.value.trim();
            void api.storage.set("mirrorBaseUrl", customMirror).then(() => {
              api.notify("已保存下载源");
            });
          });
          field.appendChild(input);
          advCard.appendChild(field);

          const outNote = doc.createElement("p");
          outNote.className = "pdfdown-note";
          outNote.append(doc.createTextNode("导出至源 PDF 同级目录的 "));
          const outCode = doc.createElement("code");
          outCode.textContent = "<论文名>/";
          outNote.append(outCode, doc.createTextNode(" 下，仅支持含文字层的 PDF。"));
          advCard.appendChild(outNote);

          root.appendChild(advCard);
        }

        paint();
        settingsListeners.add(paint);
        return function cleanup() {
          settingsListeners.delete(paint);
          root.remove();
        };
      },
    });

    // Clean up any in-flight jobs if the plugin unloads.
    api.onUnload(() => {
      for (const job of jobsByPath.values()) {
        job.cancelled = true;
        if (job.handle) {
          void job.handle.kill().catch(() => {});
        }
      }
      jobsByPath.clear();
    });
  };
})();
