// Live demo drawer: talks to the GlioTRUST Hugging Face Space through @gradio/client.
// The client is loaded only when the drawer is opened, so the page itself stays light.

type Probs = { glioblastoma?: number; astrocytoma?: number; oligodendroglioma?: number };
type Result = {
  ok?: boolean;
  error?: string | null;
  idh?: { p_mutant?: number; image?: number; radiomics?: number };
  codel?: { p_codeleted?: number | null; note?: string };
  cns5?: { probs?: Probs; pred?: string };
  grade4?: { p?: number };
  decision?: { action?: string; set?: string[]; alpha?: number; reason?: string };
  tumour?: { wt_ml?: number; et_ml?: number; mask?: string };
  images?: { mri?: string; cam?: string };
  timing_s?: Record<string, number>;
  model?: { version?: string; fold?: string };
  reference?: { idh?: string; codel?: string; cns5?: string } | null;
};
type Example = { id: string; title?: string; cohort?: string; reference?: { idh?: string; codel?: string; cns5?: string }; source?: string };

const dlg = document.querySelector<HTMLDialogElement>("[data-drawer]");

if (dlg) {
  const SPACE = dlg.dataset.space!;
  const $ = <T extends Element = HTMLElement>(s: string) => dlg.querySelector<T>(s)!;
  const $$ = <T extends Element = HTMLElement>(s: string) => Array.from(dlg.querySelectorAll<T>(s));
  const status = $("[data-status]");
  let client: any = null;
  let gradio: any = null;
  let connecting: Promise<any> | null = null;
  const files: Record<string, File | null> = { t1: null, t1c: null, t2: null, flair: null, mask: null };
  let sex = "F";
  let lastRun: () => void = () => {};
  let lastResult: Result | null = null;

  const setStatus = (state: string, text: string) => {
    status.dataset.state = state;
    status.querySelector("span")!.textContent = text;
  };

  const step = (n: number) => {
    $$("[data-pane]").forEach((p) => (p.hidden = p.getAttribute("data-pane") !== String(n)));
    $$("[data-st]").forEach((s) => s.classList.toggle("on", Number(s.getAttribute("data-st")) <= n));
    $(".dr-body").scrollTo({ top: 0 });
  };

  const connect = () => {
    if (client) return Promise.resolve(client);
    if (connecting) return connecting;
    setStatus("waking", "Connecting");
    const slow = setTimeout(() => setStatus("waking", "Waking the free server"), 2500);
    connecting = import("@gradio/client")
      .then((mod) => {
        gradio = mod;
        return mod.Client.connect(SPACE, {
          status_callback: (s: any) => {
            const st = String(s?.status || s?.stage || "").toLowerCase();
            if (st.includes("sleep") || st.includes("start") || st.includes("build")) setStatus("waking", "Waking the free server");
          },
        });
      })
      .then((c) => {
        clearTimeout(slow);
        client = c;
        setStatus("ready", "Ready");
        return c;
      })
      .catch((e) => {
        clearTimeout(slow);
        connecting = null;
        setStatus("error", "Offline");
        throw e;
      });
    return connecting;
  };

  const unwrap = (d: any): any => {
    let v = Array.isArray(d) ? d[0] : d;
    if (typeof v === "string") {
      try {
        v = JSON.parse(v);
      } catch {
        /* keep the string */
      }
    }
    return v;
  };

  // ---------- examples ----------
  const exList = $("[data-examples]");
  const typeName = (s?: string) =>
    !s ? "" : s.toLowerCase().startsWith("glio") ? "Glioblastoma" : s.toLowerCase().startsWith("astro") ? "Astrocytoma" : s.toLowerCase().startsWith("oligo") ? "Oligodendroglioma" : s;
  const typeClass = (s?: string) => {
    const t = (s || "").toLowerCase();
    return t.startsWith("glio") ? "c-gbm" : t.startsWith("astro") ? "c-astro" : t.startsWith("oligo") ? "c-oligo" : "";
  };
  const loadExamples = async () => {
    try {
      const c = await connect();
      const r = await c.predict("/examples", {});
      const list: Example[] = unwrap(r.data) || [];
      exList.innerHTML = "";
      list.forEach((ex) => {
        const li = document.createElement("li");
        const b = document.createElement("button");
        b.type = "button";
        b.className = `ex-card ${typeClass(ex.reference?.cns5)}`;
        const ref = ex.reference?.cns5 ? `Reference: ${typeName(ex.reference.cns5)}` : "";
        b.innerHTML = `<span class="dot"></span><span><b></b><small></small></span><span class="go">Run →</span>`;
        b.querySelector("b")!.textContent = ex.title || ex.id;
        b.querySelector("small")!.textContent = [ex.cohort, ref].filter(Boolean).join(" · ");
        b.addEventListener("click", () => runExample(ex));
        li.append(b);
        exList.append(li);
      });
      if (!list.length) exList.innerHTML = `<li class="note-li">No examples available.</li>`;
    } catch {
      exList.innerHTML = `<li class="note-li">The demo server could not be reached. It may be starting up: please try again in a minute, or open it on Hugging Face.</li>`;
    }
  };

  // ---------- running ----------
  let timer = 0;
  const busy = (on: boolean, text = "") => {
    $("[data-busy]").hidden = !on;
    $("[data-result]").hidden = on || !lastResult;
    $("[data-err]").hidden = true;
    if (on) {
      $("[data-busy-t]").textContent = text;
      const t0 = performance.now();
      clearInterval(timer);
      timer = window.setInterval(() => ($("[data-busy-s]").textContent = `${Math.round((performance.now() - t0) / 1000)} s`), 500);
    } else clearInterval(timer);
  };
  const fail = (msg: string) => {
    busy(false);
    $("[data-result]").hidden = true;
    $("[data-err]").hidden = false;
    $("[data-err-t]").textContent = msg;
  };

  const runExample = (ex: Example) => {
    lastRun = () => runExample(ex);
    step(3);
    lastResult = null;
    busy(true, "Running the example patient");
    connect()
      .then((c) => c.predict("/run_example", { example_id: ex.id }))
      .then((r: any) => show(unwrap(r.data), ex))
      .catch((e) => fail(`The demo could not run: ${e?.message || e}`));
  };

  const runUpload = () => {
    lastRun = runUpload;
    step(3);
    lastResult = null;
    busy(true, "Uploading the scans");
    const age = Number($<HTMLInputElement>("[data-age]").value);
    connect()
      .then(async (c) => {
        const h = gradio.handle_file;
        const job = c.submit("/predict", {
          t1: h(files.t1),
          t1c: h(files.t1c),
          t2: h(files.t2),
          flair: h(files.flair),
          mask: files.mask ? h(files.mask) : null,
          age,
          sex,
        });
        for await (const msg of job) {
          if (msg.type === "status") {
            const m = msg as any;
            if (m.stage === "error") throw new Error(m.message || "server error");
            const prog = m.progress_data?.[0];
            if (prog?.desc) $("[data-busy-t]").textContent = prog.desc;
            else if (typeof m.position === "number" && m.position > 0) $("[data-busy-t]").textContent = `In the queue: position ${m.position + 1}`;
            else if (m.stage === "pending") $("[data-busy-t]").textContent = "Processing the scans (about 1–3 minutes)";
          }
          if (msg.type === "data") {
            show(unwrap((msg as any).data), null);
            break;
          }
        }
      })
      .catch((e) => fail(`The demo could not run: ${e?.message || e}`));
  };

  // ---------- result card ----------
  const pct = (v?: number | null) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");
  const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const show = (r: Result, ex: Example | null) => {
    if (!r || r.ok === false) return fail(r?.error || "The model returned no result.");
    lastResult = r;
    busy(false);
    const box = $("[data-result]");
    const probs = r.cns5?.probs || {};
    const pred = typeName(r.cns5?.pred);
    const refer = (r.decision?.action || "").toLowerCase() === "refer";
    const rows: [string, string, number | undefined][] = [
      ["Glioblastoma", "c-gbm", probs.glioblastoma],
      ["Astrocytoma", "c-astro", probs.astrocytoma],
      ["Oligodendroglioma", "c-oligo", probs.oligodendroglioma],
    ];
    const ref = ex?.reference || r.reference || null;
    const match = ref?.cns5 ? typeName(ref.cns5) === pred : null;
    box.innerHTML = `
      <div class="verdict ${typeClass(r.cns5?.pred)}">
        <p class="mono lab">Predicted CNS5 type</p>
        <h3>${esc(pred || "—")}</h3>
        <span class="chip ${refer ? "refer" : "answer"}">${refer ? "Refer to a clinician" : "Answer"}</span>
        <p class="why">${esc(r.decision?.reason || (refer ? "More than one type stays possible at the chosen error rate." : "Only one type stays possible at the chosen error rate."))}</p>
      </div>
      <div class="probs">${rows
        .map(([n, c, v]) => `<div class="pr ${c}"><span>${n}</span><span class="t"><i data-w="${((v || 0) * 100).toFixed(1)}%"></i></span><span class="v">${pct(v)}</span></div>`)
        .join("")}</div>
      <dl class="kv">
        <div><dt>IDH-mutant</dt><dd>${pct(r.idh?.p_mutant)}<small>image ${pct(r.idh?.image)} · radiomics ${pct(r.idh?.radiomics)}</small></dd></div>
        <div><dt>1p/19q codeleted</dt><dd>${pct(r.codel?.p_codeleted ?? null)}<small>${esc(r.codel?.note || "if IDH-mutant")}</small></dd></div>
        <div><dt>Grade 4</dt><dd>${pct(r.grade4?.p)}<small>descriptive only</small></dd></div>
        <div><dt>Tumour volume</dt><dd>${typeof r.tumour?.wt_ml === "number" ? r.tumour.wt_ml.toFixed(0) + " ml" : "—"}<small>${esc(r.tumour?.mask === "automatic" ? "automatic mask" : r.tumour?.mask ? "your mask" : "")}</small></dd></div>
      </dl>
      ${
        r.images?.mri && r.images?.cam
          ? `<div class="rcmp" data-rcmp><img src="${esc(r.images.mri)}" alt="Axial T1c slice through the tumour"/><img class="top" src="${esc(r.images.cam)}" alt="Heat map of the image network on the same slice"/><span class="hd"></span><input type="range" min="0" max="100" value="50" aria-label="Reveal the heat map"/></div>`
          : ""
      }
      ${
        ref?.cns5
          ? `<p class="ref">Reference (from the public data): <b>${esc(typeName(ref.cns5))}</b>${match === null ? "" : match ? " — the model agrees." : " — the model disagrees."}</p>`
          : ""
      }
      <p class="meta">${esc(r.model?.version || "GlioTRUST")} · ${esc(r.model?.fold || "")}${
        r.timing_s?.total ? ` · ${r.timing_s.total.toFixed(1)} s on the server` : ""
      }<br/>Research use only. Not a medical device. Not for diagnosis or treatment.</p>
      <div class="acts">
        <button class="btn small" type="button" data-again>Run another case</button>
        <button class="btn ghost small" type="button" data-save>Download result (JSON)</button>
      </div>`;
    requestAnimationFrame(() =>
      box.querySelectorAll<HTMLElement>("[data-w]").forEach((i) => (i.style.width = i.dataset.w!)),
    );
    const rc = box.querySelector<HTMLElement>("[data-rcmp]");
    rc?.querySelector("input")?.addEventListener("input", (e) => rc.style.setProperty("--x", `${(e.target as HTMLInputElement).value}%`));
    box.querySelector("[data-again]")!.addEventListener("click", () => step(1));
    box.querySelector("[data-save]")!.addEventListener("click", () => {
      const copy = { ...r, images: undefined };
      const url = URL.createObjectURL(new Blob([JSON.stringify(copy, null, 2)], { type: "application/json" }));
      const a = Object.assign(document.createElement("a"), { href: url, download: "gliotrust_result.json" });
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    box.hidden = false;
  };

  // ---------- wiring ----------
  document.querySelectorAll<HTMLElement>("[data-open-demo]").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelector("[data-sheet]")?.dispatchEvent(new Event("close-sheet"));
      if (!dlg.open) dlg.showModal();
      if (!exList.querySelector(".ex-card")) loadExamples();
    }),
  );
  $("[data-close]").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) dlg.close();
  });

  const srcBtns = $$<HTMLButtonElement>("[data-src]");
  srcBtns.forEach((b) =>
    b.addEventListener("click", () => {
      srcBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      $$("[data-srcpane]").forEach((p) => (p.hidden = p.getAttribute("data-srcpane") !== b.dataset.src));
    }),
  );

  const nextBtn = $<HTMLButtonElement>("[data-next]");
  const ready = () => (nextBtn.disabled = !(files.t1 && files.t1c && files.t2 && files.flair));
  $$<HTMLInputElement>("[data-file]").forEach((inp) => {
    const k = inp.dataset.file!;
    const drop = inp.closest<HTMLElement>("[data-drop]")!;
    const setFile = (f: File | null) => {
      files[k] = f;
      drop.classList.toggle("has", !!f);
      drop.querySelector("[data-fn]")!.textContent = f ? f.name : "Choose or drop a file";
      ready();
    };
    inp.addEventListener("change", () => setFile(inp.files?.[0] || null));
    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.classList.add("over");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("over");
      setFile(e.dataTransfer?.files?.[0] || null);
    });
  });
  nextBtn.addEventListener("click", () => step(2));
  $("[data-back]").addEventListener("click", () => step(1));
  const sexBtns = $$<HTMLButtonElement>("[data-sex]");
  sexBtns.forEach((b) =>
    b.addEventListener("click", () => {
      sexBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      sex = b.dataset.sex!;
    }),
  );
  const runBtn = $<HTMLButtonElement>("[data-run]");
  $<HTMLInputElement>("[data-consent]").addEventListener("change", (e) => (runBtn.disabled = !(e.target as HTMLInputElement).checked));
  runBtn.addEventListener("click", runUpload);
  $("[data-retry]").addEventListener("click", () => lastRun());
}
