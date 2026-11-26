// Demo drawer: shows the frozen model's results for public example patients. The results were computed once with
// the exact model (TabPFN on GPU) and are read straight from the Hugging Face model repository, so nothing runs on a
// server and no scan is uploaded. Visitors run their own scans with the same app on their computer.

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
  model?: { version?: string; fold?: string };
  reference?: { idh?: string; codel?: string; cns5?: string } | null;
};
type Example = {
  id: string;
  title?: string;
  cohort?: string;
  age?: number;
  sex?: string;
  reference?: { idh?: string; codel?: string | null; cns5?: string };
  files?: Record<string, string>;
  result: string;
};

const dlg = document.querySelector<HTMLDialogElement>("[data-drawer]");

if (dlg) {
  const BASE = dlg.dataset.examples!; // ".../resolve/main/examples/"
  const $ = <T extends Element = HTMLElement>(s: string) => dlg.querySelector<T>(s)!;
  const $$ = <T extends Element = HTMLElement>(s: string) => Array.from(dlg.querySelectorAll<T>(s));
  const status = $("[data-status]");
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
  const getJSON = async (url: string) => {
    const r = await fetch(url, { mode: "cors" });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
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
    setStatus("waking", "Loading");
    try {
      const list: Example[] = await getJSON(`${BASE}examples.json`);
      exList.innerHTML = "";
      list.forEach((ex) => {
        const li = document.createElement("li");
        const b = document.createElement("button");
        b.type = "button";
        b.className = `ex-card ${typeClass(ex.reference?.cns5)}`;
        b.innerHTML = `<span class="dot"></span><span><b></b><small></small></span><span class="go">Open →</span>`;
        b.querySelector("b")!.textContent = typeName(ex.reference?.cns5) || ex.id;
        const who = [ex.sex === "F" ? "female" : ex.sex === "M" ? "male" : "", ex.age ? `${Math.round(ex.age)} y` : ""].filter(Boolean).join(", ");
        b.querySelector("small")!.textContent = [ex.id, ex.cohort, who].filter(Boolean).join(" · ");
        b.addEventListener("click", () => runExample(ex));
        li.append(b);
        exList.append(li);
      });
      if (!list.length) exList.innerHTML = `<li class="note-li">No examples available.</li>`;
      setStatus("ready", "Exact model");
    } catch {
      setStatus("error", "Offline");
      exList.innerHTML = `<li class="note-li">The examples could not be loaded from Hugging Face. Please check your connection and open the demo again.</li>`;
    }
  };

  // ---------- running ----------
  const busy = (on: boolean) => {
    $("[data-busy]").hidden = !on;
    $("[data-result]").hidden = on || !lastResult;
    $("[data-err]").hidden = true;
  };
  const fail = (msg: string) => {
    busy(false);
    $("[data-result]").hidden = true;
    $("[data-err]").hidden = false;
    $("[data-err-t]").textContent = msg;
  };
  const runExample = (ex: Example) => {
    lastRun = () => runExample(ex);
    step(2);
    lastResult = null;
    busy(true);
    getJSON(BASE + ex.result)
      .then((r: Result) => show(r, ex))
      .catch((e) => fail(`The result could not be loaded: ${e?.message || e}`));
  };

  // ---------- result card ----------
  const pct = (v?: number | null) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");
  const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const show = (r: Result, ex: Example) => {
    if (!r || r.ok === false) return fail(r?.error || "No result for this patient.");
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
    const ref = ex.reference || r.reference || null;
    const match = ref?.cns5 ? typeName(ref.cns5) === pred : null;
    const scanDir = BASE + ex.result.replace(/result\.json$/, "");
    const scans = Object.entries(ex.files || {})
      .map(([k, f]) => `<a href="${esc(scanDir + f)}" download>${esc(k)}</a>`)
      .join("");
    box.innerHTML = `
      <div class="verdict ${typeClass(r.cns5?.pred)}">
        <p class="mono lab">Predicted CNS5 type</p>
        <h3>${esc(pred || "—")}</h3>
        <span class="chip ${refer ? "refer" : "answer"}">${refer ? "Refer to a clinician" : "Answer"}</span>
        <p class="why">${esc(r.decision?.reason || (refer ? "No type is certain enough at the chosen error rate." : "Only one type stays possible at the chosen error rate."))}</p>
      </div>
      <div class="probs">${rows
        .map(([n, c, v]) => `<div class="pr ${c}"><span>${n}</span><span class="t"><i data-w="${((v || 0) * 100).toFixed(1)}%"></i></span><span class="v">${pct(v)}</span></div>`)
        .join("")}</div>
      <dl class="kv">
        <div><dt>IDH-mutant</dt><dd>${pct(r.idh?.p_mutant)}<small>image ${pct(r.idh?.image)} · radiomics ${pct(r.idh?.radiomics)}</small></dd></div>
        <div><dt>1p/19q codeleted</dt><dd>${pct(r.codel?.p_codeleted ?? null)}<small>if the tumour is IDH-mutant</small></dd></div>
        <div><dt>Grade 4</dt><dd>${pct(r.grade4?.p)}<small>descriptive only</small></dd></div>
        <div><dt>Tumour volume</dt><dd>${typeof r.tumour?.wt_ml === "number" ? r.tumour.wt_ml.toFixed(0) + " ml" : "—"}<small>${esc(r.tumour?.mask === "automatic" ? "automatic mask" : "expert mask")}</small></dd></div>
      </dl>
      ${
        r.images?.mri && r.images?.cam
          ? `<div class="rcmp" data-rcmp><img src="${esc(r.images.mri)}" alt="Axial T1c slice through the tumour"/><img class="top" src="${esc(r.images.cam)}" alt="Heat map of the image network on the same slice"/><span class="hd"></span><span class="rt l mono">Heat map</span><span class="rt r mono">MRI</span><input type="range" min="0" max="100" value="50" aria-label="Reveal the heat map"/></div>`
          : ""
      }
      ${
        ref?.cns5
          ? `<p class="ref">Reference (from the public data): <b>${esc(typeName(ref.cns5))}</b>${match === null ? "" : match ? " — the model agrees." : " — the model disagrees."}</p>`
          : ""
      }
      ${scans ? `<p class="scans"><span class="mono">Scans of this patient</span>${scans}</p>` : ""}
      <p class="meta">GlioTRUST ${esc(r.model?.version || "")} · ${esc(r.model?.fold || "")}<br/>Computed once with the exact model (TabPFN on GPU) and stored with the weights.<br/>Research use only. Not a medical device. Not for diagnosis or treatment.</p>
      <div class="acts">
        <button class="btn small" type="button" data-again>Another patient</button>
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
      const a = Object.assign(document.createElement("a"), { href: url, download: `gliotrust_${ex.id}.json` });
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

  const copyBtn = $<HTMLButtonElement>("[data-copy-cmd]");
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("[data-cmd]").textContent!.trim());
      copyBtn.textContent = "Copied";
    } catch {
      copyBtn.textContent = "Select and copy";
    }
    setTimeout(() => (copyBtn.textContent = "Copy"), 1800);
  });
  $("[data-retry]").addEventListener("click", () => lastRun());
}
