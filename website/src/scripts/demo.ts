// Demo drawer. Three ways to see the model:
//  1. stored results of public example patients, computed once with the exact model (TabPFN on GPU) and read straight
//     from the Hugging Face model repository: instant, and they still work when the live app sleeps or is busy;
//  2. a live run on the deployed app (a Hugging Face Space on a free shared GPU), for an example or for uploaded scans;
//  3. the same app on the visitor's own computer (instructions only).
// The Gradio client is loaded only for a live run, so the page itself stays light.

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
  model?: { version?: string; fold?: string; device?: string };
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
type Say = (text: string) => void;

const dlg = document.querySelector<HTMLDialogElement>("[data-drawer]");

if (dlg) {
  const BASE = dlg.dataset.examples!; // ".../resolve/main/examples/"
  const SPACE = dlg.dataset.space!;
  const SPACE_URL = dlg.dataset.spaceUrl!;
  const SPACE_HOST = dlg.dataset.spaceHost!;
  const $ = <T extends Element = HTMLElement>(s: string) => dlg.querySelector<T>(s)!;
  const $$ = <T extends Element = HTMLElement>(s: string) => Array.from(dlg.querySelectorAll<T>(s));
  const status = $("[data-status]");
  const files: Record<string, File | null> = { t1: null, t1c: null, t2: null, flair: null, mask: null };
  let sex = "F";
  let lastRun: () => void = () => {};
  let lastResult: Result | null = null;
  let run = 0; // a result that arrives after the visitor moved on is dropped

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

  // ---------- live app ----------
  let client: any = null;
  let gradio: any = null;
  let connecting: Promise<any> | null = null;
  let tell: Say = () => {};
  let woke = false;
  const WAKING = "Waking the free server (1 to 2 minutes)";

  // A visit wakes a sleeping Space, so it is already starting when a live run is asked for.
  const wake = () => {
    if (woke) return;
    woke = true;
    fetch(SPACE_HOST, { mode: "no-cors" }).catch(() => {});
  };
  const connect = () => {
    if (client) return Promise.resolve(client);
    tell("Connecting to the live app");
    if (connecting) return connecting;
    setStatus("waking", "Connecting");
    const slow = setTimeout(() => tell(WAKING), 8000);
    connecting = import("@gradio/client")
      .then((mod) => {
        gradio = mod;
        return mod.Client.connect(SPACE, {
          events: ["data", "status"], // "status" carries the progress, the queue position and the reason of a failure
          status_callback: (s: any) => {
            if (/sleep|start|build/i.test(`${s?.status} ${s?.detail}`)) tell(WAKING);
          },
        });
      })
      .then((c) => {
        client = c;
        setStatus("ready", "Live");
        return c;
      })
      .catch((e) => {
        connecting = null;
        setStatus("error", "Live app offline");
        throw e;
      })
      .finally(() => clearTimeout(slow));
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
  const live = async (endpoint: string, payload: (g: any) => Record<string, unknown>, say: Say, running = "Running on the GPU (about 40 seconds)"): Promise<Result> => {
    tell = say;
    const c = await connect();
    say(running);
    for await (const m of c.submit(endpoint, payload(gradio)) as AsyncIterable<any>) {
      if (m.type === "status") {
        if (m.stage === "error") throw new Error(m.message || "server error");
        const desc = m.progress_data?.[0]?.desc;
        if (desc) say(desc);
        else if (m.position > 0) say(`In the queue: position ${m.position + 1}`);
      }
      if (m.type === "data") {
        const r: Result = unwrap(m.data);
        if (!r || r.ok === false) throw new Error(r?.error || "the model returned no result");
        return r;
      }
    }
    throw new Error("the server closed the connection");
  };
  const friendly = (e: unknown) => {
    const m = String((e as any)?.message || e || "")
      .replace(/<[^>]+>/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (/quota/i.test(m)) return "The free GPU time for today is used up on this network. Signing in on Hugging Face gives more time.";
    if (/gpu/i.test(m)) return "No free GPU is available right now. Please try again in a minute.";
    return `The live app could not run${m ? `: ${m}` : "."}`;
  };
  let timer = 0;
  const clock = (el: Element | null) => {
    clearInterval(timer);
    if (!el) return;
    const t0 = performance.now();
    el.textContent = "0 s";
    timer = window.setInterval(() => (el.textContent = `${Math.round((performance.now() - t0) / 1000)} s`), 500);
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
      setStatus("ready", client ? "Live" : "Exact model");
    } catch {
      setStatus("error", "Offline");
      exList.innerHTML = `<li class="note-li">The examples could not be loaded from Hugging Face. Please check your connection and open the demo again.</li>`;
    }
  };

  // ---------- running ----------
  const busy = (on: boolean, text = "") => {
    $("[data-busy]").hidden = !on;
    $("[data-wait]").hidden = !text;
    $("[data-result]").hidden = on || !lastResult;
    $("[data-err]").hidden = true;
    $("[data-busy-t]").textContent = text;
    clock(on && text ? $("[data-busy-s]") : null);
  };
  const fail = (msg: string) => {
    busy(false);
    $("[data-result]").hidden = true;
    $("[data-err]").hidden = false;
    $("[data-err-t]").textContent = msg;
  };
  const runExample = (ex: Example) => {
    const id = ++run;
    lastRun = () => runExample(ex);
    step(2);
    lastResult = null;
    busy(true);
    getJSON(BASE + ex.result)
      .then((r: Result) => id === run && show(r, ex))
      .catch((e) => id === run && fail(`The result could not be loaded: ${e?.message || e}`));
  };
  // The stored result stays on screen while the same patient runs on the live app, and it stays if the run fails.
  const runExampleLive = (ex: Example, stored: Result, box: HTMLElement) => {
    const id = ++run;
    const btn = box.querySelector<HTMLButtonElement>("[data-live]")!;
    const note = box.querySelector<HTMLElement>("[data-live-note]")!;
    btn.disabled = true;
    note.hidden = false;
    note.innerHTML = `<span data-t></span> · <span class="mono" data-s></span>`;
    clock(note.querySelector("[data-s]"));
    live("/run_example_live", () => ({ example_id: ex.id }), (t) => id === run && (note.querySelector("[data-t]")!.textContent = t))
      .then((r) => id === run && show(r, ex, stored))
      .catch((e) => {
        if (id !== run) return;
        clock(null);
        btn.disabled = false;
        note.textContent = `${friendly(e)} The stored result is unchanged. `;
        note.append(Object.assign(document.createElement("a"), { href: SPACE_URL, target: "_blank", rel: "noopener", textContent: "Open the app on Hugging Face ↗" }));
      });
  };
  const runUpload = () => {
    const id = ++run;
    lastRun = runUpload;
    step(2);
    lastResult = null;
    busy(true, "Connecting to the live app");
    const age = Number($<HTMLInputElement>("[data-age]").value);
    live(
      "/predict",
      (g) => ({
        t1: g.handle_file(files.t1),
        t1c: g.handle_file(files.t1c),
        t2: g.handle_file(files.t2),
        flair: g.handle_file(files.flair),
        mask: files.mask ? g.handle_file(files.mask) : null,
        age,
        sex,
      }),
      (t) => id === run && ($("[data-busy-t]").textContent = t),
      "Uploading the scans and running the model (about a minute)",
    )
      .then((r) => id === run && show(r, null, null))
      .catch((e) => id === run && fail(friendly(e)));
  };

  // ---------- result card ----------
  const pct = (v?: number | null) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "n/a");
  const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  // `stored` is undefined for a stored result, the stored result for a live run of an example, null for an upload.
  const show = (r: Result, ex: Example | null, stored?: Result | null) => {
    if (!r || r.ok === false) return fail(r?.error || "No result for this patient.");
    const isLive = stored !== undefined;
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
    const scanDir = ex ? BASE + ex.result.replace(/result\.json$/, "") : "";
    const scans = Object.entries(ex?.files || {})
      .map(([k, f]) => `<a href="${esc(scanDir + f)}" download>${esc(k)}</a>`)
      .join("");
    const secs = typeof r.timing_s?.total === "number" ? `${r.timing_s.total.toFixed(1)} s` : "";
    const where = r.model?.device === "cuda" ? "on a free shared GPU" : "on the server";
    const liveBox = !ex
      ? ""
      : isLive
        ? `<div class="livebox done">
            <p><b>Live run finished${secs ? ` in ${secs}` : ""}</b> ${where}. The stored result of the exact model for this patient: ${esc(typeName(stored?.cns5?.pred))}, IDH-mutant ${pct(stored?.idh?.p_mutant)}. The live app uses a fast copy of the tabular model, so the numbers can differ slightly.</p>
            <button class="btn ghost small" type="button" data-stored>Show the stored result</button>
          </div>`
        : `<div class="livebox">
            <p><b>This result was stored.</b> Run the same patient now on the deployed model: about 40 seconds on a free GPU.</p>
            <button class="btn small" type="button" data-live>Run it live <span class="arr">→</span></button>
            <p class="live-note" data-live-note hidden aria-live="polite"></p>
          </div>`;
    box.innerHTML = `
      <div class="verdict ${typeClass(r.cns5?.pred)}">
        <p class="mono lab">Predicted CNS5 type${isLive ? " · live run" : ""}</p>
        <h3>${esc(pred || "n/a")}</h3>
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
        <div><dt>Tumour volume</dt><dd>${typeof r.tumour?.wt_ml === "number" ? r.tumour.wt_ml.toFixed(0) + " ml" : "n/a"}<small>${esc(r.tumour?.mask === "automatic" ? "automatic mask" : ex ? "expert mask" : "your mask")}</small></dd></div>
      </dl>
      ${
        r.images?.mri && r.images?.cam
          ? `<div class="rcmp" data-rcmp><img src="${esc(r.images.mri)}" alt="Axial T1c slice through the tumour"/><img class="top" src="${esc(r.images.cam)}" alt="Heat map of the image network on the same slice"/><span class="hd"></span><span class="rt l mono">Heat map</span><span class="rt r mono">MRI</span><input type="range" min="0" max="100" value="50" aria-label="Reveal the heat map"/></div>`
          : ""
      }
      ${
        ref?.cns5
          ? `<p class="ref">Reference (from the public data): <b>${esc(typeName(ref.cns5))}</b>${match === null ? "" : match ? ". The model agrees." : ". The model disagrees."}</p>`
          : ""
      }
      ${liveBox}
      ${scans ? `<p class="scans"><span class="mono">Scans of this patient</span>${scans}</p>` : ""}
      <p class="meta">GlioTRUST ${esc(r.model?.version || "")} · ${esc(r.model?.fold || "")}<br/>${
        isLive
          ? `Computed just now by the deployed app${secs ? ` in ${secs}` : ""} ${where}.${ex ? "" : " Your files were processed in memory and deleted."}`
          : "Computed once with the exact model (TabPFN on GPU) and stored with the weights."
      }<br/>Research use only. Not a medical device. Not for diagnosis or treatment.</p>
      <div class="acts">
        <button class="btn small" type="button" data-again>Another patient</button>
        <button class="btn ghost small" type="button" data-save>Download result (JSON)</button>
      </div>`;
    requestAnimationFrame(() =>
      box.querySelectorAll<HTMLElement>("[data-w]").forEach((i) => (i.style.width = i.dataset.w!)),
    );
    const rc = box.querySelector<HTMLElement>("[data-rcmp]");
    rc?.querySelector("input")?.addEventListener("input", (e) => rc.style.setProperty("--x", `${(e.target as HTMLInputElement).value}%`));
    box.querySelector("[data-live]")?.addEventListener("click", () => runExampleLive(ex!, r, box));
    box.querySelector("[data-stored]")?.addEventListener("click", () => show(stored!, ex));
    box.querySelector("[data-again]")!.addEventListener("click", () => {
      run++;
      clock(null);
      step(1);
    });
    box.querySelector("[data-save]")!.addEventListener("click", () => {
      const copy = { ...r, images: undefined };
      const url = URL.createObjectURL(new Blob([JSON.stringify(copy, null, 2)], { type: "application/json" }));
      const a = Object.assign(document.createElement("a"), { href: url, download: `gliotrust_${ex?.id || "result"}${isLive ? "_live" : ""}.json` });
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    box.hidden = false;
    $(".dr-body").scrollTo({ top: 0 });
  };

  // ---------- wiring ----------
  document.querySelectorAll<HTMLElement>("[data-open-demo]").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelector("[data-sheet]")?.dispatchEvent(new Event("close-sheet"));
      if (!dlg.open) dlg.showModal();
      if (!exList.querySelector(".ex-card")) loadExamples();
      wake();
    }),
  );
  $("[data-close]").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) dlg.close();
  });
  const section = document.querySelector("#demo");
  if (section && "IntersectionObserver" in window)
    new IntersectionObserver(
      (entries, o) => {
        if (!entries.some((e) => e.isIntersecting)) return;
        wake();
        o.disconnect();
      },
      { rootMargin: "600px" },
    ).observe(section);

  const srcBtns = $$<HTMLButtonElement>("[data-src]");
  srcBtns.forEach((b) =>
    b.addEventListener("click", () => {
      srcBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      $$("[data-srcpane]").forEach((p) => (p.hidden = p.getAttribute("data-srcpane") !== b.dataset.src));
    }),
  );

  const runBtn = $<HTMLButtonElement>("[data-run]");
  const consent = $<HTMLInputElement>("[data-consent]");
  const ready = () => (runBtn.disabled = !(files.t1 && files.t1c && files.t2 && files.flair && consent.checked));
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
  const sexBtns = $$<HTMLButtonElement>("[data-sex]");
  sexBtns.forEach((b) =>
    b.addEventListener("click", () => {
      sexBtns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      sex = b.dataset.sex!;
    }),
  );
  consent.addEventListener("change", ready);
  runBtn.addEventListener("click", runUpload);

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
