// Shared interactions: scroll reveals, count-up numbers, magnetic buttons, tilt cards, the navigation bar,
// the mobile menu and the step-by-step "How it works" section. No dependencies.

const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const finePointer = matchMedia("(hover: hover) and (pointer: fine)").matches;

// ---------- reveal on scroll ----------
const reveal = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        e.target.classList.add("in");
        reveal.unobserve(e.target);
      }
    }
  },
  { rootMargin: "0px 0px -8% 0px", threshold: 0.08 },
);
document.querySelectorAll("[data-reveal]").forEach((el) => reveal.observe(el));

// ---------- count-up numbers ----------
const counter = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      counter.unobserve(e.target);
      const el = e.target as HTMLElement;
      const to = Number(el.dataset.count);
      if (reduce || !Number.isFinite(to)) continue;
      const t0 = performance.now();
      const dur = 1400 + Math.min(to, 2000) * 0.2;
      const tick = (t: number) => {
        const k = Math.min(1, (t - t0) / dur);
        const v = Math.round(to * (1 - Math.pow(1 - k, 4)));
        el.textContent = v.toLocaleString("en-US");
        if (k < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }
  },
  { threshold: 0.6 },
);
document.querySelectorAll("[data-count]").forEach((el) => counter.observe(el));

// ---------- magnetic buttons ----------
if (finePointer && !reduce) {
  document.querySelectorAll<HTMLElement>("[data-magnetic]").forEach((el) => {
    el.addEventListener("pointermove", (e) => {
      const r = el.getBoundingClientRect();
      const x = e.clientX - (r.left + r.width / 2);
      const y = e.clientY - (r.top + r.height / 2);
      el.style.transform = `translate(${x * 0.22}px, ${y * 0.32}px)`;
    });
    el.addEventListener("pointerleave", () => (el.style.transform = ""));
  });
}

// ---------- tilt cards ----------
if (finePointer && !reduce) {
  document.querySelectorAll<HTMLElement>("[data-tilt]").forEach((el) => {
    let raf = 0;
    el.addEventListener("pointermove", (e) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const r = el.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5;
        const py = (e.clientY - r.top) / r.height - 0.5;
        el.style.transition = "transform .15s ease-out";
        el.style.transform = `perspective(1100px) rotateX(${(-py * 6).toFixed(2)}deg) rotateY(${(px * 7).toFixed(2)}deg)`;
      });
    });
    el.addEventListener("pointerleave", () => {
      cancelAnimationFrame(raf);
      el.style.transition = "";
      el.style.transform = "";
    });
  });
}

// ---------- navigation bar ----------
const nav = document.querySelector<HTMLElement>("[data-nav]");
if (nav) {
  let last = scrollY;
  const onScroll = () => {
    const y = scrollY;
    nav.classList.toggle("scrolled", y > 20);
    const menuOpen = nav.querySelector("[data-menu]")?.getAttribute("aria-expanded") === "true";
    nav.classList.toggle("hide", !menuOpen && y > last && y > 400);
    last = y;
  };
  addEventListener("scroll", onScroll, { passive: true });
  requestAnimationFrame(onScroll);

  // highlight the section in view
  const links = Array.from(nav.querySelectorAll<HTMLAnchorElement>("[data-link]"));
  const byId = new Map(links.map((a) => [a.hash.slice(1), a]));
  const spy = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        links.forEach((a) => a.classList.remove("on"));
        byId.get(e.target.id)?.classList.add("on");
      }
    },
    { rootMargin: "-45% 0px -50% 0px" },
  );
  byId.forEach((_, id) => {
    const s = document.getElementById(id);
    if (s) spy.observe(s);
  });

  // mobile menu
  const btn = nav.querySelector<HTMLButtonElement>("[data-menu]");
  const sheet = nav.querySelector<HTMLElement>("[data-sheet]");
  if (btn && sheet) {
    const close = () => {
      btn.setAttribute("aria-expanded", "false");
      sheet.classList.remove("open");
      document.body.style.overflow = "";
      setTimeout(() => (sheet.hidden = true), 450);
    };
    btn.addEventListener("click", () => {
      if (btn.getAttribute("aria-expanded") === "true") return close();
      sheet.hidden = false;
      btn.setAttribute("aria-expanded", "true");
      document.body.style.overflow = "hidden";
      requestAnimationFrame(() => sheet.classList.add("open"));
    });
    sheet.querySelectorAll("[data-sheet-link]").forEach((a) => a.addEventListener("click", close));
    sheet.addEventListener("close-sheet", close);
    addEventListener("keydown", (e) => e.key === "Escape" && btn.getAttribute("aria-expanded") === "true" && close());
  }
}

// ---------- How it works: the step in the middle of the screen lights up its part of the diagram ----------
const how = document.querySelector<HTMLElement>("[data-how]");
if (how) {
  const steps = Array.from(how.querySelectorAll<HTMLElement>("[data-how-step]"));
  const n = how.querySelector<HTMLElement>("[data-how-n]");
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        const k = (e.target as HTMLElement).dataset.howStep!;
        how.dataset.step = k;
        steps.forEach((s) => s.classList.toggle("on", s === e.target));
        if (n) n.textContent = k.padStart(2, "0");
      }
    },
    { rootMargin: "-48% 0px -48% 0px" },
  );
  steps.forEach((s) => io.observe(s));
}
