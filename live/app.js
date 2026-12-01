// The interface of live/index.html: one outer iteration of each method in slow motion, and the training replay.
(function () {
  "use strict";
  const D = window.LIVE, LC = window.LiveCore, V = LC.vec;
  const $ = (id) => document.getElementById(id);
  const net = new LC.Net(D.net);
  const ODE = LC.f32(D.ode), PATH = LC.f32(D.sde_path), K = D.K;
  const pathOf = (i) => Array.from({ length: K + 1 }, (_, k) => [PATH[(i * (K + 1) + k) * 2], PATH[(i * (K + 1) + k) * 2 + 1]]);
  const C = { pos: "#1F77B4", neg: "#E8743B", reg: "#7F7F7F", rwd: "#F2B701", lines: "27,94,32", fixed: "#9467BD",
              data: "111,111,111" };
  const DPR = Math.min(window.devicePixelRatio || 1, 2);

  // ------------------------------------------------------------------ canvas, view and drawing helpers
  function setupCanvas(cv, w, h) {
    cv.style.width = w + "px"; cv.style.height = h + "px";
    cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
    return cv.getContext("2d");
  }
  class View {
    constructor(cv) { this.c = cv; this.fit(); }
    fit() {
      const [x0, x1] = D.xlim, [y0, y1] = D.ylim;
      this.s = Math.min(this.c.width / (x1 - x0), this.c.height / (y1 - y0));
      this.cx = (x0 + x1) / 2; this.cy = (y0 + y1) / 2;
    }
    sx(x) { return this.c.width / 2 + (x - this.cx) * this.s; }
    sy(y) { return this.c.height / 2 - (y - this.cy) * this.s; }
    wx(px) { return this.cx + (px - this.c.width / 2) / this.s; }
    wy(py) { return this.cy - (py - this.c.height / 2) / this.s; }
  }
  // The reward as a yellow-green gradient (alpha 0.8 on white, as in the figures) with contour lines every 0.1.
  function rewardLayer(view, spec, res) {
    const cv = view.c, w = Math.ceil(cv.width / res), h = Math.ceil(cv.height / res);
    const off = document.createElement("canvas");
    off.width = w; off.height = h;
    const g = off.getContext("2d"), img = g.createImageData(w, h), R = LC.reward(spec);
    const vmax = R.discrete ? 1.8 : 1.05;
    for (let j = 0; j < h; j++) {
      const y = view.wy((j + 0.5) * res);
      for (let i = 0; i < w; i++) {
        const c = LC.ylgn(R.value(view.wx((i + 0.5) * res), y) / vmax), p = 4 * (j * w + i);
        img.data[p] = 51 + 0.8 * c[0]; img.data[p + 1] = 51 + 0.8 * c[1]; img.data[p + 2] = 51 + 0.8 * c[2];
        img.data[p + 3] = 255;
      }
    }
    g.putImageData(img, 0, 0);
    const nx = 170, ny = Math.round((170 * cv.height) / cv.width);
    const xs = Array.from({ length: nx + 1 }, (_, i) => view.wx((i / nx) * cv.width));
    const ys = Array.from({ length: ny + 1 }, (_, j) => view.wy((j / ny) * cv.height));
    const F = ys.map((y) => xs.map((x) => R.value(x, y)));
    const segs = [];
    for (const level of R.discrete ? [0.5] : [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) segs.push(...LC.contours(F, xs, ys, level));
    return { img: off, segs, mu: spec.mu };
  }
  function drawReward(ctx, view, layer) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(layer.img, 0, 0, view.c.width, view.c.height);
    ctx.strokeStyle = `rgba(${C.lines},0.55)`; ctx.lineWidth = 0.9 * DPR;
    ctx.beginPath();
    for (const [x0, y0, x1, y1] of layer.segs) { ctx.moveTo(view.sx(x0), view.sy(y0)); ctx.lineTo(view.sx(x1), view.sy(y1)); }
    ctx.stroke();
    layer.mu.forEach((m, k) => star(ctx, view.sx(m[0]), view.sy(m[1]), (k === 0 ? 9 : 6.5) * DPR, "white", `rgb(${C.lines})`));
  }
  function star(ctx, x, y, r, fill, stroke) {
    ctx.beginPath();
    for (let k = 0; k < 10; k++) {
      const a = -Math.PI / 2 + (k * Math.PI) / 5, rr = k % 2 ? r * 0.45 : r;
      ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
    }
    ctx.closePath(); ctx.fillStyle = fill; ctx.fill();
    ctx.lineWidth = 1.1 * DPR; ctx.strokeStyle = stroke; ctx.stroke();
  }
  // Arrows longer than ARROW_MAX pixels are drawn at that length, with a bar across the shaft.
  const ARROW_MAX = 150 * DPR;
  function arrow(ctx, x0, y0, x1, y1, color, lw, dash) {
    let dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy);
    if (L < 1.5 * DPR) return;
    const capped = L > ARROW_MAX;
    if (capped) { dx *= ARROW_MAX / L; dy *= ARROW_MAX / L; x1 = x0 + dx; y1 = y0 + dy; L = ARROW_MAX; }
    if (capped) {
      const mx = x0 + 0.6 * dx, my = y0 + 0.6 * dy, px = (-dy / L) * 6 * DPR, py = (dx / L) * 6 * DPR;
      ctx.strokeStyle = color; ctx.lineWidth = 1.5 * DPR; ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(mx - px, my - py); ctx.lineTo(mx + px, my + py); ctx.stroke();
    }
    const hl = Math.min(9 * DPR, 0.45 * L), ux = dx / L, uy = dy / L;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw * DPR;
    ctx.setLineDash(dash ? [5 * DPR, 4 * DPR] : []);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - ux * hl * 0.8, y1 - uy * hl * 0.8); ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - ux * hl - uy * hl * 0.45, y1 - uy * hl + ux * hl * 0.45);
    ctx.lineTo(x1 - ux * hl + uy * hl * 0.45, y1 - uy * hl - ux * hl * 0.45);
    ctx.closePath(); ctx.fill();
  }
  function dotsXY(ctx, view, pts, color, r) {
    ctx.fillStyle = color;
    for (const p of pts) { ctx.fillRect(view.sx(p[0]) - r, view.sy(p[1]) - r, 2 * r, 2 * r); }
  }
  const fmt = (x) => (x === 0 ? "0" : Math.abs(x) >= 1e3 || Math.abs(x) < 1e-3 ? x.toExponential(2) : x.toFixed(3));
  const median = (a) => { const s = [...a].sort((p, q) => p - q); return s.length ? s[Math.floor(s.length / 2)] : 0; };

  // ------------------------------------------------------------------ state of the live tab
  const S = {
    method: "nft", reward: "on", view: "selected", t: 0.3, N: 256, seed: 1,
    params: { beta: 1, clip: 0.2, lam: 0, kappa: 0.1, M: 2, eta: 1, lamR: 1, opsdRaw: 0, opsdConst: 0 },
    sel: [], running: false, iter: 0, step: 0.004, sub: 2, arrow: 1, diverged: false,
  };
  // A state can be shared through the URL, e.g. ?method=awm&lam=1&t=0.5&view=field&steps=200.
  const URLP = new URLSearchParams(location.search);
  if (LC.METHODS[URLP.get("method")]) S.method = URLP.get("method");
  if (D.rewards[URLP.get("reward")]) S.reward = URLP.get("reward");
  if (["selected", "all", "field"].includes(URLP.get("view"))) S.view = URLP.get("view");
  for (const k of ["t", "arrow", "step"]) if (URLP.has(k)) S[k] = Number(URLP.get(k));
  // The shared parameters take each method's settings in the post when the method is selected.
  const METHOD_DEFAULTS = { nft: { beta: 1 }, opsd: { beta: 0.1, kappa: 0.2, eta: 0.5, opsdRaw: 1, opsdConst: 1 } };
  Object.assign(S.params, METHOD_DEFAULTS[S.method] || {});
  for (const k of Object.keys(S.params)) if (URLP.has(k)) S.params[k] = Number(URLP.get(k));
  if (["64", "128", "256", "512"].includes(URLP.get("n"))) S.N = Number(URLP.get("n"));
  const plane = $("plane");
  const pctx = setupCanvas(plane, Math.min(820, window.innerWidth - 60), Math.min(620, Math.round(0.77 * Math.min(820, window.innerWidth - 60))));
  const view = new View(plane);
  let layer = null;
  function refreshLayer() { layer = rewardLayer(view, D.rewards[S.reward], 2 * DPR); }

  function resample() {
    const r = LC.rng(S.seed), perm = Array.from({ length: D.n_roll }, (_, i) => i);
    for (let i = perm.length - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
    S.idx = perm.slice(0, S.N);
    S.xhat = S.idx.map((i) => [ODE[2 * i], ODE[2 * i + 1]]);
    S.eps = S.idx.map(() => [r.n(), r.n()]);
    S.paths = S.idx.map(pathOf);
    const R = LC.reward(D.rewards.on);
    const near = (m) => S.xhat.reduce((b, x, i) => (V.sq(V.sub(x, m)) < V.sq(V.sub(S.xhat[b], m)) ? i : b), 0);
    const low = S.xhat.reduce((b, x, i) => (R.value(x[0], x[1]) < R.value(S.xhat[b][0], S.xhat[b][1]) ? i : b), 0);
    S.sel = [...new Set([near(R.mu[0]), near(R.mu[1]), low])];
  }

  function rebuild() {
    S.Q = LC.buildBatch({
      net, reward: LC.reward(D.rewards[S.reward]), method: S.method, t: S.t, K, ts: D.ts, sde: D.sde,
      xhat: S.xhat, eps: S.eps, path: S.paths, params: S.params,
    });
    reset();
  }
  function reset() {
    const Q = S.Q;
    S.z = Q.rows.map((q) => q.xold.slice());
    S.hist = {};
    S.iter = 0; S.diverged = false;
    computeForces();
    S.lr = S.step / Math.max(median(S.F.map((f) => V.norm(f.F_orig))), 1e-12);
    S.fmed = Math.max(median(S.F.map((f) => V.norm(f.F_dec))), 1e-12);
    S.scale = 0.3 / S.fmed;
    S.sel.forEach((i) => { S.hist[i] = [S.z[i].slice()]; });
    render();
  }
  function computeForces() { S.F = S.Q.rows.map((q, i) => LC.forces(S.Q, q, S.z[i])); }
  // One step of gradient descent on each method's ORIGINAL loss, for every prediction.
  function step() {
    const Q = S.Q;
    for (let i = 0; i < Q.n; i++) {
      const f = LC.forces(Q, Q.rows[i], S.z[i]);
      S.z[i] = V.add(S.z[i], V.mul(2 * S.lr, f.F_orig));
      if (!(Math.abs(S.z[i][0]) < 1e4 && Math.abs(S.z[i][1]) < 1e4)) S.diverged = true;
    }
    S.iter++;
    S.sel.forEach((i) => { (S.hist[i] = S.hist[i] || []).push(S.z[i].slice()); if (S.hist[i].length > 4000) S.hist[i].shift(); });
  }

  // ------------------------------------------------------------------ drawing the plane
  function render() {
    const ctx = pctx, Q = S.Q, m = LC.METHODS[S.method];
    ctx.clearRect(0, 0, plane.width, plane.height);
    drawReward(ctx, view, layer);
    dotsXY(ctx, view, D.data, `rgba(${C.data},0.35)`, 1.0 * DPR);
    // Rollouts, coloured by the sign of their advantage.
    Q.rows.forEach((q) => {
      ctx.fillStyle = q.A > 0 ? "rgba(31,119,180,0.75)" : "rgba(232,116,59,0.75)";
      ctx.beginPath(); ctx.arc(view.sx(q.xhat[0]), view.sy(q.xhat[1]), 2.3 * DPR, 0, 2 * Math.PI); ctx.fill();
    });
    // The moved points of every rollout.
    dotsXY(ctx, view, S.z.filter((z) => Math.abs(z[0]) < 1e3), hexA(D.colors[S.method], 0.8), 1.5 * DPR);
    const sc = S.scale * S.arrow * view.s;
    if (S.view === "all") {
      S.F.forEach((f, i) => {
        const z = S.z[i], om = f.d.omega[0];
        arrow(ctx, view.sx(z[0]), view.sy(z[1]), view.sx(z[0]) + sc * 0.6 * f.F_dec[0], view.sy(z[1]) - sc * 0.6 * f.F_dec[1],
              om >= 0 ? C.pos : C.neg, 1.0);
      });
    } else if (S.view === "field") {
      drawField(ctx, sc);
    }
    if (S.view !== "field") S.sel.forEach((i, n) => drawSelected(ctx, i, n, sc, m));
    if (S.diverged) {
      ctx.fillStyle = "rgba(179,38,30,0.9)"; ctx.font = `${13 * DPR}px sans-serif`;
      ctx.fillText("diverged: some predictions have no fixed point", 12 * DPR, 22 * DPR);
    }
  }
  function hexA(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
  function drawSelected(ctx, i, n, sc, m) {
    const q = S.Q.rows[i], z = S.z[i], f = S.F[i], d = f.d;
    const X = (p) => view.sx(p[0]), Y = (p) => view.sy(p[1]);
    // query state and the path of the prediction
    ctx.strokeStyle = "rgba(90,90,90,0.6)"; ctx.lineWidth = 0.8 * DPR; ctx.setLineDash([2 * DPR, 3 * DPR]);
    ctx.beginPath(); ctx.moveTo(X(q.xt), Y(q.xt)); ctx.lineTo(X(q.xold), Y(q.xold)); ctx.stroke(); ctx.setLineDash([]);
    cross(ctx, X(q.xt), Y(q.xt), 5 * DPR, "#555");
    const h = S.hist[i] || [];
    if (h.length > 1) {
      ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.lineWidth = 1.3 * DPR; ctx.beginPath();
      h.forEach((p, k) => (k ? ctx.lineTo(X(p), Y(p)) : ctx.moveTo(X(p), Y(p)))); ctx.stroke();
    }
    // anchors
    ring(ctx, X(q.xold), Y(q.xold), 7 * DPR, C.reg);
    if (d.x_base && V.norm(V.sub(d.x_base, z)) > 1e-9) square(ctx, X(d.x_base), Y(d.x_base), 5.5 * DPR, "#111");
    d.x_rwd.forEach((x) => diamond(ctx, X(x), Y(x), 6 * DPR, C.rwd));
    const fp = m.fixed(S.Q, q, z);
    if (fp) plus(ctx, X(fp), Y(fp), 7 * DPR, C.fixed);
    // the rollout itself (FlowGRPO: the endpoint of the stored path)
    star(ctx, X(q.xhat), Y(q.xhat), 9 * DPR, "#111", "white");
    ctx.fillStyle = "#111"; ctx.font = `bold ${11 * DPR}px sans-serif`;
    ctx.fillText(String(n + 1), X(q.xhat) + 8 * DPR, Y(q.xhat) - 6 * DPR);
    // forces on the prediction
    const x0 = X(z), y0 = Y(z);
    // Blue when the reward force pulls toward the (first) rewarded point, orange when it pushes away from it.
    const toward = V.sub(d.x_rwd[0], d.x_base), attract = f.F_rwd[0] * toward[0] + f.F_rwd[1] * toward[1] >= 0;
    arrow(ctx, x0, y0, x0 + sc * f.F_rwd[0], y0 - sc * f.F_rwd[1], attract ? C.pos : C.neg, 2.4);
    arrow(ctx, x0, y0, x0 + sc * f.F_reg[0], y0 - sc * f.F_reg[1], C.reg, 2.2);
    arrow(ctx, x0, y0, x0 + sc * f.F_pen[0], y0 - sc * f.F_pen[1], C.reg, 2.0, true);
    arrow(ctx, x0, y0, x0 + sc * f.F_orig[0], y0 - sc * f.F_orig[1], "#000", 1.2, true);
    ctx.fillStyle = "#000"; ctx.beginPath(); ctx.arc(x0, y0, 4 * DPR, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = "white"; ctx.lineWidth = 1 * DPR; ctx.stroke();
  }
  function cross(ctx, x, y, r, c) {
    ctx.strokeStyle = c; ctx.lineWidth = 1.4 * DPR; ctx.beginPath();
    ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y - r); ctx.stroke();
  }
  function ring(ctx, x, y, r, c) { ctx.strokeStyle = c; ctx.lineWidth = 1.6 * DPR; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); }
  function square(ctx, x, y, r, c) { ctx.strokeStyle = c; ctx.lineWidth = 1.2 * DPR; ctx.strokeRect(x - r, y - r, 2 * r, 2 * r); }
  function diamond(ctx, x, y, r, c) {
    ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath();
    ctx.fillStyle = c; ctx.fill(); ctx.strokeStyle = "#111"; ctx.lineWidth = 0.9 * DPR; ctx.stroke();
  }
  function plus(ctx, x, y, r, c) {
    ctx.fillStyle = c; const w = r * 0.38;
    ctx.fillRect(x - r, y - w, 2 * r, 2 * w); ctx.fillRect(x - w, y - r, 2 * w, 2 * r);
    ctx.strokeStyle = "white"; ctx.lineWidth = 0.8 * DPR; ctx.strokeRect(x - r, y - w, 2 * r, 2 * w); ctx.strokeRect(x - w, y - r, 2 * w, 2 * r);
  }
  // The mean update over all rollouts, binned by the position of the moved point.
  function drawField(ctx, sc) {
    const nb = [22, 17], [x0, x1] = D.xlim, [y0, y1] = D.ylim;
    const cnt = new Float64Array(nb[0] * nb[1]), sx = new Float64Array(cnt.length), sy = new Float64Array(cnt.length);
    S.F.forEach((f, i) => {
      const z = S.z[i], ix = Math.floor(((z[0] - x0) / (x1 - x0)) * nb[0]), iy = Math.floor(((z[1] - y0) / (y1 - y0)) * nb[1]);
      if (ix < 0 || iy < 0 || ix >= nb[0] || iy >= nb[1]) return;
      const b = iy * nb[0] + ix; cnt[b]++; sx[b] += f.F_dec[0]; sy[b] += f.F_dec[1];
    });
    const means = [];
    for (let b = 0; b < cnt.length; b++) if (cnt[b] >= 2) means.push([b, sx[b] / cnt[b], sy[b] / cnt[b]]);
    const L = median(means.map((m) => Math.hypot(m[1], m[2]))) || 1;
    const k = (0.18 / L) * view.s * S.arrow;
    for (const [b, mx, my] of means) {
      const cx = x0 + ((b % nb[0]) + 0.5) * ((x1 - x0) / nb[0]), cy = y0 + (Math.floor(b / nb[0]) + 0.5) * ((y1 - y0) / nb[1]);
      arrow(ctx, view.sx(cx), view.sy(cy), view.sx(cx) + k * mx, view.sy(cy) - k * my, "#111", 1.4);
    }
  }

  // ------------------------------------------------------------------ text: formulas, table, check
  function typeset(el, tex, display) {
    el.innerHTML = display ? `\\[${tex}\\]` : `\\(${tex}\\)`;
    const mj = window.MathJax;
    if (mj && mj.startup && mj.startup.promise) mj.startup.promise.then(() => mj.typesetPromise([el])).catch(() => {});
  }
  function updateFormulas() {
    const m = LC.METHODS[S.method];
    $("m-title").textContent = m.label;
    typeset($("m-orig"), m.orig, true);
    typeset($("m-dec"), m.dec, true);
    $("m-note").textContent = m.note;
    $("m-pen-wrap").style.display = S.params.lam > 0 ? "" : "none";
    if (S.params.lam > 0) {
      typeset($("m-pen"), String.raw`+\,\lambda\|v_\theta-v_{\rm ref}\|^2=\frac{\lambda}{${m.replay ? "b_t^2" : "t^2"}}\,\|\tilde x_\theta-\tilde x_{\rm ref}\|^2\quad\text{(a self-regression toward the reference)}`, true);
    }
  }
  // Relative difference between the original-loss force and the decoupled force, with a floor at a thousandth of
  // the typical force, so that a vanishing force (a prediction at its fixed point, or a group in which every rollout
  // has the same reward) does not turn the rounding noise of the central differences into a large ratio.
  const relDiff = (f) => V.norm(V.sub(f.F_orig, f.F_dec)) / Math.max(V.norm(f.F_dec), 1e-3 * S.fmed);
  function updateTable() {
    const Q = S.Q, grpo = S.method === "grpo", opsd = S.method === "opsd";
    const head = ["#", "reward R", "advantage A", opsd ? "ω₁ / ω₂" : "ω", "W_reg", "W_rwd"].concat(grpo ? ["ρ / gate χ"] : [])
      .concat(["|F_reg|", "|F_rwd|", "|−½∇L − F|/|F|"]);
    const rows = S.sel.map((i, n) => {
      const q = Q.rows[i], f = S.F[i], d = f.d;
      const rel = relDiff(f);
      return [n + 1, fmt(q.R), fmt(q.A), d.omega.map(fmt).join(" / "), fmt(d.W_reg), fmt(d.W_rwd)]
        .concat(grpo ? [`${fmt(d.extra.rho)} / ${d.extra.chi}`] : [])
        .concat([fmt(V.norm(f.F_reg)), fmt(V.norm(f.F_rwd)), rel.toExponential(1)]);
    });
    $("tbl").innerHTML = `<tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>`
      + rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("");
    let worst = 0;
    S.F.forEach((f) => { if (Math.abs(f.loss) < 1e12) worst = Math.max(worst, relDiff(f)); });
    const lv = S.Q.rows.reduce((a, q, i) => a + S.F[i].loss, 0) / S.Q.n;
    $("check").innerHTML = `Over all ${S.Q.n} rollouts, the force from the original loss, −½∇L, and the decoupled force
      F = F<sub>reg</sub> + F<sub>rwd</sub>${S.params.lam > 0 ? " + F<sub>pen</sub>" : ""} differ by at most
      <b>${worst.toExponential(1)}</b> (relative; central differences). Mean original loss ${fmt(lv)}.`;
    $("status").textContent = `inner step ${S.iter}` + (S.method === "grpo" ? `, transition from level ${D.ts[S.Q.k].toFixed(3)} to ${D.ts[S.Q.k + 1].toFixed(3)}` : "");
    $("status").className = "status" + (S.diverged ? " bad" : "");
  }

  // ------------------------------------------------------------------ controls
  function seg(id, items, get, set) {
    const el = $(id);
    el.innerHTML = "";
    items.forEach(([key, label, color]) => {
      const b = document.createElement("button");
      b.innerHTML = (color ? `<span class="dot" style="background:${color}"></span>` : "") + label;
      b.className = get() === key ? "on" : "";
      b.onclick = () => { set(key); [...el.children].forEach((c) => (c.className = "")); b.className = "on"; };
      el.appendChild(b);
    });
  }
  function slider(id, key, obj, after, digits) {
    const el = $(id), out = $("out-" + id.slice(3));
    const show = () => { out.textContent = Number(el.value).toFixed(digits); };
    el.value = obj[key]; show();
    el.oninput = () => { obj[key] = Number(el.value); show(); after(); };
  }
  function paramVisibility() {
    const show = (cls, on) => document.querySelectorAll("." + cls).forEach((e) => (e.style.display = on ? "" : "none"));
    show("p-beta", S.method === "nft" || S.method === "opsd");
    show("p-clip", S.method === "grpo");
    show("p-opsd", S.method === "opsd");
    show("p-refl", S.method === "refl");
  }
  let pending = false;
  function schedule(fn) { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; fn(); updateTable(); }); }
  function full() { rebuild(); updateTable(); }

  function applyDefaults(m) {
    for (const [key, v] of Object.entries(METHOD_DEFAULTS[m] || {})) {
      S.params[key] = v;
      const el = $("in-" + key);
      if (!el) continue;
      if (el.type === "checkbox") el.checked = !!v;
      else { el.value = v; $("out-" + key).textContent = Number(v).toFixed(2); }
    }
  }
  seg("seg-method", D.methods.map((k) => [k, D.labels[k], D.colors[k]]), () => S.method,
      (k) => { S.method = k; applyDefaults(k); paramVisibility(); updateFormulas(); full(); });
  seg("seg-reward", [["on", "two moons"], ["hack", "off-manifold peak"], ["region", "discrete region"]], () => S.reward,
      (k) => { S.reward = k; refreshLayer(); full(); });
  seg("seg-view", [["selected", "selected rollouts"], ["all", "all forces"], ["field", "mean field"]], () => S.view,
      (k) => { S.view = k; render(); });
  slider("in-t", "t", S, () => schedule(rebuild), 2);
  slider("in-lam", "lam", S.params, () => { updateFormulas(); schedule(rebuild); }, 2);
  slider("in-beta", "beta", S.params, () => schedule(rebuild), 2);
  slider("in-clip", "clip", S.params, () => schedule(rebuild), 2);
  slider("in-kappa", "kappa", S.params, () => schedule(rebuild), 2);
  slider("in-M", "M", S.params, () => schedule(rebuild), 0);
  slider("in-lamR", "lamR", S.params, () => schedule(rebuild), 1);
  for (const [id, key] of [["in-opsdRaw", "opsdRaw"], ["in-opsdConst", "opsdConst"]]) {
    $(id).checked = !!S.params[key];
    $(id).onchange = (e) => { S.params[key] = e.target.checked ? 1 : 0; schedule(rebuild); };
  }
  slider("in-step", "step", S, () => schedule(reset), 4);
  slider("in-sub", "sub", S, () => {}, 0);
  slider("in-arrow", "arrow", S, () => render(), 1);
  $("in-n").onchange = (e) => { S.N = Number(e.target.value); resample(); full(); };
  $("btn-resample").onclick = () => { S.seed++; resample(); full(); };
  $("btn-reset").onclick = () => { reset(); updateTable(); };
  $("btn-step").onclick = () => { step(); computeForces(); render(); updateTable(); };
  $("btn-play").onclick = () => {
    S.running = !S.running;
    $("btn-play").textContent = S.running ? "❚❚ pause" : "▶ run the inner loop";
    if (S.running) loop();
  };
  let frame = 0;
  function loop() {
    if (!S.running) return;
    for (let k = 0; k < S.sub && !S.diverged; k++) step();
    computeForces(); render();
    if (++frame % 4 === 0 || S.diverged) updateTable();
    if (S.diverged) { S.running = false; $("btn-play").textContent = "▶ run the inner loop"; updateTable(); return; }
    requestAnimationFrame(loop);
  }

  // Mouse: select, drag a rollout, pan, zoom.
  let drag = null;
  const evPos = (e) => { const r = plane.getBoundingClientRect(); return [(e.clientX - r.left) * DPR, (e.clientY - r.top) * DPR]; };
  function nearestRollout(px, py) {
    let best = -1, bd = (10 * DPR) ** 2;
    S.Q.rows.forEach((q, i) => {
      const d = (view.sx(q.xhat[0]) - px) ** 2 + (view.sy(q.xhat[1]) - py) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    return best;
  }
  plane.addEventListener("mousedown", (e) => {
    const [px, py] = evPos(e), i = nearestRollout(px, py);
    drag = { px, py, i, moved: false, cx: view.cx, cy: view.cy, canMove: i >= 0 && S.sel.includes(i) && !LC.METHODS[S.method].replay };
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    const [px, py] = evPos(e);
    if (Math.hypot(px - drag.px, py - drag.py) > 3 * DPR) drag.moved = true;
    if (!drag.moved) return;
    if (drag.canMove) {
      S.xhat[drag.i] = [view.wx(px), view.wy(py)];
      schedule(rebuild);
    } else if (drag.i < 0) {
      view.cx = drag.cx - (px - drag.px) / view.s; view.cy = drag.cy + (py - drag.py) / view.s;
      schedule(() => { refreshLayer(); render(); });
    }
  });
  window.addEventListener("mouseup", () => {
    if (drag && !drag.moved && drag.i >= 0) {
      const k = S.sel.indexOf(drag.i);
      if (k >= 0) S.sel.splice(k, 1); else { S.sel.push(drag.i); if (S.sel.length > 4) S.sel.shift(); S.hist[drag.i] = [S.z[drag.i].slice()]; }
      render(); updateTable();
    }
    drag = null;
  });
  plane.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [px, py] = evPos(e), wx = view.wx(px), wy = view.wy(py), f = Math.exp(-e.deltaY * 0.0015);
    view.s *= f; view.cx = wx - (px - plane.width / 2) / view.s; view.cy = wy + (py - plane.height / 2) / view.s;
    schedule(() => { refreshLayer(); render(); });
  }, { passive: false });
  plane.addEventListener("dblclick", () => { view.fit(); refreshLayer(); render(); });

  // Legend.
  const sw = (svg) => `<svg width="16" height="14" viewBox="0 0 16 14">${svg}</svg>`;
  $("legend").innerHTML = [
    [sw('<polygon points="8,1 10,6 15,6 11,9 12.5,14 8,11 3.5,14 5,9 1,6 6,6" fill="#111"/>'), "rollout x̂"],
    [sw('<path d="M4 3 L12 11 M4 11 L12 3" stroke="#555" stroke-width="1.6"/>'), "query state x̃ₜ (FlowGRPO: x_t)"],
    [sw('<circle cx="8" cy="7" r="5" fill="none" stroke="#7F7F7F" stroke-width="1.6"/>'), "old prediction x̃_old"],
    [sw('<circle cx="8" cy="7" r="4" fill="#000"/>'), "moved point x̃_θ and its path"],
    [sw('<rect x="3.5" y="2.5" width="9" height="9" fill="none" stroke="#111"/>'), "base anchor x̃_base"],
    [sw('<polygon points="8,1 14,7 8,13 2,7" fill="#F2B701" stroke="#111"/>'), "rewarded point x̃_rwd"],
    [sw('<path d="M8 2 V12 M3 7 H13" stroke="#9467BD" stroke-width="3.2"/>'), "fixed point"],
    [sw('<path d="M1 7 H13" stroke="#1F77B4" stroke-width="2.4"/>'), "reward force, ω > 0"],
    [sw('<path d="M1 7 H13" stroke="#E8743B" stroke-width="2.4"/>'), "reward force, ω < 0"],
    [sw('<path d="M1 7 H13" stroke="#7F7F7F" stroke-width="2.2"/>'), "self-regression force (dashed: penalty)"],
    [sw('<path d="M1 7 H13" stroke="#000" stroke-width="1.4" stroke-dasharray="4 3"/>'), "−½∇(original loss)"],
  ].map(([s, l]) => `<span>${s}${l}</span>`).join("");

  // ------------------------------------------------------------------ training replay
  const RP = { group: "main", frame: 0, playing: false, speed: 6, metric: "reward", panels: [] };
  const groups = Object.keys(D.replay);
  $("rp-group").innerHTML = groups.map((g) => `<option value="${g}">${D.replay[g].label}</option>`).join("");
  // The replay can be opened on a group and a frame, e.g. ?replay=region&frame=15.
  if (D.replay[URLP.get("replay")]) { RP.group = URLP.get("replay"); $("rp-group").value = RP.group; }
  if (URLP.has("frame")) RP.frame = Number(URLP.get("frame"));
  const decoded = {};
  function clouds(g) {
    if (!decoded[g]) {
      const a = LC.i16(D.replay[g].clouds), F = D.replay[g].steps.length, n = D.replay[g].n;
      decoded[g] = (m, f) => { const o = ((m * F + f) * n) * 2; return Array.from({ length: n }, (_, i) => [a[o + 2 * i] / 1e4, a[o + 2 * i + 1] / 1e4]); };
    }
    return decoded[g];
  }
  function buildReplay() {
    const grid = $("rp-grid");
    grid.innerHTML = "";
    RP.panels = D.methods.map((m) => {
      const wrap = document.createElement("div"); wrap.className = "panel";
      const cap = document.createElement("div"); cap.className = "cap"; wrap.appendChild(cap);
      const cv = document.createElement("canvas"); wrap.appendChild(cv); grid.appendChild(wrap);
      const ctx = setupCanvas(cv, 330, 250); cv.style.border = "1px solid #e3e3e3";
      const v = new View(cv);
      return { m, cap, cv, ctx, v, layer: null };
    });
    const wrap = document.createElement("div"); wrap.className = "panel";
    const cap = document.createElement("div"); cap.className = "cap"; cap.innerHTML = "<b>curves</b> (mean over three seeds)";
    const cv = document.createElement("canvas"); wrap.appendChild(cap); wrap.appendChild(cv); grid.appendChild(wrap);
    RP.curve = { cv, ctx: setupCanvas(cv, 330, 250) };
    cv.style.border = "1px solid #e3e3e3";
    setGroup(RP.group);
  }
  function setGroup(g) {
    RP.group = g;
    const spec = D.rewards[D.replay[g].reward];
    RP.panels.forEach((p) => { p.layer = rewardLayer(p.v, spec, DPR); });
    $("rp-frame").max = D.replay[g].steps.length - 1;
    drawReplay();
  }
  function drawReplay() {
    const G = D.replay[RP.group], f = RP.frame, get = clouds(RP.group);
    $("rp-frame").value = f;
    $("rp-iter").textContent = `iteration ${G.steps[f]}`;
    RP.panels.forEach((p, mi) => {
      const { ctx, v } = p;
      ctx.clearRect(0, 0, p.cv.width, p.cv.height);
      drawReward(ctx, v, p.layer);
      dotsXY(ctx, v, D.data, `rgba(${C.data},0.3)`, 0.8 * DPR);
      dotsXY(ctx, v, get(mi, f), hexA(D.colors[p.m], 0.75), 1.3 * DPR);
      const M = G.metrics[p.m];
      p.cap.innerHTML = `<b style="color:${D.colors[p.m]}">${(G.labels || D.labels)[p.m]}</b> &nbsp; reward ${M.reward[f].toFixed(2)},
        high moon ${M.p_high[f].toFixed(2)}, off-manifold ${M.off[f].toFixed(2)}`;
    });
    drawCurves();
  }
  function drawCurves() {
    const { cv, ctx } = RP.curve, G = D.replay[RP.group], key = RP.metric, log = key === "kl_ref";
    const W = cv.width, H = cv.height, pad = { l: 46 * DPR, r: 10 * DPR, t: 10 * DPR, b: 30 * DPR };
    ctx.clearRect(0, 0, W, H); ctx.fillStyle = "white"; ctx.fillRect(0, 0, W, H);
    const tr = (y) => (log ? Math.log10(Math.max(y, 0.01)) : y);
    let lo = Infinity, hi = -Infinity;
    D.methods.forEach((m) => G.metrics[m][key].forEach((y) => { lo = Math.min(lo, tr(y)); hi = Math.max(hi, tr(y)); }));
    if (!log) { lo = Math.min(lo, 0); hi = Math.max(hi, key === "reward" || key === "p_high" || key === "off" ? 1 : hi); }
    const sx = (i) => pad.l + (i / (G.steps.length - 1)) * (W - pad.l - pad.r);
    const sy = (y) => H - pad.b - ((tr(y) - lo) / (hi - lo || 1)) * (H - pad.t - pad.b);
    ctx.strokeStyle = "#ccc"; ctx.lineWidth = 1; ctx.font = `${10 * DPR}px sans-serif`; ctx.fillStyle = "#666";
    for (let k = 0; k <= 4; k++) {
      const yv = lo + (k / 4) * (hi - lo), py = H - pad.b - (k / 4) * (H - pad.t - pad.b);
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
      ctx.fillText(log ? (10 ** yv).toPrecision(2) : yv.toFixed(2), 4 * DPR, py + 3 * DPR);
    }
    ctx.fillText("outer iteration", W / 2 - 30 * DPR, H - 8 * DPR);
    D.methods.forEach((m) => {
      ctx.strokeStyle = D.colors[m]; ctx.lineWidth = 1.8 * DPR; ctx.beginPath();
      G.metrics[m][key].forEach((y, i) => (i ? ctx.lineTo(sx(i), sy(y)) : ctx.moveTo(sx(i), sy(y)))); ctx.stroke();
    });
    ctx.strokeStyle = "#333"; ctx.lineWidth = 1 * DPR;
    ctx.beginPath(); ctx.moveTo(sx(RP.frame), pad.t); ctx.lineTo(sx(RP.frame), H - pad.b); ctx.stroke();
  }
  $("rp-group").onchange = (e) => setGroup(e.target.value);
  $("rp-metric").onchange = (e) => { RP.metric = e.target.value; drawCurves(); };
  $("rp-frame").oninput = (e) => { RP.frame = Number(e.target.value); drawReplay(); };
  $("rp-speed").oninput = (e) => { RP.speed = Number(e.target.value); };
  let last = 0;
  function rpLoop(ts) {
    if (!RP.playing) return;
    if (ts - last > 1000 / RP.speed) {
      last = ts;
      RP.frame = (RP.frame + 1) % D.replay[RP.group].steps.length;
      drawReplay();
    }
    requestAnimationFrame(rpLoop);
  }
  $("rp-play").onclick = () => {
    RP.playing = !RP.playing;
    $("rp-play").textContent = RP.playing ? "❚❚ pause" : "▶ play";
    if (RP.playing) requestAnimationFrame(rpLoop);
  };

  // Tabs.
  let replayBuilt = false;
  function tab(name) {
    ["forces", "replay"].forEach((t) => {
      $("tab-" + t).className = t === name ? "on" : "";
      $("tab-btn-" + t).className = t === name ? "on" : "";
    });
    if (name === "replay" && !replayBuilt) { buildReplay(); replayBuilt = true; }
    if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  }
  $("tab-btn-forces").onclick = () => tab("forces");
  $("tab-btn-replay").onclick = () => tab("replay");

  // Start.
  $("in-n").value = String(S.N);
  refreshLayer();
  resample();
  paramVisibility();
  rebuild();
  for (let k = Number(URLP.get("steps") || 0); k > 0 && !S.diverged; k--) step();
  computeForces();
  render();
  updateTable();
  updateFormulas();
  window.addEventListener("load", () => updateFormulas());
  if (location.hash === "#replay" || URLP.has("replay")) tab("replay");
  window.__live = { S, step, render, updateTable };
})();
