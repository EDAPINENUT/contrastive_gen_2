// The computations behind live/index.html: the base network, the reward, the advantage, and the five RL methods
// written twice, as their original loss and as the decoupled form of the post. No DOM access here, so that
// test_core.mjs can check this file against PyTorch in node.
(function (root) {
  "use strict";
  const LC = {};

  // ------------------------------------------------------------------ decoding
  function bytes(b64) {
    const s = atob(b64), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }
  LC.f32 = (b64) => new Float32Array(bytes(b64));
  LC.i16 = (b64) => new Int16Array(bytes(b64));

  // ------------------------------------------------------------------ the base network v(x, t)
  // A 4x256 SiLU MLP on [x, t, sin(w t), cos(w t)]; the weights are PyTorch's (out x in, row-major).
  class Net {
    constructor(spec) {
      this.freqs = spec.freqs;
      this.layers = spec.layers.map((l) => ({ nIn: l.n_in, nOut: l.n_out, W: LC.f32(l.W), b: LC.f32(l.b) }));
      this.width = Math.max(...this.layers.map((l) => l.nOut));
    }
    // X: Float64Array of 2n coordinates, t: a number or an array of n levels. Returns 2n velocities.
    forward(X, t) {
      const n = X.length / 2, nf = this.freqs.length, d0 = 2 + 1 + 2 * nf;
      const out = new Float64Array(2 * n);
      let a = new Float32Array(this.width), b = new Float32Array(this.width);
      const h0 = new Float32Array(d0);
      for (let i = 0; i < n; i++) {
        const ti = typeof t === "number" ? t : t[i];
        h0[0] = X[2 * i]; h0[1] = X[2 * i + 1]; h0[2] = ti;
        for (let k = 0; k < nf; k++) {
          h0[3 + k] = Math.sin(ti * this.freqs[k]);
          h0[3 + nf + k] = Math.cos(ti * this.freqs[k]);
        }
        let h = h0;
        for (let l = 0; l < this.layers.length; l++) {
          const { nIn, nOut, W, b: bias } = this.layers[l];
          const last = l === this.layers.length - 1;
          const o = l % 2 === 0 ? a : b;
          for (let r = 0; r < nOut; r++) {
            let s = bias[r];
            const row = r * nIn;
            for (let c = 0; c < nIn; c++) s += W[row + c] * h[c];
            o[r] = last ? s : s / (1 + Math.exp(-s));
          }
          h = o;
        }
        out[2 * i] = h[0];
        out[2 * i + 1] = h[1];
      }
      return out;
    }
  }
  LC.Net = Net;

  // ------------------------------------------------------------------ the reward: two Gaussian bumps
  LC.reward = function (spec) {
    if (spec.radius) {
      // Discrete: 1 inside the disk, 0 outside; the gradient vanishes wherever it is defined.
      const c = spec.mu[0], r2 = spec.radius * spec.radius;
      return {
        value: (x, y) => ((x - c[0]) ** 2 + (y - c[1]) ** 2 < r2 ? 1 : 0),
        grad: () => [0, 0],
        mu: spec.mu, discrete: true,
      };
    }
    const mu = spec.mu, a = spec.a, s2 = spec.sigma * spec.sigma;
    return {
      value(x, y) {
        let r = 0;
        for (let k = 0; k < mu.length; k++) {
          const dx = x - mu[k][0], dy = y - mu[k][1];
          r += a[k] * Math.exp(-(dx * dx + dy * dy) / (2 * s2));
        }
        return r;
      },
      grad(x, y) {
        let gx = 0, gy = 0;
        for (let k = 0; k < mu.length; k++) {
          const dx = x - mu[k][0], dy = y - mu[k][1];
          const e = a[k] * Math.exp(-(dx * dx + dy * dy) / (2 * s2));
          gx -= (e * dx) / s2;
          gy -= (e * dy) / s2;
        }
        return [gx, gy];
      },
      mu,
    };
  };

  // ------------------------------------------------------------------ randomness
  LC.rng = function (seed) {
    let s = seed >>> 0;
    const u = () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()) };
  };

  // ------------------------------------------------------------------ group-normalized advantage
  // Per-group mean, batch standard deviation, clipped at +-5; r_hat = 1/2 + clip(A)/2.
  LC.advantage = function (R, groupSize) {
    const n = R.length;
    let m = 0;
    for (const r of R) m += r;
    m /= n;
    let v = 0;
    for (const r of R) v += (r - m) * (r - m);
    const std = Math.sqrt(v / (n - 1));
    const A = new Float64Array(n), rhat = new Float64Array(n);
    for (let g = 0; g < n; g += groupSize) {
      let gm = 0;
      for (let i = g; i < g + groupSize; i++) gm += R[i];
      gm /= groupSize;
      for (let i = g; i < g + groupSize; i++) {
        A[i] = Math.max(-5, Math.min(5, (R[i] - gm) / (std + 1e-4)));
        rhat[i] = 0.5 + 0.5 * Math.max(-1, Math.min(1, A[i]));
      }
    }
    return { A, rhat };
  };

  // ------------------------------------------------------------------ small vector helpers
  const sub = (p, q) => [p[0] - q[0], p[1] - q[1]];
  const add = (p, q) => [p[0] + q[0], p[1] + q[1]];
  const mul = (s, p) => [s * p[0], s * p[1]];
  const sq = (p) => p[0] * p[0] + p[1] * p[1];
  const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  LC.vec = { sub, add, mul, sq, norm: (p) => Math.sqrt(sq(p)) };

  // ------------------------------------------------------------------ the batch of one outer iteration
  // ctx: { net, reward, method, t, K, ts, sde, xhat [[x,y]], eps [[x,y]], path [rollout][k] -> [x,y], params }
  // Returns Q: per-rollout constants of the query, shared by the original and the decoupled loss.
  LC.buildBatch = function (ctx) {
    const m = LC.METHODS[ctx.method];
    const n = ctx.xhat.length, P = ctx.params;
    const Q = { n, method: ctx.method, params: P, t: ctx.t, rows: new Array(n) };
    if (m.replay) {
      // FlowGRPO: the stored transition (x_t -> x_r) whose start level is nearest t.
      const k = clip(Math.round((1 - ctx.t) * ctx.K), 0, ctx.K - 1);
      const [alpha, b, s] = ctx.sde[k];
      Q.k = k; Q.tk = ctx.ts[k]; Q.alpha = alpha; Q.b = b; Q.s = s;
      const X = new Float64Array(2 * n);
      for (let i = 0; i < n; i++) { X[2 * i] = ctx.path[i][k][0]; X[2 * i + 1] = ctx.path[i][k][1]; }
      const V = ctx.net.forward(X, Q.tk);
      const R = ctx.path.map((p) => ctx.reward.value(p[ctx.K][0], p[ctx.K][1]));
      const { A, rhat } = LC.advantage(R, 16);
      for (let i = 0; i < n; i++) {
        const xt = ctx.path[i][k], xr = ctx.path[i][k + 1], vold = [V[2 * i], V[2 * i + 1]];
        const muOld = sub(mul(alpha, xt), mul(b, vold));
        Q.rows[i] = { xhat: ctx.path[i][ctx.K], xt, xr, vold, xold: muOld, R: R[i], A: A[i], rhat: rhat[i] };
      }
    } else {
      const t = ctx.t, X = new Float64Array(2 * n);
      const xt = ctx.xhat.map((x, i) => add(mul(1 - t, x), mul(t, ctx.eps[i])));
      for (let i = 0; i < n; i++) { X[2 * i] = xt[i][0]; X[2 * i + 1] = xt[i][1]; }
      const V = ctx.net.forward(X, t);
      const R = ctx.xhat.map((x) => ctx.reward.value(x[0], x[1]));
      const { A, rhat } = LC.advantage(R, 16);
      for (let i = 0; i < n; i++) {
        const vold = [V[2 * i], V[2 * i + 1]];
        Q.rows[i] = {
          xhat: ctx.xhat[i], xt: xt[i], vold, vcond: sub(ctx.eps[i], ctx.xhat[i]),
          xold: sub(xt[i], mul(t, vold)), R: R[i], A: A[i], rhat: rhat[i],
        };
      }
    }
    Q.reward = ctx.reward;
    if (m.prepare) for (let i = 0; i < n; i++) m.prepare(Q, Q.rows[i]);
    return Q;
  };

  // The velocity of the policy implied by the free point z, and the velocity penalty lam |v - v_ref|^2. At the
  // start of an iteration the reference and the old policy are the same base network, so v_ref = v_old.
  function velocity(Q, q, z) {
    return LC.METHODS[Q.method].replay
      ? mul(1 / Q.b, sub(mul(Q.alpha, q.xt), z))
      : mul(1 / Q.t, sub(q.xt, z));
  }
  function penaltyLoss(Q, q, z) {
    return Q.params.lam > 0 ? Q.params.lam * sq(sub(velocity(Q, q, z), q.vold)) : 0;
  }
  function penaltyWeight(Q) {
    return Q.params.lam / (LC.METHODS[Q.method].replay ? Q.b * Q.b : Q.t * Q.t);
  }

  // ------------------------------------------------------------------ the five methods
  // Each method gives
  //   loss(Q, q, z, fr)  the ORIGINAL loss of the method as a function of the moved point z (fr: detached constants)
  //   frozen(Q, q, z)    the detached constants of the loss at z (DiffusionOPSD's normalizers), or null
  //   decomp(Q, q, z)    the anchors and weights of the decoupled gradient, and its forces
  //   fixed(Q, q, z)     the fixed point of the decoupled gradient, when it has one in closed form
  // and LaTeX for both forms.
  const M = {};

  M.grpo = {
    label: "FlowGRPO", replay: true,
    orig: String.raw`\mathcal L=-\min\big\{A\rho,\ A\,\mathrm{clip}(\rho,1\pm\varepsilon)\big\},\quad \rho=\exp\frac{\|x_r-\tilde x_{\rm old}\|^2-\|x_r-\tilde x_\theta\|^2}{2\sigma_k^2},\quad \tilde x_\theta=\alpha_t x_t-b_t v_\theta`,
    dec: String.raw`\tilde x_{\rm rwd}=x_r,\ \ \tilde x_{\rm base}=\mathrm{sg}(\tilde x_\theta),\ \ W_{\rm rwd}=\rho,\ \ \omega=\frac{\chi A}{2\sigma_k^2},\ \ W_{\rm reg}=0`,
    note: "The moved point x̃_θ is the mean of a stored SDE transition at level r (the μ_θ of FlowGRPO); the rewarded point is the action x_r the sampler took, so the displacement is the sampling noise. The gate closes when the ratio leaves the clip range.",
    rho(Q, q, z) {
      return Math.exp((sq(sub(q.xr, q.xold)) - sq(sub(q.xr, z))) / (2 * Q.s * Q.s));
    },
    // The branch of the min that is active at z; at the kink the derivative is taken on this branch, which is
    // the convention of the detached gate chi.
    frozen(Q, q, z) {
      const rho = this.rho(Q, q, z), e = Q.params.clip;
      return { clipped: q.A * rho > q.A * clip(rho, 1 - e, 1 + e), z0: z.slice() };
    },
    loss(Q, q, z, fr) {
      const rho = this.rho(Q, q, z), e = Q.params.clip;
      const surrogate = !fr ? -Math.min(q.A * rho, q.A * clip(rho, 1 - e, 1 + e))
        : fr.clipped ? -q.A * clip(this.rho(Q, q, fr.z0), 1 - e, 1 + e) : -q.A * rho;
      return surrogate + penaltyLoss(Q, q, z);
    },
    decomp(Q, q, z) {
      const rho = this.rho(Q, q, z), e = Q.params.clip;
      const chi = (q.A > 0 && rho <= 1 + e) || (q.A < 0 && rho >= 1 - e) ? 1 : 0;
      const omega = (chi * q.A) / (2 * Q.s * Q.s);
      return { x_reg: null, x_base: z, x_rwd: [q.xr], W_reg: 0, W_rwd: rho, omega: [omega], extra: { rho, chi } };
    },
    fixed: () => null,
  };

  M.awm = {
    label: "AWM",
    orig: String.raw`\mathcal L=A\,\|v_\theta(\tilde x_t,t)-v_{\rm cond}\|^2,\qquad v_{\rm cond}=\epsilon-\hat x`,
    dec: String.raw`\tilde x_{\rm rwd}=\hat x,\ \ \tilde x_{\rm base}=\mathrm{sg}(\tilde x_\theta),\ \ W_{\rm reg}=0,\ \ W_{\rm rwd}=\frac{1}{t^2},\ \ \omega=A`,
    note: "A regression onto the rollout for A > 0 and away from it for A < 0, measured from the moving prediction. Without a velocity penalty the repelled rollouts have no fixed point.",
    loss(Q, q, z) {
      return q.A * sq(sub(velocity(Q, q, z), q.vcond)) + penaltyLoss(Q, q, z);
    },
    decomp(Q, q, z) {
      return { x_reg: null, x_base: z, x_rwd: [q.xhat], W_reg: 0, W_rwd: 1 / (Q.t * Q.t), omega: [q.A], extra: {} };
    },
    fixed(Q, q) {
      const lam = Q.params.lam;
      if (lam > 0 && lam + q.A > 0) return mul(1 / (lam + q.A), add(mul(lam, q.xold), mul(q.A, q.xhat)));
      if (lam === 0 && q.A > 0) return q.xhat;
      return null;
    },
  };

  M.nft = {
    label: "DiffusionNFT",
    orig: String.raw`\mathcal L=\hat r\,\|v^+-v_{\rm cond}\|^2+(1-\hat r)\,\|v^--v_{\rm cond}\|^2,\quad v^\pm=(1\mp\beta)\,v_{\rm old}\pm\beta\,v_\theta`,
    dec: String.raw`\tilde x_{\rm reg}=\tilde x_{\rm base}=\tilde x_{\rm old},\ \ \tilde x_{\rm rwd}=\hat x,\ \ W_{\rm reg}=W_{\rm rwd}=\frac{\beta^2}{t^2},\ \ \omega=\frac{\mathrm{clip}(A,-1,1)}{\beta}`,
    note: "A fixed displacement from the old prediction toward or away from the rollout, balanced by the self-regression toward the old prediction.",
    loss(Q, q, z) {
      const v = velocity(Q, q, z), be = Q.params.beta;
      const vp = add(mul(1 - be, q.vold), mul(be, v)), vn = sub(mul(1 + be, q.vold), mul(be, v));
      return q.rhat * sq(sub(vp, q.vcond)) + (1 - q.rhat) * sq(sub(vn, q.vcond)) + penaltyLoss(Q, q, z);
    },
    decomp(Q, q) {
      const be = Q.params.beta, W = (be * be) / (Q.t * Q.t);
      return { x_reg: q.xold, x_base: q.xold, x_rwd: [q.xhat], W_reg: W, W_rwd: W, omega: [clip(q.A, -1, 1) / be],
               extra: {} };
    },
    fixed(Q, q, z) {
      const d = this.decomp(Q, q, z), g = mul(d.omega[0], sub(q.xhat, q.xold));
      return add(q.xold, mul(d.W_rwd / (d.W_reg + penaltyWeight(Q)), g));
    },
  };

  M.opsd = {
    label: "DiffusionOPSD",
    orig: String.raw`\begin{gathered}\mathcal L=a_+\|\tilde x^+-\tilde x_+\|^2+a_-\|\tilde x^--\tilde x_-\|^2,\\ \tilde x^\pm=\tilde x_{\rm old}\pm\beta(\tilde x_\theta-\tilde x_{\rm old}),\quad a_+=\frac{\hat r}{\gamma_+},\ \ a_-=\frac{1-\hat r}{\gamma_-}\end{gathered}`,
    dec: String.raw`\begin{gathered}\tilde x_{\rm reg}=\tilde x_{\rm base}=\tilde x_{\rm old},\ \ \tilde x_{\rm rwd}\in\{\tilde x_+,\tilde x_-\},\ \ W_{\rm reg}=W_{\rm rwd}=\beta^2(a_++a_-),\\ \omega_1=\frac{a_+}{\beta(a_++a_-)}\ge0,\quad \omega_2=-\frac{a_-}{\beta(a_++a_-)}\le0\end{gathered}`,
    note: "Both constructed points come from reward-gradient steps from the old prediction; the ascent point attracts, the descent point repels, so the update always goes uphill and the advantage only splits the weight between the branches. As published, normalized steps and adaptive normalizers give every rollout a force of the same length; with raw steps and a fixed normalizer the force is proportional to grad R, as in ReFL.",
    // As published the steps are normalized (opsdRaw = 0) and the normalizers are adaptive (opsdConst = 0): the
    // force then has the same length for every rollout. With both switched, it is proportional to grad R, as in ReFL.
    prepare(Q, q) {
      const P = Q.params, radius = P.kappa, h = (P.eta * radius) / P.M;
      q.targets = [1, -1].map((dir) => {
        let x = q.xold.slice();
        for (let s = 0; s < P.M; s++) {
          const g = Q.reward.grad(x[0], x[1]), gn = P.opsdRaw ? 1 : Math.sqrt(sq(g)) + 1e-12;
          x = add(x, mul((dir * h) / gn, g));
          const disp = sub(x, q.xold), dn = Math.sqrt(sq(disp)) + 1e-12;
          x = add(q.xold, mul(Math.min(1, radius / dn), disp));
        }
        return x;
      });
    },
    frozen(Q, q, z) {
      const P = Q.params, be = P.beta, dev = sub(z, q.xold);
      const mabs = (p) => (Math.abs(p[0]) + Math.abs(p[1])) / 2;
      const gamma = (r) => (P.opsdConst ? P.eta * P.kappa : Math.max(mabs(r), 1e-5));
      const gp = gamma(sub(add(q.xold, mul(be, dev)), q.targets[0]));
      const gn = gamma(sub(sub(q.xold, mul(be, dev)), q.targets[1]));
      return { ap: q.rhat / gp, an: (1 - q.rhat) / gn };
    },
    loss(Q, q, z, fr) {
      const be = Q.params.beta, dev = sub(z, q.xold);
      return fr.ap * sq(sub(add(q.xold, mul(be, dev)), q.targets[0]))
        + fr.an * sq(sub(sub(q.xold, mul(be, dev)), q.targets[1])) + penaltyLoss(Q, q, z);
    },
    decomp(Q, q, z) {
      const be = Q.params.beta, { ap, an } = this.frozen(Q, q, z), W = be * be * (ap + an), s = be * (ap + an);
      return { x_reg: q.xold, x_base: q.xold, x_rwd: q.targets, W_reg: W, W_rwd: W, omega: [ap / s, -an / s],
               extra: { ap, an } };
    },
    fixed(Q, q, z) {
      const d = this.decomp(Q, q, z);
      const g = add(mul(d.omega[0], sub(q.targets[0], q.xold)), mul(d.omega[1], sub(q.targets[1], q.xold)));
      return add(q.xold, mul(d.W_rwd / (d.W_reg + penaltyWeight(Q)), g));
    },
  };

  M.refl = {
    label: "ReFL",
    orig: String.raw`\mathcal L=-\lambda_R\,R(\tilde x_\theta),\qquad \tilde x_\theta=\tilde x_t-t\,v_\theta(\tilde x_t,t)`,
    dec: String.raw`\tilde x_{\rm base}=\mathrm{sg}(\tilde x_\theta),\ \ \tilde x_{\rm rwd}=\mathrm{sg}(\tilde x_\theta)+\nabla R(\mathrm{sg}(\tilde x_\theta)),\ \ W_{\rm reg}=0,\ \ W_{\rm rwd}=1,\ \ \omega=\frac{\lambda_R}{2}`,
    note: "The rewarded point is one reward-gradient step from the prediction itself, with the length of the gradient. There is no fixed point except a peak of the reward.",
    loss(Q, q, z) {
      return -Q.params.lamR * Q.reward.value(z[0], z[1]) + penaltyLoss(Q, q, z);
    },
    decomp(Q, q, z) {
      return { x_reg: null, x_base: z, x_rwd: [add(z, Q.reward.grad(z[0], z[1]))], W_reg: 0, W_rwd: 1,
               omega: [Q.params.lamR / 2], extra: {} };
    },
    fixed: () => null,
  };

  for (const [k, m] of Object.entries(M)) { m.key = k; if (!m.frozen) m.frozen = () => null; }
  LC.METHODS = M;

  // ------------------------------------------------------------------ forces
  // The decoupled forces at z: gradient descent moves z along F_reg + F_rwd + F_pen, and the original loss has
  // gradient -2 (F_reg + F_rwd + F_pen) with respect to z. Both are returned, the second by central differences.
  LC.forces = function (Q, q, z) {
    const m = LC.METHODS[Q.method], d = m.decomp(Q, q, z);
    const F_reg = d.x_reg ? mul(-d.W_reg, sub(z, d.x_reg)) : [0, 0];
    let F_rwd = [0, 0];
    d.x_rwd.forEach((x, k) => { F_rwd = add(F_rwd, mul(d.W_rwd * d.omega[k], sub(x, d.x_base))); });
    const F_pen = Q.params.lam > 0 ? mul(-penaltyWeight(Q), sub(z, q.xold)) : [0, 0];
    const F_dec = add(add(F_reg, F_rwd), F_pen);
    const fr = m.frozen(Q, q, z), h = 1e-6 * Math.max(1, Math.abs(z[0]), Math.abs(z[1]));
    const L = (p) => m.loss(Q, q, p, fr);
    const gx = (L([z[0] + h, z[1]]) - L([z[0] - h, z[1]])) / (2 * h);
    const gy = (L([z[0], z[1] + h]) - L([z[0], z[1] - h])) / (2 * h);
    const F_orig = [-gx / 2, -gy / 2];
    return { d, F_reg, F_rwd, F_pen, F_dec, F_orig, loss: L(z) };
  };

  // ------------------------------------------------------------------ colour map and contours
  const YLGN = [[255, 255, 229], [247, 252, 185], [217, 240, 163], [173, 221, 142], [120, 198, 121],
                [65, 171, 93], [35, 132, 67], [0, 104, 55], [0, 69, 41]];
  LC.ylgn = function (v) {
    const x = clip(v, 0, 1) * (YLGN.length - 1), i = Math.min(Math.floor(x), YLGN.length - 2), f = x - i;
    return [0, 1, 2].map((c) => YLGN[i][c] + f * (YLGN[i + 1][c] - YLGN[i][c]));
  };

  // Marching squares on a grid of values F[j][i] (rows y, columns x). Returns segments [[x0, y0, x1, y1], ...].
  LC.contours = function (F, xs, ys, level) {
    const seg = [];
    const lerp = (a, b, fa, fb) => a + ((level - fa) / (fb - fa)) * (b - a);
    for (let j = 0; j < ys.length - 1; j++) {
      for (let i = 0; i < xs.length - 1; i++) {
        const f00 = F[j][i], f10 = F[j][i + 1], f01 = F[j + 1][i], f11 = F[j + 1][i + 1];
        const pts = [];
        if ((f00 > level) !== (f10 > level)) pts.push([lerp(xs[i], xs[i + 1], f00, f10), ys[j]]);
        if ((f10 > level) !== (f11 > level)) pts.push([xs[i + 1], lerp(ys[j], ys[j + 1], f10, f11)]);
        if ((f01 > level) !== (f11 > level)) pts.push([lerp(xs[i], xs[i + 1], f01, f11), ys[j + 1]]);
        if ((f00 > level) !== (f01 > level)) pts.push([xs[i], lerp(ys[j], ys[j + 1], f00, f01)]);
        if (pts.length === 2) seg.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
        else if (pts.length === 4) {
          seg.push([pts[0][0], pts[0][1], pts[1][0], pts[1][1]]);
          seg.push([pts[2][0], pts[2][1], pts[3][0], pts[3][1]]);
        }
      }
    }
    return seg;
  };

  root.LiveCore = LC;
})(typeof window !== "undefined" ? window : globalThis);
