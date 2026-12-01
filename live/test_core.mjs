// Checks core.js against PyTorch (values exported by demo/rl.py export_live) and checks, for every method, that
// the gradient of its original loss equals the decoupled forces.   node live/test_core.mjs
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
globalThis.window = globalThis;
new Function(readFileSync(join(here, "data.js"), "utf8"))();
new Function(readFileSync(join(here, "core.js"), "utf8"))();
const D = globalThis.LIVE, LC = globalThis.LiveCore;

const net = new LC.Net(D.net);
const X = new Float64Array(D.check.x.flat());
const V = net.forward(X, D.check.t);
let err = 0;
D.check.v.forEach((v, i) => { err = Math.max(err, Math.abs(v[0] - V[2 * i]), Math.abs(v[1] - V[2 * i + 1])); });
console.log(`network forward: max |JS - PyTorch| = ${err.toExponential(2)}`);
let ok = err < 1e-4;

const ode = LC.f32(D.ode), path = LC.f32(D.sde_path), K = D.K;
const pathOf = (i) => Array.from({ length: K + 1 }, (_, k) => [path[(i * (K + 1) + k) * 2], path[(i * (K + 1) + k) * 2 + 1]]);
const base = { beta: 1, clip: 0.2, lam: 0, kappa: 0.1, M: 2, eta: 1, lamR: 1 };
const cases = D.methods.map((m) => [m, m, base, D.labels[m]])
  .concat([["opsd_rawconst", "opsd", { ...base, kappa: 0.2, eta: 0.5, opsdRaw: 1, opsdConst: 1 }, "OPSD raw+const"]]);
for (const [key, method, params, label] of cases) {
  const n = 16;
  const ctx = {
    net, reward: LC.reward(D.rewards.on), method, t: D.check.t_m, K, ts: D.ts, sde: D.sde, params,
    xhat: Array.from({ length: n }, (_, i) => [ode[2 * i], ode[2 * i + 1]]),
    eps: D.check.eps_m, path: Array.from({ length: n }, (_, i) => pathOf(i)),
  };
  const Q = LC.buildBatch(ctx);
  let ePy = 0, eOrig = 0, scale = 0;
  Q.rows.forEach((q, i) => {
    const f = LC.forces(Q, q, q.xold);
    const py = D.check.forces[key][i];
    scale = Math.max(scale, LC.vec.norm(py));
    ePy = Math.max(ePy, LC.vec.norm(LC.vec.sub(f.F_dec, py)));
    // Away from the start as well: move z off the old prediction and compare original and decoupled forces.
    const z = LC.vec.add(q.xold, [0.07, -0.05]);
    const g = LC.forces(Q, q, z);
    eOrig = Math.max(eOrig, LC.vec.norm(LC.vec.sub(g.F_orig, g.F_dec)) / Math.max(LC.vec.norm(g.F_dec), 1e-9));
  });
  console.log(`${label.padEnd(14)} decoupled force vs PyTorch: ${(ePy / scale).toExponential(2)} (relative)   `
    + `original-loss gradient vs decoupled force: ${eOrig.toExponential(2)}`);
  ok = ok && ePy / scale < 1e-3 && eOrig < 1e-4;
}
console.log(ok ? "OK" : "FAILED");
process.exit(ok ? 0 : 1);
