# Contrastive Generation II

Blog post: **Contrastive Generation II: Decoupling Diffusion Reinforcement Learning as Signed Pull and Push**, the
sequel of [Contrastive Generation I](https://edapinenut.github.io/contrast_gen/).

- `diffusion_rl.md`: the post.
- `materials/`: its figures and animations (GIF, plus MP4 versions).
- `demo/`: the code. `diffusion_rl.ipynb` reruns every experiment of the post on CPU and rewrites `materials/`; `rl.py`
  holds the functions it calls (base model, reward, the five RL trainers on one decoupled loss, metrics, figures).
- `live/`: the interactive page. `index.html` and `app.js` are the interface, `core.js` the five original losses and
  their decoupled forms in JavaScript, `data.js` the base network, rollouts and recorded runs (written by
  `export_live` in `demo/rl.py`). `node live/test_core.mjs` checks `core.js` against PyTorch.
- `index.html`, `site/`: the web page, built from the post with `python site/build.py` (needs `pypandoc_binary`).
  `python site/serve.py` serves it at http://localhost:8000 and rebuilds and reloads it whenever the post, `site/` or
  `materials/` change.

```bash
pip install -r demo/requirements.txt
cd demo && jupyter nbconvert --to notebook --execute --inplace diffusion_rl.ipynb
node ../live/test_core.mjs
```
