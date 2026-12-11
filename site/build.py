"""Build the web page index.html from diffusion_rl.md (needs pypandoc_binary).

    python site/build.py

The page reuses the layout of edapinenut.github.io: its header, cover and name card, its section headings with
icons, and its footer. Every `##` section of the post becomes one such section.
"""
import re
import tempfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/EDAPINENUT/contrastive_gen_2"
SITE = "https://edapinenut.github.io/contrastive_gen_2"
DATE = "Nov. 2026"
HEADLINE = "Contrastive Generation II"
DESCRIPTION = ("FlowGRPO, AWM, DiffusionNFT, DiffusionOPSD and ReFL in x-space: a self-regression plus a reward "
               "augmentation whose direction is set by a signed scalar or by the reward gradient.")
ICONS = [("recap", "fa-undo"), ("signed", "fa-exchange"), ("five", "fa-cubes"), ("design", "fa-sliders"),
         ("toy", "fa-flask"), ("conclusion", "fa-flag-checkered"), ("appendix", "fa-paperclip"),
         ("code", "fa-code"), ("citation", "fa-quote-right")]


def github_link(path):
    kind = "tree" if path.endswith("/") else "blob"
    return f"{REPO}/{kind}/main/{path.rstrip('/')}"


def icon(title):
    t = title.lower()
    return next((ic for key, ic in ICONS if key in t), "fa-bookmark")


def section(sid, title, content, ic):
    return (f'<div id="{sid}" class="section">\n  <h1 class="section-heading">\n'
            f'    <i class="fa {ic}" aria-hidden="true"></i>\n    {title}\n  </h1>\n'
            f'  <div class="section-content">\n{content.strip()}\n  </div>\n</div>\n')


def highlighting_css():
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write("$highlighting-css$")
    return pypandoc.convert_text("```python\nx = 1\n```", "html5", format="markdown",
                                 extra_args=["--standalone", f"--template={f.name}", "--syntax-highlighting=pygments",
                                             "--metadata", "title=x"])


def video(m):
    """A figure whose file is an mp4 plays muted and looped, with the png of the same name as its poster."""
    stem = m.group(1)
    poster = f' poster="{stem}.png"' if (ROOT / f"{stem}.png").exists() else ""
    return (f'<video src="{stem}.mp4"{poster} autoplay muted loop playsinline controls preload="metadata">'
            f'<a href="{stem}.mp4">Download the video</a></video>')


def number(src):
    """Number the figures and tables in order of appearance. A figure is labelled by its file name without the
    extension (`@fig:abl_omega`), or with it after an underscore when two files share a name (`@fig:forces_gif`); a
    table by the `{#tbl:name}` that starts its caption (`@tbl:name`). An unknown label stops the build."""
    labels = {"fig": {}, "tbl": {}}

    def figure(m):
        path = Path(m.group(2))
        key = path.stem if path.stem not in labels["fig"] else f"{path.stem}_{path.suffix[1:]}"
        labels["fig"][key] = n = len(labels["fig"]) + 1
        return f"![**Figure {n}.** {m.group(1)}]({m.group(2)})"

    def table(m):
        if m.group(1) in labels["tbl"]:
            raise ValueError(f"duplicate table label tbl:{m.group(1)}")
        labels["tbl"][m.group(1)] = n = len(labels["tbl"]) + 1
        return f"**Table {n}.** "

    src = re.sub(r"^!\[(.*?)\]\((materials/[^)\s]+)\)$", figure, src, flags=re.M)
    src = re.sub(r"^\{#tbl:([\w-]+)\}\s*", table, src, flags=re.M)

    def ref(m):
        kind, name = m.groups()
        if name not in labels[kind]:
            raise ValueError(f"unknown reference @{kind}:{name}")
        return f"{'Figure' if kind == 'fig' else 'Table'} {labels[kind][name]}"

    return re.sub(r"@(fig|tbl):([\w-]+)", ref, src)


def main():
    src = (ROOT / "diffusion_rl.md").read_text()
    # Drafting notes are HTML comments: keep them out of the page.
    src = re.sub(r"<!--.*?-->\n?", "", src, flags=re.S)
    src = number(src)
    title_line, body = src.split("\n", 1)
    title = title_line.lstrip("#").strip()
    subtitle = title.split(": ", 1)[-1]
    # GitHub Pages serves no directory listings and no rendered notebooks, so code links go to the repository.
    body = re.sub(r"\]\(((?:demo|materials)/[^)]*)\)",
                  lambda m: f"]({m.group(1) if m.group(1).endswith(('.gif', '.png', '.mp4')) else github_link(m.group(1))})",
                  body)
    html = pypandoc.convert_text(body, "html5", format="markdown",
                                 extra_args=["--mathjax", "--syntax-highlighting=pygments"])
    html = re.sub(r'<video\s+src="([^"]+)\.mp4"[^>]*>.*?</video>', video, html, flags=re.S)
    html = re.sub(r"<p><strong>Table (\d+)\.</strong>", r'<p class="table-caption"><strong>Table \1.</strong>', html)
    html = re.sub(r"<hr\s*/?>\n?", "", html)
    intro, *chunks = re.split(r"(?=<h2\s)", html)
    parts, toc = [], []
    for chunk in chunks:
        m = re.match(r'<h2\s+id="([^"]+)"[^>]*>(.*?)</h2>(.*)', chunk, flags=re.S)
        sid, sec_title, content = m.groups()
        toc.append(f'      <li><a href="#{sid}">{sec_title}</a></li>')
        parts.append(section(sid, sec_title, content, icon(sec_title)))
    contents = '<ul class="contents-list">\n' + "\n".join(toc) + "\n</ul>"
    page_body = (section("overview", "Overview", intro, "fa-id-card")
                 + section("contents", "Contents", contents, "fa-list-ul") + "".join(parts))
    page = (ROOT / "site" / "template.html").read_text()
    for key, val in dict(headline=HEADLINE, subtitle=subtitle, description=DESCRIPTION, date=DATE, repo=REPO, site=SITE,
                         highlighting_css=highlighting_css(), body=page_body).items():
        page = page.replace("{{" + key + "}}", val)
    (ROOT / "index.html").write_text(page)
    print(ROOT / "index.html", f"{len(page) // 1024} kB, {len(parts)} sections")


if __name__ == "__main__":
    main()
