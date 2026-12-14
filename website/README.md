# CONNECT tutorial website

Source for the CONNECT tutorial website, built with [Hugo](https://gohugo.io) (extended, v0.171+). The tutorial
notebooks are not copied here: Hugo reads them straight from the repository's `tutorials/` folder (see the mounts in
`hugo.toml`), so each notebook has a single source. Each tutorial page shows the complete notebook with its saved
outputs, so rerun a notebook (`python tools/execute_notebooks.py ...`) before publishing changes to it.

## Preview locally

```powershell
cd website
hugo server --port 1414
```

Then open http://localhost:1414/connect-pytorch/. The page reloads as you edit.

## Where things live

| To change | Edit |
| --- | --- |
| Home page text (goals, the library, quick start) | `content/_index.md` |
| Tutorials page introduction | `content/tutorials/_index.md` |
| A tutorial's title, summary, prerequisites, run time, order (`weight`) or notebook | `content/tutorials/<name>.md` |
| A tutorial's content | the notebook in `tutorials/` (the page follows it) |
| How notebooks are rendered, and the Colab/download box | `layouts/_partials/notebook.html` |
| Look and feel | `assets/css/main.css` |
| Repository, branch and URL used for Colab links | `hugo.toml` (`[params]`, `baseURL`) |

Pages with `math: true` in their front matter load KaTeX for `$...$` and `$$...$$` in the notebook text.

## Publishing

`.github/workflows/website.yml` builds and publishes the site on GitHub Pages whenever a push to `main` changes
`website/` or `tutorials/`. One-time setup: in the repository's Settings → Pages, set Source to **GitHub Actions**.

The **Open in Colab** buttons (and the `pip install git+https://...` line in the notebooks) work only once the
repository is public: Colab cannot open notebooks from a private repository.
