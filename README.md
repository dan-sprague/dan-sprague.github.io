# From First Principles

An implementation-driven blog about building mathematical and computational models from first principles.

## Structure

- `index.qmd`: home page, lists everything in `posts/`, newest first.
- `apps.qmd`: the Apps page, one section per app.
- `styles.scss`: the theme: palette, type and layout. The masthead and footer are Quarto's navbar and page footer, configured in `_quarto.yml`.
- `partials/home-listing.ejs.md`: the homepage list, grouped by year. It shows the first sentence of each post's `description`.
- `kanagrad/`: the built Kanagrad web app, served as is at `/kanagrad/`. Do not edit it here: run `tools/build-web.sh` in the Kanagrad project and replace this folder with its `dist/`.
- `posts/`: published posts. Each has one topic as its category: Statistical modeling, Language models, Policy and housing, or Computing.
- `feeds/`: one page per category that has its own RSS feed.
- `series/`: one page per series, listing its parts.
- `archive/`: retired posts and unfinished drafts. Not listed anywhere.
- `planning/`: notes for the shelved **Bayes Through Physics** series, including the text of its old landing page.
- `_julia/site_theme.jl`: the Makie theme shared by every post that draws its own figures.
- `_freeze/`: the stored results of executed posts. Commit it: the deploy has no Julia and fails without them.

## Local development

Requirements:

- Julia 1.12 or compatible
- Quarto 1.7 or newer

Instantiate the Julia environment:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Preview the site:

```sh
./scripts/quarto preview
```

The wrapper uses a system Quarto installation when available and otherwise uses the portable copy in `.tools/quarto`.

The site uses Quarto's native Julia engine through `QuartoNotebookRunner.jl`; it does not require Jupyter or Python.

## What every post gets

`posts/_metadata.yml` runs `partials/article.lua` on every post. From the front matter it writes the BlogPosting structured data, the suggested citation with its BibTeX download, and the links to the previous and next post, or part if the post belongs to a series. `article.scss` styles all of it. `partials/go-back.html` adds the "go back" button that appears after following a reference to an equation, figure or table. In a post you can use:

- `series: "Name"`: names the series above the article and, once it has two parts, links them. Parts are numbered oldest first. The name links to the series' page if there is one. To make one, copy a file in `series/`, change the names in it, and name it after the series in lower case with hyphens.
- `keywords: [...]` and `description-meta:`: for search engines only. `description` is the summary shown under the title.
- `open-graph: image:` and `twitter-card: image:`: a 1200 x 630 preview for links, when `image` is too wide to survive cropping.
- `::: {.derivation}`: folds the equations inside it. Add `summary="Mathematical details"` to change the label from "Derivation". Show equations that express an idea; fold the ones that establish it.
- `![Caption](figure.png){#fig-name fig-alt="..."}`: a numbered figure, with a download link. Add `.on-paper` if it was drawn on the site's background colour, `#FDFBF7`. It is then kept to the width of the text.
- `$$ ... $$ {#eq-name}` and `{#tbl-name}`: numbered equations and tables, cited as `@eq-name` and `@tbl-name`.

## Publishing an article

```sh
scripts/post new my-slug "Title"   # makes posts/<today>-my-slug/index.qmd, marked as a draft
scripts/post drafts                # lists the drafts
scripts/post preview my-slug       # shows a draft in the browser
scripts/post publish my-slug       # dates it today, builds the site, asks, then commits and pushes
scripts/post update my-slug        # the same for changes to a published post, keeping its date
```

While `draft: true` is in the front matter, the post is left out of the lists, feeds and series, and its page on the live site is blank. The repository is public, so a draft that has been pushed can be read on GitHub.

`publish` and `update` commit only that post and its stored results; commit changes to the rest of the site yourself. They run from `main`, level with GitHub. If the build fails or you answer no, nothing is committed, and `publish` puts the draft back. The folder keeps its name, so the address does not change.

The front matter:

```yaml
title: "Title"
date: 2027-01-31          # YYYY-MM-DD; orders the lists, the feeds and the series
description: "Summary."   # shown under the title and, without description-meta, in the feeds
categories:
  - Statistical modeling  # must match the feed's category exactly
series: "Name"            # optional; must be spelled the same in every part
draft: true               # optional; keeps the post out of lists, feeds and series
```

The lists, feeds, series navigation and email form all follow from this. Render the whole site, not one post, to see them update on other pages.

## Feeds and email

| Feed | Address |
| --- | --- |
| All articles | <https://fromfirstprinciples.dev/index.xml> |
| Statistical modeling | <https://fromfirstprinciples.dev/feeds/statistical-modeling.xml> |

`partials/readership.lua` reads the `readership` settings in `_quarto.yml`. It announces the feeds on every page, and adds the email form and feed links to pages with `subscribe: true`: the homepage and every post.

- **Email form.** `readership: sendrss:` is the id of the SendRSS widget. The form is hidden while it is empty. Its colours and font are set in `styles.scss`; its text, icon and sizes in the SendRSS dashboard.
- **Sending new articles.** SendRSS emails them from the feed of all articles.
- **Another category feed.** Copy a file in `feeds/`, change the category and titles in it, and add the feed to `readership: feeds:`.

## Citation style

`assets/from-first-principles.csl` formats references the way the site does, for Zotero, Mendeley or Pandoc. In Zotero: Settings, Cite, the + under the list of styles, then choose the file. It is also served at <https://fromfirstprinciples.dev/assets/from-first-principles.csl>.

## Posts that run code

A post whose figures come from code keeps that code in `{julia}` cells, so what the page shows is what ran.

- **Environment.** The post's folder holds its own `Project.toml` and `Manifest.toml`. Quarto starts Julia in the nearest environment above the post, so one post's packages never affect another's. Instantiate it once before rendering:

  ```sh
  julia --project=posts/<post> -e 'using Pkg; Pkg.instantiate()'
  ```

- **Rendering one post.** This always runs its code:

  ```sh
  ./scripts/quarto render posts/<post>/index.qmd
  ```

- **Frozen results.** `freeze: auto` in `_quarto.yml` stores each post's output in `_freeze/`. A full `quarto render` reuses it and re-runs a post only when its `index.qmd` has changed. Commit `_freeze/` together with the post: the GitHub Pages build has no copy of the post's environment and relies on the stored results.

- **Cache.** Slow posts also set `execute: cache: true`, which skips the Julia run when only the prose has changed. The cache lives in the post's `.cache/` folder and is not committed.

- **Experiments too slow to run on every render.** The simplex projection post (`posts/2025-12-05-discrete-clustering`) keeps its code in files next to `index.qmd`, so it can be worked on from a REPL with Revise and the page renders in about a minute:

  - `sparsemax.jl` holds the models, baselines and scores. The page shows the regions marked `# region: name`.
  - `run_experiment.jl` fits every method to every seed and writes `results.toml`. It is the slow step; run it after changing `sparsemax.jl`. Commit `results.toml`.
  - `figures.jl` draws the figures and table from `results.toml`.

  ```sh
  cd posts/2025-12-05-discrete-clustering
  julia --project=. --threads=6 run_experiment.jl        # every seed, writes results.toml
  julia --project=. --threads=2 run_experiment.jl 2 50   # a quick trial, writes results-trial.toml
  ```

  The page shows a warning if `sparsemax.jl` has changed since `results.toml` was written. A full `quarto render` does not notice changes to these files, only to `index.qmd`, so render the post by itself after changing them.

- **Figures.** Give each figure cell a `fig-` label, a `fig-cap` and a `fig-alt`. The rendered image is then `index_files/figure-html/<label>-output-1.png`, which is the path to use for the post's `image` and `featured-figures`.

Planning documents live in [`planning/`](planning/).
