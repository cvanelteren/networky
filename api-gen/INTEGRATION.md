# API reference: integration

The generator writes a catalog and `llms.txt`. The website turns the catalog into one page per symbol.
Run all commands from the repository root, in the `ultraplot-dev` environment.

## 1. Generate and check

```bash
micromamba run -n ultraplot-dev python api-gen/extract_api.py crates
micromamba run -n ultraplot-dev python api-gen/check_api_integrity.py
```

When an example or the code behind it has changed, add `--run-examples` to the first command. This compiles and
runs every example and records its output. An example without a recorded output fails the check.

## 2. Copy the files

```bash
cp api-gen/api_catalog.json website/src/data/
cp api-gen/astro/public/llms.txt website/public/
```

Copy only these two files. The templates in `api-gen/astro/pages/` are the generator's originals. The website has
its own version of those pages in `website/src/pages/api/`, and copying the templates would overwrite it.

## 3. Build and check the result

```bash
(cd website && npm run build)
micromamba run -n ultraplot-dev python api-gen/check_api_integrity.py --dist website/dist
```

This confirms that every symbol has a page and that every link and anchor on those pages resolves.

## What the original templates expect

- `src/layouts/BaseLayout.astro` with the props `title` (string), `description` (string) and `activeNav` (string,
  here `"api"`), and a default slot. The pages render inside the `main.wrap` of the layout.
- `src/components/Icon.astro` with the names `arrow`, `copy`, `check` and `down`.
- The colour and font variables in `src/styles/global.css`, for both themes: `--paper`, `--ink`, `--text`, `--muted`,
  `--line`, `--surface`, `--panel`, `--accent`, `--teal`, `--rust`, `--blue`, `--mint`, `--sand`, `--sans`, `--mono`.
- The global classes `intro`, `kicker`, `lead`, `line`, `choices`, `codebox`, `snippet`, `copy`, `action` and `mono`.
- The pages `/layouts/`, `/insights/`, `/cookbook/`, `/insights/centrality-disagreement/`,
  `/insights/layouts-and-illusions/` and `/insights/hypergraphs-beyond-cliques/`. The links are set in `GUIDES` in
  `extract_api.py`.
- A site served from the domain root. Links start with `/`.

Source links point to the `main` branch on GitHub, so they work once the repository is published.

## Useful links into the directory

`/api/?q=betweenness`, `/api/?lang=python` and `/api/?domain=layout` open the directory with a filter set.
