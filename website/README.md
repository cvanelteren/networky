# networky website

Run these commands in this directory with Node 24 and npm.

```sh
npm ci
npm run check
npm run test:metrics
npm run build
npm run check:site
npm run qa
```

For local development run `npm run dev`. For a static preview run `npm run preview`.
QA starts its own Astro preview on localhost and launches Chromium from
`CHROMIUM_PATH` or `/usr/bin/chromium`. Screenshots and the JSON
report go to the ignored `.qa-screenshots/` directory.

The optional command `lean scripts/Projection.lean` checks the two hypergraph
examples in the projection article with Lean 4 and its standard library.

## Data

The build reads `../data/showcase_graphs.json` if available. The schema and
regeneration command are in `../data/SCHEMA.md`. The hub and spoke and the
second ForceAtlas2 seed use the local Rust fixtures. To exercise the standalone
build, set `NETWORKY_SHOWCASE` to a nonexistent path.

The fallback covers every atlas pairing. TypeScript computes nine geometric
and structured layouts, checking their results against the Rust coordinates
at build time. The other fifteen layouts use cached Rust coordinates for the
fixed examples. No browser-side solver or external service is needed. The
atlas computes its own on-screen measurements, including crossings for
curved arcs and projected spatial views. Its stress is the root mean square
relative distance error at optimal scale. It can differ from raw crate metrics.

To refresh those local examples in the networky workspace with NetworkX
available, run the following from this directory.

```sh
mkdir -p .cache
micromamba run -n ultraplot-dev python scripts/fixtures/graphs.py > .cache/graphs.json
CARGO_TARGET_DIR="$PWD/.cache/target" cargo run --manifest-path scripts/fixtures/Cargo.toml --bin atlas-fixtures < .cache/graphs.json > .cache/fixtures.json
cp .cache/fixtures.json src/lib/fixtures.json
npm run build
```

## Hero and centrality

Run `micromamba run -n ultraplot-dev python scripts/fixtures/plotato_hero.py`
from this directory with Plotato and NumPy installed to regenerate the hero
and club scores. The Rust binary in `scripts/fixtures/src/bin/hero.rs` builds
a seeded graph with 400 nodes and 1,178 edges. Plotato supplies the marker
positions in `src/data/hero.json`. The canvas interpolates among five layouts
and five centrality measures. Click a node to compare its rank with the
leader, or use the arrow keys to step through the nodes. Visitors without
JavaScript see a Plotato SVG.

The gallery reads the atlas data through `src/components/GalleryData.astro`.
Its 36 previews cover layouts, rankings,
hypergraphs and communities. Reduced motion disables autoplay by default.
The eight metric pages use Rust scores for Zachary’s Karate Club and share
its drawing with the atlas.

## Reference pages

The API directory and individual symbol pages use `src/data/api_catalog.json`.
After regenerating the catalog following
`../api-gen/INTEGRATION.md`, refresh the data files only. The website has
adapted the original Astro templates for Shiki, language navigation and search.

```sh
cp ../api-gen/api_catalog.json src/data/
cp ../api-gen/astro/public/llms.txt public/
npm run build
npm run check:site
micromamba run -n ultraplot-dev python ../api-gen/check_api_integrity.py --catalog src/data/api_catalog.json --dist dist
```

Documentation pages use `src/layouts/DocsLayout.astro`, which wraps
`src/layouts/BaseLayout.astro`. Pass `title` and `description`. The shared layout sets a fixed dark theme, including Shiki code blocks. Set `SITE_URL` to the public site origin when building for
deployment so social previews use an absolute image URL. Local previews
use `/og-card.png`.
