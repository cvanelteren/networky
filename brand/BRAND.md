# networky brand kit

The mark is an `NY` graph monogram: five ink nodes, one teal node on the N diagonal, one amber node where the N meets the Y.

## Palette

| Token | Light | Dark | Use |
|---|---|---|---|
| `ink` | `#1B2A38` (slate) | `#E2E8F0` (mist) | marks, wordmark, body text |
| `paper` | `#FAFBF9` | `#0F1A24` (night) | backgrounds |
| `teal` | `#1D8A7E` | `#2DD4BF` | first accent |
| `amber` | `#E59520` | `#F59E0B` | second accent, fills only on light |
| `terracotta` | `#C85A32` | - | third data colour in figures |

Contrast on paper: slate 14.1:1, teal 4.1:1, terracotta 4.1:1, amber 2.3:1.
Do not set text in amber on light backgrounds. Teal and terracotta are for large text (18 pt or more) and graphics.
In figures, pair colour with marker shape.

## Files

| File | Use on |
|---|---|
| `logo-light.svg` | light backgrounds |
| `logo-dark.svg` | dark backgrounds |
| `logo-mono-dark.svg` | dark ink, for light backgrounds, print and LaTeX |
| `logo-mono-light.svg` | light ink, for dark backgrounds |
| `favicon.svg` | browser tabs; heavier strokes, follows the system colour scheme |
| `lockup-horizontal-{light,dark}.svg` | headers, navigation |
| `lockup-stacked-{light,dark}.svg` | square or narrow spaces |
| `readme-banner-{light,dark}.svg` | README header, 1280 x 320, opaque background |
| `og-card.png` | social preview, 1200 x 630 |

`light` and `dark` name the background, except in the two mono files, where they name the ink.

## Clearspace and size

- Keep free space of at least one quarter of the icon height on all sides of a mark or lockup.
- Icon: 24 px or larger. Below 24 px use `favicon.svg`.
- Horizontal lockup: 140 px wide or larger. Stacked lockup: 96 px wide or larger.

## Do not

- Recolour single nodes, rotate or stretch the mark, or add effects.
- Retype the wordmark in a font. The letters are drawn paths.

## Rebuild

```sh
micromamba run -n ultraplot-dev python brand/generate_brand.py
micromamba run -n ultraplot-dev python brand/generate_editorial_figures.py
lean brand/hypergraph_projection.lean
```

`logo-light.svg` and `logo-dark.svg` are hand-written sources. `generate_brand.py` needs IBM Plex Sans (outlined into the subtitle) and `rsvg-convert`.
