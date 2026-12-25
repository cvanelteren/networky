# networky-io

`networky-io` provides deterministic graph reading and writing for
[`networky`](https://crates.io/crates/networky-rs) with `#![forbid(unsafe_code)]`.

The crate depends only on `networky` and the Rust standard library. It uses no
external XML, JSON, or CSV parser crates, and supports round-trip I/O across
11 graph formats.

## Supported formats (`Format`)

| `Format` variant | Extensions | Module | Notes |
| --- | --- | --- | --- |
| `Format::EdgeList` | `.edgelist`, `.edges`, `.el`, `.txt` | `edgelist` | Plain whitespace-delimited edges (`EdgeListOptions`) |
| `Format::Csv` | `.csv` | `csv` | RFC 4180 CSV edge tables (`CsvOptions::csv()`) |
| `Format::Tsv` | `.tsv`, `.tab` | `csv` | Tab-delimited edge tables (`CsvOptions::tsv()`) |
| `Format::AdjList` | `.adjlist`, `.adj` | `adjlist` | NetworkX adjacency list (`AdjListOptions`) |
| `Format::GraphMl` | `.graphml`, `.xml` | `graphml` | GraphML XML with typed graph/node/edge attributes |
| `Format::Gexf` | `.gexf` | `gexf` | Gephi GEXF 1.2 / 1.3 |
| `Format::Gml` | `.gml` | `gml` | Graph Modelling Language |
| `Format::Pajek` | `.net`, `.paj`, `.pajek` | `pajek` | Pajek `.net` vertices/edges/arcs |
| `Format::Dot` | `.dot`, `.gv` | `dot` | Graphviz DOT (`graph` / `digraph`) |
| `Format::JsonNodeLink` | `.json` | `json_nodelink` | NetworkX JSON Node-Link (`"links"` and `"edges"`, `JsonNodeLinkOptions`) |
| `Format::MatrixMarket` | `.mtx` | `mtx` | Matrix Market `coordinate` and `array` |

## Quick start

```rust
use networky_io::{Format, GraphData, ImportOptions, read_file, write_file, write_string};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let florence = networky::datasets::florentine_families();
    let path = std::env::temp_dir().join("florentine-families.graphml");
    write_file(&path, &GraphData::from_unweighted_network(&florence))?;

    let data: GraphData = read_file(&path)?;
    let (net, node_ids) = data.to_network_with_options(ImportOptions::default())?;
    assert_eq!(net.node_count(), node_ids.len());
    assert_eq!(net.endpoints(), florence.endpoints());

    let json = write_string(Format::JsonNodeLink, &data)?;
    assert!(json.contains("\"nodes\""));
    Ok(())
}
```

## Core API

- Unified dispatch: `Format::from_extension`, `Format::from_path`, `read_file`, `write_file`, `read_reader`, `write_writer`, `read_str`, `write_string`.
- Format-specific functions: `read_<fmt>`, `read_<fmt>_str`, `write_<fmt>`, `write_<fmt>_string` (plus `*_with_options` where supported).
- Format-independent model (`model`):
  - `GraphData`, `NodeRecord`, `EdgeRecord`, `AttrValue` (keeps arbitrary string node IDs, directedness, graph/node/edge attributes, and edge weights).
  - `ImportOptions` controls strict vs. permissive handling of self-loops and duplicate edges.
  - Conversions: `GraphData::to_network`, `to_network_with_options`, `to_weighted_network`, `to_weighted_network_with_options`, `to_directed_network`, `to_directed_network_with_options`, `from_network`, `from_unweighted_network`, `from_directed_network`, `from_directed_edges`.
- Errors: typed `IoError` (`error`).

## License

Apache-2.0. Redistributions must keep the attribution in `NOTICE`.
