//! Pure-Rust, zero-unsafe, zero-extra-dependency graph I/O and serialization for `networky`.
//!
//! Supports deterministic round-trip reading and writing across 11 standard scientific and
//! visualization graph formats:
//!
//! - Edge List ([`edgelist`])
//! - RFC 4180 CSV / TSV Edge Tables ([`csv`])
//! - NetworkX Adjacency List ([`adjlist`])
//! - GraphML XML ([`graphml`])
//! - Gephi GEXF 1.2 / 1.3 ([`gexf`])
//! - GML ([`gml`])
//! - Pajek `.net` ([`pajek`])
//! - Graphviz DOT `.dot` / `.gv` ([`dot`])
//! - NetworkX JSON Node-Link ([`json_nodelink`], both `"links"` and `"edges"`)
//! - Matrix Market `.mtx` ([`mtx`], `coordinate` and `array`)
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub mod adjlist;
pub mod csv;
pub mod dot;
pub mod edgelist;
pub mod error;
pub mod gexf;
pub mod gml;
pub mod graphml;
mod json;
pub mod json_nodelink;
pub mod model;
pub mod mtx;
pub mod pajek;
mod xml;

pub use adjlist::{
    AdjListOptions, read_adjlist, read_adjlist_str, read_adjlist_with_options, write_adjlist,
    write_adjlist_string,
};
pub use csv::{CsvOptions, read_csv, read_csv_str, write_csv, write_csv_string};
pub use dot::{read_dot, read_dot_str, write_dot, write_dot_string};
pub use edgelist::{
    EdgeListOptions, read_edgelist, read_edgelist_str, read_edgelist_with_options, write_edgelist,
    write_edgelist_string,
};
pub use error::IoError;
pub use gexf::{read_gexf, read_gexf_str, write_gexf, write_gexf_string};
pub use gml::{read_gml, read_gml_str, write_gml, write_gml_string};
pub use graphml::{read_graphml, read_graphml_str, write_graphml, write_graphml_string};
pub use json_nodelink::{
    JsonNodeLinkOptions, read_json_nodelink, read_json_nodelink_str, write_json_nodelink,
    write_json_nodelink_string, write_json_nodelink_with_options,
};
pub use model::{AttrValue, EdgeRecord, GraphData, ImportOptions, NodeRecord};
pub use mtx::{read_mtx, read_mtx_str, write_mtx, write_mtx_string};
pub use pajek::{read_pajek, read_pajek_str, write_pajek, write_pajek_string};

/// Supported graph file formats for unified dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    EdgeList,
    Csv,
    Tsv,
    AdjList,
    GraphMl,
    Gexf,
    Gml,
    Pajek,
    Dot,
    JsonNodeLink,
    MatrixMarket,
}

impl Format {
    /// Detect a [`Format`] from a file extension (with or without leading `.`, case-insensitive).
    pub fn from_extension(ext: &str) -> Result<Self, IoError> {
        let cleaned = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        match cleaned.as_str() {
            "edgelist" | "edges" | "el" | "txt" => Ok(Self::EdgeList),
            "csv" => Ok(Self::Csv),
            "tsv" | "tab" => Ok(Self::Tsv),
            "adjlist" | "adj" => Ok(Self::AdjList),
            "graphml" | "xml" => Ok(Self::GraphMl),
            "gexf" => Ok(Self::Gexf),
            "gml" => Ok(Self::Gml),
            "net" | "paj" | "pajek" => Ok(Self::Pajek),
            "dot" | "gv" => Ok(Self::Dot),
            "json" => Ok(Self::JsonNodeLink),
            "mtx" => Ok(Self::MatrixMarket),
            _ => Err(IoError::UnsupportedFormat(ext.to_owned())),
        }
    }

    /// Detect a [`Format`] from a filesystem path's extension.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| IoError::UnsupportedFormat(path.display().to_string()))?;
        Self::from_extension(ext)
    }
}

/// Read a graph in the specified [`Format`] from any [`Read`] stream.
pub fn read_reader<R: Read>(format: Format, reader: R) -> Result<GraphData, IoError> {
    match format {
        Format::EdgeList => read_edgelist(reader),
        Format::Csv => read_csv(reader, &CsvOptions::csv()),
        Format::Tsv => read_csv(reader, &CsvOptions::tsv()),
        Format::AdjList => read_adjlist(reader),
        Format::GraphMl => read_graphml(reader),
        Format::Gexf => read_gexf(reader),
        Format::Gml => read_gml(reader),
        Format::Pajek => read_pajek(reader),
        Format::Dot => read_dot(reader),
        Format::JsonNodeLink => read_json_nodelink(reader),
        Format::MatrixMarket => read_mtx(reader),
    }
}

/// Write a [`GraphData`] in the specified [`Format`] to any [`Write`] stream.
pub fn write_writer<W: Write>(
    format: Format,
    writer: W,
    data: &GraphData,
) -> Result<(), IoError> {
    match format {
        Format::EdgeList => write_edgelist(writer, data),
        Format::Csv => write_csv(writer, data, &CsvOptions::csv()),
        Format::Tsv => write_csv(writer, data, &CsvOptions::tsv()),
        Format::AdjList => write_adjlist(writer, data),
        Format::GraphMl => write_graphml(writer, data),
        Format::Gexf => write_gexf(writer, data),
        Format::Gml => write_gml(writer, data),
        Format::Pajek => write_pajek(writer, data),
        Format::Dot => write_dot(writer, data),
        Format::JsonNodeLink => write_json_nodelink(writer, data),
        Format::MatrixMarket => write_mtx(writer, data),
    }
}

/// Read a graph in the specified [`Format`] from a string slice.
pub fn read_str(format: Format, input: &str) -> Result<GraphData, IoError> {
    match format {
        Format::EdgeList => read_edgelist_str(input),
        Format::Csv => read_csv_str(input, &CsvOptions::csv()),
        Format::Tsv => read_csv_str(input, &CsvOptions::tsv()),
        Format::AdjList => read_adjlist_str(input),
        Format::GraphMl => read_graphml_str(input),
        Format::Gexf => read_gexf_str(input),
        Format::Gml => read_gml_str(input),
        Format::Pajek => read_pajek_str(input),
        Format::Dot => read_dot_str(input),
        Format::JsonNodeLink => read_json_nodelink_str(input),
        Format::MatrixMarket => read_mtx_str(input),
    }
}

/// Serialize a [`GraphData`] to a canonical [`String`] in the specified [`Format`].
pub fn write_string(format: Format, data: &GraphData) -> Result<String, IoError> {
    match format {
        Format::EdgeList => write_edgelist_string(data),
        Format::Csv => write_csv_string(data, &CsvOptions::csv()),
        Format::Tsv => write_csv_string(data, &CsvOptions::tsv()),
        Format::AdjList => write_adjlist_string(data),
        Format::GraphMl => write_graphml_string(data),
        Format::Gexf => write_gexf_string(data),
        Format::Gml => write_gml_string(data),
        Format::Pajek => write_pajek_string(data),
        Format::Dot => write_dot_string(data),
        Format::JsonNodeLink => write_json_nodelink_string(data),
        Format::MatrixMarket => write_mtx_string(data),
    }
}

/// Read a graph from a file path, inferring [`Format`] from its extension.
pub fn read_file(path: impl AsRef<Path>) -> Result<GraphData, IoError> {
    let path = path.as_ref();
    let format = Format::from_path(path)?;
    let file = File::open(path)?;
    read_reader(format, file)
}

/// Write a [`GraphData`] to a file path, inferring [`Format`] from its extension.
pub fn write_file(path: impl AsRef<Path>, data: &GraphData) -> Result<(), IoError> {
    let path = path.as_ref();
    let format = Format::from_path(path)?;
    let file = File::create(path)?;
    write_writer(format, file, data)
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
