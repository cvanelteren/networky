//! Minimal CLI example for round-tripping and benchmarking `networky-io` formats.
//!
//! Usage:
//!   io_convert <in_format> <in_path> <out_format> <out_path>
//!   io_convert --bench [nodes] [edges]

use std::env;
use std::fs::File;
use std::process;
use std::time::Instant;

use networky_io::{
    AdjListOptions, EdgeListOptions, EdgeRecord, Format, GraphData, NodeRecord,
    read_adjlist_with_options, read_edgelist_with_options, read_reader, read_str, write_string,
    write_writer,
};

fn parse_format(name: &str) -> Format {
    match name {
        "edgelist" => Format::EdgeList,
        "csv" => Format::Csv,
        "tsv" => Format::Tsv,
        "adjlist" => Format::AdjList,
        "graphml" => Format::GraphMl,
        "gexf" => Format::Gexf,
        "gml" => Format::Gml,
        "pajek" => Format::Pajek,
        "dot" => Format::Dot,
        "json" => Format::JsonNodeLink,
        "mtx" => Format::MatrixMarket,
        other => {
            eprintln!("unknown format: {other}");
            process::exit(2);
        }
    }
}

fn run_bench(n: usize, m: usize) {
    let mut g = GraphData::undirected();
    g.nodes.reserve(n);
    for i in 0..n {
        g.nodes.push(NodeRecord::new(i.to_string()));
    }
    g.edges.reserve(m);
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..m {
        let u = (next() as usize) % n;
        let mut v = (next() as usize) % n;
        if u == v {
            v = (v + 1) % n;
        }
        let w = ((next() % 100) as f64 + 1.0) / 10.0;
        g.edges
            .push(EdgeRecord::weighted(u.to_string(), v.to_string(), w));
    }

    println!("Benchmarking N={n}, M={m}:");
    for fmt in [
        Format::EdgeList,
        Format::Csv,
        Format::AdjList,
        Format::GraphMl,
        Format::Gexf,
        Format::Gml,
        Format::Pajek,
        Format::Dot,
        Format::JsonNodeLink,
        Format::MatrixMarket,
    ] {
        let t0 = Instant::now();
        let text = write_string(fmt, &g).expect("write failed");
        let write_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let back = read_str(fmt, &text).expect("read failed");
        let read_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "  {fmt:<13?} | size={:>8.1} KiB | write={:>7.2} ms | read={:>7.2} ms | edges={}",
            text.len() as f64 / 1024.0,
            write_ms,
            read_ms,
            back.edges.len()
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "--bench" {
        let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);
        let m = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(50_000);
        run_bench(n, m);
        return;
    }

    if args.len() < 5 {
        eprintln!("Usage: io_convert <in_fmt> <in_path> <out_fmt> <out_path> [--directed]");
        process::exit(2);
    }

    let in_fmt = parse_format(&args[1]);
    let in_path = &args[2];
    let out_fmt = parse_format(&args[3]);
    let out_path = &args[4];
    let directed = args.iter().any(|a| a == "--directed");

    let file = File::open(in_path).expect("failed to open input file");
    let data = match in_fmt {
        Format::EdgeList if directed => {
            read_edgelist_with_options(file, EdgeListOptions { directed: true })
        }
        Format::AdjList if directed => {
            read_adjlist_with_options(file, AdjListOptions { directed: true })
        }
        _ => read_reader(in_fmt, file),
    }
    .expect("failed to read graph");

    let out_file = File::create(out_path).expect("failed to create output file");
    write_writer(out_fmt, out_file, &data).expect("failed to write graph");
}
