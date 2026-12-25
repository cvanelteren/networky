use std::collections::{BTreeMap, BTreeSet};

use networky::{Network, NetworkError};
use networky_io::{
    AdjListOptions, AttrValue, CsvOptions, EdgeListOptions, EdgeRecord, Format, GraphData,
    ImportOptions, IoError, JsonNodeLinkOptions, NodeRecord, read_adjlist_with_options,
    read_csv_str, read_dot_str, read_edgelist_with_options, read_file, read_gexf_str, read_gml_str,
    read_graphml_str, read_json_nodelink_str, read_mtx_str, read_pajek_str, read_str,
    write_csv_string, write_file, write_json_nodelink_with_options, write_string,
};

fn rich_directed_graph() -> GraphData {
    let mut g = GraphData::directed();
    g.name = Some("test & <graph>".to_owned());
    g.graph_attrs
        .insert("version".to_owned(), AttrValue::Int(2));
    g.nodes.push(
        NodeRecord::new("a & b")
            .with_attr("label", "Node <1>")
            .with_attr("score", 3.5_f64)
            .with_attr("count", 7_i64)
            .with_attr("active", true),
    );
    g.nodes.push(
        NodeRecord::new("c\"d")
            .with_attr("label", "Quote \"Node\"")
            .with_attr("score", -1.25_f64)
            .with_attr("count", 0_i64)
            .with_attr("active", false),
    );
    g.nodes.push(NodeRecord::new("isolated_node"));
    g.edges.push(
        EdgeRecord::weighted("a & b", "c\"d", 2.5)
            .with_attr("kind", "strong & fast")
            .with_attr("hops", 3_i64),
    );
    g
}

fn simple_undirected_graph() -> GraphData {
    let mut g = GraphData::undirected();
    for id in ["n0", "n1", "n2", "n3"] {
        g.nodes.push(NodeRecord::new(id));
    }
    g.edges.push(EdgeRecord::weighted("n0", "n1", 1.5));
    g.edges.push(EdgeRecord::weighted("n1", "n2", 2.25));
    g.edges.push(EdgeRecord::weighted("n0", "n2", 0.75));
    g
}

#[test]
fn attr_value_accessors_and_conversions() {
    assert_eq!(AttrValue::Bool(true).as_bool(), Some(true));
    assert_eq!(AttrValue::Bool(true).as_i64(), None);
    assert_eq!(AttrValue::Int(42).as_i64(), Some(42));
    assert_eq!(AttrValue::Int(42).as_f64(), Some(42.0));
    assert_eq!(AttrValue::Float(2.5).as_f64(), Some(2.5));
    assert_eq!(AttrValue::Float(2.5).as_i64(), None);
    assert_eq!(AttrValue::Str("hi".into()).as_str(), Some("hi"));
    assert_eq!(AttrValue::Str("hi".into()).as_f64(), None);
}

#[test]
fn model_network_conversions_strict_and_permissive() {
    let mut g = GraphData::undirected();
    g.nodes.push(NodeRecord::new("alpha").with_attr("role", "hub"));
    g.nodes.push(NodeRecord::new("beta"));
    g.edges.push(EdgeRecord::weighted("alpha", "beta", 2.0));
    g.edges.push(EdgeRecord::weighted("beta", "alpha", 5.0)); // duplicate
    g.edges.push(EdgeRecord::weighted("alpha", "alpha", 1.0)); // self-loop
    g.edges.push(EdgeRecord::new("beta", "gamma")); // implicit node gamma

    // Strict rejects duplicate/self-loop.
    assert!(matches!(
        g.to_network(),
        Err(IoError::Network(NetworkError::Loop(_) | NetworkError::Duplicate(_, _)))
    ));

    // Permissive drops self-loop and deduplicates undirected pair.
    let (net, ids) = g
        .to_network_with_options(ImportOptions::permissive())
        .unwrap();
    assert_eq!(ids, vec!["alpha", "beta", "gamma"]);
    assert_eq!(net.node_count(), 3);
    assert_eq!(net.edge_count(), 2);
    assert_eq!(net.nodes()[0].attrs.get("role"), Some(&AttrValue::Str("hub".into())));

    // Weighted network conversion preserves first-seen weight and applies default_weight.
    let (wnet, wids) = g
        .to_weighted_network_with_options(1.0, ImportOptions::permissive())
        .unwrap();
    assert_eq!(wids, vec!["alpha", "beta", "gamma"]);
    assert_eq!(wnet.endpoints(), &[(0, 1), (1, 2)]);
    assert_eq!(wnet.edges(), &[2.0, 1.0]);

    // Round-trip back from Network.
    let back = GraphData::from_network(
        &wnet,
        |_, name| (name.clone(), BTreeMap::new()),
        |_, _, &w| (Some(w), BTreeMap::new()),
    );
    assert!(!back.directed);
    assert_eq!(back.nodes.len(), 3);
    assert_eq!(back.edges.len(), 2);
    assert_eq!(back.edges[0].weight, Some(2.0));

    // Unweighted network conversion.
    let simple = Network::from_edges(4, [(0, 1), (2, 3)]).unwrap();
    let uw = GraphData::from_unweighted_network(&simple);
    assert_eq!(uw.nodes.len(), 4);
    assert_eq!(uw.edges.len(), 2);
    assert_eq!(uw.edges[0].source, "0");
    assert_eq!(uw.edges[0].target, "1");

    // Directed edge slice helper for DiNetwork integration.
    let di = GraphData::from_directed_edges(4, &[(0, 1, Some(3.5)), (1, 2, None)]);
    assert!(di.directed);
    assert_eq!(di.nodes.len(), 4);
    assert_eq!(di.edges.len(), 2);
    assert_eq!(di.edges[0].weight, Some(3.5));
    assert_eq!(di.edges[1].weight, None);
}

#[test]
fn format_extension_and_path_detection() {
    assert_eq!(Format::from_extension("edgelist").unwrap(), Format::EdgeList);
    assert_eq!(Format::from_extension(".CSV").unwrap(), Format::Csv);
    assert_eq!(Format::from_extension("tsv").unwrap(), Format::Tsv);
    assert_eq!(Format::from_extension("adjlist").unwrap(), Format::AdjList);
    assert_eq!(Format::from_extension("graphml").unwrap(), Format::GraphMl);
    assert_eq!(Format::from_extension("gexf").unwrap(), Format::Gexf);
    assert_eq!(Format::from_extension("gml").unwrap(), Format::Gml);
    assert_eq!(Format::from_extension("net").unwrap(), Format::Pajek);
    assert_eq!(Format::from_extension("dot").unwrap(), Format::Dot);
    assert_eq!(Format::from_extension("gv").unwrap(), Format::Dot);
    assert_eq!(Format::from_extension("json").unwrap(), Format::JsonNodeLink);
    assert_eq!(Format::from_extension("mtx").unwrap(), Format::MatrixMarket);
    assert!(matches!(
        Format::from_extension("unknown"),
        Err(IoError::UnsupportedFormat(_))
    ));
    assert_eq!(Format::from_path("dir/sample.GraphML").unwrap(), Format::GraphMl);
}

#[test]
fn all_formats_deterministic_byte_for_byte() {
    let g = simple_undirected_graph();
    let formats = [
        Format::EdgeList,
        Format::Csv,
        Format::Tsv,
        Format::AdjList,
        Format::GraphMl,
        Format::Gexf,
        Format::Gml,
        Format::Pajek,
        Format::Dot,
        Format::JsonNodeLink,
        Format::MatrixMarket,
    ];
    for fmt in formats {
        let s1 = write_string(fmt, &g).unwrap();
        let s2 = write_string(fmt, &g).unwrap();
        assert_eq!(s1, s2, "format {fmt:?} must be byte-for-byte deterministic");
        let parsed = read_str(fmt, &s1).unwrap();
        assert_eq!(
            parsed.edges.len(),
            g.edges.len(),
            "edge count mismatch on {fmt:?}"
        );
    }
}

#[test]
fn graphml_roundtrip_and_defaults_and_entities() {
    let g = rich_directed_graph();
    let xml = write_string(Format::GraphMl, &g).unwrap();
    let back = read_graphml_str(&xml).unwrap();
    assert_eq!(back, g);

    // Defaults + comments + CDATA + uppercase Python booleans.
    let raw = r#"<?xml version="1.0" encoding="UTF-8"?>
    <!-- GraphML test comment -->
    <graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key id="k0" for="node" attr.name="role" attr.type="string"><default>member</default></key>
      <key id="k1" for="node" attr.name="flag" attr.type="boolean"/>
      <key id="k2" for="edge" attr.name="weight" attr.type="double"><default>1.25</default></key>
      <graph edgedefault="undirected">
        <node id="n1"><data key="k1">True</data></node>
        <node id="n2"><data key="k0"><![CDATA[lead & <boss>]]></data><data key="k1">False</data></node>
        <edge source="n1" target="n2"/>
      </graph>
    </graphml>"#;
    let parsed = read_graphml_str(raw).unwrap();
    assert!(!parsed.directed);
    assert_eq!(parsed.nodes[0].attrs.get("role"), Some(&AttrValue::Str("member".into())));
    assert_eq!(parsed.nodes[0].attrs.get("flag"), Some(&AttrValue::Bool(true)));
    assert_eq!(parsed.nodes[1].attrs.get("role"), Some(&AttrValue::Str("lead & <boss>".into())));
    assert_eq!(parsed.nodes[1].attrs.get("flag"), Some(&AttrValue::Bool(false)));
    assert_eq!(parsed.edges[0].weight, Some(1.25));
}

#[test]
fn gexf_roundtrip_1_2_and_1_3() {
    let g = rich_directed_graph();
    let xml = write_string(Format::Gexf, &g).unwrap();
    let back = read_gexf_str(&xml).unwrap();
    assert_eq!(back.directed, g.directed);
    assert_eq!(back.name, g.name);
    assert_eq!(back.nodes, g.nodes);
    assert_eq!(back.edges, g.edges);

    // GEXF 1.3 namespace with default value and id/for attribute.
    let gexf13 = r#"<?xml version="1.0" encoding="UTF-8"?>
    <gexf xmlns="http://gexf.net/1.3" version="1.3">
      <graph defaultedgetype="undirected" mode="static">
        <attributes class="node">
          <attribute id="0" title="rank" type="integer"><default>5</default></attribute>
        </attributes>
        <nodes>
          <node id="u" label="u"/>
          <node id="v" label="V-Label"><attvalues><attvalue for="0" value="9"/></attvalues></node>
        </nodes>
        <edges>
          <edge id="e0" source="u" target="v" weight="4.5"/>
        </edges>
      </graph>
    </gexf>"#;
    let parsed = read_gexf_str(gexf13).unwrap();
    assert!(!parsed.directed);
    assert_eq!(parsed.nodes[0].attrs.get("rank"), Some(&AttrValue::Int(5)));
    assert_eq!(parsed.nodes[0].attrs.get("label"), None);
    assert_eq!(parsed.nodes[1].attrs.get("label"), Some(&AttrValue::Str("V-Label".into())));
    assert_eq!(parsed.nodes[1].attrs.get("rank"), Some(&AttrValue::Int(9)));
    assert_eq!(parsed.edges[0].weight, Some(4.5));
}

#[test]
fn gml_roundtrip_escaping_and_nested_blocks() {
    let mut g = GraphData::directed();
    g.name = Some("GML & \"Quotes\" café".to_owned());
    g.nodes.push(
        NodeRecord::new("a & b")
            .with_attr("score", 3.0_f64)
            .with_attr("count", 42_i64)
            .with_attr("note", "hello \"world\" & café"),
    );
    g.nodes.push(NodeRecord::new("c\"d"));
    g.edges.push(
        EdgeRecord::weighted("a & b", "c\"d", 1.5).with_attr("tag", "x & y"),
    );

    let gml = write_string(Format::Gml, &g).unwrap();
    assert!(gml.contains("&#38;"));
    assert!(gml.contains("&#34;"));
    let back = read_gml_str(&gml).unwrap();
    assert_eq!(back, g);

    // Nested graphics block in GML.
    let nested = r#"
    # comment line
    graph [
      directed 0
      node [
        id 10
        label "N10"
        graphics [ x 1.5 y -2.0 ]
      ]
      node [
        id 20
        label "N20"
      ]
      edge [
        source 10
        target 20
        value 99
      ]
    ]"#;
    let parsed = read_gml_str(nested).unwrap();
    assert!(!parsed.directed);
    assert_eq!(parsed.nodes[0].id, "N10");
    assert_eq!(parsed.nodes[0].attrs.get("graphics.x"), Some(&AttrValue::Float(1.5)));
    assert_eq!(parsed.edges[0].source, "N10");
    assert_eq!(parsed.edges[0].target, "N20");
    assert_eq!(parsed.edges[0].attrs.get("value"), Some(&AttrValue::Int(99)));
}

#[test]
fn dot_roundtrip_chains_comments_and_subgraphs() {
    let g = rich_directed_graph();
    let dot = write_string(Format::Dot, &g).unwrap();
    let back = read_dot_str(&dot).unwrap();
    assert_eq!(back, g);

    let complex = r#"
    /* block comment */
    # hash comment
    strict digraph "my graph" {
      // line comment
      rankdir=LR;
      node [shape=box];
      edge [color="blue"];
      a:p1:n -> b -> c [weight=3.25, label="foo" + "bar"];
      subgraph cluster_0 {
        d [label=<<b>Bold</b>>];
      }
    }
    "#;
    let parsed = read_dot_str(complex).unwrap();
    assert!(parsed.directed);
    assert_eq!(parsed.name.as_deref(), Some("my graph"));
    assert_eq!(parsed.graph_attrs.get("rankdir"), Some(&AttrValue::Str("LR".into())));
    assert_eq!(parsed.edges.len(), 2);
    assert_eq!(parsed.edges[0].source, "a");
    assert_eq!(parsed.edges[0].target, "b");
    assert_eq!(parsed.edges[1].source, "b");
    assert_eq!(parsed.edges[1].target, "c");
    assert_eq!(parsed.edges[0].weight, Some(3.25));
    assert_eq!(parsed.edges[0].attrs.get("label"), Some(&AttrValue::Str("foobar".into())));
    assert_eq!(parsed.edges[0].attrs.get("color"), Some(&AttrValue::Str("blue".into())));
    let d_node = parsed.nodes.iter().find(|n| n.id == "d").unwrap();
    assert_eq!(d_node.attrs.get("label"), Some(&AttrValue::Str("<b>Bold</b>".into())));
    assert_eq!(d_node.attrs.get("shape"), Some(&AttrValue::Str("box".into())));
}

#[test]
fn json_nodelink_both_links_and_edges_and_unicode() {
    let mut g = rich_directed_graph();
    g.nodes[0]
        .attrs
        .insert("emoji".to_owned(), AttrValue::Str("rocket 🚀 café".into()));
    let json = write_string(Format::JsonNodeLink, &g).unwrap();
    assert!(json.contains("\"edges\""));
    let back = read_json_nodelink_str(&json).unwrap();
    assert_eq!(back, g);

    // NetworkX 3.4 "links" format with UTF-16 surrogate pair escape & integer IDs.
    let nx34 = r#"{
      "directed": false,
      "multigraph": false,
      "graph": {"title": "rocket \uD83D\uDE80"},
      "nodes": [{"id": 0, "tag": "caf\u00e9"}, {"id": 1}],
      "links": [{"source": 0, "target": 1, "weight": 4.5, "meta": [1, 2]}]
    }"#;
    let parsed = read_json_nodelink_str(nx34).unwrap();
    assert!(!parsed.directed);
    assert_eq!(
        parsed.graph_attrs.get("title"),
        Some(&AttrValue::Str("rocket 🚀".into()))
    );
    assert_eq!(parsed.nodes[0].id, "0");
    assert_eq!(parsed.nodes[0].attrs.get("tag"), Some(&AttrValue::Str("café".into())));
    assert_eq!(parsed.edges[0].source, "0");
    assert_eq!(parsed.edges[0].target, "1");
    assert_eq!(parsed.edges[0].weight, Some(4.5));
    assert_eq!(parsed.edges[0].attrs.get("meta"), Some(&AttrValue::Str("[1,2]".into())));

    // Legacy "links" writer option.
    let mut buf = Vec::new();
    write_json_nodelink_with_options(
        &mut buf,
        &g,
        &JsonNodeLinkOptions {
            edges_key: "links",
            pretty: false,
        },
    )
    .unwrap();
    let compact = String::from_utf8(buf).unwrap();
    assert!(compact.contains("\"links\":["));
    assert_eq!(read_json_nodelink_str(&compact).unwrap(), g);
}

#[test]
fn csv_tsv_rfc4180_quoted_fields_and_roundtrip() {
    let mut g = GraphData::undirected();
    g.edges.push(
        EdgeRecord::weighted("a, b", "c\"d", 2.5)
            .with_attr("note", "line1\nline2, \"quoted\"")
            .with_attr("hops", 4_i64)
            .with_attr("flag", true),
    );
    g.edges
        .push(EdgeRecord::new("plain", "node2").with_attr("note", "simple"));

    let csv = write_csv_string(&g, &CsvOptions::csv()).unwrap();
    let back = read_csv_str(&csv, &CsvOptions::csv()).unwrap();
    assert_eq!(back.edges, g.edges);

    let tsv = write_csv_string(&g, &CsvOptions::tsv()).unwrap();
    let back_tsv = read_csv_str(&tsv, &CsvOptions::tsv()).unwrap();
    assert_eq!(back_tsv.edges, g.edges);

    // Headerless CSV.
    let no_hdr = CsvOptions {
        has_header: false,
        ..CsvOptions::csv()
    };
    let parsed = read_csv_str("u1,v1,3.5,extra\nu2,v2,,\n", &no_hdr).unwrap();
    assert_eq!(parsed.edges.len(), 2);
    assert_eq!(parsed.edges[0].weight, Some(3.5));
    assert_eq!(parsed.edges[0].attrs.get("col_3"), Some(&AttrValue::Str("extra".into())));
    assert_eq!(parsed.edges[1].weight, None);
}

#[test]
fn edgelist_adjlist_pajek_roundtrips() {
    // EdgeList with comments and directed option.
    let el_raw = "# comment\n\na b 1.5 # inline\nb c\n";
    let el = read_edgelist_with_options(el_raw.as_bytes(), EdgeListOptions { directed: true }).unwrap();
    assert!(el.directed);
    assert_eq!(el.edges.len(), 2);
    assert_eq!(el.edges[0].weight, Some(1.5));
    assert_eq!(el.edges[1].weight, None);

    // AdjList undirected deduplicates symmetric rows; isolated nodes preserved.
    let adj_raw = "# adj\n0 1 2\n1 0\n2 0\n3\n";
    let adj = read_adjlist_with_options(adj_raw.as_bytes(), AdjListOptions { directed: false }).unwrap();
    assert_eq!(adj.nodes.len(), 4);
    assert_eq!(adj.edges.len(), 2);
    let adj_written = write_string(Format::AdjList, &adj).unwrap();
    let adj_back = read_str(Format::AdjList, &adj_written).unwrap();
    assert_eq!(adj_back.nodes.len(), 4);
    assert_eq!(adj_back.edges.len(), 2);

    // Pajek directed + undirected + *Arcslist.
    let pajek_raw = "% comment\n*Vertices 3\n1 \"alpha beta\" 0.0 0.0 ellipse\n2 \"gamma\"\n3 \"delta\"\n*Arcs\n1 2 2.5\n2 3\n";
    let paj = read_pajek_str(pajek_raw).unwrap();
    assert!(paj.directed);
    assert_eq!(paj.nodes.len(), 3);
    assert_eq!(paj.nodes[0].id, "alpha beta");
    assert_eq!(paj.edges.len(), 2);
    assert_eq!(paj.edges[0].weight, Some(2.5));
    let paj_out = write_string(Format::Pajek, &paj).unwrap();
    let paj_back = read_pajek_str(&paj_out).unwrap();
    assert_eq!(paj_back, paj);
}

#[test]
fn mtx_coordinate_and_array_variants() {
    // Coordinate symmetric real.
    let sym = "%%MatrixMarket matrix coordinate real symmetric\n% test\n3 3 2\n2 1 1.5\n3 2 2.5\n";
    let g_sym = read_mtx_str(sym).unwrap();
    assert!(!g_sym.directed);
    assert_eq!(g_sym.nodes.len(), 3);
    assert_eq!(g_sym.edges.len(), 2);
    let written = write_string(Format::MatrixMarket, &g_sym).unwrap();
    let back = read_mtx_str(&written).unwrap();
    assert_eq!(back, g_sym);

    // Coordinate skew-symmetric integer.
    let skew = "%%MatrixMarket matrix coordinate integer skew-symmetric\n3 3 1\n2 1 4\n";
    let g_skew = read_mtx_str(skew).unwrap();
    assert!(g_skew.directed);
    assert_eq!(g_skew.edges.len(), 2);
    assert_eq!(g_skew.edges[0].weight, Some(4.0));
    assert_eq!(g_skew.edges[1].weight, Some(-4.0));

    // Array general real (column-major 2x2: [[0, 2.5], [1.5, 0]]).
    let arr = "%%MatrixMarket matrix array real general\n2 2\n0.0\n1.5\n2.5\n0.0\n";
    let g_arr = read_mtx_str(arr).unwrap();
    assert!(g_arr.directed);
    assert_eq!(g_arr.edges.len(), 2);
    assert_eq!(g_arr.edges[0].source, "1");
    assert_eq!(g_arr.edges[0].target, "0");
    assert_eq!(g_arr.edges[0].weight, Some(1.5));
    assert_eq!(g_arr.edges[1].source, "0");
    assert_eq!(g_arr.edges[1].target, "1");
    assert_eq!(g_arr.edges[1].weight, Some(2.5));

    // Array symmetric integer (column-major lower triangle for 2x2: (0,0)=0, (1,0)=3, (1,1)=0).
    let arr_sym = "%%MatrixMarket matrix array integer symmetric\n2 2\n0\n3\n0\n";
    let g_arr_sym = read_mtx_str(arr_sym).unwrap();
    assert!(!g_arr_sym.directed);
    assert_eq!(g_arr_sym.edges.len(), 1);
    assert_eq!(g_arr_sym.edges[0].weight, Some(3.0));
}

#[test]
fn file_read_write_dispatch() {
    let dir = std::env::temp_dir().join(format!("networky_io_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let g = rich_directed_graph();

    for ext in ["graphml", "gexf", "json", "dot"] {
        let path = dir.join(format!("sample.{ext}"));
        write_file(&path, &g).unwrap();
        let back = read_file(&path).unwrap();
        assert_eq!(back.directed, g.directed);
        assert_eq!(back.nodes.len(), g.nodes.len());
        assert_eq!(back.edges.len(), g.edges.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn randomized_roundtrip_invariants_across_formats() {
    // Deterministic xorshift64 PRNG.
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    for trial in 0..25 {
        let directed = trial % 2 == 1;
        let n = 4 + (next_u64() % 18) as usize;
        let mut g = GraphData::new(directed);
        for i in 0..n {
            g.nodes.push(
                NodeRecord::new(format!("v{i}"))
                    .with_attr("rank", i as i64)
                    .with_attr("flag", i % 2 == 0),
            );
        }
        let mut used = BTreeSet::new();
        let target_m = (next_u64() % ((n * 2) as u64 + 1)) as usize;
        for _ in 0..target_m {
            let u = (next_u64() as usize) % n;
            let v = (next_u64() as usize) % n;
            if u == v {
                continue;
            }
            let key = if directed {
                (u, v)
            } else {
                (u.min(v), u.max(v))
            };
            if used.insert(key) {
                let w = ((next_u64() % 100) as f64 + 1.0) / 4.0;
                g.edges.push(
                    EdgeRecord::weighted(format!("v{}", key.0), format!("v{}", key.1), w)
                        .with_attr("tag", format!("e_{}_{}", key.0, key.1)),
                );
            }
        }

        for fmt in [
            Format::GraphMl,
            Format::Gexf,
            Format::JsonNodeLink,
            Format::Dot,
        ] {
            let text = write_string(fmt, &g).unwrap();
            let back = read_str(fmt, &text).unwrap();
            assert_eq!(back.directed, g.directed, "trial {trial} {fmt:?}");
            assert_eq!(back.nodes, g.nodes, "trial {trial} {fmt:?}");
            assert_eq!(back.edges, g.edges, "trial {trial} {fmt:?}");
        }

        // GML & Pajek & MTX preserve topology and weights.
        for fmt in [Format::Gml, Format::Pajek, Format::MatrixMarket] {
            let text = write_string(fmt, &g).unwrap();
            let back = read_str(fmt, &text).unwrap();
            assert_eq!(back.directed, g.directed, "trial {trial} {fmt:?}");
            assert_eq!(back.nodes.len(), g.nodes.len(), "trial {trial} {fmt:?}");
            assert_eq!(back.edges.len(), g.edges.len(), "trial {trial} {fmt:?}");
        }
    }
}
