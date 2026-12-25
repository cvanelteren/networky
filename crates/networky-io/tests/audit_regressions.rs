//! Permanent regression tests for every `networky-io` finding from the adversarial audit.

use networky_io::{
    AttrValue, CsvOptions, EdgeRecord, Format, GraphData, IoError, NodeRecord, read_csv_str,
    read_dot_str, read_gexf_str, read_gml_str, read_graphml_str, read_json_nodelink_str,
    read_mtx_str, read_pajek_str, write_adjlist_string, write_csv_string, write_edgelist_string,
    write_gml_string, write_json_nodelink_string, write_mtx_string, write_pajek_string,
    write_string,
};

fn assert_parse_err<T: std::fmt::Debug>(res: Result<T, IoError>, label: &str) {
    match res {
        Err(IoError::Parse { .. }) => {}
        other => panic!("{label}: expected Err(IoError::Parse), got {other:?}"),
    }
}

// ============================================================================
// HIGH #2: JSON malformed \u escape UTF-8 boundary panic (first & second surrogate)
// ============================================================================

#[test]
fn high2_json_malformed_unicode_escape_multibyte_no_panic() {
    let cases = [
        "\"\\u123é\"",
        "\"\\u1é23\"",
        "\"\\ué123\"",
        "\"\\u1🍒23\"",
        "\"\\u12🍒3\"",
        "\"\\u123🍒\"",
        "\"\\u12\"",
        "\"\\u\"",
        // Second surrogate corrupted with multibyte UTF-8 characters.
        r#"{"nodes":[{"id":"\uD83D\uDE8é"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD83D\uD🍒E80"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD83D\uDE🍒80"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD83D\uDE8🍒0"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD83D\uDE"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD83é\uDE80"}],"edges":[]}"#,
        r#"{"nodes":[{"id":"\uD🍒83D\uDE80"}],"edges":[]}"#,
    ];
    for (i, case) in cases.iter().enumerate() {
        assert_parse_err(read_json_nodelink_str(case), &format!("json_u_case[{i}]"));
    }

    // Valid surrogate pair still decodes cleanly.
    let valid = r#"{"nodes":[{"id":"\uD83D\uDE80"},{"id":"b"}],"links":[{"source":"\uD83D\uDE80","target":"b","weight":-1.6e-3}]}"#;
    let g = read_json_nodelink_str(valid).unwrap();
    assert_eq!(g.nodes[0].id, "🚀");
    assert_eq!(g.edges[0].weight, Some(-0.0016));
}

// ============================================================================
// HIGH #4: Node-link exact integer lexemes & typed ID collision rejection
// ============================================================================

#[test]
fn high4_json_nodelink_preserves_large_integer_lexemes() {
    let raw = r#"{"nodes":[{"id":9223372036854775808},{"id":9223372036854775809},{"id":-9223372036854775809}],"edges":[{"source":9223372036854775808,"target":9223372036854775809}]}"#;
    let g = read_json_nodelink_str(raw).unwrap();
    assert_eq!(g.nodes.len(), 3);
    assert_eq!(g.nodes[0].id, "9223372036854775808");
    assert_eq!(g.nodes[1].id, "9223372036854775809");
    assert_eq!(g.nodes[2].id, "-9223372036854775809");
    assert_eq!(g.edges.len(), 1);
    assert_eq!(g.edges[0].source, "9223372036854775808");
    assert_eq!(g.edges[0].target, "9223372036854775809");
}

#[test]
fn high4_json_nodelink_rejects_heterogeneous_id_collisions() {
    // Exact audit reproducer: mixed.input ("1" vs 1).
    let mixed = r#"{"directed":true,"multigraph":false,"nodes":[{"id":"1"},{"id":1}],"edges":[{"source":"1","target":1}]}"#;
    assert_parse_err(read_json_nodelink_str(mixed), "mixed string/int node IDs");

    // Collision across nodes and edges.
    let node_vs_edge = r#"{"nodes":[{"id":1},{"id":2}],"edges":[{"source":"1","target":2}]}"#;
    assert_parse_err(read_json_nodelink_str(node_vs_edge), "int node vs string edge");

    // Bool vs string collision.
    let bool_vs_str = r#"{"nodes":[{"id":"true"},{"id":true}],"edges":[]}"#;
    assert_parse_err(read_json_nodelink_str(bool_vs_str), "bool vs string ID");

    // Int vs float collision (1 vs 1.0).
    let int_vs_float = r#"{"nodes":[{"id":1},{"id":1.0}],"edges":[]}"#;
    assert_parse_err(read_json_nodelink_str(int_vs_float), "int vs float ID");

    // BigInt vs string collision.
    let bigint_vs_str =
        r#"{"nodes":[{"id":9223372036854775808},{"id":"9223372036854775808"}],"edges":[]}"#;
    assert_parse_err(read_json_nodelink_str(bigint_vs_str), "bigint vs string ID");
}

// ============================================================================
// HIGH #5: Node-link writer preserves multigraphs and edge keys
// ============================================================================

#[test]
fn high5_json_nodelink_multigraph_roundtrip_and_key_synthesis() {
    // Exact audit reproducer: multi.input
    let multi_in = r#"{"directed":true,"multigraph":true,"nodes":[{"id":"a"},{"id":"b"}],"edges":[{"source":"a","target":"b","key":0,"weight":1},{"source":"a","target":"b","key":1,"weight":2}]}"#;
    let g = read_json_nodelink_str(multi_in).unwrap();
    assert!(g.directed);
    assert_eq!(g.edges.len(), 2);

    let out = write_json_nodelink_string(&g).unwrap();
    assert!(out.contains("\"multigraph\": true"), "must emit multigraph=true:\n{out}");
    assert!(out.contains("\"key\": 0"), "must emit key 0:\n{out}");
    assert!(out.contains("\"key\": 1"), "must emit key 1:\n{out}");

    let back = read_json_nodelink_str(&out).unwrap();
    assert_eq!(back.edges.len(), 2);
    assert_eq!(back.edges[0].weight, Some(1.0));
    assert_eq!(back.edges[1].weight, Some(2.0));
    assert_eq!(back.edges[0].attrs.get("key"), Some(&AttrValue::Int(0)));
    assert_eq!(back.edges[1].attrs.get("key"), Some(&AttrValue::Int(1)));

    // Synthesizes distinct keys when GraphData has parallel edges without explicit keys.
    let mut undirected_multi = GraphData::undirected();
    undirected_multi.nodes.push(NodeRecord::new("u"));
    undirected_multi.nodes.push(NodeRecord::new("v"));
    undirected_multi.edges.push(EdgeRecord::weighted("u", "v", 3.0));
    undirected_multi.edges.push(EdgeRecord::weighted("v", "u", 4.0));
    let u_out = write_json_nodelink_string(&undirected_multi).unwrap();
    assert!(u_out.contains("\"multigraph\": true"), "undirected parallel edges:\n{u_out}");
    let u_back = read_json_nodelink_str(&u_out).unwrap();
    assert_eq!(u_back.edges.len(), 2);
    assert_ne!(u_back.edges[0].attrs.get("key"), u_back.edges[1].attrs.get("key"));

    // Directed graph with reciprocal arcs (a->b and b->a) is NOT a multigraph.
    let mut simple_di = GraphData::directed();
    simple_di.edges.push(EdgeRecord::new("a", "b"));
    simple_di.edges.push(EdgeRecord::new("b", "a"));
    let s_out = write_json_nodelink_string(&simple_di).unwrap();
    assert!(s_out.contains("\"multigraph\": false"), "reciprocal arcs are simple:\n{s_out}");
}

// ============================================================================
// HIGH #6: Mixed edge direction in GraphML, GEXF, and Pajek
// ============================================================================

#[test]
fn high6_graphml_per_edge_direction_and_mixed_expansion() {
    // Undirected default with single directed="true" edge -> directed graph.
    let single_override = r#"<graphml><graph edgedefault="undirected"><node id="a"/><node id="b"/><edge source="a" target="b" directed="true"/></graph></graphml>"#;
    let g = read_graphml_str(single_override).unwrap();
    assert!(g.directed, "single directed='true' edge must not become undirected");
    assert_eq!(g.edges.len(), 1);
    assert_eq!((g.edges[0].source.as_str(), g.edges[0].target.as_str()), ("a", "b"));

    // Directed default with single directed="false" edge -> undirected graph.
    let all_undir = r#"<graphml><graph edgedefault="directed"><node id="a"/><node id="b"/><edge source="a" target="b" directed="false"/></graph></graphml>"#;
    let g_u = read_graphml_str(all_undir).unwrap();
    assert!(!g_u.directed);
    assert_eq!(g_u.edges.len(), 1);

    // Mixed GraphML: a->b directed, b--c undirected -> promoted to directed with b->c and c->b.
    let mixed = r#"<graphml><graph edgedefault="undirected"><node id="a"/><node id="b"/><node id="c"/><edge source="a" target="b" directed="true"/><edge source="b" target="c"/></graph></graphml>"#;
    let g_m = read_graphml_str(mixed).unwrap();
    assert!(g_m.directed);
    let pairs: Vec<(&str, &str)> = g_m
        .edges
        .iter()
        .map(|e| (e.source.as_str(), e.target.as_str()))
        .collect();
    assert_eq!(pairs, vec![("a", "b"), ("b", "c"), ("c", "b")]);

    // Invalid directed attribute value is rejected.
    let bad = r#"<graphml><graph edgedefault="undirected"><edge source="a" target="b" directed="maybe"/></graph></graphml>"#;
    assert_parse_err(read_graphml_str(bad), "invalid GraphML edge directed attr");
}

#[test]
fn high6_gexf_per_edge_direction_and_mixed_expansion() {
    // Undirected default with single type="directed" edge -> directed graph.
    let single_override = r#"<gexf><graph defaultedgetype="undirected"><nodes><node id="a"/><node id="b"/></nodes><edges><edge id="0" source="a" target="b" type="directed"/></edges></graph></gexf>"#;
    let g = read_gexf_str(single_override).unwrap();
    assert!(g.directed, "single type='directed' edge must not become undirected");
    assert_eq!(g.edges.len(), 1);

    // Mixed GEXF: directed + undirected/mutual -> promoted to directed with reciprocal arcs.
    let mixed = r#"<gexf><graph defaultedgetype="undirected"><nodes><node id="a"/><node id="b"/><node id="c"/></nodes><edges><edge id="0" source="a" target="b" type="directed"/><edge id="1" source="b" target="c" type="undirected" weight="2.5"/></edges></graph></gexf>"#;
    let g_m = read_gexf_str(mixed).unwrap();
    assert!(g_m.directed);
    let pairs: Vec<(&str, &str, Option<f64>)> = g_m
        .edges
        .iter()
        .map(|e| (e.source.as_str(), e.target.as_str(), e.weight))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("a", "b", None),
            ("b", "c", Some(2.5)),
            ("c", "b", Some(2.5)),
        ]
    );

    // Invalid type attribute value is rejected.
    let bad = r#"<gexf><graph><edges><edge id="0" source="a" target="b" type="bogus"/></edges></graph></gexf>"#;
    assert_parse_err(read_gexf_str(bad), "invalid GEXF edge type attr");
}

#[test]
fn high6_pajek_mixed_arcs_and_edges_preserves_reachability() {
    let mixed = "*Vertices 3\n*Arcs\n1 2\n*Edges\n2 3 5.0\n";
    let g = read_pajek_str(mixed).unwrap();
    assert!(g.directed);
    let pairs: Vec<(&str, &str, Option<f64>)> = g
        .edges
        .iter()
        .map(|e| (e.source.as_str(), e.target.as_str(), e.weight))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("1", "2", None),
            ("2", "3", Some(5.0)),
            ("3", "2", Some(5.0)),
        ]
    );
}

// ============================================================================
// HIGH #7: Duplicate Pajek labels must not collapse distinct vertices
// ============================================================================

#[test]
fn high7_pajek_duplicate_labels_preserve_distinct_vertices() {
    // Exact audit reproducer: duplicate explicit labels "X".
    let dup = "*Vertices 2\n1 \"X\"\n2 \"X\"\n*Edges\n1 2\n";
    let g = read_pajek_str(dup).unwrap();
    assert_eq!(g.nodes.len(), 2);
    assert_ne!(g.nodes[0].id, g.nodes[1].id);
    assert_eq!(g.nodes[0].id, "1");
    assert_eq!(g.nodes[1].id, "2");
    assert_eq!(g.nodes[0].attrs.get("label"), Some(&AttrValue::Str("X".into())));
    assert_eq!(g.nodes[1].attrs.get("label"), Some(&AttrValue::Str("X".into())));
    assert_eq!(g.edges.len(), 1);
    assert_ne!(g.edges[0].source, g.edges[0].target);
    assert_eq!((g.edges[0].source.as_str(), g.edges[0].target.as_str()), ("1", "2"));
    // Must convert cleanly to a simple Network (no self-loop error!).
    let (net, _) = g.to_network().unwrap();
    assert_eq!(net.node_count(), 2);
    assert_eq!(net.edge_count(), 1);

    // Explicit label colliding with an implicitly created numeric vertex ID.
    let implicit_collision = "*Vertices 2\n1 \"2\"\n*Edges\n1 2\n";
    let g2 = read_pajek_str(implicit_collision).unwrap();
    assert_eq!(g2.nodes.len(), 2);
    assert_ne!(g2.nodes[0].id, g2.nodes[1].id);
    assert_ne!(g2.edges[0].source, g2.edges[0].target);
    assert_eq!(g2.nodes[0].attrs.get("label"), Some(&AttrValue::Str("2".into())));
}

// ============================================================================
// HIGH #8, MEDIUM #11, MEDIUM #18: DOT subgraphs, scoping, strict, stack depth
// ============================================================================

#[test]
fn high8_dot_subgraph_endpoint_dedup_and_chain_preservation() {
    // Exact reproducer 1: { a -> b; b -> c } -> d must produce 5 arcs (no duplicate b->d).
    let g1 = read_dot_str("digraph { { a -> b; b -> c } -> d }").unwrap();
    let e1: Vec<(&str, &str)> = g1
        .edges
        .iter()
        .map(|e| (e.source.as_str(), e.target.as_str()))
        .collect();
    assert_eq!(e1, vec![("a", "b"), ("b", "c"), ("a", "d"), ("b", "d"), ("c", "d")]);

    // Exact reproducer 2: {{a} -> b} -> c must produce 3 arcs (a->b, a->c, b->c).
    let g2 = read_dot_str("digraph { {{a} -> b} -> c }").unwrap();
    let e2: Vec<(&str, &str)> = g2
        .edges
        .iter()
        .map(|e| (e.source.as_str(), e.target.as_str()))
        .collect();
    assert_eq!(e2, vec![("a", "b"), ("a", "c"), ("b", "c")]);
}

#[test]
fn medium18_dot_scoped_defaults_and_strict_dedup() {
    // Scoped node/edge/graph defaults must not leak out of subgraphs.
    let scoped = r#"
    digraph {
      graph [rankdir=LR];
      node [color=blue];
      edge [style=solid];
      subgraph s {
        graph [rankdir=TB];
        label="sub_only";
        node [color=red];
        edge [style=dashed];
        a -> b;
      }
      c -> d;
    }
    "#;
    let g = read_dot_str(scoped).unwrap();
    assert_eq!(g.graph_attrs.get("rankdir"), Some(&AttrValue::Str("LR".into())));
    assert!(!g.graph_attrs.contains_key("label"));

    let node_color = |id: &str| {
        g.nodes
            .iter()
            .find(|n| n.id == id)
            .and_then(|n| n.attrs.get("color"))
            .cloned()
    };
    assert_eq!(node_color("a"), Some(AttrValue::Str("red".into())));
    assert_eq!(node_color("b"), Some(AttrValue::Str("red".into())));
    assert_eq!(node_color("c"), Some(AttrValue::Str("blue".into())));
    assert_eq!(node_color("d"), Some(AttrValue::Str("blue".into())));
    assert_eq!(g.edges[0].attrs.get("style"), Some(&AttrValue::Str("dashed".into())));
    assert_eq!(g.edges[1].attrs.get("style"), Some(&AttrValue::Str("solid".into())));

    // Exact audit reproducer: strict digraph merges duplicate edge attributes.
    let strict_di = read_dot_str("strict digraph { a -> b; a -> b [weight=2] }").unwrap();
    assert_eq!(strict_di.edges.len(), 1);
    assert_eq!(strict_di.edges[0].source, "a");
    assert_eq!(strict_di.edges[0].target, "b");
    assert_eq!(strict_di.edges[0].weight, Some(2.0));

    // Undirected strict graph treats a--b and b--a as the same edge.
    let strict_un =
        read_dot_str("strict graph { a -- b [color=red]; b -- a [weight=3.5] }").unwrap();
    assert_eq!(strict_un.edges.len(), 1);
    assert_eq!(strict_un.edges[0].weight, Some(3.5));
    assert_eq!(strict_un.edges[0].attrs.get("color"), Some(&AttrValue::Str("red".into())));
}

#[test]
fn medium11_dot_deep_edge_chain_subgraph_no_stack_overflow_on_default_thread() {
    // Run on a default std::thread::spawn stack (same setup that aborted in debug builds).
    let handle = std::thread::spawn(|| {
        let mut s = String::from("digraph {");
        for _ in 0..10_000 {
            s.push_str("a -> {");
        }
        assert_parse_err(read_dot_str(&s), "deep a -> { chain");

        let mut plain = String::from("digraph {");
        for _ in 0..10_000 {
            plain.push('{');
        }
        assert_parse_err(read_dot_str(&plain), "deep plain { nesting");
    });
    handle.join().expect("thread must not overflow stack or panic");
}

// ============================================================================
// MEDIUM #15: Matrix Market duplicate summation & structural validation
// ============================================================================

#[test]
fn medium15_mtx_duplicate_summation_and_structural_validation() {
    // Reader sums repeated symmetric entries (matching SciPy mmread: 3 + 5 = 8).
    let dup_sym = "%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n2 1 3\n2 1 5\n";
    let g = read_mtx_str(dup_sym).unwrap();
    assert!(!g.directed);
    assert_eq!(g.edges.len(), 1);
    assert_eq!(g.edges[0].weight, Some(8.0));

    // Writer sums repeated undirected edge contributions (3 + 4 = 7) instead of dropping.
    let mut multi_undir = GraphData::undirected();
    multi_undir.nodes.push(NodeRecord::new("0"));
    multi_undir.nodes.push(NodeRecord::new("1"));
    multi_undir.edges.push(EdgeRecord::weighted("0", "1", 3.0));
    multi_undir.edges.push(EdgeRecord::weighted("1", "0", 4.0));
    let written = write_mtx_string(&multi_undir).unwrap();
    let back = read_mtx_str(&written).unwrap();
    assert_eq!(back.edges.len(), 1);
    assert_eq!(back.edges[0].weight, Some(7.0));

    // Structural contradictions must be rejected:
    // 1. Non-square symmetric matrix
    let nonsquare_sym = "%%MatrixMarket matrix coordinate real symmetric\n2 3 1\n2 1 3\n";
    assert_parse_err(read_mtx_str(nonsquare_sym), "non-square symmetric MTX");

    // 2. Non-square skew-symmetric matrix
    let nonsquare_skew = "%%MatrixMarket matrix coordinate real skew-symmetric\n2 3 1\n2 1 3\n";
    assert_parse_err(read_mtx_str(nonsquare_skew), "non-square skew-symmetric MTX");

    // 3. Diagonal entry in skew-symmetric matrix
    let skew_diag = "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n1 1 3\n";
    assert_parse_err(read_mtx_str(skew_diag), "skew-symmetric diagonal entry");

    // 4. Extra coordinate entries beyond nnz
    let extra_coord = "%%MatrixMarket matrix coordinate real general\n2 2 0\n2 1 3\n";
    assert_parse_err(read_mtx_str(extra_coord), "extra coordinate row beyond nnz");

    // 5. Extra array entries beyond nrows * ncols
    let extra_array = "%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n5\n";
    assert_parse_err(read_mtx_str(extra_array), "extra array row");
}

// ============================================================================
// MEDIUM #17: GML backslash escaping writer/reader agreement
// ============================================================================

#[test]
fn medium17_gml_backslash_roundtrip_and_literal_readback() {
    for bad_id in [r"c:\new", r"x\", r"a\\b\t\r", r"\"] {
        let mut g = GraphData::undirected();
        g.nodes.push(NodeRecord::new(bad_id));
        g.nodes.push(NodeRecord::new("other"));
        g.edges.push(EdgeRecord::new(bad_id, "other"));

        let gml = write_gml_string(&g).unwrap();
        assert!(gml.contains("&#92;"), "expected &#92; entity for '{bad_id}':\n{gml}");
        let back = read_gml_str(&gml).unwrap();
        assert_eq!(back.nodes[0].id, bad_id);
        assert_eq!(back.edges[0].source, bad_id);
        assert_eq!(back.edges[0].target, "other");
    }

    // Also accepts literal backslashes written by NetworkX without C-escape corruption.
    let nx_gml = "graph [\n  node [\n    id 0\n    label \"c:\\new\"\n  ]\n  node [\n    id 1\n    label \"x\\\"\n  ]\n  edge [\n    source 0\n    target 1\n  ]\n]\n";
    let parsed = read_gml_str(nx_gml).unwrap();
    assert_eq!(parsed.nodes[0].id, r"c:\new");
    assert_eq!(parsed.nodes[1].id, r"x\");
}

// ============================================================================
// MEDIUM #20: Unrepresentable IDs rejected by edgelist, adjlist, and pajek writers
// ============================================================================

#[test]
fn medium20_unrepresentable_ids_rejected_by_list_and_pajek_writers() {
    for bad in ["a#b", "a b", "a\tb", "a\nb", "a\rb", ""] {
        let mut g = GraphData::undirected();
        g.nodes.push(NodeRecord::new(bad));
        g.nodes.push(NodeRecord::new("other"));
        g.edges.push(EdgeRecord::new(bad, "other"));

        assert_parse_err(write_edgelist_string(&g), &format!("edgelist write '{bad:?}'"));
        assert_parse_err(write_adjlist_string(&g), &format!("adjlist write '{bad:?}'"));
    }

    // Pajek allows spaces in quoted labels, but must reject newlines/CRs that would corrupt or collide IDs.
    let mut paj_newline = GraphData::undirected();
    paj_newline.nodes.push(NodeRecord::new("a\nb"));
    paj_newline.nodes.push(NodeRecord::new("a b"));
    paj_newline.edges.push(EdgeRecord::new("a\nb", "a b"));
    assert_parse_err(write_pajek_string(&paj_newline), "pajek write newline ID");

    let mut paj_cr = GraphData::undirected();
    paj_cr.nodes.push(NodeRecord::new("a\rb"));
    assert_parse_err(write_pajek_string(&paj_cr), "pajek write CR ID");
}

// ============================================================================
// LOW #22 & #23: CSV delimiter 255, XML &#0;/duplicate attrs, JSON NaN/Infinity
// ============================================================================

#[test]
fn low22_csv_invalid_delimiter_returns_parse_error_no_panic() {
    let mut g = GraphData::undirected();
    g.edges.push(EdgeRecord::weighted("0", "1", 3.0));

    for bad_delim in [255u8, 0x80, b'"', b'\n', b'\r'] {
        let opts = CsvOptions {
            delimiter: bad_delim,
            ..CsvOptions::csv()
        };
        assert_parse_err(
            write_csv_string(&g, &opts),
            &format!("write_csv_string delim=0x{bad_delim:02x}"),
        );
        assert_parse_err(
            read_csv_str("source,target\n0,1\n", &opts),
            &format!("read_csv_str delim=0x{bad_delim:02x}"),
        );
    }
}

#[test]
fn low23_xml_invalid_chars_and_duplicate_attrs_rejected() {
    let xml_cases = [
        // &#0; in GEXF (exact audit reproducer)
        (
            Format::Gexf,
            r#"<gexf><graph><nodes><node id="&#0;"/></nodes></graph></gexf>"#,
        ),
        // Hex NUL and illegal control chars
        (
            Format::GraphMl,
            r#"<graphml><graph edgedefault="directed"><node id="&#x0;"/></graph></graphml>"#,
        ),
        (
            Format::GraphMl,
            r#"<graphml><graph edgedefault="directed"><node id="&#1;"/></graph></graphml>"#,
        ),
        (
            Format::GraphMl,
            r#"<graphml><graph edgedefault="directed"><node id="&#xFFFE;"/></graph></graphml>"#,
        ),
        // Raw NUL byte in XML document
        (
            Format::GraphMl,
            "<graphml><graph edgedefault=\"directed\"><node id=\"a\0b\"/></graph></graphml>",
        ),
        // Duplicate attributes (exact audit reproducer)
        (
            Format::GraphMl,
            r#"<graphml><graph edgedefault="directed"><node id="a" id="b"/></graph></graphml>"#,
        ),
        (
            Format::Gexf,
            r#"<gexf><graph><nodes><node id="a" label="x" label="y"/></nodes></graph></gexf>"#,
        ),
    ];

    for (i, (fmt, input)) in xml_cases.iter().enumerate() {
        let res = match fmt {
            Format::GraphMl => read_graphml_str(input),
            Format::Gexf => read_gexf_str(input),
            _ => unreachable!(),
        };
        assert_parse_err(res, &format!("xml_case[{i}]"));
    }
}

#[test]
fn low23_json_nodelink_rejects_non_finite_floats() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut g_w = GraphData::directed();
        g_w.edges.push(EdgeRecord::weighted("a", "b", bad));
        assert_parse_err(
            write_json_nodelink_string(&g_w),
            &format!("json non-finite edge weight {bad}"),
        );

        let mut g_node_attr = GraphData::directed();
        g_node_attr
            .nodes
            .push(NodeRecord::new("a").with_attr("score", bad));
        assert_parse_err(
            write_json_nodelink_string(&g_node_attr),
            &format!("json non-finite node attr {bad}"),
        );

        let mut g_graph_attr = GraphData::directed();
        g_graph_attr
            .graph_attrs
            .insert("density".to_owned(), AttrValue::Float(bad));
        assert_parse_err(
            write_string(Format::JsonNodeLink, &g_graph_attr),
            &format!("json non-finite graph attr {bad}"),
        );
    }
}
