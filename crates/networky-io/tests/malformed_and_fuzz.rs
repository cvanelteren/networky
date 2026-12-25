use networky_io::{
    CsvOptions, EdgeRecord, Format, GraphData, IoError, NodeRecord, read_csv_str, read_dot_str,
    read_edgelist_str, read_gexf_str, read_gml_str, read_graphml_str, read_json_nodelink_str,
    read_mtx_str, read_pajek_str, read_str, write_string,
};

fn assert_parse_err<T: std::fmt::Debug>(res: Result<T, IoError>, ctx: &str) {
    match res {
        Err(IoError::Parse { format, message, .. }) => {
            assert!(!format.is_empty(), "{ctx}: empty format name");
            assert!(!message.is_empty(), "{ctx}: empty parse error message");
        }
        other => panic!("{ctx}: expected Err(IoError::Parse), got {other:?}"),
    }
}

#[test]
fn truncated_structured_inputs_never_panic_and_return_parse_error() {
    let mut g = GraphData::directed();
    g.name = Some("trunc_test".into());
    g.nodes.push(NodeRecord::new("a").with_attr("k", 1_i64));
    g.nodes.push(NodeRecord::new("b").with_attr("k", 2_i64));
    g.edges.push(EdgeRecord::weighted("a", "b", 1.5).with_attr("tag", "x"));

    // Structured formats with explicit closing delimiters / declared counts MUST reject every
    // strict non-empty prefix with Err(IoError::Parse).
    let strict_formats = [
        Format::GraphMl,
        Format::Gexf,
        Format::Gml,
        Format::Dot,
        Format::JsonNodeLink,
    ];

    for fmt in strict_formats {
        let full = write_string(fmt, &g).unwrap();
        let trimmed = full.trim_end();
        for (byte_idx, _) in trimmed.char_indices() {
            let prefix = &trimmed[..byte_idx];
            assert_parse_err(
                read_str(fmt, prefix),
                &format!("truncated {fmt:?} at byte {byte_idx}"),
            );
        }
    }

    // MatrixMarket: every prefix before the final numeric token on the last entry line must fail.
    let mtx_full = write_string(Format::MatrixMarket, &g).unwrap();
    let mtx_last_space = mtx_full.trim_end().rfind(' ').unwrap();
    for (byte_idx, _) in mtx_full[..=mtx_last_space].char_indices() {
        assert_parse_err(
            read_str(Format::MatrixMarket, &mtx_full[..byte_idx]),
            &format!("truncated MatrixMarket at byte {byte_idx}"),
        );
    }

    // All other formats must also never panic on any truncated prefix.
    for fmt in [
        Format::EdgeList,
        Format::Csv,
        Format::Tsv,
        Format::AdjList,
        Format::Pajek,
        Format::MatrixMarket,
    ] {
        let full = write_string(fmt, &g).unwrap();
        for (byte_idx, _) in full.char_indices() {
            let _ = read_str(fmt, &full[..byte_idx]);
        }
    }
}

#[test]
fn malformed_xml_graphml_and_gexf() {
    let bad_graphml = [
        "",
        "not xml",
        "<wrong/>",
        "<graphml></graphml>",
        "<graphml><graph></graph></graphml>", // missing edgedefault
        "<graphml><graph edgedefault=\"bogus\"/></graphml>",
        "<graphml><graph edgedefault=\"directed\"><node/></graph></graphml>", // missing id
        "<graphml><graph edgedefault=\"directed\"><edge source=\"a\"/></graph></graphml>",
        "<graphml><graph edgedefault=\"directed\"><!-- unclosed",
        "<graphml><graph edgedefault=\"directed\"><node id=\"a\"><data key=\"x\"><![CDATA[unclosed",
        "<graphml><graph edgedefault=\"directed\"><node id=\"a\"></edge></graph></graphml>",
        "<graphml><graph edgedefault=\"directed\"><node id=\"a&bogus;\"/></graph></graphml>",
        "<graphml><graph edgedefault=\"directed\"><node id=\"&#99999999;\"/></graph></graphml>",
        "<graphml><key id=\"k\" for=\"node\" attr.name=\"n\" attr.type=\"int\"/><graph edgedefault=\"directed\"><node id=\"a\"><data key=\"k\">notanint</data></node></graph></graphml>",
    ];
    for (i, case) in bad_graphml.iter().enumerate() {
        assert_parse_err(read_graphml_str(case), &format!("bad_graphml[{i}]"));
    }

    // Deep nesting bomb must return Parse error, never stack overflow.
    let deep_xml = format!(
        "{}{}",
        "<a>".repeat(400),
        "</a>".repeat(400)
    );
    assert_parse_err(read_graphml_str(&deep_xml), "deep_xml");

    let bad_gexf = [
        "<graphml/>",
        "<gexf/>",
        "<gexf><graph defaultedgetype=\"invalid\"/></gexf>",
        "<gexf><graph><edges><edge source=\"a\" target=\"b\" weight=\"NaN\"/></edges></graph></gexf>",
        "<gexf><graph><attributes class=\"weird\"/></graph></gexf>",
        "<gexf><graph><nodes><node label=\"no_id\"/></nodes></graph></gexf>",
    ];
    for (i, case) in bad_gexf.iter().enumerate() {
        assert_parse_err(read_gexf_str(case), &format!("bad_gexf[{i}]"));
    }
}

#[test]
fn malformed_json_nodelink() {
    let bad_json = [
        "",
        "[]",
        "{}",
        "{\"nodes\": []}",
        "{\"nodes\": [], \"edges\": [],}", // trailing comma
        "{\"directed\": \"yes\", \"nodes\": [], \"edges\": []}",
        "{\"nodes\": [{\"id\": 01}], \"edges\": []}", // leading zero
        "{\"nodes\": [{\"id\": \"a\\q\"}], \"edges\": []}", // invalid escape
        "{\"nodes\": [{\"id\": \"\\uD800\"}], \"edges\": []}", // lone surrogate
        "{\"nodes\": [{\"id\": \"\\uDC00\"}], \"edges\": []}", // lone low surrogate
        "{\"nodes\": [{\"id\": \"unterminated",
        "{\"nodes\": [], \"edges\": []} trailing",
        "{\"nodes\": [{\"id\": \"a\"}], \"edges\": [{\"source\": \"a\"}]}", // missing target
        "{\"nodes\": [{\"id\": \"a\u{0001}\"}], \"edges\": []}", // control char
    ];
    for (i, case) in bad_json.iter().enumerate() {
        assert_parse_err(read_json_nodelink_str(case), &format!("bad_json[{i}]"));
    }

    // Deep nesting bomb.
    let deep_json = format!("{}{}", "[".repeat(400), "]".repeat(400));
    assert_parse_err(read_json_nodelink_str(&deep_json), "deep_json");
}

#[test]
fn malformed_gml_dot_mtx_pajek_csv_edgelist() {
    // GML
    let bad_gml = [
        "",
        "graph [",
        "graph [ directed 2 ]",
        "graph [ node [ label \"no id\" ] ]",
        "graph [ edge [ source 0 ] ]",
        "graph [ node [ id 1.2.3 ] ]",
        "graph [ node [ id 1 label \"unterminated ] ]",
        "creator 1",
    ];
    for (i, case) in bad_gml.iter().enumerate() {
        assert_parse_err(read_gml_str(case), &format!("bad_gml[{i}]"));
    }
    let deep_gml = format!(
        "graph [ {} {} ]",
        "a [ ".repeat(300),
        "] ".repeat(300)
    );
    assert_parse_err(read_gml_str(&deep_gml), "deep_gml");

    // DOT
    let bad_dot = [
        "",
        "graph { a -> b; }",
        "digraph { a -- b; }",
        "graph { a -- b",
        "graph { /* unclosed comment",
        "graph { a [label=\"unclosed]; }",
        "graph { a [label=<unclosed]; }",
        "graph { a -- b; } extra",
        "notagraph { a -- b; }",
    ];
    for (i, case) in bad_dot.iter().enumerate() {
        assert_parse_err(read_dot_str(case), &format!("bad_dot[{i}]"));
    }

    // MTX
    let bad_mtx = [
        "",
        "bad header",
        "%%MatrixMarket matrix coordinate complex general\n2 2 0\n",
        "%%MatrixMarket matrix array pattern general\n2 2\n",
        "%%MatrixMarket matrix coordinate real symmetric\n2 2 2\n1 1 1.0\n", // truncated
        "%%MatrixMarket matrix coordinate real general\n2 2 1\n0 1 1.0\n", // 0-based
        "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1.0\n", // OOB
        "%%MatrixMarket matrix coordinate real general\n999999999 999999999 0\n", // OOM bomb
        "%%MatrixMarket matrix array real general\n2 2\n1.0\n2.0\n", // truncated array
    ];
    for (i, case) in bad_mtx.iter().enumerate() {
        assert_parse_err(read_mtx_str(case), &format!("bad_mtx[{i}]"));
    }

    // Pajek
    let bad_pajek = [
        "1 2\n",
        "*Vertices 2\n0 \"zero\"\n",
        "*Vertices 2\n1 \"a\"\n2 \"b\"\n*Edges\n1 3\n",
        "*Vertices 2\n1 \"unterminated\n",
        "*Vertices 999999999\n*Edges\n",
        "*Vertices 2\n*UnknownSection\n",
    ];
    for (i, case) in bad_pajek.iter().enumerate() {
        assert_parse_err(read_pajek_str(case), &format!("bad_pajek[{i}]"));
    }

    // CSV
    let bad_csv = [
        "source,target\n\"unterminated,b\n",
        "source,target\n\"a\"extra,b\n",
        "source,target\na,b,c\n",
        "source,target,weight\na,b,NaN\n",
        "source,target\na\"b,c\n",
        "only_one_col\na\n",
    ];
    for (i, case) in bad_csv.iter().enumerate() {
        assert_parse_err(read_csv_str(case, &CsvOptions::csv()), &format!("bad_csv[{i}]"));
    }

    // EdgeList
    let bad_el = ["only_one\n", "a b c d\n", "a b not_a_num\n", "a b inf\n"];
    for (i, case) in bad_el.iter().enumerate() {
        assert_parse_err(read_edgelist_str(case), &format!("bad_el[{i}]"));
    }
}

#[test]
fn deterministic_mutation_fuzz_zero_panics() {
    let mut g = GraphData::directed();
    g.nodes.push(NodeRecord::new("a").with_attr("x", 1_i64));
    g.nodes.push(NodeRecord::new("b").with_attr("y", "hello"));
    g.edges.push(EdgeRecord::weighted("a", "b", 2.5));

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

    let mut seed: u64 = 0xDEAD_BEEF_1337_4242;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for fmt in formats {
        let base = write_string(fmt, &g).unwrap();
        let base_bytes = base.as_bytes();
        for _ in 0..200 {
            let mut mutated = base_bytes.to_vec();
            if !mutated.is_empty() {
                let ops = (rand() % 4) + 1;
                for _ in 0..ops {
                    let idx = (rand() as usize) % mutated.len();
                    match rand() % 3 {
                        0 => mutated[idx] = (rand() & 0x7F) as u8,
                        1 => {
                            mutated.remove(idx);
                            if mutated.is_empty() {
                                break;
                            }
                        }
                        _ => mutated.insert(idx, b"<>\"'[]{}=:;,&#\\\n"[(rand() as usize) % 16]),
                    }
                }
            }
            if let Ok(s) = std::str::from_utf8(&mutated) {
                let _ = read_str(fmt, s);
            }
        }
    }
}
