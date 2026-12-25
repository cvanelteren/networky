use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufWriter, Read, Write};

use crate::error::IoError;
use crate::model::{
    AttrValue, EdgeRecord, GraphData, NodeRecord, format_f64, parse_inferred_attr,
};

const FMT: &str = "dot";
const MAX_DOT_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
enum DotToken {
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Eq,
    Colon,
    Plus,
    EdgeUndir, // --
    EdgeDir,   // ->
    Ident(String),
    Quoted(String),
    Html(String),
}

fn tokenize_dot(input: &str) -> Result<Vec<(DotToken, usize)>, IoError> {
    let src = input.strip_prefix('\u{feff}').unwrap_or(input);
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            if b == b'\n' {
                line += 1;
            }
            i += 1;
            continue;
        }
        // Line comments: // or #
        if (b == b'/' && i + 1 < len && bytes[i + 1] == b'/') || b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment: /* ... */
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(IoError::parse(FMT, start_line, "unterminated /* */ comment"));
            }
            continue;
        }

        match b {
            b'{' => {
                tokens.push((DotToken::LBrace, line));
                i += 1;
            }
            b'}' => {
                tokens.push((DotToken::RBrace, line));
                i += 1;
            }
            b'[' => {
                tokens.push((DotToken::LBracket, line));
                i += 1;
            }
            b']' => {
                tokens.push((DotToken::RBracket, line));
                i += 1;
            }
            b';' => {
                tokens.push((DotToken::Semi, line));
                i += 1;
            }
            b',' => {
                tokens.push((DotToken::Comma, line));
                i += 1;
            }
            b'=' => {
                tokens.push((DotToken::Eq, line));
                i += 1;
            }
            b':' => {
                tokens.push((DotToken::Colon, line));
                i += 1;
            }
            b'+' => {
                tokens.push((DotToken::Plus, line));
                i += 1;
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'-' => {
                tokens.push((DotToken::EdgeUndir, line));
                i += 2;
            }
            b'-' if i + 1 < len && bytes[i + 1] == b'>' => {
                tokens.push((DotToken::EdgeDir, line));
                i += 2;
            }
            b'"' => {
                let start_line = line;
                i += 1;
                let mut out = String::new();
                let mut closed = false;
                while i < len {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    if c == b'\\' {
                        if i + 1 >= len {
                            return Err(IoError::parse(
                                FMT,
                                start_line,
                                "unterminated escape in DOT quoted string",
                            ));
                        }
                        let next = bytes[i + 1];
                        match next {
                            b'"' => {
                                out.push('"');
                                i += 2;
                            }
                            b'\\' => {
                                out.push('\\');
                                i += 2;
                            }
                            b'n' => {
                                out.push('\n');
                                i += 2;
                            }
                            b'r' => {
                                out.push('\r');
                                i += 2;
                            }
                            b't' => {
                                out.push('\t');
                                i += 2;
                            }
                            b'\n' => {
                                line += 1;
                                i += 2;
                            }
                            b'\r' => {
                                line += 1;
                                i += 2;
                                if i < len && bytes[i] == b'\n' {
                                    i += 1;
                                }
                            }
                            _ => {
                                // Preserve DOT-specific escapes like \l, \N, \G.
                                out.push('\\');
                                let ch = src[i + 1..].chars().next().unwrap();
                                out.push(ch);
                                i += 1 + ch.len_utf8();
                            }
                        }
                        continue;
                    }
                    if c == b'\n' {
                        line += 1;
                    }
                    let ch = src[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
                if !closed {
                    return Err(IoError::parse(FMT, start_line, "unterminated DOT string"));
                }
                tokens.push((DotToken::Quoted(out), start_line));
            }
            b'<' => {
                let start_line = line;
                i += 1;
                let content_start = i;
                let mut depth = 1usize;
                while i < len && depth > 0 {
                    match bytes[i] {
                        b'<' => depth += 1,
                        b'>' => depth -= 1,
                        b'\n' => line += 1,
                        _ => {}
                    }
                    i += 1;
                }
                if depth != 0 {
                    return Err(IoError::parse(
                        FMT,
                        start_line,
                        "unterminated HTML-like DOT string '<...>'",
                    ));
                }
                tokens.push((DotToken::Html(src[content_start..i - 1].to_owned()), start_line));
            }
            b'-' | b'.' | b'0'..=b'9' => {
                let start = i;
                let tok_line = line;
                if b == b'-' {
                    i += 1;
                }
                let mut saw_digit = false;
                while i < len && bytes[i].is_ascii_digit() {
                    saw_digit = true;
                    i += 1;
                }
                if i < len && bytes[i] == b'.' {
                    i += 1;
                    while i < len && bytes[i].is_ascii_digit() {
                        saw_digit = true;
                        i += 1;
                    }
                }
                if !saw_digit {
                    return Err(IoError::parse(
                        FMT,
                        tok_line,
                        format!("unexpected token '{}'", &src[start..i]),
                    ));
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < len && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        return Err(IoError::parse(FMT, tok_line, "invalid numeric exponent"));
                    }
                }
                tokens.push((DotToken::Ident(src[start..i].to_owned()), tok_line));
            }
            _ if b.is_ascii_alphabetic() || b == b'_' || b >= 0x80 => {
                let start = i;
                let tok_line = line;
                while i < len {
                    let c = bytes[i];
                    if c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80 {
                        i += 1;
                    } else {
                        break;
                    }
                }
                tokens.push((DotToken::Ident(src[start..i].to_owned()), tok_line));
            }
            _ => {
                return Err(IoError::parse(
                    FMT,
                    line,
                    format!("unexpected character '{}' in DOT input", b as char),
                ));
            }
        }
    }

    Ok(tokens)
}

struct DotParser {
    tokens: Vec<(DotToken, usize)>,
    pos: usize,
    directed: bool,
    strict: bool,
    data: GraphData,
    seen_nodes: HashMap<String, usize>,
    strict_edge_index: HashMap<(String, String), usize>,
    node_defaults: BTreeMap<String, AttrValue>,
    edge_defaults: BTreeMap<String, AttrValue>,
}

fn extend_unique(
    target: &mut Vec<String>,
    seen: &mut HashSet<String>,
    items: impl IntoIterator<Item = String>,
) {
    for item in items {
        if seen.insert(item.clone()) {
            target.push(item);
        }
    }
}

fn extract_dot_weight(attrs: &BTreeMap<String, AttrValue>) -> Option<f64> {
    attrs.get("weight").and_then(|w_val| match w_val {
        AttrValue::Float(f) => Some(*f),
        AttrValue::Int(i) => Some(*i as f64),
        AttrValue::Str(s) => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()),
        AttrValue::Bool(_) => None,
    })
}

impl DotParser {
    fn current_line(&self) -> usize {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .map_or(1, |(_, l)| *l)
    }

    fn peek(&self) -> Option<&DotToken> {
        self.tokens.get(self.pos).map(|(t, _)| t)
    }

    fn peek_at(&self, offset: usize) -> Option<&DotToken> {
        self.tokens.get(self.pos + offset).map(|(t, _)| t)
    }

    fn parse_id(&mut self) -> Result<(String, bool), IoError> {
        let line = self.current_line();
        let Some((tok, _)) = self.tokens.get(self.pos).cloned() else {
            return Err(IoError::parse(FMT, line, "unexpected EOF expecting DOT identifier"));
        };
        match tok {
            DotToken::Ident(s) => {
                self.pos += 1;
                Ok((s, false))
            }
            DotToken::Html(s) => {
                self.pos += 1;
                Ok((s, true))
            }
            DotToken::Quoted(mut s) => {
                self.pos += 1;
                // DOT supports `"a" + "b"` string concatenation.
                while self.peek() == Some(&DotToken::Plus) {
                    self.pos += 1;
                    match self.tokens.get(self.pos).cloned() {
                        Some((DotToken::Quoted(rhs), _)) => {
                            s.push_str(&rhs);
                            self.pos += 1;
                        }
                        _ => {
                            return Err(IoError::parse(
                                FMT,
                                self.current_line(),
                                "expected quoted string after '+' in DOT",
                            ));
                        }
                    }
                }
                Ok((s, true))
            }
            _ => Err(IoError::parse(FMT, line, "expected DOT identifier")),
        }
    }

    fn parse_node_id(&mut self) -> Result<String, IoError> {
        let (id, _) = self.parse_id()?;
        // Optional `:port[:compass]` suffix.
        if self.peek() == Some(&DotToken::Colon) {
            self.pos += 1;
            let _port = self.parse_id()?;
            if self.peek() == Some(&DotToken::Colon) {
                self.pos += 1;
                let _compass = self.parse_id()?;
            }
        }
        Ok(id)
    }

    fn parse_attr_lists(&mut self) -> Result<BTreeMap<String, AttrValue>, IoError> {
        let mut attrs = BTreeMap::new();
        while self.peek() == Some(&DotToken::LBracket) {
            let open_line = self.current_line();
            self.pos += 1;
            while self.peek() != Some(&DotToken::RBracket) {
                if self.pos >= self.tokens.len() {
                    return Err(IoError::parse(
                        FMT,
                        open_line,
                        "unterminated DOT attribute list '['",
                    ));
                }
                let (key, _) = self.parse_id()?;
                if self.peek() == Some(&DotToken::Eq) {
                    self.pos += 1;
                    let (raw_val, was_quoted) = self.parse_id()?;
                    let val = if was_quoted {
                        AttrValue::Str(raw_val)
                    } else {
                        parse_inferred_attr(&raw_val)
                    };
                    attrs.insert(key, val);
                } else {
                    attrs.insert(key, AttrValue::Bool(true));
                }
                if matches!(self.peek(), Some(DotToken::Comma | DotToken::Semi)) {
                    self.pos += 1;
                }
            }
            self.pos += 1; // ']'
        }
        Ok(attrs)
    }

    fn ensure_node(&mut self, id: &str) -> usize {
        if let Some(&idx) = self.seen_nodes.get(id) {
            idx
        } else {
            let idx = self.data.nodes.len();
            self.seen_nodes.insert(id.to_owned(), idx);
            self.data.nodes.push(NodeRecord {
                id: id.to_owned(),
                attrs: self.node_defaults.clone(),
            });
            idx
        }
    }

    fn parse_stmt_list(&mut self, depth: usize) -> Result<Vec<String>, IoError> {
        if depth > MAX_DOT_DEPTH {
            return Err(IoError::parse(
                FMT,
                self.current_line(),
                "DOT subgraph nesting depth limit exceeded",
            ));
        }
        let open_line = self.current_line();
        if self.peek() != Some(&DotToken::LBrace) {
            return Err(IoError::parse(FMT, open_line, "expected '{'"));
        }
        self.pos += 1;

        let saved_defaults = if depth > 0 {
            Some((self.node_defaults.clone(), self.edge_defaults.clone()))
        } else {
            None
        };

        let mut subgraph_nodes = Vec::new();
        let mut subgraph_seen = HashSet::new();
        while self.peek() != Some(&DotToken::RBrace) {
            if self.pos >= self.tokens.len() {
                return Err(IoError::parse(
                    FMT,
                    open_line,
                    "unterminated '{' block (missing '}')",
                ));
            }
            if self.peek() == Some(&DotToken::Semi) {
                self.pos += 1;
                continue;
            }

            // Check keywords: graph / node / edge attr_stmt, or subgraph
            if let Some(DotToken::Ident(kw)) = self.peek().cloned() {
                let lower = kw.to_ascii_lowercase();
                if matches!(lower.as_str(), "graph" | "node" | "edge")
                    && self.peek_at(1) == Some(&DotToken::LBracket)
                {
                    self.pos += 1;
                    let attrs = self.parse_attr_lists()?;
                    match lower.as_str() {
                        "graph" => {
                            if depth == 0 {
                                for (k, v) in attrs {
                                    self.data.graph_attrs.insert(k, v);
                                }
                            }
                        }
                        "node" => {
                            for (k, v) in attrs {
                                self.node_defaults.insert(k, v);
                            }
                        }
                        "edge" => {
                            for (k, v) in attrs {
                                self.edge_defaults.insert(k, v);
                            }
                        }
                        _ => unreachable!(),
                    }
                    if self.peek() == Some(&DotToken::Semi) {
                        self.pos += 1;
                    }
                    continue;
                }
                if lower == "subgraph" {
                    self.pos += 1;
                    if self.peek() != Some(&DotToken::LBrace) {
                        let _sub_name = self.parse_id()?;
                    }
                    let sub_nodes = self.parse_stmt_list(depth + 1)?;
                    if matches!(self.peek(), Some(DotToken::EdgeDir | DotToken::EdgeUndir)) {
                        let chain_nodes = self.parse_edge_chain(sub_nodes, depth + 1)?;
                        extend_unique(&mut subgraph_nodes, &mut subgraph_seen, chain_nodes);
                    } else {
                        extend_unique(&mut subgraph_nodes, &mut subgraph_seen, sub_nodes);
                    }
                    if self.peek() == Some(&DotToken::Semi) {
                        self.pos += 1;
                    }
                    continue;
                }
            }

            // Anonymous subgraph `{ ... }`
            if self.peek() == Some(&DotToken::LBrace) {
                let sub_nodes = self.parse_stmt_list(depth + 1)?;
                if matches!(self.peek(), Some(DotToken::EdgeDir | DotToken::EdgeUndir)) {
                    let chain_nodes = self.parse_edge_chain(sub_nodes, depth + 1)?;
                    extend_unique(&mut subgraph_nodes, &mut subgraph_seen, chain_nodes);
                } else {
                    extend_unique(&mut subgraph_nodes, &mut subgraph_seen, sub_nodes);
                }
                if self.peek() == Some(&DotToken::Semi) {
                    self.pos += 1;
                }
                continue;
            }

            // Graph/subgraph attribute assignment: `id = id`
            if self.peek_at(1) == Some(&DotToken::Eq) {
                let (key, _) = self.parse_id()?;
                self.pos += 1; // '='
                let (val_str, quoted) = self.parse_id()?;
                if depth == 0 {
                    let val = if quoted {
                        AttrValue::Str(val_str)
                    } else {
                        parse_inferred_attr(&val_str)
                    };
                    self.data.graph_attrs.insert(key, val);
                }
                if self.peek() == Some(&DotToken::Semi) {
                    self.pos += 1;
                }
                continue;
            }

            // Node statement or edge statement.
            let first = self.parse_node_id()?;
            if matches!(self.peek(), Some(DotToken::EdgeDir | DotToken::EdgeUndir)) {
                let chain_nodes = self.parse_edge_chain(vec![first], depth + 1)?;
                extend_unique(&mut subgraph_nodes, &mut subgraph_seen, chain_nodes);
            } else {
                let attrs = self.parse_attr_lists()?;
                let idx = self.ensure_node(&first);
                for (k, v) in attrs {
                    self.data.nodes[idx].attrs.insert(k, v);
                }
                if subgraph_seen.insert(first.clone()) {
                    subgraph_nodes.push(first);
                }
            }

            if self.peek() == Some(&DotToken::Semi) {
                self.pos += 1;
            }
        }

        self.pos += 1; // '}'
        if let Some((saved_node, saved_edge)) = saved_defaults {
            self.node_defaults = saved_node;
            self.edge_defaults = saved_edge;
        }
        Ok(subgraph_nodes)
    }

    fn parse_edge_chain(
        &mut self,
        first_endpoints: Vec<String>,
        depth: usize,
    ) -> Result<Vec<String>, IoError> {
        if depth > MAX_DOT_DEPTH {
            return Err(IoError::parse(
                FMT,
                self.current_line(),
                "DOT subgraph nesting depth limit exceeded",
            ));
        }
        let mut dedup_first = Vec::with_capacity(first_endpoints.len());
        let mut first_seen = HashSet::with_capacity(first_endpoints.len());
        extend_unique(&mut dedup_first, &mut first_seen, first_endpoints);
        let mut chain: Vec<Vec<String>> = vec![dedup_first];

        while matches!(self.peek(), Some(DotToken::EdgeDir | DotToken::EdgeUndir)) {
            let op_line = self.current_line();
            let op = self.peek().cloned().unwrap();
            match (self.directed, op) {
                (true, DotToken::EdgeUndir) => {
                    return Err(IoError::parse(
                        FMT,
                        op_line,
                        "undirected edge '--' is invalid inside a digraph",
                    ));
                }
                (false, DotToken::EdgeDir) => {
                    return Err(IoError::parse(
                        FMT,
                        op_line,
                        "directed edge '->' is invalid inside an undirected graph",
                    ));
                }
                _ => {}
            }
            self.pos += 1;

            let next_group = if self.peek() == Some(&DotToken::LBrace) {
                self.parse_stmt_list(depth + 1)?
            } else if matches!(self.peek(), Some(DotToken::Ident(s)) if s.eq_ignore_ascii_case("subgraph"))
            {
                self.pos += 1;
                if self.peek() != Some(&DotToken::LBrace) {
                    let _ = self.parse_id()?;
                }
                self.parse_stmt_list(depth + 1)?
            } else {
                vec![self.parse_node_id()?]
            };
            chain.push(next_group);
        }

        let explicit_attrs = self.parse_attr_lists()?;
        let explicit_weight = extract_dot_weight(&explicit_attrs);
        let mut combined_attrs = self.edge_defaults.clone();
        for (k, v) in &explicit_attrs {
            combined_attrs.insert(k.clone(), v.clone());
        }
        let combined_weight = extract_dot_weight(&combined_attrs);
        if combined_weight.is_some() {
            combined_attrs.remove("weight");
        }

        let mut all_nodes = Vec::new();
        let mut all_seen = HashSet::new();
        for group in &chain {
            for id in group {
                self.ensure_node(id);
                if all_seen.insert(id.clone()) {
                    all_nodes.push(id.clone());
                }
            }
        }

        for pair in chain.windows(2) {
            for src in &pair[0] {
                for dst in &pair[1] {
                    if self.strict {
                        let key = if self.directed || src <= dst {
                            (src.clone(), dst.clone())
                        } else {
                            (dst.clone(), src.clone())
                        };
                        if let Some(&existing_idx) = self.strict_edge_index.get(&key) {
                            let existing = &mut self.data.edges[existing_idx];
                            if let Some(w) = explicit_weight {
                                existing.weight = Some(w);
                                existing.attrs.remove("weight");
                            }
                            for (k, v) in &explicit_attrs {
                                if k == "weight" && explicit_weight.is_some() {
                                    continue;
                                }
                                existing.attrs.insert(k.clone(), v.clone());
                            }
                        } else {
                            let idx = self.data.edges.len();
                            self.strict_edge_index.insert(key, idx);
                            self.data.edges.push(EdgeRecord {
                                source: src.clone(),
                                target: dst.clone(),
                                weight: combined_weight,
                                attrs: combined_attrs.clone(),
                            });
                        }
                    } else {
                        self.data.edges.push(EdgeRecord {
                            source: src.clone(),
                            target: dst.clone(),
                            weight: combined_weight,
                            attrs: combined_attrs.clone(),
                        });
                    }
                }
            }
        }

        Ok(all_nodes)
    }
}

/// Read a Graphviz DOT (`.dot` / `.gv`) graph from any reader.
pub fn read_dot<R: Read>(mut reader: R) -> Result<GraphData, IoError> {
    let mut input = String::new();
    reader.read_to_string(&mut input)?;
    read_dot_str(&input)
}

/// Read a Graphviz DOT (`.dot` / `.gv`) graph from a string slice.
pub fn read_dot_str(input: &str) -> Result<GraphData, IoError> {
    let tokens = tokenize_dot(input)?;
    if tokens.is_empty() {
        return Err(IoError::parse(FMT, 1, "empty DOT input"));
    }

    let mut pos = 0usize;
    let mut strict = false;
    if let Some((DotToken::Ident(kw), _)) = tokens.get(pos)
        && kw.eq_ignore_ascii_case("strict")
    {
        strict = true;
        pos += 1;
    }

    let directed = match tokens.get(pos) {
        Some((DotToken::Ident(kw), _)) if kw.eq_ignore_ascii_case("digraph") => {
            pos += 1;
            true
        }
        Some((DotToken::Ident(kw), _)) if kw.eq_ignore_ascii_case("graph") => {
            pos += 1;
            false
        }
        Some((_, line)) => {
            return Err(IoError::parse(
                FMT,
                *line,
                "expected 'graph' or 'digraph' header in DOT input",
            ));
        }
        None => {
            return Err(IoError::parse(
                FMT,
                1,
                "unexpected EOF expecting 'graph' or 'digraph'",
            ));
        }
    };

    let mut parser = DotParser {
        tokens,
        pos,
        directed,
        strict,
        data: GraphData::new(directed),
        seen_nodes: HashMap::new(),
        strict_edge_index: HashMap::new(),
        node_defaults: BTreeMap::new(),
        edge_defaults: BTreeMap::new(),
    };

    if parser.peek() != Some(&DotToken::LBrace) {
        let (name, _) = parser.parse_id()?;
        parser.data.name = Some(name);
    }

    parser.parse_stmt_list(0)?;

    if parser.pos < parser.tokens.len() {
        return Err(IoError::parse(
            FMT,
            parser.current_line(),
            "unexpected trailing tokens after DOT graph closing '}'",
        ));
    }

    Ok(parser.data)
}

fn is_dot_keyword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "node" | "edge" | "graph" | "digraph" | "subgraph" | "strict"
    )
}

fn is_bare_dot_ident(s: &str) -> bool {
    if s.is_empty() || is_dot_keyword(s) {
        return false;
    }
    let bytes = s.as_bytes();
    (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn write_dot_id<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    if is_bare_dot_ident(s) {
        out.write_all(s.as_bytes())?;
        return Ok(());
    }
    write_dot_quoted(out, s)
}

fn write_dot_quoted<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    out.write_all(b"\"")?;
    for ch in s.chars() {
        match ch {
            '"' => out.write_all(b"\\\"")?,
            '\\' => out.write_all(b"\\\\")?,
            '\n' => out.write_all(b"\\n")?,
            '\r' => out.write_all(b"\\r")?,
            '\t' => out.write_all(b"\\t")?,
            c => {
                let mut buf = [0u8; 4];
                out.write_all(c.encode_utf8(&mut buf).as_bytes())?;
            }
        }
    }
    out.write_all(b"\"")?;
    Ok(())
}

fn write_dot_attr_val<W: Write>(out: &mut W, val: &AttrValue) -> Result<(), IoError> {
    match val {
        AttrValue::Bool(b) => out.write_all(if *b { b"true" } else { b"false" })?,
        AttrValue::Int(i) => write!(out, "{i}")?,
        AttrValue::Float(f) => out.write_all(format_f64(*f).as_bytes())?,
        AttrValue::Str(s) => write_dot_quoted(out, s)?,
    }
    Ok(())
}

/// Write a [`GraphData`] in canonical Graphviz DOT format.
pub fn write_dot<W: Write>(writer: W, data: &GraphData) -> Result<(), IoError> {
    let mut out = BufWriter::new(writer);

    if data.directed {
        out.write_all(b"digraph ")?;
    } else {
        out.write_all(b"graph ")?;
    }
    if let Some(ref name) = data.name {
        write_dot_id(&mut out, name)?;
        out.write_all(b" ")?;
    }
    out.write_all(b"{\n")?;

    for (k, v) in &data.graph_attrs {
        out.write_all(b"  ")?;
        write_dot_id(&mut out, k)?;
        out.write_all(b"=")?;
        write_dot_attr_val(&mut out, v)?;
        out.write_all(b";\n")?;
    }

    for node in &data.nodes {
        out.write_all(b"  ")?;
        write_dot_id(&mut out, &node.id)?;
        if !node.attrs.is_empty() {
            out.write_all(b" [")?;
            for (i, (k, v)) in node.attrs.iter().enumerate() {
                if i > 0 {
                    out.write_all(b", ")?;
                }
                write_dot_id(&mut out, k)?;
                out.write_all(b"=")?;
                write_dot_attr_val(&mut out, v)?;
            }
            out.write_all(b"]")?;
        }
        out.write_all(b";\n")?;
    }

    let edge_op: &[u8] = if data.directed { b" -> " } else { b" -- " };
    for edge in &data.edges {
        out.write_all(b"  ")?;
        write_dot_id(&mut out, &edge.source)?;
        out.write_all(edge_op)?;
        write_dot_id(&mut out, &edge.target)?;
        let has_attrs = edge.weight.is_some() || !edge.attrs.is_empty();
        if has_attrs {
            out.write_all(b" [")?;
            let mut first = true;
            if let Some(w) = edge.weight {
                out.write_all(b"weight=")?;
                out.write_all(format_f64(w).as_bytes())?;
                first = false;
            }
            for (k, v) in &edge.attrs {
                if k == "weight" && edge.weight.is_some() {
                    continue;
                }
                if !first {
                    out.write_all(b", ")?;
                }
                first = false;
                write_dot_id(&mut out, k)?;
                out.write_all(b"=")?;
                write_dot_attr_val(&mut out, v)?;
            }
            out.write_all(b"]")?;
        }
        out.write_all(b";\n")?;
    }

    out.write_all(b"}\n")?;
    out.flush()?;
    Ok(())
}

/// Serialize a [`GraphData`] to a canonical Graphviz DOT [`String`].
pub fn write_dot_string(data: &GraphData) -> Result<String, IoError> {
    let mut buf = Vec::with_capacity(256 + data.nodes.len() * 32 + data.edges.len() * 32);
    write_dot(&mut buf, data)?;
    Ok(String::from_utf8(buf).expect("dot output is always valid UTF-8"))
}
