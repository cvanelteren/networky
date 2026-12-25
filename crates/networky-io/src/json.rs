use std::collections::BTreeMap;
use std::io::Write;

use crate::error::IoError;
use crate::model::format_f64_with_decimal;

const FMT: &str = "json";
const MAX_JSON_DEPTH: usize = 256;

/// Zero-dependency RFC 8259 JSON value tree with deterministic sorted object keys.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    /// Exact decimal lexeme for integers outside `i64` range (e.g. `u64` / big integers).
    BigInt(String),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        let src = input.strip_prefix('\u{feff}').unwrap_or(input);
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'\n' => {
                    self.pos += 1;
                    self.line += 1;
                }
                _ => break,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        if depth > MAX_JSON_DEPTH {
            return Err(IoError::parse(
                FMT,
                self.line,
                "JSON nesting depth limit exceeded",
            ));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| IoError::parse(FMT, self.line, "unexpected EOF expecting JSON value"))?;
        match b {
            b'n' => self.parse_null(),
            b't' => self.parse_true(),
            b'f' => self.parse_false(),
            b'"' => self.parse_string().map(JsonValue::Str),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(IoError::parse(
                FMT,
                self.line,
                format!("unexpected character '{}' in JSON", b as char),
            )),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, IoError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(IoError::parse(FMT, self.line, "invalid JSON literal (expected 'null')"))
        }
    }

    fn parse_true(&mut self) -> Result<JsonValue, IoError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else {
            Err(IoError::parse(FMT, self.line, "invalid JSON literal (expected 'true')"))
        }
    }

    fn parse_false(&mut self) -> Result<JsonValue, IoError> {
        if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(IoError::parse(FMT, self.line, "invalid JSON literal (expected 'false')"))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, IoError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(IoError::parse(
                FMT,
                self.line,
                "truncated \\uXXXX Unicode escape in JSON string",
            ));
        }
        let mut val: u16 = 0;
        for i in 0..4 {
            let b = self.bytes[self.pos + i];
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(IoError::parse(
                        FMT,
                        self.line,
                        "invalid hex digit in \\uXXXX escape",
                    ));
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, IoError> {
        let start_line = self.line;
        if self.peek() != Some(b'"') {
            return Err(IoError::parse(FMT, start_line, "expected '\"' to start JSON string"));
        }
        self.pos += 1;
        let mut out = String::new();

        while self.pos < self.bytes.len() {
            // Fast path: scan unescaped ASCII/UTF-8 bytes until `"` or `\` or control char.
            let chunk_start = self.pos;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > chunk_start {
                out.push_str(&self.src[chunk_start..self.pos]);
            }
            if self.pos >= self.bytes.len() {
                return Err(IoError::parse(FMT, start_line, "unterminated JSON string"));
            }
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(IoError::parse(
                    FMT,
                    self.line,
                    "unescaped control character inside JSON string",
                ));
            }
            // Escape sequence (`\`).
            self.pos += 1;
            let esc = self.peek().ok_or_else(|| {
                IoError::parse(FMT, start_line, "unterminated escape in JSON string")
            })?;
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let first = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&first) {
                        // Expect low surrogate `\uDC00..=\uDFFF`.
                        if !self.bytes[self.pos..].starts_with(b"\\u") {
                            return Err(IoError::parse(
                                FMT,
                                self.line,
                                "unpaired high UTF-16 surrogate in JSON string",
                            ));
                        }
                        self.pos += 2;
                        let second = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&second) {
                            return Err(IoError::parse(
                                FMT,
                                self.line,
                                "invalid low UTF-16 surrogate in JSON string",
                            ));
                        }
                        let cp = 0x10000
                            + (((u32::from(first) - 0xD800) << 10)
                                | (u32::from(second) - 0xDC00));
                        let ch = char::from_u32(cp).ok_or_else(|| {
                            IoError::parse(FMT, self.line, "invalid Unicode surrogate pair")
                        })?;
                        out.push(ch);
                    } else if (0xDC00..=0xDFFF).contains(&first) {
                        return Err(IoError::parse(
                            FMT,
                            self.line,
                            "unexpected lone low UTF-16 surrogate in JSON string",
                        ));
                    } else {
                        let ch = char::from_u32(u32::from(first)).ok_or_else(|| {
                            IoError::parse(FMT, self.line, "invalid Unicode code point")
                        })?;
                        out.push(ch);
                    }
                }
                other => {
                    return Err(IoError::parse(
                        FMT,
                        self.line,
                        format!("invalid JSON escape '\\{}'", other as char),
                    ));
                }
            }
        }

        Err(IoError::parse(FMT, start_line, "unterminated JSON string"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, IoError> {
        let start = self.pos;
        let line = self.line;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(IoError::parse(
                        FMT,
                        line,
                        "leading zeros are not allowed in JSON numbers",
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(IoError::parse(FMT, line, "invalid JSON number"));
            }
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(IoError::parse(
                    FMT,
                    line,
                    "expected digit after decimal point in JSON number",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(IoError::parse(
                    FMT,
                    line,
                    "expected digit in JSON number exponent",
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(i) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(i));
            }
            return Ok(JsonValue::BigInt(slice.to_owned()));
        }
        let f: f64 = slice
            .parse()
            .map_err(|_| IoError::parse(FMT, line, format!("invalid JSON number '{slice}'")))?;
        if !f.is_finite() {
            return Err(IoError::parse(
                FMT,
                line,
                format!("non-finite JSON number '{slice}'"),
            ));
        }
        Ok(JsonValue::Float(if f == 0.0 { 0.0 } else { f }))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        let open_line = self.line;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                Some(other) => {
                    return Err(IoError::parse(
                        FMT,
                        self.line,
                        format!("expected ',' or ']' in JSON array, found '{}'", other as char),
                    ));
                }
                None => {
                    return Err(IoError::parse(FMT, open_line, "unterminated JSON array"));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, IoError> {
        let open_line = self.line;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(IoError::parse(
                    FMT,
                    self.line,
                    "expected string key in JSON object",
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(IoError::parse(
                    FMT,
                    self.line,
                    "expected ':' after JSON object key",
                ));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                Some(other) => {
                    return Err(IoError::parse(
                        FMT,
                        self.line,
                        format!("expected ',' or '}}' in JSON object, found '{}'", other as char),
                    ));
                }
                None => {
                    return Err(IoError::parse(FMT, open_line, "unterminated JSON object"));
                }
            }
        }
    }
}

/// Parse an RFC 8259 JSON string into a [`JsonValue`].
pub(crate) fn parse_json(input: &str) -> Result<JsonValue, IoError> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(IoError::parse(
            FMT,
            parser.line,
            "unexpected trailing characters after JSON value",
        ));
    }
    Ok(val)
}

/// Write a JSON-escaped double-quoted string directly into a writer.
pub(crate) fn write_json_string<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    out.write_all(b"\"")?;
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            0x08 => Some(b"\\b"),
            0x0C => Some(b"\\f"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            c if c < 0x20 => {
                if i > last {
                    out.write_all(&bytes[last..i])?;
                }
                write!(out, "\\u{c:04x}")?;
                last = i + 1;
                None
            }
            _ => None,
        };
        if let Some(rep) = esc {
            if i > last {
                out.write_all(&bytes[last..i])?;
            }
            out.write_all(rep)?;
            last = i + 1;
        }
    }
    if last < bytes.len() {
        out.write_all(&bytes[last..])?;
    }
    out.write_all(b"\"")?;
    Ok(())
}

/// Serialize a [`JsonValue`] deterministically (pretty-printed if `pretty` is true).
pub(crate) fn write_json_value<W: Write>(
    out: &mut W,
    val: &JsonValue,
    pretty: bool,
    indent: usize,
) -> Result<(), IoError> {
    match val {
        JsonValue::Null => out.write_all(b"null")?,
        JsonValue::Bool(b) => out.write_all(if *b { b"true" } else { b"false" })?,
        JsonValue::Int(i) => write!(out, "{i}")?,
        JsonValue::BigInt(raw) => out.write_all(raw.as_bytes())?,
        JsonValue::Float(f) => {
            if !f.is_finite() {
                return Err(IoError::parse(
                    FMT,
                    0,
                    format!("non-finite float '{f}' is not valid JSON"),
                ));
            }
            out.write_all(format_f64_with_decimal(*f).as_bytes())?;
        }
        JsonValue::Str(s) => write_json_string(out, s)?,
        JsonValue::Array(arr) => {
            if arr.is_empty() {
                out.write_all(b"[]")?;
                return Ok(());
            }
            out.write_all(b"[")?;
            if pretty {
                out.write_all(b"\n")?;
            }
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                    if pretty {
                        out.write_all(b"\n")?;
                    }
                }
                if pretty {
                    write_indent(out, indent + 2)?;
                }
                write_json_value(out, item, pretty, indent + 2)?;
            }
            if pretty {
                out.write_all(b"\n")?;
                write_indent(out, indent)?;
            }
            out.write_all(b"]")?;
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.write_all(b"{}")?;
                return Ok(());
            }
            out.write_all(b"{")?;
            if pretty {
                out.write_all(b"\n")?;
            }
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.write_all(b",")?;
                    if pretty {
                        out.write_all(b"\n")?;
                    }
                }
                if pretty {
                    write_indent(out, indent + 2)?;
                }
                write_json_string(out, k)?;
                if pretty {
                    out.write_all(b": ")?;
                } else {
                    out.write_all(b":")?;
                }
                write_json_value(out, v, pretty, indent + 2)?;
            }
            if pretty {
                out.write_all(b"\n")?;
                write_indent(out, indent)?;
            }
            out.write_all(b"}")?;
        }
    }
    Ok(())
}

fn write_indent<W: Write>(out: &mut W, spaces: usize) -> Result<(), IoError> {
    const BLANKS: &[u8; 32] = b"                                ";
    let mut rem = spaces;
    while rem > 0 {
        let chunk = rem.min(BLANKS.len());
        out.write_all(&BLANKS[..chunk])?;
        rem -= chunk;
    }
    Ok(())
}

/// Serialize a [`JsonValue`] to a compact JSON [`String`].
pub(crate) fn json_to_compact_string(val: &JsonValue) -> String {
    let mut buf = Vec::new();
    let _ = write_json_value(&mut buf, val, false, 0);
    String::from_utf8(buf).expect("json output is always valid UTF-8")
}
