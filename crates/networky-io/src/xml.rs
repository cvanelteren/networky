use std::io::Write;

use crate::error::IoError;

const MAX_XML_DEPTH: usize = 256;

/// Minimal DOM element produced by the zero-dependency XML parser.
#[derive(Clone, Debug)]
pub(crate) struct XmlElement {
    pub tag: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<XmlElement>,
    pub text: String,
    pub line: usize,
}

impl XmlElement {
    /// Local tag name without namespace prefix (e.g. `graphml:node` -> `node`).
    #[inline]
    pub fn local_name(&self) -> &str {
        match self.tag.rsplit_once(':') {
            Some((_, local)) => local,
            None => self.tag.as_str(),
        }
    }

    /// Look up an attribute by exact name (or local name fallback).
    #[inline]
    pub fn attr(&self, name: &str) -> Option<&str> {
        for (k, v) in &self.attrs {
            if k == name {
                return Some(v.as_str());
            }
        }
        None
    }
}

/// Returns `true` iff `code` is a valid XML 1.0 character (`[2] Char`).
#[inline]
fn is_valid_xml10_char(code: u32) -> bool {
    matches!(
        code,
        0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
    )
}

/// Unescape XML text or attribute value (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&#...;`).
pub(crate) fn unescape_xml(raw: &str, fmt: &'static str, line: usize) -> Result<String, IoError> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'&' {
            let semi = bytes[i + 1..]
                .iter()
                .position(|&b| b == b';')
                .map(|off| i + 1 + off)
                .ok_or_else(|| {
                    IoError::parse(fmt, line, "unterminated XML entity reference (missing ';')")
                })?;
            let entity = &raw[i + 1..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    let hex = &entity[2..];
                    if hex.is_empty() {
                        return Err(IoError::parse(fmt, line, "empty hexadecimal XML char ref"));
                    }
                    let code = u32::from_str_radix(hex, 16).map_err(|_| {
                        IoError::parse(fmt, line, format!("invalid XML char ref '&{entity};'"))
                    })?;
                    if !is_valid_xml10_char(code) {
                        return Err(IoError::parse(
                            fmt,
                            line,
                            format!("invalid XML 1.0 character reference '&{entity};'"),
                        ));
                    }
                    let ch = char::from_u32(code).ok_or_else(|| {
                        IoError::parse(
                            fmt,
                            line,
                            format!("invalid Unicode scalar in XML char ref '&{entity};'"),
                        )
                    })?;
                    out.push(ch);
                }
                _ if entity.starts_with('#') => {
                    let dec = &entity[1..];
                    if dec.is_empty() {
                        return Err(IoError::parse(fmt, line, "empty decimal XML char ref"));
                    }
                    let code: u32 = dec.parse().map_err(|_| {
                        IoError::parse(fmt, line, format!("invalid XML char ref '&{entity};'"))
                    })?;
                    if !is_valid_xml10_char(code) {
                        return Err(IoError::parse(
                            fmt,
                            line,
                            format!("invalid XML 1.0 character reference '&{entity};'"),
                        ));
                    }
                    let ch = char::from_u32(code).ok_or_else(|| {
                        IoError::parse(
                            fmt,
                            line,
                            format!("invalid Unicode scalar in XML char ref '&{entity};'"),
                        )
                    })?;
                    out.push(ch);
                }
                _ => {
                    return Err(IoError::parse(
                        fmt,
                        line,
                        format!("unknown XML entity '&{entity};'"),
                    ));
                }
            }
            i = semi + 1;
        } else {
            let next_amp = bytes[i..]
                .iter()
                .position(|&b| b == b'&')
                .map(|off| i + off)
                .unwrap_or(len);
            out.push_str(&raw[i..next_amp]);
            i = next_amp;
        }
    }

    Ok(out)
}

/// Write XML-escaped text content directly into a writer without intermediate allocation.
pub(crate) fn write_xml_text<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'&' => Some(b"&amp;"),
            b'<' => Some(b"&lt;"),
            b'>' => Some(b"&gt;"),
            _ => None,
        };
        if let Some(replacement) = esc {
            if i > last {
                out.write_all(&bytes[last..i])?;
            }
            out.write_all(replacement)?;
            last = i + 1;
        }
    }
    if last < bytes.len() {
        out.write_all(&bytes[last..])?;
    }
    Ok(())
}

/// Write an XML-escaped double-quoted attribute value (without surrounding quotes).
pub(crate) fn write_xml_attr<W: Write>(out: &mut W, s: &str) -> Result<(), IoError> {
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'&' => Some(b"&amp;"),
            b'<' => Some(b"&lt;"),
            b'>' => Some(b"&gt;"),
            b'"' => Some(b"&quot;"),
            b'\'' => Some(b"&apos;"),
            b'\n' => Some(b"&#10;"),
            b'\r' => Some(b"&#13;"),
            b'\t' => Some(b"&#9;"),
            _ => None,
        };
        if let Some(replacement) = esc {
            if i > last {
                out.write_all(&bytes[last..i])?;
            }
            out.write_all(replacement)?;
            last = i + 1;
        }
    }
    if last < bytes.len() {
        out.write_all(&bytes[last..])?;
    }
    Ok(())
}

#[inline]
fn is_xml_name_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b':' || b >= 0x80
}

#[inline]
fn is_xml_name_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b':' || b >= 0x80
}

struct XmlParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    fmt: &'static str,
}

impl<'a> XmlParser<'a> {
    fn new(input: &'a str, fmt: &'static str) -> Self {
        let src = input.strip_prefix('\u{feff}').unwrap_or(input);
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            fmt,
        }
    }

    #[inline]
    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn starts_with(&self, pat: &[u8]) -> bool {
        self.bytes[self.pos..].starts_with(pat)
    }

    #[inline]
    fn advance_bytes(&mut self, count: usize) {
        let end = (self.pos + count).min(self.bytes.len());
        for &b in &self.bytes[self.pos..end] {
            if b == b'\n' {
                self.line += 1;
            }
        }
        self.pos = end;
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                if b == b'\n' {
                    self.line += 1;
                }
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_name(&mut self) -> Result<&'a str, IoError> {
        let start = self.pos;
        let first = self
            .peek()
            .ok_or_else(|| IoError::parse(self.fmt, self.line, "unexpected EOF expecting XML name"))?;
        if !is_xml_name_start(first) {
            return Err(IoError::parse(
                self.fmt,
                self.line,
                format!("invalid XML name start '{}'", first as char),
            ));
        }
        self.pos += 1;
        while let Some(b) = self.peek() {
            if is_xml_name_char(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(&self.src[start..self.pos])
    }

    fn skip_until(&mut self, needle: &[u8], kind: &str) -> Result<&'a str, IoError> {
        let start_line = self.line;
        let content_start = self.pos;
        while self.pos + needle.len() <= self.bytes.len() {
            if &self.bytes[self.pos..self.pos + needle.len()] == needle {
                let slice = &self.src[content_start..self.pos];
                self.advance_bytes(needle.len());
                return Ok(slice);
            }
            if self.bytes[self.pos] == b'\n' {
                self.line += 1;
            }
            self.pos += 1;
        }
        Err(IoError::parse(
            self.fmt,
            start_line,
            format!("unterminated XML {kind}"),
        ))
    }

    fn skip_doctype(&mut self) -> Result<(), IoError> {
        let start_line = self.line;
        self.advance_bytes(9); // "<!DOCTYPE"
        let mut depth = 1usize;
        let mut in_quote: Option<u8> = None;
        while let Some(b) = self.peek() {
            if b == b'\n' {
                self.line += 1;
            }
            self.pos += 1;
            if let Some(q) = in_quote {
                if b == q {
                    in_quote = None;
                }
            } else {
                match b {
                    b'"' | b'\'' => in_quote = Some(b),
                    b'<' => depth += 1,
                    b'>' => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }
        }
        Err(IoError::parse(
            self.fmt,
            start_line,
            "unterminated XML DOCTYPE declaration",
        ))
    }

    fn parse_attr_value(&mut self) -> Result<String, IoError> {
        let quote_line = self.line;
        let quote = self.peek().ok_or_else(|| {
            IoError::parse(self.fmt, quote_line, "unexpected EOF expecting attribute quote")
        })?;
        if quote != b'"' && quote != b'\'' {
            return Err(IoError::parse(
                self.fmt,
                quote_line,
                "expected quoted XML attribute value",
            ));
        }
        self.pos += 1;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == quote {
                let raw = &self.src[start..self.pos];
                self.pos += 1;
                return unescape_xml(raw, self.fmt, quote_line);
            }
            if b == b'<' {
                return Err(IoError::parse(
                    self.fmt,
                    self.line,
                    "unescaped '<' inside XML attribute value",
                ));
            }
            if b == b'\n' {
                self.line += 1;
            }
            self.pos += 1;
        }
        Err(IoError::parse(
            self.fmt,
            quote_line,
            "unterminated XML attribute value",
        ))
    }

    fn parse_document(&mut self) -> Result<XmlElement, IoError> {
        let mut stack: Vec<XmlElement> = Vec::new();
        let mut root: Option<XmlElement> = None;

        while !self.eof() {
            if self.peek() == Some(b'<') {
                if self.starts_with(b"<!--") {
                    self.advance_bytes(4);
                    self.skip_until(b"-->", "comment")?;
                } else if self.starts_with(b"<?") {
                    self.advance_bytes(2);
                    self.skip_until(b"?>", "processing instruction")?;
                } else if self.starts_with(b"<![CDATA[") {
                    let cdata_line = self.line;
                    self.advance_bytes(9);
                    let content = self.skip_until(b"]]>", "CDATA section")?;
                    if let Some(top) = stack.last_mut() {
                        top.text.push_str(content);
                    } else {
                        return Err(IoError::parse(
                            self.fmt,
                            cdata_line,
                            "CDATA section outside root XML element",
                        ));
                    }
                } else if self.starts_with(b"<!DOCTYPE") || self.starts_with(b"<!doctype") {
                    self.skip_doctype()?;
                } else if self.starts_with(b"</") {
                    let close_line = self.line;
                    self.advance_bytes(2);
                    let close_name = self.parse_name()?;
                    self.skip_ws();
                    if self.peek() != Some(b'>') {
                        return Err(IoError::parse(
                            self.fmt,
                            self.line,
                            format!("expected '>' to close </{close_name}>"),
                        ));
                    }
                    self.pos += 1;

                    let elem = stack.pop().ok_or_else(|| {
                        IoError::parse(
                            self.fmt,
                            close_line,
                            format!("unexpected closing tag </{close_name}>"),
                        )
                    })?;
                    if elem.tag != close_name {
                        return Err(IoError::parse(
                            self.fmt,
                            close_line,
                            format!(
                                "mismatched closing tag </{close_name}>; expected </{}>",
                                elem.tag
                            ),
                        ));
                    }
                    if let Some(parent) = stack.last_mut() {
                        parent.children.push(elem);
                    } else if root.is_none() {
                        root = Some(elem);
                    } else {
                        return Err(IoError::parse(
                            self.fmt,
                            close_line,
                            "multiple root XML elements",
                        ));
                    }
                } else {
                    // Opening or self-closing tag.
                    let tag_line = self.line;
                    self.pos += 1; // '<'
                    if stack.len() >= MAX_XML_DEPTH {
                        return Err(IoError::parse(
                            self.fmt,
                            tag_line,
                            "XML nesting depth exceeds maximum limit",
                        ));
                    }
                    if stack.is_empty() && root.is_some() {
                        return Err(IoError::parse(
                            self.fmt,
                            tag_line,
                            "unexpected content after root XML element",
                        ));
                    }
                    let tag = self.parse_name()?.to_owned();
                    let mut attrs = Vec::new();
                    let mut self_closing = false;

                    loop {
                        self.skip_ws();
                        match self.peek() {
                            Some(b'>') => {
                                self.pos += 1;
                                break;
                            }
                            Some(b'/') => {
                                self.pos += 1;
                                if self.peek() != Some(b'>') {
                                    return Err(IoError::parse(
                                        self.fmt,
                                        self.line,
                                        format!("expected '/>' in tag <{tag}>"),
                                    ));
                                }
                                self.pos += 1;
                                self_closing = true;
                                break;
                            }
                            Some(_) => {
                                let attr_name = self.parse_name()?.to_owned();
                                self.skip_ws();
                                if self.peek() != Some(b'=') {
                                    return Err(IoError::parse(
                                        self.fmt,
                                        self.line,
                                        format!("expected '=' after attribute '{attr_name}'"),
                                    ));
                                }
                                self.pos += 1;
                                self.skip_ws();
                                let attr_val = self.parse_attr_value()?;
                                if attrs.iter().any(|(existing, _)| existing == &attr_name) {
                                    return Err(IoError::parse(
                                        self.fmt,
                                        self.line,
                                        format!(
                                            "duplicate XML attribute '{attr_name}' on element <{tag}>"
                                        ),
                                    ));
                                }
                                attrs.push((attr_name, attr_val));
                            }
                            None => {
                                return Err(IoError::parse(
                                    self.fmt,
                                    tag_line,
                                    format!("unterminated opening tag <{tag}>"),
                                ));
                            }
                        }
                    }

                    let elem = XmlElement {
                        tag,
                        attrs,
                        children: Vec::new(),
                        text: String::new(),
                        line: tag_line,
                    };

                    if self_closing {
                        if let Some(parent) = stack.last_mut() {
                            parent.children.push(elem);
                        } else if root.is_none() {
                            root = Some(elem);
                        } else {
                            return Err(IoError::parse(
                                self.fmt,
                                tag_line,
                                "multiple root XML elements",
                            ));
                        }
                    } else {
                        stack.push(elem);
                    }
                }
            } else {
                // Text node.
                let text_line = self.line;
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b == b'<' {
                        break;
                    }
                    if b == b'\n' {
                        self.line += 1;
                    }
                    self.pos += 1;
                }
                let raw = &self.src[start..self.pos];
                if let Some(top) = stack.last_mut() {
                    if !raw.is_empty() {
                        // Fast path: skip inter-element indentation whitespace when no text has
                        // been accumulated yet (huge speedup on pretty-printed GraphML/GEXF).
                        if top.text.is_empty() && raw.bytes().all(|b| b.is_ascii_whitespace()) {
                            continue;
                        }
                        if raw.as_bytes().contains(&b'&') {
                            let decoded = unescape_xml(raw, self.fmt, text_line)?;
                            top.text.push_str(&decoded);
                        } else {
                            top.text.push_str(raw);
                        }
                    }
                } else if !raw.trim().is_empty() {
                    return Err(IoError::parse(
                        self.fmt,
                        text_line,
                        "unexpected character data outside root XML element",
                    ));
                }
            }
        }

        if let Some(unclosed) = stack.last() {
            return Err(IoError::parse(
                self.fmt,
                unclosed.line,
                format!("unclosed XML tag <{}>", unclosed.tag),
            ));
        }

        root.ok_or_else(|| IoError::parse(self.fmt, 1, "empty XML document"))
    }
}

/// Parse an XML string into its root [`XmlElement`].
pub(crate) fn parse_xml(input: &str, fmt: &'static str) -> Result<XmlElement, IoError> {
    let mut parser = XmlParser::new(input, fmt);
    let mut line = 1usize;
    for ch in parser.src.chars() {
        if ch == '\n' {
            line += 1;
        }
        if !is_valid_xml10_char(ch as u32) {
            return Err(IoError::parse(
                fmt,
                line,
                format!("invalid XML 1.0 character U+{:04X}", ch as u32),
            ));
        }
    }
    parser.parse_document()
}
