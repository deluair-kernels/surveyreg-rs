//! Minimal, strict RFC 8259 JSON parser and serializer using only `std`.

use crate::error::{Result, SurveyError};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// A dynamically typed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// JSON finite floating-point number.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key ordering.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON string into a [`JsonValue`].
    pub fn parse(input: &str) -> Result<Self> {
        let mut parser = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(SurveyError::ParseError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Serializes this [`JsonValue`] to compact JSON text.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this [`JsonValue`] to pretty-printed JSON text.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    /// Returns `Some(f64)` if the value is a number.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns `Some(bool)` if the value is a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `Some(&str)` if the value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns `Some(&[JsonValue])` if the value is an array.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Returns `Some(&BTreeMap<String, JsonValue>)` if the value is an object.
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(o) => Some(o),
            _ => None,
        }
    }

    /// Looks up a field on a JSON object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|o| o.get(key))
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(v) => write_json_number(*v, out),
            Self::String(s) => write_json_string(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_json_string(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null | Self::Bool(_) | Self::Number(_) | Self::String(_) => {
                self.write_compact(out);
            }
            Self::Array(arr) => {
                if arr.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (idx, item) in arr.iter().enumerate() {
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                    if idx + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (idx, (k, v)) in map.iter().enumerate() {
                    push_indent(out, indent + 2);
                    write_json_string(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if idx + 1 < map.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
        }
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn write_json_number(v: f64, out: &mut String) {
    if !v.is_finite() {
        out.push_str("null");
    } else if v == 0.0 {
        out.push('0');
    } else {
        let _ = write!(out, "{v}");
    }
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            SurveyError::ParseError(format!("unexpected end of input at byte {}", self.pos))
        })?;
        match b {
            b'n' => self.parse_null(),
            b't' | b'f' => self.parse_bool(),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(SurveyError::ParseError(format!(
                "unexpected byte '{}' at position {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(SurveyError::ParseError(format!(
                "expected 'null' at byte {}",
                self.pos
            )))
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(SurveyError::ParseError(format!(
                "expected boolean at byte {}",
                self.pos
            )))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(SurveyError::ParseError(format!(
                    "invalid number at byte {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SurveyError::ParseError(format!(
                    "invalid decimal number at byte {start}"
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SurveyError::ParseError(format!(
                    "invalid exponent in number at byte {start}"
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SurveyError::ParseError("non-UTF8 number token".into()))?;
        let num: f64 = s
            .parse()
            .map_err(|e| SurveyError::ParseError(format!("failed parsing number '{s}': {e}")))?;
        if !num.is_finite() {
            return Err(SurveyError::InvalidValue(format!(
                "non-finite JSON number '{s}'"
            )));
        }
        Ok(JsonValue::Number(num))
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.next() != Some(b'"') {
            return Err(SurveyError::ParseError(format!(
                "expected '\"' at byte {}",
                self.pos
            )));
        }
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next().ok_or_else(|| {
                        SurveyError::ParseError("unterminated escape sequence".into())
                    })?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(SurveyError::ParseError(
                                        "invalid UTF-16 surrogate pair".into(),
                                    ));
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(SurveyError::ParseError(
                                        "invalid low UTF-16 surrogate".into(),
                                    ));
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                let ch = char::from_u32(combined).ok_or_else(|| {
                                    SurveyError::ParseError("invalid Unicode scalar".into())
                                })?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                    SurveyError::ParseError("invalid Unicode scalar".into())
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(SurveyError::ParseError(format!(
                                "invalid escape '\\{}'",
                                other as char
                            )));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(SurveyError::ParseError(
                        "unescaped control character in JSON string".into(),
                    ));
                }
                first => {
                    if first < 0x80 {
                        out.push(first as char);
                    } else {
                        let start = self.pos - 1;
                        let width = utf8_char_width(first)?;
                        let end = start + width;
                        let slice = self.bytes.get(start..end).ok_or_else(|| {
                            SurveyError::ParseError("truncated UTF-8 sequence in string".into())
                        })?;
                        let s = std::str::from_utf8(slice).map_err(|_| {
                            SurveyError::ParseError("invalid UTF-8 sequence in string".into())
                        })?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
        }
        Err(SurveyError::ParseError(
            "unterminated JSON string literal".into(),
        ))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| SurveyError::ParseError("truncated \\uXXXX escape".into()))?;
        self.pos += 4;
        let s = std::str::from_utf8(slice)
            .map_err(|_| SurveyError::ParseError("invalid \\uXXXX hex digits".into()))?;
        u16::from_str_radix(s, 16)
            .map_err(|_| SurveyError::ParseError(format!("invalid hex escape '\\u{s}'")))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => {
                    return Err(SurveyError::ParseError(format!(
                        "expected ',' or ']' in array at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err(SurveyError::ParseError(format!(
                    "expected ':' after key '{key}' at byte {}",
                    self.pos
                )));
            }
            let val = self.parse_value()?;
            if map.insert(key, val).is_some() {
                return Err(SurveyError::ParseError("duplicate JSON key".into()));
            }
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => {
                    return Err(SurveyError::ParseError(format!(
                        "expected ',' or '}}' in object at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

fn utf8_char_width(first: u8) -> Result<usize> {
    if first & 0xE0 == 0xC0 {
        Ok(2)
    } else if first & 0xF0 == 0xE0 {
        Ok(3)
    } else if first & 0xF8 == 0xF0 {
        Ok(4)
    } else {
        Err(SurveyError::ParseError("invalid UTF-8 leading byte".into()))
    }
}
