// SPDX-License-Identifier: Apache-2.0

//! Strictly read-only SQL-subset query engine directly over [`LogStore`].
//!
//! Zero external dependencies (no SQLite): supports `SELECT [DISTINCT]`, `FROM entries|sessions|turns`,
//! `WHERE` (`=`, `!=`, `<>`, `>`, `>=`, `<`, `<=`, `LIKE`, `ILIKE`, `CONTAINS`, `IN`, `IS [NOT] NULL`,
//! `AND`, `OR`, `NOT`, parentheses), `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `OFFSET`, and
//! aggregates (`COUNT(*)`, `COUNT([DISTINCT] col)`, `SUM`, `MIN`, `MAX`, `AVG`).
//!
//! Always honors tombstones (forgotten entries), redactions (`[REDACTED]`), TTL expiry, and
//! `--project` pinning. Rejects all mutating statements (`INSERT`, `UPDATE`, `DELETE`, `DROP`, etc.).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::log::{format_iso_ms, now_unix_ms, parse_time_ms, parse_until_ms, LogStore, SqlEntryRow};

/// Execution options for [`execute_sql`] / [`LogStore::sql`].
#[derive(Debug, Clone)]
pub struct SqlOptions {
    /// Pin query visibility to one project (rows from other projects are invisible before `WHERE`).
    pub project: Option<String>,
    /// Optional explicit wall-clock timestamp in Unix ms (defaults to system clock).
    pub as_of_ms: Option<u64>,
    /// Optional query-time TTL window in days.
    pub ttl_days: Option<u64>,
    /// Whether superseded entries/sessions remain queryable (with `superseded = true` and `superseded_by` populated).
    /// Defaults to `true` so analytical & provenance queries can inspect superseded history.
    pub include_superseded: bool,
    /// Optional hard cap on returned rows (applied if query omits `LIMIT` or specifies a higher limit).
    pub max_rows: Option<usize>,
}

impl Default for SqlOptions {
    fn default() -> Self {
        Self {
            project: None,
            as_of_ms: None,
            ttl_days: None,
            include_superseded: true,
            max_rows: None,
        }
    }
}

/// Tabular result returned by [`execute_sql`] / [`LogStore::sql`].
#[derive(Debug, Clone)]
pub struct SqlResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub rows_scanned: usize,
    pub truncated: bool,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Table {
    Entries,
    Sessions,
    Turns,
}

impl Table {
    fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "entries" | "entry" => Ok(Self::Entries),
            "sessions" | "session" => Ok(Self::Sessions),
            "turns" | "turn" => Ok(Self::Turns),
            other => Err(Error::InvalidInput(format!(
                "unknown table {other:?} (available tables: entries, sessions, turns)"
            ))),
        }
    }

    fn default_columns(self) -> &'static [&'static str] {
        match self {
            Self::Entries => &[
                "id",
                "session",
                "project",
                "repo",
                "author",
                "agent",
                "tags",
                "seq",
                "ts",
                "logged_at",
                "turns",
                "superseded",
                "superseded_by",
                "redacted",
            ],
            Self::Sessions => &[
                "session",
                "project",
                "repo",
                "author",
                "agent",
                "tags",
                "entries",
                "turns",
                "first_ms",
                "last_ms",
                "started_at",
                "last_at",
                "superseded",
                "superseded_by",
            ],
            Self::Turns => &[
                "id",
                "session",
                "project",
                "repo",
                "author",
                "agent",
                "tags",
                "seq",
                "turn",
                "role",
                "text",
                "chars",
                "ts",
                "logged_at",
                "superseded",
                "superseded_by",
            ],
        }
    }

    fn resolve_col(self, col: &str) -> Result<&'static str> {
        let low = col.to_ascii_lowercase();
        let canonical = match (self, low.as_str()) {
            (Self::Entries, "id") => "id",
            (Self::Entries, "session") => "session",
            (Self::Entries, "project") => "project",
            (Self::Entries, "repo") => "repo",
            (Self::Entries, "author") => "author",
            (Self::Entries, "agent") => "agent",
            (Self::Entries, "tags") => "tags",
            (Self::Entries, "seq") => "seq",
            (Self::Entries, "ts" | "at_ms") => "ts",
            (Self::Entries, "logged_at" | "at") => "logged_at",
            (Self::Entries, "turns") => "turns",
            (Self::Entries, "superseded") => "superseded",
            (Self::Entries, "superseded_by") => "superseded_by",
            (Self::Entries, "supersedes") => "supersedes",
            (Self::Entries, "redacted") => "redacted",

            (Self::Sessions, "session" | "id") => "session",
            (Self::Sessions, "project") => "project",
            (Self::Sessions, "repo") => "repo",
            (Self::Sessions, "author") => "author",
            (Self::Sessions, "agent") => "agent",
            (Self::Sessions, "tags") => "tags",
            (Self::Sessions, "entries") => "entries",
            (Self::Sessions, "turns") => "turns",
            (Self::Sessions, "first_ms" | "started_ms") => "first_ms",
            (Self::Sessions, "last_ms" | "ts" | "at_ms") => "last_ms",
            (Self::Sessions, "started_at") => "started_at",
            (Self::Sessions, "last_at" | "logged_at") => "last_at",
            (Self::Sessions, "superseded") => "superseded",
            (Self::Sessions, "superseded_by") => "superseded_by",

            (Self::Turns, "id" | "entry_id") => "id",
            (Self::Turns, "session") => "session",
            (Self::Turns, "project") => "project",
            (Self::Turns, "repo") => "repo",
            (Self::Turns, "author") => "author",
            (Self::Turns, "agent") => "agent",
            (Self::Turns, "tags") => "tags",
            (Self::Turns, "seq") => "seq",
            (Self::Turns, "turn" | "turn_idx") => "turn",
            (Self::Turns, "role") => "role",
            (Self::Turns, "text") => "text",
            (Self::Turns, "chars" | "len") => "chars",
            (Self::Turns, "ts" | "at_ms") => "ts",
            (Self::Turns, "logged_at" | "at") => "logged_at",
            (Self::Turns, "superseded") => "superseded",
            (Self::Turns, "superseded_by") => "superseded_by",
            _ => {
                return Err(Error::InvalidInput(format!(
                    "unknown column {col:?} on table {:?} (valid: {})",
                    self.name(),
                    self.default_columns().join(", ")
                )));
            }
        };
        Ok(canonical)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Entries => "entries",
            Self::Sessions => "sessions",
            Self::Turns => "turns",
        }
    }

    fn is_turn_only_col(canonical: &str) -> bool {
        matches!(canonical, "turn" | "role" | "text" | "chars")
    }

    fn is_timestamp_col(canonical: &str) -> bool {
        matches!(canonical, "ts" | "first_ms" | "last_ms")
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SqlVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<String>),
}

impl SqlVal {
    fn to_json(&self) -> Value {
        match self {
            SqlVal::Null => Value::Null,
            SqlVal::Bool(b) => json!(b),
            SqlVal::Int(n) => json!(n),
            SqlVal::Float(f) => json!(f),
            SqlVal::Text(s) => json!(s),
            SqlVal::List(v) => json!(v),
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            SqlVal::Int(n) => Some(*n as f64),
            SqlVal::Float(f) => Some(*f),
            SqlVal::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn group_key(&self) -> String {
        match self {
            SqlVal::Null => "\0N".into(),
            SqlVal::Bool(b) => format!("\0B:{b}"),
            SqlVal::Int(n) => format!("\0I:{n}"),
            SqlVal::Float(f) => format!("\0F:{:016x}", f.to_bits()),
            SqlVal::Text(s) => format!("\0T:{s}"),
            SqlVal::List(v) => format!("\0L:{}", v.join("\x1f")),
        }
    }

    fn cmp_order(&self, other: &Self) -> Ordering {
        match (self, other) {
            (SqlVal::Null, SqlVal::Null) => Ordering::Equal,
            (SqlVal::Null, _) => Ordering::Less,
            (_, SqlVal::Null) => Ordering::Greater,
            (SqlVal::Int(a), SqlVal::Int(b)) => a.cmp(b),
            (SqlVal::Float(a), SqlVal::Float(b)) => a.total_cmp(b),
            (SqlVal::Int(a), SqlVal::Float(b)) => (*a as f64).total_cmp(b),
            (SqlVal::Float(a), SqlVal::Int(b)) => a.total_cmp(&(*b as f64)),
            (SqlVal::Bool(a), SqlVal::Bool(b)) => a.cmp(b),
            (SqlVal::Text(a), SqlVal::Text(b)) => a.cmp(b),
            (SqlVal::List(a), SqlVal::List(b)) => a.cmp(b),
            (a, b) => a.group_key().cmp(&b.group_key()),
        }
    }
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Star,
    Comma,
    LParen,
    RParen,
    Semi,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

fn tokenize_sql(sql: &str) -> Result<Vec<Tok>> {
    let bytes = sql.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment `-- ...`
        if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < n {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(Error::InvalidInput("unterminated SQL block comment".into()));
            }
            continue;
        }
        match b {
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            b'=' => {
                out.push(Tok::Eq);
                i += 1;
                if i < n && bytes[i] == b'=' {
                    i += 1; // allow ==
                }
            }
            b'!' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Tok::Ne);
                    i += 2;
                } else {
                    return Err(Error::InvalidInput("unexpected '!' in SQL (use != or NOT)".into()));
                }
            }
            b'<' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Tok::Le);
                    i += 2;
                } else if i + 1 < n && bytes[i + 1] == b'>' {
                    out.push(Tok::Ne);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            b'\'' => {
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < n {
                    let ch = sql[i..].chars().next().unwrap();
                    if ch == '\'' {
                        i += 1;
                        if i < n && bytes[i] == b'\'' {
                            s.push('\'');
                            i += 1;
                        } else {
                            closed = true;
                            break;
                        }
                    } else if ch == '\\' && i + 1 < n {
                        i += 1;
                        let next_ch = sql[i..].chars().next().unwrap();
                        match next_ch {
                            'n' => s.push('\n'),
                            'r' => s.push('\r'),
                            't' => s.push('\t'),
                            other => s.push(other),
                        }
                        i += next_ch.len_utf8();
                    } else {
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(Error::InvalidInput("unterminated SQL string literal".into()));
                }
                out.push(Tok::Str(s));
            }
            b'"' | b'`' => {
                let q = b;
                i += 1;
                let start = i;
                while i < n && bytes[i] != q {
                    i += 1;
                }
                if i >= n {
                    return Err(Error::InvalidInput("unterminated quoted identifier".into()));
                }
                out.push(Tok::Ident(sql[start..i].to_owned()));
                i += 1;
            }
            b'0'..=b'9' | b'-' if b.is_ascii_digit() || (i + 1 < n && bytes[i + 1].is_ascii_digit()) => {
                let start = i;
                if b == b'-' {
                    i += 1;
                }
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let mut is_float = false;
                if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1;
                    while i < n && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let raw = &sql[start..i];
                if is_float {
                    let f: f64 = raw
                        .parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid float literal: {raw}")))?;
                    out.push(Tok::Float(f));
                } else {
                    let v: i64 = raw
                        .parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid integer literal: {raw}")))?;
                    out.push(Tok::Int(v));
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Tok::Ident(sql[start..i].to_owned()));
            }
            _ => {
                let ch = sql[i..].chars().next().unwrap_or('?');
                return Err(Error::InvalidInput(format!("unexpected character {ch:?} in SQL")));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// AST & Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AggFn {
    CountStar,
    Count,
    CountDistinct,
    Sum,
    Min,
    Max,
    Avg,
}

#[derive(Debug, Clone)]
enum SelectExpr {
    Star,
    Column(String),
    Agg {
        func: AggFn,
        col: Option<String>,
    },
}

#[derive(Debug, Clone)]
struct SelectItem {
    expr: SelectExpr,
    alias: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
enum Expr {
    Or(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    IsNull {
        col: String,
        negated: bool,
    },
    InList {
        col: String,
        vals: Vec<SqlVal>,
        negated: bool,
    },
    Like {
        col: String,
        pattern: String,
        negated: bool,
    },
    Contains {
        col: String,
        needle: String,
        negated: bool,
    },
    Cmp {
        col: String,
        op: CmpOp,
        val: SqlVal,
    },
    /// Aggregate comparison used inside `HAVING` (e.g. `HAVING COUNT(*) > 2`).
    AggCmp {
        func: AggFn,
        col: Option<String>,
        op: CmpOp,
        val: SqlVal,
    },
    /// Bare boolean column predicate (e.g. `WHERE superseded` or `WHERE NOT redacted`).
    BoolCol(String),
}

#[derive(Debug, Clone)]
enum OrderTarget {
    Name(String),
    Agg { func: AggFn, col: Option<String> },
    Index(usize),
}

#[derive(Debug, Clone)]
struct OrderItem {
    target: OrderTarget,
    desc: bool,
}

#[derive(Debug, Clone)]
struct SelectStmt {
    distinct: bool,
    items: Vec<SelectItem>,
    table: Table,
    where_clause: Option<Expr>,
    group_by: Vec<String>,
    having: Option<Expr>,
    order_by: Vec<OrderItem>,
    limit: Option<usize>,
    offset: usize,
}

const FORBIDDEN_VERBS: &[&str] = &[
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "REPLACE", "ATTACH",
    "DETACH", "PRAGMA", "VACUUM", "GRANT", "REVOKE", "MERGE", "UPSERT", "EXEC", "CALL", "COPY",
    "LOAD", "SET",
];

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(s)) if s.eq_ignore_ascii_case(kw))
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.peek_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<()> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "expected SQL keyword {kw}, found {:?}",
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<String> {
        match self.next() {
            Some(Tok::Ident(s)) => Ok(s),
            other => Err(Error::InvalidInput(format!(
                "expected {what}, found {other:?}"
            ))),
        }
    }

    fn parse_stmt(&mut self) -> Result<SelectStmt> {
        match self.peek() {
            None => return Err(Error::InvalidInput("empty SQL query".into())),
            Some(Tok::Ident(first)) => {
                let up = first.to_ascii_uppercase();
                if FORBIDDEN_VERBS.contains(&up.as_str()) {
                    return Err(Error::InvalidInput(format!(
                        "read-only SQL engine: {up} statements are not allowed (only SELECT is permitted)"
                    )));
                }
                if up != "SELECT" {
                    return Err(Error::InvalidInput(format!(
                        "read-only SQL engine: query must start with SELECT, found {first:?}"
                    )));
                }
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "read-only SQL engine: expected SELECT, found {other:?}"
                )));
            }
        }
        self.pos += 1; // consume SELECT

        let distinct = self.eat_kw("DISTINCT");
        let items = self.parse_select_list()?;
        self.expect_kw("FROM")?;
        let table_name = self.expect_ident("table name")?;
        let table = Table::parse(&table_name)?;

        let where_clause = if self.eat_kw("WHERE") {
            Some(self.parse_expr()?)
        } else {
            None
        };

        let mut group_by = Vec::new();
        if self.eat_kw("GROUP") {
            self.expect_kw("BY")?;
            loop {
                group_by.push(self.expect_ident("GROUP BY column")?);
                if matches!(self.peek(), Some(Tok::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        let having = if self.eat_kw("HAVING") {
            Some(self.parse_expr()?)
        } else {
            None
        };

        let mut order_by = Vec::new();
        if self.eat_kw("ORDER") {
            self.expect_kw("BY")?;
            loop {
                let target = self.parse_order_target()?;
                let desc = if self.eat_kw("DESC") {
                    true
                } else {
                    let _ = self.eat_kw("ASC");
                    false
                };
                order_by.push(OrderItem { target, desc });
                if matches!(self.peek(), Some(Tok::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        let limit = if self.eat_kw("LIMIT") {
            match self.next() {
                Some(Tok::Int(n)) if n >= 0 => Some(n as usize),
                other => {
                    return Err(Error::InvalidInput(format!(
                        "LIMIT requires a non-negative integer, found {other:?}"
                    )));
                }
            }
        } else {
            None
        };

        let offset = if self.eat_kw("OFFSET") {
            match self.next() {
                Some(Tok::Int(n)) if n >= 0 => n as usize,
                other => {
                    return Err(Error::InvalidInput(format!(
                        "OFFSET requires a non-negative integer, found {other:?}"
                    )));
                }
            }
        } else {
            0
        };

        // Allow optional trailing semicolon, reject any second statement!
        if matches!(self.peek(), Some(Tok::Semi)) {
            self.pos += 1;
        }
        if let Some(extra) = self.peek() {
            return Err(Error::InvalidInput(format!(
                "unexpected trailing token {extra:?} (multi-statement SQL is not allowed)"
            )));
        }

        Ok(SelectStmt {
            distinct,
            items,
            table,
            where_clause,
            group_by,
            having,
            order_by,
            limit,
            offset,
        })
    }

    fn parse_select_list(&mut self) -> Result<Vec<SelectItem>> {
        let mut items = Vec::new();
        loop {
            let expr = if matches!(self.peek(), Some(Tok::Star)) {
                self.pos += 1;
                SelectExpr::Star
            } else {
                let name = self.expect_ident("column or aggregate")?;
                if matches!(self.peek(), Some(Tok::LParen)) {
                    let (func, col) = self.parse_agg_args(&name)?;
                    SelectExpr::Agg { func, col }
                } else {
                    SelectExpr::Column(name)
                }
            };

            let alias = if self.eat_kw("AS") {
                Some(self.expect_ident("column alias")?)
            } else if matches!(self.peek(), Some(Tok::Ident(s)) if !is_clause_kw(s)) {
                Some(self.expect_ident("column alias")?)
            } else {
                None
            };

            items.push(SelectItem { expr, alias });
            if matches!(self.peek(), Some(Tok::Comma)) {
                self.pos += 1;
            } else {
                break;
            }
        }
        if items.is_empty() {
            return Err(Error::InvalidInput("SELECT list cannot be empty".into()));
        }
        Ok(items)
    }

    fn parse_agg_args(&mut self, name: &str) -> Result<(AggFn, Option<String>)> {
        // Expect `(` already peeked.
        if !matches!(self.next(), Some(Tok::LParen)) {
            return Err(Error::InvalidInput(format!("expected '(' after {name}")));
        }
        let up = name.to_ascii_uppercase();
        let (func, col) = match up.as_str() {
            "COUNT" => {
                if matches!(self.peek(), Some(Tok::Star)) {
                    self.pos += 1;
                    (AggFn::CountStar, None)
                } else if self.eat_kw("DISTINCT") {
                    let c = self.expect_ident("column inside COUNT(DISTINCT ...)")?;
                    (AggFn::CountDistinct, Some(c))
                } else {
                    let c = self.expect_ident("column inside COUNT(...)")?;
                    (AggFn::Count, Some(c))
                }
            }
            "SUM" => (AggFn::Sum, Some(self.expect_ident("column inside SUM(...)")?)),
            "MIN" => (AggFn::Min, Some(self.expect_ident("column inside MIN(...)")?)),
            "MAX" => (AggFn::Max, Some(self.expect_ident("column inside MAX(...)")?)),
            "AVG" => (AggFn::Avg, Some(self.expect_ident("column inside AVG(...)")?)),
            other => {
                return Err(Error::InvalidInput(format!(
                    "unsupported SQL function {other} (supported: COUNT, SUM, MIN, MAX, AVG)"
                )));
            }
        };
        if !matches!(self.next(), Some(Tok::RParen)) {
            return Err(Error::InvalidInput(format!("expected ')' closing {name}(...)")));
        }
        Ok((func, col))
    }

    fn parse_order_target(&mut self) -> Result<OrderTarget> {
        match self.peek() {
            Some(Tok::Int(n)) if *n >= 1 => {
                let idx = *n as usize;
                self.pos += 1;
                Ok(OrderTarget::Index(idx))
            }
            Some(Tok::Ident(_)) => {
                let name = self.expect_ident("ORDER BY target")?;
                if matches!(self.peek(), Some(Tok::LParen)) {
                    let (func, col) = self.parse_agg_args(&name)?;
                    Ok(OrderTarget::Agg { func, col })
                } else {
                    Ok(OrderTarget::Name(name))
                }
            }
            other => Err(Error::InvalidInput(format!(
                "invalid ORDER BY target: {other:?}"
            ))),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_and()?;
        while self.eat_kw("OR") {
            let rhs = self.parse_and()?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr> {
        let mut lhs = self.parse_not()?;
        while self.eat_kw("AND") {
            let rhs = self.parse_not()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr> {
        if self.eat_kw("NOT") {
            Ok(Expr::Not(Box::new(self.parse_not()?)))
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> Result<Expr> {
        if matches!(self.peek(), Some(Tok::LParen)) {
            self.pos += 1;
            let inner = self.parse_expr()?;
            if !matches!(self.next(), Some(Tok::RParen)) {
                return Err(Error::InvalidInput("missing closing ')' in SQL expression".into()));
            }
            return Ok(inner);
        }
        let name = self.expect_ident("column name in predicate")?;

        // Aggregate predicate in HAVING: e.g. `COUNT(*) >= 3`.
        if matches!(self.peek(), Some(Tok::LParen)) {
            let (func, col) = self.parse_agg_args(&name)?;
            let op = self.parse_cmp_op()?;
            let val = self.parse_literal()?;
            return Ok(Expr::AggCmp { func, col, op, val });
        }

        // `col IS [NOT] NULL`
        if self.eat_kw("IS") {
            let negated = self.eat_kw("NOT");
            self.expect_kw("NULL")?;
            return Ok(Expr::IsNull { col: name, negated });
        }

        // `col [NOT] (IN | LIKE | ILIKE | CONTAINS)`
        let negated = self.eat_kw("NOT");
        if self.eat_kw("IN") {
            if !matches!(self.next(), Some(Tok::LParen)) {
                return Err(Error::InvalidInput("expected '(' after IN".into()));
            }
            let mut vals = Vec::new();
            loop {
                vals.push(self.parse_literal()?);
                if matches!(self.peek(), Some(Tok::Comma)) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !matches!(self.next(), Some(Tok::RParen)) {
                return Err(Error::InvalidInput("expected ')' closing IN (...)".into()));
            }
            return Ok(Expr::InList {
                col: name,
                vals,
                negated,
            });
        }
        if self.eat_kw("LIKE") || self.eat_kw("ILIKE") {
            let pattern = match self.parse_literal()? {
                SqlVal::Text(s) => s,
                other => {
                    return Err(Error::InvalidInput(format!(
                        "LIKE requires a string pattern, found {other:?}"
                    )));
                }
            };
            return Ok(Expr::Like {
                col: name,
                pattern,
                negated,
            });
        }
        if self.eat_kw("CONTAINS") {
            let needle = match self.parse_literal()? {
                SqlVal::Text(s) => s,
                SqlVal::Int(n) => n.to_string(),
                other => {
                    return Err(Error::InvalidInput(format!(
                        "CONTAINS requires a string value, found {other:?}"
                    )));
                }
            };
            return Ok(Expr::Contains {
                col: name,
                needle,
                negated,
            });
        }
        if negated {
            return Err(Error::InvalidInput(format!(
                "expected IN, LIKE, or CONTAINS after `{name} NOT`"
            )));
        }

        if let Some(op) = self.try_parse_cmp_op() {
            let val = self.parse_literal()?;
            return Ok(Expr::Cmp { col: name, op, val });
        }

        // Bare boolean column (e.g., `WHERE superseded` or `WHERE redacted`).
        Ok(Expr::BoolCol(name))
    }

    fn try_parse_cmp_op(&mut self) -> Option<CmpOp> {
        let op = match self.peek()? {
            Tok::Eq => CmpOp::Eq,
            Tok::Ne => CmpOp::Ne,
            Tok::Lt => CmpOp::Lt,
            Tok::Le => CmpOp::Le,
            Tok::Gt => CmpOp::Gt,
            Tok::Ge => CmpOp::Ge,
            _ => return None,
        };
        self.pos += 1;
        Some(op)
    }

    fn parse_cmp_op(&mut self) -> Result<CmpOp> {
        self.try_parse_cmp_op().ok_or_else(|| {
            Error::InvalidInput(format!(
                "expected comparison operator (=, !=, <, <=, >, >=), found {:?}",
                self.peek()
            ))
        })
    }

    fn parse_literal(&mut self) -> Result<SqlVal> {
        match self.next() {
            Some(Tok::Str(s)) => Ok(SqlVal::Text(s)),
            Some(Tok::Int(n)) => Ok(SqlVal::Int(n)),
            Some(Tok::Float(f)) => Ok(SqlVal::Float(f)),
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("TRUE") => Ok(SqlVal::Bool(true)),
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("FALSE") => Ok(SqlVal::Bool(false)),
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("NULL") => Ok(SqlVal::Null),
            other => Err(Error::InvalidInput(format!(
                "expected literal value in SQL expression, found {other:?}"
            ))),
        }
    }
}

fn is_clause_kw(s: &str) -> bool {
    matches!(
        s.to_ascii_uppercase().as_str(),
        "FROM" | "WHERE" | "GROUP" | "HAVING" | "ORDER" | "LIMIT" | "OFFSET" | "AS"
    )
}

// ---------------------------------------------------------------------------
// Row representation & evaluation
// ---------------------------------------------------------------------------

struct Row {
    cols: HashMap<&'static str, SqlVal>,
}

impl Row {
    fn get(&self, canonical: &str) -> &SqlVal {
        self.cols.get(canonical).unwrap_or(&SqlVal::Null)
    }
}

fn entry_to_row(r: &SqlEntryRow) -> Row {
    let mut cols = HashMap::with_capacity(16);
    cols.insert("id", SqlVal::Text(r.entry.id.clone()));
    cols.insert("session", SqlVal::Text(r.entry.session.clone()));
    cols.insert("project", SqlVal::Text(r.entry.project.clone()));
    cols.insert(
        "repo",
        match &r.entry.repo {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert(
        "author",
        match &r.entry.author {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert(
        "agent",
        match &r.entry.agent {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert("tags", SqlVal::List(r.entry.tags.clone()));
    cols.insert("seq", SqlVal::Int(r.entry.seq as i64));
    cols.insert("ts", SqlVal::Int(r.entry.at_ms as i64));
    cols.insert("logged_at", SqlVal::Text(format_iso_ms(r.entry.at_ms)));
    cols.insert("turns", SqlVal::Int(r.entry.turns as i64));
    cols.insert("superseded", SqlVal::Bool(r.superseded_by.is_some()));
    cols.insert(
        "superseded_by",
        match &r.superseded_by {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert(
        "supersedes",
        if r.supersedes.is_empty() {
            SqlVal::Null
        } else {
            SqlVal::List(r.supersedes.clone())
        },
    );
    cols.insert("redacted", SqlVal::Bool(r.redacted));
    Row { cols }
}

fn build_session_rows(entries: &[SqlEntryRow]) -> Vec<Row> {
    let mut grouped: BTreeMap<&str, Vec<&SqlEntryRow>> = BTreeMap::new();
    for r in entries {
        grouped.entry(r.entry.session.as_str()).or_default().push(r);
    }
    let mut out = Vec::with_capacity(grouped.len());
    for (sess, list) in grouped {
        let first = list[0];
        let last = *list.last().unwrap();
        let first_ms = list.iter().map(|r| r.entry.at_ms).min().unwrap_or(0);
        let last_ms = list.iter().map(|r| r.entry.at_ms).max().unwrap_or(0);
        let turns: i64 = list.iter().map(|r| r.entry.turns as i64).sum();
        let repo = list
            .iter()
            .rev()
            .find_map(|r| r.entry.repo.clone());
        let author = list
            .iter()
            .rev()
            .find_map(|r| r.entry.author.clone());
        let agent = list
            .iter()
            .rev()
            .find_map(|r| r.entry.agent.clone());
        let mut tags_set: BTreeSet<String> = BTreeSet::new();
        for r in &list {
            for t in &r.entry.tags {
                tags_set.insert(t.clone());
            }
        }
        let superseded_by = if list.iter().all(|r| r.superseded_by.is_some()) {
            last.superseded_by.clone()
        } else {
            None
        };

        let mut cols = HashMap::with_capacity(14);
        cols.insert("session", SqlVal::Text(sess.to_owned()));
        cols.insert("project", SqlVal::Text(first.entry.project.clone()));
        cols.insert("repo", repo.map(SqlVal::Text).unwrap_or(SqlVal::Null));
        cols.insert("author", author.map(SqlVal::Text).unwrap_or(SqlVal::Null));
        cols.insert("agent", agent.map(SqlVal::Text).unwrap_or(SqlVal::Null));
        cols.insert("tags", SqlVal::List(tags_set.into_iter().collect()));
        cols.insert("entries", SqlVal::Int(list.len() as i64));
        cols.insert("turns", SqlVal::Int(turns));
        cols.insert("first_ms", SqlVal::Int(first_ms as i64));
        cols.insert("last_ms", SqlVal::Int(last_ms as i64));
        cols.insert("started_at", SqlVal::Text(format_iso_ms(first_ms)));
        cols.insert("last_at", SqlVal::Text(format_iso_ms(last_ms)));
        cols.insert("superseded", SqlVal::Bool(superseded_by.is_some()));
        cols.insert(
            "superseded_by",
            superseded_by.map(SqlVal::Text).unwrap_or(SqlVal::Null),
        );
        out.push(Row { cols });
    }
    // Default order: newest session first (matches LogStore::sessions).
    out.sort_by(|a, b| {
        b.get("last_ms")
            .cmp_order(a.get("last_ms"))
            .then_with(|| a.get("session").cmp_order(b.get("session")))
    });
    out
}

fn turn_to_row(r: &SqlEntryRow, turn_idx: usize, role: &str, text: &str) -> Row {
    let mut cols = HashMap::with_capacity(16);
    cols.insert("id", SqlVal::Text(r.entry.id.clone()));
    cols.insert("session", SqlVal::Text(r.entry.session.clone()));
    cols.insert("project", SqlVal::Text(r.entry.project.clone()));
    cols.insert(
        "repo",
        match &r.entry.repo {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert(
        "author",
        match &r.entry.author {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert(
        "agent",
        match &r.entry.agent {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    cols.insert("tags", SqlVal::List(r.entry.tags.clone()));
    cols.insert("seq", SqlVal::Int(r.entry.seq as i64));
    cols.insert("turn", SqlVal::Int(turn_idx as i64));
    cols.insert("role", SqlVal::Text(role.to_owned()));
    cols.insert("text", SqlVal::Text(text.to_owned()));
    cols.insert("chars", SqlVal::Int(text.chars().count() as i64));
    cols.insert("ts", SqlVal::Int(r.entry.at_ms as i64));
    cols.insert("logged_at", SqlVal::Text(format_iso_ms(r.entry.at_ms)));
    cols.insert("superseded", SqlVal::Bool(r.superseded_by.is_some()));
    cols.insert(
        "superseded_by",
        match &r.superseded_by {
            Some(s) => SqlVal::Text(s.clone()),
            None => SqlVal::Null,
        },
    );
    Row { cols }
}

fn validate_expr(expr: &Expr, table: Table, allow_agg: bool) -> Result<()> {
    match expr {
        Expr::Or(a, b) | Expr::And(a, b) => {
            validate_expr(a, table, allow_agg)?;
            validate_expr(b, table, allow_agg)
        }
        Expr::Not(inner) => validate_expr(inner, table, allow_agg),
        Expr::IsNull { col, .. }
        | Expr::InList { col, .. }
        | Expr::Like { col, .. }
        | Expr::Contains { col, .. }
        | Expr::Cmp { col, .. }
        | Expr::BoolCol(col) => {
            table.resolve_col(col)?;
            Ok(())
        }
        Expr::AggCmp { col, .. } => {
            if !allow_agg {
                return Err(Error::InvalidInput(
                    "aggregate functions are not allowed in WHERE (use HAVING)".into(),
                ));
            }
            if let Some(c) = col {
                table.resolve_col(c)?;
            }
            Ok(())
        }
    }
}

fn eval_cmp(canonical: &str, lhs: &SqlVal, op: CmpOp, rhs: &SqlVal, now_ms: u64) -> Result<bool> {
    if matches!(lhs, SqlVal::Null) || matches!(rhs, SqlVal::Null) {
        return Ok(false);
    }
    // Smart timestamp literal parsing: e.g. `ts >= '2026-12-01'` or `ts >= '7d'`.
    if Table::is_timestamp_col(canonical) {
        if let (SqlVal::Int(lhs_ms), SqlVal::Text(rhs_str)) = (lhs, rhs) {
            let rhs_ms = match op {
                CmpOp::Le | CmpOp::Gt => parse_until_ms(rhs_str, now_ms)? as i64,
                _ => parse_time_ms(rhs_str, now_ms)? as i64,
            };
            return Ok(apply_ord(lhs_ms.cmp(&rhs_ms), op));
        }
    }
    let ord = match (lhs, rhs) {
        (SqlVal::Int(a), SqlVal::Int(b)) => a.cmp(b),
        (SqlVal::Float(a), SqlVal::Float(b)) => a.total_cmp(b),
        (SqlVal::Int(a), SqlVal::Float(b)) => (*a as f64).total_cmp(b),
        (SqlVal::Float(a), SqlVal::Int(b)) => a.total_cmp(&(*b as f64)),
        (SqlVal::Bool(a), SqlVal::Bool(b)) => a.cmp(b),
        (SqlVal::Bool(a), SqlVal::Int(b)) => i64::from(*a).cmp(b),
        (SqlVal::Text(a), SqlVal::Text(b)) => a.cmp(b),
        (SqlVal::List(a), SqlVal::Text(b)) => a.join(",").cmp(b),
        _ => return Ok(matches!(op, CmpOp::Ne)),
    };
    Ok(apply_ord(ord, op))
}

#[inline]
fn apply_ord(ord: Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::Ne => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::Le => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::Ge => ord != Ordering::Less,
    }
}

/// Case-insensitive SQL `LIKE` matcher (`%` = 0+ chars, `_` = 1 char, `\` = escape).
fn sql_like(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let p_raw: Vec<char> = pattern.to_lowercase().chars().collect();
    let mut p: Vec<(char, bool)> = Vec::with_capacity(p_raw.len()); // (ch, is_literal)
    let mut idx = 0;
    while idx < p_raw.len() {
        if p_raw[idx] == '\\' && idx + 1 < p_raw.len() {
            p.push((p_raw[idx + 1], true));
            idx += 2;
        } else {
            p.push((p_raw[idx], false));
            idx += 1;
        }
    }

    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && !p[pi].1 && p[pi].0 == '%' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if pi < p.len() && ((!p[pi].1 && p[pi].0 == '_') || p[pi].0 == t[ti]) {
            ti += 1;
            pi += 1;
        } else if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && !p[pi].1 && p[pi].0 == '%' {
        pi += 1;
    }
    pi == p.len()
}

fn eval_expr_row(expr: &Expr, table: Table, row: &Row, now_ms: u64) -> Result<bool> {
    match expr {
        Expr::Or(a, b) => Ok(eval_expr_row(a, table, row, now_ms)?
            || eval_expr_row(b, table, row, now_ms)?),
        Expr::And(a, b) => Ok(eval_expr_row(a, table, row, now_ms)?
            && eval_expr_row(b, table, row, now_ms)?),
        Expr::Not(inner) => Ok(!eval_expr_row(inner, table, row, now_ms)?),
        Expr::IsNull { col, negated } => {
            let c = table.resolve_col(col)?;
            let is_null = matches!(row.get(c), SqlVal::Null);
            Ok(if *negated { !is_null } else { is_null })
        }
        Expr::InList { col, vals, negated } => {
            let c = table.resolve_col(col)?;
            let lhs = row.get(c);
            if matches!(lhs, SqlVal::Null) {
                return Ok(false);
            }
            let mut hit = false;
            for v in vals {
                if eval_cmp(c, lhs, CmpOp::Eq, v, now_ms)? {
                    hit = true;
                    break;
                }
            }
            Ok(if *negated { !hit } else { hit })
        }
        Expr::Like {
            col,
            pattern,
            negated,
        } => {
            let c = table.resolve_col(col)?;
            let matched = match row.get(c) {
                SqlVal::Text(s) => sql_like(s, pattern),
                SqlVal::List(v) => sql_like(&v.join(","), pattern),
                SqlVal::Null => return Ok(false),
                SqlVal::Int(n) => sql_like(&n.to_string(), pattern),
                SqlVal::Float(f) => sql_like(&f.to_string(), pattern),
                SqlVal::Bool(b) => sql_like(&b.to_string(), pattern),
            };
            Ok(if *negated { !matched } else { matched })
        }
        Expr::Contains {
            col,
            needle,
            negated,
        } => {
            let c = table.resolve_col(col)?;
            let matched = match row.get(c) {
                SqlVal::List(v) => v.iter().any(|item| item.eq_ignore_ascii_case(needle)),
                SqlVal::Text(s) => s.to_lowercase().contains(&needle.to_lowercase()),
                SqlVal::Null => return Ok(false),
                SqlVal::Int(n) => n.to_string().contains(needle),
                SqlVal::Float(f) => f.to_string().contains(needle),
                SqlVal::Bool(b) => b.to_string().eq_ignore_ascii_case(needle),
            };
            Ok(if *negated { !matched } else { matched })
        }
        Expr::Cmp { col, op, val } => {
            let c = table.resolve_col(col)?;
            eval_cmp(c, row.get(c), *op, val, now_ms)
        }
        Expr::BoolCol(col) => {
            let c = table.resolve_col(col)?;
            Ok(matches!(row.get(c), SqlVal::Bool(true)))
        }
        Expr::AggCmp { .. } => Err(Error::InvalidInput(
            "aggregate functions are not allowed in WHERE".into(),
        )),
    }
}

/// Partial 3-valued evaluation for `turns` table metadata pushdown (avoids reading turns from disk
/// for entries that cannot possibly match `WHERE`).
fn may_match_turns_entry(expr: &Expr, entry_row: &Row, now_ms: u64) -> Result<Option<bool>> {
    match expr {
        Expr::Or(a, b) => {
            let va = may_match_turns_entry(a, entry_row, now_ms)?;
            if va == Some(true) {
                return Ok(Some(true));
            }
            let vb = may_match_turns_entry(b, entry_row, now_ms)?;
            match (va, vb) {
                (Some(true), _) | (_, Some(true)) => Ok(Some(true)),
                (Some(false), Some(false)) => Ok(Some(false)),
                _ => Ok(None),
            }
        }
        Expr::And(a, b) => {
            let va = may_match_turns_entry(a, entry_row, now_ms)?;
            if va == Some(false) {
                return Ok(Some(false));
            }
            let vb = may_match_turns_entry(b, entry_row, now_ms)?;
            match (va, vb) {
                (Some(false), _) | (_, Some(false)) => Ok(Some(false)),
                (Some(true), Some(true)) => Ok(Some(true)),
                _ => Ok(None),
            }
        }
        Expr::Not(inner) => Ok(may_match_turns_entry(inner, entry_row, now_ms)?.map(|b| !b)),
        Expr::IsNull { col, .. }
        | Expr::InList { col, .. }
        | Expr::Like { col, .. }
        | Expr::Contains { col, .. }
        | Expr::Cmp { col, .. }
        | Expr::BoolCol(col) => {
            let c = Table::Turns.resolve_col(col)?;
            if Table::is_turn_only_col(c) {
                Ok(None)
            } else {
                Ok(Some(eval_expr_row(expr, Table::Turns, entry_row, now_ms)?))
            }
        }
        Expr::AggCmp { .. } => Ok(None),
    }
}

fn eval_agg(func: AggFn, col: Option<&str>, group: &[&Row]) -> SqlVal {
    match func {
        AggFn::CountStar => SqlVal::Int(group.len() as i64),
        AggFn::Count => {
            let c = col.unwrap_or("");
            let cnt = group
                .iter()
                .filter(|r| !matches!(r.get(c), SqlVal::Null))
                .count();
            SqlVal::Int(cnt as i64)
        }
        AggFn::CountDistinct => {
            let c = col.unwrap_or("");
            let mut set: BTreeSet<String> = BTreeSet::new();
            for r in group {
                let v = r.get(c);
                if !matches!(v, SqlVal::Null) {
                    set.insert(v.group_key());
                }
            }
            SqlVal::Int(set.len() as i64)
        }
        AggFn::Sum => {
            let c = col.unwrap_or("");
            let mut has_any = false;
            let mut all_int = true;
            let mut sum_i = 0i64;
            let mut sum_f = 0.0f64;
            for r in group {
                match r.get(c) {
                    SqlVal::Int(n) => {
                        has_any = true;
                        sum_i = sum_i.saturating_add(*n);
                        sum_f += *n as f64;
                    }
                    SqlVal::Float(f) => {
                        has_any = true;
                        all_int = false;
                        sum_f += *f;
                    }
                    _ => {}
                }
            }
            if !has_any {
                SqlVal::Null
            } else if all_int {
                SqlVal::Int(sum_i)
            } else {
                SqlVal::Float(sum_f)
            }
        }
        AggFn::Avg => {
            let c = col.unwrap_or("");
            let mut count = 0usize;
            let mut sum = 0.0f64;
            for r in group {
                if let Some(f) = r.get(c).as_f64() {
                    count += 1;
                    sum += f;
                }
            }
            if count == 0 {
                SqlVal::Null
            } else {
                SqlVal::Float(sum / count as f64)
            }
        }
        AggFn::Min => {
            let c = col.unwrap_or("");
            let mut best: Option<&SqlVal> = None;
            for r in group {
                let v = r.get(c);
                if matches!(v, SqlVal::Null) {
                    continue;
                }
                if best.is_none_or(|b| v.cmp_order(b) == Ordering::Less) {
                    best = Some(v);
                }
            }
            best.cloned().unwrap_or(SqlVal::Null)
        }
        AggFn::Max => {
            let c = col.unwrap_or("");
            let mut best: Option<&SqlVal> = None;
            for r in group {
                let v = r.get(c);
                if matches!(v, SqlVal::Null) {
                    continue;
                }
                if best.is_none_or(|b| v.cmp_order(b) == Ordering::Greater) {
                    best = Some(v);
                }
            }
            best.cloned().unwrap_or(SqlVal::Null)
        }
    }
}

fn eval_having(expr: &Expr, table: Table, group: &[&Row], now_ms: u64) -> Result<bool> {
    match expr {
        Expr::Or(a, b) => {
            Ok(eval_having(a, table, group, now_ms)? || eval_having(b, table, group, now_ms)?)
        }
        Expr::And(a, b) => {
            Ok(eval_having(a, table, group, now_ms)? && eval_having(b, table, group, now_ms)?)
        }
        Expr::Not(inner) => Ok(!eval_having(inner, table, group, now_ms)?),
        Expr::AggCmp { func, col, op, val } => {
            let canonical = match col {
                Some(c) => Some(table.resolve_col(c)?),
                None => None,
            };
            let agg_val = eval_agg(*func, canonical, group);
            eval_cmp(canonical.unwrap_or(""), &agg_val, *op, val, now_ms)
        }
        other => {
            if let Some(first) = group.first() {
                eval_expr_row(other, table, first, now_ms)
            } else {
                Ok(false)
            }
        }
    }
}

fn default_agg_name(func: AggFn, col: Option<&str>) -> String {
    match (func, col) {
        (AggFn::CountStar, _) => "count".to_owned(),
        (AggFn::Count, _) => "count".to_owned(),
        (AggFn::CountDistinct, Some(c)) => format!("count_distinct_{c}"),
        (AggFn::CountDistinct, None) => "count_distinct".to_owned(),
        (AggFn::Sum, Some(c)) => format!("sum_{c}"),
        (AggFn::Min, Some(c)) => format!("min_{c}"),
        (AggFn::Max, Some(c)) => format!("max_{c}"),
        (AggFn::Avg, Some(c)) => format!("avg_{c}"),
        (AggFn::Sum, None) => "sum".to_owned(),
        (AggFn::Min, None) => "min".to_owned(),
        (AggFn::Max, None) => "max".to_owned(),
        (AggFn::Avg, None) => "avg".to_owned(),
    }
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

/// Parse and execute a strictly read-only SQL `SELECT` query directly against `log`.
pub fn execute_sql(log: &mut LogStore, sql: &str, opts: &SqlOptions) -> Result<SqlResult> {
    let t0 = Instant::now();
    let toks = tokenize_sql(sql)?;
    let stmt = Parser::new(toks).parse_stmt()?;
    let now_ms = opts.as_of_ms.unwrap_or_else(now_unix_ms);

    // Validate expressions and columns up front.
    if let Some(ref w) = stmt.where_clause {
        validate_expr(w, stmt.table, false)?;
    }
    if let Some(ref h) = stmt.having {
        validate_expr(h, stmt.table, true)?;
    }
    let group_cols: Vec<&'static str> = stmt
        .group_by
        .iter()
        .map(|c| stmt.table.resolve_col(c))
        .collect::<Result<_>>()?;

    let has_agg = stmt
        .items
        .iter()
        .any(|it| matches!(it.expr, SelectExpr::Agg { .. }));
    let is_grouped = has_agg || !group_cols.is_empty();

    // Expand SELECT items (resolving `*` and verifying all columns).
    #[derive(Clone)]
    enum CompiledItem {
        Col(&'static str),
        Agg(AggFn, Option<&'static str>),
    }
    let mut out_cols: Vec<String> = Vec::new();
    let mut compiled_items: Vec<CompiledItem> = Vec::new();
    for item in &stmt.items {
        match &item.expr {
            SelectExpr::Star => {
                if is_grouped {
                    return Err(Error::InvalidInput(
                        "SELECT * cannot be combined with GROUP BY or aggregate functions".into(),
                    ));
                }
                for &c in stmt.table.default_columns() {
                    out_cols.push(c.to_owned());
                    compiled_items.push(CompiledItem::Col(c));
                }
            }
            SelectExpr::Column(c) => {
                let canon = stmt.table.resolve_col(c)?;
                let label = item.alias.clone().unwrap_or_else(|| c.to_ascii_lowercase());
                out_cols.push(label);
                compiled_items.push(CompiledItem::Col(canon));
            }
            SelectExpr::Agg { func, col } => {
                let canon = match col {
                    Some(c) => Some(stmt.table.resolve_col(c)?),
                    None => None,
                };
                let label = item
                    .alias
                    .clone()
                    .unwrap_or_else(|| default_agg_name(*func, canon));
                out_cols.push(label);
                compiled_items.push(CompiledItem::Agg(*func, canon));
            }
        }
    }

    let effective_limit = match (stmt.limit, opts.max_rows) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    // Snapshot live entries (honoring tombstones, TTL, and --project pinning!).
    let live_entries = log.snapshot_live_entries(
        opts.project.as_deref(),
        now_ms,
        opts.ttl_days,
        opts.include_superseded,
    )?;

    // Build filtered rows for the target virtual table.
    let can_early_stop = !is_grouped && stmt.order_by.is_empty() && !stmt.distinct;
    let stop_after = if can_early_stop {
        effective_limit.map(|l| stmt.offset.saturating_add(l).saturating_add(1))
    } else {
        None
    };

    let mut rows_scanned = 0usize;
    let mut matched_rows: Vec<Row> = Vec::new();
    match stmt.table {
        Table::Entries => {
            for e in &live_entries {
                rows_scanned += 1;
                let row = entry_to_row(e);
                let ok = match &stmt.where_clause {
                    Some(w) => eval_expr_row(w, Table::Entries, &row, now_ms)?,
                    None => true,
                };
                if ok {
                    matched_rows.push(row);
                    if stop_after.is_some_and(|cap| matched_rows.len() >= cap) {
                        break;
                    }
                }
            }
        }
        Table::Sessions => {
            let sess_rows = build_session_rows(&live_entries);
            for row in sess_rows {
                rows_scanned += 1;
                let ok = match &stmt.where_clause {
                    Some(w) => eval_expr_row(w, Table::Sessions, &row, now_ms)?,
                    None => true,
                };
                if ok {
                    matched_rows.push(row);
                    if stop_after.is_some_and(|cap| matched_rows.len() >= cap) {
                        break;
                    }
                }
            }
        }
        Table::Turns => {
            'entries: for e in &live_entries {
                if let Some(ref w) = stmt.where_clause {
                    let meta_row = entry_to_row(e);
                    if may_match_turns_entry(w, &meta_row, now_ms)? == Some(false) {
                        continue;
                    }
                }
                let turns = log.read_entry_turns_redacted(e.entry_idx)?;
                for (ti, step) in turns.iter().enumerate() {
                    rows_scanned += 1;
                    let row = turn_to_row(e, ti, &step.role, &step.text);
                    let ok = match &stmt.where_clause {
                        Some(w) => eval_expr_row(w, Table::Turns, &row, now_ms)?,
                        None => true,
                    };
                    if ok {
                        matched_rows.push(row);
                        if stop_after.is_some_and(|cap| matched_rows.len() >= cap) {
                            break 'entries;
                        }
                    }
                }
            }
        }
    }

    // Project / aggregate rows while retaining sort keys.
    let mut projected: Vec<(Vec<SqlVal>, Vec<SqlVal>)> = Vec::new(); // (output_vals, order_keys)

    if is_grouped {
        let mut groups: Vec<Vec<&Row>> = Vec::new();
        if group_cols.is_empty() {
            // Whole-table aggregate: always emits 1 row (even if matched_rows is empty).
            groups.push(matched_rows.iter().collect());
        } else {
            let mut key_to_idx: HashMap<String, usize> = HashMap::new();
            for r in &matched_rows {
                let mut key = String::new();
                for &gc in &group_cols {
                    key.push_str(&r.get(gc).group_key());
                    key.push('\x1e');
                }
                if let Some(&idx) = key_to_idx.get(&key) {
                    groups[idx].push(r);
                } else {
                    let idx = groups.len();
                    key_to_idx.insert(key, idx);
                    groups.push(vec![r]);
                }
            }
        }

        for grp in groups {
            if let Some(ref h) = stmt.having {
                if !eval_having(h, stmt.table, &grp, now_ms)? {
                    continue;
                }
            }
            let mut out_vals = Vec::with_capacity(compiled_items.len());
            for ci in &compiled_items {
                let val = match ci {
                    CompiledItem::Col(c) => grp
                        .first()
                        .map(|r| r.get(c).clone())
                        .unwrap_or(SqlVal::Null),
                    CompiledItem::Agg(func, col) => eval_agg(*func, *col, &grp),
                };
                out_vals.push(val);
            }
            let order_keys = resolve_order_keys(
                &stmt.order_by,
                stmt.table,
                &out_cols,
                &out_vals,
                grp.first().copied(),
                Some(&grp),
            )?;
            projected.push((out_vals, order_keys));
        }
    } else {
        for r in &matched_rows {
            let mut out_vals = Vec::with_capacity(compiled_items.len());
            for ci in &compiled_items {
                let val = match ci {
                    CompiledItem::Col(c) => r.get(c).clone(),
                    CompiledItem::Agg(..) => unreachable!(),
                };
                out_vals.push(val);
            }
            let order_keys = resolve_order_keys(
                &stmt.order_by,
                stmt.table,
                &out_cols,
                &out_vals,
                Some(r),
                None,
            )?;
            projected.push((out_vals, order_keys));
        }
    }

    // DISTINCT
    if stmt.distinct {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        projected.retain(|(vals, _)| {
            let mut k = String::new();
            for v in vals {
                k.push_str(&v.group_key());
                k.push('\x1e');
            }
            seen.insert(k)
        });
    }

    // ORDER BY
    if !stmt.order_by.is_empty() {
        let dirs: Vec<bool> = stmt.order_by.iter().map(|o| o.desc).collect();
        projected.sort_by(|a, b| {
            for (i, &desc) in dirs.iter().enumerate() {
                let ord = a.1[i].cmp_order(&b.1[i]);
                if ord != Ordering::Equal {
                    return if desc { ord.reverse() } else { ord };
                }
            }
            Ordering::Equal
        });
    }

    // OFFSET + LIMIT
    let total_after_offset = projected.len().saturating_sub(stmt.offset);
    let (take_n, truncated) = match effective_limit {
        Some(lim) => (lim.min(total_after_offset), total_after_offset > lim),
        None => (total_after_offset, false),
    };

    let rows: Vec<Vec<Value>> = projected
        .into_iter()
        .skip(stmt.offset)
        .take(take_n)
        .map(|(vals, _)| vals.iter().map(SqlVal::to_json).collect())
        .collect();

    Ok(SqlResult {
        columns: out_cols,
        rows,
        rows_scanned,
        truncated,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn resolve_order_keys(
    order_by: &[OrderItem],
    table: Table,
    out_cols: &[String],
    out_vals: &[SqlVal],
    sample_row: Option<&Row>,
    group: Option<&[&Row]>,
) -> Result<Vec<SqlVal>> {
    let mut keys = Vec::with_capacity(order_by.len());
    for item in order_by {
        let val = match &item.target {
            OrderTarget::Index(idx) => out_vals
                .get(idx - 1)
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("ORDER BY index {idx} out of range")))?,
            OrderTarget::Agg { func, col } => {
                let canon = match col {
                    Some(c) => Some(table.resolve_col(c)?),
                    None => None,
                };
                match group {
                    Some(g) => eval_agg(*func, canon, g),
                    None => {
                        return Err(Error::InvalidInput(
                            "aggregate in ORDER BY requires grouped query".into(),
                        ));
                    }
                }
            }
            OrderTarget::Name(name) => {
                let low = name.to_ascii_lowercase();
                if let Some(pos) = out_cols.iter().position(|c| c.eq_ignore_ascii_case(&low)) {
                    out_vals[pos].clone()
                } else if let Some(pos) = out_cols
                    .iter()
                    .position(|c| c.to_ascii_lowercase().starts_with(&format!("{low}_")))
                {
                    // Allow e.g. `ORDER BY sum DESC` when output col is `sum_turns`.
                    out_vals[pos].clone()
                } else {
                    let canon = table.resolve_col(name)?;
                    if let Some(pos) = out_cols.iter().position(|c| c.eq_ignore_ascii_case(canon)) {
                        out_vals[pos].clone()
                    } else if let Some(r) = sample_row {
                        r.get(canon).clone()
                    } else {
                        SqlVal::Null
                    }
                }
            }
        };
        keys.push(val);
    }
    Ok(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_matcher_handles_wildcards_and_escapes() {
        assert!(sql_like("Migration script v2", "%migration%"));
        assert!(sql_like("abc", "a_c"));
        assert!(!sql_like("abbc", "a_c"));
        assert!(sql_like("100% done", r"100\% done"));
        assert!(!sql_like("1000 done", r"100\% done"));
        assert!(sql_like("aaaab", "%a%a%a%b"));
    }

    #[test]
    fn rejects_non_select_statements() {
        for bad in [
            "DROP TABLE entries",
            "DELETE FROM entries WHERE id = 'a#1'",
            "UPDATE entries SET project = 'x'",
            "INSERT INTO entries VALUES (1)",
            "SELECT * FROM entries; DROP TABLE entries",
        ] {
            let toks = tokenize_sql(bad).unwrap();
            assert!(Parser::new(toks).parse_stmt().is_err(), "expected error for {bad}");
        }
    }
}
