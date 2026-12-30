// SPDX-License-Identifier: Apache-2.0

//! The commands people use every day: `mcp`, `import` and `setup`.

pub mod import;
pub mod mcp;
pub mod setup;

use std::env;
use std::path::PathBuf;

use excellentdb::{Error, Result};

/// The log's folder: `--store`, else EXCELLENTDB_STORE, else ~/.excellentdb.
pub fn log_dir(given: Option<String>) -> Result<PathBuf> {
    match given.or_else(|| env::var("EXCELLENTDB_STORE").ok()).filter(|s| !s.is_empty()) {
        Some(s) => Ok(PathBuf::from(s)),
        None => Ok(home()?.join(".excellentdb")),
    }
}

pub fn home() -> Result<PathBuf> {
    env::home_dir()
        .filter(|h| h.is_absolute())
        .ok_or_else(|| Error::InvalidInput("no home folder found; give the folder with --store or --input".into()))
}

pub fn unknown(arg: &str, command: &str) -> Error {
    Error::InvalidInput(format!("unknown option {arg} (see `excellentdb {command} --help`)"))
}
