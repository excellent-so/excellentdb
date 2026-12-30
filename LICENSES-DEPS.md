# Dependency licences (checked 2026-12-25 with `cargo metadata`)

Direct: rayon 1.12 (optional, MIT OR Apache-2.0), serde_json 1.0 (MIT OR Apache-2.0), zstd 0.13 (optional default, BSD-3-Clause), ruzstd 0.9 (optional pure-Rust codec, MIT), chacha20poly1305 0.10 (optional `seal` feature, Apache-2.0 OR MIT), hkdf 0.12 (optional `seal` feature, MIT OR Apache-2.0), sha2 0.10 (optional `seal` feature, MIT OR Apache-2.0), ureq 3.6 (optional `https` feature, MIT OR Apache-2.0), rustls 0.23 (optional `https` feature, Apache-2.0 OR ISC OR MIT).
Transitive (all permissive, all allow open release): serde, serde_core, serde_derive, syn, quote, proc-macro2, unicode-ident ((MIT OR Apache-2.0) AND Unicode-3.0),
itoa, zmij (MIT), memchr (Unlicense OR MIT), twox-hash 2.1 (MIT, under `ruzstd` feature), crossbeam-* , either, cfg-if, libc, getrandom, jobserver, cc, shlex, pkg-config, find-msvc-tools (all MIT OR Apache-2.0),
aead, block-buffer, chacha20, cipher, cpufeatures, crypto-common, digest, hmac, inout, opaque-debug, poly1305, typenum, universal-hash, version_check, zeroize (all MIT OR Apache-2.0, under `seal` feature), generic-array 0.14 (MIT, under `seal` feature), subtle 2.6 (BSD-3-Clause, under `seal`/`https` features),
base64, http, httparse, log, once_cell, percent-encoding, rustls-pki-types, ureq-proto, utf8-zero, wasi (Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT), windows-sys, windows-targets, windows_* (all MIT OR Apache-2.0, under `https` feature), bytes 1.12 (MIT, under `https` feature), ring 0.17 (Apache-2.0 AND ISC, under `https` feature), rustls-webpki 0.103 and untrusted 0.9 (ISC, under `https` feature), webpki-roots 1.0 (CDLA-Permissive-2.0, under `https` feature),
r-efi (MIT OR Apache-2.0 OR LGPL-2.1-or-later: we take the MIT/Apache option; it is a Windows/UEFI-only dependency of getrandom), zstd-safe (BSD-3-Clause),
zstd-sys (BSD-3-Clause AND BSD-2-Clause; bundles libzstd, which is BSD-3-Clause/GPL-2.0 dual: we use it under BSD-3-Clause).
No copyleft is linked into the binary. THIRD-PARTY-NOTICES has every licence text and goes with each released program (`tools/notices.py` writes it). Re-run the check whenever Cargo.lock changes.

Python tools in tools/ (dev only, not shipped in the store): pyarrow (Apache-2.0), tiktoken (MIT).
