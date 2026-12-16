// mode_detector.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Section 2: Structure-First Mode Detector with Stratified 5-Window Voting,
//            Unified `eos_ws_kb` Sentence Metric, Unbundled Structural Gates,
//            Loud Split-Vote Stop, & Explicit PriorPolicy / CLI Override Provenance
//
// Closes Finding #13, preserves Ledger B2, B3, B4, B5, and implements S005/S006
// (Matthew + Claude 172 + Gemini) Multi-Window Structural Classification:
//   - Consumes FileIntake.extension via PriorPolicy::UseOriginalExtension vs ForceSampleScan.
//   - Adds "jsonl" and "ndjson" alongside "json" in strong Entropic priors.
//   - For files <= 10 MB: scans full file in one clean pass (zero blind spots, zero overlap).
//   - For files > 10 MB: 5 quintile-stratified 2 MB windows across the 5 20%-quintiles,
//     seeded deterministically from `file_len ^ FNV1a64(first_64_bytes)`, with window start
//     (`offset > 0`) and end snapped to `\n`.
//   - Structure-First Per-Window Classification (`score_window`, raw bytes, orthogonal to SRP):
//       1. Binary Control & JSONL Guard (`-> Entropic`):
//          - ASCII binary control bytes (`0x00..=0x08`, `0x0E..=0x1F`, `0x7F` — Latin-1 `0x80..=0xFF`
//            safe) > 2.0%, OR
//          - JSONL / NDJSON wrapped machine lines (`{...}` or `[...]`) >= 50.0% of non-empty lines.
//       2. Clear Code (`-> Code`):
//          - Load-bearing punch-card line geometry `mean_line_len <= 200.0` (also keeps long-line
//            `>= 500B` chat transcripts containing `snake_case` names out of branch (c)), AND
//          - Unified whitespace-terminated sentence ceiling `eos_ws_kb < 4.5`, AND
//          - Any of three ratified code syntax structures (unbundled from dialogue `"` and `;`):
//              (a) Zero-space call/subscript/member/arrow welds `weld_kb >= 4.0` (`call_idx_kb + dot_arrow_kb`), OR
//              (b) Card-end terminators `code_eol_pct >= 20.0%` + pure operators `code_ops_kb >= 8.0`, OR
//              (c) C `#define` / hardware-register constant tables `code_ops_kb >= 8.0` + `ident_underscore_kb >= 10.0`.
//       3. Clear Prose (`-> Prose`):
//          - Conservative whitespace-terminated sentence floor `eos_ws_kb >= 5.5` (`. ! ?` minus
//            `B7` abbrevs and non-final `..` ellipsis dots + optional `16A` closing delims + `1+ WS_LOCKED`),
//            handling both standard prose and verse-numbered texts (e.g. KJV `pg10.txt`) under one measure
//            with zero `Rule A` special-case rescues, AND
//          - Natural sentence span `50.0 <= est_sent_ws <= 400.0`, AND
//          - Low 2-byte code-syntax welds `weld_kb < 2.0` (`call_idx_kb + dot_arrow_kb < 2.0`,
//            with zero single-character operator-bag cap on Prose).
//       4. Everything Else (`-> Entropic`).
//   - Per-window voting (>= 3 of 5 majority required). On a split vote (< 3 of 5), halts
//     loudly with all 5 window measurements printed and requires `--mode prose|code|entropic`.
//
// Verum Super Omnia

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::{SystemTime, UNIX_EPOCH};

use memchr::{memchr, memchr_iter};

use crate::helpers::{
    closing_delim_len_at, first_non_ws_idx, is_locked_whitespace, preceding_word_matches_abbrev,
    strip_cr,
};
use crate::intake::{get_file_intake, is_code_extension};
use crate::scanner::{
    compute_prose_wrap_prior_counts, ProseWrapPrior, MAX_CLOSING_DELIM_BYTES,
};

// ────────────────────────────────────────────────────────────────────────────────
// Constants (Empirically Locked Across 17 Real Multi-Domain Targets — S006)
// ────────────────────────────────────────────────────────────────────────────────

const WINDOW_SIZE: usize = 2_000_000;
const MULTI_WINDOW_THRESHOLD: u64 = 10_000_000; // > 10 MB -> 5 quintile-stratified 2 MB windows
const NUM_STRATIFIED_WINDOWS: usize = 5;
const MAJORITY_VOTES_REQUIRED: usize = 3;
const EXTRA_SNAP_MAX: usize = 8192;

// Step 1: Entropic Binary Control & JSONL Machine-Record Guards
pub const ENTROPIC_MAX_BINARY_CTRL_PCT: f64 = 2.0;
pub const ENTROPIC_MIN_JSONL_LINE_PCT: f64 = 50.0;

// Step 2: Clear Code Structural Gates (Unified `eos_ws_kb` Ceiling; Load-Bearing `<= 200.0` Line Cap)
pub const CODE_MAX_LINE_LEN: f64 = 200.0;
pub const CODE_MAX_EOS_WS_KB: f64 = 4.5;
pub const CODE_MIN_WELD_KB: f64 = 4.0;
pub const CODE_MIN_EOL_PCT: f64 = 20.0;
pub const CODE_MIN_OPS_KB: f64 = 8.0;
pub const CODE_MIN_IDENT_UNDERSCORE_KB: f64 = 10.0;

// Step 3: Clear Prose Structural Gates (Unified `eos_ws_kb >= 5.5`, 2-Byte `weld_kb < 2.0` Only)
pub const PROSE_MIN_EOS_WS_KB: f64 = 5.5;
pub const PROSE_MIN_SENT_LEN: f64 = 50.0;
pub const PROSE_MAX_SENT_LEN: f64 = 400.0;
pub const PROSE_MAX_WELD_KB: f64 = 2.0;

// ────────────────────────────────────────────────────────────────────────────────
// Types
// ────────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DencMode {
    Prose,
    Code,
    Entropic,
}

impl DencMode {
    pub fn as_lowercase_str(self) -> &'static str {
        match self {
            DencMode::Prose => "prose",
            DencMode::Code => "code",
            DencMode::Entropic => "entropic",
        }
    }

    pub fn from_cli_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "prose" => Some(DencMode::Prose),
            "code" => Some(DencMode::Code),
            "entropic" => Some(DencMode::Entropic),
            _ => None,
        }
    }
}

impl std::fmt::Display for DencMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Explicit extension-prior routing policy (Closes Finding #13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorPolicy<'a> {
    /// Under `SrpMode::None` or `SrpMode::Lite`: consult the original file's
    /// `FileIntake.extension` (never the `.srp.tmp` temp path extension).
    UseOriginalExtension(Option<&'a str>),
    /// Under `SrpMode::Text`: skip container extension priors and classify the
    /// extracted text directly via zero-byte/magic + multi-window EOS sample scan.
    ForceSampleScan,
}

/// Machine-readable reason recorded in `<output>.meta.json` provenance sidecars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeReason {
    CliOverride,
    ZeroByte,
    ExtensionPrior,
    SrpTextForcedScan,
    MagicShebang,
    MagicHighEntropy,
    SampleScan,
}

impl ModeReason {
    pub fn as_str(self) -> &'static str {
        match self {
            ModeReason::CliOverride => "cli_override",
            ModeReason::ZeroByte => "zero_byte",
            ModeReason::ExtensionPrior => "extension_prior",
            ModeReason::SrpTextForcedScan => "srp_text_forced_scan",
            ModeReason::MagicShebang => "magic_shebang",
            ModeReason::MagicHighEntropy => "magic_high_entropy",
            ModeReason::SampleScan => "sample_scan",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModeDecision {
    pub mode: DencMode,
    pub reason: ModeReason,
}

/// Telemetry for a single sampled window (printed in `--verbose`, on split-vote stops,
/// and consumed directly by `calibrate_mode_signals`).
#[derive(Debug, Clone)]
pub struct WindowMeasurement {
    pub index: usize,
    pub byte_offset: u64,
    pub byte_len: usize,
    pub raw_newlines: u64,
    pub nonempty_lines: usize,
    pub flush_lower_wraps: usize,
    pub rule_a_pct: f64,
    pub rule_a_hardwrapped: bool,
    pub ctrl_pct: f64,
    pub jsonl_pct: f64,
    pub mean_line_len: f64,
    pub eos_ws_count: u64,
    pub eos_ws_kb: f64,
    pub est_sent_ws: f64,
    pub code_eol_pct: f64,
    pub code_ops_kb: f64,
    pub call_idx_kb: f64,
    pub dot_arrow_kb: f64,
    pub weld_kb: f64,
    pub ident_underscore_kb: f64,
    pub matched_heuristic: bool,
    pub vote: DencMode,
}

// ────────────────────────────────────────────────────────────────────────────────
// Main Entry Points
// ────────────────────────────────────────────────────────────────────────────────

/// V17 policy-driven mode detector operating on `target_path` (either the raw input
/// or `<output>.srp.tmp`) while consulting `PriorPolicy` from the original `FileIntake`.
pub fn detect_mode_with_policy(
    target_path: &str,
    policy: PriorPolicy<'_>,
    verbose: bool,
) -> Result<ModeDecision, String> {
    let mut file = File::open(target_path).map_err(|e| format!("Failed to open file: {}", e))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("Failed to get metadata: {}", e))?;
    let file_len = metadata.len();

    // Ledger B4: Zero-byte file -> Entropic, no scan.
    if file_len == 0 {
        return Ok(ModeDecision {
            mode: DencMode::Entropic,
            reason: ModeReason::ZeroByte,
        });
    }

    let ext_prior = match policy {
        PriorPolicy::UseOriginalExtension(ext) => get_extension_prior_str(ext),
        PriorPolicy::ForceSampleScan => None,
    };

    let mut head64 = [0u8; 64];
    let head_len = file
        .read(&mut head64)
        .map_err(|e| format!("Failed to read header bytes: {}", e))?;
    let magic_slice = &head64[..head_len.min(16)];
    let magic_signal = inspect_magic(magic_slice);
    let magic_prior = magic_signal.map(|(m, _)| m);

    // Decision rule:
    //   None ext (ambiguous .txt/.md/unknown or ForceSampleScan) -> always scan
    //   Strong ext + magic silent or agrees -> trust ext, no scan
    //   Strong ext + magic conflicts -> scan
    let should_scan = match ext_prior {
        None => true,
        Some(ext_mode) => matches!(magic_prior, Some(magic_mode) if magic_mode != ext_mode),
    };

    if !should_scan {
        let mode = ext_prior.unwrap_or(DencMode::Entropic);
        return Ok(ModeDecision {
            mode,
            reason: ModeReason::ExtensionPrior,
        });
    }

    // Build deterministic sample windows:
    //   - `file_len <= 10 MB`: read the entire file in one clean window (zero blind spots, zero overlap).
    //   - `file_len > 10 MB`: 5 quintile-stratified 2 MB windows seeded deterministically from
    //     `file_len ^ fnv1a64(head64[..head_len])`, snapped to `\n` at both start and end.
    let measurements = collect_window_measurements(&mut file, file_len, &head64[..head_len], verbose)?;

    if measurements.len() == 1 {
        let m = &measurements[0];
        let (final_mode, reason) = match policy {
            PriorPolicy::ForceSampleScan => {
                let mode = if m.matched_heuristic {
                    m.vote
                } else if magic_signal == Some((DencMode::Code, Some(ModeReason::MagicShebang))) {
                    DencMode::Code
                } else {
                    DencMode::Entropic
                };
                (mode, ModeReason::SrpTextForcedScan)
            }
            PriorPolicy::UseOriginalExtension(_) => {
                if m.matched_heuristic {
                    (m.vote, ModeReason::SampleScan)
                } else if let Some((mm, Some(magic_reason))) = magic_signal {
                    (mm, magic_reason)
                } else {
                    (DencMode::Entropic, ModeReason::SampleScan)
                }
            }
        };

        if verbose {
            log_window_table(file_len, &measurements);
            log_msg(&format!(
                "Single-window decision: {:?} (reason: {})",
                final_mode,
                reason.as_str()
            ));
        }

        return Ok(ModeDecision {
            mode: final_mode,
            reason,
        });
    }

    // Multi-window majority vote (`>= 3 of 5` required; split vote halts loudly per Claude 172 Change 1)
    let mut prose_votes = 0usize;
    let mut code_votes = 0usize;
    let mut entropic_votes = 0usize;
    for m in &measurements {
        match m.vote {
            DencMode::Prose => prose_votes += 1,
            DencMode::Code => code_votes += 1,
            DencMode::Entropic => entropic_votes += 1,
        }
    }

    if verbose {
        log_window_table(file_len, &measurements);
    }

    let winner = if prose_votes >= MAJORITY_VOTES_REQUIRED {
        Some(DencMode::Prose)
    } else if code_votes >= MAJORITY_VOTES_REQUIRED {
        Some(DencMode::Code)
    } else if entropic_votes >= MAJORITY_VOTES_REQUIRED {
        Some(DencMode::Entropic)
    } else {
        None
    };

    match winner {
        Some(win_mode) => {
            let reason = match policy {
                PriorPolicy::ForceSampleScan => ModeReason::SrpTextForcedScan,
                PriorPolicy::UseOriginalExtension(_) => ModeReason::SampleScan,
            };
            if verbose {
                log_msg(&format!(
                    "5-window majority decision: {:?} (Prose={}/5, Code={}/5, Entropic={}/5)",
                    win_mode, prose_votes, code_votes, entropic_votes
                ));
            }
            Ok(ModeDecision {
                mode: win_mode,
                reason,
            })
        }
        None => {
            if !verbose {
                // Always print the 5 window measurements on a split-vote stop so the operator sees why
                log_window_table(file_len, &measurements);
            }
            Err(format!(
                "No {}/{} majority across 5 sample windows (Prose={}, Code={}, Entropic={}) on '{}'. \
                 Refusing to guess or silently default to Entropic; re-run with explicit `--mode prose`, `--mode code`, or `--mode entropic`.",
                MAJORITY_VOTES_REQUIRED,
                NUM_STRATIFIED_WINDOWS,
                prose_votes,
                code_votes,
                entropic_votes,
                target_path
            ))
        }
    }
}

/// Backward-compatible wrapper preserved for V16 floor callers and tests.
pub fn detect_mode(path: &str) -> Result<String, String> {
    let intake = get_file_intake(path)?;
    let decision = detect_mode_with_policy(
        path,
        PriorPolicy::UseOriginalExtension(intake.extension.as_deref()),
        true,
    )?;
    Ok(decision.mode.to_string())
}

// ────────────────────────────────────────────────────────────────────────────────
// Stratified Deterministic Sampling & Structure-First Window Scoring
// ────────────────────────────────────────────────────────────────────────────────

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Computes deterministic raw start offsets for either 1 full-file window (`<= 10 MB`)
/// or 5 quintile-stratified `2 MB` windows (`> 10 MB`).
pub fn compute_sample_offsets(file_len: u64, head_bytes: &[u8]) -> Vec<u64> {
    if file_len <= MULTI_WINDOW_THRESHOLD {
        return vec![0];
    }

    let mut rng_state = file_len ^ fnv1a64(head_bytes);
    let band_size = file_len / (NUM_STRATIFIED_WINDOWS as u64);
    let win_u64 = (WINDOW_SIZE + EXTRA_SNAP_MAX * 2) as u64;

    let mut offsets = Vec::with_capacity(NUM_STRATIFIED_WINDOWS);
    for q in 0..NUM_STRATIFIED_WINDOWS {
        let band_start = (q as u64) * band_size;
        let band_end = if q + 1 == NUM_STRATIFIED_WINDOWS {
            file_len
        } else {
            ((q + 1) as u64) * band_size
        };
        let usable_span = band_end.saturating_sub(band_start).saturating_sub(win_u64);
        let jitter = if usable_span > 0 {
            // Align to 4 KB page boundary inside the quintile band
            let raw = splitmix64(&mut rng_state) % usable_span;
            raw & !4095u64
        } else {
            0
        };
        offsets.push(band_start + jitter);
    }
    offsets
}

fn collect_window_measurements(
    file: &mut File,
    file_len: u64,
    head_bytes: &[u8],
    verbose: bool,
) -> Result<Vec<WindowMeasurement>, String> {
    let offsets = compute_sample_offsets(file_len, head_bytes);
    if verbose {
        if offsets.len() == 1 {
            log_msg(&format!(
                "Ambiguous or forced scan — reading full file in 1 window ({} bytes)",
                file_len
            ));
        } else {
            log_msg(&format!(
                "Ambiguous or forced scan — sampling {} stratified 2 MB windows across {:.2} GB",
                offsets.len(),
                file_len as f64 / 1e9
            ));
        }
    }

    let is_single_full = offsets.len() == 1;
    let mut out = Vec::with_capacity(offsets.len());

    for (idx, &raw_offset) in offsets.iter().enumerate() {
        let (actual_offset, window_bytes) = if is_single_full {
            file.seek(SeekFrom::Start(0))
                .map_err(|e| format!("Seek error: {}", e))?;
            let mut buf = Vec::with_capacity(file_len as usize);
            file.read_to_end(&mut buf)
                .map_err(|e| format!("Full-file sample read error: {}", e))?;
            (0u64, buf)
        } else {
            read_snapped_window(file, raw_offset, WINDOW_SIZE)?
        };
        out.push(score_window(idx, actual_offset, &window_bytes));
    }

    Ok(out)
}

/// Reads `target_len` bytes starting at `raw_offset`, snapping the start forward past
/// the first `\n` (up to `EXTRA_SNAP_MAX`) whenever `raw_offset > 0`, and snapping the end
/// forward to `\n` (up to `EXTRA_SNAP_MAX`).
pub fn read_snapped_window(
    file: &mut File,
    raw_offset: u64,
    target_len: usize,
) -> Result<(u64, Vec<u8>), String> {
    file.seek(SeekFrom::Start(raw_offset))
        .map_err(|e| format!("Window seek error at {}: {}", raw_offset, e))?;

    let read_cap = target_len + EXTRA_SNAP_MAX * 2;
    let mut raw_buf = Vec::with_capacity(read_cap);
    file.take(read_cap as u64)
        .read_to_end(&mut raw_buf)
        .map_err(|e| format!("Window read error at {}: {}", raw_offset, e))?;

    if raw_buf.is_empty() {
        return Ok((raw_offset, raw_buf));
    }

    // Snap start to first line boundary when `raw_offset > 0` so we never start mid-UTF-8 or mid-line
    let start_trim = if raw_offset > 0 {
        let search_cap = EXTRA_SNAP_MAX.min(raw_buf.len());
        match memchr(b'\n', &raw_buf[..search_cap]) {
            Some(nl_idx) if nl_idx + 1 < raw_buf.len() => nl_idx + 1,
            _ => 0,
        }
    } else {
        0
    };

    let actual_offset = raw_offset + start_trim as u64;
    let body = &raw_buf[start_trim..];
    if body.len() <= target_len {
        return Ok((actual_offset, body.to_vec()));
    }

    // Snap end to first `\n` at or after `target_len` (within `EXTRA_SNAP_MAX`)
    let end_search_limit = (target_len + EXTRA_SNAP_MAX).min(body.len());
    let end_idx = match memchr(b'\n', &body[target_len..end_search_limit]) {
        Some(rel) => target_len + rel + 1,
        None => target_len,
    };

    Ok((actual_offset, body[..end_idx].to_vec()))
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Latin-1 / CP1252 safe ASCII binary control-byte predicate (Claude #2):
/// Counts ONLY `0x00..=0x08`, `0x0E..=0x1F`, and `0x7F` (excludes `\t \n 0x0B 0x0C \r`
/// and never penalizes `0x80..=0xFF` high-bit bytes in non-UTF-8 European texts).
#[inline]
pub fn is_binary_control_byte(b: u8) -> bool {
    (b < 0x20 && !matches!(b, 0x09..=0x0D)) || b == 0x7F
}

/// Scores a single window using the locked S006 structure-first 4-step cascade:
///   1. Binary Control (`ctrl_pct > 2.0%`) or JSONL Machine-Record (`jsonl_pct >= 50.0%`) -> `Entropic`
///   2. Clear Code (`mean_line_len <= 200.0`, `eos_ws_kb < 4.5`, and syntax welds / EOL+ops / `#define` tables) -> `Code`
///   3. Clear Prose (`eos_ws_kb >= 5.5`, `50.0 <= est_sent_ws <= 400.0`, `weld_kb < 2.0`) -> `Prose`
///   4. Fallback -> `Entropic`
pub fn score_window(index: usize, byte_offset: u64, sample: &[u8]) -> WindowMeasurement {
    let len = sample.len();
    if len == 0 {
        return WindowMeasurement {
            index,
            byte_offset,
            byte_len: 0,
            raw_newlines: 0,
            nonempty_lines: 0,
            flush_lower_wraps: 0,
            rule_a_pct: 0.0,
            rule_a_hardwrapped: false,
            ctrl_pct: 0.0,
            jsonl_pct: 0.0,
            mean_line_len: 0.0,
            eos_ws_count: 0,
            eos_ws_kb: 0.0,
            est_sent_ws: 0.0,
            code_eol_pct: 0.0,
            code_ops_kb: 0.0,
            call_idx_kb: 0.0,
            dot_arrow_kb: 0.0,
            weld_kb: 0.0,
            ident_underscore_kb: 0.0,
            matched_heuristic: false,
            vote: DencMode::Entropic,
        };
    }

    // 1. Shared wrap-prior telemetry (`Rule A` reported for diagnostics; never used to bypass sentence floor)
    let wrap_counts = compute_prose_wrap_prior_counts(sample);
    let rule_a_hardwrapped = wrap_counts.prior == ProseWrapPrior::HardWrapped;
    let rule_a_pct = if wrap_counts.nonempty_lines > 0 {
        (wrap_counts.flush_lower_wraps as f64 * 100.0) / (wrap_counts.nonempty_lines as f64)
    } else {
        0.0
    };

    // 2. Line-level pass: punch-card line-end terminators & JSONL `{...}` / `[...]` records
    let mut code_eol_lines = 0usize;
    let mut jsonl_lines = 0usize;
    let mut line_start = 0usize;
    let mut inspect_line = |raw_slice: &[u8]| {
        let raw = strip_cr(raw_slice);
        if let Some(fnw) = first_non_ws_idx(raw) {
            let mut end = raw.len();
            while end > fnw && matches!(raw[end - 1], b' ' | b'\t') {
                end -= 1;
            }
            if end > fnw {
                let first_b = raw[fnw];
                let last_b = raw[end - 1];
                if matches!(last_b, b'{' | b'}' | b';' | b':' | b')' | b']' | b'\\') {
                    code_eol_lines += 1;
                }
                if (first_b == b'{' && last_b == b'}') || (first_b == b'[' && last_b == b']') {
                    jsonl_lines += 1;
                }
            }
        }
    };
    for nl_pos in memchr_iter(b'\n', sample) {
        inspect_line(&sample[line_start..nl_pos]);
        line_start = nl_pos + 1;
    }
    if line_start < len {
        inspect_line(&sample[line_start..len]);
    }

    // 3. Single byte & 2-byte positional pass
    let mut ctrl_bytes: u64 = 0;
    let mut raw_newlines: u64 = 0;
    let mut eos_ws_count: u64 = 0;
    let mut code_ops: u64 = 0;
    let mut call_idx: u64 = 0;
    let mut dot_arrow: u64 = 0;
    let mut ident_underscore: u64 = 0;

    let mut i = 0;
    while i < len {
        let b = sample[i];

        if is_binary_control_byte(b) {
            ctrl_bytes += 1;
        }

        if b == b'\n' {
            raw_newlines += 1;
        } else if b == b'\r' && (i + 1 >= len || sample[i + 1] != b'\n') {
            raw_newlines += 1;
        }

        // Pure non-prose code operators (used strictly in Code branches (b)/(c), never to cap Prose)
        if matches!(
            b,
            b'=' | b'{' | b'}' | b'[' | b']' | b'<' | b'>' | b'\\' | b'|' | b'&' | b'%' | b'^'
                | b'~' | b'@' | b'$' | b'#'
        ) {
            code_ops += 1;
        }

        // Mid-identifier underscore (`foo_bar`, `CP_RB0_CNTL` — excludes space-bounded `_italics_`)
        if b == b'_'
            && i > 0
            && i + 1 < len
            && sample[i - 1].is_ascii_alphanumeric()
            && sample[i + 1].is_ascii_alphanumeric()
        {
            ident_underscore += 1;
        }

        // Zero-space call / subscript weld (`ident(`, `ident[`, `)(`, `][`)
        if matches!(b, b'(' | b'[') && i > 0 {
            let prev = sample[i - 1];
            if is_ident_byte(prev) || matches!(prev, b')' | b']') {
                call_idx += 1;
            }
        }

        // Zero-space member / scope / arrow weld (`ident.ident`, `::`, `->`, `=>`).
        // Excludes single-letter dotted initialisms/abbreviations (`U.S.`, `U.S.A.`, `U.K.`,
        // `Ph.D.`, `M.D.`, `e.g.`, `i.e.`) where `sample[i + 1]` is immediately followed by `.`.
        if b == b'.'
            && i > 0
            && i + 1 < len
            && is_ident_byte(sample[i - 1])
            && (sample[i + 1].is_ascii_alphabetic() || sample[i + 1] == b'_')
            && sample.get(i + 2) != Some(&b'.')
        {
            dot_arrow += 1;
        } else if b == b':' && i + 1 < len && sample[i + 1] == b':' {
            dot_arrow += 1;
        } else if matches!(b, b'-' | b'=') && i + 1 < len && sample[i + 1] == b'>' {
            dot_arrow += 1;
        }

        // Unified whitespace-terminated sentence end (`eos_ws`): `. ! ?` (not a `B7` abbreviation
        // and not a non-final dot in `..`/`...`), followed by optional `16A` closing delimiters
        // (`<= 32B`) and `>= 1` byte of `WS_LOCKED`.
        if matches!(b, b'.' | b'!' | b'?') {
            let is_abbrev = b == b'.' && preceding_word_matches_abbrev(sample, i);
            let is_ellipsis_nonfinal = b == b'.' && i + 1 < len && sample[i + 1] == b'.';
            if !is_abbrev && !is_ellipsis_nonfinal {
                let mut close_end = i + 1;
                let close_cap = (i + 1 + MAX_CLOSING_DELIM_BYTES).min(len);
                while close_end < close_cap {
                    let dlen = closing_delim_len_at(sample, close_end);
                    if dlen > 0 && close_end + dlen <= close_cap {
                        close_end += dlen;
                    } else {
                        break;
                    }
                }
                if close_end < len && is_locked_whitespace(sample[close_end]) {
                    eos_ws_count += 1;
                }
            }
        }

        i += 1;
    }

    let bytes_f = len as f64;
    let kb = bytes_f / 1000.0;
    let raw_nl_div = (raw_newlines as f64).max(1.0);
    let nonempty_div = (wrap_counts.nonempty_lines as f64).max(1.0);

    let ctrl_pct = (ctrl_bytes as f64 * 100.0) / bytes_f;
    let jsonl_pct = (jsonl_lines as f64 * 100.0) / nonempty_div;
    let mean_line_len = bytes_f / raw_nl_div;
    let eos_ws_kb = (eos_ws_count as f64) / kb;
    let est_sent_ws = bytes_f / (eos_ws_count as f64).max(1.0);
    let code_eol_pct = (code_eol_lines as f64 * 100.0) / nonempty_div;
    let code_ops_kb = (code_ops as f64) / kb;
    let call_idx_kb = (call_idx as f64) / kb;
    let dot_arrow_kb = (dot_arrow as f64) / kb;
    let weld_kb = call_idx_kb + dot_arrow_kb;
    let ident_underscore_kb = (ident_underscore as f64) / kb;

    // 4. Locked Structure-First Decision Cascade
    let (vote, matched_heuristic) = if ctrl_pct > ENTROPIC_MAX_BINARY_CTRL_PCT {
        // Hard binary control-byte guard (overrides any accidental `#!` magic prefix on single-window binary files)
        (DencMode::Entropic, true)
    } else if jsonl_pct >= ENTROPIC_MIN_JSONL_LINE_PCT {
        (DencMode::Entropic, false)
    } else if mean_line_len <= CODE_MAX_LINE_LEN
        && eos_ws_kb < CODE_MAX_EOS_WS_KB
        && (weld_kb >= CODE_MIN_WELD_KB
            || (code_eol_pct >= CODE_MIN_EOL_PCT && code_ops_kb >= CODE_MIN_OPS_KB)
            || (code_ops_kb >= CODE_MIN_OPS_KB
                && ident_underscore_kb >= CODE_MIN_IDENT_UNDERSCORE_KB))
    {
        (DencMode::Code, true)
    } else if eos_ws_kb >= PROSE_MIN_EOS_WS_KB
        && (PROSE_MIN_SENT_LEN..=PROSE_MAX_SENT_LEN).contains(&est_sent_ws)
        && weld_kb < PROSE_MAX_WELD_KB
    {
        (DencMode::Prose, true)
    } else {
        (DencMode::Entropic, false)
    };

    WindowMeasurement {
        index,
        byte_offset,
        byte_len: len,
        raw_newlines,
        nonempty_lines: wrap_counts.nonempty_lines,
        flush_lower_wraps: wrap_counts.flush_lower_wraps,
        rule_a_pct,
        rule_a_hardwrapped,
        ctrl_pct,
        jsonl_pct,
        mean_line_len,
        eos_ws_count,
        eos_ws_kb,
        est_sent_ws,
        code_eol_pct,
        code_ops_kb,
        call_idx_kb,
        dot_arrow_kb,
        weld_kb,
        ident_underscore_kb,
        matched_heuristic,
        vote,
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Helpers
// ────────────────────────────────────────────────────────────────────────────────

/// Evaluates strong extension priors from the normalized `FileIntake.extension` string.
pub fn get_extension_prior_str(ext: Option<&str>) -> Option<DencMode> {
    if is_code_extension(ext) {
        return Some(DencMode::Code);
    }

    let lower = ext?.to_ascii_lowercase();
    match lower.as_str() {
        // Strong Entropic priors — includes jsonl & ndjson (Finding #13)
        "json" | "jsonl" | "ndjson" | "xml" | "yaml" | "yml" | "log" | "csv" | "tsv"
        | "base64" | "bin" | "dat" | "dump" | "pdf" | "doc" | "docx" => Some(DencMode::Entropic),

        // Ambiguous or unknown (.txt, .md, .markdown, .rtf, .tex, hidden, none) -> force scan (Ledger B3)
        _ => None,
    }
}

/// Inspects first up-to-16 magic bytes.
/// Returns `Some((prior_mode, fallback_magic_reason_if_scan_inconclusive))`.
fn inspect_magic(magic: &[u8]) -> Option<(DencMode, Option<ModeReason>)> {
    if magic.starts_with(b"#!") {
        return Some((DencMode::Code, Some(ModeReason::MagicShebang)));
    }

    if magic.starts_with(&[0xEF, 0xBB, 0xBF]) && magic.len() > 3 {
        let slice = &magic[3..];
        let non_print = slice
            .iter()
            .filter(|&&b| !(0x20..=0x7E).contains(&b))
            .count();
        if (non_print as f64 / slice.len().max(1) as f64) < 0.10 {
            // Serves as conflict detector against non-Prose priors, but never overrides
            // an inconclusive sample scan to Prose without real `eos_ws_kb` sentence density.
            return Some((DencMode::Prose, None));
        }
    }

    if !magic.is_empty() && matches!(magic[0], b'{' | b'[' | b'"') {
        return Some((DencMode::Entropic, Some(ModeReason::MagicHighEntropy)));
    }

    // Ledger B4: Magic-byte high entropy = >30% of first 16 bytes outside printable ASCII.
    let non_print = magic
        .iter()
        .filter(|&&b| !(0x20..=0x7E).contains(&b))
        .count();
    if !magic.is_empty() && (non_print as f64 / magic.len() as f64) > 0.30 {
        return Some((DencMode::Entropic, Some(ModeReason::MagicHighEntropy)));
    }

    None
}

#[cfg(test)]
fn get_magic_prior(magic: &[u8]) -> Option<DencMode> {
    inspect_magic(magic).map(|(m, _)| m)
}

// ────────────────────────────────────────────────────────────────────────────────
// Logging
// ────────────────────────────────────────────────────────────────────────────────

fn log_msg(msg: &str) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() % 86400)
        .unwrap_or(0);
    let h = now / 3600;
    let m = (now % 3600) / 60;
    let s = now % 60;
    eprintln!("[{:02}:{:02}:{:02}] {}", h, m, s, msg);
}

fn log_window_table(file_len: u64, measurements: &[WindowMeasurement]) {
    for m in measurements {
        let pct = (m.byte_offset as f64 * 100.0) / (file_len.max(1) as f64);
        log_msg(&format!(
            "  [win {}/{}] offset={} ({:5.1}%) len={} | ctrl={:4.1}% jsonl={:5.1}% ll={:6.1} eos_ws={:5.2}/KB eol={:4.1}% ops={:4.1}/KB call={:4.1}/KB dot={:4.1}/KB weld={:4.1}/KB u_sc={:4.1}/KB -> vote={:?}",
            m.index + 1,
            measurements.len(),
            m.byte_offset,
            pct,
            m.byte_len,
            m.ctrl_pct,
            m.jsonl_pct,
            m.mean_line_len,
            m.eos_ws_kb,
            m.code_eol_pct,
            m.code_ops_kb,
            m.call_idx_kb,
            m.dot_arrow_kb,
            m.weld_kb,
            m.ident_underscore_kb,
            m.vote
        ));
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Unit Tests (Preserving V16 Floor + V17 Structure-First Multi-Window Gates)
// ────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{remove_file, File as StdFile};
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static MODE_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn create_temp_file(name: &str, content: &[u8]) -> PathBuf {
        let mut path = std::env::temp_dir();
        let seq = MODE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        path.push(format!("v17_{}_{}_{}", std::process::id(), seq, name));
        let mut f = StdFile::create(&path).expect("Failed to create temp file");
        f.write_all(content).expect("Failed to write to temp file");
        path
    }

    #[test]
    fn test_extension_prior_code() {
        assert_eq!(get_extension_prior_str(Some("rs")), Some(DencMode::Code));
        assert_eq!(get_extension_prior_str(Some("py")), Some(DencMode::Code));
        assert_eq!(get_extension_prior_str(Some("CPP")), Some(DencMode::Code));
    }

    #[test]
    fn test_extension_prior_entropic() {
        assert_eq!(
            get_extension_prior_str(Some("json")),
            Some(DencMode::Entropic)
        );
        assert_eq!(
            get_extension_prior_str(Some("jsonl")),
            Some(DencMode::Entropic)
        );
        assert_eq!(
            get_extension_prior_str(Some("ndjson")),
            Some(DencMode::Entropic)
        );
    }

    #[test]
    fn test_extension_prior_ambiguous() {
        // .txt and .md must return None — forces scan (Ledger B3)
        assert_eq!(get_extension_prior_str(Some("txt")), None);
        assert_eq!(get_extension_prior_str(Some("md")), None);
        assert_eq!(get_extension_prior_str(Some("gitignore")), None);
        assert_eq!(get_extension_prior_str(None), None);
    }

    #[test]
    fn test_magic_prior() {
        let path = create_temp_file("shebang_test.sh", b"#!/usr/bin/env python\n");
        let mut f = File::open(&path).unwrap();
        let mut magic = [0u8; 16];
        let n = f.read(&mut magic).unwrap();
        assert_eq!(get_magic_prior(&magic[..n]), Some(DencMode::Code));
        remove_file(&path).ok();

        let path = create_temp_file("json_test.txt", b"{\"key\":1}");
        let mut f = File::open(&path).unwrap();
        let mut magic = [0u8; 16];
        let n = f.read(&mut magic).unwrap();
        assert_eq!(get_magic_prior(&magic[..n]), Some(DencMode::Entropic));
        remove_file(&path).ok();
    }

    #[test]
    fn test_zero_byte() {
        let path = create_temp_file("zero_test.txt", b"");
        let dec = detect_mode_with_policy(
            path.to_str().unwrap(),
            PriorPolicy::UseOriginalExtension(Some("txt")),
            false,
        )
        .unwrap();
        assert_eq!(dec.mode, DencMode::Entropic);
        assert_eq!(dec.reason, ModeReason::ZeroByte);
        assert_eq!(detect_mode(path.to_str().unwrap()).unwrap(), "Entropic");
        remove_file(&path).ok();
    }

    #[test]
    fn test_king_james_verse_numbered_hardwrapped_window_votes_prose_via_eos_ws() {
        // Book #10 (King James Bible) verse-numbered 70-col lines + double blank lines:
        // passes main Prose gate directly via `eos_ws_kb >= 5.5` with zero Rule A special-case rescue.
        let kjv = "\
1:1 In the beginning God created the heaven and the earth.\r\n\r\n\
1:2 And the earth was without form, and void; and darkness was upon\r\n\
the face of the deep. And the Spirit of God moved upon the face of the\r\n\
waters.\r\n\r\n\
1:3 And God said, Let there be light: and there was light.\r\n\r\n\
1:4 And God saw the light, that it was good: and God divided the light\r\n\
from the darkness.\r\n\r\n\
1:5 And God called the light Day, and the darkness he called Night.\r\n\
And the evening and the morning were the first day.\r\n\r\n\
1:6 And God said, Let there be a firmament in the midst of the waters,\r\n\
and let it divide the waters from the waters.\r\n\r\n";
        let sample = kjv.repeat(40);
        let m = score_window(0, 0, sample.as_bytes());
        assert!(m.eos_ws_kb >= PROSE_MIN_EOS_WS_KB);
        assert_eq!(m.vote, DencMode::Prose);
    }

    #[test]
    fn test_python_brace_free_pep8_code_votes_code_not_prose() {
        // Brace-free, semicolon-free PEP 8 Python where >35% of lines start lowercase (tripping Rule A)
        // must vote Code via `weld_kb` / `code_eol_pct` + `code_ops_kb`, never Prose.
        let py = "\
import os\n\
import sys\n\n\
def load_records(base_dir, limit=128):\n\
    items = []\n\
    for entry in os.listdir(base_dir):\n\
        full_path = os.path.join(base_dir, entry)\n\
        if os.path.isfile(full_path) and len(items) < limit:\n\
            items.append(full_path.strip())\n\
    return items\n";
        let sample = py.repeat(50);
        let m = score_window(0, 0, sample.as_bytes());
        assert_eq!(m.vote, DencMode::Code);
    }

    #[test]
    fn test_c_define_register_header_votes_code_while_long_chat_lines_stay_entropic() {
        // 1. Linux / Gaudi `#define IDENT_MASK 0x...` headers (`LL <= 200`, `eos_ws_kb < 4.5`) -> Code
        let hdr = "\
#define CP_RB0_CNTL__RB_RPTR_WR_ENA__SHIFT 0x1f\n\
#define CP_RB0_CNTL__RB_BUFSZ_MASK         0x0000003FL\n\
#define CP_RB0_CNTL__RB_BLKSZ_MASK         0x00003F00L\n\
#define CP_RB0_CNTL__BUF_SWAP_MASK         0x00030000L\n";
        let sample = hdr.repeat(40);
        let m = score_window(0, 0, sample.as_bytes());
        assert_eq!(m.vote, DencMode::Code);

        // 2. Load-bearing `mean_line_len <= 200.0` guard: >500B conversational paragraphs discussing
        //    `snake_case` names and `=` operators (`u_sc >= 10/KB`, `ops >= 8/KB`, `eos_ws < 4.5`)
        //    must NOT enter the `#define` Code branch!
        let chat_line = format!(
            "User asked about max_token_limit = 2048 and seam_lookahead_bytes = 4096 and wrap_prior_counts = 15 while reviewing {} in a single long chat turn\n",
            "alpha_beta_gamma_delta = 42 ".repeat(18)
        );
        assert!(chat_line.len() > 500);
        let chat_sample = chat_line.repeat(10);
        let mc = score_window(0, 0, chat_sample.as_bytes());
        assert!(mc.mean_line_len > CODE_MAX_LINE_LEN);
        assert!(mc.ident_underscore_kb >= CODE_MIN_IDENT_UNDERSCORE_KB);
        assert!(mc.code_ops_kb >= CODE_MIN_OPS_KB);
        assert_eq!(mc.vote, DencMode::Entropic);
    }

    #[test]
    fn test_markup_heavy_wikitext_prose_without_code_welds_votes_prose() {
        // Prose with heavy `=`, `@-@`, `[1]`, `#` markup (`code_ops_kb > 50/KB`) but zero 2-byte
        // code welds (`weld_kb < 2.0`) and clean sentences (`eos_ws_kb >= 5.5`) must vote Prose.
        let wiki = "= = = Autumn Championship = = = The @-@ ranked mountain valley team won the regional title [1] [2] [3] #1. Every supporter cheered loudly across the old stone bridge [4] [5] = = =.\n";
        let sample = wiki.repeat(30);
        let m = score_window(0, 0, sample.as_bytes());
        assert!(m.code_ops_kb > 50.0);
        assert!(m.weld_kb < PROSE_MAX_WELD_KB);
        assert_eq!(m.vote, DencMode::Prose);
    }

    #[test]
    fn test_latin1_accented_prose_is_not_penalized_by_binary_control_guard() {
        // Raw ISO-8859-1 / Latin-1 French prose (>6% raw high-bit accented bytes `0xE9`, `0xE8`, `0xE0`, `0xEA`)
        let mut latin1_sentence: Vec<u8> = Vec::new();
        latin1_sentence.extend_from_slice(b"L'\xE9t\xE9 \xE9tait d\xE9j\xE0 tr\xE8s chaud pr\xE8s de la rivi\xE8re travers\xE9e par les fr\xE8res. ");
        latin1_sentence.extend_from_slice(b"Chaque soir\xE9e r\xE9v\xE9lait une lumi\xE8re dor\xE9e derri\xE8re la for\xEAt silencieuse.\n");
        let sample = latin1_sentence.repeat(30);
        assert!(std::str::from_utf8(&sample).is_err()); // confirms non-UTF-8 Latin-1 bytes
        let m = score_window(0, 0, &sample);
        assert_eq!(m.ctrl_pct, 0.0);
        assert_eq!(m.vote, DencMode::Prose);
    }

    #[test]
    fn test_split_vote_across_5_windows_halts_loudly_instead_of_defaulting_to_entropic() {
        // Build an 11 MB (>10 MB) heterogeneous `.txt` file with 2 Prose quintiles,
        // 2 Code quintiles, and 1 Entropic quintile -> 2-2-1 split vote MUST return Err!
        let band_len = 2_300_000usize;
        let mut mixed = Vec::with_capacity(band_len * 5);

        let prose_unit = b"The river ran clear through the valley every autumn morning. The wind blew softly across the ridge.\n";
        for _ in 0..2 {
            let target = mixed.len() + band_len;
            while mixed.len() < target {
                mixed.extend_from_slice(prose_unit);
            }
        }
        let code_unit = b"fn f(a: [i32; 4], b: (i32, i32)) -> i32 { let c = (a[0] + b.0) * (a[1] - b.1); c }\n";
        for _ in 0..2 {
            let target = mixed.len() + band_len;
            while mixed.len() < target {
                mixed.extend_from_slice(code_unit);
            }
        }
        let ent_unit = b"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08\n";
        let target = mixed.len() + band_len;
        while mixed.len() < target {
            mixed.extend_from_slice(ent_unit);
        }

        let path = create_temp_file("split_vote_11mb.txt", &mixed);
        let res = detect_mode_with_policy(
            path.to_str().unwrap(),
            PriorPolicy::UseOriginalExtension(Some("txt")),
            false,
        );
        remove_file(&path).ok();

        assert!(
            res.is_err(),
            "expected loud stop on 2-2-1 split vote, got {:?}",
            res
        );
        let err_msg = res.unwrap_err();
        assert!(err_msg.contains("--mode prose"));
    }
}
