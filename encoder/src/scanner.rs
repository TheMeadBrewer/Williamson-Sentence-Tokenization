// scanner.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Section 3: Core Stateless WST Scanner, Shared ProseWrapPrior, & Seam Predicates
//
// Closes Decisions 1 & 2, Findings #1, #2, #4A, #14, #16, #18, #19, Claude 171a #5,
// Ledger F2, Ledger F3, Claude 172 Paragraph-Break Precedence, S005 / S006 Option 2A
// Margin-Relative Platen & Verse-Preserving HardWrapped Rules, and S009 Incoming-Line
// Indentation Ownership:
//   - Quote-state tracking (`in_double`, `in_single`) formally retired (Decision 1 / Ledger B12).
//   - Single shared zero-allocation `compute_prose_wrap_prior_counts` used by both the
//     pipeline reader thread, `mode_detector.rs`, and `calibrate_wrap_prior.rs` (Rule A: >=8
//     nonempty lines and `flush_lower_wraps * 100 >= 15 * nonempty_lines`, now margin-relative:
//     `trimmed.len() <= 100`, `!ends_with_terminal_punct(trimmed)`, `next_cols <= curr_cols`,
//     and `next_trimmed[0].is_ascii_lowercase()`, rescuing uniform-indented Widger/HTML volumes).
//   - 16A closing delimiters (<= 32B) + trailing locked WS lookahead (<= 512B) + 16B opening
//     delimiter BOS lookahead with abbreviation check first (Ledger A5, B7) and
//     Ledger F2 period `1+ WS_LOCKED` (or EOF) guard preventing mid-token shattering.
//   - Incoming-Line Indentation Ownership (`resolve_prose_ws_emit_end`): when absorbed boundary
//     whitespace crosses at least one `\n` before a subsequent unit (`ws_look_end < mmap.len()`),
//     the ending record terminates immediately after the LAST `\n` (`last_nl + 1`), keeping all
//     horizontal indentation (`' '`, `'\t'`, `0x0B`, `0x0C`) on the incoming physical line with
//     the incoming record (while preserving trailing EOF whitespace on the final record).
//   - Claude 172 Paragraph-Break Precedence: when Punctuation EOS sweeps trailing
//     `WS_LOCKED` (`[close_end .. ws_look_end)`) across a structural newline under `wrap_prior`,
//     it emits `BoundaryType::ParagraphBreak` (`delta = 2`) instead of `PunctUpper` (`delta = 1`).
//   - Option 2A HardWrapped Structural Break (`is_hardwrapped_line_pair_structural_break`):
//     keeps flush and indented prose & block-quote lines together (including right-margin `>= 60` col
//     wraps onto proper nouns like Gibbon's `Aquileia` and `4 -> 0` first-line-indented prose wraps)
//     while preserving short capitalized verse lines, `4 -> 0` *"Jabberwocky"* / `4 -> 2` quatrain
//     outdents, TOC lines, and true `n > c` indents.
//   - Seam-safe `(mmap, pos, chunk_end)` visibility so worker emission stops strictly at
//     `chunk_end` while lookahead/lookbehind predicates (`is_bos_constellation`, incoming-line
//     indentation lookahead, `HardWrapped` line-pair check) inspect `mmap` seamlessly across
//     chunk boundaries (S004 Traps A & B + S009 Seam Invariance).
//   - UTF-8-safe 2,048-byte Prose whale cap (`find_safe_utf8_cut_backward`, Finding #2, Ledger A2).
//   - Runtime `is_x86_feature_detected!("avx2")` guard around 4-byte (`\n`, `.`, `!`, `?`)
//     AVX-2 accelerator, preserving `#[target_feature(enable = "avx2")]` without `#[inline(always)]`,
//     `start + MAX_PROSE_BYTES` clamp, and `>=` cap check (Finding #19, Ledger C6).
//   - Bounded `MAX_CODE_BYTES + 1` (`2,049B`) `memchr2` `while`-loop multi-lone-`\r` Code scanning
//     with UTF-8-safe `ForcedSplit` at `2,048` bytes (Finding #18, Ledger A4, F3 — supersedes B10).
//   - Entropic `MAX_ENTROPIC_BYTES + 1` search and `start + SOFT_CUT_TARGET` preserved (Ledger B8, E3).
//
// Verum Super Omnia

use memchr::{memchr, memchr2, memchr_iter, memrchr};

use crate::helpers::{
    closing_delim_len_at, ends_with_terminal_punct, expand_indent_cols, extract_newline_sequence,
    find_safe_utf8_cut_backward, first_non_ws_idx, is_bos_constellation,
    is_hardwrapped_line_pair_structural_break, is_locked_whitespace, opening_delim_len_at,
    preceding_word_matches_abbrev, strip_cr,
};
use crate::mode_detector::DencMode as Mode;

// ────────────────────────────────────────────────────────────────────────────────
// Prose, Code, & Entropic Length Cap Constants (`Ledger F3` — All Records < 4 KB Page)
// ────────────────────────────────────────────────────────────────────────────────

pub const MAX_PROSE_BYTES: usize = 2048;
pub const MAX_CLOSING_DELIM_BYTES: usize = 32; // Provisional — to be settled by tests
pub const MAX_TRAILING_WS_BYTES: usize = 512;
pub const MAX_PROSE_NATURAL_CEILING: usize =
    MAX_PROSE_BYTES + MAX_CLOSING_DELIM_BYTES + MAX_TRAILING_WS_BYTES; // 2592

pub const MAX_CODE_BYTES: usize = 2048; // Ledger F3 (Changed by Matthew, Dec 11, 2026 — supersedes B10)
pub const MAX_ENTROPIC_BYTES: usize = 2048;
pub const SOFT_CUT_TARGET: usize = 1024;

// ────────────────────────────────────────────────────────────────────────────────
// Shared Zero-Allocation `ProseWrapPrior` (Gate 2 Rule A / Claude 171a #5 / S005)
// ────────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProseWrapPrior {
    SoftWrapped,
    HardWrapped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrapPriorCounts {
    pub nonempty_lines: usize,
    pub flush_lower_wraps: usize,
    pub prior: ProseWrapPrior,
}

/// Computes `ProseWrapPrior` and exact integer line counts over a pre-snap window
/// in a single zero-allocation pass (`O(N)` time, `O(1)` stack memory).
///
/// Margin-Relative Rule A specification (`specs\Delta_v17_WST.txt` §2.1):
/// - `nonempty_lines`: count of lines in `window` (including any final trailing partial
///   line after the last `\n`), after stripping a single trailing `\r`, that contain at
///   least one byte not in `{' ', '\t'}`.
/// - `flush_lower_wraps`: count of non-empty lines `L_k` (with left margin column `curr_cols`
///   and leading-trimmed slice `trimmed = &raw[fnw..]`) that:
///   1. `trimmed.len() <= 100` (after stripping trailing `\r`),
///   2. `!ends_with_terminal_punct(trimmed)`, and
///   3. end with `\n` inside `window` where the immediately following line `L_{k+1}`
///      inside `window` is non-empty, has `next_cols <= curr_cols` (same or outdented
///      left margin stop), and starts at `next_trimmed[0]` with ASCII lowercase `b'a'..=b'z'`.
/// - Rule A: `nonempty_lines >= 8 && flush_lower_wraps * 100 >= 15 * nonempty_lines`.
pub fn compute_prose_wrap_prior_counts(window: &[u8]) -> WrapPriorCounts {
    if window.is_empty() {
        return WrapPriorCounts {
            nonempty_lines: 0,
            flush_lower_wraps: 0,
            prior: ProseWrapPrior::SoftWrapped,
        };
    }

    let mut nonempty_lines = 0usize;
    let mut flush_lower_wraps = 0usize;
    let mut prev_awaiting_cols: Option<usize> = None;
    let mut start = 0usize;

    for nl_pos in memchr_iter(b'\n', window) {
        let raw = strip_cr(&window[start..nl_pos]);
        start = nl_pos + 1;

        match first_non_ws_idx(raw) {
            None => {
                prev_awaiting_cols = None;
            }
            Some(fnw) => {
                let cols = expand_indent_cols(raw, fnw);
                let trimmed = &raw[fnw..];

                if let Some(p_cols) = prev_awaiting_cols {
                    if cols <= p_cols && trimmed[0].is_ascii_lowercase() {
                        flush_lower_wraps += 1;
                    }
                }

                nonempty_lines += 1;
                // Only lines terminated by `\n` strictly before `window.len()` can have an L_{k+1} in `window`.
                if start < window.len() && trimmed.len() <= 100 && !ends_with_terminal_punct(trimmed)
                {
                    prev_awaiting_cols = Some(cols);
                } else {
                    prev_awaiting_cols = None;
                }
            }
        }
    }

    // Handle trailing partial line after the last `\n` (if `window` does not end with `\n`)
    if start < window.len() {
        let raw = strip_cr(&window[start..window.len()]);
        if let Some(fnw) = first_non_ws_idx(raw) {
            let cols = expand_indent_cols(raw, fnw);
            let trimmed = &raw[fnw..];
            if let Some(p_cols) = prev_awaiting_cols {
                if cols <= p_cols && trimmed[0].is_ascii_lowercase() {
                    flush_lower_wraps += 1;
                }
            }
            nonempty_lines += 1;
        }
    }

    let prior = if nonempty_lines >= 8 && flush_lower_wraps * 100 >= 15 * nonempty_lines {
        ProseWrapPrior::HardWrapped
    } else {
        ProseWrapPrior::SoftWrapped
    };

    WrapPriorCounts {
        nonempty_lines,
        flush_lower_wraps,
        prior,
    }
}

#[inline]
pub fn compute_prose_wrap_prior(window: &[u8]) -> ProseWrapPrior {
    compute_prose_wrap_prior_counts(window).prior
}

// ────────────────────────────────────────────────────────────────────────────────
// Locked Types
// ────────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryType {
    Newline,
    ParagraphBreak,
    PunctUpper,
    ForcedSplit,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanResult {
    pub start: usize,
    pub end: usize,
    pub next_pos: usize,
    pub boundary_type: BoundaryType,
    pub newline_type: u8, // 0=none, 1=LF, 2=CRLF
}

// ────────────────────────────────────────────────────────────────────────────────
// Public Dispatchers (Slice Convenience + Seam-Aware Full-Mmap Entrypoint)
// ────────────────────────────────────────────────────────────────────────────────

/// Scans the next unit from `pos` over a standalone slice (`chunk_end == bytes.len()`),
/// defaulting Prose to `ProseWrapPrior::SoftWrapped`.
pub fn scan_next_unit(bytes: &[u8], pos: usize, mode: Mode) -> ScanResult {
    scan_next_unit_in_chunk(bytes, pos, bytes.len(), mode, ProseWrapPrior::SoftWrapped)
}

/// Seam-aware dispatcher used by ring-buffer workers (`denc_pipeline.rs`):
/// - Emits units strictly within `[pos .. chunk_end]` (`end <= chunk_end`).
/// - Allows read-only lookahead predicates (`is_bos_constellation`, incoming-line indentation
///   lookahead, `HardWrapped` next-line inspection) to see `mmap[chunk_end..]` seamlessly at
///   chunk boundaries (S004 Trap B + S009 Seam Invariance).
pub fn scan_next_unit_in_chunk(
    mmap: &[u8],
    pos: usize,
    chunk_end: usize,
    mode: Mode,
    wrap_prior: ProseWrapPrior,
) -> ScanResult {
    let limit = chunk_end.min(mmap.len());
    if pos >= limit {
        return ScanResult {
            start: pos,
            end: pos,
            next_pos: pos,
            boundary_type: BoundaryType::Eof,
            newline_type: 0,
        };
    }

    match mode {
        Mode::Prose => scan_next_unit_prose_with_avx2(mmap, pos, limit, wrap_prior, true),
        Mode::Code => scan_next_unit_code(mmap, pos, limit),
        Mode::Entropic => scan_next_unit_entropic(mmap, pos, limit),
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// AVX-2 Lexical Accelerator (Ledger C6 + Finding #19 Runtime Guard)
// Scans 32 bytes at a time for Prose structural trigger bytes: \n, ., !, ?
// Under Decision 1 (B12), quote characters carry zero state and are skipped at
// full 32-byte SIMD width.
// ────────────────────────────────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_structural_byte_avx2(chunk: &[u8]) -> Option<usize> {
    let v_data  = _mm256_loadu_si256(chunk.as_ptr() as *const __m256i);
    let v_nl    = _mm256_set1_epi8(b'\n' as i8);
    let v_dot   = _mm256_set1_epi8(b'.'  as i8);
    let v_bang  = _mm256_set1_epi8(b'!'  as i8);
    let v_qmark = _mm256_set1_epi8(b'?'  as i8);

    let m_nl    = _mm256_cmpeq_epi8(v_data, v_nl);
    let m_dot   = _mm256_cmpeq_epi8(v_data, v_dot);
    let m_bang  = _mm256_cmpeq_epi8(v_data, v_bang);
    let m_qmark = _mm256_cmpeq_epi8(v_data, v_qmark);

    let m_any1  = _mm256_or_si256(m_nl,   m_dot);
    let m_any2  = _mm256_or_si256(m_bang, m_qmark);
    let m_final = _mm256_or_si256(m_any1, m_any2);

    let mask = _mm256_movemask_epi8(m_final);

    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as usize)
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Shared Prose Boundary Predicate (Used Identically by Reader Seam-Snap & Workers)
// ────────────────────────────────────────────────────────────────────────────────

/// Resolves the physical emission cut point inside a contiguous `WS_LOCKED` span
/// `mmap[ws_start .. ws_look_end)` (`ws_start <= ws_look_end <= mmap.len()`):
/// 1. **EOF Guard (`ws_look_end == mmap.len()`):** Keeps trailing whitespace at true file
///    EOF attached to the final unit so no whitespace-only orphan record is emitted at EOF.
/// 2. **Cross-Line Indentation Split:** If `mmap[ws_start .. ws_look_end)` contains at least
///    one `\n`, cuts immediately after the LAST `\n` (`last_nl + 1`). Vertical line breaks
///    (and any intervening blank lines) remain on the ending record, while all horizontal
///    indentation (`' '`, `'\t'`, `0x0B`, `0x0C`) on the incoming physical line starts the
///    incoming record (and any cap-straddling `\r\n` stays intact on the incoming side).
/// 3. **Same-Line Spacing:** If no `\n` occurred, absorbs horizontal inter-sentence spacing
///    (`ws_look_end`) into the ending record.
#[inline]
fn resolve_prose_ws_emit_end(mmap: &[u8], ws_start: usize, ws_look_end: usize) -> usize {
    if ws_look_end == mmap.len() {
        ws_look_end
    } else if let Some(rel_last_nl) = memrchr(b'\n', &mmap[ws_start..ws_look_end]) {
        ws_start + rel_last_nl + 1
    } else {
        ws_look_end
    }
}

/// Shared structural-newline predicate (`specs\Delta_v17_WST.txt` §1.3 Rows 34–36, Option 2A).
/// Precondition: `mmap[nl_pos] == b'\n'`.
/// - Under `SoftWrapped`: every `\n` is an intentional carriage/paragraph break.
/// - Under `HardWrapped`: compares `prev_raw` (the line ending at `nl_pos`) against `next_raw`
///   (the line following `nl_pos`) via `is_hardwrapped_line_pair_structural_break`.
#[inline]
pub fn is_prose_structural_newline_at(
    mmap: &[u8],
    nl_pos: usize,
    wrap_prior: ProseWrapPrior,
) -> bool {
    match wrap_prior {
        ProseWrapPrior::SoftWrapped => true,
        ProseWrapPrior::HardWrapped => {
            // Single trailing `\n` at true file EOF stays attached to final unit (not a break)
            if nl_pos + 1 >= mmap.len() {
                false
            } else {
                let prev_start = memrchr(b'\n', &mmap[..nl_pos])
                    .map(|p| p + 1)
                    .unwrap_or(0);
                let prev_raw = strip_cr(&mmap[prev_start..nl_pos]);

                let after_nl = nl_pos + 1;
                let next_nl = memchr(b'\n', &mmap[after_nl..])
                    .map(|o| after_nl + o)
                    .unwrap_or(mmap.len());
                let next_raw = strip_cr(&mmap[after_nl..next_nl]);

                is_hardwrapped_line_pair_structural_break(prev_raw, next_raw)
            }
        }
    }
}

/// Checks whether byte `mmap[pos]` (`. ! ?` or `\n`) triggers a natural Prose boundary
/// (`PunctUpper` or `ParagraphBreak`).
///
/// - `unit_start`: start offset of the current unit (used to bound any preceding whitespace
///   on `ParagraphBreak` so total trailing `WS_LOCKED` never exceeds `MAX_TRAILING_WS_BYTES = 512`,
///   and `chunk_start` when called from the reader seam-snapper).
/// - `max_end`: upper clamp for the emitted record slice (`chunk_end` in worker, `mmap.len()` in
///   reader). Lookahead inspects `mmap` up to `mmap.len()` so a worker whose `chunk_end` snapped
///   to `last_nl + 1` still sees the BOS capital across the next chunk's leading indentation, and
///   accepts the boundary iff `emit_end <= max_end`.
///
/// Returns `Some((emit_end, boundary_type))` if a natural boundary fires at `pos` with `emit_end <= max_end`.
#[inline]
pub fn try_prose_boundary_at(
    mmap: &[u8],
    unit_start: usize,
    pos: usize,
    max_end: usize,
    wrap_prior: ProseWrapPrior,
) -> Option<(usize, BoundaryType)> {
    let b = mmap[pos];

    // 1. Punctuation EOS (`16A` + `16B` + `Ledger F2` + Claude 172 Break Precedence + Incoming-Line Indent)
    if matches!(b, b'.' | b'!' | b'?') {
        // Ledger B7: Abbreviation check FIRST before delimiter/whitespace lookahead
        if b == b'.' && preceding_word_matches_abbrev(mmap, pos) {
            return None;
        }

        // Step `close_end` past `16A` closing delimiters (up to MAX_CLOSING_DELIM_BYTES = 32)
        let mut close_end = pos + 1;
        let close_cap = (pos + 1 + MAX_CLOSING_DELIM_BYTES).min(mmap.len());
        while close_end < close_cap {
            let dlen = closing_delim_len_at(mmap, close_end);
            if dlen > 0 && close_end + dlen <= close_cap {
                close_end += dlen;
            } else {
                break;
            }
        }

        // Step `ws_look_end` past `WS_LOCKED` (up to MAX_TRAILING_WS_BYTES = 512) in `mmap`
        let mut ws_look_end = close_end;
        let ws_cap = (close_end + MAX_TRAILING_WS_BYTES).min(mmap.len());
        while ws_look_end < ws_cap && is_locked_whitespace(mmap[ws_look_end]) {
            ws_look_end += 1;
        }

        // Ledger F2 (Changed by Matthew, Dec 9, 2026): Period `.` requires >= 1 byte of
        // `WS_LOCKED` (space, tab, `\n`, `\r`, 0x0B, 0x0C) after any `16A` closing delimiters
        // unless at true file EOF (`ws_look_end == mmap.len()`). `!` and `?` remain `(0+ WS)`.
        if b == b'.' && ws_look_end == close_end && ws_look_end < mmap.len() {
            return None;
        }

        // Step `open_end` past `16B` opening delimiters in full `mmap` (lookahead across chunk seam!)
        let mut open_end = ws_look_end;
        while open_end < mmap.len() {
            let olen = opening_delim_len_at(mmap, open_end);
            if olen > 0 {
                open_end += olen;
            } else {
                break;
            }
        }

        // Fire if `ws_look_end` reached true file EOF (`mmap.len()`) OR `is_bos_constellation(mmap, open_end)`
        if ws_look_end == mmap.len() || is_bos_constellation(mmap, open_end) {
            // Claude 172 Paragraph-Break Precedence: if the scanned boundary whitespace
            // `[close_end .. ws_look_end)` crossed a structural carriage break under `wrap_prior`,
            // classify the boundary as `ParagraphBreak` (`delta = 2` on next record) rather
            // than `PunctUpper` (`delta = 1`).
            let crossed_structural_break = memchr_iter(b'\n', &mmap[close_end..ws_look_end])
                .any(|rel_nl| is_prose_structural_newline_at(mmap, close_end + rel_nl, wrap_prior));
            let btype = if crossed_structural_break {
                BoundaryType::ParagraphBreak
            } else {
                BoundaryType::PunctUpper
            };
            let emit_end = resolve_prose_ws_emit_end(mmap, close_end, ws_look_end);
            if emit_end > max_end {
                return None;
            }
            return Some((emit_end, btype));
        }
        return None;
    }

    // 2. Structural Break (`\n` under `SoftWrapped` or `HardWrapped`)
    if b == b'\n' && is_prose_structural_newline_at(mmap, pos, wrap_prior) {
        // Measure any contiguous `WS_LOCKED` immediately preceding `\n` (e.g. `\r` in `\r\n`
        // or trailing spaces) so total trailing WS in the record stays <= 512 bytes.
        let mut ws_run_start = pos;
        while ws_run_start > unit_start && is_locked_whitespace(mmap[ws_run_start - 1]) {
            if pos - (ws_run_start - 1) >= MAX_TRAILING_WS_BYTES {
                break;
            }
            ws_run_start -= 1;
        }
        let already_ws = pos - ws_run_start;
        if already_ws >= MAX_TRAILING_WS_BYTES {
            // Pathological >=512B whitespace run right before `\n`: do not absorb past `\n`;
            // if `pos + 1 - unit_start <= MAX_PROSE_BYTES`, `decode_denc_v17` allows arbitrary WS
            // inside <= 2048B records, otherwise defer to whale cap.
            if pos + 1 - unit_start <= MAX_PROSE_BYTES {
                let emit_end = pos + 1;
                if emit_end > max_end {
                    return None;
                }
                return Some((emit_end, BoundaryType::ParagraphBreak));
            } else {
                return None;
            }
        }

        let remaining_ws_budget = MAX_TRAILING_WS_BYTES - already_ws;
        let mut ws_look_end = (pos + 1).min(mmap.len());
        let ws_cap = (pos + remaining_ws_budget).min(mmap.len());
        while ws_look_end < ws_cap && is_locked_whitespace(mmap[ws_look_end]) {
            ws_look_end += 1;
        }
        let emit_end = resolve_prose_ws_emit_end(mmap, pos, ws_look_end);
        if emit_end > max_end {
            return None;
        }
        return Some((emit_end, BoundaryType::ParagraphBreak));
    }

    None
}

/// Fast-path reader helper (`O(1)` 4 KB page touch — preserves `Queue Depth = 8` parallel worker `mmap` faults):
/// Searches `trigger_pos in [search_start .. search_end)` (`search_end <= mmap.len()`) for the first
/// natural Prose boundary whose `(emit_end, boundary_type)` from `try_prose_boundary_at` is **identical**
/// under both `ProseWrapPrior::SoftWrapped` and `ProseWrapPrior::HardWrapped`.
///
/// Guard 1 (Single Boundary Authority): Calls `try_prose_boundary_at` directly (zero copied boundary rules).
/// For `\n` candidates, requires the byte immediately preceding `\n` (or preceding `\r\n`) not to be
/// `WS_LOCKED`, ensuring `already_ws` (`0` or `1`) is independent of `unit_start`.
pub fn find_prior_invariant_prose_seam_in_window(
    mmap: &[u8],
    chunk_start: usize,
    search_start: usize,
    search_end: usize,
) -> Option<(usize, u8)> {
    let mut pos = search_start.min(mmap.len());
    let limit = search_end.min(mmap.len());

    while pos < limit {
        let b = mmap[pos];
        if matches!(b, b'.' | b'!' | b'?' | b'\n') {
            if b == b'\n' {
                let prev_non_cr = if pos > chunk_start && mmap[pos - 1] == b'\r' {
                    pos - 1
                } else {
                    pos
                };
                if prev_non_cr > chunk_start && is_locked_whitespace(mmap[prev_non_cr - 1]) {
                    pos += 1;
                    continue;
                }
            }

            if let Some((soft_end, soft_btype)) = try_prose_boundary_at(
                mmap,
                chunk_start,
                pos,
                mmap.len(),
                ProseWrapPrior::SoftWrapped,
            ) {
                if soft_end > chunk_start {
                    if let Some((hard_end, hard_btype)) = try_prose_boundary_at(
                        mmap,
                        chunk_start,
                        pos,
                        mmap.len(),
                        ProseWrapPrior::HardWrapped,
                    ) {
                        if soft_end == hard_end && soft_btype == hard_btype {
                            let next_delta = match soft_btype {
                                BoundaryType::ParagraphBreak => 2,
                                _ => 1,
                            };
                            return Some((soft_end, next_delta));
                        }
                    }
                }
            }
        }
        pos += 1;
    }
    None
}

/// Reader-thread fallback helper: searches `trigger_pos in [search_start .. search_end)` (`search_end <= mmap.len()`)
/// for the first natural Prose boundary under a resolved `wrap_prior`, returning `(seam_end, incoming_delta_for_next_chunk)`.
///
/// Guarantees S004 Trap A & Trap B + S009 Seam Invariance parity: `seam_end` uses the exact same
/// `<= 32B` delimiter, `<= 512B` `WS_LOCKED` lookahead, and `last_nl + 1` incoming-indent split
/// as the worker scanner, and never returns `seam_end == search_start`.
pub fn find_prose_seam_in_window(
    mmap: &[u8],
    chunk_start: usize,
    search_start: usize,
    search_end: usize,
    wrap_prior: ProseWrapPrior,
) -> Option<(usize, u8)> {
    let mut pos = search_start.min(mmap.len());
    let limit = search_end.min(mmap.len());

    while pos < limit {
        let b = mmap[pos];
        if matches!(b, b'.' | b'!' | b'?' | b'\n') {
            if let Some((ws_end, btype)) =
                try_prose_boundary_at(mmap, chunk_start, pos, mmap.len(), wrap_prior)
            {
                if ws_end > chunk_start {
                    let next_delta = match btype {
                        BoundaryType::ParagraphBreak => 2,
                        _ => 1,
                    };
                    return Some((ws_end, next_delta));
                }
            }
        }
        pos += 1;
    }
    None
}

// ────────────────────────────────────────────────────────────────────────────────
// Prose Scanner (Exposed with `allow_avx2` toggle for Gate 5 AVX-2 == Scalar Parity)
// ────────────────────────────────────────────────────────────────────────────────

pub fn scan_next_unit_prose_with_avx2(
    mmap: &[u8],
    mut pos: usize,
    chunk_end: usize,
    wrap_prior: ProseWrapPrior,
    allow_avx2: bool,
) -> ScanResult {
    let start = pos; // Ledger A1: Always start at incoming pos — never forward-seek.
    let limit = chunk_end.min(mmap.len());

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = allow_avx2 && std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = allow_avx2;

    while pos < limit {
        // 1. IMMEDIATE WHALE CAP GUARD (`>=`, Ledger C6 & E5)
        if pos - start >= MAX_PROSE_BYTES {
            let window_end = (start + MAX_PROSE_BYTES).min(limit);
            let window = &mmap[start..window_end];

            let mut longest_ws_run = 0usize;
            let mut current_ws_run = 0usize;
            let mut symbol_count = 0usize;
            let mut eos_candidate_count = 0usize;
            for (i, &wb) in window.iter().enumerate() {
                if is_locked_whitespace(wb) {
                    current_ws_run += 1;
                    longest_ws_run = longest_ws_run.max(current_ws_run);
                } else {
                    current_ws_run = 0;
                }
                if !wb.is_ascii_alphanumeric() && !is_locked_whitespace(wb) {
                    symbol_count += 1;
                }
                if matches!(wb, b'.' | b'!' | b'?') {
                    let next = i + 1;
                    if next >= window.len() || is_locked_whitespace(window[next]) {
                        eos_candidate_count += 1;
                    }
                }
            }

            const WS_RUN_THRESHOLD: usize = 512;
            const SYMBOL_DENSITY_THRESHOLD: f32 = 0.15;
            const EOS_DENSITY_THRESHOLD: f32 = 0.005;
            let window_len = window.len().max(1) as f32;
            let symbol_density = symbol_count as f32 / window_len;
            let eos_density = eos_candidate_count as f32 / window_len;
            let is_pathological = longest_ws_run >= WS_RUN_THRESHOLD
                || (symbol_density >= SYMBOL_DENSITY_THRESHOLD
                    && eos_density <= EOS_DENSITY_THRESHOLD);

            let split = if is_pathological {
                // UTF-8-safe cut so pathological/no-WS 2048B splits never bisect multibyte chars (Finding #2)
                let cut = find_safe_utf8_cut_backward(mmap, window_end, start + 1);
                if cut > start { cut } else { window_end }
            } else {
                let mut ws_split = window_end;
                while ws_split > start && !is_locked_whitespace(mmap[ws_split - 1]) {
                    ws_split -= 1;
                }
                if ws_split == start {
                    // Dense CJK / emoji / continuous text with zero ASCII whitespace: UTF-8-safe cut (Finding #2)
                    let cut = find_safe_utf8_cut_backward(mmap, window_end, start + 1);
                    if cut > start { cut } else { window_end }
                } else {
                    ws_split
                }
            };

            // Ledger A2: ForcedSplit always maintains `end == next_pos`
            return ScanResult {
                start,
                end: split,
                next_pos: split,
                boundary_type: BoundaryType::ForcedSplit,
                newline_type: 0,
            };
        }

        // 2. AVX-2 fast path — skip 32 non-trigger bytes at a time, clamped to `start + MAX_PROSE_BYTES` (Ledger C6)
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx2 {
                let cap_boundary = start + MAX_PROSE_BYTES;
                if pos < cap_boundary && cap_boundary - pos >= 32 && pos + 32 <= limit {
                    let offset = unsafe { find_structural_byte_avx2(&mmap[pos..]) };
                    match offset {
                        None => {
                            pos += 32;
                            continue;
                        }
                        Some(o) => {
                            pos += o;
                        }
                    }
                }
            }
        }

        let b = mmap[pos];
        if matches!(b, b'.' | b'!' | b'?' | b'\n') {
            if let Some((ws_end, btype)) =
                try_prose_boundary_at(mmap, start, pos, limit, wrap_prior)
            {
                if pos >= start + MAX_PROSE_BYTES {
                    pos = start + MAX_PROSE_BYTES;
                    continue;
                }
                return ScanResult {
                    start,
                    end: ws_end,
                    next_pos: ws_end,
                    boundary_type: btype,
                    newline_type: 0,
                };
            }
        }

        pos += 1;
    }

    ScanResult {
        start,
        end: limit,
        next_pos: limit,
        boundary_type: BoundaryType::Eof,
        newline_type: 0,
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Code Scanner (Mechanical Line Framing + 2,048-Byte UTF-8-Safe Guard — Ledger A4, F3 + Finding #18)
// ────────────────────────────────────────────────────────────────────────────────

fn scan_next_unit_code(mmap: &[u8], pos: usize, chunk_end: usize) -> ScanResult {
    let start = pos;
    let slice_limit = chunk_end.min(mmap.len());
    let bounded = &mmap[..slice_limit];

    // Ledger F3 (changed by Matthew, Dec 11, 2026 — supersedes B10):
    // Bound SIMD `memchr2` newline search strictly to `MAX_CODE_BYTES + 1` (`2,049` bytes)
    // while passing `bounded` (`..slice_limit`) to `extract_newline_sequence`, so:
    //   1. Arbitrary lone `\r` bytes remain inside payload (`while` loop, Ledger A4 / Finding #18),
    //   2. An exact 2,048-byte line ending in `\r\n` (`\r` at `start + 2048`, `\n` at `start + 2049`)
    //      resolves cleanly as `BoundaryType::Newline` (`newline_type = 2`, `len = 2048`, `C = 0`),
    //   3. Oversized `> 2,048B` lines (e.g. embedded `bzip2` / base64 blobs) run in O(1) per step
    //      and emit UTF-8-safe `ForcedSplit` gravel (`1,024 <= len <= 2,048`).
    let search_limit = (start + MAX_CODE_BYTES + 1).min(slice_limit);
    let mut cursor = pos;
    while cursor < search_limit {
        match memchr2(b'\n', b'\r', &bounded[cursor..search_limit]) {
            Some(offset) => {
                let i = cursor + offset;
                let (nl_type, nl_len) = extract_newline_sequence(bounded, i);
                if nl_type != 0 {
                    return ScanResult {
                        start,
                        end: i,
                        next_pos: i + nl_len,
                        boundary_type: BoundaryType::Newline,
                        newline_type: nl_type,
                    };
                }
                // Lone `\r` (Ledger A4) — stay in payload and continue scanning!
                cursor = i + 1;
            }
            None => break,
        }
    }

    if slice_limit - start > MAX_CODE_BYTES {
        let cut = find_safe_utf8_cut_backward(
            bounded,
            start + MAX_CODE_BYTES,
            start + SOFT_CUT_TARGET,
        );
        return ScanResult {
            start,
            end: cut,
            next_pos: cut,
            boundary_type: BoundaryType::ForcedSplit,
            newline_type: 0,
        };
    }

    ScanResult {
        start,
        end: slice_limit,
        next_pos: slice_limit,
        boundary_type: BoundaryType::Eof,
        newline_type: 0,
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Entropic Scanner (Newline + 2,048-Byte UTF-8-Safe Guard — Ledger B8, E3)
// ────────────────────────────────────────────────────────────────────────────────

fn scan_next_unit_entropic(mmap: &[u8], pos: usize, chunk_end: usize) -> ScanResult {
    let start = pos;
    let slice_limit = chunk_end.min(mmap.len());
    let bounded = &mmap[..slice_limit];

    // Ledger B8: Bounded search strictly to `MAX_ENTROPIC_BYTES + 1`
    let search_limit = (start + MAX_ENTROPIC_BYTES + 1).min(slice_limit);
    let mut i = pos;
    let (mut nl_pos_found, mut nl_type_found, mut nl_len_found) = (usize::MAX, 0u8, 0usize);
    while i < search_limit {
        let (nl_type, nl_len) = extract_newline_sequence(bounded, i);
        if nl_type != 0 {
            nl_pos_found = i;
            nl_type_found = nl_type;
            nl_len_found = nl_len;
            break;
        }
        i += 1;
    }

    let mut end = if nl_pos_found == usize::MAX {
        slice_limit
    } else {
        nl_pos_found
    };
    let mut boundary = if nl_pos_found == usize::MAX {
        BoundaryType::Eof
    } else {
        BoundaryType::Newline
    };
    let mut newline_type = if nl_pos_found == usize::MAX {
        0
    } else {
        nl_type_found
    };

    if end - start > MAX_ENTROPIC_BYTES {
        // Ledger E3: Keep `start + MAX_ENTROPIC_BYTES` and `start + SOFT_CUT_TARGET` untouched
        let cut = find_safe_utf8_cut_backward(
            bounded,
            start + MAX_ENTROPIC_BYTES,
            start + SOFT_CUT_TARGET,
        );
        end = cut;
        boundary = BoundaryType::ForcedSplit;
        newline_type = 0;
    }

    ScanResult {
        start,
        end,
        next_pos: end
            + if boundary == BoundaryType::Newline {
                nl_len_found
            } else {
                0
            },
        boundary_type: boundary,
        newline_type,
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Unit Tests (Preserved V16 Floor + V17 Decision 1/2/Finding #2/#18/#19/F2/F3/172/S009)
// ────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_crlf_split() {
        let b = b"line1\r\nline2\n";
        let r = scan_next_unit(b, 0, Mode::Code);

        assert_eq!(r.end, 5);
        assert_eq!(r.next_pos, 7);
        assert_eq!(r.boundary_type, BoundaryType::Newline);
        assert_eq!(r.newline_type, 2);
    }

    #[test]
    fn code_2048_cap_splits_boulders_into_utf8_safe_gravel_and_preserves_exact_2048_crlf() {
        // 1. Exact 2,048-byte line ending in `\r\n` must emit a single natural Newline (CRLF), NOT ForcedSplit!
        let mut exact_crlf = vec![b'x'; MAX_CODE_BYTES];
        exact_crlf.extend_from_slice(b"\r\nnext()\n");
        let r_exact = scan_next_unit(&exact_crlf, 0, Mode::Code);
        assert_eq!(r_exact.boundary_type, BoundaryType::Newline);
        assert_eq!(r_exact.newline_type, 2);
        assert_eq!(r_exact.end - r_exact.start, MAX_CODE_BYTES);
        assert_eq!(r_exact.next_pos, MAX_CODE_BYTES + 2);

        // 2. Multibyte UTF-8 Code line > 2,048B where byte 2,048 lands mid-emoji:
        //    never bisects UTF-8 and terminates cleanly at final `\r\n`.
        let mut utf8_code = String::from("# ");
        utf8_code.push_str(&"🔥".repeat(700)); // 2 + 2800 = 2802 bytes + CRLF
        utf8_code.push_str("\r\n");
        let ubytes = utf8_code.as_bytes();
        let r1 = scan_next_unit(ubytes, 0, Mode::Code);
        assert_eq!(r1.boundary_type, BoundaryType::ForcedSplit);
        assert_eq!(r1.newline_type, 0);
        assert_eq!(r1.end, r1.next_pos);
        assert!((SOFT_CUT_TARGET..=MAX_CODE_BYTES).contains(&(r1.end - r1.start)));
        assert!(std::str::from_utf8(&ubytes[r1.start..r1.end]).is_ok());

        let r2 = scan_next_unit(ubytes, r1.next_pos, Mode::Code);
        assert_eq!(r2.boundary_type, BoundaryType::Newline);
        assert_eq!(r2.newline_type, 2);
        assert!(std::str::from_utf8(&ubytes[r2.start..r2.end]).is_ok());
        assert_eq!(r2.next_pos, ubytes.len());

        // 3. Raw non-UTF-8 binary `#BZh91AY&SY...` bzip2 fatberg comment line (> 5,000B, zero `\n`):
        //    splits cleanly into `<= 2048B` gravel with zero dropped bytes.
        let mut fatberg: Vec<u8> = b"#BZh91AY&SY".to_vec();
        for k in 0..5200u32 {
            let mut byte = ((k.wrapping_mul(73) ^ 0xA5) & 0xFF) as u8;
            if byte == b'\n' || byte == b'\r' {
                byte = 0xFE;
            }
            fatberg.push(byte);
        }
        fatberg.extend_from_slice(b"\r\n");

        let mut cursor = 0usize;
        let mut reconstructed = Vec::with_capacity(fatberg.len());
        let mut pieces = 0usize;
        while cursor < fatberg.len() {
            let r = scan_next_unit(&fatberg, cursor, Mode::Code);
            assert!(r.end - r.start <= MAX_CODE_BYTES);
            reconstructed.extend_from_slice(&fatberg[r.start..r.end]);
            match r.newline_type {
                1 => reconstructed.push(b'\n'),
                2 => reconstructed.extend_from_slice(b"\r\n"),
                _ => {}
            }
            cursor = r.next_pos;
            pieces += 1;
        }
        assert!(pieces >= 3);
        assert_eq!(reconstructed, fatberg);
    }

    #[test]
    fn entropic_forced_split_bounds() {
        let b = vec![b'x'; 3000];
        let r = scan_next_unit(&b, 0, Mode::Entropic);

        assert_eq!(r.boundary_type, BoundaryType::ForcedSplit);
        assert!(r.end - r.start >= SOFT_CUT_TARGET);
        assert!(r.end - r.start <= MAX_ENTROPIC_BYTES);
    }

    #[test]
    fn prose_dialogue_16a_16b_split() {
        // Decision 1 (16A + 16B): Closing quote + trailing space stay with first sentence;
        // opening quote begins second sentence.
        let b = b"\"He said.\" \"She replied.\"";
        let r1 = scan_next_unit(b, 0, Mode::Prose);
        assert_eq!(&b[r1.start..r1.end], b"\"He said.\" ");
        assert_eq!(r1.boundary_type, BoundaryType::PunctUpper);

        let r2 = scan_next_unit(b, r1.next_pos, Mode::Prose);
        assert_eq!(&b[r2.start..r2.end], b"\"She replied.\"");
        assert_eq!(r2.boundary_type, BoundaryType::PunctUpper);
    }

    #[test]
    fn prose_starts_at_pos_zero() {
        // Ledger A1: No BOS forward-seek — start must be 0 even if first byte is not uppercase
        let b = b"{\"key\": \"value\"} Some sentence here.";
        let r = scan_next_unit(b, 0, Mode::Prose);

        assert_eq!(r.start, 0);
    }

    #[test]
    fn prose_abbrev_no_split() {
        // Ledger B7: "Mr. Smith went home." must be one unit, including when quoted ("Mr." Smith)
        let b = b"Mr. Smith went home.";
        let r = scan_next_unit(b, 0, Mode::Prose);

        assert_eq!(r.boundary_type, BoundaryType::PunctUpper);
        assert_eq!(r.end, b.len());
    }

    #[test]
    fn prose_stateless_quotes_split_interior_sentences() {
        // Decision 1 (B12): Quote suppression retired; multi-sentence quotes split cleanly
        let b = b"She said \"Hello. World.\" Done.";
        let r1 = scan_next_unit(b, 0, Mode::Prose);
        assert_eq!(&b[r1.start..r1.end], b"She said \"Hello. ");
        let r2 = scan_next_unit(b, r1.next_pos, Mode::Prose);
        assert_eq!(&b[r2.start..r2.end], b"World.\" ");
        let r3 = scan_next_unit(b, r2.next_pos, Mode::Prose);
        assert_eq!(&b[r3.start..r3.end], b"Done.");
    }

    #[test]
    fn code_lone_cr_in_payload_including_multiple_crs() {
        // Ledger A4 + Finding #18 (Calder counterexample `alpha\rbeta\rgamma\nend`)
        let b = b"alpha\rbeta\rgamma\nend";
        let r = scan_next_unit(b, 0, Mode::Code);

        assert_eq!(r.end, 16);
        assert_eq!(&b[r.start..r.end], b"alpha\rbeta\rgamma");
        assert_eq!(r.next_pos, 17);
        assert_eq!(r.newline_type, 1);
    }

    #[test]
    fn prose_utf8_whale_cap_never_bisects_multibyte_char() {
        // Finding #2: Continuous 3-byte CJK or 4-byte emoji without whitespace
        let text = "🔥".repeat(600); // 600 * 4 = 2400 bytes, 2048 is divisible by 4; shift by 1 byte!
        let mut shifted = String::from("A");
        shifted.push_str(&text); // 1 + 2400 = 2401 bytes; byte 2048 lands mid-4-byte emoji!
        let bytes = shifted.as_bytes();
        let r = scan_next_unit(bytes, 0, Mode::Prose);
        assert_eq!(r.boundary_type, BoundaryType::ForcedSplit);
        assert_eq!(r.end, r.next_pos); // Ledger A2
        assert!(r.end <= MAX_PROSE_BYTES);
        assert!(std::str::from_utf8(&bytes[r.start..r.end]).is_ok());
        assert!(std::str::from_utf8(&bytes[r.next_pos..]).is_ok());
    }

    #[test]
    fn prose_period_ended_paragraph_emits_paragraph_break_and_keeps_incoming_indent_on_new_line() {
        // Claude 172 Paragraph-Break Precedence + S009 Incoming-Line Indentation Ownership:
        // 1. SoftWrapped (e.g. Wikitext): `. \r\n\r\n Capital` -> ParagraphBreak (`delta = 2` next),
        //    cutting at `last_nl + 1` so the leading space after `\r\n\r\n` belongs to the third unit.
        let soft = b"First sentence. Second ends paragraph. \r\n\r\n Third starts new paragraph.";
        let s1 = scan_next_unit_in_chunk(soft, 0, soft.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&soft[s1.start..s1.end], b"First sentence. ");
        assert_eq!(s1.boundary_type, BoundaryType::PunctUpper);

        let s2 = scan_next_unit_in_chunk(soft, s1.next_pos, soft.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&soft[s2.start..s2.end], b"Second ends paragraph. \r\n\r\n");
        assert_eq!(s2.boundary_type, BoundaryType::ParagraphBreak);

        let s3 = scan_next_unit_in_chunk(soft, s2.next_pos, soft.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&soft[s3.start..s3.end], b" Third starts new paragraph.");

        // 2. HardWrapped (e.g. 70-col Project Gutenberg):
        //    - Flush 70-col margin wrap after period (`.\nFlush`) -> PunctUpper (`delta = 1` next)
        //    - Blank-line break after period (`.\r\n\r\nBlankLine`) -> ParagraphBreak (`delta = 2` next)
        //    - Indented new paragraph after period (`.\n    Indented`) -> ParagraphBreak (`delta = 2` next),
        //      with all 4 leading spaces owned by `    Indented new para.`.
        let hard = b"Ends at col 70.\nFlush sentence same para.\r\n\r\nBlank-line new para.\n    Indented new para.";
        let h1 = scan_next_unit_in_chunk(hard, 0, hard.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(&hard[h1.start..h1.end], b"Ends at col 70.\n");
        assert_eq!(h1.boundary_type, BoundaryType::PunctUpper);

        let h2 = scan_next_unit_in_chunk(hard, h1.next_pos, hard.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(&hard[h2.start..h2.end], b"Flush sentence same para.\r\n\r\n");
        assert_eq!(h2.boundary_type, BoundaryType::ParagraphBreak);

        let h3 = scan_next_unit_in_chunk(hard, h2.next_pos, hard.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(&hard[h3.start..h3.end], b"Blank-line new para.\n");
        assert_eq!(h3.boundary_type, BoundaryType::ParagraphBreak);

        let h4 = scan_next_unit_in_chunk(hard, h3.next_pos, hard.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(&hard[h4.start..h4.end], b"    Indented new para.");
    }

    #[test]
    fn prose_gibbon_6space_passage_merges_wraps_and_preserves_paragraph_leading_margin() {
        // Exact real Gibbon passage (`pg731.txt` lines 17423-17438) with verbatim 6-space left margin
        let gibbon = concat!(
            "      Notwithstanding these oracles, the greatness of the Flavian\r\n",
            "      family (a name which it had pleased them to assume) was deferred\r\n",
            "      above twenty years, and the elevation of Claudius occasioned the\r\n",
            "      immediate ruin of his brother Quintilius, who possessed not\r\n",
            "      sufficient moderation or courage to descend into the private\r\n",
            "      station to which the patriotism of the late emperor had condemned\r\n",
            "      him. Without delay or reflection, he assumed the purple at\r\n",
            "      Aquileia, where he commanded a considerable force; and though his\r\n",
            "      reign lasted only seventeen days, * he had time to obtain the\r\n",
            "      sanction of the senate, and to experience a mutiny of the troops.\r\n",
            "\r\n",
            "      As soon as he was informed that the great army of the Danube had\r\n",
            "      invested the well-known valor of Aurelian with Imperial power, he\r\n",
            "      sunk under the fame and merit of his rival."
        )
        .as_bytes();

        let counts = compute_prose_wrap_prior_counts(gibbon);
        assert_eq!(counts.prior, ProseWrapPrior::HardWrapped);

        // Sentence 1: "      Notwithstanding ... condemned\r\n      him. " -> single unbroken unit!
        let r1 = scan_next_unit_in_chunk(
            gibbon,
            0,
            gibbon.len(),
            Mode::Prose,
            ProseWrapPrior::HardWrapped,
        );
        let s1 = std::str::from_utf8(&gibbon[r1.start..r1.end]).unwrap();
        assert!(
            s1.starts_with("      Notwithstanding") && s1.ends_with("condemned\r\n      him. "),
            "unexpected s1: {:?}",
            s1
        );
        assert_eq!(r1.boundary_type, BoundaryType::PunctUpper);

        // Sentence 2: "Without delay ... at\r\n      Aquileia ... troops.\r\n\r\n" -> cuts at `last_nl + 1`!
        let r2 = scan_next_unit_in_chunk(
            gibbon,
            r1.next_pos,
            gibbon.len(),
            Mode::Prose,
            ProseWrapPrior::HardWrapped,
        );
        let s2 = std::str::from_utf8(&gibbon[r2.start..r2.end]).unwrap();
        assert!(
            s2.starts_with("Without delay")
                && s2.contains("purple at\r\n      Aquileia")
                && s2.ends_with("troops.\r\n\r\n"),
            "unexpected s2: {:?}",
            s2
        );
        assert_eq!(r2.boundary_type, BoundaryType::ParagraphBreak);

        // Sentence 3 (next paragraph): owns its 6-space left margin `"      As soon as ... rival."`!
        let r3 = scan_next_unit_in_chunk(
            gibbon,
            r2.next_pos,
            gibbon.len(),
            Mode::Prose,
            ProseWrapPrior::HardWrapped,
        );
        let s3 = std::str::from_utf8(&gibbon[r3.start..r3.end]).unwrap();
        assert!(
            s3.starts_with("      As soon as") && s3.ends_with("rival."),
            "unexpected s3: {:?}",
            s3
        );
    }

    #[test]
    fn prior_invariant_prose_seam_fast_path_and_fallback_parity() {
        // 1. Flush 70-col wrap after period (`.\nFlush`) disagrees on BoundaryType (`ParagraphBreak` under SoftWrapped
        //    vs `PunctUpper` under HardWrapped), so fast path MUST skip `.\nFlush` and snap to mid-line `. Capital` (`delta = 1`)!
        let s = b"Prefix words.\nFlush sentence after wrap. Midline next sentence.\r\n\r\nNew paragraph.";
        let seam1 = find_prior_invariant_prose_seam_in_window(s, 0, 10, s.len());
        let expected_mid = s
            .windows(22)
            .position(|w| w == b"Midline next sentence.")
            .unwrap();
        assert_eq!(seam1, Some((expected_mid, 1)));

        // 2. Abbreviations (`Dr. Smith`) and period-without-WS (`U.S.A.`) are skipped via `try_prose_boundary_at` (Guard 1),
        //    while `\r\n\r\n` blank-line paragraph break snaps cleanly with `next_delta = 2`!
        let s2 = b"Met Dr. Smith in the U.S.A.today without break\r\n\r\nNext paragraph starts here.";
        let seam2 = find_prior_invariant_prose_seam_in_window(s2, 0, 4, s2.len());
        let expected_para = s2
            .windows(14)
            .position(|w| w == b"Next paragraph")
            .unwrap();
        assert_eq!(seam2, Some((expected_para, 2)));

        // 3. Unpunctuated flush-left single-spaced lines have no prior-invariant boundary -> returns `None` (triggers fallback).
        let unpunct = b"first unpunctuated flush line\nsecond unpunctuated flush line\nthird unpunctuated flush line\n";
        assert_eq!(
            find_prior_invariant_prose_seam_in_window(unpunct, 0, 10, unpunct.len()),
            None
        );
    }

    #[test]
    fn prose_carroll_jabberwocky_and_dialogue_own_incoming_line_indentation() {
        // Exact Figure 2 passage: Lewis Carroll, *Through the Looking-Glass* (pg12.txt lines 437-448, 403B CRLF)
        let carroll = concat!(
            "She puzzled over this for some time, but at last a bright thought\r\n",
            "struck her. “Why, it’s a Looking-glass book, of course! And if I hold\r\n",
            "it up to a glass, the words will all go the right way again.”\r\n",
            "\r\n",
            "This was the poem that Alice read.\r\n",
            "\r\n",
            "JABBERWOCKY.\r\n",
            "\r\n",
            "’Twas brillig, and the slithy toves\r\n",
            "    Did gyre and gimble in the wabe;\r\n",
            "All mimsy were the borogoves,\r\n",
            "    And the mome raths outgrabe."
        )
        .as_bytes();
        assert_eq!(carroll.len(), 403);

        let counts = compute_prose_wrap_prior_counts(carroll);
        assert_eq!(counts.prior, ProseWrapPrior::HardWrapped);

        let mut units = Vec::new();
        let mut pos = 0usize;
        while pos < carroll.len() {
            let r = scan_next_unit_in_chunk(
                carroll,
                pos,
                carroll.len(),
                Mode::Prose,
                ProseWrapPrior::HardWrapped,
            );
            units.push(std::str::from_utf8(&carroll[r.start..r.end]).unwrap());
            pos = r.next_pos;
        }

        assert_eq!(
            units,
            vec![
                "She puzzled over this for some time, but at last a bright thought\r\nstruck her. ",
                "“Why, it’s a Looking-glass book, of course! ",
                "And if I hold\r\nit up to a glass, the words will all go the right way again.”\r\n\r\n",
                "This was the poem that Alice read.\r\n\r\n",
                "JABBERWOCKY.\r\n\r\n",
                "’Twas brillig, and the slithy toves\r\n",
                "    Did gyre and gimble in the wabe;\r\n",
                "All mimsy were the borogoves,\r\n",
                "    And the mome raths outgrabe.",
            ]
        );

        // Indented dialogue with 16B curly opening quote after newline:
        let dlg = "He closed the door.\r\n    “Who is there?” she asked.".as_bytes();
        let d1 = scan_next_unit_in_chunk(dlg, 0, dlg.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(&dlg[d1.start..d1.end], b"He closed the door.\r\n");
        assert_eq!(d1.boundary_type, BoundaryType::ParagraphBreak);
        let d2 = scan_next_unit_in_chunk(dlg, d1.next_pos, dlg.len(), Mode::Prose, ProseWrapPrior::HardWrapped);
        assert_eq!(std::str::from_utf8(&dlg[d2.start..d2.end]).unwrap(), "    “Who is there?” she asked.");
    }

    #[test]
    fn prose_indent_cap_cases_512_ws_2048_whale_2592_ceiling_blank_lines_and_eof_guard() {
        // Cap Case A (512 <= indent < 2048): 600 spaces of leading indentation after `.\n`.
        // Lookahead at `.` hits the 512B WS cap, advances 1 byte to `\n`, cuts at `\n + 1`,
        // and delivers all 600 spaces intact to the incoming unit under both Soft and Hard priors!
        let mut case_a = b"End.\n".to_vec();
        case_a.extend(std::iter::repeat(b' ').take(600));
        case_a.extend_from_slice(b"Indented sentence.\n");
        for prior in [ProseWrapPrior::SoftWrapped, ProseWrapPrior::HardWrapped] {
            let a1 = scan_next_unit_in_chunk(&case_a, 0, case_a.len(), Mode::Prose, prior);
            assert_eq!(&case_a[a1.start..a1.end], b"End.\n");
            assert_eq!(a1.boundary_type, BoundaryType::ParagraphBreak);

            let a2 = scan_next_unit_in_chunk(&case_a, a1.next_pos, case_a.len(), Mode::Prose, prior);
            assert_eq!(a2.end - a2.start, 600 + b"Indented sentence.\n".len());
            assert!(case_a[a2.start..a2.end].starts_with(&vec![b' '; 600]));
            assert!(case_a[a2.start..a2.end].ends_with(b"Indented sentence.\n"));
        }

        // Cap Case B (indent >= 2048): 2,500 spaces of leading indentation splits via ForcedSplit
        // (`C = 1`, 2,048B) -> continuation (`delta = 0`, 452 spaces + text), keeping ending record at `Lead.\n`.
        let mut case_b = b"Lead.\n".to_vec();
        case_b.extend(std::iter::repeat(b' ').take(2500));
        case_b.extend_from_slice(b"After huge indent.");
        let b1 = scan_next_unit_in_chunk(&case_b, 0, case_b.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&case_b[b1.start..b1.end], b"Lead.\n");
        assert_eq!(b1.boundary_type, BoundaryType::ParagraphBreak);

        let b2 = scan_next_unit_in_chunk(&case_b, b1.next_pos, case_b.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(b2.boundary_type, BoundaryType::ForcedSplit);
        assert_eq!(b2.end - b2.start, MAX_PROSE_BYTES);

        let b3 = scan_next_unit_in_chunk(&case_b, b2.next_pos, case_b.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(b3.end, case_b.len());
        assert_eq!(b3.end - b3.start, (2500 - MAX_PROSE_BYTES) + b"After huge indent.".len());
        assert!(case_b[b3.start..b3.end].ends_with(b"After huge indent."));

        // Cap Case C (> 512B vertical blank lines straddling a `\r\n` pair at the 512B cap + stray blank-line spaces):
        // `"Para one.\r\n"` (`already_ws = 1` at first `\n`, `remaining_ws_budget = 511`, so `ws_cap` lands
        // right between `\r` and `\n` of the 256th `\r\n`!). `last_nl + 1` backs up before that `\r` so `\r\n`
        // is never split, trailing WS stays <= 512B, and `"    Para two."` owns all 4 leading spaces.
        let mut case_c = b"Para one.\r\n".to_vec();
        for _ in 0..300 {
            case_c.extend_from_slice(b"\r\n");
        }
        case_c.extend_from_slice(b"    Para two.");
        for prior in [ProseWrapPrior::SoftWrapped, ProseWrapPrior::HardWrapped] {
            let mut cursor = 0usize;
            let mut pieces = Vec::new();
            let mut reassembled = Vec::new();
            while cursor < case_c.len() {
                let r = scan_next_unit_in_chunk(&case_c, cursor, case_c.len(), Mode::Prose, prior);
                let slice = &case_c[r.start..r.end];
                // Never bisect `\r\n` across records
                assert_ne!(slice.last(), Some(&b'\r'), "bisected CRLF under {:?}", prior);
                assert_ne!(slice.first(), Some(&b'\n'), "orphaned LF under {:?}", prior);
                pieces.push(slice);
                reassembled.extend_from_slice(slice);
                cursor = r.next_pos;
            }
            assert_eq!(reassembled, case_c);
            assert_eq!(*pieces.last().unwrap(), b"    Para two.");
        }

        // Stray spaces on an intervening blank line stay with the blank line, never polluting incoming indent:
        let stray = b"Line A.\n   \n    Line B.";
        let st1 = scan_next_unit_in_chunk(stray, 0, stray.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&stray[st1.start..st1.end], b"Line A.\n   \n");
        let st2 = scan_next_unit_in_chunk(stray, st1.next_pos, stray.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&stray[st2.start..st2.end], b"    Line B.");

        // Cap Case D (Exact 2,592B natural ceiling with leading indentation + EOF Guard):
        // 200 leading spaces + 1,847 letters + '.' = 2,048B body + 32 ')' + 255 * "\r\n" (510B) + "  " (2B) + "Next."
        let mut case_d = vec![b' '; 200];
        case_d.extend(std::iter::repeat(b'a').take(1847));
        case_d[200] = b'A';
        case_d.push(b'.'); // index 2047 -> body_end == 2048 exact
        case_d.extend(std::iter::repeat(b')').take(32)); // close_end == 2080
        for _ in 0..255 {
            case_d.extend_from_slice(b"\r\n"); // 510B vertical WS (2080..2590)
        }
        case_d.extend_from_slice(b"  Next."); // 2 leading spaces (2590..2592, exact 512B lookahead!) + "Next."
        let d1 = scan_next_unit_in_chunk(&case_d, 0, case_d.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(d1.end, 2590);
        assert!(d1.end <= MAX_PROSE_NATURAL_CEILING);
        assert_eq!(d1.boundary_type, BoundaryType::ParagraphBreak);
        let d2 = scan_next_unit_in_chunk(&case_d, d1.next_pos, case_d.len(), Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&case_d[d2.start..d2.end], b"  Next.");

        // EOF Guard: trailing spaces after final `\n` at true file EOF stay attached (zero orphan record)
        for eof_case in [&b"Final sentence.\r\n    "[..], &b"Unpunctuated final\n    "[..]] {
            for prior in [ProseWrapPrior::SoftWrapped, ProseWrapPrior::HardWrapped] {
                let e1 = scan_next_unit_in_chunk(eof_case, 0, eof_case.len(), Mode::Prose, prior);
                assert_eq!(e1.end, eof_case.len(), "EOF guard spawned orphan under {:?}", prior);
            }
        }
    }

    #[test]
    fn prose_seam_invariance_across_indented_chunk_boundary() {
        // Reader snaps `chunk_end` to `last_nl + 1`, placing the next line's 4 spaces + `"Start..."`
        // across `chunk_end` in Chunk k+1. Worker k (`limit = chunk_end`) must still see `"Start"`
        // across the seam in `mmap` and emit `ParagraphBreak` ending at `chunk_end`.
        let corpus = b"First sentence in chunk zero. End of chunk zero.\r\n    Start of chunk one.";
        let seam = find_prior_invariant_prose_seam_in_window(corpus, 0, 30, corpus.len());
        let expected_seam = corpus
            .windows(23)
            .position(|w| w == b"    Start of chunk one.")
            .unwrap();
        assert_eq!(seam, Some((expected_seam, 2)));

        // Scan Chunk 0 with `chunk_end = expected_seam`
        let c0_r1 = scan_next_unit_in_chunk(corpus, 0, expected_seam, Mode::Prose, ProseWrapPrior::SoftWrapped);
        assert_eq!(&corpus[c0_r1.start..c0_r1.end], b"First sentence in chunk zero. ");
        let c0_r2 = scan_next_unit_in_chunk(
            corpus,
            c0_r1.next_pos,
            expected_seam,
            Mode::Prose,
            ProseWrapPrior::SoftWrapped,
        );
        assert_eq!(c0_r2.end, expected_seam);
        assert_eq!(&corpus[c0_r2.start..c0_r2.end], b"End of chunk zero.\r\n");
        assert_eq!(c0_r2.boundary_type, BoundaryType::ParagraphBreak);

        // Scan Chunk 1 starting at `expected_seam`
        let c1_r1 = scan_next_unit_in_chunk(
            corpus,
            expected_seam,
            corpus.len(),
            Mode::Prose,
            ProseWrapPrior::SoftWrapped,
        );
        assert_eq!(&corpus[c1_r1.start..c1_r1.end], b"    Start of chunk one.");
    }
}
