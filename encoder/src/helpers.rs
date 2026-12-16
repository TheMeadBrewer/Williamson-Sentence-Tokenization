// helpers.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Section 1: Stateless Boundary, UTF-8, Delimiter, & Line-Predicate Helpers
//
// Closes Decision 1 (16A / 16B / order-independent UTF-8 lookbehind), Finding #3
// (zero-allocation stack buffer in `preceding_word_matches_abbrev`), shares
// exact line predicates between `scanner.rs` and `calibrate_wrap_prior.rs` (Claude 171a #5),
// and adds S005/S006 / Claude 172 Margin-Relative Platen & Verse-Preserving Helpers (`Option 2A`).
//
// Preserves Ledger Invariants:
//   - A3: `find_safe_utf8_cut_backward` early return at `return_limit == bytes.len()`.
//   - A4: Lone `\r` is payload (`extract_newline_sequence` returns `(0, 0)`) and kills BOS.
//   - B1: `is_word_boundary` treats `pos >= len` as a boundary.
//   - B6: `is_bos_constellation` uses full Unicode `char::is_uppercase()`.
//   - B7: Exact 20-entry locked abbreviation list (zero heap allocation).
//
// Verum Super Omnia

/// Full locked whitespace set (`0x20` + `0x09..=0x0D`, includes `\n` and `\r`).
pub const WS_FULL: [u8; 6] = [0x20, 0x09, 0x0A, 0x0B, 0x0C, 0x0D];

/// Reduced whitespace set for BOS look-behind only (excludes `\n` and `\r` — Ledger A4).
pub const WS_BOS_LOOKBEHIND: [u8; 4] = [0x20, 0x09, 0x0B, 0x0C];

/// Right-margin platen column threshold separating full-width hard-wrapped prose lines
/// (`>= 60` columns, e.g. 6-space Widger / block-quote wraps onto capitalized proper nouns,
/// or 4-space first-line-indented prose returning to col 0) from short verse / stanza / TOC /
/// heading lines (`< 60` columns) whenever `prev_cols > 0 && next_cols <= prev_cols`.
pub const RIGHT_MARGIN_WRAP_COL: usize = 60;

#[inline]
pub fn is_locked_whitespace(b: u8) -> bool {
    matches!(b, 0x20 | 0x09..=0x0D)
}

#[inline]
pub fn is_bos_lookbehind_ws(b: u8) -> bool {
    matches!(b, 0x20 | 0x09 | 0x0B | 0x0C)
}

/// 1. `extract_newline_sequence`
/// Contract: Identify newline pattern at `pos`.
/// Returns `(newline_type: u8, bytes_consumed: usize)`:
/// - `pos >= len` -> `(0, 0)`
/// - `\r\n` -> `(2, 2)`  // CRLF
/// - `\n`   -> `(1, 1)`  // LF
/// - Otherwise (including lone `\r`) -> `(0, 0)` (Ledger A4)
/// Never returns `3` (reserved).
#[inline]
pub fn extract_newline_sequence(bytes: &[u8], pos: usize) -> (u8, usize) {
    if pos >= bytes.len() {
        return (0, 0);
    }
    if bytes[pos..].starts_with(b"\r\n") {
        return (2, 2);
    }
    if bytes[pos] == b'\n' {
        return (1, 1);
    }
    (0, 0)
}

/// 2. `find_safe_utf8_cut_backward` (Ledger A3)
/// Contract: Find largest safe UTF-8 boundary position `p` where `min_pos <= p <= min(target_pos, len)`.
/// - `bytes.is_empty()` -> `0`
/// - `return_limit == bytes.len()` is always safe (past last byte, nothing split — early return before indexing)
/// - Safe boundary: `p == 0` OR `bytes[p]` is not a UTF-8 continuation byte (`0b10xxxxxx`)
/// - Search backward from `return_limit` to `min_limit` inclusive; if none found, return `min_limit`.
pub fn find_safe_utf8_cut_backward(bytes: &[u8], target_pos: usize, min_pos: usize) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let return_limit = std::cmp::min(target_pos, bytes.len());
    let min_limit = std::cmp::min(min_pos, return_limit);
    // Position == bytes.len() is always safe — past the last byte, nothing is split (Ledger A3)
    if return_limit == bytes.len() {
        return return_limit;
    }
    if return_limit == 0 || (bytes[return_limit] & 0b11000000) != 0b10000000 {
        return return_limit;
    }
    let mut p = return_limit;
    while p > min_limit {
        p -= 1;
        if (bytes[p] & 0b11000000) != 0b10000000 {
            return p;
        }
    }
    min_limit
}

/// 3. `is_mid_word_apostrophe` (Preserved V16 floor helper)
pub fn is_mid_word_apostrophe(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 || pos >= bytes.len() {
        return false;
    }
    let prev_is_alnum = bytes[pos - 1].is_ascii_alphanumeric();
    let next_is_alnum = (pos + 1 < bytes.len()) && bytes[pos + 1].is_ascii_alphanumeric();
    prev_is_alnum && next_is_alnum
}

/// 4. `is_word_boundary` (Preserved V16 floor helper — Ledger B1)
pub fn is_word_boundary(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 || pos >= bytes.len() {
        return true;
    }
    let is_ws_or_punct = |b: u8| -> bool {
        WS_FULL.contains(&b) || (b.is_ascii_punctuation() && !b.is_ascii_alphanumeric())
    };
    if is_ws_or_punct(bytes[pos - 1]) {
        return true;
    }
    if pos + 1 >= bytes.len() || is_ws_or_punct(bytes[pos + 1]) {
        return true;
    }
    false
}

// ============================================================================
// Decision 1: 16A Closing & 16B Opening Delimiter Helpers (ASCII + 3-Byte UTF-8)
// ============================================================================

/// If `bytes[pos..]` begins with a `16A` closing delimiter:
/// - ASCII: `"` `'` `)` `]` `}` (1 byte)
/// - UTF-8: `’` (`0xE2 0x80 0x99`, U+2019) or `”` (`0xE2 0x80 0x9D`, U+201D) (3 bytes)
/// returns its byte width (`1` or `3`), otherwise `0`.
#[inline]
pub fn closing_delim_len_at(bytes: &[u8], pos: usize) -> usize {
    if pos >= bytes.len() {
        return 0;
    }
    match bytes[pos] {
        b'"' | b'\'' | b')' | b']' | b'}' => 1,
        0xE2 if pos + 3 <= bytes.len()
            && bytes[pos + 1] == 0x80
            && matches!(bytes[pos + 2], 0x99 | 0x9D) =>
        {
            3
        }
        _ => 0,
    }
}

/// If `bytes[..end]` ends with a `16A` closing delimiter, returns its byte width (`1` or `3`), else `0`.
#[inline]
pub fn closing_delim_len_ending_at(bytes: &[u8], end: usize) -> usize {
    if end == 0 || end > bytes.len() {
        return 0;
    }
    let b = bytes[end - 1];
    if matches!(b, b'"' | b'\'' | b')' | b']' | b'}') {
        return 1;
    }
    if end >= 3
        && bytes[end - 3] == 0xE2
        && bytes[end - 2] == 0x80
        && matches!(b, 0x99 | 0x9D)
    {
        return 3
    } else {
        0
    }
}

/// If `bytes[pos..]` begins with a `16B` opening delimiter:
/// - ASCII: `"` `'` `(` `[` `{` (1 byte)
/// - UTF-8: `‘` (`0xE2 0x80 0x98`, U+2018) or `“` (`0xE2 0x80 0x9C`, U+201C) (3 bytes)
/// returns its byte width (`1` or `3`), otherwise `0`.
#[inline]
pub fn opening_delim_len_at(bytes: &[u8], pos: usize) -> usize {
    if pos >= bytes.len() {
        return 0;
    }
    match bytes[pos] {
        b'"' | b'\'' | b'(' | b'[' | b'{' => 1,
        0xE2 if pos + 3 <= bytes.len()
            && bytes[pos + 1] == 0x80
            && matches!(bytes[pos + 2], 0x98 | 0x9C) =>
        {
            3
        }
        _ => 0,
    }
}

/// If `bytes[..end]` ends with any `16A` or `16B` quote/bracket delimiter:
/// - ASCII: `"` `'` `(` `)` `[` `]` `{` `}` (1 byte)
/// - UTF-8: `‘` `’` `“` `”` (`0xE2 0x80 0x98 | 0x99 | 0x9C | 0x9D`, 3 bytes)
/// returns its byte width (`1` or `3`), otherwise `0`.
#[inline]
pub fn any_delim_len_ending_at(bytes: &[u8], end: usize) -> usize {
    if end == 0 || end > bytes.len() {
        return 0;
    }
    let b = bytes[end - 1];
    if matches!(b, b'"' | b'\'' | b'(' | b')' | b'[' | b']' | b'{' | b'}') {
        return 1;
    }
    if end >= 3
        && bytes[end - 3] == 0xE2
        && bytes[end - 2] == 0x80
        && matches!(b, 0x98 | 0x99 | 0x9C | 0x9D)
    {
        return 3;
    }
    0
}

/// 5. `is_bos_constellation` (Decision 1 Order-Independent Lookbehind + Ledger A4, B6)
/// Contract: Returns `true` if `pos` is a valid Prose uppercase sentence-start candidate:
/// - Valid UTF-8 char at `pos` satisfying `char::is_uppercase()` (full Unicode — Ledger B6).
/// - Walking backward from `pos` across any order-independent mix of `WS_BOS_LOOKBEHIND`
///   (`' '`, `'\t'`, `0x0B`, `0x0C`) and `16A`/`16B` quote/bracket delimiters (ASCII 1-byte
///   or UTF-8 curly quotes 3-byte) reaches:
///   - `0` (BOF),
///   - `b'\n'` (LF or CRLF), or
///   - `b'.' | b'!' | b'?'` (EOS punctuation).
/// - Lone `\r` (`0x0D`) is never in `WS_BOS_LOOKBEHIND` and immediately kills the constellation (Ledger A4).
pub fn is_bos_constellation(bytes: &[u8], pos: usize) -> bool {
    if pos >= bytes.len() {
        return false;
    }
    let b0 = bytes[pos];
    let utf8_len = if b0 < 0x80 {
        1
    } else if b0 & 0b11100000 == 0b11000000 {
        2
    } else if b0 & 0b11110000 == 0b11100000 {
        3
    } else if b0 & 0b11111000 == 0b11110000 {
        4
    } else {
        return false;
    };
    if pos + utf8_len > bytes.len() {
        return false;
    }
    let char_at_pos = match std::str::from_utf8(&bytes[pos..pos + utf8_len]) {
        Ok(s) => match s.chars().next() {
            Some(c) => c,
            None => return false,
        },
        Err(_) => return false,
    };
    if !char_at_pos.is_uppercase() {
        return false;
    }
    if pos == 0 {
        return true;
    }

    let mut back_idx = pos;
    while back_idx > 0 {
        let b = bytes[back_idx - 1];
        if is_bos_lookbehind_ws(b) {
            back_idx -= 1;
            continue;
        }
        let dlen = any_delim_len_ending_at(bytes, back_idx);
        if dlen > 0 {
            back_idx -= dlen;
            continue;
        }
        if b == b'\n' || b == b'.' || b == b'!' || b == b'?' {
            return true;
        }
        return false; // lone \r, alphanumeric, comma, etc.
    }
    true // BOF reached through valid WS and/or opening delimiters
}

/// 6. `preceding_word_matches_abbrev` (Ledger B7 — Zero-Allocation Hot-Loop Implementation)
/// Contract: Returns `true` if the word immediately before `pos` (a period) matches
/// the locked 20-entry abbreviation list (case-insensitive):
/// `mr, mrs, ms, dr, prof, rev, st, ave, inc, ltd, co, jr, sr, esq, hon, u.s, ph.d, m.d, gen, rep`
///
/// Implementation: Uses an 8-byte stack buffer with early abort once candidate length exceeds
/// 4 bytes (the maximum length among all 20 locked entries: `"prof"`, `"ph.d"`). Zero heap allocations.
pub fn preceding_word_matches_abbrev(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 || pos > bytes.len() {
        return false;
    }
    // Longest locked abbreviation is 4 bytes ("prof", "ph.d").
    // Note: if more than 4 consecutive alpha/dot bytes precede `pos` (e.g. "status."),
    // we abort early and return `false` immediately without touching the heap.
    let mut rev_buf = [0u8; 8];
    let mut len = 0usize;
    let mut i = pos;

    while i > 0 {
        i -= 1;
        let b = bytes[i];
        if b.is_ascii_alphabetic() {
            if len >= 4 {
                return false;
            }
            rev_buf[len] = b.to_ascii_lowercase();
            len += 1;
        } else if b == b'.' {
            // Allow internal dots for u.s, ph.d, m.d — keep scanning
            if len >= 4 {
                return false;
            }
            rev_buf[len] = b'.';
            len += 1;
        } else {
            break;
        }
    }

    if len == 0 {
        return false;
    }

    // Reverse `rev_buf[..len]` into forward order on stack
    let mut fwd = [0u8; 4];
    for k in 0..len {
        fwd[k] = rev_buf[len - 1 - k];
    }

    matches!(
        &fwd[..len],
        b"mr"
            | b"mrs"
            | b"ms"
            | b"dr"
            | b"prof"
            | b"rev"
            | b"st"
            | b"ave"
            | b"inc"
            | b"ltd"
            | b"co"
            | b"jr"
            | b"sr"
            | b"esq"
            | b"hon"
            | b"u.s"
            | b"ph.d"
            | b"m.d"
            | b"gen"
            | b"rep"
    )
}

// ============================================================================
// Shared Line-Structure Predicates (Scanner HardWrapped + WrapPrior Calibrator)
// ============================================================================

/// Strips a single trailing `\r` from a line slice (handling `\r\n` line endings cleanly).
#[inline]
pub fn strip_cr(line: &[u8]) -> &[u8] {
    if line.last() == Some(&b'\r') {
        &line[..line.len() - 1]
    } else {
        line
    }
}

/// Returns the index of the first byte in `line` that is neither `' '` nor `'\t'`.
#[inline]
pub fn first_non_ws_idx(line: &[u8]) -> Option<usize> {
    line.iter().position(|&b| b != b' ' && b != b'\t')
}

/// Computes tab-expanded left margin column width (`' '` = +1, `'\t'` = +4) over `raw[..first_non_ws]`.
#[inline]
pub fn expand_indent_cols(raw: &[u8], first_non_ws: usize) -> usize {
    let mut cols = 0usize;
    for &b in &raw[..first_non_ws] {
        if b == b'\t' {
            cols += 4;
        } else {
            cols += 1;
        }
    }
    cols
}

/// Computes the right-edge platen column of `trimmed` (`raw[first_non_ws..]`) starting from `indent_cols`,
/// stripping trailing `' '` and `'\t'` so trailing padding spaces do not inflate line width.
#[inline]
pub fn line_right_end_col(indent_cols: usize, trimmed: &[u8]) -> usize {
    let mut e = trimmed.len();
    while e > 0 && matches!(trimmed[e - 1], b' ' | b'\t') {
        e -= 1;
    }
    indent_cols + e
}

/// Returns `true` if `trimmed` (at its first non-whitespace byte, after stepping past any `16B`
/// opening quotes/brackets) begins with a Unicode lowercase character (`char::is_lowercase()`).
#[inline]
pub fn trimmed_starts_lowercase_or_open_lower(trimmed: &[u8]) -> bool {
    let mut p = 0usize;
    while p < trimmed.len() {
        let d = opening_delim_len_at(trimmed, p);
        if d > 0 {
            p += d;
        } else {
            break;
        }
    }
    if p >= trimmed.len() {
        return false;
    }
    let b0 = trimmed[p];
    if b0 < 0x80 {
        return b0.is_ascii_lowercase();
    }
    let take = (trimmed.len() - p).min(4);
    for l in 1..=take {
        if let Ok(st) = std::str::from_utf8(&trimmed[p..p + l]) {
            return st.chars().next().map(|c| c.is_lowercase()).unwrap_or(false);
        }
    }
    false
}

/// Returns `true` if `trimmed` (a non-empty line slice with leading `' '`/`'\t'` already stripped)
/// starts with a markdown/list/heading/quote/table/fence marker (`#`, `-`, `*`, `+`, `>`, `|`, `` ` ``)
/// or numbered list `^\d{1,4}[.)] `.
#[inline]
pub fn starts_with_list_or_block_marker(trimmed: &[u8]) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    let b0 = trimmed[0];
    if matches!(b0, b'#' | b'-' | b'*' | b'+' | b'>' | b'|' | b'`') {
        return true;
    }
    if b0.is_ascii_digit() {
        let mut i = 1;
        while i < trimmed.len().min(5) && trimmed[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < trimmed.len() && matches!(trimmed[i], b'.' | b')') && trimmed[i + 1] == b' ' {
            return true;
        }
    }
    false
}

/// Backward-compatible helper (`raw` from column 0): returns `true` if `raw` begins with `' '`/`'\t'`
/// OR `starts_with_list_or_block_marker(raw)`.
#[inline]
pub fn starts_with_list_or_indent(raw: &[u8]) -> bool {
    if raw.is_empty() {
        return false;
    }
    matches!(raw[0], b' ' | b'\t') || starts_with_list_or_block_marker(raw)
}

/// Shared Option 2A (`S005`/`S006` / Claude 172) HardWrapped line-pair structural-break decision:
/// Given `prev_raw` (the line before `\n`, with `\r` stripped) and `next_raw` (the line after `\n`,
/// with `\r` stripped), returns `true` iff the `\n` between them is an intentional structural break
/// (`ParagraphBreak`, `DELTA: 2`) rather than a mechanical 70-column platen wrap:
///   1. `(a)` Blank / whitespace-only `next_raw` -> `true` (`ParagraphBreak`).
///   2. `(b1)` `next_trimmed` starts with a list / heading / block marker -> `true` (`ParagraphBreak`).
///   3. `(b2)` If `prev_raw` was blank/WS-only: `next_cols > 0` -> `true`, `next_cols == 0` -> `false`.
///   4. `(b3)` Strictly deeper inward tab-stop indent (`next_cols > prev_cols`) -> `true` (`ParagraphBreak`).
///   5. `(b4)` Flush-left platen wrap (`prev_cols == 0 && next_cols == 0`) -> `false` (platen wrap).
///   6. `(b5)` Option 2A — Any continuation or outdent from an indented line (`prev_cols > 0 && next_cols <= prev_cols`,
///      covering `6 -> 6` Widger / block-quote prose, `4 -> 0` first-line-indented prose vs `4 -> 0`
///      "Jabberwocky" verse outdent, and `2 -> 2` / `4 -> 2` indented verse):
///      - Platen wrap (`false`) iff `trimmed_starts_lowercase_or_open_lower(next_trimmed)`
///        OR `prev_end_col >= RIGHT_MARGIN_WRAP_COL` (`60`).
///      - Otherwise `true` (`ParagraphBreak` — preserves capitalized short verse lines, `4 -> 0`
///        quatrain outdents, indented headings, and TOC entries!).
#[inline]
pub fn is_hardwrapped_line_pair_structural_break(prev_raw: &[u8], next_raw: &[u8]) -> bool {
    let Some(next_fnw) = first_non_ws_idx(next_raw) else {
        return true; // (a) Blank / whitespace-only next line
    };
    let next_trimmed = &next_raw[next_fnw..];
    if starts_with_list_or_block_marker(next_trimmed) {
        return true; // (b1) List / heading / block marker at line's margin
    }

    let next_cols = expand_indent_cols(next_raw, next_fnw);
    let Some(prev_fnw) = first_non_ws_idx(prev_raw) else {
        // Preceding line was blank/WS-only
        return next_cols > 0;
    };

    let prev_cols = expand_indent_cols(prev_raw, prev_fnw);
    if next_cols > prev_cols {
        return true; // (b3) Strictly deeper inward tab-stop indent (e.g. 0 -> 4 or 6 -> 10)
    }
    if prev_cols == 0 && next_cols == 0 {
        return false; // (b4) Flush-left platen wrap (0 -> 0)
    }

    // (b5) Option 2A: `prev_cols > 0 && next_cols <= prev_cols` (covers 6 -> 6, 4 -> 2, and 4 -> 0)
    let prev_end_col = line_right_end_col(prev_cols, &prev_raw[prev_fnw..]);
    if trimmed_starts_lowercase_or_open_lower(next_trimmed) || prev_end_col >= RIGHT_MARGIN_WRAP_COL
    {
        false // Mechanical platen wrap (indented body prose / 4 -> 0 first-line-indented prose)
    } else {
        true // Indented short capitalized line (verse, 4 -> 0 Jabberwocky outdent, TOC, heading)
    }
}

/// Returns `true` if `raw` (after stripping trailing `' '`/`'\t'` and trailing `16A` closing delimiters)
/// ends with terminal punctuation (`. ! ? : ;`). Matches Gate 2 calibration rule identically.
#[inline]
pub fn ends_with_terminal_punct(raw: &[u8]) -> bool {
    let mut end = raw.len();
    while end > 0 && matches!(raw[end - 1], b' ' | b'\t') {
        end -= 1;
    }
    loop {
        let dlen = closing_delim_len_ending_at(raw, end);
        if dlen > 0 {
            end -= dlen;
        } else {
            break;
        }
    }
    if end == 0 {
        return false;
    }
    matches!(raw[end - 1], b'.' | b'!' | b'?' | b':' | b';')
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Preserved V16 Floor Tests ────────────────────────────────────────────

    #[test]
    fn test_extract_newline() {
        assert_eq!(extract_newline_sequence(b"\r\n", 0), (2, 2));
        assert_eq!(extract_newline_sequence(b"\n", 0), (1, 1));
        assert_eq!(extract_newline_sequence(b"\r", 0), (0, 0));
        assert_eq!(extract_newline_sequence(b"A", 0), (0, 0));
        assert_eq!(extract_newline_sequence(b"\n", 1), (0, 0));
    }

    #[test]
    fn test_utf8_cut() {
        // target == bytes.len() is always safe (Ledger A3)
        let text = b"abcdefl";
        assert_eq!(find_safe_utf8_cut_backward(text, 7, 0), 7);
        // mid multibyte — é is [0xC3, 0xA9], starts at index 3
        let text = "abcéfg".as_bytes();
        assert_eq!(find_safe_utf8_cut_backward(text, 4, 0), 3);
        assert_eq!(find_safe_utf8_cut_backward(text, 3, 0), 3);
        assert_eq!(find_safe_utf8_cut_backward(text, 2, 0), 2);
        // empty slice
        assert_eq!(find_safe_utf8_cut_backward(b"", 0, 0), 0);
    }

    #[test]
    fn test_apostrophe() {
        assert!(is_mid_word_apostrophe(b"don't", 3));
        assert!(is_mid_word_apostrophe(b"it's", 2));
        assert!(is_mid_word_apostrophe(b"Matthew's", 7));
        assert!(!is_mid_word_apostrophe(b"rock 'n' roll", 5));
        assert!(!is_mid_word_apostrophe(b"'twas", 0));
        assert!(!is_mid_word_apostrophe(b"end'", 3));
    }

    #[test]
    fn test_word_boundary() {
        assert!(is_word_boundary(b"\"H", 0));
        assert!(is_word_boundary(b"H\"", 1));
        assert!(is_word_boundary(b"A \" B", 2));
        assert!(is_word_boundary(b"A. \"", 3));
        assert!(!is_word_boundary(b"word", 1));
    }

    #[test]
    fn test_bos_constellation() {
        assert!(is_bos_constellation(b"Apple", 0));
        assert!(is_bos_constellation(b". Apple", 2));
        assert!(is_bos_constellation(b"\nApple", 1));
        assert!(is_bos_constellation(b"\r\nApple", 2));
        assert!(is_bos_constellation("Àpple".as_bytes(), 0)); // Unicode uppercase (B6)
        assert!(!is_bos_constellation(b"\rApple", 1)); // lone \r — false (A4)
        assert!(!is_bos_constellation(b"apple", 0)); // lowercase — false
        assert!(!is_bos_constellation(b", Apple", 2)); // comma — false
    }

    // ── V17 Decision 1 & Zero-Alloc B7 Unit Tests ────────────────────────────

    #[test]
    fn test_bos_constellation_order_independent_quotes_and_curly_utf8() {
        // ASCII closing + whitespace + opening quote before uppercase
        let s1 = b"\"Hello.\" \"World.\"";
        assert!(is_bos_constellation(s1, 1)); // 'H' after BOF + '"'
        assert!(is_bos_constellation(s1, 10)); // 'W' after '.' + '"' + ' ' + '"'

        // 3-byte UTF-8 curly quotes: “Hello.” ‘World.’
        let s2 = "“Hello.” ‘World.’".as_bytes();
        // “ is 3 bytes -> 'H' at byte 3
        assert!(is_bos_constellation(s2, 3));
        // Find 'W'
        let w_pos = s2.iter().position(|&b| b == b'W').unwrap();
        assert!(is_bos_constellation(s2, w_pos));

        // Lone \r anywhere in lookbehind still kills BOS (Ledger A4)
        let s3 = ".\r“World”".as_bytes();
        let w3 = s3.iter().position(|&b| b == b'W').unwrap();
        assert!(!is_bos_constellation(s3, w3));
    }

    #[test]
    fn test_zero_alloc_abbrev_all_20_entries() {
        let entries = [
            "Mr.", "MRS.", "ms.", "Dr.", "Prof.", "Rev.", "St.", "Ave.", "Inc.", "Ltd.", "Co.",
            "Jr.", "Sr.", "Esq.", "Hon.", "U.S.", "Ph.D.", "M.D.", "Gen.", "Rep.",
        ];
        for e in &entries {
            let text = format!("Said {} Smith", e);
            let dot_pos = text.rfind('.').unwrap();
            assert!(
                preceding_word_matches_abbrev(text.as_bytes(), dot_pos),
                "expected abbrev match for {}",
                e
            );
        }
        assert!(!preceding_word_matches_abbrev(b"Status. Next", 6));
        assert!(!preceding_word_matches_abbrev(b".Leading", 0));
        assert!(!preceding_word_matches_abbrev(b"123. Next", 3));
    }

    #[test]
    fn test_option2a_hardwrapped_gibbon_wraps_vs_indented_and_jabberwocky_verse_breaks() {
        // Gibbon 6-space lowercase wrap -> NOT a break
        let g1 = b"      sufficient moderation or courage to descend into the private";
        let g2 = b"      station to which the patriotism of the late emperor had condemned";
        assert!(!is_hardwrapped_line_pair_structural_break(g1, g2));

        // Gibbon 6-space capitalized proper-noun wrap at col 64 (>= 60) -> NOT a break!
        let g3 = b"      him. Without delay or reflection, he assumed the purple at";
        let g4 = b"      Aquileia, where he commanded a considerable force; and though his";
        assert!(!is_hardwrapped_line_pair_structural_break(g3, g4));

        // Indented verse (2 spaces -> 2 spaces, col < 60, next starts Uppercase) -> IS a break!
        let v1 = b"  Shall I compare thee to a summer's day?";
        let v2 = b"  Thou art more lovely and more temperate:";
        assert!(is_hardwrapped_line_pair_structural_break(v1, v2));

        // Alternating quatrain outdent (4 spaces -> 2 spaces, col < 60, Uppercase) -> IS a break!
        let q2 = b"    Rough winds do shake the darling buds of May,";
        let q3 = b"  And summer's lease hath all too short a date:";
        assert!(is_hardwrapped_line_pair_structural_break(q2, q3));

        // Strictly deeper inward tab-stop indent (0 -> 4 or 6 -> 10) -> IS a break!
        let p1 = b"The paragraph concluded here at the left margin.";
        let p2 = b"    A new indented paragraph began without a blank line.";
        assert!(is_hardwrapped_line_pair_structural_break(p1, p2));

        // Option 2A: Carroll's "Jabberwocky" alternating 0 -> 4 -> 0 -> 4 verse (pg12.txt)
        // Line 2 (col 4, ends at col 39 < 60) -> Line 3 (col 0, Uppercase "Came") -> IS a break!
        let j1 = b"`Beware the Jabberwock, my son!";
        let j2 = b"    The jaws that bite, the claws that catch!";
        let j3 = b"Beware the Jubjub bird, and shun";
        let j4 = b"    The frumious Bandersnatch!'";
        assert!(is_hardwrapped_line_pair_structural_break(j1, j2)); // 0 -> 4
        assert!(is_hardwrapped_line_pair_structural_break(j2, j3)); // 4 -> 0 (col 45 < 60, Upper)
        assert!(is_hardwrapped_line_pair_structural_break(j3, j4)); // 0 -> 4

        let j2b = b"    The Jabberwock, with eyes of flame,";
        let j3b = b"Came whiffling through the tulgey wood,";
        assert!(is_hardwrapped_line_pair_structural_break(j2b, j3b)); // 4 -> 0 (col 39 < 60, Upper)

        // Option 2A: First-line-indented prose paragraph (4 -> 0) reaching >= col 60
        // wraps onto capitalized proper noun -> NOT a break!
        let fp1 = b"    When the morning broke across the valley, the messenger rode toward";
        let fp2 = b"Londinium without pausing to rest his horse along the old stone road.";
        assert!(!is_hardwrapped_line_pair_structural_break(fp1, fp2));

        // Flush-left 0 -> 0 short line onto Uppercase remains platen wrap (protects narrow flush novels)
        let fl1 = b"Short flush line ending before sixty,";
        let fl2 = b"London was still far away.";
        assert!(!is_hardwrapped_line_pair_structural_break(fl1, fl2));
    }
}
