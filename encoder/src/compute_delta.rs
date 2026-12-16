// compute_delta.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Unified Delta Lattice & ForcedSplit Chain Computation
//
// Closes Decision 2, Findings #4A & #15, and preserves Ledger B9:
//   - Record 0 of a chunk uses the reader-stamped `incoming_delta` (`0` at file BOF
//     or after a forced `C = 1` chunk seam; `1` or `2` after a natural chunk seam).
//   - Subsequent records inside a chunk emit `delta = 0` iff the IMMEDIATELY PRECEDING
//     record had `C = 1` (`prev_was_continuation == true`), never based on the current
//     record's `C` flag.
//   - Multi-part `ForcedSplit` chains therefore emit:
//       Part 1: `[delta = origin_delta (0 at BOF, else 1 or 2), C = 1]`
//       Middle: `[delta = 0, C = 1]`
//       Final:  `[delta = 0, C = 0 (or chunk outgoing_c_flag)]`
//   - Prose `BoundaryType::ParagraphBreak` and Code/Entropic `newline_type in {1, 2}`
//     both advance the next non-continuation record to `delta = 2` (structural break).
//
// Verum Super Omnia

const BOF_INDEX: u64 = 0;

/// V17 primary delta lattice computation (`specs\Delta_v17_WST.txt` §5).
///
/// # Arguments
/// * `chunk_record_index`        - 0-based index of the current record within the active chunk
/// * `chunk_incoming_delta`      - reader-stamped incoming delta for record 0 of this chunk (`0`, `1`, or `2`)
/// * `prev_was_continuation`     - `true` iff the immediately preceding record had `C == 1`
/// * `prev_was_structural_break` - `true` iff the immediately preceding record ended on a structural break
///                                 (`newline_type != 0` in Code/Entropic, or `ParagraphBreak` in Prose)
#[inline]
pub fn compute_delta_v17(
    chunk_record_index: usize,
    chunk_incoming_delta: u8,
    prev_was_continuation: bool,
    prev_was_structural_break: bool,
) -> u8 {
    debug_assert!(
        chunk_incoming_delta <= 2,
        "chunk_incoming_delta must be 0, 1, or 2"
    );

    if chunk_record_index == 0 {
        return chunk_incoming_delta;
    }
    if prev_was_continuation {
        return 0;
    }
    if prev_was_structural_break {
        return 2;
    }
    1
}

/// Preserved V16 signature for floor unit tests (`prev_was_continuation` passed as 3rd arg).
#[inline]
pub fn compute_delta(
    record_index: u64,
    prev_newline_type: u8, // 0, 1, 2
    prev_was_continuation: bool,
) -> u8 {
    debug_assert!(
        prev_newline_type <= 2,
        "prev_newline_type must be 0, 1, or 2"
    );

    if record_index == BOF_INDEX {
        return 0;
    }
    if prev_was_continuation {
        return 0;
    }
    if prev_newline_type != 0 {
        return 2;
    }
    1
}

// ────────────────────────────────────────────────────────────────────────────────
// Tests (Preserved V16 Floor + V17 ForcedSplit Chain & Seam Tests)
// ────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bof_always_zero() {
        assert_eq!(compute_delta(0, 0, false), 0);
        assert_eq!(compute_delta(0, 1, false), 0);
        assert_eq!(compute_delta(0, 2, false), 0);
        assert_eq!(compute_delta(0, 0, true), 0);
    }

    #[test]
    fn continuation_always_zero() {
        assert_eq!(compute_delta(1, 0, true), 0);
        assert_eq!(compute_delta(1, 1, true), 0);
        assert_eq!(compute_delta(1, 2, true), 0);
        assert_eq!(compute_delta(9, 0, true), 0);
    }

    #[test]
    fn structural_newline_returns_two() {
        assert_eq!(compute_delta(1, 1, false), 2); // LF
        assert_eq!(compute_delta(1, 2, false), 2); // CRLF
        assert_eq!(compute_delta(9, 1, false), 2);
    }

    #[test]
    fn sequential_returns_one() {
        assert_eq!(compute_delta(1, 0, false), 1);
        assert_eq!(compute_delta(9, 0, false), 1);
    }

    #[test]
    fn v17_forced_split_three_part_chain_deltas() {
        // Record 0: normal sentence ending with PunctUpper -> delta=0, C=0
        let d0 = compute_delta_v17(0, 0, false, false);
        assert_eq!(d0, 0);

        // Record 1: first part of a 3-part whale split following PunctUpper -> delta=1 (origin!), C=1
        let d1 = compute_delta_v17(1, 0, false, false);
        assert_eq!(d1, 1);

        // Record 2: middle part following C=1 -> delta=0, C=1
        let d2 = compute_delta_v17(2, 0, true, false);
        assert_eq!(d2, 0);

        // Record 3: final part concluding the whale split (ends on ParagraphBreak) -> delta=0, C=0
        let d3 = compute_delta_v17(3, 0, true, false);
        assert_eq!(d3, 0);

        // Record 4: next sentence after ParagraphBreak -> delta=2, C=0
        let d4 = compute_delta_v17(4, 0, false, true);
        assert_eq!(d4, 2);
    }

    #[test]
    fn v17_chunk_incoming_delta_honored_at_chunk_start() {
        assert_eq!(compute_delta_v17(0, 0, false, false), 0); // BOF or forced C=1 seam
        assert_eq!(compute_delta_v17(0, 1, false, false), 1); // after PunctUpper seam
        assert_eq!(compute_delta_v17(0, 2, false, false), 2); // after ParagraphBreak / Newline seam
    }
}
