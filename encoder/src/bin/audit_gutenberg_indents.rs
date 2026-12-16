// audit_gutenberg_indents.rs
// Delta v17 — Live Option 2A Platen & Verse Census Verifier
//
// Evaluates the LIVE `scanner::compute_prose_wrap_prior_counts` (Margin-Relative Rule A)
// and LIVE `helpers::is_hardwrapped_line_pair_structural_break` (Option 2A Platen & Verse Rule)
// side-by-side against the prior Column-0 Rule 36(b) baseline across exact 2 MB pre-snap
// windows (8 threads, 64-bit mmap).
//
// Reports:
//   1. Live `compute_prose_wrap_prior_counts` HardWrapped chunk count vs SoftWrapped.
//   2. Exact structural newline (`\n`) break counts Before (Old Rule 36b) vs After (Live Option 2A),
//      including false platen breaks eliminated, newly rescued `c > 0 -> 0` outdent verse/short breaks
//      (e.g. Carroll's "Jabberwocky" `4 -> 0`), and net reduction, broken down by:
//      - Blank lines (`\r\n\r\n`)
//      - List / heading / block markers (`#`, `-`, `*`, `+`, `>`, `|`, `` ` ``, `1. `)
//      - Post-blank inward indents (`blank -> cols > 0`)
//      - Strictly deeper inward tab-stop indents (`next_cols > prev_cols`)
//      - Flush-left platen wraps (`0 -> 0` and `blank -> 0`)
//      - Same-margin (`c == n > 0`) mid-sentence shatters ELIMINATED vs short capitalized
//        VERSE / TOC / heading breaks PRESERVED
//      - Outdented non-zero (`0 < n < c`) wraps merged vs quatrain verse breaks preserved
//      - Outdented to col-0 (`c > 0 -> n == 0`, Option 2A) first-line-indented prose wraps merged
//        vs `4 -> 0` "Jabberwocky" verse / short capitalized breaks rescued
//
// Verum Super Omnia

use std::env;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use memchr::memchr_iter;

use delta_v17::denc_pipeline::CHUNK_SIZE;
use delta_v17::helpers::{
    ends_with_terminal_punct, expand_indent_cols, first_non_ws_idx,
    is_hardwrapped_line_pair_structural_break, starts_with_list_or_block_marker,
    starts_with_list_or_indent, strip_cr,
};
use delta_v17::intake::load_mmap;
use delta_v17::scanner::{compute_prose_wrap_prior_counts, ProseWrapPrior};

#[derive(Default, Clone)]
struct LiveOption2ACensus {
    chunks_total: u64,
    chunks_live_hard: u64,
    total_newlines: u64,

    old_structural_breaks: u64,
    live_structural_breaks: u64,
    false_platen_breaks_eliminated: u64,
    col0_outdent_breaks_rescued: u64,

    // Unchanged / structural categories
    blank_next_breaks: u64,
    blank_to_indented_breaks: u64,
    marker_breaks: u64,
    deeper_inward_indent_breaks: u64, // `next_cols > prev_cols`

    // Same-margin (`c == n > 0`, non-marker)
    same_margin_mid_merged_as_wrap: u64,
    same_margin_mid_kept_verse_or_short_break: u64,
    same_margin_term_merged_delta1: u64,
    same_margin_term_kept_short_delta2: u64,

    // Outdent to non-zero (`0 < n < c`, non-marker)
    outdent_nonzero_mid_merged_as_wrap: u64,
    outdent_nonzero_mid_kept_verse_break: u64,
    outdent_nonzero_term_merged_delta1: u64,
    outdent_nonzero_term_kept_short_delta2: u64,

    // Outdent to col-0 (`c > 0 -> n == 0`, non-marker — Option 2A)
    outdent_col0_mid_merged_as_wrap: u64,
    outdent_col0_mid_kept_verse_break: u64,
    outdent_col0_term_merged_delta1: u64,
    outdent_col0_term_kept_short_delta2: u64,

    // Flush-left (`0 -> 0` or `blank -> 0`, non-marker)
    col0_flush_wraps_total: u64,
}

impl LiveOption2ACensus {
    fn merge(&mut self, o: &Self) {
        self.chunks_total += o.chunks_total;
        self.chunks_live_hard += o.chunks_live_hard;
        self.total_newlines += o.total_newlines;
        self.old_structural_breaks += o.old_structural_breaks;
        self.live_structural_breaks += o.live_structural_breaks;
        self.false_platen_breaks_eliminated += o.false_platen_breaks_eliminated;
        self.col0_outdent_breaks_rescued += o.col0_outdent_breaks_rescued;
        self.blank_next_breaks += o.blank_next_breaks;
        self.blank_to_indented_breaks += o.blank_to_indented_breaks;
        self.marker_breaks += o.marker_breaks;
        self.deeper_inward_indent_breaks += o.deeper_inward_indent_breaks;
        self.same_margin_mid_merged_as_wrap += o.same_margin_mid_merged_as_wrap;
        self.same_margin_mid_kept_verse_or_short_break +=
            o.same_margin_mid_kept_verse_or_short_break;
        self.same_margin_term_merged_delta1 += o.same_margin_term_merged_delta1;
        self.same_margin_term_kept_short_delta2 += o.same_margin_term_kept_short_delta2;
        self.outdent_nonzero_mid_merged_as_wrap += o.outdent_nonzero_mid_merged_as_wrap;
        self.outdent_nonzero_mid_kept_verse_break += o.outdent_nonzero_mid_kept_verse_break;
        self.outdent_nonzero_term_merged_delta1 += o.outdent_nonzero_term_merged_delta1;
        self.outdent_nonzero_term_kept_short_delta2 += o.outdent_nonzero_term_kept_short_delta2;
        self.outdent_col0_mid_merged_as_wrap += o.outdent_col0_mid_merged_as_wrap;
        self.outdent_col0_mid_kept_verse_break += o.outdent_col0_mid_kept_verse_break;
        self.outdent_col0_term_merged_delta1 += o.outdent_col0_term_merged_delta1;
        self.outdent_col0_term_kept_short_delta2 += o.outdent_col0_term_kept_short_delta2;
        self.col0_flush_wraps_total += o.col0_flush_wraps_total;
    }
}

fn scan_chunk(window: &[u8]) -> LiveOption2ACensus {
    let mut c = LiveOption2ACensus::default();
    if window.is_empty() {
        return c;
    }
    c.chunks_total = 1;

    let live_counts = compute_prose_wrap_prior_counts(window);
    if live_counts.prior == ProseWrapPrior::HardWrapped {
        c.chunks_live_hard = 1;
    }

    let mut prev_span: Option<(usize, usize)> = None;
    let mut start = 0usize;

    for nl_pos in memchr_iter(b'\n', window) {
        let curr_raw = strip_cr(&window[start..nl_pos]);
        c.total_newlines += 1;

        if let Some((ps, pe)) = prev_span {
            let prev_raw = strip_cr(&window[ps..pe]);
            let next_raw = curr_raw;

            let old_break =
                first_non_ws_idx(next_raw).is_none() || starts_with_list_or_indent(next_raw);
            let live_break = is_hardwrapped_line_pair_structural_break(prev_raw, next_raw);

            if old_break {
                c.old_structural_breaks += 1;
            }
            if live_break {
                c.live_structural_breaks += 1;
            }
            if old_break && !live_break {
                c.false_platen_breaks_eliminated += 1;
            }
            if !old_break && live_break {
                c.col0_outdent_breaks_rescued += 1;
            }

            match first_non_ws_idx(next_raw) {
                None => {
                    c.blank_next_breaks += 1;
                }
                Some(n_fnw) => {
                    let n_trimmed = &next_raw[n_fnw..];
                    if starts_with_list_or_block_marker(n_trimmed) {
                        c.marker_breaks += 1;
                    } else {
                        let n_cols = expand_indent_cols(next_raw, n_fnw);
                        match first_non_ws_idx(prev_raw) {
                            None => {
                                if n_cols > 0 {
                                    c.blank_to_indented_breaks += 1;
                                } else {
                                    c.col0_flush_wraps_total += 1;
                                }
                            }
                            Some(p_fnw) => {
                                let p_cols = expand_indent_cols(prev_raw, p_fnw);
                                let p_term = ends_with_terminal_punct(&prev_raw[p_fnw..]);
                                if n_cols > p_cols {
                                    c.deeper_inward_indent_breaks += 1;
                                } else if p_cols == 0 && n_cols == 0 {
                                    c.col0_flush_wraps_total += 1;
                                } else if n_cols == p_cols {
                                    match (p_term, live_break) {
                                        (false, false) => c.same_margin_mid_merged_as_wrap += 1,
                                        (false, true) => {
                                            c.same_margin_mid_kept_verse_or_short_break += 1
                                        }
                                        (true, false) => c.same_margin_term_merged_delta1 += 1,
                                        (true, true) => c.same_margin_term_kept_short_delta2 += 1,
                                    }
                                } else if n_cols == 0 {
                                    // Option 2A: `p_cols > 0 && n_cols == 0` (e.g. `4 -> 0`)
                                    match (p_term, live_break) {
                                        (false, false) => c.outdent_col0_mid_merged_as_wrap += 1,
                                        (false, true) => c.outdent_col0_mid_kept_verse_break += 1,
                                        (true, false) => c.outdent_col0_term_merged_delta1 += 1,
                                        (true, true) => {
                                            c.outdent_col0_term_kept_short_delta2 += 1
                                        }
                                    }
                                } else {
                                    // `0 < n_cols < p_cols`
                                    match (p_term, live_break) {
                                        (false, false) => c.outdent_nonzero_mid_merged_as_wrap += 1,
                                        (false, true) => {
                                            c.outdent_nonzero_mid_kept_verse_break += 1
                                        }
                                        (true, false) => c.outdent_nonzero_term_merged_delta1 += 1,
                                        (true, true) => {
                                            c.outdent_nonzero_term_kept_short_delta2 += 1
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        prev_span = Some((start, nl_pos));
        start = nl_pos + 1;
    }

    c
}

fn audit_corpus(path: &str) {
    let t0 = Instant::now();
    let mmap = load_mmap(path).unwrap_or_else(|e| panic!("Failed to mmap '{}': {}", path, e));
    let len = mmap.len();
    let num_chunks = (len + CHUNK_SIZE - 1) / CHUNK_SIZE.max(1);

    let next_chunk = AtomicUsize::new(0);
    let num_workers = 8usize;

    let grand = crossbeam::scope(|s| {
        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let mmap_ref = &mmap[..];
            let next_ref = &next_chunk;
            handles.push(s.spawn(move |_| {
                let mut local = LiveOption2ACensus::default();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= num_chunks {
                        break;
                    }
                    let cs = idx * CHUNK_SIZE;
                    let ce = (cs + CHUNK_SIZE).min(mmap_ref.len());
                    local.merge(&scan_chunk(&mmap_ref[cs..ce]));
                }
                local
            }));
        }
        let mut total = LiveOption2ACensus::default();
        for h in handles {
            total.merge(&h.join().unwrap());
        }
        total
    })
    .unwrap();

    let secs = t0.elapsed().as_secs_f64();
    let net_reduction = grand.old_structural_breaks as i64 - grand.live_structural_breaks as i64;
    println!("==========================================================================");
    println!("LIVE OPTION 2A PLATEN & VERSE CENSUS VERIFICATION");
    println!(
        "File   : {} ({:.2} GB) in {:.2}s ({:.2} GB/s)",
        path,
        len as f64 / 1e9,
        secs,
        (len as f64 / 1e9) / secs.max(1e-6)
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "1. LIVE `compute_prose_wrap_prior_counts` HardWrapped Chunks : {:>7} / {} ({:6.2}%)",
        grand.chunks_live_hard,
        grand.chunks_total,
        grand.chunks_live_hard as f64 * 100.0 / grand.chunks_total.max(1) as f64
    );
    println!("--------------------------------------------------------------------------");
    println!("2. HARDWRAPPED STRUCTURAL BREAKS BEFORE vs AFTER (Total \\n = {}):", grand.total_newlines);
    println!("   Old Rule 36(b) Structural Breaks        : {:>12}", grand.old_structural_breaks);
    println!("   Live Option 2A Structural Breaks        : {:>12}", grand.live_structural_breaks);
    println!("   False Platen Breaks Eliminated (`old->0`): {:>12}", grand.false_platen_breaks_eliminated);
    println!("   Col-0 Outdent Verse Rescued (`0->live`) : {:>12}", grand.col0_outdent_breaks_rescued);
    println!("   NET STRUCTURAL BREAK REDUCTION          : {:>12}", net_reduction);
    println!("--------------------------------------------------------------------------");
    println!("3. LIVE OPTION 2A DECISION BREAKDOWN:");
    println!("   [Preserved Structural Breaks & Flush-Left Wraps]");
    println!("     Blank lines (`\\r\\n\\r\\n`)                      : {:>12}", grand.blank_next_breaks);
    println!("     Post-blank indented starts (adjacent WS)      : {:>12}", grand.blank_to_indented_breaks);
    println!("     List / heading / block markers                : {:>12}", grand.marker_breaks);
    println!("     True deeper inward tab-stop indents (`n > c`) : {:>12}", grand.deeper_inward_indent_breaks);
    println!("     Flush-left platen wraps (`0 -> 0` / `blank->0`): {:>12}", grand.col0_flush_wraps_total);
    println!("   [Same-Margin Non-Zero (`c == n > 0`) Prose Merged vs Verse Preserved]");
    println!("     Mid-sentence MERGED as platen wrap            : {:>12}", grand.same_margin_mid_merged_as_wrap);
    println!("     Mid-sentence KEPT as break (VERSE / short cap): {:>12}", grand.same_margin_mid_kept_verse_or_short_break);
    println!("     Post-punct right-margin MERGED (`-> DELTA 1`) : {:>12}", grand.same_margin_term_merged_delta1);
    println!("     Post-punct short line KEPT (`-> DELTA 2`)     : {:>12}", grand.same_margin_term_kept_short_delta2);
    println!("   [Outdented Non-Zero (`0 < n < c`) First-Line Wraps vs Quatrain Verse]");
    println!("     Mid-sentence MERGED as platen wrap            : {:>12}", grand.outdent_nonzero_mid_merged_as_wrap);
    println!("     Mid-sentence KEPT as break (Quatrain VERSE)   : {:>12}", grand.outdent_nonzero_mid_kept_verse_break);
    println!("     Post-punct right-margin MERGED (`-> DELTA 1`) : {:>12}", grand.outdent_nonzero_term_merged_delta1);
    println!("     Post-punct short line KEPT (`-> DELTA 2`)     : {:>12}", grand.outdent_nonzero_term_kept_short_delta2);
    println!("   [Outdented to Col-0 (`c > 0 -> n == 0`, Option 2A) Prose vs Jabberwocky Verse]");
    println!("     Mid-sentence MERGED as platen wrap            : {:>12}", grand.outdent_col0_mid_merged_as_wrap);
    println!("     Mid-sentence KEPT as break (Jabberwocky VERSE): {:>12}", grand.outdent_col0_mid_kept_verse_break);
    println!("     Post-punct right-margin MERGED (`-> DELTA 1`) : {:>12}", grand.outdent_col0_term_merged_delta1);
    println!("     Post-punct short line KEPT (`-> DELTA 2`)     : {:>12}", grand.outdent_col0_term_kept_short_delta2);
    println!("==========================================================================\n");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        audit_corpus(
            r"TrainingCorpus\gutenberg_raw_hardwrapped.txt",
        );
        audit_corpus(
            r"TrainingCorpus\wikitext103_full.txt",
        );
    } else {
        for p in &args {
            audit_corpus(p);
        }
    }
}
