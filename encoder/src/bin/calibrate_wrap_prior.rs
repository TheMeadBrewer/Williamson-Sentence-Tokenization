// calibrate_wrap_prior.rs
// Delta v17 — Step 1 Empirical Wrap-Prior Calibration Probe (Gate 2 & Claude 171a #5)
//
// Strictly read-only empirical measurement tool (unless --out <path> is passed).
// Calls the single shared `delta_v17::scanner::compute_prose_wrap_prior_counts`
// library function directly so the reader thread and the calibrator execute the
// exact same byte-level classification logic with zero reimplementation drift.
//
// Usage:
//   cargo run --release --bin calibrate_wrap_prior
//   cargo run --release --bin calibrate_wrap_prior -- "txt-files.tar\txt-files\cache\epub:256" --out wrap_prior_raw_gutenberg.md
//
// Verum Super Omnia

use delta_v17::helpers::{first_non_ws_idx, starts_with_list_or_indent, strip_cr};
use delta_v17::scanner::{compute_prose_wrap_prior_counts, ProseWrapPrior};
use memchr::memchr_iter;
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

const CHUNK_SIZE: usize = 2 * 1024 * 1024; // Exact 2,097,152-byte reader pre-snap window
const DEFAULT_STRIDED_WINDOWS: usize = 512; // 512 x 2 MB = 1.0 GB evenly strided across >4 GB files
const DEFAULT_DIR_WINDOWS: usize = 256; // 256 x 2 MB = 512 MB evenly strided across directory trees
const FULL_SCAN_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct WindowMetrics {
    offset: u64,
    nl_per_kb: f64,
    med_line_len: f64,
    frac_len_40_90: f64,
    frac_len_gt_120: f64,
    single_nl_share: f64,
    flush_lower_wrap: f64,
    list_indent_share: f64,
    locked_prior: ProseWrapPrior,
}

fn analyze_window(buf: &[u8], offset: u64) -> WindowMetrics {
    let len = buf.len();
    if len == 0 {
        return WindowMetrics {
            offset,
            nl_per_kb: 0.0,
            med_line_len: 0.0,
            frac_len_40_90: 0.0,
            frac_len_gt_120: 0.0,
            single_nl_share: 0.0,
            flush_lower_wrap: 0.0,
            list_indent_share: 0.0,
            locked_prior: ProseWrapPrior::SoftWrapped,
        };
    }

    // Single shared reader-thread function (Claude 171a #5 — zero duplicate logic):
    let shared_counts = compute_prose_wrap_prior_counts(buf);

    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(32_768);
    let mut start = 0usize;
    let mut nl_count = 0usize;
    for nl_pos in memchr_iter(b'\n', buf) {
        spans.push((start, nl_pos));
        start = nl_pos + 1;
        nl_count += 1;
    }
    if start < len {
        spans.push((start, len));
    }

    let mut len_hist = vec![0u32; 4098]; // 0..=4096, 4097 = >4096
    let mut nonempty_lines = 0usize;
    let mut lines_40_90 = 0usize;
    let mut lines_gt_120 = 0usize;
    let mut single_nl_breaks = 0usize;
    let mut blank_nl_breaks = 0usize;
    let mut list_or_indent_lines = 0usize;

    for idx in 0..spans.len() {
        let (s, e) = spans[idx];
        let raw = strip_cr(&buf[s..e]);
        if first_non_ws_idx(raw).is_none() {
            continue;
        }

        nonempty_lines += 1;
        let l = raw.len();
        len_hist[l.min(4097)] += 1;
        if (40..=90).contains(&l) {
            lines_40_90 += 1;
        }
        if l > 120 {
            lines_gt_120 += 1;
        }
        if starts_with_list_or_indent(raw) {
            list_or_indent_lines += 1;
        }

        if e < len && idx + 1 < spans.len() {
            let (ns, ne) = spans[idx + 1];
            let next_raw = strip_cr(&buf[ns..ne]);
            if first_non_ws_idx(next_raw).is_none() {
                blank_nl_breaks += 1;
            } else {
                single_nl_breaks += 1;
            }
        }
    }

    // Hard runtime parity assertion: shared zero-alloc reader counts must match span loop exactly
    assert_eq!(
        shared_counts.nonempty_lines, nonempty_lines,
        "shared nonempty_lines mismatch at offset {}",
        offset
    );

    let med_line_len = if nonempty_lines == 0 {
        0.0
    } else {
        let target = (nonempty_lines + 1) / 2;
        let mut acc = 0usize;
        let mut med = 0usize;
        for (bucket_len, &count) in len_hist.iter().enumerate() {
            acc += count as usize;
            if acc >= target {
                med = bucket_len;
                break;
            }
        }
        med as f64
    };

    let denom_lines = shared_counts.nonempty_lines.max(1) as f64;
    let denom_breaks = (single_nl_breaks + blank_nl_breaks).max(1) as f64;

    WindowMetrics {
        offset,
        nl_per_kb: (nl_count as f64) / ((len as f64) / 1024.0),
        med_line_len,
        frac_len_40_90: (lines_40_90 as f64) / denom_lines,
        frac_len_gt_120: (lines_gt_120 as f64) / denom_lines,
        single_nl_share: (single_nl_breaks as f64) / denom_breaks,
        flush_lower_wrap: (shared_counts.flush_lower_wraps as f64) / denom_lines,
        list_indent_share: (list_or_indent_lines as f64) / denom_lines,
        locked_prior: shared_counts.prior,
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn is_txt_file(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .map(|s| {
            let lower = s.to_ascii_lowercase();
            lower.ends_with(".txt") || lower.ends_with(".txt.utf8") || lower.ends_with(".txt.utf-8")
        })
        .unwrap_or(false)
}

fn find_txt_in_entry(path: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        if is_txt_file(path) {
            out.push(path.to_path_buf());
        }
        return;
    }
    if depth == 0 {
        return;
    }
    if let Ok(rd) = fs::read_dir(path) {
        let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for child in children {
            find_txt_in_entry(&child, depth - 1, out);
        }
    }
}

/// Scans a directory (e.g., Project Gutenberg `cache/epub/`) by deterministically sorting
/// top-level entries, striding evenly across the catalog, and streaming `.txt` books into
/// exact 2 MB windows in memory (zero temp files on disk).
fn scan_directory_corpus(
    dir_path: &Path,
    max_windows_override: Option<usize>,
) -> Result<(u64, Vec<WindowMetrics>, f64, usize), String> {
    let t0 = Instant::now();
    let target_windows = max_windows_override.unwrap_or(DEFAULT_DIR_WINDOWS).max(1);

    let rd = fs::read_dir(dir_path)
        .map_err(|e| format!("Cannot read directory '{}': {}", dir_path.display(), e))?;
    let mut top_entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    if top_entries.is_empty() {
        return Err(format!("Directory '{}' is empty", dir_path.display()));
    }
    top_entries.sort();

    let approx_books_needed = (target_windows * 8).max(64);
    let stride = (top_entries.len() / approx_books_needed).max(1);

    let mut window_buf = Vec::with_capacity(CHUNK_SIZE);
    let mut file_buf = Vec::with_capacity(512 * 1024);
    let mut results = Vec::with_capacity(target_windows);
    let mut total_bytes_packed: u64 = 0;
    let mut books_sampled: usize = 0;

    'outer: for pass in 0..stride {
        let mut idx = pass;
        while idx < top_entries.len() {
            let mut txts = Vec::new();
            find_txt_in_entry(&top_entries[idx], 2, &mut txts);

            for txt_path in txts {
                file_buf.clear();
                if File::open(&txt_path)
                    .and_then(|mut f| f.read_to_end(&mut file_buf))
                    .is_ok()
                    && !file_buf.is_empty()
                {
                    books_sampled += 1;
                    let mut cursor = 0usize;
                    while cursor < file_buf.len() {
                        let space = CHUNK_SIZE - window_buf.len();
                        let take = space.min(file_buf.len() - cursor);
                        window_buf.extend_from_slice(&file_buf[cursor..cursor + take]);
                        cursor += take;

                        if window_buf.len() == CHUNK_SIZE {
                            let win_offset = total_bytes_packed;
                            total_bytes_packed += CHUNK_SIZE as u64;
                            results.push(analyze_window(&window_buf, win_offset));
                            window_buf.clear();

                            if results.len() >= target_windows {
                                break 'outer;
                            }
                        }
                    }
                    // Separate concatenated files with a blank line if window still open
                    if !window_buf.is_empty() && window_buf.len() + 2 <= CHUNK_SIZE {
                        window_buf.extend_from_slice(b"\n\n");
                    }
                }
            }
            idx += stride;
        }
    }

    if window_buf.len() >= 16 * 1024 && results.len() < target_windows {
        let win_offset = total_bytes_packed;
        total_bytes_packed += window_buf.len() as u64;
        results.push(analyze_window(&window_buf, win_offset));
    }

    if results.is_empty() {
        return Err(format!(
            "No .txt files >= 16 KB found under '{}'",
            dir_path.display()
        ));
    }

    Ok((
        total_bytes_packed,
        results,
        t0.elapsed().as_secs_f64(),
        books_sampled,
    ))
}

fn scan_corpus(
    path: &str,
    max_windows_override: Option<usize>,
) -> Result<(u64, Vec<WindowMetrics>, f64, Option<usize>), String> {
    let p = Path::new(path);
    let meta = fs::metadata(p).map_err(|e| format!("Cannot stat '{}': {}", path, e))?;
    if meta.is_dir() {
        let (bytes, wins, elapsed, books) = scan_directory_corpus(p, max_windows_override)?;
        return Ok((bytes, wins, elapsed, Some(books)));
    }

    let t0 = Instant::now();
    let file_size = meta.len();
    if file_size == 0 {
        return Err(format!("'{}' is empty", path));
    }

    let total_possible_windows =
        ((file_size + (CHUNK_SIZE as u64) - 1) / (CHUNK_SIZE as u64)) as usize;
    let target_windows = match max_windows_override {
        Some(m) => m.min(total_possible_windows).max(1),
        None if file_size > FULL_SCAN_MAX_BYTES => {
            DEFAULT_STRIDED_WINDOWS.min(total_possible_windows)
        }
        None => total_possible_windows,
    };

    let mut file = File::open(p).map_err(|e| format!("Cannot open '{}': {}", path, e))?;
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut results = Vec::with_capacity(target_windows);

    if target_windows >= total_possible_windows {
        let mut offset = 0u64;
        while offset < file_size {
            let to_read = ((file_size - offset) as usize).min(CHUNK_SIZE);
            if to_read < 16 * 1024 && !results.is_empty() {
                break;
            }
            file.read_exact(&mut buf[..to_read])
                .map_err(|e| format!("Read error on '{}' at {}: {}", path, offset, e))?;
            results.push(analyze_window(&buf[..to_read], offset));
            offset += to_read as u64;
        }
    } else {
        let usable_span = file_size.saturating_sub(CHUNK_SIZE as u64);
        for i in 0..target_windows {
            let raw_offset = if target_windows == 1 {
                0
            } else {
                (usable_span * (i as u64)) / ((target_windows - 1) as u64)
            };
            let aligned_offset = (raw_offset / (CHUNK_SIZE as u64)) * (CHUNK_SIZE as u64);
            file.seek(SeekFrom::Start(aligned_offset))
                .map_err(|e| format!("Seek error on '{}': {}", path, e))?;
            let to_read = ((file_size - aligned_offset) as usize).min(CHUNK_SIZE);
            file.read_exact(&mut buf[..to_read])
                .map_err(|e| format!("Read error on '{}': {}", path, e))?;
            results.push(analyze_window(&buf[..to_read], aligned_offset));
        }
    }

    Ok((file_size, results, t0.elapsed().as_secs_f64(), None))
}

fn format_corpus_report(
    out: &mut String,
    label: &str,
    file_size: u64,
    windows: &[WindowMetrics],
    elapsed: f64,
    books_sampled: Option<usize>,
) {
    if let Some(books) = books_sampled {
        let _ = writeln!(
            out,
            "## Directory Corpus: `{}` ({:.2} GB packed from {} strided `.txt` books | {} x 2 MB windows | {:.2}s)",
            label,
            file_size as f64 / 1e9,
            books,
            windows.len(),
            elapsed
        );
    } else {
        let _ = writeln!(
            out,
            "## Corpus: `{}` ({:.2} GB | {} x 2 MB windows | {:.2}s)",
            label,
            file_size as f64 / 1e9,
            windows.len(),
            elapsed
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Metric | Min | P01 | P05 | P10 | P25 | P50 (Med) | P75 | P90 | P95 | P99 | Max |"
    );
    let _ = writeln!(
        out,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );

    let extractors: [(&str, fn(&WindowMetrics) -> f64); 7] = [
        ("flush_lower_wrap", |w| w.flush_lower_wrap),
        ("frac_len_gt_120", |w| w.frac_len_gt_120),
        ("frac_len_40_90", |w| w.frac_len_40_90),
        ("med_line_len (B)", |w| w.med_line_len),
        ("nl_per_kb", |w| w.nl_per_kb),
        ("single_nl_share", |w| w.single_nl_share),
        ("list_indent_share", |w| w.list_indent_share),
    ];

    for (name, f) in extractors {
        let mut vals: Vec<f64> = windows.iter().map(f).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let _ = writeln!(
            out,
            "| `{}` | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | **{:.4}** | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} |",
            name,
            quantile(&vals, 0.00),
            quantile(&vals, 0.01),
            quantile(&vals, 0.05),
            quantile(&vals, 0.10),
            quantile(&vals, 0.25),
            quantile(&vals, 0.50),
            quantile(&vals, 0.75),
            quantile(&vals, 0.90),
            quantile(&vals, 0.95),
            quantile(&vals, 0.99),
            quantile(&vals, 1.00),
        );
    }
    let _ = writeln!(out);

    let mut by_wrap: Vec<&WindowMetrics> = windows.iter().collect();
    by_wrap.sort_by(|a, b| {
        a.flush_lower_wrap
            .partial_cmp(&b.flush_lower_wrap)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let _ = writeln!(out, "**Extreme Windows (by `flush_lower_wrap`):**");
    for w in by_wrap.iter().take(2) {
        let _ = writeln!(
            out,
            "- LOW  @ offset `{}`: `flush_lower_wrap={:.4}`, `gt_120={:.4}`, `40_90={:.4}`, `med_len={:.0}`, `nl_kb={:.2}`, `list_indent={:.4}`",
            w.offset, w.flush_lower_wrap, w.frac_len_gt_120, w.frac_len_40_90, w.med_line_len, w.nl_per_kb, w.list_indent_share
        );
    }
    for w in by_wrap.iter().rev().take(2) {
        let _ = writeln!(
            out,
            "- HIGH @ offset `{}`: `flush_lower_wrap={:.4}`, `gt_120={:.4}`, `40_90={:.4}`, `med_len={:.0}`, `nl_kb={:.2}`, `list_indent={:.4}`",
            w.offset, w.flush_lower_wrap, w.frac_len_gt_120, w.frac_len_40_90, w.med_line_len, w.nl_per_kb, w.list_indent_share
        );
    }
    let _ = writeln!(out);
}

fn format_threshold_sweep(out: &mut String, corpora: &[(String, Vec<WindowMetrics>)]) {
    let _ = writeln!(
        out,
        "## Candidate Threshold Sweep (% of 2 MB Windows Classified `HardWrapped`)"
    );
    let _ = writeln!(out);

    let _ = writeln!(out, "### A. Rule: `flush_lower_wrap >= T`");
    let mut header = String::from("| Threshold `T` |");
    let mut sep = String::from("| :--- |");
    for (name, _) in corpora {
        let _ = write!(header, " `{}` |", name);
        let _ = write!(sep, " ---: |");
    }
    let _ = writeln!(out, "{}", header);
    let _ = writeln!(out, "{}", sep);

    // Direct integer-exact shared pipeline classification row (Claude 171a #5):
    let mut locked_row = String::from("| **`LOCKED (15% int)`** |");
    for (_, wins) in corpora {
        let hits = wins
            .iter()
            .filter(|w| w.locked_prior == ProseWrapPrior::HardWrapped)
            .count();
        let pct = (hits as f64 / wins.len().max(1) as f64) * 100.0;
        let _ = write!(locked_row, " {:>6.2}% ({}/{}) |", pct, hits, wins.len());
    }
    let _ = writeln!(out, "{}", locked_row);

    for &t in &[0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40] {
        let mut row = format!("| `{:.2}` |", t);
        for (_, wins) in corpora {
            let hits = wins.iter().filter(|w| w.flush_lower_wrap >= t).count();
            let pct = (hits as f64 / wins.len().max(1) as f64) * 100.0;
            let _ = write!(row, " {:>6.2}% ({}/{}) |", pct, hits, wins.len());
        }
        let _ = writeln!(out, "{}", row);
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "### B. Rule: `frac_len_gt_120 <= T`");
    let _ = writeln!(out, "{}", header);
    let _ = writeln!(out, "{}", sep);
    for &t in &[0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30] {
        let mut row = format!("| `{:.2}` |", t);
        for (_, wins) in corpora {
            let hits = wins.iter().filter(|w| w.frac_len_gt_120 <= t).count();
            let pct = (hits as f64 / wins.len().max(1) as f64) * 100.0;
            let _ = write!(row, " {:>6.2}% ({}/{}) |", pct, hits, wins.len());
        }
        let _ = writeln!(out, "{}", row);
    }
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "### C. Composite Rule: `flush_lower_wrap >= T_wrap && frac_len_gt_120 <= 0.10`"
    );
    let _ = writeln!(out, "{}", header);
    let _ = writeln!(out, "{}", sep);
    for &t in &[0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30] {
        let mut row = format!("| `T_wrap = {:.2}` |", t);
        for (_, wins) in corpora {
            let hits = wins
                .iter()
                .filter(|w| w.flush_lower_wrap >= t && w.frac_len_gt_120 <= 0.10)
                .count();
            let pct = (hits as f64 / wins.len().max(1) as f64) * 100.0;
            let _ = write!(row, " {:>6.2}% ({}/{}) |", pct, hits, wins.len());
        }
        let _ = writeln!(out, "{}", row);
    }
    let _ = writeln!(out);
}

fn parse_target_spec(spec: &str) -> (&str, Option<usize>) {
    if let Some(colon_idx) = spec.rfind(':') {
        if colon_idx > 1 {
            if let Ok(n) = spec[colon_idx + 1..].parse::<usize>() {
                return (&spec[..colon_idx], Some(n));
            }
        }
    }
    (spec, None)
}

fn default_targets() -> Vec<String> {
    let candidates = [
        "..\\TrainingCorpus\\gutenberg_full.txt",
        "..\\TrainingCorpus\\wikitext103_full.txt",
        "..\\TrainingCorpus\\smollm_cosmopedia-v2.txt",
    ];
    candidates.iter().map(|s| s.to_string()).collect()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut out_path: Option<String> = None;
    let mut targets: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        if args[i] == "--out" {
            if i + 1 >= args.len() {
                eprintln!("ERROR: --out requires a file path");
                std::process::exit(1);
            }
            out_path = Some(args[i + 1].clone());
            i += 2;
        } else {
            targets.push(args[i].clone());
            i += 1;
        }
    }

    if targets.is_empty() {
        targets = default_targets();
    }

    let mut report = String::with_capacity(16_384);
    let _ = writeln!(
        &mut report,
        "# Delta V17 — Step 1 Empirical Wrap-Prior Calibration Table (Gate 2)"
    );
    let _ = writeln!(&mut report);
    let _ = writeln!(
        &mut report,
        "- **Window Size:** `2,097,152` bytes (exact pre-snap 2 MB reader window)"
    );
    let _ = writeln!(
        &mut report,
        "- **Shared Function:** `delta_v17::scanner::compute_prose_wrap_prior_counts` (Rule A: `nonempty >= 8 && flush_lower_wraps * 100 >= 15 * nonempty`)"
    );
    let _ = writeln!(&mut report);

    let mut all_corpora: Vec<(String, Vec<WindowMetrics>)> = Vec::new();

    for spec in &targets {
        let (path_str, max_win) = parse_target_spec(spec);
        let short_name = Path::new(path_str)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(path_str)
            .to_string();

        eprint!("Scanning {} ...", short_name);
        match scan_corpus(path_str, max_win) {
            Ok((size, windows, elapsed, books_opt)) => {
                if let Some(books) = books_opt {
                    eprintln!(
                        " {} windows ({} books) in {:.2}s",
                        windows.len(),
                        books,
                        elapsed
                    );
                } else {
                    eprintln!(" {} windows in {:.2}s", windows.len(), elapsed);
                }
                format_corpus_report(&mut report, &short_name, size, &windows, elapsed, books_opt);
                all_corpora.push((short_name, windows));
            }
            Err(err) => {
                eprintln!(" FAILED: {}", err);
                std::process::exit(1);
            }
        }
    }

    format_threshold_sweep(&mut report, &all_corpora);

    print!("{}", report);

    if let Some(ref dest) = out_path {
        if let Err(e) = fs::write(dest, &report) {
            eprintln!("ERROR: Failed to write report to '{}': {}", dest, e);
            std::process::exit(1);
        }
        eprintln!("Saved calibration table to: {}", dest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_wrapped_72col_prose_separates_from_soft_wrapped_prose() {
        let hard_para = "\
It is a truth universally acknowledged, that a single man in possession\n\
of a good fortune, must be in want of a wife. However little known the\n\
feelings or views of such a man may be on his first entering a\n\
neighbourhood, this truth is so well fixed in the minds of the\n\
surrounding families, that he is considered the rightful property of\n\
some one or other of their daughters.\n\n";
        let hard_buf = hard_para.repeat(200);
        let hard_m = analyze_window(hard_buf.as_bytes(), 0);

        let soft_para = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters.\n";
        let soft_buf = soft_para.repeat(200);
        let soft_m = analyze_window(soft_buf.as_bytes(), 0);

        assert!(
            hard_m.flush_lower_wrap > 0.60,
            "hard flush_lower_wrap={}",
            hard_m.flush_lower_wrap
        );
        assert_eq!(hard_m.locked_prior, ProseWrapPrior::HardWrapped);
        assert_eq!(hard_m.frac_len_gt_120, 0.0);

        assert_eq!(soft_m.flush_lower_wrap, 0.0);
        assert_eq!(soft_m.locked_prior, ProseWrapPrior::SoftWrapped);
        assert_eq!(soft_m.frac_len_gt_120, 1.0);
    }
}
