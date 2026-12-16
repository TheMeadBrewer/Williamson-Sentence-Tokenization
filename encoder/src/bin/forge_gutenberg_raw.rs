// forge_gutenberg_raw.rs
// Delta v17 — Deterministic Multi-Threaded Raw Project Gutenberg Corpus Forger
//
// Reads all book directories in `txt-files.tar\txt-files\cache\epub` (reading from NVMe D:),
// selects at most ONE canonical UTF-8 `.txt` file per numeric book folder (preferring `pg<id>.txt`,
// then `pg<id>-0.txt`, then any valid UTF-8 `.txt` in deterministic lexical order), strips an
// optional leading UTF-8 BOM (`EF BB BF`) so mid-stream books don't inject interior BOMs, and
// streams them in strict numeric eBook ID order (`1, 2, ..., N`) separated by `\r\n\r\n` onto
// `TrainingCorpus\gutenberg_raw_hardwrapped.txt`.
//
// Uses an 8-worker bounded pre-read ring so 76,649 small-file opens on `D:` overlap completely
// with sequential 16 MB buffered writes on `C:`.
//
// Verum Super Omnia

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crossbeam::channel;

struct BookEntry {
    id_num: u64,
    dir_name: String,
    dir_path: PathBuf,
}

enum BookOutcome {
    Valid {
        idx: usize,
        bytes: Vec<u8>,
        had_bom: bool,
    },
    SkippedNonUtf8 {
        idx: usize,
        path: PathBuf,
    },
    SkippedEmptyOrMissing {
        idx: usize,
    },
}

fn choose_canonical_txt(dir: &Path, dir_name: &str) -> Option<PathBuf> {
    let primary = dir.join(format!("pg{}.txt", dir_name));
    if primary.is_file() {
        return Some(primary);
    }
    let utf8_zero = dir.join(format!("pg{}-0.txt", dir_name));
    if utf8_zero.is_file() {
        return Some(utf8_zero);
    }

    let mut candidates: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("txt"))
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let epub_root = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(r"txt-files.tar\txt-files\cache\epub");
    let out_path = args.get(2).map(String::as_str).unwrap_or(
        r"TrainingCorpus\gutenberg_raw_hardwrapped.txt",
    );

    let t0 = Instant::now();
    println!("=== FORGE RAW PROJECT GUTENBERG CORPUS ===");
    println!("Source root : {}", epub_root);
    println!("Target file : {}", out_path);

    let mut entries: Vec<BookEntry> = fs::read_dir(epub_root)
        .unwrap_or_else(|e| panic!("Failed to open '{}': {}", epub_root, e))
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let ft = e.file_type().ok()?;
            if !ft.is_dir() {
                return None;
            }
            let name = e.file_name().into_string().ok()?;
            let id_num = name.parse::<u64>().unwrap_or(u64::MAX);
            Some(BookEntry {
                id_num,
                dir_name: name,
                dir_path: e.path(),
            })
        })
        .collect();

    // Deterministic numeric eBook ID sort (ties broken lexically)
    entries.sort_by(|a, b| a.id_num.cmp(&b.id_num).then_with(|| a.dir_name.cmp(&b.dir_name)));
    let total_dirs = entries.len();
    println!(
        "Discovered  : {} book folders in {:.2}s",
        total_dirs,
        t0.elapsed().as_secs_f64()
    );

    if let Some(parent) = Path::new(out_path).parent() {
        fs::create_dir_all(parent).expect("create target parent directory");
    }
    let out_file =
        File::create(out_path).unwrap_or_else(|e| panic!("Failed to create '{}': {}", out_path, e));
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, out_file);

    let num_workers = 8usize;
    let next_idx = AtomicUsize::new(0);
    let (tx, rx) = channel::bounded::<BookOutcome>(256);

    crossbeam::scope(|s| {
        for _ in 0..num_workers {
            let tx_w = tx.clone();
            let entries_ref = &entries;
            let next_ref = &next_idx;
            s.spawn(move |_| loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= entries_ref.len() {
                    break;
                }
                let entry = &entries_ref[idx];
                let outcome = match choose_canonical_txt(&entry.dir_path, &entry.dir_name) {
                    None => BookOutcome::SkippedEmptyOrMissing { idx },
                    Some(txt_path) => match fs::read(&txt_path) {
                        Err(_) => BookOutcome::SkippedEmptyOrMissing { idx },
                        Ok(raw) if raw.is_empty() => BookOutcome::SkippedEmptyOrMissing { idx },
                        Ok(mut raw) => {
                            let had_bom = raw.starts_with(&[0xEF, 0xBB, 0xBF]);
                            if had_bom {
                                raw.drain(0..3);
                            }
                            if raw.is_empty() {
                                BookOutcome::SkippedEmptyOrMissing { idx }
                            } else if std::str::from_utf8(&raw).is_ok() {
                                BookOutcome::Valid {
                                    idx,
                                    bytes: raw,
                                    had_bom,
                                }
                            } else {
                                BookOutcome::SkippedNonUtf8 {
                                    idx,
                                    path: txt_path,
                                }
                            }
                        }
                    },
                };
                if tx_w.send(outcome).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        // Reorder buffer guarantees strict numeric eBook ID output order (`0 .. total_dirs`)
        let mut pending: Vec<Option<BookOutcome>> = (0..total_dirs).map(|_| None).collect();
        let mut commit_cursor = 0usize;

        let mut forged_books = 0u64;
        let mut stripped_boms = 0u64;
        let mut skipped_non_utf8 = 0u64;
        let mut skipped_empty_or_missing = 0u64;
        let mut total_bytes_written = 0u64;

        for item in rx {
            let idx = match &item {
                BookOutcome::Valid { idx, .. }
                | BookOutcome::SkippedNonUtf8 { idx, .. }
                | BookOutcome::SkippedEmptyOrMissing { idx } => *idx,
            };
            pending[idx] = Some(item);

            while commit_cursor < total_dirs {
                let Some(ready) = pending[commit_cursor].take() else {
                    break;
                };
                match ready {
                    BookOutcome::Valid { bytes, had_bom, .. } => {
                        if forged_books > 0 {
                            writer.write_all(b"\r\n\r\n").expect("write separator");
                            total_bytes_written += 4;
                        }
                        writer.write_all(&bytes).expect("write book payload");
                        total_bytes_written += bytes.len() as u64;
                        forged_books += 1;
                        if had_bom {
                            stripped_boms += 1;
                        }
                    }
                    BookOutcome::SkippedNonUtf8 { path, .. } => {
                        skipped_non_utf8 += 1;
                        if skipped_non_utf8 <= 5 {
                            eprintln!("  [skip non-UTF8] {}", path.display());
                        }
                    }
                    BookOutcome::SkippedEmptyOrMissing { .. } => {
                        skipped_empty_or_missing += 1;
                    }
                }
                commit_cursor += 1;
                if commit_cursor % 10_000 == 0 {
                    println!(
                        "  Progress: {:>6} / {} folders | forged: {:>6} | {:.2} GB written ({:.1}s)",
                        commit_cursor,
                        total_dirs,
                        forged_books,
                        total_bytes_written as f64 / 1e9,
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
        }

        writer.flush().expect("flush output corpus");
        let elapsed = t0.elapsed().as_secs_f64();
        println!("------------------------------------------");
        println!("Forged UTF-8 books     : {}", forged_books);
        println!("Stripped leading BOMs  : {}", stripped_boms);
        println!("Skipped non-UTF8 files : {}", skipped_non_utf8);
        println!("Skipped empty/missing  : {}", skipped_empty_or_missing);
        println!(
            "Total corpus size      : {} bytes ({:.2} GB)",
            total_bytes_written,
            total_bytes_written as f64 / 1e9
        );
        println!(
            "Elapsed                : {:.2}s ({:.2} GB/s write)",
            elapsed,
            (total_bytes_written as f64 / 1e9) / elapsed.max(1e-6)
        );
    })
    .expect("forger worker scope");
}
