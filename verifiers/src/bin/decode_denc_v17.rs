// decode_denc_v17.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Section: Constant-Memory Streaming Decoder, Two-Verdict Verifier & Token Microscope
//
// Compiler-enforced zero shared code with the delta_v17 encoder crate (Ledger A7).
// Constant O(1) memory verification via 64 KB heap chunks (Ledger C1, C2, F3).
//
// Exit Codes in --verify mode:
//   0 = VERIFY BYTES: PASS and VERIFY FORMAT: PASS (or --bytes-only with bytes PASS)
//   1 = VERIFY BYTES: FAIL (data mismatch, truncation, missing 0xE0, trailing bytes, or reserved wire bits)
//   2 = VERIFY BYTES: PASS, VERIFY FORMAT: FAIL (100% lossless bytes, lattice/cap rule violation)
//
// Verum Super Omnia

use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::time::Instant;

const SENTINEL: u8 = 0xE0;
const BUF_CAPACITY: usize = 8 * 1024 * 1024; // 8 MB sequential pre-fetch buffer
const STREAM_CHUNK: usize = 64 * 1024;       // 64 KB heap chunk for O(1) verification (C1, C2)

const MAX_PROSE_BODY_BYTES: usize = 2048;
const MAX_CLOSING_DELIM_BYTES: usize = 32;
const MAX_TRAILING_WS_BYTES: usize = 512;
const MAX_PROSE_NATURAL_CEILING: usize =
    MAX_PROSE_BODY_BYTES + MAX_CLOSING_DELIM_BYTES + MAX_TRAILING_WS_BYTES; // 2592
const MAX_CODE_BYTES: usize = 2048; // Ledger F3 (supersedes B10)
const MAX_ENTROPIC_BYTES: usize = 2048;

// ============================================================================
// Metrics & Histogram Structures
// ============================================================================

struct DecodeStats {
    total_records: u64,
    payload_bytes: u64,
    reconstructed_bytes: u64,
    prose_count: u64,
    code_count: u64,
    entropic_count: u64,
    exact_buckets: [u64; 65],
    range_buckets: [u64; 7],
    max_observed: usize,
    newline_boundaries: u64,
    non_newline_endings: u64,
    forced_splits: u64,
}

impl DecodeStats {
    fn new() -> Self {
        Self {
            total_records: 0,
            payload_bytes: 0,
            reconstructed_bytes: 0,
            prose_count: 0,
            code_count: 0,
            entropic_count: 0,
            exact_buckets: [0; 65],
            range_buckets: [0; 7],
            max_observed: 0,
            newline_boundaries: 0,
            non_newline_endings: 0,
            forced_splits: 0,
        }
    }

    fn record_size(&mut self, len: usize) {
        if len > self.max_observed {
            self.max_observed = len;
        }
        if len <= 64 {
            self.exact_buckets[len] += 1;
        } else if len <= 128 {
            self.range_buckets[0] += 1;
        } else if len <= 256 {
            self.range_buckets[1] += 1;
        } else if len <= 512 {
            self.range_buckets[2] += 1;
        } else if len <= 1024 {
            self.range_buckets[3] += 1;
        } else if len <= 2048 {
            self.range_buckets[4] += 1;
        } else if len <= 4096 {
            self.range_buckets[5] += 1;
        } else {
            self.range_buckets[6] += 1;
        }
    }
}

// ============================================================================
// Strict Format Lattice & Cap Validator (Finding #10, Claude #1, Claude #3)
// ============================================================================

struct FormatValidator {
    file_type_code: Option<u8>,
    prev_c_flag: u8,
    first_error: Option<String>,
}

impl FormatValidator {
    fn new() -> Self {
        Self {
            file_type_code: None,
            prev_c_flag: 0,
            first_error: None,
        }
    }

    fn record_error(&mut self, record_idx: u64, msg: String) {
        if self.first_error.is_none() {
            self.first_error = Some(format!("at record {}: {}", record_idx, msg));
        }
    }

    fn check_tag_and_len(
        &mut self,
        record_idx: u64,
        type_code: u8,
        delta_code: u8,
        newline_type: u8,
        c_flag: u8,
        len: usize,
    ) {
        // B11: One mode per file — no per-record mode switching.
        match self.file_type_code {
            None => self.file_type_code = Some(type_code),
            Some(expected) if expected != type_code => {
                self.record_error(
                    record_idx,
                    format!(
                        "per-record mode switch detected (file mode={}, record mode={})",
                        expected, type_code
                    ),
                );
            }
            _ => {}
        }

        // Delta code legality (0, 1, 2 legal; 3 reserved; B9 & Finding #15).
        if delta_code > 2 {
            self.record_error(record_idx, format!("reserved delta_code {}", delta_code));
        } else if record_idx == 0 {
            if delta_code != 0 {
                self.record_error(
                    record_idx,
                    format!("first record at BOF must have delta=0, got {}", delta_code),
                );
            }
        } else if self.prev_c_flag == 1 {
            if delta_code != 0 {
                self.record_error(
                    record_idx,
                    format!(
                        "continuation record after C=1 must have delta=0, got {}",
                        delta_code
                    ),
                );
            }
        } else if delta_code == 0 {
            self.record_error(
                record_idx,
                "delta=0 is illegal on non-BOF record when previous record had C=0".into(),
            );
        }

        // C flag + newline_type legality.
        if c_flag == 1 && newline_type != 0 {
            self.record_error(
                record_idx,
                format!("C=1 forced split cannot carry newline_type={}", newline_type),
            );
        }
        if type_code == 0 && newline_type != 0 {
            self.record_error(
                record_idx,
                format!("Prose record must have newline_type=0, got {}", newline_type),
            );
        }

        // Mode length cap checks (Code capped at 2,048 bytes per Ledger F3 — supersedes B10).
        match type_code {
            1 => {
                if len > MAX_CODE_BYTES {
                    self.record_error(
                        record_idx,
                        format!("Code record length {} exceeds {} cap", len, MAX_CODE_BYTES),
                    );
                }
            }
            2 => {
                if len > MAX_ENTROPIC_BYTES {
                    self.record_error(
                        record_idx,
                        format!("Entropic record length {} exceeds {} cap", len, MAX_ENTROPIC_BYTES),
                    );
                }
            }
            0 => {
                if c_flag == 1 && len > MAX_PROSE_BODY_BYTES {
                    self.record_error(
                        record_idx,
                        format!(
                            "Prose ForcedSplit (C=1) length {} exceeds {} cap",
                            len, MAX_PROSE_BODY_BYTES
                        ),
                    );
                } else if c_flag == 0 && len > MAX_PROSE_NATURAL_CEILING {
                    self.record_error(
                        record_idx,
                        format!(
                            "Prose record length {} exceeds hard ceiling {} (2048 + 32 + 512)",
                            len, MAX_PROSE_NATURAL_CEILING
                        ),
                    );
                }
            }
            _ => {}
        }

        self.prev_c_flag = c_flag;
    }

    /// Decomposed Prose natural-record check when 2048 < len <= 2592 (Claude #1).
    fn check_prose_oversized_window(&mut self, record_idx: u64, payload: &[u8]) {
        if self.first_error.is_some() || payload.len() <= MAX_PROSE_BODY_BYTES {
            return;
        }
        let len = payload.len();

        // 1. Measure contiguous locked whitespace at the tail of the record.
        let mut ws_start = len;
        while ws_start > 0 && is_locked_whitespace(payload[ws_start - 1]) {
            ws_start -= 1;
        }
        let raw_ws_len = len - ws_start;

        // 2. Step backward over 16A closing delimiters (ASCII + 3-byte UTF-8 curly quotes).
        let mut body_end = ws_start;
        while body_end > 0 {
            if matches!(payload[body_end - 1], b'"' | b'\'' | b')' | b']' | b'}') {
                body_end -= 1;
            } else if body_end >= 3
                && payload[body_end - 3] == 0xE2
                && payload[body_end - 2] == 0x80
                && matches!(payload[body_end - 1], 0x99 | 0x9D)
            {
                body_end -= 3;
            } else {
                break;
            }
        }
        let close_delim_len = ws_start - body_end;
        if close_delim_len > MAX_CLOSING_DELIM_BYTES {
            self.record_error(
                record_idx,
                format!(
                    "Prose closing delimiter run ({} bytes) exceeds {} cap",
                    close_delim_len, MAX_CLOSING_DELIM_BYTES
                ),
            );
            return;
        }

        let ended_on_punct_or_delim = close_delim_len > 0
            || (body_end > 0 && matches!(payload[body_end - 1], b'.' | b'!' | b'?'));

        if ended_on_punct_or_delim {
            if raw_ws_len > MAX_TRAILING_WS_BYTES {
                self.record_error(
                    record_idx,
                    format!(
                        "Prose trailing whitespace ({} bytes) exceeds {} cap",
                        raw_ws_len, MAX_TRAILING_WS_BYTES
                    ),
                );
                return;
            }
            if body_end > MAX_PROSE_BODY_BYTES {
                self.record_error(
                    record_idx,
                    format!(
                        "Prose pre-delimiter body ({} bytes) exceeds {} cap",
                        body_end, MAX_PROSE_BODY_BYTES
                    ),
                );
            }
        } else {
            // Structural newline break: at most 512 bytes of trailing whitespace
            // may extend beyond the 2048-byte scan window.
            let effective_body = len - raw_ws_len.min(MAX_TRAILING_WS_BYTES);
            if effective_body > MAX_PROSE_BODY_BYTES {
                self.record_error(
                    record_idx,
                    format!(
                        "Prose structural-break body ({} bytes) exceeds {} cap",
                        effective_body, MAX_PROSE_BODY_BYTES
                    ),
                );
            }
        }
    }
}

#[inline(always)]
fn is_locked_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

// ============================================================================
// Core Streaming Helpers
// ============================================================================

#[inline(always)]
fn read_varint(reader: &mut BufReader<File>) -> io::Result<u64> {
    let mut value = 0u64;
    let mut shift: u32 = 0;
    let mut byte = [0u8; 1];

    loop {
        reader.read_exact(&mut byte)?;
        let b = byte[0];
        if shift == 63 && (b & 0x7E) != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint overflow"));
        }
        value |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint overflow"));
        }
    }

    Ok(value)
}

fn skip_exact(reader: &mut BufReader<File>, len: u64) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let copied = io::copy(&mut reader.by_ref().take(len), &mut io::sink())?;
    if copied != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("Truncated stream while skipping {} bytes (got {})", len, copied),
        ));
    }
    Ok(())
}

fn validate_header(reader: &mut BufReader<File>) -> io::Result<()> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"DENC" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid magic bytes (not DENC)",
        ));
    }

    let mut version = [0u8; 1];
    reader.read_exact(&mut version)?;
    if version[0] != 0x01 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported version 0x{:02X}", version[0]),
        ));
    }

    let header_len = read_varint(reader)?;
    skip_exact(reader, header_len)?;
    Ok(())
}

fn fail_bytes(verify_mode: bool, msg: &str) -> ! {
    if verify_mode {
        println!("VERIFY BYTES:  FAIL ({})", msg);
    } else {
        eprintln!("\nERROR: {}", msg);
    }
    std::process::exit(1);
}

fn print_live_progress(start_time: Instant, stats: &DecodeStats) {
    let elapsed = start_time.elapsed().as_secs_f64();
    let gb_decoded = stats.reconstructed_bytes as f64 / 1e9;
    let throughput = if elapsed > 0.0 { gb_decoded / elapsed } else { 0.0 };

    let total = stats.total_records.max(1) as f64;
    let p_pct = (stats.prose_count as f64 / total) * 100.0;
    let c_pct = (stats.code_count as f64 / total) * 100.0;
    let e_pct = (stats.entropic_count as f64 / total) * 100.0;

    eprint!(
        "\r[ {:>6.1}s] {:>11} records | {:>6.2} GB decoded | {:>5.2} GB/s | Prose: {:.0}% Code: {:.0}% Entropic: {:.0}% ",
        elapsed, stats.total_records, gb_decoded, throughput, p_pct, c_pct, e_pct
    );
}

// ============================================================================
// Mode 1 & 3: Streaming Audit / Two-Verdict Verify Engine
// ============================================================================

fn run_audit_verify(
    denc_path: &str,
    orig_path: Option<&str>,
    check_format: bool,
    bytes_only: bool,
) {
    let verify_mode = orig_path.is_some();
    let start_time = Instant::now();
    let mut stats = DecodeStats::new();
    let mut validator = FormatValidator::new();

    let denc_file = File::open(denc_path)
        .unwrap_or_else(|e| fail_bytes(verify_mode, &format!("Failed to open DENC file: {}", e)));
    let mut reader = BufReader::with_capacity(BUF_CAPACITY, denc_file);
    if let Err(e) = validate_header(&mut reader) {
        fail_bytes(verify_mode, &format!("Header validation failed: {}", e));
    }

    let mut orig_reader = orig_path.map(|p| {
        let f = File::open(p).unwrap_or_else(|e| {
            fail_bytes(verify_mode, &format!("Failed to open original file: {}", e))
        });
        BufReader::with_capacity(BUF_CAPACITY, f)
    });

    // Heap-allocated 64 KB buffers — zero stack pressure on Windows (Ledger C1, C2).
    let mut payload_chunk = vec![0u8; STREAM_CHUNK];
    let mut orig_chunk = vec![0u8; STREAM_CHUNK];
    let mut tag_buf = [0u8; 1];
    let mut last_update = Instant::now();

    loop {
        let bytes_read = reader
            .read(&mut tag_buf)
            .unwrap_or_else(|e| fail_bytes(verify_mode, &format!("I/O error reading tag: {}", e)));
        if bytes_read == 0 {
            fail_bytes(verify_mode, "File truncated before EOF sentinel 0xE0");
        }

        let tag = tag_buf[0];
        if tag == SENTINEL {
            let mut extra = [0u8; 1];
            let trailing_denc = reader.read(&mut extra).unwrap_or_else(|e| {
                fail_bytes(verify_mode, &format!("I/O error after sentinel: {}", e))
            });
            if trailing_denc != 0 {
                fail_bytes(verify_mode, "Extra bytes detected after EOF sentinel 0xE0");
            }

            if let Some(ref mut orig) = orig_reader {
                let mut trailing = [0u8; 1];
                let trailing_orig = orig.read(&mut trailing).unwrap_or_else(|e| {
                    fail_bytes(verify_mode, &format!("I/O error reading original EOF: {}", e))
                });
                if trailing_orig != 0 {
                    fail_bytes(
                        verify_mode,
                        "Original file has trailing bytes after decoded stream ended",
                    );
                }
            }

            // Final record must not leave a dangling C=1 continuation at EOF.
            if stats.total_records > 0 && validator.prev_c_flag == 1 {
                validator.record_error(
                    stats.total_records - 1,
                    "final record before sentinel has dangling C=1 continuation flag".into(),
                );
            }

            break;
        }

        let record_idx = stats.total_records;
        let type_code = (tag >> 5) & 0b111;
        let delta_code = (tag >> 3) & 0b11;
        let newline_type = (tag >> 1) & 0b11;
        let c_flag = tag & 0b1;

        // Finding #12: reserved wire bits are hard framing errors (Exit 1).
        if type_code > 2 {
            fail_bytes(
                verify_mode,
                &format!(
                    "Reserved/illegal type_code {} (tag 0x{:02X}) at record {}",
                    type_code, tag, record_idx
                ),
            );
        }
        if newline_type == 0b11 {
            fail_bytes(
                verify_mode,
                &format!(
                    "Reserved newline_type 0b11 (tag 0x{:02X}) at record {}",
                    tag, record_idx
                ),
            );
        }

        match type_code {
            0 => stats.prose_count += 1,
            1 => stats.code_count += 1,
            2 => stats.entropic_count += 1,
            _ => unreachable!(),
        }

        if c_flag == 1 {
            stats.forced_splits += 1;
        } else if newline_type > 0 {
            stats.newline_boundaries += 1;
        } else {
            stats.non_newline_endings += 1;
        }

        let len_u64 = read_varint(&mut reader).unwrap_or_else(|e| {
            fail_bytes(
                verify_mode,
                &format!("Corrupt/truncated length varint at record {}: {}", record_idx, e),
            )
        });
        let len = usize::try_from(len_u64).unwrap_or_else(|_| {
            fail_bytes(
                verify_mode,
                &format!("Record {} length {} overflows usize", record_idx, len_u64),
            )
        });

        if check_format {
            validator.check_tag_and_len(record_idx, type_code, delta_code, newline_type, c_flag, len);
        }

        let nl_bytes: u64 = match newline_type {
            1 => 1,
            2 => 2,
            _ => 0,
        };
        stats.payload_bytes += len_u64;
        stats.reconstructed_bytes += len_u64 + nl_bytes;
        stats.total_records += 1;
        stats.record_size(len);

        let needs_prose_window_inspect = check_format
            && type_code == 0
            && c_flag == 0
            && len > MAX_PROSE_BODY_BYTES
            && len <= MAX_PROSE_NATURAL_CEILING;

        if let Some(ref mut orig) = orig_reader {
            let mut remaining = len;
            let mut first_chunk = true;
            while remaining > 0 {
                let step = remaining.min(STREAM_CHUNK);
                if let Err(e) = reader.read_exact(&mut payload_chunk[..step]) {
                    fail_bytes(
                        verify_mode,
                        &format!("Truncated DENC payload at record {}: {}", record_idx, e),
                    );
                }
                if let Err(e) = orig.read_exact(&mut orig_chunk[..step]) {
                    fail_bytes(
                        verify_mode,
                        &format!("Original file ended early at record {}: {}", record_idx, e),
                    );
                }
                if payload_chunk[..step] != orig_chunk[..step] {
                    fail_bytes(
                        verify_mode,
                        &format!("Payload byte mismatch at record {}", record_idx),
                    );
                }
                if first_chunk && needs_prose_window_inspect {
                    // len <= 2592 <= 65536, so the entire record sits in payload_chunk[..len].
                    validator.check_prose_oversized_window(record_idx, &payload_chunk[..len]);
                }
                first_chunk = false;
                remaining -= step;
            }

            if newline_type == 1 {
                let mut nl = [0u8; 1];
                if orig.read_exact(&mut nl).is_err() || nl[0] != b'\n' {
                    fail_bytes(
                        verify_mode,
                        &format!("Expected LF (0x0A) newline at record {}", record_idx),
                    );
                }
            } else if newline_type == 2 {
                let mut nl = [0u8; 2];
                if orig.read_exact(&mut nl).is_err() || nl != [b'\r', b'\n'] {
                    fail_bytes(
                        verify_mode,
                        &format!("Expected CRLF (0x0D 0x0A) newline at record {}", record_idx),
                    );
                }
            }
        } else if needs_prose_window_inspect {
            // Audit mode with --strict-format: len <= 2592 fits easily in payload_chunk.
            if let Err(e) = reader.read_exact(&mut payload_chunk[..len]) {
                fail_bytes(
                    verify_mode,
                    &format!("Truncated DENC payload at record {}: {}", record_idx, e),
                );
            }
            validator.check_prose_oversized_window(record_idx, &payload_chunk[..len]);
        } else if let Err(e) = skip_exact(&mut reader, len_u64) {
            fail_bytes(
                verify_mode,
                &format!("Truncated DENC payload at record {}: {}", record_idx, e),
            );
        }

        if stats.total_records % 10_000_000 == 0 || last_update.elapsed().as_secs() >= 5 {
            print_live_progress(start_time, &stats);
            last_update = Instant::now();
        }
    }

    print_live_progress(start_time, &stats);
    eprintln!();

    print_final_stats(
        denc_path,
        &stats,
        start_time,
        verify_mode,
        check_format,
        validator.first_error.as_deref(),
    );

    if verify_mode {
        println!(
            "VERIFY BYTES:  PASS ({} bytes matched, sentinel 0xE0 confirmed)",
            stats.reconstructed_bytes
        );
        match validator.first_error {
            None => {
                println!("VERIFY FORMAT: PASS (strict lattice & cap invariants confirmed)");
            }
            Some(ref err) => {
                println!("VERIFY FORMAT: FAIL ({})", err);
                if !bytes_only {
                    std::process::exit(2);
                }
            }
        }
    } else if check_format {
        match validator.first_error {
            None => println!("VERIFY FORMAT: PASS (strict lattice & cap invariants confirmed)"),
            Some(ref err) => {
                println!("VERIFY FORMAT: FAIL ({})", err);
                std::process::exit(2);
            }
        }
    }
}

fn print_final_stats(
    file: &str,
    stats: &DecodeStats,
    start_time: Instant,
    verified: bool,
    checked_format: bool,
    format_err: Option<&str>,
) {
    let elapsed = start_time.elapsed().as_secs_f64();
    let gb = stats.reconstructed_bytes as f64 / 1e9;
    let total = stats.total_records.max(1) as f64;

    println!("\nDENC V17 — Decode Stats");
    println!("═══════════════════════════════════════════════════");
    println!("File: {}", file);
    println!("Records: {}", stats.total_records);
    println!("Payload bytes: {} ({:.2} GB)", stats.payload_bytes, stats.payload_bytes as f64 / 1e9);
    println!("Reconstructed bytes: {} ({:.2} GB)", stats.reconstructed_bytes, gb);
    println!(
        "Decode time: {:.3}s ({:.2} GB/s)",
        elapsed,
        gb / elapsed.max(1e-6)
    );
    println!(
        "Bytes verdict: {}",
        if verified { "PASS — lossless" } else { "N/A (Audit only)" }
    );
    if checked_format {
        println!(
            "Format verdict: {}",
            match format_err {
                None => "PASS — strict format valid".to_string(),
                Some(e) => format!("FAIL — {}", e),
            }
        );
    }

    println!("\nMode Distribution:");
    println!(
        " Prose {:>11} {:>5.1}%",
        stats.prose_count,
        (stats.prose_count as f64 / total) * 100.0
    );
    println!(
        " Code {:>11} {:>5.1}%",
        stats.code_count,
        (stats.code_count as f64 / total) * 100.0
    );
    println!(
        " Entropic {:>11} {:>5.1}%",
        stats.entropic_count,
        (stats.entropic_count as f64 / total) * 100.0
    );

    println!("\nToken Size Histogram:");
    println!(" 0 bytes : {:>12}", stats.exact_buckets[0]);
    let small_sum: u64 = stats.exact_buckets[1..=16].iter().sum();
    println!(" 1–16 : {:>12}", small_sum);
    let mid_sum: u64 = stats.exact_buckets[17..=32].iter().sum();
    println!(" 17–32 : {:>12}", mid_sum);
    let large_sum: u64 = stats.exact_buckets[33..=64].iter().sum();
    println!(" 33–64 : {:>12}", large_sum);
    println!(" 65–128 : {:>12}", stats.range_buckets[0]);
    println!(" 129–256 : {:>12}", stats.range_buckets[1]);
    println!(" 257–512 : {:>12}", stats.range_buckets[2]);
    println!(" 513–1024 : {:>12}", stats.range_buckets[3]);
    println!(" 1025–2048 : {:>12}", stats.range_buckets[4]);
    println!(" 2049–4096 : {:>12}", stats.range_buckets[5]);
    println!(" 4097+ : {:>12}", stats.range_buckets[6]);
    println!(" Max observed : {:>12} bytes", stats.max_observed);

    println!("\nBoundary Counters:");
    println!(" Newline boundaries : {:>12}", stats.newline_boundaries);
    println!(" Non-newline endings : {:>12}", stats.non_newline_endings);
    println!(" Forced splits : {:>12}", stats.forced_splits);
    println!(" Zero-length tokens : {:>12}", stats.exact_buckets[0]);
    println!("═══════════════════════════════════════════════════");
}

// ============================================================================
// Mode 2: Semantic Inspection (The Microscope)
// ============================================================================

fn run_inspection(
    denc_path: &str,
    target_start: u64,
    target_end: u64,
    raw_bytes: bool,
) -> io::Result<()> {
    let mut reader = BufReader::with_capacity(BUF_CAPACITY, File::open(denc_path)?);
    validate_header(&mut reader)?;

    let mut current_idx = 0u64;
    let mut tag_buf = [0u8; 1];
    let mut payload_buf = Vec::new();

    while current_idx <= target_end {
        let bytes_read = reader.read(&mut tag_buf)?;
        if bytes_read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "File truncated before sentinel 0xE0",
            ));
        }
        if tag_buf[0] == SENTINEL {
            break;
        }

        let tag = tag_buf[0];
        let type_code = (tag >> 5) & 0b111;
        let newline_type = (tag >> 1) & 0b11;
        if type_code > 2 || newline_type == 0b11 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Reserved tag bits 0x{:02X} at token {}", tag, current_idx),
            ));
        }

        let len_u64 = read_varint(&mut reader)?;

        if current_idx >= target_start {
            let len = usize::try_from(len_u64)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Token too large"))?;
            payload_buf.resize(len, 0);
            reader.read_exact(&mut payload_buf)?;

            if raw_bytes {
                for b in &payload_buf {
                    print!("{:02x} ", b);
                }
                println!();
            } else {
                let t_name = match type_code {
                    0 => "Prose",
                    1 => "Code",
                    2 => "Entropic",
                    _ => "Unknown",
                };
                let nl_name = match newline_type {
                    0 => "None",
                    1 => "LF",
                    2 => "CRLF",
                    _ => "Res",
                };

                println!("\nTOKEN {}", current_idx);
                println!(
                    "TYPE: {:<8} | DELTA: {} | NEWLINE: {:<4} | CONT: {}",
                    t_name,
                    (tag >> 3) & 0b11,
                    nl_name,
                    tag & 0b1
                );
                println!("SIZE: {} bytes\n", len);

                println!("ASCII:");
                let ascii: String = payload_buf
                    .iter()
                    .map(|&b| if (32..=126).contains(&b) { b as char } else { '·' })
                    .collect();
                println!("{}\n", ascii);

                println!("HEX:");
                for (i, b) in payload_buf.iter().enumerate() {
                    print!("{:02x} ", b);
                    if (i + 1) % 16 == 0 {
                        println!();
                    }
                }
                println!();
            }
        } else {
            skip_exact(&mut reader, len_u64)?;
        }

        current_idx += 1;
    }

    Ok(())
}

// ============================================================================
// Mode 4: Show Whales — list token indices above a size threshold
// ============================================================================

fn run_show_whales(denc_path: &str, threshold: usize) -> io::Result<()> {
    let file = File::open(denc_path)?;
    let mut reader = BufReader::with_capacity(BUF_CAPACITY, file);
    validate_header(&mut reader)?;

    let mut tag_buf = [0u8; 1];
    let mut index: u64 = 0;
    let mut whale_count: u64 = 0;

    println!("Scanning for tokens > {} bytes in {}", threshold, denc_path);
    println!("{:<16} {:>12}  {}", "TOKEN_INDEX", "SIZE_BYTES", "TYPE");
    println!("{}", "-".repeat(42));

    loop {
        let n = reader.read(&mut tag_buf)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "File truncated before sentinel 0xE0",
            ));
        }

        let tag = tag_buf[0];
        if tag == SENTINEL {
            break;
        }

        let type_code = (tag >> 5) & 0b111;
        let newline_type = (tag >> 1) & 0b11;
        if type_code > 2 || newline_type == 0b11 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Reserved tag bits 0x{:02X} at token {}", tag, index),
            ));
        }

        let type_name = match type_code {
            0 => "Prose",
            1 => "Code",
            2 => "Entropic",
            _ => unreachable!(),
        };

        let len_u64 = read_varint(&mut reader)?;
        if len_u64 > threshold as u64 {
            println!("{:<16} {:>12}  {}", index, len_u64, type_name);
            whale_count += 1;
        }

        skip_exact(&mut reader, len_u64)?;
        index += 1;
    }

    println!("{}", "-".repeat(42));
    println!(
        "Found {} whale token(s) above {} bytes (scanned {} total)",
        whale_count, threshold, index
    );
    println!("\nInspect any with: --show-token <TOKEN_INDEX> <denc>");
    Ok(())
}

// ============================================================================
// Entry Point
// ============================================================================

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  decode_denc_v17 --verify <original> <denc> [--bytes-only]");
    eprintln!("  decode_denc_v17 --audit <denc> [--strict-format]");
    eprintln!("  decode_denc_v17 --show-token N <denc> [--raw-bytes | --pretty]");
    eprintln!("  decode_denc_v17 --show-range A:B <denc> [--raw-bytes | --pretty]");
    eprintln!("  decode_denc_v17 --show-first N <denc> [--raw-bytes | --pretty]");
    eprintln!("  decode_denc_v17 --show-whales <threshold_bytes> <denc>");
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 {
        print_usage();
        std::process::exit(1);
    }

    let mode = &args[1];

    match mode.as_str() {
        "--verify" => {
            let bytes_only = args.iter().any(|a| a == "--bytes-only");
            let positional: Vec<&String> = args[2..]
                .iter()
                .filter(|a| a.as_str() != "--bytes-only")
                .collect();
            if positional.len() != 2 {
                eprintln!("ERROR: --verify requires <original> <denc> [--bytes-only]");
                std::process::exit(1);
            }
            run_audit_verify(positional[1], Some(positional[0]), true, bytes_only);
        }
        "--audit" => {
            let strict_format = args.iter().any(|a| a == "--strict-format");
            let positional: Vec<&String> = args[2..]
                .iter()
                .filter(|a| a.as_str() != "--strict-format")
                .collect();
            if positional.len() != 1 {
                eprintln!("ERROR: --audit requires <denc> [--strict-format]");
                std::process::exit(1);
            }
            run_audit_verify(positional[0], None, strict_format, false);
        }
        "--show-token" => {
            if args.len() < 4 || args.len() > 5 {
                eprintln!("ERROR: --show-token requires N <denc> [--raw-bytes | --pretty]");
                std::process::exit(1);
            }
            let n: u64 = args[2].parse().unwrap_or_else(|_| {
                eprintln!("ERROR: Invalid token index '{}'", args[2]);
                std::process::exit(1);
            });
            let is_raw = args.iter().any(|a| a == "--raw-bytes");
            if let Err(e) = run_inspection(&args[3], n, n, is_raw) {
                eprintln!("ERROR: {}", e);
                std::process::exit(1);
            }
        }
        "--show-range" => {
            if args.len() < 4 || args.len() > 5 {
                eprintln!("ERROR: --show-range requires A:B <denc> [--raw-bytes | --pretty]");
                std::process::exit(1);
            }
            let parts: Vec<&str> = args[2].split(':').collect();
            if parts.len() != 2 {
                eprintln!("ERROR: Invalid range '{}' (expected A:B)", args[2]);
                std::process::exit(1);
            }
            let start: u64 = parts[0].parse().unwrap_or_else(|_| {
                eprintln!("ERROR: Invalid range start '{}'", parts[0]);
                std::process::exit(1);
            });
            let end: u64 = parts[1].parse().unwrap_or_else(|_| {
                eprintln!("ERROR: Invalid range end '{}'", parts[1]);
                std::process::exit(1);
            });
            if start > end {
                return;
            }
            let is_raw = args.iter().any(|a| a == "--raw-bytes");
            if let Err(e) = run_inspection(&args[3], start, end, is_raw) {
                eprintln!("ERROR: {}", e);
                std::process::exit(1);
            }
        }
        "--show-first" => {
            if args.len() < 4 || args.len() > 5 {
                eprintln!("ERROR: --show-first requires N <denc> [--raw-bytes | --pretty]");
                std::process::exit(1);
            }
            let n: u64 = args[2].parse().unwrap_or_else(|_| {
                eprintln!("ERROR: Invalid count '{}'", args[2]);
                std::process::exit(1);
            });
            // Finding #8 fix: n == 0 validates header cleanly and exits 0 without u64 underflow.
            if n == 0 {
                let res = File::open(&args[3]).and_then(|f| {
                    let mut r = BufReader::with_capacity(4096, f);
                    validate_header(&mut r)
                });
                if let Err(e) = res {
                    eprintln!("ERROR: {}", e);
                    std::process::exit(1);
                }
                return;
            }
            let is_raw = args.iter().any(|a| a == "--raw-bytes");
            if let Err(e) = run_inspection(&args[3], 0, n - 1, is_raw) {
                eprintln!("ERROR: {}", e);
                std::process::exit(1);
            }
        }
        "--show-whales" => {
            if args.len() != 4 {
                eprintln!("ERROR: --show-whales requires <threshold_bytes> <denc>");
                std::process::exit(1);
            }
            let threshold: usize = args[2].parse().unwrap_or_else(|_| {
                eprintln!("ERROR: Invalid threshold '{}'", args[2]);
                std::process::exit(1);
            });
            if let Err(e) = run_show_whales(&args[3], threshold) {
                eprintln!("ERROR: {}", e);
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("ERROR: Unknown mode '{}'", mode);
            print_usage();
            std::process::exit(1);
        }
    }
}
