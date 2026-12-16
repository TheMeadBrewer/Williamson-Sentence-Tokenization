// srp.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Section: Semantic Restoration Protocol (SRP) & Provenance Sidecar
//
// Closes Decision 3, Findings #5, #11, #13, #17, Claude 171a #3, and preserves Ledger C1–C4:
//   - Pre-SRP source-code bypass via `intake::is_code_extension` (Finding #11).
//   - CLI controls: `--no-srp`, `--keep-srp`, `--srp-text`, `--provenance`.
//   - Single-pass streamed `sha2::Sha256` digest of encoded target bytes (C1, C2).
//   - Automatic `<output>.meta.json` provenance sidecar whenever SRP modifies bytes
//     (or unconditionally when `--provenance` is requested), recording `chunk_size_bytes`
//     and `seam_lookahead_bytes` alongside SHA-256 and mode decision.
//   - Preserves 1 MB heap buffer (C1), AVX-2 `memchr` carry-over loop (C3),
//     and `first_bytes_buffer.len() < 128` length check (C4).
//
// Verum Super Omnia

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::time::Instant;

use memchr::memchr;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::intake::{get_file_intake, is_code_extension, FileIntake};
use crate::mode_detector::{ModeDecision, PriorPolicy};

pub const DEFAULT_SIDECAR_CHUNK_SIZE: usize = 2 * 1024 * 1024;
pub const DEFAULT_SIDECAR_SEAM_LOOKAHEAD: usize = 4096;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum SrpMode {
    None,
    Lite,
    Text,
}

impl SrpMode {
    pub fn as_str(self) -> &'static str {
        match self {
            SrpMode::None => "none",
            SrpMode::Lite => "lite",
            SrpMode::Text => "text",
        }
    }
}

/// V17 SRP execution flags wired from CLI or programmatic callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SrpOptions {
    pub no_srp: bool,
    pub keep_srp: bool,
    pub srp_text: bool,
    pub provenance: bool,
}

impl Default for SrpOptions {
    fn default() -> Self {
        Self {
            no_srp: false,
            keep_srp: false,
            srp_text: false,
            provenance: false,
        }
    }
}

pub struct SrpStats {
    pub mode: SrpMode,
    pub bypassed_as_code: bool,
    pub slash_n_density: f64,
    pub first_128_bytes: String,
    pub escape_sequences_replaced: u64,
    pub skipped_lines: u64,
    pub original_path: String,
    pub original_bytes: u64,
    pub encoded_target_bytes: u64,
    pub encoded_target_sha256: Option<String>,
    pub temp_path: Option<String>,
}

impl SrpStats {
    /// Returns the downstream `PriorPolicy` required by `mode_detector` (Finding #13).
    /// Only active `SrpMode::Text` extraction forces a content sample scan; `None` and
    /// `Lite` consult the original file's `FileIntake.extension`.
    pub fn prior_policy<'a>(&self, intake: &'a FileIntake) -> PriorPolicy<'a> {
        if self.mode == SrpMode::Text {
            PriorPolicy::ForceSampleScan
        } else {
            PriorPolicy::UseOriginalExtension(intake.extension.as_deref())
        }
    }

    /// Returns true iff `<output>.meta.json` must be written under Decision 3 / Rev 2 #6.
    pub fn should_write_sidecar(&self, opts: SrpOptions) -> bool {
        self.mode != SrpMode::None || opts.provenance
    }
}

// ============================================================================
// Streamed SHA-256 Helpers (Constant Memory — Ledger C1, C2)
// ============================================================================

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    bytes_written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_written: 0,
        }
    }

    fn finish(mut self) -> io::Result<(u64, String)> {
        self.inner.flush()?;
        let digest = self.hasher.finalize();
        Ok((self.bytes_written, hex_lower(&digest)))
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Computes SHA-256 of an arbitrary-sized file in constant 1 MB heap memory (Ledger C1, C2).
pub fn sha256_file_streaming(path: &str) -> io::Result<(u64, String)> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; 1024 * 1024]; // Heap allocation — never 1 MB on Windows stack (C1)
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }

    Ok((total, hex_lower(&hasher.finalize())))
}

// ============================================================================
// Detection
// ============================================================================

pub fn detect_srp(input_path: &str) -> io::Result<(SrpMode, f64)> {
    let file = File::open(input_path)?;
    let mut reader = BufReader::new(file);
    let mut buffer = vec![0u8; 1024 * 1024]; // Ledger C1: Heap allocation — 1MB on stack kills Windows

    let bytes_read = reader.read(&mut buffer)?;
    if bytes_read == 0 {
        return Ok((SrpMode::None, 0.0));
    }
    let sample = &buffer[..bytes_read];

    // Check 1: literal \n sequence density (0x5C 0x6E)
    let mut slash_n_count = 0usize;
    let mut total_slashes = 0usize;

    for i in 0..sample.len().saturating_sub(1) {
        if sample[i] == b'\\' {
            total_slashes += 1;
            if sample[i + 1] == b'n' {
                slash_n_count += 1;
            }
        }
    }
    let slash_n_density = (slash_n_count as f64 / bytes_read as f64) * 100.0;

    // Check 2: JSONL envelope in first 4KB
    let prefix_len = bytes_read.min(4096);
    let prefix = String::from_utf8_lossy(&sample[..prefix_len]);
    let has_json_envelope = prefix.contains("{\"text\":") || prefix.contains("\"text\":");

    if slash_n_density > 0.5 || (has_json_envelope && total_slashes > (bytes_read / 1000)) {
        Ok((SrpMode::Lite, slash_n_density))
    } else {
        Ok((SrpMode::None, slash_n_density))
    }
}

// ============================================================================
// V17 Execution & Provenance Sidecar
// ============================================================================

/// V17 primary SRP entry point.
/// - Checks `--no-srp` and Pre-SRP code-extension bypass (`intake::is_code_extension`) BEFORE `detect_srp`.
/// - Streams restored output to `<output_path>.srp.tmp` while computing SHA-256 in flight.
/// - Computes SHA-256 of raw input only when `mode == SrpMode::None` AND `opts.provenance == true`.
pub fn apply_srp_v17(
    intake: &FileIntake,
    output_path: &str,
    opts: SrpOptions,
) -> io::Result<SrpStats> {
    let input_path = &intake.original_path;

    // 1. Explicit `--no-srp` override
    if opts.no_srp {
        let (target_bytes, sha) = if opts.provenance {
            let (b, h) = sha256_file_streaming(input_path)?;
            (b, Some(h))
        } else {
            (intake.file_size, None)
        };
        return Ok(SrpStats {
            mode: SrpMode::None,
            bypassed_as_code: false,
            slash_n_density: 0.0,
            first_128_bytes: String::new(),
            escape_sequences_replaced: 0,
            skipped_lines: 0,
            original_path: input_path.clone(),
            original_bytes: intake.file_size,
            encoded_target_bytes: target_bytes,
            encoded_target_sha256: sha,
            temp_path: None,
        });
    }

    // 2. Pre-SRP Code Extension Bypass (Decision 3 / Closes Finding #11)
    // Source code extensions bypass SRP unconditionally (even if dense `\n` literals exist).
    if is_code_extension(intake.extension.as_deref()) {
        let (target_bytes, sha) = if opts.provenance {
            let (b, h) = sha256_file_streaming(input_path)?;
            (b, Some(h))
        } else {
            (intake.file_size, None)
        };
        return Ok(SrpStats {
            mode: SrpMode::None,
            bypassed_as_code: true,
            slash_n_density: 0.0,
            first_128_bytes: String::new(),
            escape_sequences_replaced: 0,
            skipped_lines: 0,
            original_path: input_path.clone(),
            original_bytes: intake.file_size,
            encoded_target_bytes: target_bytes,
            encoded_target_sha256: sha,
            temp_path: None,
        });
    }

    // 3. Determine SRP mode (`--srp-text` explicit vs auto-detected `SRP-lite`)
    let (auto_mode, slash_n_density) = detect_srp(input_path)?;
    let mode = if opts.srp_text {
        if intake.file_size == 0 {
            SrpMode::None
        } else {
            SrpMode::Text
        }
    } else {
        auto_mode
    };

    let mut stats = SrpStats {
        mode,
        bypassed_as_code: false,
        slash_n_density,
        first_128_bytes: String::new(),
        escape_sequences_replaced: 0,
        skipped_lines: 0,
        original_path: input_path.clone(),
        original_bytes: intake.file_size,
        encoded_target_bytes: intake.file_size,
        encoded_target_sha256: None,
        temp_path: None,
    };

    if mode == SrpMode::None {
        if opts.provenance {
            let (b, h) = sha256_file_streaming(input_path)?;
            stats.encoded_target_bytes = b;
            stats.encoded_target_sha256 = Some(h);
        }
        return Ok(stats);
    }

    let temp_path = format!("{}.srp.tmp", output_path);
    run_srp_transform(input_path, intake.file_size, &temp_path, opts.provenance, &mut stats)?;
    Ok(stats)
}

/// Backward-compatible V16 signature preserved for floor callers.
pub fn apply_srp(input_path: &str, requested_mode: SrpMode) -> io::Result<SrpStats> {
    let intake = get_file_intake(input_path)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

    if requested_mode != SrpMode::Text && is_code_extension(intake.extension.as_deref()) {
        return Ok(SrpStats {
            mode: SrpMode::None,
            bypassed_as_code: true,
            slash_n_density: 0.0,
            first_128_bytes: String::new(),
            escape_sequences_replaced: 0,
            skipped_lines: 0,
            original_path: input_path.to_string(),
            original_bytes: intake.file_size,
            encoded_target_bytes: intake.file_size,
            encoded_target_sha256: None,
            temp_path: None,
        });
    }

    let (auto_mode, slash_n_density) = detect_srp(input_path)?;
    let mode = if requested_mode == SrpMode::Text {
        if intake.file_size == 0 {
            SrpMode::None
        } else {
            SrpMode::Text
        }
    } else if requested_mode == SrpMode::Lite || auto_mode == SrpMode::Lite {
        SrpMode::Lite
    } else {
        SrpMode::None
    };

    let mut stats = SrpStats {
        mode,
        bypassed_as_code: false,
        slash_n_density,
        first_128_bytes: String::new(),
        escape_sequences_replaced: 0,
        skipped_lines: 0,
        original_path: input_path.to_string(),
        original_bytes: intake.file_size,
        encoded_target_bytes: intake.file_size,
        encoded_target_sha256: None,
        temp_path: None,
    };

    if mode == SrpMode::None {
        return Ok(stats);
    }

    let temp_path = format!("{}.srp.tmp", input_path);
    run_srp_transform(input_path, intake.file_size, &temp_path, false, &mut stats)?;
    Ok(stats)
}

fn run_srp_transform(
    input_path: &str,
    file_size: u64,
    temp_path: &str,
    provenance_on_fallback: bool,
    stats: &mut SrpStats,
) -> io::Result<()> {
    let mode = stats.mode;
    let in_file = File::open(input_path)?;
    let out_file = File::create(temp_path)?;

    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, in_file);
    let mut writer = HashingWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, out_file));

    let mut first_bytes_buffer = Vec::new();
    let srp_start = Instant::now();
    let mode_label = if mode == SrpMode::Text {
        "SRP-text"
    } else {
        "SRP-lite"
    };
    eprintln!(
        "[SRP] {} triggered — restoring {} bytes...",
        mode_label, file_size
    );
    let mut bytes_processed: u64 = 0;
    let mut last_progress = Instant::now();

    if mode == SrpMode::Text {
        let mut lines_written: u64 = 0;
        let mut line = String::new();

        while {
            let n = reader.read_line(&mut line)?;
            bytes_processed += n as u64;
            n > 0
        } {
            if line.trim().is_empty() {
                line.clear();
                continue;
            }

            match serde_json::from_str::<Value>(&line) {
                Ok(json_val) => {
                    match json_val
                        .get("text")
                        .or(json_val.get("content"))
                        .or(json_val.get("text_content"))
                        .and_then(|v| v.as_str())
                    {
                        Some(text_val) => {
                            writer.write_all(text_val.as_bytes())?;
                            writer.write_all(b"\n")?;
                            lines_written += 1;

                            let slashes = line.bytes().filter(|&b| b == b'\\').count();
                            stats.escape_sequences_replaced += slashes as u64;

                            // Ledger C4: Length check, never is_empty()
                            if first_bytes_buffer.len() < 128 {
                                let remaining = 128 - first_bytes_buffer.len();
                                let take = remaining.min(text_val.len());
                                first_bytes_buffer.extend_from_slice(&text_val.as_bytes()[..take]);
                            }
                        }
                        None => {
                            eprintln!(
                                "[SRP-text] Missing text key on line {} — preserving raw",
                                lines_written + stats.skipped_lines + 1
                            );
                            writer.write_all(line.as_bytes())?;
                            stats.skipped_lines += 1;
                        }
                    }
                }
                Err(_) => {
                    eprintln!(
                        "[SRP-text] Malformed JSON on line {} — preserving raw",
                        lines_written + stats.skipped_lines + 1
                    );
                    writer.write_all(line.as_bytes())?;
                    stats.skipped_lines += 1;
                }
            }

            line.clear();
        }

        // Whole-file fallback if zero lines parsed cleanly
        if lines_written == 0 && stats.skipped_lines > 0 {
            let _ = writer.finish();
            let _ = std::fs::remove_file(temp_path);
            eprintln!(
                "[SRP-text] JSON parse failed — fallback to raw encoding \
                 (file may contain malformed JSONL)"
            );
            stats.mode = SrpMode::None;
            stats.escape_sequences_replaced = 0;
            stats.temp_path = None;
            stats.encoded_target_bytes = file_size;
            if provenance_on_fallback {
                let (b, h) = sha256_file_streaming(input_path)?;
                stats.encoded_target_bytes = b;
                stats.encoded_target_sha256 = Some(h);
            } else {
                stats.encoded_target_sha256 = None;
            }
            return Ok(());
        }
    } else {
        // SRP-Lite: High-Speed AVX-2 memchr Carry-Over Streaming (Ledger C1, C3, C4)
        let mut read_buf = vec![0u8; 1024 * 1024]; // 1 MB heap chunk (C1)
        let mut write_buf = Vec::with_capacity(1024 * 1024 + 4096);
        let mut leftover = 0usize;

        loop {
            let bytes_read = reader.read(&mut read_buf[leftover..])?;
            if bytes_read == 0 {
                if leftover > 0 {
                    writer.write_all(&read_buf[..leftover])?;
                    if first_bytes_buffer.len() < 128 {
                        let rem = 128 - first_bytes_buffer.len();
                        let take = rem.min(leftover);
                        first_bytes_buffer.extend_from_slice(&read_buf[..take]);
                    }
                }
                break;
            }

            let valid_len = leftover + bytes_read;
            let mut i = 0;

            while i < valid_len {
                if let Some(slash_offset) = memchr(b'\\', &read_buf[i..valid_len]) {
                    if slash_offset > 0 {
                        write_buf.extend_from_slice(&read_buf[i..i + slash_offset]);
                    }

                    i += slash_offset;

                    // Carry over incomplete escapes across 1 MB chunk boundaries (Ledger C3)
                    if i + 1 >= valid_len {
                        break;
                    }
                    if read_buf[i + 1] == b'u' && i + 6 > valid_len {
                        break;
                    }

                    let next_b = read_buf[i + 1];
                    match next_b {
                        b'n' => {
                            write_buf.push(b'\n');
                            stats.escape_sequences_replaced += 1;
                            i += 2;
                        }
                        b'r' => {
                            write_buf.push(b'\r');
                            stats.escape_sequences_replaced += 1;
                            i += 2;
                        }
                        b't' => {
                            write_buf.push(b'\t');
                            stats.escape_sequences_replaced += 1;
                            i += 2;
                        }
                        b'\\' => {
                            write_buf.push(b'\\');
                            stats.escape_sequences_replaced += 1;
                            i += 2;
                        }
                        b'"' => {
                            write_buf.push(b'"');
                            stats.escape_sequences_replaced += 1;
                            i += 2;
                        }
                        b'u' => {
                            let hex = &read_buf[i + 2..i + 6];
                            if let Ok(hex_str) = std::str::from_utf8(hex) {
                                if let Ok(code_point) = u32::from_str_radix(hex_str, 16) {
                                    if let Some(c) = char::from_u32(code_point) {
                                        let mut utf8_bytes = [0u8; 4];
                                        let encoded = c.encode_utf8(&mut utf8_bytes);
                                        write_buf.extend_from_slice(encoded.as_bytes());
                                        stats.escape_sequences_replaced += 1;
                                        i += 6;
                                        continue;
                                    }
                                }
                            }
                            write_buf.extend_from_slice(b"\\u");
                            write_buf.extend_from_slice(hex);
                            i += 6;
                        }
                        _ => {
                            write_buf.push(b'\\');
                            write_buf.push(next_b);
                            i += 2;
                        }
                    }
                } else {
                    write_buf.extend_from_slice(&read_buf[i..valid_len]);
                    i = valid_len;
                    break;
                }
            }

            bytes_processed += bytes_read as u64;
            writer.write_all(&write_buf)?;

            // Ledger C4: Length check, not is_empty()
            if first_bytes_buffer.len() < 128 {
                let rem = 128 - first_bytes_buffer.len();
                let take = rem.min(write_buf.len());
                first_bytes_buffer.extend_from_slice(&write_buf[..take]);
            }
            write_buf.clear();

            leftover = valid_len - i;
            if leftover > 0 {
                read_buf.copy_within(i..valid_len, 0);
            }

            if last_progress.elapsed().as_secs() >= 2 {
                let pct = if file_size > 0 {
                    bytes_processed * 100 / file_size
                } else {
                    0
                };
                let elapsed = srp_start.elapsed().as_secs_f64();
                let mb_done = bytes_processed as f64 / 1_048_576.0;
                let mb_total = file_size as f64 / 1_048_576.0;
                let speed = if elapsed > 0.0 { mb_done / elapsed } else { 0.0 };
                eprintln!(
                    "[SRP-lite] {:.0}/{:.0} MB ({pct}%) | {:.1} MB/s | {:.1}s elapsed",
                    mb_done, mb_total, speed, elapsed
                );
                last_progress = Instant::now();
            }
        }
    }

    let (written_bytes, digest_hex) = writer.finish()?;
    eprintln!(
        "[SRP] Complete — {:.0} MB processed in {:.1}s",
        bytes_processed as f64 / 1_048_576.0,
        srp_start.elapsed().as_secs_f64()
    );

    let capture = String::from_utf8_lossy(&first_bytes_buffer);
    stats.first_128_bytes = capture.chars().take(128).collect::<String>();
    stats.encoded_target_bytes = written_bytes;
    stats.encoded_target_sha256 = Some(digest_hex);
    stats.temp_path = Some(temp_path.to_string());
    Ok(())
}

/// Writes `<output_path>.meta.json` using default `CHUNK_SIZE` (2 MB) and `SEAM_LOOKAHEAD` (4,096 B).
/// Preserves exact 5-argument signature for Gate 7 callers while emitting full chunk geometry.
pub fn write_provenance_sidecar(
    output_path: &str,
    intake: &FileIntake,
    srp_stats: &SrpStats,
    mode_decision: ModeDecision,
    opts: SrpOptions,
) -> io::Result<Option<String>> {
    write_provenance_sidecar_with_config(
        output_path,
        intake,
        srp_stats,
        mode_decision,
        opts,
        DEFAULT_SIDECAR_CHUNK_SIZE,
        DEFAULT_SIDECAR_SEAM_LOOKAHEAD,
    )
}

/// Writes `<output_path>.meta.json` according to `SEMANTIC_RESTORATION_PROTOCOL_V17.md` Section 5,
/// recording active `chunk_size_bytes` and `seam_lookahead_bytes` (Claude 171a #3).
/// Returns `Ok(Some(meta_path))` if written, or `Ok(None)` if omitted under default passthrough rules.
pub fn write_provenance_sidecar_with_config(
    output_path: &str,
    intake: &FileIntake,
    srp_stats: &SrpStats,
    mode_decision: ModeDecision,
    opts: SrpOptions,
    chunk_size_bytes: usize,
    seam_lookahead_bytes: usize,
) -> io::Result<Option<String>> {
    if !srp_stats.should_write_sidecar(opts) {
        return Ok(None);
    }

    let sha256_hex = match srp_stats.encoded_target_sha256 {
        Some(ref h) => h.clone(),
        None => {
            let target = srp_stats
                .temp_path
                .as_deref()
                .unwrap_or(&intake.original_path);
            sha256_file_streaming(target)?.1
        }
    };

    let sidecar_json = json!({
        "original_path": intake.original_path,
        "original_extension": intake.extension,
        "original_bytes": intake.file_size,
        "encoded_target_bytes": srp_stats.encoded_target_bytes,
        "encoded_target_sha256": sha256_hex,
        "srp_mode": srp_stats.mode.as_str(),
        "escape_sequences_replaced": srp_stats.escape_sequences_replaced,
        "skipped_lines": srp_stats.skipped_lines,
        "chosen_mode": mode_decision.mode.as_lowercase_str(),
        "mode_reason": mode_decision.reason.as_str(),
        "chunk_size_bytes": chunk_size_bytes,
        "seam_lookahead_bytes": seam_lookahead_bytes,
    });

    let meta_path = format!("{}.meta.json", output_path);
    let pretty = serde_json::to_string_pretty(&sidecar_json)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    std::fs::write(&meta_path, format!("{}\n", pretty))?;
    Ok(Some(meta_path))
}

/// Cleans up `<output>.srp.tmp` unless `--keep-srp` was specified.
pub fn cleanup_srp_temp(srp_stats: &SrpStats, opts: SrpOptions) {
    if !opts.keep_srp {
        if let Some(ref tmp) = srp_stats.temp_path {
            let _ = std::fs::remove_file(tmp);
        }
    }
}

// ============================================================================
// Logging
// ============================================================================

pub fn print_srp_report(stats: &SrpStats) {
    eprintln!("\n=== Semantic Restoration Protocol (SRP) ===");
    eprintln!("File: {}", stats.original_path);

    match stats.mode {
        SrpMode::None => {
            if stats.bypassed_as_code {
                eprintln!("Status: BYPASSED (Source code extension prior)");
            } else {
                eprintln!("Status: PASSTHROUGH (No SRP triggered)");
                eprintln!("Raw \\n Density: {:.3}%", stats.slash_n_density);
            }
        }
        SrpMode::Lite => {
            eprintln!("Status: ACTIVATED (SRP-lite)");
            eprintln!(
                "Raw \\n Density: {:.3}% (> 0.5% threshold or high escape density)",
                stats.slash_n_density
            );
            eprintln!("Escapes Replaced: {}", stats.escape_sequences_replaced);
            eprintln!(
                "Sample Output: \"{}...\"",
                stats.first_128_bytes.replace('\n', "\\n")
            );
        }
        SrpMode::Text => {
            eprintln!("Status: ACTIVATED (SRP-text / Clean Path)");
            eprintln!("Raw \\n Density: {:.3}%", stats.slash_n_density);
            eprintln!("Escapes Replaced: {}", stats.escape_sequences_replaced);
            if stats.skipped_lines > 0 {
                eprintln!(
                    "Lines with parse issues (preserved raw): {}",
                    stats.skipped_lines
                );
            }
            eprintln!(
                "Sample Output: \"{}...\"",
                stats.first_128_bytes.replace('\n', "\\n")
            );
        }
    }
    eprintln!("===========================================\n");
}
