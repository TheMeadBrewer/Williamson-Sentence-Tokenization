// gate1_negative_suite.rs
// Delta v17 — Gate 1 Automated Verifier Integrity & Negative Corruption Suite
//
// Zero external dependencies (Ledger A7).
// Exercises both `decode_denc_v17` and `verify_denc_v17` as black-box binaries
// via CARGO_BIN_EXE_* across every required failure mode and format boundary.
//
// Verum Super Omnia

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const DECODE_BIN: &str = env!("CARGO_BIN_EXE_decode_denc_v17");
const VERIFY_BIN: &str = env!("CARGO_BIN_EXE_verify_denc_v17");
const SENTINEL: u8 = 0xE0;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempPair {
    orig: PathBuf,
    denc: PathBuf,
}

impl TempPair {
    fn create(orig_bytes: &[u8], denc_bytes: &[u8]) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let pid = std::process::id();
        let dir = std::env::temp_dir();

        let orig = dir.join(format!("denc_v17_gate1_{}_{}_{}.orig", pid, nanos, id));
        let denc = dir.join(format!("denc_v17_gate1_{}_{}_{}.denc", pid, nanos, id));

        fs::write(&orig, orig_bytes).expect("write temp orig");
        fs::write(&denc, denc_bytes).expect("write temp denc");
        Self { orig, denc }
    }
}

impl Drop for TempPair {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.orig);
        let _ = fs::remove_file(&self.denc);
    }
}

fn push_varint(buf: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

#[inline]
fn make_tag(type_code: u8, delta: u8, nl: u8, c: u8) -> u8 {
    ((type_code & 0x07) << 5) | ((delta & 0x03) << 3) | ((nl & 0x03) << 1) | (c & 0x01)
}

fn build_denc(records: &[(u8, &[u8])], include_sentinel: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DENC");
    out.push(0x01); // version 1
    out.push(0x00); // header_len = 0
    for &(tag, payload) in records {
        out.push(tag);
        push_varint(&mut out, payload.len());
        out.extend_from_slice(payload);
    }
    if include_sentinel {
        out.push(SENTINEL);
    }
    out
}

fn run_decode_verify(pair: &TempPair, extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(DECODE_BIN);
    cmd.arg("--verify")
        .arg(&pair.orig)
        .arg(&pair.denc)
        .args(extra_args);
    cmd.output().expect("execute decode_denc_v17")
}

fn run_oracle_verify(pair: &TempPair) -> Output {
    Command::new(VERIFY_BIN)
        .arg(&pair.orig)
        .arg(&pair.denc)
        .output()
        .expect("execute verify_denc_v17")
}

#[test]
fn gate1_valid_prose_and_capped_code_gravel_pass_while_200kb_code_boulder_exits_2() {
    // 1. Valid Prose stream (2 sentences)
    let orig = b"First sentence. Second sentence.";
    let denc = build_denc(
        &[
            (make_tag(0, 0, 0, 0), b"First sentence. "),
            (make_tag(0, 1, 0, 0), b"Second sentence."),
        ],
        true,
    );
    let pair = TempPair::create(orig, &denc);

    let out_dec = run_decode_verify(&pair, &[]);
    let stdout = String::from_utf8_lossy(&out_dec.stdout);
    assert_eq!(out_dec.status.code(), Some(0), "stdout: {}", stdout);
    assert!(stdout.contains("VERIFY BYTES:  PASS"));
    assert!(stdout.contains("VERIFY FORMAT: PASS"));

    let out_ora = run_oracle_verify(&pair);
    assert_eq!(out_ora.status.code(), Some(0));

    // 2. Valid 5,000-byte Code line split into <= 2,048B C=1 -> delta=0 gravel (Ledger F3):
    //    2048 (delta=0, C=1) + 2048 (delta=0, C=1) + 904 (delta=0, LF, C=0) -> PASS exit 0!
    let mut gravel_orig = vec![b'x'; 5_000];
    let denc_gravel = build_denc(
        &[
            (make_tag(1, 0, 0, 1), &gravel_orig[0..2048]),
            (make_tag(1, 0, 0, 1), &gravel_orig[2048..4096]),
            (make_tag(1, 0, 1, 0), &gravel_orig[4096..5000]),
        ],
        true,
    );
    gravel_orig.push(b'\n');
    let gravel_pair = TempPair::create(&gravel_orig, &denc_gravel);
    assert_eq!(run_decode_verify(&gravel_pair, &[]).status.code(), Some(0));
    assert_eq!(run_oracle_verify(&gravel_pair).status.code(), Some(0));

    // 3. Uncapped 200 KB single-record Code boulder (> 2,048B) MUST fail strict format with exit 2
    //    (Ledger F3 — supersedes B10), while still streaming losslessly in 64 KB chunks under --bytes-only!
    let mut long_code_line = vec![b'x'; 200_000];
    let denc_code = build_denc(&[(make_tag(1, 0, 1, 0), &long_code_line)], true);
    long_code_line.push(b'\n');
    let code_pair = TempPair::create(&long_code_line, &denc_code);

    let out_code_dec = run_decode_verify(&code_pair, &[]);
    let code_stdout = String::from_utf8_lossy(&out_code_dec.stdout);
    assert_eq!(
        out_code_dec.status.code(),
        Some(2),
        "200 KB Code boulder must fail strict format (exit 2): {}",
        code_stdout
    );
    assert!(code_stdout.contains("VERIFY BYTES:  PASS"));
    assert!(code_stdout.contains("VERIFY FORMAT: FAIL"));

    let out_code_bytes_only = run_decode_verify(&code_pair, &["--bytes-only"]);
    assert_eq!(out_code_bytes_only.status.code(), Some(0));
    let out_code_ora = run_oracle_verify(&code_pair);
    assert_eq!(out_code_ora.status.code(), Some(0));
}

#[test]
fn gate1_flipped_payload_byte_fails_exit_1() {
    let orig = b"Hello world.";
    let mut denc = build_denc(&[(make_tag(0, 0, 0, 0), b"Hello world.")], true);
    // Flip 'w' -> 'W' inside payload
    let payload_idx = 6 + 2 + 6;
    denc[payload_idx] ^= 0x20;

    let pair = TempPair::create(orig, &denc);
    let out_dec = run_decode_verify(&pair, &[]);
    let stdout = String::from_utf8_lossy(&out_dec.stdout);
    assert_eq!(out_dec.status.code(), Some(1));
    assert!(stdout.contains("VERIFY BYTES:  FAIL"));

    let out_ora = run_oracle_verify(&pair);
    assert_eq!(out_ora.status.code(), Some(1));
}

#[test]
fn gate1_altered_newline_type_fails_exit_1() {
    // Original has LF, DENC claims CRLF (newline_type = 2)
    let orig = b"fn main() {}\n";
    let denc = build_denc(&[(make_tag(1, 0, 2, 0), b"fn main() {}")], true);
    let pair = TempPair::create(orig, &denc);

    assert_eq!(run_decode_verify(&pair, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair).status.code(), Some(1));
}

#[test]
fn gate1_missing_eof_sentinel_fails_both_verifiers() {
    // Finding #9 regression: exact matching payload bytes WITHOUT trailing 0xE0 sentinel MUST FAIL.
    let orig = b"Complete sentence without sentinel.";
    let denc_no_sentinel = build_denc(&[(make_tag(0, 0, 0, 0), orig)], false);
    let pair = TempPair::create(orig, &denc_no_sentinel);

    let out_dec = run_decode_verify(&pair, &[]);
    assert_eq!(out_dec.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_dec.stdout).contains("VERIFY BYTES:  FAIL"));

    let out_ora = run_oracle_verify(&pair);
    assert_eq!(
        out_ora.status.code(),
        Some(1),
        "verify_denc_v17 must fail when 0xE0 sentinel is missing"
    );
}

#[test]
fn gate1_extra_trailing_byte_fails_in_either_file() {
    let orig = b"Exact bytes.";
    // Case A: extra byte after 0xE0 sentinel in .denc
    let mut denc_extra = build_denc(&[(make_tag(0, 0, 0, 0), orig)], true);
    denc_extra.push(0x00);
    let pair_a = TempPair::create(orig, &denc_extra);
    assert_eq!(run_decode_verify(&pair_a, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_a).status.code(), Some(1));

    // Case B: extra byte at end of original reference file
    let denc_clean = build_denc(&[(make_tag(0, 0, 0, 0), orig)], true);
    let orig_extra = b"Exact bytes.!";
    let pair_b = TempPair::create(orig_extra, &denc_clean);
    assert_eq!(run_decode_verify(&pair_b, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_b).status.code(), Some(1));
}

#[test]
fn gate1_mid_record_and_varint_truncation_fail() {
    let orig = b"0123456789ABCDEF";
    let full = build_denc(&[(make_tag(0, 0, 0, 0), orig)], true);

    // Case A: Mid-payload truncation (cut 5 bytes before end)
    let mid_payload = &full[..full.len() - 5];
    let pair_a = TempPair::create(orig, mid_payload);
    assert_eq!(run_decode_verify(&pair_a, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_a).status.code(), Some(1));

    // Also verify --audit catches mid-payload skip truncation
    let audit_out = Command::new(DECODE_BIN)
        .arg("--audit")
        .arg(&pair_a.denc)
        .output()
        .expect("run audit");
    assert_eq!(audit_out.status.code(), Some(1));

    // Case B: Truncated varint (continuation bit 0x80 set at EOF)
    let mut trunc_varint = Vec::from(&b"DENC\x01\x00"[..]);
    trunc_varint.push(make_tag(0, 0, 0, 0));
    trunc_varint.push(0x80); // incomplete varint
    let pair_b = TempPair::create(orig, &trunc_varint);
    assert_eq!(run_decode_verify(&pair_b, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_b).status.code(), Some(1));
}

#[test]
fn gate1_reserved_tag_bits_fail_exit_1() {
    let orig = b"payload";

    // Finding #12: reserved type_code 3..=6 and non-sentinel type_code 7 (e.g. 0xE2)
    for bad_type in 3u8..=6u8 {
        let denc = build_denc(&[(make_tag(bad_type, 0, 0, 0), orig)], true);
        let pair = TempPair::create(orig, &denc);
        assert_eq!(
            run_decode_verify(&pair, &[]).status.code(),
            Some(1),
            "type_code {} must fail decode_denc_v17",
            bad_type
        );
        assert_eq!(
            run_oracle_verify(&pair).status.code(),
            Some(1),
            "type_code {} must fail verify_denc_v17",
            bad_type
        );
    }

    // Tag 0xE2 has type_code=7 but is NOT sentinel 0xE0
    let denc_e2 = build_denc(&[(0xE2, orig)], true);
    let pair_e2 = TempPair::create(orig, &denc_e2);
    assert_eq!(run_decode_verify(&pair_e2, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_e2).status.code(), Some(1));

    // Reserved newline_type == 3 (0b11)
    let denc_nl3 = build_denc(&[(make_tag(1, 0, 3, 0), orig)], true);
    let pair_nl3 = TempPair::create(orig, &denc_nl3);
    assert_eq!(run_decode_verify(&pair_nl3, &[]).status.code(), Some(1));
    assert_eq!(run_oracle_verify(&pair_nl3).status.code(), Some(1));
}

#[test]
fn gate1_two_verdict_format_violations_exit_2_while_bytes_pass() {
    // Case A: Second record has illegal delta=0 after C=0 (Finding #15 / Ledger B9),
    // yet decoded bytes match 100%.
    let orig = b"Alpha. Beta.";
    let denc_bad_delta = build_denc(
        &[
            (make_tag(0, 0, 0, 0), b"Alpha. "),
            (make_tag(0, 0, 0, 0), b"Beta."), // illegal delta=0 after C=0
        ],
        true,
    );
    let pair_a = TempPair::create(orig, &denc_bad_delta);

    let out = run_decode_verify(&pair_a, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(2),
        "Expected exit 2 on format failure with lossless bytes; stdout:\n{}",
        stdout
    );
    assert!(stdout.contains("VERIFY BYTES:  PASS"));
    assert!(stdout.contains("VERIFY FORMAT: FAIL"));

    // With --bytes-only, exit code is 0 while still printing the format diagnostic
    let out_bytes_only = run_decode_verify(&pair_a, &["--bytes-only"]);
    assert_eq!(out_bytes_only.status.code(), Some(0));

    // Case B: Prose ForcedSplit (C=1) exceeding 2048 bytes (2049 + 10 = 2059 lossless bytes)
    let orig_long = vec![b'a'; 2059];
    let denc_bad_c1 = build_denc(
        &[
            (make_tag(0, 0, 0, 1), &orig_long[..2049]), // illegal C=1 > 2048
            (make_tag(0, 0, 0, 0), &orig_long[2049..]),
        ],
        true,
    );
    let pair_b = TempPair::create(&orig_long, &denc_bad_c1);
    assert_eq!(run_decode_verify(&pair_b, &[]).status.code(), Some(2));

    // Case C: Prose natural record (C=0) with 2049-byte body + ". " (body > 2048)
    let mut bad_body = vec![b'b'; 2049];
    bad_body.push(b'.');
    bad_body.push(b' ');
    let denc_bad_body = build_denc(&[(make_tag(0, 0, 0, 0), &bad_body)], true);
    let pair_c = TempPair::create(&bad_body, &denc_bad_body);
    assert_eq!(run_decode_verify(&pair_c, &[]).status.code(), Some(2));
}

#[test]
fn gate1_prose_max_legal_2048_body_plus_closing_quote_plus_512_ws_passes_exit_0() {
    // Claude #1 regression: 2048-byte body ending in '.' + UTF-8 right double quote ” (3 bytes)
    // + ASCII ')' (1 byte) + 512 trailing spaces = 2564 bytes total -> MUST PASS BOTH VERDICTS!
    let mut rec1 = vec![b'A'; 2047];
    rec1.push(b'.'); // byte 2048 (index 2047) -> body length == 2048
    rec1.extend_from_slice("\u{201D})".as_bytes()); // 4 bytes of closing delimiters (<= 32)
    rec1.extend(std::iter::repeat(b' ').take(512)); // 512 bytes of locked whitespace (<= 512)
    assert_eq!(rec1.len(), 2564);

    let rec2 = b"Next sentence.";
    let mut orig = rec1.clone();
    orig.extend_from_slice(rec2);

    let denc = build_denc(
        &[
            (make_tag(0, 0, 0, 0), &rec1),
            (make_tag(0, 1, 0, 0), rec2),
        ],
        true,
    );
    let pair = TempPair::create(&orig, &denc);

    let out = run_decode_verify(&pair, &[]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(0),
        "Legal 2564-byte Prose record must pass strict format:\n{}",
        stdout
    );
    assert!(stdout.contains("VERIFY BYTES:  PASS"));
    assert!(stdout.contains("VERIFY FORMAT: PASS"));
}

#[test]
fn gate1_show_first_zero_exits_cleanly() {
    // Finding #8 regression: --show-first 0 must not panic on u64 underflow
    let orig = b"Hello.";
    let denc = build_denc(&[(make_tag(0, 0, 0, 0), orig)], true);
    let pair = TempPair::create(orig, &denc);

    let out = Command::new(DECODE_BIN)
        .arg("--show-first")
        .arg("0")
        .arg(&pair.denc)
        .output()
        .expect("run --show-first 0");
    assert_eq!(out.status.code(), Some(0));
}
