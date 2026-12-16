// gate3_to_6_wst_pipeline.rs
// Delta v17 — Step 2.3 Comprehensive Verification & Ledger Regression Suite (Gates 3, 4, 5, 6)
//
// Covers:
//   - Gate 3: `encode(workers = 1) == encode(workers = 8)` exact bit-for-bit `.denc` identity
//     at parameterized ~4 KB sub-chunk seams (`chunk_size = 4096`, `seam_lookahead = 512`) AND
//     at 2 MB production defaults across SoftWrapped Prose (including S004 Trap A >512B WS seam
//     and Trap B 2040B+60B WS natural ceiling seam), HardWrapped 70-col Prose, forced C=1 whale
//     droughts, Code (uncapped >20 KB lines + CRLF + multi-lone-`\r`), and Entropic, plus
//     `<output>.meta.json` `"chunk_size_bytes"` / `"seam_lookahead_bytes"` verification (Claude 171a #3).
//   - Gate 4: Complete Decision 1 + Ledger F2 + Claude 172 Paragraph-Break Precedence (`16A` closing
//     delimiters <=32B + `16B` opening delimiters + order-independent 3-byte UTF-8 curly-quote lookbehind
//     + all 20 locked `B7` abbreviations + `End.\nNext` (`ParagraphBreak` under SoftWrapped, `PunctUpper`
//     under HardWrapped flush wrap, `ParagraphBreak` on HardWrapped blank/indented paragraph),
//     `Hello!World`, `U.K. Parliament` / `in the U.K. The`, and `torch.Tensor` / `U.S.A.` wholeness).
//   - Gate 5: Named `V16_DO_NOT_UNLEARN_LEDGER.md` (`A1–C8`) regression floor + multi-lone-`\r`
//     Code lines (Finding #18) + 4-byte UTF-8 emoji / 3-byte CJK 2,048B Prose hard cuts (Finding #2)
//     + direct `AVX-2 == scalar` Prose scanner bit-for-bit parity (Finding #19).
//   - Gate 6: Multi-part `ForcedSplit` chain tag integrity (`[delta=origin, C=1] -> [delta=0, C=1] -> [delta=0, C=0]`).
//   - Claude 171a #5: Shared `compute_prose_wrap_prior_counts` vs `calibrate_wrap_prior` binary parity.
//
// Verum Super Omnia

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use delta_v17::denc_pipeline::{encode_pipeline_with_config, PipelineConfig};
use delta_v17::helpers::{
    extract_newline_sequence, find_safe_utf8_cut_backward, is_bos_constellation, is_word_boundary,
    preceding_word_matches_abbrev,
};
use delta_v17::mode_detector::DencMode;
use delta_v17::record_writer::RecordWriter;
use delta_v17::scanner::{
    compute_prose_wrap_prior_counts, scan_next_unit_in_chunk, scan_next_unit_prose_with_avx2,
    BoundaryType, ProseWrapPrior, MAX_CLOSING_DELIM_BYTES, MAX_CODE_BYTES, MAX_ENTROPIC_BYTES,
    MAX_PROSE_BYTES, MAX_PROSE_NATURAL_CEILING, MAX_TRAILING_WS_BYTES, SOFT_CUT_TARGET,
};
use delta_v17::srp::SrpOptions;
use serde_json::Value;

static TEST_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    dir: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "delta_v17_g36_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let p = self.dir.join(name);
        fs::write(&p, data).expect("write temp file");
        p
    }

    fn path_str(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

// ============================================================================
// Clean-Room Wire & Strict-Format Parser (Mirrors `decode_denc_v17 --verify`)
// + Automatic External `decode_denc_v17` Invocation When Built in Workspace
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedRecord {
    type_code: u8,
    delta: u8,
    newline_type: u8,
    c_flag: u8,
    payload: Vec<u8>,
}

fn is_ws_locked_local(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

fn parse_and_strictly_verify_denc(orig: &[u8], denc: &[u8], orig_path: &Path, denc_path: &Path) -> Vec<ParsedRecord> {
    assert!(denc.len() >= 7, "DENC stream shorter than 7-byte minimum");
    assert_eq!(&denc[0..4], b"DENC", "bad DENC magic");
    assert_eq!(denc[4], 0x01, "bad DENC version");
    assert_eq!(denc[5], 0x00, "expected header_len varint 0x00");
    assert_eq!(*denc.last().unwrap(), 0xE0, "missing final 0xE0 sentinel (Ledger A6)");

    let mut pos = 6usize;
    let mut records = Vec::new();
    let mut reconstructed = Vec::with_capacity(orig.len());
    let mut expected_type_code: Option<u8> = None;
    let mut prev_c_flag: u8 = 0;
    let mut seen_sentinel = false;

    while pos < denc.len() {
        let tag = denc[pos];
        pos += 1;
        if tag == 0xE0 {
            assert_eq!(pos, denc.len(), "trailing bytes after 0xE0 sentinel");
            seen_sentinel = true;
            break;
        }

        let type_code = (tag >> 5) & 0x07;
        let delta = (tag >> 3) & 0x03;
        let newline_type = (tag >> 1) & 0x03;
        let c_flag = tag & 0x01;

        assert!(type_code <= 2, "reserved type_code {}", type_code);
        assert!(newline_type <= 2, "reserved newline_type 3");
        assert!(delta <= 2, "reserved delta 3");

        // Single file-wide mode (Ledger B11)
        if let Some(ft) = expected_type_code {
            assert_eq!(type_code, ft, "per-record mode switching forbidden (B11)");
        } else {
            expected_type_code = Some(type_code);
        }

        // Delta lattice legality (Ledger B9, Finding #15)
        let rec_idx = records.len();
        if rec_idx == 0 {
            assert_eq!(delta, 0, "record 0 at BOF must have delta == 0");
        } else if prev_c_flag == 1 {
            assert_eq!(
                delta, 0,
                "record {} following C=1 must have delta == 0, got {}",
                rec_idx, delta
            );
        } else {
            assert!(
                delta == 1 || delta == 2,
                "record {} following C=0 must have delta in {{1,2}}, got {}",
                rec_idx,
                delta
            );
        }

        if c_flag == 1 {
            assert_eq!(newline_type, 0, "C=1 record must have newline_type == 0");
        }
        if type_code == 0 {
            assert_eq!(newline_type, 0, "Prose record must have newline_type == 0");
        }

        // Decode base-128 varint length
        let mut len: usize = 0;
        let mut shift = 0u32;
        loop {
            assert!(pos < denc.len(), "truncated varint");
            let b = denc[pos];
            pos += 1;
            len |= ((b & 0x7F) as usize) << shift;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
            assert!(shift <= 63, "varint overflow");
        }

        assert!(pos + len <= denc.len(), "truncated payload at record {}", rec_idx);
        let payload = &denc[pos..pos + len];
        pos += len;

        // Mode length cap checks (Claude #1 decomposed Prose check)
        match type_code {
            0 => {
                if c_flag == 1 {
                    assert!(
                        len <= MAX_PROSE_BYTES,
                        "Prose C=1 len {} > 2048 at record {}",
                        len,
                        rec_idx
                    );
                } else {
                    assert!(
                        len <= MAX_PROSE_NATURAL_CEILING,
                        "Prose C=0 len {} > 2592 at record {}",
                        len,
                        rec_idx
                    );
                    if len > MAX_PROSE_BYTES {
                        let mut ws_start = len;
                        while ws_start > 0 && is_ws_locked_local(payload[ws_start - 1]) {
                            ws_start -= 1;
                        }
                        let raw_ws_len = len - ws_start;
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
                        assert!(close_delim_len <= MAX_CLOSING_DELIM_BYTES);
                        let ended_on_punct_or_delim = close_delim_len > 0
                            || (body_end > 0
                                && matches!(payload[body_end - 1], b'.' | b'!' | b'?'));
                        if ended_on_punct_or_delim {
                            assert!(raw_ws_len <= MAX_TRAILING_WS_BYTES);
                            assert!(body_end <= MAX_PROSE_BYTES);
                        } else {
                            let eff_body = len - raw_ws_len.min(MAX_TRAILING_WS_BYTES);
                            assert!(eff_body <= MAX_PROSE_BYTES);
                        }
                    }
                }
            }
            1 => {
                // Code: capped at MAX_CODE_BYTES = 2,048 (Ledger F3 — supersedes B10)
                assert!(
                    len <= MAX_CODE_BYTES,
                    "Code len {} > 2048 at record {}",
                    len,
                    rec_idx
                );
            }
            2 => {
                assert!(
                    len <= MAX_ENTROPIC_BYTES,
                    "Entropic len {} > 2048 at record {}",
                    len,
                    rec_idx
                );
            }
            _ => unreachable!(),
        }

        reconstructed.extend_from_slice(payload);
        if newline_type == 1 {
            reconstructed.push(b'\n');
        } else if newline_type == 2 {
            reconstructed.extend_from_slice(b"\r\n");
        }

        prev_c_flag = c_flag;
        records.push(ParsedRecord {
            type_code,
            delta,
            newline_type,
            c_flag,
            payload: payload.to_vec(),
        });
    }

    assert!(seen_sentinel, "0xE0 sentinel never encountered");
    assert_eq!(
        reconstructed.as_slice(),
        orig,
        "reconstructed bytes did not match original input 100% losslessly"
    );

    // Also run external `decode_denc_v17 --verify` black-box binary whenever built in workspace target/debug
    if let Some(verifier_exe) = find_external_verifier_bin() {
        let out = Command::new(&verifier_exe)
            .arg("--verify")
            .arg(orig_path)
            .arg(denc_path)
            .output()
            .expect("invoke decode_denc_v17 --verify");
        assert_eq!(
            out.status.code(),
            Some(0),
            "decode_denc_v17 --verify failed (code {:?}):\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    records
}

fn find_external_verifier_bin() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) {
        "decode_denc_v17.exe"
    } else {
        "decode_denc_v17"
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_debug = manifest_dir
        .parent()
        .map(|p| p.join("target").join("debug").join(exe_name));
    if let Some(p) = workspace_debug {
        if p.exists() {
            return Some(p);
        }
    }
    None
}

// ============================================================================
// GATE 3: `workers = 1 == workers = 8` Bit-for-Bit Seam Determinism (~4 KB + 2 MB)
// ============================================================================

fn assert_w1_equals_w8_and_verifies(
    td: &TempDir,
    case_name: &str,
    ext: &str,
    corpus: &[u8],
    chunk_size: usize,
    seam_lookahead: usize,
    expected_mode: DencMode,
) -> Vec<ParsedRecord> {
    let in_name = format!("{}.{}", case_name, ext);
    let in_path = td.write(&in_name, corpus);
    let in_str = in_path.to_str().unwrap();

    let out_w1 = td.path_str(&format!("{}_w1.denc", case_name));
    let out_w8 = td.path_str(&format!("{}_w8.denc", case_name));

    let srp_opts = SrpOptions {
        no_srp: true,
        provenance: true,
        ..Default::default()
    };

    let rep1 = encode_pipeline_with_config(
        in_str,
        &out_w1,
        PipelineConfig {
            num_workers: 1,
            chunk_size,
            seam_lookahead,
            srp_opts,
            mode_override: None,
            verbose: false,
        },
    );
    let rep8 = encode_pipeline_with_config(
        in_str,
        &out_w8,
        PipelineConfig {
            num_workers: 8,
            chunk_size,
            seam_lookahead,
            srp_opts,
            mode_override: None,
            verbose: false,
        },
    );

    assert_eq!(rep1.mode_decision.mode, expected_mode);
    assert_eq!(rep8.mode_decision.mode, expected_mode);
    assert_eq!(rep1.total_chunks, rep8.total_chunks);
    assert_eq!(rep1.total_tokens, rep8.total_tokens);

    let denc_w1 = fs::read(&out_w1).unwrap();
    let denc_w8 = fs::read(&out_w8).unwrap();
    assert_eq!(
        denc_w1, denc_w8,
        "Gate 3 failure on '{}': workers=1 and workers=8 outputs differed!",
        case_name
    );

    // Claude 171a #3: Verify sidecar records `chunk_size_bytes` and `seam_lookahead_bytes`
    let meta_path = rep8.sidecar_path.expect("provenance sidecar expected");
    let meta: Value = serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!(meta["chunk_size_bytes"], chunk_size as u64);
    assert_eq!(meta["seam_lookahead_bytes"], seam_lookahead as u64);

    parse_and_strictly_verify_denc(corpus, &denc_w8, &in_path, Path::new(&out_w8))
}

#[test]
fn gate3_prose_soft_hard_whale_and_seam_traps_w1_eq_w8_at_4kb_and_2mb() {
    let td = TempDir::new("gate3_prose");

    // 1. SoftWrapped Prose with S004 Trap A (>512B WS at ~4KB seam) & Trap B (2040B body + 60B WS at seam)
    let mut soft = Vec::with_capacity(64 * 1024);
    while soft.len() < 4010 {
        soft.extend_from_slice(
            b"The autumn mist lifted slowly over Glade Valley. \"Every boundary holds,\" Matthew said. ",
        );
    }
    // Trap A right inside [4096 .. 4608] seam lookahead: sentence period followed by 620 spaces before 'Next'!
    soft.extend_from_slice(b"Trap A period right here.");
    soft.extend(std::iter::repeat(b' ').take(620));
    soft.extend_from_slice(b"Next sentence starts after 620 spaces.\n");

    // Pad toward next ~4KB seam (~8192) and place Trap B: 2,035B body + '.' + 60 spaces (total 2,096B > 2048, <= 2592)
    while soft.len() < 6200 {
        soft.extend_from_slice("“Curly quotes work across chunk seams!” ‘Indeed they do.’ ".as_bytes());
    }
    let trap_b_body = "word ".repeat(406); // 2,030 bytes
    soft.extend_from_slice(b"Start ");
    soft.extend_from_slice(trap_b_body[..2028].as_bytes());
    soft.push(b'.');
    soft.extend(std::iter::repeat(b' ').take(60)); // 2035 + 60 = 2095 bytes, landing right across seam!
    soft.extend_from_slice(b"Capital after Trap B confirms natural PunctUpper across chunk seam. ");

    // Add a 10,000-byte punctuation-free / newline-free whale drought to force C=1 chunk seams + internal splits
    soft.extend_from_slice(&"continuousword ".repeat(700).into_bytes());
    soft.extend_from_slice(b"Final recovery sentence after forced seam drought.\n");

    let recs_4k = assert_w1_equals_w8_and_verifies(
        &td,
        "soft_traps_4k",
        "txt",
        &soft,
        4096,
        512,
        DencMode::Prose,
    );
    assert!(recs_4k.len() > 40);
    // Ensure forced C=1 splits actually occurred and verified cleanly
    assert!(recs_4k.iter().any(|r| r.c_flag == 1));

    // Also verify at 2 MB default chunk size
    let _ = assert_w1_equals_w8_and_verifies(
        &td,
        "soft_traps_2m",
        "txt",
        &soft,
        2 * 1024 * 1024,
        4096,
        DencMode::Prose,
    );

    // 2. HardWrapped 70-column Prose across multiple 4 KB chunks
    let hard_block = "\
It is a truth universally acknowledged, that a single man in possession\n\
of a good fortune, must be in want of a wife. However little known the\n\
feelings or views of such a man may be on his first entering a\n\
neighbourhood, this truth is so well fixed in the minds of the\n\
surrounding families, that he is considered the rightful property of\n\
some one or other of their daughters.\n\n\
1. First numbered list item breaks cleanly under HardWrapped rules.\n\
2. Second numbered list item also receives a structural paragraph break.\n\n";
    let hard_corpus = hard_block.repeat(40); // ~24 KB -> ~6 chunks at 4 KB

    let hard_recs = assert_w1_equals_w8_and_verifies(
        &td,
        "hard_prose_4k",
        "txt",
        hard_corpus.as_bytes(),
        4096,
        512,
        DencMode::Prose,
    );
    // Verify 70-col margin wraps stayed inside full sentence atoms rather than shattering at 72B!
    assert!(
        hard_recs.iter().any(|r| {
            r.payload
                .windows(35)
                .any(|w| w == b"possession\nof a good fortune, must ")
        }),
        "HardWrapped 70-col wrap must remain merged inside complete sentence atom"
    );
    // Verify paragraph breaks produced delta == 2 records
    assert!(hard_recs.iter().any(|r| r.delta == 2));
}

#[test]
fn gate3_code_and_entropic_multi_seam_w1_eq_w8() {
    let td = TempDir::new("gate3_code_ent");

    // Code: mix of normal Rust lines, CRLF, multi-lone-\r lines, and a 15 KB uncapped single line
    // crossing multiple 4 KB + 512B forced C=1 chunk seams!
    let mut code = Vec::new();
    for k in 0..80 {
        code.extend_from_slice(
            format!("fn helper_{}(x: u64) -> u64 {{ x.wrapping_mul(31) }}\n", k).as_bytes(),
        );
    }
    code.extend_from_slice(b"let mac_legacy = \"alpha\rbeta\rgamma\rdelta\";\r\n");
    // 15,000-byte single line (forces multiple C=1 chunk seams in 4 KB mode; uncapped single line in 2 MB mode!)
    code.extend_from_slice(b"const GIANT_TABLE: &str = \"");
    code.extend(std::iter::repeat(b'Z').take(15_000));
    code.extend_from_slice(b"\";\nfn tail() {}\n");

    let code_4k = assert_w1_equals_w8_and_verifies(
        &td,
        "code_4k",
        "rs",
        &code,
        4096,
        512,
        DencMode::Code,
    );
    assert!(code_4k.iter().any(|r| r.c_flag == 1));

    let code_2m = assert_w1_equals_w8_and_verifies(
        &td,
        "code_2m",
        "rs",
        &code,
        2 * 1024 * 1024,
        4096,
        DencMode::Code,
    );
    // Under 2 MB chunks, the >15,000B Code line is split cleanly into <= 2,048B C=1 -> delta=0 gravel (Ledger F3)
    assert!(code_2m.iter().all(|r| r.payload.len() <= MAX_CODE_BYTES));
    assert!(code_2m.iter().filter(|r| r.c_flag == 1).count() >= 7);

    // Entropic: JSONL with multibyte UTF-8 records > 5,000 bytes crossing 2048B caps and 4 KB chunk seams
    let mut ent = Vec::new();
    for k in 0..25 {
        let long_utf8 = "データ🔥".repeat(450); // 450 * 13 = 5,850 bytes per JSONL line
        ent.extend_from_slice(
            format!("{{\"id\":{},\"payload\":\"{}\"}}\n", k, long_utf8).as_bytes(),
        );
    }
    let ent_recs = assert_w1_equals_w8_and_verifies(
        &td,
        "entropic_4k",
        "jsonl",
        &ent,
        4096,
        512,
        DencMode::Entropic,
    );
    assert!(ent_recs.iter().all(|r| std::str::from_utf8(&r.payload).is_ok()));
}

// ============================================================================
// GATE 4: Decision 1 + Ledger F2 + Claude 172 Paragraph-Break Precedence
// ============================================================================

#[test]
fn gate4_dialogue_16a_16b_curly_utf8_20_abbreviations_and_f2_period_rules() {
    let td = TempDir::new("gate4");

    // Direct unit-level checks for all 4 explicit Ledger F2 cases + Claude 172 Break Precedence:
    // Case 1: `WS_LOCKED` includes `\n` (and `\r\n`), so `"End.\nNext"` splits cleanly at `End.\n`
    // under both SoftWrapped and HardWrapped Prose — emitting `ParagraphBreak` (`delta=2` next)
    // under `SoftWrapped`, and `PunctUpper` (`delta=1` next) on a flush 70-col wrap under `HardWrapped`
    // (while a blank line `"End.\n\nNext"` or indent `"End.\n    Next"` emits `ParagraphBreak` under `HardWrapped`).
    for (prior, expected_btype) in [
        (ProseWrapPrior::SoftWrapped, BoundaryType::ParagraphBreak),
        (ProseWrapPrior::HardWrapped, BoundaryType::PunctUpper),
    ] {
        let s_nl = b"End.\nNext sentence.";
        let r_nl = scan_next_unit_in_chunk(s_nl, 0, s_nl.len(), DencMode::Prose, prior);
        assert_eq!(r_nl.boundary_type, expected_btype);
        assert_eq!(&s_nl[r_nl.start..r_nl.end], b"End.\n");

        let s_crlf = b"End.\r\nNext sentence.";
        let r_crlf = scan_next_unit_in_chunk(s_crlf, 0, s_crlf.len(), DencMode::Prose, prior);
        assert_eq!(r_crlf.boundary_type, expected_btype);
        assert_eq!(&s_crlf[r_crlf.start..r_crlf.end], b"End.\r\n");
    }
    let s_hard_blank = b"End.\r\n\r\nNext paragraph.";
    let r_hard_blank = scan_next_unit_in_chunk(
        s_hard_blank,
        0,
        s_hard_blank.len(),
        DencMode::Prose,
        ProseWrapPrior::HardWrapped,
    );
    assert_eq!(r_hard_blank.boundary_type, BoundaryType::ParagraphBreak);
    assert_eq!(&s_hard_blank[r_hard_blank.start..r_hard_blank.end], b"End.\r\n\r\n");

    // Case 2: `"Hello!World"` and `"Why?Because"` still split (`!` and `?` untouched at `0+ WS`)
    let s_bang = b"Hello!World.";
    let r_bang = scan_next_unit_in_chunk(
        s_bang,
        0,
        s_bang.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(r_bang.boundary_type, BoundaryType::PunctUpper);
    assert_eq!(&s_bang[r_bang.start..r_bang.end], b"Hello!");

    let s_q = b"Why?Because.";
    let r_q = scan_next_unit_in_chunk(
        s_q,
        0,
        s_q.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(r_q.boundary_type, BoundaryType::PunctUpper);
    assert_eq!(&s_q[r_q.start..r_q.end], b"Why?");

    // Case 3: `"U.K. Parliament"` splits AFTER `"U.K. "` (never `"U."` + `"K."`),
    // and `"in the U.K. The"` splits cleanly after `"in the U.K. "`.
    let s_uk1 = b"The U.K. Parliament voted.";
    let r_uk1 = scan_next_unit_in_chunk(
        s_uk1,
        0,
        s_uk1.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(&s_uk1[r_uk1.start..r_uk1.end], b"The U.K. ");

    let s_uk2 = b"Prices rose in the U.K. The next day was calm.";
    let r_uk2 = scan_next_unit_in_chunk(
        s_uk2,
        0,
        s_uk2.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(&s_uk2[r_uk2.start..r_uk2.end], b"Prices rose in the U.K. ");

    // Case 4: `"torch.Tensor"` and `"U.S.A."` stay whole inside their sentence!
    let s_whole = b"Convert x to a torch.Tensor in the U.S.A. today. Next sentence.";
    let r_whole = scan_next_unit_in_chunk(
        s_whole,
        0,
        s_whole.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(
        &s_whole[r_whole.start..r_whole.end],
        b"Convert x to a torch.Tensor in the U.S.A. today. "
    );

    // Full pipeline end-to-end Gate 4 run: ASCII & 3-byte UTF-8 curly quotes + brackets + all 20 B7 entries + F2 cases
    let sample = concat!(
        "“First curly sentence!” “Second curly sentence?” ‘Third single-curly.’ ",
        "(Parenthetical sentence.) [Bracketed sentence!] {Braced sentence.} ",
        "\"Nested 'inner quote.'\" \"Next outer quote.\" ",
        "Dr. Rivera met Mr. and Mrs. Vance, Ms. Chen, Prof. O'Neil, Rev. King, Gen. Grant, ",
        "Rep. Hayes, Hon. Marshall, Jr. and Sr. partners at St. Jude Ave. for Acme Inc., ",
        "Global Ltd., Smith Co., Jane Doe, Esq., a U.S. Ph.D. and M.D. researcher. ",
        "\"Even quoted Dr.\" Smith stayed inside one sentence! ",
        "End.\n",
        "Next after newline!World without space. ",
        "The U.K. Parliament met in the U.K. The torch.Tensor model ran in the U.S.A. today. ",
        "Final standalone sentence."
    );

    // Pad with enough Prose sentences so `.txt` sample scan locks cleanly onto Prose
    let filler = "The clear creek ran steadily down the mountain valley toward the stone bridge. ";
    let mut full = String::from(sample);
    full.push('\n');
    full.push_str(&filler.repeat(30));

    let in_path = td.write("gate4.txt", full.as_bytes());
    let out_str = td.path_str("gate4.denc");
    let _ = encode_pipeline_with_config(
        in_path.to_str().unwrap(),
        &out_str,
        PipelineConfig {
            srp_opts: SrpOptions {
                no_srp: true,
                ..Default::default()
            },
            ..PipelineConfig::default()
        },
    );

    let denc = fs::read(&out_str).unwrap();
    let recs = parse_and_strictly_verify_denc(full.as_bytes(), &denc, &in_path, Path::new(&out_str));
    let strings: Vec<String> = recs
        .iter()
        .map(|r| String::from_utf8(r.payload.clone()).unwrap())
        .collect();

    assert_eq!(strings[0], "“First curly sentence!” ");
    assert_eq!(strings[1], "“Second curly sentence?” ");
    assert_eq!(strings[2], "‘Third single-curly.’ ");
    assert_eq!(strings[3], "(Parenthetical sentence.) ");
    assert_eq!(strings[4], "[Bracketed sentence!] ");
    assert_eq!(strings[5], "{Braced sentence.} ");
    assert_eq!(strings[6], "\"Nested 'inner quote.'\" ");
    assert_eq!(strings[7], "\"Next outer quote.\" ");
    // Record 8 must hold ALL 20 abbreviations in a single unbroken sentence atom!
    assert!(
        strings[8].starts_with("Dr. Rivera") && strings[8].ends_with("M.D. researcher. "),
        "20-entry abbreviation sentence split unexpectedly: {:?}",
        strings[8]
    );
    // Record 9: `"Even quoted Dr." Smith` — period checked for `Dr.` BEFORE stepping closing quote `"`!
    assert_eq!(
        strings[9],
        "\"Even quoted Dr.\" Smith stayed inside one sentence! "
    );
    // Record 10: `"End.\n"` splits cleanly on `\n` in WS_LOCKED and stamps `delta = 2` on Record 11!
    assert_eq!(strings[10], "End.\n");
    assert_eq!(recs[10].delta, 1);
    // Record 11 & 12: `"Next after newline!"` (delta == 2 after `End.\n`!) + `"World without space. "` (`!` splits on 0 WS)
    assert_eq!(strings[11], "Next after newline!");
    assert_eq!(recs[11].delta, 2);
    assert_eq!(strings[12], "World without space. ");
    assert_eq!(recs[12].delta, 1);
    // Record 13, 14, 15: `U.K.` splits after `"U.K. "`, and `torch.Tensor` + `U.S.A.` stay whole!
    assert_eq!(strings[13], "The U.K. ");
    assert_eq!(strings[14], "Parliament met in the U.K. ");
    assert_eq!(
        strings[15],
        "The torch.Tensor model ran in the U.S.A. today. "
    );
    assert_eq!(strings[16], "Final standalone sentence.\n");
    assert_eq!(recs[17].delta, 2);
}

// ============================================================================
// GATE 5: Full `V16_DO_NOT_UNLEARN_LEDGER` (`A1–C8`) + Findings #2, #18, #19
// ============================================================================

#[test]
fn gate5_ledger_a1_to_c8_and_avx2_vs_scalar_exact_parity() {
    let td = TempDir::new("gate5");

    // A1: Prose never forward-seeks past leading lowercase/JSON garbage
    let a1_input = b"   lowercase preamble before any capital. Second Proper Sentence. Third Proper Sentence. Fourth Proper Sentence.";
    let r_a1 = scan_next_unit_in_chunk(
        a1_input,
        0,
        a1_input.len(),
        DencMode::Prose,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(r_a1.start, 0);
    assert_eq!(
        &a1_input[r_a1.start..r_a1.end],
        b"   lowercase preamble before any capital. "
    );

    // A2 & Finding #2: ForcedSplit maintains `end == next_pos` and never cuts mid-UTF-8 (3B CJK & 4B Emoji)
    for prefix_pad in 0..4 {
        let mut cjk_blob = "x".repeat(prefix_pad);
        cjk_blob.push_str(&"漢字🚀".repeat(400)); // 3+3+4 = 10 bytes * 400 = 4000 bytes (no whitespace)
        let bytes = cjk_blob.as_bytes();
        let mut pos = 0;
        let mut reassembled = Vec::new();
        while pos < bytes.len() {
            let r = scan_next_unit_in_chunk(
                bytes,
                pos,
                bytes.len(),
                DencMode::Prose,
                ProseWrapPrior::SoftWrapped,
            );
            assert_eq!(r.end, r.next_pos, "Ledger A2 violated");
            assert!(r.end - r.start <= MAX_PROSE_BYTES);
            assert!(
                std::str::from_utf8(&bytes[r.start..r.end]).is_ok(),
                "Finding #2 violated at pad {}",
                prefix_pad
            );
            reassembled.extend_from_slice(&bytes[r.start..r.end]);
            pos = r.next_pos;
        }
        assert_eq!(reassembled, bytes);
    }

    // A3: `bytes.len()` early return in `find_safe_utf8_cut_backward`
    let utf8_tail = "abcé".as_bytes(); // len = 5
    assert_eq!(find_safe_utf8_cut_backward(utf8_tail, 5, 0), 5);
    assert_eq!(find_safe_utf8_cut_backward(utf8_tail, 99, 0), 5);

    // A4 & Finding #18: Lone `\r` is payload, kills BOS, and arbitrary lone `\r`s on a Code line don't bail early
    assert_eq!(extract_newline_sequence(b"\r", 0), (0, 0));
    assert!(!is_bos_constellation(b".\rNext", 2));
    let many_cr_code = b"a\rb\rc\rd\re\rf\nnext_line\n";
    let r_code = scan_next_unit_in_chunk(
        many_cr_code,
        0,
        many_cr_code.len(),
        DencMode::Code,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(&many_cr_code[r_code.start..r_code.end], b"a\rb\rc\rd\re\rf");
    assert_eq!(r_code.newline_type, 1);

    // A6: RecordWriter rejects 0xE0 normal tag & emits single-byte 0xE0 sentinel
    let rw_path = td.dir.join("a6.denc");
    let mut rw = RecordWriter::new(&rw_path, 1024).unwrap();
    assert!(rw.write_record(0xE0, b"bad").is_err());
    rw.write_record(0x00, b"ok").unwrap();
    rw.finish().unwrap();
    assert_eq!(fs::read(&rw_path).unwrap(), b"DENC\x01\x00\x00\x02ok\xE0");

    // B1, B6, B7, B8, E3:
    assert!(is_word_boundary(b"end\"", 4)); // B1: pos >= len
    assert!(is_bos_constellation(". Éclair".as_bytes(), 2)); // B6: Unicode uppercase
    assert!(preceding_word_matches_abbrev(b"Ph.D.", 4)); // B7: internal dot abbrev
    let ent_long = vec![b'a'; 2500];
    let r_ent = scan_next_unit_in_chunk(
        &ent_long,
        0,
        ent_long.len(),
        DencMode::Entropic,
        ProseWrapPrior::SoftWrapped,
    );
    assert_eq!(r_ent.boundary_type, BoundaryType::ForcedSplit);
    assert!(r_ent.end >= SOFT_CUT_TARGET && r_ent.end <= MAX_ENTROPIC_BYTES); // B8 & E3

    // C6 & Finding #19: Direct `AVX-2 == Scalar` bit-for-bit Prose parity across mixed corpus
    let mut parity_corpus = String::new();
    for i in 0..120 {
        parity_corpus.push_str(&format!(
            "Sentence {} has “curly quotes,” \"ASCII quotes,\" Dr. Smith, U.S.A., torch.Tensor, lone\rcarriage return, and Émilie! ",
            i
        ));
        if i % 7 == 0 {
            parity_corpus.push_str("\n\n  * Bullet item after blank line.\n");
        }
        if i == 50 {
            // Insert >2048B whale span to exercise cap clamp boundary (`cap_boundary - pos >= 32`)
            parity_corpus.push_str(&"longsegment ".repeat(220));
        }
    }
    let pbytes = parity_corpus.as_bytes();
    for prior in [ProseWrapPrior::SoftWrapped, ProseWrapPrior::HardWrapped] {
        let mut pos_avx = 0usize;
        let mut pos_sca = 0usize;
        while pos_avx < pbytes.len() || pos_sca < pbytes.len() {
            let ra = scan_next_unit_prose_with_avx2(pbytes, pos_avx, pbytes.len(), prior, true);
            let rs = scan_next_unit_prose_with_avx2(pbytes, pos_sca, pbytes.len(), prior, false);
            assert_eq!(
                ra, rs,
                "AVX-2 vs scalar mismatch under {:?} at pos {}",
                prior, pos_avx
            );
            pos_avx = ra.next_pos;
            pos_sca = rs.next_pos;
        }
    }
}

// ============================================================================
// GATE 6: Multi-Part `ForcedSplit` Chain Tag Integrity
// (`[delta=origin, C=1] -> [delta=0, C=1] -> [delta=0, C=0]`)
// ============================================================================

#[test]
fn gate6_multipart_forced_split_chain_tags() {
    let td = TempDir::new("gate6");

    // Build a Prose file:
    //   Record 0: Normal BOF sentence ending in PunctUpper -> [delta=0, C=0]
    //   Record 1: Short paragraph break sentence ending in `.\n` -> [delta=1, C=0] (ParagraphBreak!)
    //   Records 2, 3, 4: ~5,000-byte capitalized whale sentence after `.\n` ParagraphBreak ->
    //       Record 2 (Part 1): [delta=2 (origin from ParagraphBreak!), C=1]
    //       Record 3 (Part 2): [delta=0, C=1]
    //       Record 4 (Part 3): [delta=0, C=0] (ends on `. `)
    //   Record 5: Normal sentence after whale -> [delta=1, C=0]
    let mut body = String::new();
    body.push_str("Opening sentence at file origin. ");
    body.push_str("Second sentence ends with a period and structural newline.\n");
    body.push_str("Capitalized ");
    body.push_str(&"whaleword ".repeat(500)); // >5,000 bytes -> 3 parts (<=2048 + <=2048 + ~916)
    body.push_str("concludes here. ");
    body.push_str("Post-whale sequential sentence. ");
    // Add enough clean sentences so `.txt` sample scan selects Prose
    body.push_str(&"Clean mountain water flows down the valley every morning. ".repeat(40));

    let in_path = td.write("gate6.txt", body.as_bytes());
    let out_str = td.path_str("gate6.denc");
    let rep = encode_pipeline_with_config(
        in_path.to_str().unwrap(),
        &out_str,
        PipelineConfig {
            srp_opts: SrpOptions {
                no_srp: true,
                ..Default::default()
            },
            ..PipelineConfig::default()
        },
    );
    assert_eq!(rep.mode_decision.mode, DencMode::Prose);

    let denc = fs::read(&out_str).unwrap();
    let recs = parse_and_strictly_verify_denc(body.as_bytes(), &denc, &in_path, Path::new(&out_str));

    assert_eq!((recs[0].delta, recs[0].c_flag), (0, 0)); // Record 0: BOF
    assert_eq!((recs[1].delta, recs[1].c_flag), (1, 0)); // Record 1: after PunctUpper, ends with `.\n`
    assert_eq!((recs[2].delta, recs[2].c_flag), (2, 1)); // Record 2: Capitalized Whale Part 1 (origin delta=2 from `.\n`!)
    assert_eq!((recs[3].delta, recs[3].c_flag), (0, 1)); // Record 3: Whale Part 2 (continuation)
    assert_eq!((recs[4].delta, recs[4].c_flag), (0, 0)); // Record 4: Whale Part 3 (final concluding part!)
    assert_eq!((recs[5].delta, recs[5].c_flag), (1, 0)); // Record 5: Normal sequential sentence after whale
}

// ============================================================================
// CLAUDE 171a #5: Shared `ProseWrapPrior` Calibrator Reproduction Check
// ============================================================================

#[test]
fn claude_171a_5_shared_wrap_prior_matches_calibrator_binary() {
    let td = TempDir::new("cal_repro");

    // Build a 2-window (>2 MB) mixed corpus: Window 0 is 70-col HardWrapped Gutenberg style,
    // Window 1 is SoftWrapped long paragraphs.
    let hard_para = "\
It is a truth universally acknowledged, that a single man in possession\n\
of a good fortune, must be in want of a wife. However little known the\n\
feelings or views of such a man may be on his first entering a\n\
neighbourhood, this truth is so well fixed in the minds of the\n\
surrounding families, that he is considered the rightful property of\n\
some one or other of their daughters.\n\n";

    let mut two_win = Vec::with_capacity(4 * 1024 * 1024);
    while two_win.len() < 2 * 1024 * 1024 {
        two_win.extend_from_slice(hard_para.as_bytes());
    }
    two_win.truncate(2 * 1024 * 1024);

    let soft_para = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.\n";
    while two_win.len() < 4 * 1024 * 1024 {
        two_win.extend_from_slice(soft_para.as_bytes());
    }
    two_win.truncate(4 * 1024 * 1024);

    let c0 = compute_prose_wrap_prior_counts(&two_win[..2 * 1024 * 1024]);
    let c1 = compute_prose_wrap_prior_counts(&two_win[2 * 1024 * 1024..]);
    assert_eq!(c0.prior, ProseWrapPrior::HardWrapped);
    assert_eq!(c1.prior, ProseWrapPrior::SoftWrapped);

    // Run `calibrate_wrap_prior` binary directly on the file and verify `50.00% (1/2)` in LOCKED row
    let corpus_path = td.write("mixed_two_win.txt", &two_win);
    let cal_bin = env!("CARGO_BIN_EXE_calibrate_wrap_prior");
    let out = Command::new(cal_bin)
        .arg(corpus_path.to_str().unwrap())
        .output()
        .expect("run calibrate_wrap_prior");
    assert!(
        out.status.success(),
        "calibrate_wrap_prior failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("| **`LOCKED (15% int)`** |  50.00% (1/2) |"),
        "expected exact 50.00% (1/2) shared-function match in calibrator report, got:\n{}",
        stdout
    );
}

#[test]
fn gate3_prior_invariant_fast_path_and_counted_fallback_w1_eq_w8() {
    let td = TempDir::new("gate3_fastpath_fallback");

    // Chunk 0..2: Normal hard-wrapped Prose with mid-line sentences and blank lines -> 0 fallbacks!
    let fast_prose = "\
It is a truth universally acknowledged, that a single man in possession\n\
of a good fortune, must be in want of a wife. However little known the\n\
feelings or views of such a man may be on his first entering a\n\
neighbourhood, this truth is so well fixed in the minds of the\n\
surrounding families.\n\n"
        .repeat(35);
    let fast_in = td.write("fast_prose.txt", fast_prose.as_bytes());
    let fast_w1 = td.path_str("fast_w1.denc");
    let fast_w8 = td.path_str("fast_w8.denc");

    let cfg_fast_1 = PipelineConfig {
        num_workers: 1,
        chunk_size: 2048,
        seam_lookahead: 256,
        srp_opts: SrpOptions {
            no_srp: true,
            ..Default::default()
        },
        mode_override: Some(DencMode::Prose),
        verbose: false,
    };
    let cfg_fast_8 = PipelineConfig {
        num_workers: 8,
        ..cfg_fast_1
    };

    let rep_fast_1 = encode_pipeline_with_config(
        fast_in.to_str().unwrap(),
        &fast_w1,
        cfg_fast_1,
    );
    let rep_fast_8 = encode_pipeline_with_config(
        fast_in.to_str().unwrap(),
        &fast_w8,
        cfg_fast_8,
    );
    assert!(rep_fast_1.total_chunks >= 4);
    assert_eq!(
        rep_fast_1.seam_fallbacks, 0,
        "normal punctuated/paragraph prose should hit 4 KB prior-invariant fast path 100% of the time"
    );
    assert_eq!(rep_fast_1.seam_fallbacks, rep_fast_8.seam_fallbacks);
    let fast_b1 = fs::read(&fast_w1).unwrap();
    let fast_b8 = fs::read(&fast_w8).unwrap();
    assert_eq!(
        fast_b1, fast_b8,
        "fast-path w1 and w8 outputs must match bit-for-bit"
    );
    let _ = parse_and_strictly_verify_denc(
        fast_prose.as_bytes(),
        &fast_b8,
        &fast_in,
        Path::new(&fast_w8),
    );

    // Mixed file: fast-path chunks followed by an unpunctuated single-spaced verse span across multiple
    // 256B seam windows -> forces `seam_fallbacks > 0` while preserving `w1 == w8` bit-for-bit identity!
    let mut mixed = fast_prose.into_bytes();
    mixed.extend_from_slice(&"unpunctuated flush verse line without blank separator\n".repeat(120).into_bytes());
    mixed.extend_from_slice(b"\n\nFinal punctuated recovery sentence after fallback span. Second sentence.\n");

    let mixed_in = td.write("mixed_fallback.txt", &mixed);
    let mixed_w1 = td.path_str("mixed_w1.denc");
    let mixed_w8 = td.path_str("mixed_w8.denc");

    let rep_mix_1 = encode_pipeline_with_config(
        mixed_in.to_str().unwrap(),
        &mixed_w1,
        cfg_fast_1,
    );
    let rep_mix_8 = encode_pipeline_with_config(
        mixed_in.to_str().unwrap(),
        &mixed_w8,
        cfg_fast_8,
    );
    assert!(
        rep_mix_1.seam_fallbacks > 0,
        "unpunctuated single-spaced seam must exercise and count fallback path"
    );
    assert_eq!(rep_mix_1.seam_fallbacks, rep_mix_8.seam_fallbacks);
    let mix_b1 = fs::read(&mixed_w1).unwrap();
    let mix_b8 = fs::read(&mixed_w8).unwrap();
    assert_eq!(
        mix_b1, mix_b8,
        "mixed fast-path + fallback w1 and w8 outputs must match bit-for-bit"
    );
    let _ = parse_and_strictly_verify_denc(&mixed, &mix_b8, &mixed_in, Path::new(&mixed_w8));
}


#[test]
fn gate3_incoming_indent_and_cap_cases_w1_eq_w8_at_4kb_and_2mb() {
    let td = TempDir::new("gate3_indent_caps");

    // 1. HardWrapped Prose (~36 KB -> ~9 chunks at 4 KB) placing Carroll Jabberwocky,
    //    indented curly-quote dialogue, Cap Case A (600-space indent), and Cap Case C
    //    (300 x CRLF blank-line run before 4-space indent) across multi-worker chunk seams.
    let hard_seed = concat!(
        "It is a truth universally acknowledged, that a single man in possession\r\n",
        "of a good fortune, must be in want of a wife. However little known the\r\n",
        "feelings or views of such a man may be on his first entering a\r\n",
        "neighbourhood, this truth is so well fixed in the minds of the\r\n",
        "surrounding families, that he is considered the rightful property of\r\n",
        "some one or other of their daughters. “My dear Mr. Bennet,” said his\r\n",
        "lady to him one day, “have you heard that Netherfield Park is let at\r\n",
        "last?” Mr. Bennet replied that he had not. “But it is,” returned she.\r\n\r\n"
    );
    let carroll_block = concat!(
        "She puzzled over this for some time, but at last a bright thought\r\n",
        "struck her. “Why, it’s a Looking-glass book, of course! And if I hold\r\n",
        "it up to a glass, the words will all go the right way again.”\r\n\r\n",
        "This was the poem that Alice read.\r\n\r\n",
        "JABBERWOCKY.\r\n\r\n",
        "’Twas brillig, and the slithy toves\r\n",
        "    Did gyre and gimble in the wabe;\r\n",
        "All mimsy were the borogoves,\r\n",
        "    And the mome raths outgrabe.\r\n\r\n",
        "He closed the door quietly.\r\n",
        "    “Who is there?” she asked.\r\n\r\n"
    );

    let mut hard = Vec::with_capacity(40 * 1024);
    while hard.len() < 3950 {
        hard.extend_from_slice(hard_seed.as_bytes());
    }
    // Seam 1 (~4096): Carroll + indented dialogue landing directly across [4096 .. 4608)
    hard.extend_from_slice(carroll_block.as_bytes());
    while hard.len() < 8350 {
        hard.extend_from_slice(hard_seed.as_bytes());
    }
    // Seam 2 (~8400): Cap Case A — 600 leading spaces after `.\r\n` right inside the seam lookahead
    hard.extend_from_slice(b"Sentence right before 600-space indent.\r\n");
    hard.extend(std::iter::repeat(b' ').take(600));
    hard.extend_from_slice(b"Indented sentence owns all six hundred spaces.\r\n\r\n");
    while hard.len() < 12600 {
        hard.extend_from_slice(hard_seed.as_bytes());
    }
    // Seam 3 (~12650): Cap Case C — 300 x CRLF (600B vertical blank lines) before 4-space indent
    hard.extend_from_slice(b"Paragraph before deep vertical gap.\r\n");
    for _ in 0..300 {
        hard.extend_from_slice(b"\r\n");
    }
    hard.extend_from_slice(b"    Paragraph after 300 blank lines keeps its four spaces.\r\n\r\n");
    while hard.len() < 28 * 1024 {
        hard.extend_from_slice(hard_seed.as_bytes());
    }

    let hard_4k = assert_w1_equals_w8_and_verifies(
        &td,
        "indent_hard_4k",
        "txt",
        &hard,
        4096,
        512,
        DencMode::Prose,
    );
    let hard_2m = assert_w1_equals_w8_and_verifies(
        &td,
        "indent_hard_2m",
        "txt",
        &hard,
        2 * 1024 * 1024,
        4096,
        DencMode::Prose,
    );
    for (label, recs) in [("4KB", &hard_4k), ("2MB", &hard_2m)] {
        assert!(
            recs.iter()
                .any(|r| r.payload == b"    Did gyre and gimble in the wabe;\r\n" && r.delta == 2),
            "{}: Jabberwocky line 2 must own its 4-space indent",
            label
        );
        assert!(
            recs.iter()
                .any(|r| r.payload == b"    And the mome raths outgrabe.\r\n\r\n" && r.delta == 2),
            "{}: Jabberwocky line 4 must own its 4-space indent",
            label
        );
        assert!(
            recs.iter().any(|r| {
                r.payload == "    “Who is there?” she asked.\r\n\r\n".as_bytes() && r.delta == 2
            }),
            "{}: Indented curly-quote dialogue must own its 4-space indent",
            label
        );
        assert!(
            recs.iter().any(|r| {
                r.payload.len()
                    == 600 + b"Indented sentence owns all six hundred spaces.\r\n\r\n".len()
                    && r.payload.starts_with(&[b' '; 600])
                    && r.delta == 2
            }),
            "{}: 600-space indent (>512B WS cap) must stay whole on incoming record",
            label
        );
        assert!(
            recs.iter().any(|r| {
                r.payload == b"    Paragraph after 300 blank lines keeps its four spaces.\r\n\r\n"
                    && r.delta == 2
            }),
            "{}: Post-300-CRLF paragraph must own its exact 4-space indent without CRLF bisection",
            label
        );
    }

    // 2. SoftWrapped Prose (~28 KB) placing indented seams, Cap Case B (2,500-space whale indent),
    //    Cap Case D (exact 2,590B natural ceiling + 2-space incoming indent), and EOF trailing spaces
    //    across 4 KB (lookahead = 512) and 2 MB (lookahead = 4096) multi-worker pipelines.
    let soft_line = b"Clear mountain water runs steadily past the stone shop wall every December afternoon. ";
    let mut soft = Vec::with_capacity(32 * 1024);
    while soft.len() < 4070 {
        soft.extend_from_slice(soft_line);
    }
    // Indented break right at ~4096 seam: `\r\n` lands before/in seam, `    Indented...` across seam!
    soft.extend_from_slice(b"Seam sentence ends line.\r\n    Indented soft paragraph across seam. ");
    while soft.len() < 8150 {
        soft.extend_from_slice(soft_line);
    }
    // Cap Case B: 2,500 spaces of leading indentation (`C=1` 2,048B -> `delta=0` 452 spaces + text)
    soft.extend_from_slice(b"Before whale indent.\n");
    soft.extend(std::iter::repeat(b' ').take(2500));
    soft.extend_from_slice(b"Sentence after 2500 leading spaces.\n");
    while soft.len() < 14000 {
        soft.extend_from_slice(soft_line);
    }
    // Cap Case D: 200 leading spaces + 1,847 chars + '.' (2,048B body) + 32 ')' + 255 * "\r\n" (510B) + "  Next."
    soft.extend_from_slice(b"Lead into ceiling case.\n");
    soft.extend(std::iter::repeat(b' ').take(200));
    soft.push(b'A');
    soft.extend(std::iter::repeat(b'a').take(1846));
    soft.push(b'.');
    soft.extend(std::iter::repeat(b')').take(32));
    for _ in 0..255 {
        soft.extend_from_slice(b"\r\n");
    }
    soft.extend_from_slice(b"  Two-space sentence after 2590B ceiling record. ");
    while soft.len() < 24 * 1024 {
        soft.extend_from_slice(soft_line);
    }
    // EOF Guard: trailing spaces after final `\r\n` must stay attached to last record
    soft.extend_from_slice(b"Final line before trailing EOF spaces.\r\n    ");

    let soft_4k = assert_w1_equals_w8_and_verifies(
        &td,
        "indent_soft_4k",
        "txt",
        &soft,
        4096,
        512,
        DencMode::Prose,
    );
    let _soft_2m = assert_w1_equals_w8_and_verifies(
        &td,
        "indent_soft_2m",
        "txt",
        &soft,
        2 * 1024 * 1024,
        4096,
        DencMode::Prose,
    );
    assert!(
        soft_4k.last().unwrap().payload.ends_with(b"Final line before trailing EOF spaces.\r\n    "),
        "EOF trailing whitespace must remain attached to final record without spawning an orphan"
    );
}
