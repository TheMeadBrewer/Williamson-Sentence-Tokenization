// gate7_intake_srp_mode.rs
// Delta v17 — Step 2.2 / Gate 7 Integration & Ledger Regression Suite
//
// Verifies:
//   1. Pre-SRP code bypass on .rs / .py / .c files with heavy literal `\n` escapes (Finding #11)
//   2. SRP-lite determinism, >1 MB chunk boundary carry-over (`\uXXXX` straddling 1,048,576, C3),
//      `first_128_bytes` capture (C4), `--keep-srp`, and automatic `<output>.meta.json` sidecar (Finding #5)
//   3. `--no-srp` raw escape preservation and `--provenance` two-case sidecar contract (Rev 2 #6)
//   4. `PriorPolicy::UseOriginalExtension` keeping `.json` / `.jsonl` / `.ndjson` in `Entropic`
//      under `SRP-lite` even though `.srp.tmp` has `.tmp` extension (Finding #13)
//   5. `PriorPolicy::ForceSampleScan` routing `--srp-text` extracted JSONL prose to `Prose`
//      with `mode_reason: "srp_text_forced_scan"`, plus whole-file malformed fallback (Finding #13)
//   6. Ledger B2, B3 (.txt Python + .txt %PDF binary), B4 (0-byte + high-entropy magic),
//      B5 (.gitignore hidden extension), and F1 (unified 64-bit load_mmap).
//
// Verum Super Omnia

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use delta_v17::intake::{extract_extension, get_file_intake, is_code_extension, load_mmap};
use delta_v17::mode_detector::{detect_mode_with_policy, DencMode, ModeReason, PriorPolicy};
use delta_v17::srp::{
    apply_srp_v17, cleanup_srp_temp, sha256_file_streaming, write_provenance_sidecar, SrpMode,
    SrpOptions,
};
use serde_json::Value;

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    dir: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "delta_v17_gate7_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.dir.join(name);
        fs::write(&p, bytes).expect("write temp file");
        p
    }

    fn path_str(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn gate7_code_extension_bypasses_srp_even_with_dense_escapes() {
    let ws = TempWorkspace::new("code_bypass");

    // Heavy literal `\n` density (~15%) that would normally trip detect_srp (>0.5%)
    let code_body = "fn main() { println!(\"alpha\\nbeta\\ngamma\\ndelta\\n\"); }\n".repeat(200);

    for ext in &["rs", "py", "c"] {
        let in_name = format!("heavy_escapes.{}", ext);
        let out_str = ws.path_str(&format!("out_{}.denc", ext));
        let in_path = ws.write(&in_name, code_body.as_bytes());
        let in_str = in_path.to_str().unwrap();

        let intake = get_file_intake(in_str).unwrap();
        assert!(is_code_extension(intake.extension.as_deref()));

        let opts = SrpOptions::default();
        let stats = apply_srp_v17(&intake, &out_str, opts).unwrap();

        assert_eq!(stats.mode, SrpMode::None);
        assert!(stats.bypassed_as_code);
        assert_eq!(stats.escape_sequences_replaced, 0);
        assert!(stats.temp_path.is_none());

        let decision =
            detect_mode_with_policy(in_str, stats.prior_policy(&intake), false).unwrap();
        assert_eq!(decision.mode, DencMode::Code);
        assert_eq!(decision.reason, ModeReason::ExtensionPrior);

        // Default: no sidecar written when SRP did not modify bytes
        let sidecar =
            write_provenance_sidecar(&out_str, &intake, &stats, decision, opts).unwrap();
        assert!(sidecar.is_none());
    }
}

#[test]
fn gate7_srp_lite_determinism_boundary_carryover_keep_srp_and_sidecar() {
    let ws = TempWorkspace::new("srp_lite_det");

    // Build a >1 MB buffer with natural ~75-byte prose sentences (~1.3% `\n` escape density > 0.5%)
    // where a 6-byte `\u2019` escape straddles byte 1,048,576 (1 MB) to exercise Ledger C3 carry-over,
    // C1 heap buffer, and C4 first_128_bytes length check.
    let prefix_unit = b"The morning sun rose quietly over the Blue Ridge mountains and warmed the valley.\\nClear mountain streams sparkled brightly under the early autumn sky.\\n";
    let mut raw = Vec::with_capacity(1_100_000);
    while raw.len() + prefix_unit.len() < 1_048_573 {
        raw.extend_from_slice(prefix_unit);
    }
    while raw.len() < 1_048_570 {
        raw.push(b'A');
    }
    // `don` lands at 1,048,570..1,048,573; `\u2019` spans 1,048,573..1,048,579 (straddling 1,048,576 = 1 MB)
    raw.extend_from_slice(b"don\\u2019t stop reading when the sentence crosses a megabyte boundary.\\n");

    let in_path = ws.write("escaped_corpus.txt", &raw);
    let in_str = in_path.to_str().unwrap();
    let intake = get_file_intake(in_str).unwrap();

    // Run 1: with --keep-srp
    let out1 = ws.path_str("run1.denc");
    let opts1 = SrpOptions {
        keep_srp: true,
        ..Default::default()
    };
    let stats1 = apply_srp_v17(&intake, &out1, opts1).unwrap();
    assert_eq!(stats1.mode, SrpMode::Lite);
    assert!(stats1.escape_sequences_replaced > 10_000);
    assert_eq!(stats1.first_128_bytes.chars().count(), 128);

    let tmp1 = stats1.temp_path.as_ref().unwrap().clone();
    assert!(PathBuf::from(&tmp1).exists());
    let (disk_len1, disk_sha1) = sha256_file_streaming(&tmp1).unwrap();
    assert_eq!(disk_len1, stats1.encoded_target_bytes);
    assert_eq!(Some(disk_sha1.clone()), stats1.encoded_target_sha256);

    // Verify straddling `\u2019` became exact UTF-8 curly apostrophe `don’t`
    let restored_bytes1 = fs::read(&tmp1).unwrap();
    let needle = "don’t stop reading when the sentence crosses a megabyte boundary.\n".as_bytes();
    assert!(restored_bytes1.windows(needle.len()).any(|w| w == needle));

    // --keep-srp must keep `.srp.tmp` alive through cleanup_srp_temp
    cleanup_srp_temp(&stats1, opts1);
    assert!(PathBuf::from(&tmp1).exists());

    // Run 2: default cleanup (keep_srp = false) -> byte & SHA-256 determinism
    let out2 = ws.path_str("run2.denc");
    let opts2 = SrpOptions::default();
    let stats2 = apply_srp_v17(&intake, &out2, opts2).unwrap();
    assert_eq!(stats2.encoded_target_bytes, stats1.encoded_target_bytes);
    assert_eq!(stats2.encoded_target_sha256, stats1.encoded_target_sha256);

    let tmp2 = stats2.temp_path.as_ref().unwrap().clone();
    let decision = detect_mode_with_policy(&tmp2, stats2.prior_policy(&intake), false).unwrap();
    assert_eq!(decision.mode, DencMode::Prose);
    assert_eq!(decision.reason, ModeReason::SampleScan);

    // Sidecar is written automatically because SRP-lite modified bytes
    let meta_path = write_provenance_sidecar(&out2, &intake, &stats2, decision, opts2)
        .unwrap()
        .expect("sidecar must be written when SRP-lite fires");
    let meta_val: Value = serde_json::from_str(&fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!(meta_val["srp_mode"], "lite");
    assert_eq!(meta_val["original_extension"], "txt");
    assert_eq!(meta_val["original_bytes"], raw.len() as u64);
    assert_eq!(meta_val["encoded_target_bytes"], disk_len1);
    assert_eq!(meta_val["encoded_target_sha256"], disk_sha1);
    assert_eq!(meta_val["chosen_mode"], "prose");
    assert_eq!(meta_val["mode_reason"], "sample_scan");

    // Default cleanup deletes `.srp.tmp`
    cleanup_srp_temp(&stats2, opts2);
    assert!(!PathBuf::from(&tmp2).exists());
}

#[test]
fn gate7_no_srp_and_provenance_flag_semantics() {
    let ws = TempWorkspace::new("no_srp_prov");
    let raw = b"Line one.\\nLine two.\\nLine three.\\n".repeat(100);
    let in_path = ws.write("raw_escaped.txt", &raw);
    let in_str = in_path.to_str().unwrap();
    let intake = get_file_intake(in_str).unwrap();

    // Case A: --no-srp without --provenance -> passthrough, no sidecar
    let out_a = ws.path_str("a.denc");
    let opts_a = SrpOptions {
        no_srp: true,
        ..Default::default()
    };
    let stats_a = apply_srp_v17(&intake, &out_a, opts_a).unwrap();
    assert_eq!(stats_a.mode, SrpMode::None);
    assert!(stats_a.temp_path.is_none());
    let dec_a = detect_mode_with_policy(in_str, stats_a.prior_policy(&intake), false).unwrap();
    assert!(write_provenance_sidecar(&out_a, &intake, &stats_a, dec_a, opts_a)
        .unwrap()
        .is_none());

    // Case B: --no-srp WITH --provenance -> sidecar forced with srp_mode="none" and raw SHA-256
    let out_b = ws.path_str("b.denc");
    let opts_b = SrpOptions {
        no_srp: true,
        provenance: true,
        ..Default::default()
    };
    let stats_b = apply_srp_v17(&intake, &out_b, opts_b).unwrap();
    let (_, expected_sha) = sha256_file_streaming(in_str).unwrap();
    assert_eq!(stats_b.encoded_target_sha256.as_deref(), Some(expected_sha.as_str()));

    let meta_b = write_provenance_sidecar(&out_b, &intake, &stats_b, dec_a, opts_b)
        .unwrap()
        .expect("sidecar must be forced by --provenance");
    let val_b: Value = serde_json::from_str(&fs::read_to_string(&meta_b).unwrap()).unwrap();
    assert_eq!(val_b["srp_mode"], "none");
    assert_eq!(val_b["escape_sequences_replaced"], 0);
    assert_eq!(val_b["original_bytes"], val_b["encoded_target_bytes"]);
    assert_eq!(val_b["encoded_target_sha256"], expected_sha);
}

#[test]
fn gate7_finding13_srp_lite_json_stays_entropic_while_srp_text_scans_to_prose() {
    let ws = TempWorkspace::new("finding13");

    let jsonl_line = "{\"text\": \"The morning sun rose quietly over the Blue Ridge mountains. Birds began to sing across the valley as the mist cleared! Every stream sparkled in the early light.\"}\n";
    let body = jsonl_line.repeat(200);
    let in_path = ws.write("corpus.jsonl", body.as_bytes());
    let in_str = in_path.to_str().unwrap();
    let intake = get_file_intake(in_str).unwrap();

    // 1. Under SRP-lite (or None), original `.jsonl` extension keeps mode in Entropic
    let out_lite = ws.path_str("lite.denc");
    let opts_lite = SrpOptions::default();
    let stats_lite = apply_srp_v17(&intake, &out_lite, opts_lite).unwrap();
    let target_lite = stats_lite.temp_path.as_deref().unwrap_or(in_str);
    let dec_lite =
        detect_mode_with_policy(target_lite, stats_lite.prior_policy(&intake), false).unwrap();
    assert_eq!(dec_lite.mode, DencMode::Entropic);
    assert_eq!(dec_lite.reason, ModeReason::ExtensionPrior);
    cleanup_srp_temp(&stats_lite, opts_lite);

    // 2. Under --srp-text, JSON scaffolding is stripped and PriorPolicy::ForceSampleScan routes to Prose
    let out_text = ws.path_str("text.denc");
    let opts_text = SrpOptions {
        srp_text: true,
        ..Default::default()
    };
    let stats_text = apply_srp_v17(&intake, &out_text, opts_text).unwrap();
    assert_eq!(stats_text.mode, SrpMode::Text);
    let target_text = stats_text.temp_path.as_deref().unwrap();
    let dec_text =
        detect_mode_with_policy(target_text, stats_text.prior_policy(&intake), false).unwrap();
    assert_eq!(dec_text.mode, DencMode::Prose);
    assert_eq!(dec_text.reason, ModeReason::SrpTextForcedScan);
    cleanup_srp_temp(&stats_text, opts_text);

    // 3. Whole-file malformed JSONL under --srp-text falls back cleanly to SrpMode::None
    let bad_path = ws.write("not_json.jsonl", b"not json line 1\nnot json line 2\n");
    let bad_intake = get_file_intake(bad_path.to_str().unwrap()).unwrap();
    let out_bad = ws.path_str("bad.denc");
    let stats_bad = apply_srp_v17(&bad_intake, &out_bad, opts_text).unwrap();
    assert_eq!(stats_bad.mode, SrpMode::None);
    assert!(stats_bad.temp_path.is_none());
}

#[test]
fn gate7_ledger_b2_b3_b4_b5_f1_regressions() {
    let ws = TempWorkspace::new("ledger_b_f");

    // B5: Hidden file extension extraction
    assert_eq!(extract_extension(".gitignore").as_deref(), Some("gitignore"));
    let gitignore_path = ws.write(".gitignore", b"target/\n*.tmp\n*.denc\n");
    let gi_intake = get_file_intake(gitignore_path.to_str().unwrap()).unwrap();
    assert_eq!(gi_intake.extension.as_deref(), Some("gitignore"));

    // B3: Python code saved with `.txt` extension MUST scan and override to Code (never assume Prose)
    let py_code = "def compute(x, y):\n    if (x > y) and (y != 0):\n        return [x * 2, y + 1, {\"k\": x}]\n"
        .repeat(300);
    let py_txt = ws.write("python_codeparrot_sample.txt", py_code.as_bytes());
    let py_intake = get_file_intake(py_txt.to_str().unwrap()).unwrap();
    let py_dec = detect_mode_with_policy(
        py_txt.to_str().unwrap(),
        PriorPolicy::UseOriginalExtension(py_intake.extension.as_deref()),
        false,
    )
    .unwrap();
    assert_eq!(py_dec.mode, DencMode::Code);
    assert_eq!(py_dec.reason, ModeReason::SampleScan);

    // B3 + B4: Binary PDF stream saved with `.txt` extension (`eric_edu_full.txt` discovery) -> Entropic
    let mut pdf_bytes = b"%PDF-1.6\n%\xE2\xE3\xCF\xD3\n16180 0 obj\n<< /Filter /FlateDecode >>\nstream\n".to_vec();
    pdf_bytes.extend((0..4096u32).map(|i| ((i * 73 + 19) & 0xFF) as u8));
    let pdf_txt = ws.write("disguised_pdf.txt", &pdf_bytes);
    let pdf_intake = get_file_intake(pdf_txt.to_str().unwrap()).unwrap();
    let pdf_dec = detect_mode_with_policy(
        pdf_txt.to_str().unwrap(),
        PriorPolicy::UseOriginalExtension(pdf_intake.extension.as_deref()),
        false,
    )
    .unwrap();
    assert_eq!(pdf_dec.mode, DencMode::Entropic);

    // B4: Zero-byte file -> Entropic with ModeReason::ZeroByte
    let empty = ws.write("empty.md", b"");
    let empty_dec = detect_mode_with_policy(
        empty.to_str().unwrap(),
        PriorPolicy::UseOriginalExtension(Some("md")),
        false,
    )
    .unwrap();
    assert_eq!(empty_dec.mode, DencMode::Entropic);
    assert_eq!(empty_dec.reason, ModeReason::ZeroByte);

    // F1: Unified 64-bit load_mmap maps exact bytes cleanly
    let mapped = load_mmap(py_txt.to_str().unwrap()).unwrap();
    assert_eq!(&mapped[..], py_code.as_bytes());
}
