// calibrate_mode_signals.rs
// Delta v17 — Live `mode_detector::score_window` & `detect_mode_with_policy` Verifier
//
// Calls `delta_v17::mode_detector::{compute_sample_offsets, read_snapped_window, score_window,
// detect_mode_with_policy}` DIRECTLY with zero duplicated scoring rules across all 16 real
// corpus files + the KJV verse-numbered unit-test block (17 targets total).
//
// Prints every individual sampled window's live telemetry — including separate `call`, `dot`,
// and `weld` (`call + dot`) columns and unified `eosWS` — plus `m.vote`, the 5-window majority,
// and the live end-to-end `detect_mode_with_policy` result.
//
// Verum Super Omnia

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use delta_v17::intake::get_file_intake;
use delta_v17::mode_detector::{
    compute_sample_offsets, detect_mode_with_policy, read_snapped_window, score_window, DencMode,
    PriorPolicy, WindowMeasurement,
};

const WINDOW_SIZE: usize = 2_000_000;

fn short_mode(m: DencMode) -> &'static str {
    match m {
        DencMode::Prose => "Prose",
        DencMode::Code => "Code",
        DencMode::Entropic => "Entrop",
    }
}

fn tally_majority(rows: &[WindowMeasurement]) -> &'static str {
    let mut p = 0usize;
    let mut c = 0usize;
    let mut e = 0usize;
    for r in rows {
        match r.vote {
            DencMode::Prose => p += 1,
            DencMode::Code => c += 1,
            DencMode::Entropic => e += 1,
        }
    }
    let req = if rows.len() == 1 { 1 } else { 3 };
    if p >= req {
        "PROSE"
    } else if c >= req {
        "CODE"
    } else if e >= req {
        "ENTROPIC"
    } else {
        "SPLIT_STOP"
    }
}

fn print_target(
    group: &str,
    name: &str,
    file_len: u64,
    rows: &[WindowMeasurement],
    live_e2e: &str,
) {
    let maj = tally_majority(rows);
    let total = rows.len();

    for r in rows {
        let off_pct = (r.byte_offset as f64 * 100.0) / (file_len.max(1) as f64);
        println!(
            "{:<7} | {:<28} | {}/{} {:>4.0}% | {:>4.1}% {:>5.1}% | {:>7.1} {:>5.1}% | {:>6.2} {:>5.0} | {:>5.1}% {:>5.1} | {:>5.1} {:>5.1} {:>5.1} {:>5.1} | {:<6}",
            group,
            name,
            r.index + 1,
            total,
            off_pct,
            r.ctrl_pct,
            r.jsonl_pct,
            r.mean_line_len,
            r.rule_a_pct,
            r.eos_ws_kb,
            r.est_sent_ws,
            r.code_eol_pct,
            r.code_ops_kb,
            r.call_idx_kb,
            r.dot_arrow_kb,
            r.weld_kb,
            r.ident_underscore_kb,
            short_mode(r.vote),
        );
    }
    println!(
        "        └─ LIVE DETECTOR ({} win)       | Window Majority -> {:<10} | detect_mode_with_policy -> {}",
        total, maj, live_e2e
    );
    println!("--------------------------------------------------------------------------------------------------------------------------------------------------------------------");
}

fn inspect_file(group: &str, path_str: &str) {
    let path = Path::new(path_str);
    if !path.exists() {
        println!(
            "{:<7} | {:<28} | [SKIPPED — path not found: {}]",
            group, path_str, path_str
        );
        return;
    }
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let intake = get_file_intake(path_str).expect("intake failed");
    if intake.file_size == 0 {
        return;
    }

    let mut file = File::open(path).expect("open failed");
    let mut head64 = [0u8; 64];
    let head_n = file.read(&mut head64).unwrap();
    let offsets = compute_sample_offsets(intake.file_size, &head64[..head_n]);

    let mut rows = Vec::with_capacity(offsets.len());
    for (i, &off) in offsets.iter().enumerate() {
        let (actual_off, buf) = if offsets.len() == 1 {
            file.seek(SeekFrom::Start(0)).unwrap();
            let mut b = Vec::with_capacity(intake.file_size as usize);
            file.read_to_end(&mut b).unwrap();
            (0u64, b)
        } else {
            read_snapped_window(&mut file, off, WINDOW_SIZE).expect("snapped window read failed")
        };
        rows.push(score_window(i, actual_off, &buf));
    }

    let live_res = detect_mode_with_policy(
        path_str,
        PriorPolicy::UseOriginalExtension(intake.extension.as_deref()),
        false,
    );
    let live_e2e = match live_res {
        Ok(dec) => format!("{:?} ({})", dec.mode, dec.reason.as_str()),
        Err(_) => "ERR: SPLIT_VOTE_STOP".to_string(),
    };

    print_target(group, &name, intake.file_size, &rows, &live_e2e);
}

fn main() {
    let t0 = Instant::now();
    let root = r"TrainingCorpus";

    let targets: &[(&str, String)] = &[
        // Clean Prose + Real KJV (`pg10.txt`)
        ("PROSE", format!(r"{}\gutenberg_raw_hardwrapped.txt", root)),
        ("PROSE", r"txt-files.tar\txt-files\cache\epub\10\pg10.txt".to_string()),
        ("PROSE", format!(r"{}\gutenberg_full.txt", root)),
        ("PROSE", format!(r"{}\wikitext103_full.txt", root)),
        ("PROSE", format!(r"{}\wikipedia_full.txt", root)),
        ("PROSE", format!(r"{}\smollm_cosmopedia-v2.txt", root)),
        // Clean Code
        ("CODE", format!(r"{}\python_codeparrot.txt", root)),
        ("CODE", format!(r"{}\go_combined.txt", root)),
        ("CODE", format!(r"{}\rust_combined.txt", root)),
        ("CODE", format!(r"{}\linux_combined.txt", root)),
        ("CODE", format!(r"{}\code_corpus_combined.txt", root)),
        // Disguised Binary PDF, Raw JSONL, Mixed Pile, Conversations
        ("BIN/PDF", format!(r"{}\eric_edu_full.txt", root)),
        ("JSONL", format!(r"{}\crawl_chunk_01.txt", root)),
        ("MIX/WEB", format!(r"{}\pile_1gb.txt", root)),
        ("CONV", format!(r"{}\conversations_claude.txt", root)),
        ("CONV", format!(r"{}\conversations_aspects.txt", root)),
    ];

    println!("====================================================================================================================================================================");
    println!("DELTA V17 — LIVE `mode_detector::score_window` VERIFICATION ACROSS 17 TARGETS (Unified `eos_ws_kb`, `weld_kb < 2.0` Prose, Separate `call`/`dot`/`weld`)");
    println!("Columns: Win Off% | ctrl% jsonl% | LL RuleA% | eosWS sentB | eol% ops/K | call dot weld u_sc | VOTE");
    println!("====================================================================================================================================================================");
    println!(
        "{:<7} | {:<28} | {:<9} | {:>5} {:>6} | {:>7} {:>6} | {:>6} {:>5} | {:>6} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:<6}",
        "GROUP", "CORPUS", "WIN  OFF%", "ctrl%", "jsonl%", "LL", "RuleA%", "eosWS", "sentB", "eol%", "ops/K", "call", "dot", "weld", "u_sc", "VOTE"
    );
    println!("--------------------------------------------------------------------------------------------------------------------------------------------------------------------");

    for (grp, p) in targets {
        inspect_file(grp, p);
    }

    // Exact KJV verse-numbered unit-test block
    let kjv_unit = "\
1:1 In the beginning God created the heaven and the earth.\r\n\r\n\
1:2 And the earth was without form, and void; and darkness was upon\r\n\
the face of the deep. And the Spirit of God moved upon the face of the\r\n\
waters.\r\n\r\n\
1:3 And God said, Let there be light: and there was light.\r\n\r\n\
1:4 And God saw the light, that it was good: and God divided the light\r\n\
from the darkness.\r\n\r\n\
1:5 And God called the light Day, and the darkness he called Night.\r\n\
And the evening and the morning were the first day.\r\n\r\n\
1:6 And God said, Let there be a firmament in the midst of the waters,\r\n\
and let it divide the waters from the waters.\r\n\r\n"
        .repeat(40);
    let kjv_bytes = kjv_unit.as_bytes();
    let kjv_row = score_window(0, 0, kjv_bytes);
    let kjv_e2e = format!("{:?} (score_window)", kjv_row.vote);
    print_target(
        "UNIT",
        "kjv_verse_numbered_test",
        kjv_bytes.len() as u64,
        &[kjv_row],
        &kjv_e2e,
    );

    println!(
        "Completed live 17-target verification in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
}
