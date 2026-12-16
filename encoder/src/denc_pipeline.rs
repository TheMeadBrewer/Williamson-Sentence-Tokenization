// denc_pipeline.rs
// Ring Buffer DENC Encoder Pipeline
// Delta v17 — Williamson Sentence Tokenization (WST)
//
// Closes Decisions 2 & 3, Findings #1, #4B, #4C, #13, #15, Claude 171a #3 & #5,
// Claude 172 Multi-Window Split-Vote Stop / `--mode` Override, and preserves Ledger A6, C5, C7, C8, F1:
//   - Unified `FileIntake` -> `apply_srp_v17` -> post-SRP encode timer (C5) ->
//     `mode_override` (`ModeReason::CliOverride`) or `detect_mode_with_policy` ->
//     unified 64-bit `load_mmap` (F1).
//   - On a 5-window split vote (< 3 of 5 majority), cleans up any `.srp.tmp` and halts
//     cleanly with an explicit operator error requiring `--mode prose|code|entropic`.
//   - Reader thread snaps Prose seams in `O(1)` 4 KB page touches via
//     `find_prior_invariant_prose_seam_in_window` (calling `try_prose_boundary_at` under both
//     priors), falling back to reader-side `compute_prose_wrap_prior` + `find_prose_seam_in_window`
//     (counted in `seam_fallbacks`) only when no prior-invariant boundary exists in the 4 KB seam.
//     Workers resolve `ProseWrapPrior` in parallel (`Queue Depth = 8` concurrent NVMe page faults)
//     over the exact pre-snap `[chunk_start .. chunk_start + pre_snap_len]` window via the single
//     shared `compute_prose_wrap_prior` function.
//   - Bounded `+seam_lookahead` natural seam snapping (`4,096B` default, preventing
//     Finding #4C whole-file collapse) with UTF-8-safe `C = 1` fallback and atomic CRLF guard.
//   - Bidirectional `ReadyChunk` seam contract (`wrap_prior`, `incoming_delta`,
//     `outgoing_c_flag`, `is_file_eof`) keeping workers 100% stateless across slots
//     so `encode(workers = 1) == encode(workers = 8)` bit-for-bit on payloads and tags (C8).
//   - Multi-part `ForcedSplit` chain tags (`[delta=origin, C=1] -> [delta=0, C=1] -> [delta=0, C=0]`)
//     via `compute_delta_v17` (Finding #15, Ledger B9).
//   - Zero per-token heap allocations inside worker hot loops; pre-allocated `CachePadded`
//     64-slot ring buffer (~128 MB flat RAM footprint).
//
// Verum Super Omnia

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

use crossbeam::queue::ArrayQueue;
use crossbeam_utils::{Backoff, CachePadded};
use memchr::memchr;

use crate::compute_delta::compute_delta_v17;
use crate::helpers::find_safe_utf8_cut_backward;
use crate::intake::{get_file_intake, load_mmap};
use crate::mode_detector::{
    detect_mode_with_policy, DencMode as Mode, ModeDecision, ModeReason,
};
use crate::record_writer::RecordWriter;
use crate::scanner::{
    compute_prose_wrap_prior, find_prior_invariant_prose_seam_in_window, find_prose_seam_in_window,
    scan_next_unit_in_chunk, BoundaryType, ProseWrapPrior, ScanResult,
};
use crate::srp::{
    apply_srp_v17, cleanup_srp_temp, print_srp_report, write_provenance_sidecar_with_config,
    SrpMode, SrpOptions,
};

// ============================================================================
// Constants & Configuration
// ============================================================================

pub const CHUNK_SIZE: usize = 2 * 1024 * 1024;
pub const SEAM_LOOKAHEAD: usize = 4096; // Provisional — to be settled by tests
pub const NUM_WORKERS: usize = 8;       // Ledger C7: 8 workers, never 30
pub const BUFFER_SIZE: usize = 64;
pub const ENCODE_BUF_INIT: usize = 2 * 1024 * 1024;

const EMPTY: u8 = 0;
const ENCODING: u8 = 1;
const READY: u8 = 2;

/// Parameterized V17 pipeline configuration (Claude 171a #3 + Claude 172 `--mode` override).
#[derive(Debug, Clone, Copy)]
pub struct PipelineConfig {
    pub num_workers: usize,
    pub chunk_size: usize,
    pub seam_lookahead: usize,
    pub srp_opts: SrpOptions,
    pub mode_override: Option<Mode>,
    pub verbose: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            num_workers: NUM_WORKERS,
            chunk_size: CHUNK_SIZE,
            seam_lookahead: SEAM_LOOKAHEAD,
            srp_opts: SrpOptions::default(),
            mode_override: None,
            verbose: false,
        }
    }
}

/// Summary returned by `encode_pipeline_with_config` for deterministic audit & testing.
#[derive(Debug, Clone)]
pub struct EncodeReport {
    pub mode_decision: ModeDecision,
    pub srp_mode: SrpMode,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub total_chunks: u64,
    pub seam_fallbacks: u64,
    pub total_tokens: u64,
    pub elapsed_secs: f64,
    pub sidecar_path: Option<String>,
}

// ============================================================================
// Ring-Buffer Types (Ledger C8)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ReadyChunk {
    pub seq_id: u64,
    pub input_offset: usize,
    pub input_len: usize,
    pub pre_snap_len: usize,
    pub wrap_prior: Option<ProseWrapPrior>,
    pub incoming_delta: u8,
    pub outgoing_c_flag: bool,
    pub is_file_eof: bool,
}

struct Slot {
    state: CachePadded<AtomicU8>,
    data: std::cell::UnsafeCell<Vec<u8>>,
}

unsafe impl Sync for Slot {}

struct CircularBuffer {
    slots: Vec<Slot>,
}

impl CircularBuffer {
    fn new(size: usize, slot_capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(size);
        for _ in 0..size {
            slots.push(Slot {
                state: CachePadded::new(AtomicU8::new(EMPTY)),
                data: std::cell::UnsafeCell::new(Vec::with_capacity(slot_capacity)),
            });
        }
        CircularBuffer { slots }
    }
}

// ============================================================================
// Reader Seam Computation (4 KB Prior-Invariant Fast Path + Counted Fallback)
// ============================================================================

struct SeamSnap {
    chunk_end: usize,
    pre_snap_len: usize,
    wrap_prior: Option<ProseWrapPrior>,
    used_fallback: bool,
    outgoing_c_flag: bool,
    next_incoming_delta: u8,
    is_file_eof: bool,
}

fn compute_next_chunk_seam(
    mmap: &[u8],
    chunk_start: usize,
    mode: Mode,
    chunk_size: usize,
    seam_lookahead: usize,
) -> SeamSnap {
    let mmap_len = mmap.len();
    let pre_snap_end = (chunk_start + chunk_size).min(mmap_len);
    let pre_snap_len = pre_snap_end - chunk_start;

    // If pre-snap window already reaches EOF, no seam search needed; delegate Prose
    // `wrap_prior` classification to the worker so the reader touches zero pages here.
    if pre_snap_end >= mmap_len {
        return SeamSnap {
            chunk_end: mmap_len,
            pre_snap_len,
            wrap_prior: if mode == Mode::Prose {
                None
            } else {
                Some(ProseWrapPrior::SoftWrapped)
            },
            used_fallback: false,
            outgoing_c_flag: false,
            next_incoming_delta: 0,
            is_file_eof: true,
        };
    }

    let look_end = (pre_snap_end + seam_lookahead).min(mmap_len);
    let mut resolved_prior: Option<ProseWrapPrior> = if mode == Mode::Prose {
        None
    } else {
        Some(ProseWrapPrior::SoftWrapped)
    };
    let mut used_fallback = false;

    // Search `[pre_snap_end .. look_end)` for the first natural mode boundary.
    match mode {
        Mode::Prose => {
            // Fast path (`O(1)` 4 KB page touch): snap on the first boundary in `[pre_snap_end .. look_end)`
            // where `try_prose_boundary_at` agrees identically under `SoftWrapped` and `HardWrapped`.
            if let Some((seam_end, next_delta)) =
                find_prior_invariant_prose_seam_in_window(mmap, chunk_start, pre_snap_end, look_end)
            {
                let at_eof = seam_end >= mmap_len;
                return SeamSnap {
                    chunk_end: seam_end.min(mmap_len),
                    pre_snap_len,
                    wrap_prior: None,
                    used_fallback: false,
                    outgoing_c_flag: false,
                    next_incoming_delta: if at_eof { 0 } else { next_delta },
                    is_file_eof: at_eof,
                };
            }

            // Fallback (Guard 2 — counted): no prior-invariant boundary in `[pre_snap_end .. look_end)`.
            // Resolve `ProseWrapPrior` on the exact pre-snap window and search under that prior.
            used_fallback = true;
            let prior = compute_prose_wrap_prior(&mmap[chunk_start..pre_snap_end]);
            resolved_prior = Some(prior);

            if let Some((seam_end, next_delta)) =
                find_prose_seam_in_window(mmap, chunk_start, pre_snap_end, look_end, prior)
            {
                let at_eof = seam_end >= mmap_len;
                return SeamSnap {
                    chunk_end: seam_end.min(mmap_len),
                    pre_snap_len,
                    wrap_prior: resolved_prior,
                    used_fallback: true,
                    outgoing_c_flag: false,
                    next_incoming_delta: if at_eof { 0 } else { next_delta },
                    is_file_eof: at_eof,
                };
            }
        }
        Mode::Code | Mode::Entropic => {
            // In both Code and Entropic, every valid newline (`\n` or `\r\n`) ends at `\n`
            // (lone `\r` is never a boundary under Ledger A4).
            if let Some(rel_nl) = memchr(b'\n', &mmap[pre_snap_end..look_end]) {
                let seam_end = pre_snap_end + rel_nl + 1;
                let at_eof = seam_end >= mmap_len;
                return SeamSnap {
                    chunk_end: seam_end,
                    pre_snap_len,
                    wrap_prior: resolved_prior,
                    used_fallback: false,
                    outgoing_c_flag: false,
                    next_incoming_delta: if at_eof { 0 } else { 2 },
                    is_file_eof: at_eof,
                };
            }
        }
    }

    // No natural boundary occurred within `seam_lookahead` bytes.
    // If `look_end` reached true file EOF, end the final chunk naturally at `mmap_len`.
    if look_end >= mmap_len {
        return SeamSnap {
            chunk_end: mmap_len,
            pre_snap_len,
            wrap_prior: resolved_prior,
            used_fallback,
            outgoing_c_flag: false,
            next_incoming_delta: 0,
            is_file_eof: true,
        };
    }

    // Otherwise, emit a bounded UTF-8-safe `C = 1` forced seam (Closes Finding #4C).
    let mut cut = find_safe_utf8_cut_backward(mmap, look_end, pre_snap_end);
    if cut <= chunk_start {
        cut = look_end;
    }
    // Keep `\r\n` atomic if `cut` landed immediately after `\r` with `\n` at `mmap[cut]`.
    if cut > chunk_start + 1 && mmap[cut - 1] == b'\r' && cut < mmap_len && mmap[cut] == b'\n' {
        cut -= 1;
    }

    SeamSnap {
        chunk_end: cut,
        pre_snap_len,
        wrap_prior: resolved_prior,
        used_fallback,
        outgoing_c_flag: true,
        next_incoming_delta: 0,
        is_file_eof: false,
    }
}

// ============================================================================
// Stateless Worker Loop (Zero Per-Token Allocations — Ledger C8)
// ============================================================================

fn worker_loop(
    mmap: &[u8],
    mode: Mode,
    queue: &ArrayQueue<ReadyChunk>,
    buffer: &CircularBuffer,
    reader_done: &AtomicBool,
    total_tokens: &AtomicU64,
) {
    let backoff = Backoff::new();
    let type_code: u8 = match mode {
        Mode::Prose => 0,
        Mode::Code => 1,
        Mode::Entropic => 2,
    };

    let mut units: Vec<ScanResult> = Vec::with_capacity(4096);

    loop {
        match queue.pop() {
            Some(chunk) => {
                let slot_idx = (chunk.seq_id as usize) % BUFFER_SIZE;
                let slot = &buffer.slots[slot_idx];

                while slot.state.load(Ordering::Acquire) != EMPTY {
                    backoff.snooze();
                }
                backoff.reset();

                slot.state.store(ENCODING, Ordering::Release);

                let chunk_start = chunk.input_offset;
                let chunk_end = chunk.input_offset + chunk.input_len;

                // Parallel `Queue Depth = 8` `ProseWrapPrior` resolution over the exact §2.1
                // pre-snap `[chunk_start .. chunk_start + pre_snap_len]` window when deferred by reader.
                let wrap_prior = match chunk.wrap_prior {
                    Some(prior) => prior,
                    None => {
                        if mode == Mode::Prose {
                            compute_prose_wrap_prior(
                                &mmap[chunk_start..chunk_start + chunk.pre_snap_len],
                            )
                        } else {
                            ProseWrapPrior::SoftWrapped
                        }
                    }
                };

                let buf = unsafe { &mut *slot.data.get() };
                buf.clear();
                units.clear();

                // Phase 1: Scan all units in `[chunk_start .. chunk_end]` with full read-only
                // `mmap` lookahead visibility across chunk seams (S004 Trap B).
                let mut pos = chunk_start;
                while pos < chunk_end {
                    let res = scan_next_unit_in_chunk(
                        mmap,
                        pos,
                        chunk_end,
                        mode,
                        wrap_prior,
                    );
                    debug_assert!(
                        res.next_pos > pos,
                        "scanner failed to advance at offset {}",
                        pos
                    );
                    pos = res.next_pos;
                    units.push(res);
                }

                total_tokens.fetch_add(units.len() as u64, Ordering::Relaxed);

                // Phase 2: Encode units into pre-allocated slot buffer using V17 Delta Lattice
                let num_units = units.len();
                let mut prev_was_cont = false;
                let mut prev_was_structural_break = false;

                for (idx, res) in units.iter().enumerate() {
                    let is_last_in_chunk = idx + 1 == num_units;

                    // Internal forced splits carry `C = 1`; the final record of a chunk also
                    // carries `C = 1` (`newline_type = 0`) when the reader cut a forced seam.
                    let is_cont = res.boundary_type == BoundaryType::ForcedSplit
                        || (is_last_in_chunk && chunk.outgoing_c_flag);
                    let c_flag: u8 = if is_cont { 1 } else { 0 };
                    let nl_type: u8 = if is_cont { 0 } else { res.newline_type };

                    let delta = compute_delta_v17(
                        idx,
                        chunk.incoming_delta,
                        prev_was_cont,
                        prev_was_structural_break,
                    );

                    prev_was_cont = is_cont;
                    prev_was_structural_break = !is_cont
                        && (nl_type != 0 || res.boundary_type == BoundaryType::ParagraphBreak);

                    let tag = (type_code << 5) | (delta << 3) | (nl_type << 1) | c_flag;
                    buf.push(tag);

                    // Base-128 varint payload length
                    let mut len = (res.end - res.start) as u64;
                    loop {
                        let mut byte = (len & 0x7F) as u8;
                        len >>= 7;
                        if len != 0 {
                            byte |= 0x80;
                        }
                        buf.push(byte);
                        if len == 0 {
                            break;
                        }
                    }

                    buf.extend_from_slice(&mmap[res.start..res.end]);
                }

                slot.state.store(READY, Ordering::Release);
            }
            None => {
                if reader_done.load(Ordering::Acquire) && queue.is_empty() {
                    break;
                }
                backoff.snooze();
            }
        }
    }
}

// ============================================================================
// Committer Loop — Batched Sequential Writes (Ledger A6, C8)
// ============================================================================

fn committer_loop(
    buffer: &CircularBuffer,
    output_path: &str,
    total_chunks: &AtomicU64,
    reader_done: &AtomicBool,
) -> u64 {
    let mut writer =
        RecordWriter::new(output_path, 4 * 1024 * 1024).expect("[committer] Failed to open RecordWriter");
    let mut next_id = 0u64;
    // Header (`DENC\x01\x00`) is 6 bytes + final sentinel (`\xE0`) is 1 byte = 7 container framing bytes
    let mut total_written = 6u64;
    let backoff = Backoff::new();

    loop {
        let done = reader_done.load(Ordering::Acquire);
        let tc = total_chunks.load(Ordering::Acquire);
        if done && next_id >= tc {
            break;
        }

        let slot_idx = (next_id as usize) % BUFFER_SIZE;
        let slot = &buffer.slots[slot_idx];

        loop {
            if slot.state.load(Ordering::Acquire) == READY {
                break;
            }
            let done_now = reader_done.load(Ordering::Acquire);
            let tc_now = total_chunks.load(Ordering::Acquire);
            if done_now && next_id >= tc_now {
                writer
                    .finish()
                    .expect("[committer] Failed to write sentinel");
                return total_written + 1;
            }
            backoff.snooze();
        }
        backoff.reset();

        let data = unsafe { &*slot.data.get() };
        writer.write_raw(data).expect("[committer] Write failed");
        total_written += data.len() as u64;

        slot.state.store(EMPTY, Ordering::Release);
        next_id += 1;
    }

    writer
        .finish()
        .expect("[committer] Failed to write sentinel");
    total_written + 1
}

// ============================================================================
// Pipeline Entry Points
// ============================================================================

/// Default V16-compatible convenience entry point (8 workers, 2 MB chunks, default SRP).
pub fn encode_pipeline(input_path: &str, output_path: &str, verbose: bool) {
    let cfg = PipelineConfig {
        verbose,
        ..PipelineConfig::default()
    };
    let _ = encode_pipeline_with_config(input_path, output_path, cfg);
}

/// Fallible V17 parameterized pipeline entry point (returns `Err` cleanly on split-vote stops).
pub fn try_encode_pipeline_with_config(
    input_path: &str,
    output_path: &str,
    config: PipelineConfig,
) -> Result<EncodeReport, String> {
    let num_workers = config.num_workers.max(1);
    let chunk_size = config.chunk_size.max(64);
    let seam_lookahead = config.seam_lookahead.max(16);

    // 1. Unified FileIntake (Finding #7, #11, #13, Ledger B5, F1)
    let intake = get_file_intake(input_path)
        .map_err(|e| format!("[pipeline] Failed to inspect input file: {}", e))?;

    // 2. SRP Execution (Pre-SRP code bypass + streamed SHA-256 — Decision 3, Ledger C1–C4)
    let srp_stats = apply_srp_v17(&intake, output_path, config.srp_opts)
        .map_err(|e| format!("[pipeline] SRP stage failed: {}", e))?;
    if config.verbose {
        print_srp_report(&srp_stats);
    }

    // 3. Encode Throughput Timer starts STRICTLY after SRP (Ledger C5)
    let encode_start = Instant::now();
    let effective_input = srp_stats.temp_path.as_deref().unwrap_or(input_path);

    // 4. Mode Detection (explicit `--mode` CLI override OR 5-window stratified detector)
    let mode_decision = match config.mode_override {
        Some(forced_mode) => {
            if config.verbose {
                eprintln!(
                    "[pipeline] Explicit CLI mode override: {:?}",
                    forced_mode
                );
            }
            ModeDecision {
                mode: forced_mode,
                reason: ModeReason::CliOverride,
            }
        }
        None => match detect_mode_with_policy(
            effective_input,
            srp_stats.prior_policy(&intake),
            config.verbose,
        ) {
            Ok(dec) => dec,
            Err(err) => {
                // Clean up any `.srp.tmp` before propagating the loud split-vote stop!
                cleanup_srp_temp(&srp_stats, config.srp_opts);
                return Err(err);
            }
        },
    };
    let mode = mode_decision.mode;

    // Handle 0-byte empty file cleanly without mapping 0 bytes (Ledger B4)
    if srp_stats.encoded_target_bytes == 0 {
        RecordWriter::new(output_path, 1024)
            .map_err(|e| format!("[pipeline] Failed to create empty DENC: {}", e))?
            .finish()
            .map_err(|e| format!("[pipeline] Failed to finish empty DENC: {}", e))?;
        let elapsed = encode_start.elapsed().as_secs_f64();
        let sidecar_path = write_provenance_sidecar_with_config(
            output_path,
            &intake,
            &srp_stats,
            mode_decision,
            config.srp_opts,
            chunk_size,
            seam_lookahead,
        )
        .map_err(|e| format!("[pipeline] Failed to write provenance sidecar: {}", e))?;
        cleanup_srp_temp(&srp_stats, config.srp_opts);
        if config.verbose {
            eprintln!("[pipeline] Empty input — wrote empty DENC (7 bytes with 0xE0 sentinel).");
        }
        return Ok(EncodeReport {
            mode_decision,
            srp_mode: srp_stats.mode,
            input_bytes: 0,
            output_bytes: 7,
            total_chunks: 0,
            seam_fallbacks: 0,
            total_tokens: 0,
            elapsed_secs: elapsed,
            sidecar_path,
        });
    }

    // 5. Unified 64-bit OS `mmap` (Ledger F1)
    let mmap =
        load_mmap(effective_input).map_err(|e| format!("[pipeline] 64-bit mmap failed: {}", e))?;
    let input_len = mmap.len();

    let total_chunks = AtomicU64::new(0);
    let total_tokens = AtomicU64::new(0);

    if config.verbose {
        eprintln!(
            "[pipeline] input:  {} ({} bytes, {:.2} GB)",
            input_path,
            input_len,
            input_len as f64 / 1e9
        );
        eprintln!("[pipeline] output: {}", output_path);
        eprintln!(
            "[pipeline] mode:   {:?} (reason: {})",
            mode,
            mode_decision.reason.as_str()
        );
        eprintln!(
            "[pipeline] config: chunk={}B, lookahead={}B, workers={}, buffer_slots={}",
            chunk_size, seam_lookahead, num_workers, BUFFER_SIZE
        );
    }

    let slot_init = chunk_size.max(64 * 1024).min(ENCODE_BUF_INIT);
    let buffer = CircularBuffer::new(BUFFER_SIZE, slot_init);
    let queue = ArrayQueue::new(BUFFER_SIZE);
    let reader_done = AtomicBool::new(false);

    let (total_written, token_count, chunks_emitted, fallbacks_emitted, elapsed) =
        crossbeam::thread::scope(|s| {
            let buf_ref = &buffer;
            let tc = &total_chunks;
            let rd_c = &reader_done;
            let committer = s.spawn(move |_| committer_loop(buf_ref, output_path, tc, rd_c));

            for _ in 0..num_workers {
                let mmap_ref = &mmap[..];
                let q = &queue;
                let b = &buffer;
                let rd = &reader_done;
                let tt = &total_tokens;
                s.spawn(move |_| {
                    worker_loop(mmap_ref, mode, q, b, rd, tt);
                });
            }

            // Reader: single sequential authority for chunk seam offsets and bidirectional seam flags
            let mut offset = 0usize;
            let mut seq_id = 0u64;
            let mut seam_fallbacks = 0u64;
            let mut incoming_delta: u8 = 0; // BOF starts at delta = 0
            let reader_backoff = Backoff::new();

            while offset < input_len {
                let snap =
                    compute_next_chunk_seam(&mmap, offset, mode, chunk_size, seam_lookahead);
                if snap.used_fallback {
                    seam_fallbacks += 1;
                }
                let chunk = ReadyChunk {
                    seq_id,
                    input_offset: offset,
                    input_len: snap.chunk_end - offset,
                    pre_snap_len: snap.pre_snap_len,
                    wrap_prior: snap.wrap_prior,
                    incoming_delta,
                    outgoing_c_flag: snap.outgoing_c_flag,
                    is_file_eof: snap.is_file_eof,
                };

                let mut c = chunk;
                loop {
                    match queue.push(c) {
                        Ok(()) => {
                            reader_backoff.reset();
                            break;
                        }
                        Err(returned) => {
                            reader_backoff.snooze();
                            c = returned;
                        }
                    }
                }

                offset = snap.chunk_end;
                incoming_delta = snap.next_incoming_delta;
                seq_id += 1;
            }

            // Publish `total_chunks` BEFORE setting `reader_done` with Release ordering
            total_chunks.store(seq_id, Ordering::Release);
            reader_done.store(true, Ordering::Release);

            let written = committer.join().expect("[pipeline] Committer panicked");
            let tokens = total_tokens.load(Ordering::Acquire);
            let secs = encode_start.elapsed().as_secs_f64();

            if config.verbose {
                let input_gb = input_len as f64 / 1e9;
                let bytes_per_token = if tokens > 0 {
                    input_len as f64 / tokens as f64
                } else {
                    0.0
                };
                let tokens_per_kb = if input_len > 0 {
                    tokens as f64 / (input_len as f64 / 1024.0)
                } else {
                    0.0
                };
                let fallback_pct = if seq_id > 0 {
                    (seam_fallbacks as f64 / seq_id as f64) * 100.0
                } else {
                    0.0
                };
                eprintln!();
                eprintln!("[pipeline] === ENCODE COMPLETE ===");
                eprintln!("[pipeline] time:           {:.3}s", secs);
                eprintln!(
                    "[pipeline] input:          {} bytes ({:.2} GB)",
                    input_len, input_gb
                );
                eprintln!("[pipeline] output:         {} bytes", written);
                eprintln!(
                    "[pipeline] ratio:          {:.4}x",
                    written as f64 / input_len as f64
                );
                eprintln!(
                    "[pipeline] throughput:     {:.2} GB/s",
                    if secs > 0.0 { input_gb / secs } else { 0.0 }
                );
                eprintln!("[pipeline] chunks:         {}", seq_id);
                eprintln!(
                    "[pipeline] seam_fallbacks: {} / {} ({:.4}%)",
                    seam_fallbacks, seq_id, fallback_pct
                );
                eprintln!("[pipeline] tokens:         {}", tokens);
                eprintln!("[pipeline] bytes/token:    {:.1}", bytes_per_token);
                eprintln!("[pipeline] tok/KB:         {:.2}", tokens_per_kb);
            }

            (written, tokens, seq_id, seam_fallbacks, secs)
        })
        .expect("[pipeline] Thread scope failed");

    // Unmap `mmap` explicitly before deleting `.srp.tmp` on Windows (Windows locks mapped files!)
    drop(mmap);

    // 6. Provenance Sidecar & Temp Cleanup
    let sidecar_path = write_provenance_sidecar_with_config(
        output_path,
        &intake,
        &srp_stats,
        mode_decision,
        config.srp_opts,
        chunk_size,
        seam_lookahead,
    )
    .map_err(|e| format!("[pipeline] Failed to write provenance sidecar: {}", e))?;

    cleanup_srp_temp(&srp_stats, config.srp_opts);

    Ok(EncodeReport {
        mode_decision,
        srp_mode: srp_stats.mode,
        input_bytes: input_len as u64,
        output_bytes: total_written,
        total_chunks: chunks_emitted,
        seam_fallbacks: fallbacks_emitted,
        total_tokens: token_count,
        elapsed_secs: elapsed,
        sidecar_path,
    })
}

/// Primary V17 parameterized pipeline entry point (unwraps `try_encode_pipeline_with_config`).
pub fn encode_pipeline_with_config(
    input_path: &str,
    output_path: &str,
    config: PipelineConfig,
) -> EncodeReport {
    try_encode_pipeline_with_config(input_path, output_path, config)
        .unwrap_or_else(|e| panic!("{}", e))
}
