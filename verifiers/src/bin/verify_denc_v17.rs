// verify_denc_v17.rs
// Standalone DENC V17 reference decoder + byte-for-byte verifier (Ledger A7).
//
// Usage: verify_denc_v17 <original_file> <denc_file>
//
// Compiler-enforced zero shared code with the delta_v17 encoder crate.
// Kept intentionally compact (~180 lines) so any external reviewer can audit
// the entire wire-decoding oracle top-to-bottom in two minutes.
//
// Safety ceiling (Ledger C2): refuses files > 512 MB so read_to_end() can never
// exhaust system RAM; multi-GB corpora use decode_denc_v17 --verify (streaming O(1)).
//
// Verum Super Omnia

use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::time::Instant;

const SENTINEL: u8 = 0xE0;
const MAX_ORACLE_FILE_BYTES: u64 = 512 * 1024 * 1024; // 512 MB ceiling (Ledger C2)

#[inline]
fn read_varint(data: &[u8], mut pos: usize) -> Result<(u64, usize), String> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if pos >= data.len() {
            return Err(format!("Truncated varint at byte {}", pos));
        }
        let b = data[pos];
        pos += 1;
        if shift == 63 && (b & 0x7E) != 0 {
            return Err(format!("Varint overflow at byte {}", pos - 1));
        }
        val |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok((val, pos));
        }
        shift += 7;
        if shift >= 64 {
            return Err(format!("Varint overflow at byte {}", pos - 1));
        }
    }
}

fn decode_denc_v17(denc: &[u8]) -> Result<(Vec<u8>, u64), String> {
    let len = denc.len();
    if len < 4 {
        return Err("File too short for DENC magic".into());
    }
    if &denc[0..4] != b"DENC" {
        return Err("Bad magic bytes (expected DENC)".into());
    }
    let mut pos: usize = 4;

    if pos >= len {
        return Err("Missing version byte".into());
    }
    let version = denc[pos];
    if version != 0x01 {
        return Err(format!("Unsupported DENC version 0x{:02X}", version));
    }
    pos += 1;

    let (header_len_u64, new_pos) = read_varint(denc, pos)?;
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| "Header length exceeds usize".to_string())?;
    pos = new_pos
        .checked_add(header_len)
        .ok_or_else(|| "Header length arithmetic overflow".to_string())?;
    if pos > len {
        return Err("Header extends past end of file".into());
    }

    let mut out: Vec<u8> = Vec::with_capacity(len);
    let mut records: u64 = 0;
    let mut seen_sentinel = false;

    while pos < len {
        let tag = denc[pos];

        if tag == SENTINEL {
            pos += 1;
            if pos != len {
                return Err(format!(
                    "Extra trailing bytes after sentinel 0xE0 at byte {}",
                    pos - 1
                ));
            }
            seen_sentinel = true;
            break;
        }

        let tag_offset = pos;
        pos += 1;

        let type_code = (tag >> 5) & 0x07;
        let newline_type = (tag >> 1) & 0x03;
        let _c_flag = tag & 0x01;

        // Finding #12: only type_code 0 (Prose), 1 (Code), 2 (Entropic) are legal records.
        // Rejects reserved 3..=6 AND invalid 7 (0xE1..=0xFF where tag != 0xE0).
        if type_code > 2 {
            return Err(format!(
                "Illegal/reserved type_code {} (tag 0x{:02X}) at byte {}",
                type_code, tag, tag_offset
            ));
        }
        if newline_type == 0b11 {
            return Err(format!(
                "Reserved newline_type 0b11 (tag 0x{:02X}) at record {}",
                tag, records
            ));
        }

        let (payload_len_u64, new_pos) = read_varint(denc, pos)?;
        pos = new_pos;
        let payload_len = usize::try_from(payload_len_u64)
            .map_err(|_| "Payload length exceeds usize".to_string())?;

        let payload_end = pos
            .checked_add(payload_len)
            .ok_or_else(|| "Payload length arithmetic overflow".to_string())?;
        if payload_end > len {
            return Err(format!(
                "Truncated payload at record {} (byte {})",
                records, pos
            ));
        }

        out.extend_from_slice(&denc[pos..payload_end]);
        pos = payload_end;

        match newline_type {
            0b00 => {}
            0b01 => out.push(0x0A),
            0b10 => {
                out.push(0x0D);
                out.push(0x0A);
            }
            _ => unreachable!(),
        }

        records += 1;
    }

    // Finding #9: EOF without 0xE0 must ALWAYS fail verification.
    if !seen_sentinel {
        return Err("File truncated before EOF sentinel 0xE0".into());
    }

    Ok((out, records))
}

fn check_size_limit(path: &str) -> Result<u64, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Failed to stat '{}': {}", path, e))?;
    if meta.len() > MAX_ORACLE_FILE_BYTES {
        return Err(format!(
            "'{}' is {} bytes (> 512 MB in-memory oracle limit, Ledger C2). Use `decode_denc_v17 --verify` for constant-memory streaming verification.",
            path,
            meta.len()
        ));
    }
    Ok(meta.len())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: verify_denc_v17 <original_file> <denc_file>");
        std::process::exit(1);
    }

    let orig_path = &args[1];
    let denc_path = &args[2];

    if let Err(msg) = check_size_limit(orig_path).and_then(|_| check_size_limit(denc_path)) {
        eprintln!("FAIL: {}", msg);
        std::process::exit(1);
    }

    let t0 = Instant::now();

    let mut denc_data = Vec::new();
    if let Err(e) = File::open(denc_path).and_then(|mut f| f.read_to_end(&mut denc_data)) {
        eprintln!("FAIL: could not read DENC file '{}': {}", denc_path, e);
        std::process::exit(1);
    }

    let t_decode = Instant::now();
    let (decoded, record_count) = match decode_denc_v17(&denc_data) {
        Ok(res) => res,
        Err(msg) => {
            eprintln!("FAIL: {}", msg);
            std::process::exit(1);
        }
    };
    let decode_elapsed = t_decode.elapsed().as_secs_f64();
    drop(denc_data);

    let mut original = Vec::new();
    if let Err(e) = File::open(orig_path).and_then(|mut f| f.read_to_end(&mut original)) {
        eprintln!("FAIL: could not read original file '{}': {}", orig_path, e);
        std::process::exit(1);
    }

    if decoded.len() != original.len() {
        eprintln!(
            "FAIL: length mismatch. Decoded={} bytes, Original={} bytes (diff={})",
            decoded.len(),
            original.len(),
            decoded.len() as i64 - original.len() as i64
        );
        std::process::exit(1);
    }

    if decoded != original {
        let first_mismatch = decoded
            .iter()
            .zip(original.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        eprintln!(
            "FAIL: byte mismatch at offset {}: decoded=0x{:02X}, original=0x{:02X}",
            first_mismatch, decoded[first_mismatch], original[first_mismatch]
        );
        std::process::exit(1);
    }

    let total_elapsed = t0.elapsed().as_secs_f64();
    println!("PASS: decode(encode(x)) == x — LOSSLESS VERIFIED");
    println!(
        "  {} bytes, {} records, byte-for-byte identical",
        original.len(),
        record_count
    );
    println!(
        "  Decode speed: {:.2} GB/s | Total time: {:.3}s",
        decoded.len() as f64 / decode_elapsed.max(1e-9) / 1e9,
        total_elapsed
    );
}
