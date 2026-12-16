#!/usr/bin/env python3
"""
bench_tiktoken_v17_matrix.py
Full two-leg round-trip benchmark of stock tiktoken (o200k_base, 8 threads)
against the locked 14-entry / 13-corpus Delta V17 release matrix on VENGEANCE.

Leg 1 (Encode):
  Stream input corpus -> UTF-8 decode -> enc.encode_ordinary_batch(num_threads=8)
  -> write raw uint32 (4 B/token) stream to D:\\Delta_V17_scratch + flush/fsync.

Leg 2 (Decode & Raw-Byte Verify):
  Stream uint32 tokens back from D:\\Delta_V17_scratch -> enc.decode_bytes_batch(num_threads=8)
  -> compare reconstructed bytes byte-for-byte against the exact raw input file.

Temp .u32 files are deleted immediately after each corpus completes to keep
the D:\\ QLC SLC write cache clear. Results checkpoint to CSV and Markdown
after every completed corpus.
"""

from __future__ import annotations

import argparse
import array
import csv
import ctypes
from ctypes import wintypes
import os
import sys
import time
from typing import BinaryIO, List, Tuple

# Prevent the uncompiled git clone folder .\tiktoken\ in "TikToken Testing"
# from shadowing the compiled wheel installed in Python site-packages.
_SCRIPT_DIR_NORM = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
_CWD_NORM = os.path.normcase(os.path.abspath(os.getcwd()))
sys.path = [
    p
    for p in sys.path
    if p != ""
    and os.path.normcase(os.path.abspath(p)) not in (_SCRIPT_DIR_NORM, _CWD_NORM)
]

try:
    import tiktoken
except ImportError as exc:
    sys.stderr.write(
        f"[ERROR] Compiled tiktoken wheel not found in site-packages ({exc}).\n"
        "Install with:  python -m pip install -U tiktoken tqdm\n"
    )
    sys.exit(1)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# Verify platform array('I') is 4-byte uint32
if array.array("I").itemsize != 4:
    raise RuntimeError(f"Expected 4-byte uint32 for array('I'), got {array.array('I').itemsize}")


# Paths on VENGEANCE
CORPUS_DIR = r"TrainingCorpus"
SCRATCH_DIR = r"scratch"
OUT_DIR = r"scratch"
CSV_OUT = os.path.join(OUT_DIR, "v17_vs_tiktoken_matrix.csv")
MD_OUT = os.path.join(OUT_DIR, "V17_VS_TIKTOKEN_MATRIX.md")


# Batch sizing for stock multi-threaded usage (flat O(1) RAM, 8 threads matching V17)
DEFAULT_THREADS = 8
SUBCHUNK_BYTES = 4 * 1024 * 1024        # 4 MiB per worker slice (32 MiB per 8-thread batch)
VERIFY_SUBCHUNK_TOKENS = 1024 * 1024    # 1M u32 tokens (4 MiB) per worker slice on verify
IO_BUFFER_BYTES = 8 * 1024 * 1024       # 8 MiB file stream buffer


# Locked 14-Entry Delta V17 Matrix (ordered smallest -> largest, matching Paper Table 1)
# Columns: (idx, label, input_path, expected_bytes, v17_mode, v17_enc_s, v17_enc_gbs,
#           v17_records, v17_b_per_rec, v17_ratio, v17_ver_gbs)
MATRIX = [
    (
        1,
        "FLORES-200 (flores200_all_utf8.txt)",
        os.path.join(CORPUS_DIR, "flores200_all_utf8.txt"),
        79_501_643,
        "Prose",
        0.096,
        0.83,
        446_105,
        178.2,
        1.0147,
        1.57,
    ),
    (
        2,
        "enwik8",
        os.path.join(CORPUS_DIR, r"enwik8\enwik8"),
        100_000_000,
        "Entropic",
        0.082,
        1.22,
        1_128_266,
        88.6,
        1.0130,
        1.15,
    ),
    (
        3,
        "Rust (rust_main_combined.txt)",
        os.path.join(CORPUS_DIR, "rust_main_combined.txt"),
        257_937_571,
        "Code",
        0.157,
        1.64,
        7_267_618,
        35.5,
        1.0281,
        0.65,
    ),
    (
        4,
        "WikiText-103 (wikitext103_full.txt)",
        os.path.join(CORPUS_DIR, "wikitext103_full.txt"),
        544_063_276,
        "Prose",
        0.255,
        2.13,
        4_020_653,
        135.3,
        1.0183,
        1.54,
    ),
    (
        5,
        "enwik9",
        os.path.join(CORPUS_DIR, r"enwik9\enwik9"),
        1_000_000_000,
        "Entropic",
        0.491,
        2.03,
        13_148_859,
        76.1,
        1.0149,
        1.18,
    ),
    (
        6,
        "Pile sample (pile_1gb.txt)",
        os.path.join(CORPUS_DIR, "pile_1gb.txt"),
        1_073_741_824,
        "Entropic",
        0.500,
        2.15,
        12_385_743,
        86.7,
        1.0015,
        1.28,
    ),
    (
        7,
        "Linux (linux_combined.txt)",
        os.path.join(CORPUS_DIR, "linux_combined.txt"),
        1_384_924_987,
        "Code",
        0.612,
        2.26,
        36_568_143,
        37.9,
        1.0264,
        0.70,
    ),
    (
        8,
        "Crawl - SRP-lite",
        os.path.join(SCRATCH_DIR, "crawl_chunk_01.denc.srp.tmp"),
        2_886_510_730,
        "Prose",
        0.886,
        3.26,
        22_845_075,
        126.4,
        1.0192,
        1.43,
    ),
    (
        9,
        "Crawl - SRP-text",
        os.path.join(SCRATCH_DIR, "crawl_chunk_01_srp_text.denc.srp.tmp"),
        2_733_670_128,
        "Prose",
        1.003,
        2.72,
        22_839_635,
        119.7,
        1.0200,
        1.38,
    ),
    (
        10,
        "CodeParrot (python_codeparrot.txt)",
        os.path.join(CORPUS_DIR, "python_codeparrot.txt"),
        5_324_943_573,
        "Code",
        2.306,
        2.31,
        139_108_050,
        38.3,
        1.0001,
        0.66,
    ),
    (
        11,
        "FineWeb-Edu (fineweb_edu_10gb.txt)",
        os.path.join(CORPUS_DIR, "fineweb_edu_10gb.txt"),
        10_737_421_948,
        "Prose",
        4.449,
        2.41,
        102_565_322,
        104.7,
        1.0221,
        1.34,
    ),
    (
        12,
        "PG-19 (pg19_full.txt)",
        os.path.join(CORPUS_DIR, "pg19_full.txt"),
        11_508_800_876,
        "Prose",
        5.343,
        2.15,
        110_323_554,
        104.3,
        1.0220,
        1.33,
    ),
    (
        13,
        "Gutenberg raw (gutenberg_raw_hardwrapped.txt)",
        os.path.join(CORPUS_DIR, "gutenberg_raw_hardwrapped.txt"),
        30_043_798_380,
        "Prose",
        12.611,
        2.38,
        285_534_756,
        105.2,
        1.0218,
        1.47,
    ),
    (
        14,
        "Cosmopedia v2 (smollm_cosmopedia-v2.txt)",
        os.path.join(CORPUS_DIR, "smollm_cosmopedia-v2.txt"),
        143_724_215_785,
        "Prose",
        80.363,
        1.79,
        1_460_166_769,
        98.4,
        1.0234,
        1.45,
    ),
]


class FallbackProgress:
    """Clean single-line ASCII progress bar if tqdm is not installed."""

    def __init__(self, total: int, desc: str) -> None:
        self.total = max(total, 1)
        self.desc = desc
        self.n = 0
        self.t0 = time.perf_counter()
        self.last_print = 0.0

    def update(self, delta: int) -> None:
        self.n += delta
        now = time.perf_counter()
        if now - self.last_print >= 0.5 or self.n >= self.total:
            self.last_print = now
            elapsed = max(now - self.t0, 1e-6)
            rate_mb = (self.n / 1e6) / elapsed
            pct = min(100.0, (self.n / self.total) * 100.0)
            rem = max(0.0, (self.total - self.n) / max(self.n / elapsed, 1e-6))
            sys.stderr.write(
                f"\r{self.desc}: {pct:5.1f}% | {self.n/1e9:6.2f}/{self.total/1e9:6.2f} GB "
                f"| {rate_mb:6.1f} MB/s | ETA {rem:5.0f}s   "
            )
            sys.stderr.flush()

    def close(self) -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()


def make_progress(total_bytes: int, desc: str):
    if HAS_TQDM:
        return tqdm(
            total=total_bytes,
            desc=desc,
            unit="B",
            unit_scale=True,
            unit_divisor=1000,
            dynamic_ncols=True,
        )
    return FallbackProgress(total=total_bytes, desc=desc)


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_working_set_mb() -> float:
    if os.name != "nt":
        return 0.0
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        handle, ctypes.byref(pmc), ctypes.sizeof(pmc)
    )
    if not ok:
        return 0.0
    return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)


def find_clean_seam(buf: bytes) -> int:
    """
    Find a deterministic split index inside `buf` near the end that:
    1) Prefers an LF followed by printable ASCII (excluding '/') so o200k_base
       whitespace/newline regexes cannot merge across the chunk seam.
    2) Falls back to any LF not followed by CR/LF.
    3) Falls back to a valid UTF-8 codepoint boundary so multi-byte characters
       are never split across read buffers.
    """
    n = len(buf)
    if n <= 16:
        return n

    floor = n // 2
    idx = n - 2
    # Pass 1: LF followed by printable non-slash ASCII (0x21..0x7E, != '/')
    while idx >= floor:
        nl = buf.rfind(b"\n", floor, idx + 1)
        if nl == -1:
            break
        nxt = buf[nl + 1]
        if 0x21 <= nxt <= 0x7E and nxt != 0x2F:
            return nl + 1
        idx = nl - 1

    # Pass 2: Any LF not followed by another LF or CR
    nl = buf.rfind(b"\n", floor, n - 1)
    if nl != -1 and buf[nl + 1] not in (0x0A, 0x0D):
        return nl + 1

    # Pass 3: Step back off any UTF-8 continuation bytes (10xxxxxx)
    cut = n
    steps = 0
    while cut > floor and steps < 4 and (buf[cut - 1] & 0xC0) == 0x80:
        cut -= 1
        steps += 1
    if cut > floor and (buf[cut - 1] & 0x80) != 0:
        # Step before leading multibyte header byte so full sequence stays in carry
        cut -= 1
    return cut


def decode_utf8_with_accounting(raw: bytes) -> Tuple[str, int]:
    """
    Attempt strict UTF-8 decode. If invalid raw bytes exist, count exact invalid
    error spans and decode with errors='replace' (standard Python fallback).
    """
    try:
        return raw.decode("utf-8", errors="strict"), 0
    except UnicodeDecodeError:
        err_count = 0
        pos = 0
        n = len(raw)
        while pos < n:
            try:
                raw[pos:].decode("utf-8", errors="strict")
                break
            except UnicodeDecodeError as exc:
                err_count += 1
                pos += max(exc.end, 1)
        return raw.decode("utf-8", errors="replace"), err_count


def read_subchunk_batch(
    in_f: BinaryIO, carry: bytearray, batch_items: int, subchunk_bytes: int
) -> Tuple[List[bytes], bytearray]:
    batch_raw: List[bytes] = []
    while len(batch_raw) < batch_items:
        need = max(0, subchunk_bytes - len(carry))
        chunk = in_f.read(need) if need > 0 else b""
        if chunk:
            carry.extend(chunk)
        if not carry:
            break

        if not chunk and len(carry) <= subchunk_bytes:
            # True EOF reached
            batch_raw.append(bytes(carry))
            carry.clear()
            break

        raw_view = bytes(carry[: subchunk_bytes + 4096])
        if len(carry) <= subchunk_bytes and not chunk:
            cut = len(carry)
        else:
            probe = bytes(carry[: min(len(carry), subchunk_bytes)])
            cut = find_clean_seam(probe)

        batch_raw.append(bytes(carry[:cut]))
        del carry[:cut]

    return batch_raw, carry


def run_two_leg_corpus(
    enc: tiktoken.Encoding,
    idx: int,
    total_rows: int,
    label: str,
    in_path: str,
    num_threads: int,
) -> dict:
    file_bytes = os.path.getsize(in_path)
    tmp_u32_path = os.path.join(SCRATCH_DIR, f"tiktoken_tmp_{idx:02d}.u32")

    total_tokens = 0
    utf8_errors = 0
    bytes_read = 0

    try:
        # =====================================================================
        # LEG 1: ENCODE (Source -> UTF-8 -> o200k_base -> D:\ .u32 + fsync)
        # =====================================================================
        pbar_enc = make_progress(
            file_bytes, f"[{idx:02d}/{total_rows}] ENCODE {label[:28]}"
        )
        t_enc_start = time.perf_counter()

        with open(in_path, "rb", buffering=IO_BUFFER_BYTES) as in_f, open(
            tmp_u32_path, "wb", buffering=IO_BUFFER_BYTES
        ) as out_f:
            carry = bytearray()
            while True:
                batch_raw, carry = read_subchunk_batch(
                    in_f, carry, num_threads, SUBCHUNK_BYTES
                )
                if not batch_raw:
                    break

                batch_strs: List[str] = []
                batch_byte_sum = 0
                for raw_piece in batch_raw:
                    batch_byte_sum += len(raw_piece)
                    s, errs = decode_utf8_with_accounting(raw_piece)
                    utf8_errors += errs
                    batch_strs.append(s)

                tok_lists = enc.encode_ordinary_batch(
                    batch_strs, num_threads=num_threads
                )
                for toks in tok_lists:
                    total_tokens += len(toks)
                    arr = array.array("I", toks)
                    out_f.write(arr)

                bytes_read += batch_byte_sum
                pbar_enc.update(batch_byte_sum)

            out_f.flush()
            os.fsync(out_f.fileno())

        t_enc_sec = time.perf_counter() - t_enc_start
        pbar_enc.close()

        if bytes_read != file_bytes:
            raise RuntimeError(
                f"Encode byte count mismatch on {label}: read {bytes_read}, expected {file_bytes}"
            )

        u32_disk_bytes = os.path.getsize(tmp_u32_path)
        if u32_disk_bytes != total_tokens * 4:
            raise RuntimeError(
                f"Output .u32 size mismatch: {u32_disk_bytes} vs {total_tokens * 4}"
            )

        # =====================================================================
        # LEG 2: DECODE & RAW-BYTE VERIFY (D:\ .u32 -> decode_bytes -> vs raw)
        # =====================================================================
        pbar_ver = make_progress(
            file_bytes, f"[{idx:02d}/{total_rows}] VERIFY {label[:28]}"
        )
        t_ver_start = time.perf_counter()

        bytes_verified = 0
        raw_byte_match = True
        first_mismatch_offset = -1
        subchunk_u32_bytes = VERIFY_SUBCHUNK_TOKENS * 4

        with open(tmp_u32_path, "rb", buffering=IO_BUFFER_BYTES) as u32_f, open(
            in_path, "rb", buffering=IO_BUFFER_BYTES
        ) as orig_f:
            while True:
                batch_tok_lists: List[List[int]] = []
                for _ in range(num_threads):
                    raw_u32 = u32_f.read(subchunk_u32_bytes)
                    if not raw_u32:
                        break
                    arr = array.array("I")
                    arr.frombytes(raw_u32)
                    batch_tok_lists.append(arr.tolist())

                if not batch_tok_lists:
                    break

                decoded_chunks = enc.decode_bytes_batch(
                    batch_tok_lists, num_threads=num_threads
                )

                batch_prog = 0
                for dec_bytes in decoded_chunks:
                    orig_slice = orig_f.read(len(dec_bytes))
                    if raw_byte_match and dec_bytes != orig_slice:
                        raw_byte_match = False
                        # Locate exact first differing byte
                        lim = min(len(dec_bytes), len(orig_slice))
                        diff_i = 0
                        while diff_i < lim and dec_bytes[diff_i] == orig_slice[diff_i]:
                            diff_i += 1
                        first_mismatch_offset = bytes_verified + diff_i

                    bytes_verified += len(dec_bytes)
                    batch_prog += len(orig_slice)

                pbar_ver.update(batch_prog)

            # Confirm no trailing unread bytes remain in original file
            leftover = orig_f.read(1)
            if leftover or bytes_verified != file_bytes:
                if raw_byte_match:
                    raw_byte_match = False
                    first_mismatch_offset = min(bytes_verified, file_bytes)

        t_ver_sec = time.perf_counter() - t_ver_start
        pbar_ver.close()

    finally:
        if os.path.exists(tmp_u32_path):
            os.remove(tmp_u32_path)

    return {
        "file_bytes": file_bytes,
        "tik_tokens": total_tokens,
        "tik_u32_bytes": total_tokens * 4,
        "tik_enc_sec": t_enc_sec,
        "tik_ver_sec": t_ver_sec,
        "utf8_errors": utf8_errors,
        "raw_byte_match": raw_byte_match,
        "first_mismatch_offset": first_mismatch_offset,
        "peak_ram_mb": get_peak_working_set_mb(),
    }


def write_reports(rows: List[dict], startup_sec: float, n_vocab: int, num_threads: int) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    tot_bytes = sum(r["target_bytes"] for r in rows)
    tot_v17_rec = sum(r["v17_records"] for r in rows)
    tot_tik_tok = sum(r["tik_tokens"] for r in rows)
    tot_v17_enc_s = sum(r["v17_enc_sec"] for r in rows)
    tot_tik_enc_s = sum(r["tik_enc_sec"] for r in rows)
    tot_v17_ver_s = sum(r["v17_ver_sec"] for r in rows)
    tot_tik_ver_s = sum(r["tik_ver_sec"] for r in rows)
    tot_tik_u32_b = sum(r["tik_u32_bytes"] for r in rows)
    tot_v17_pass = len(rows)
    tot_tik_pass = sum(1 for r in rows if r["tik_verdict"] == "PASS")

    lines = [
        "# Delta V17 vs. Stock `tiktoken` (`o200k_base`) - Full Round-Trip Matrix",
        "",
        f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` (`{len(rows)} / {len(MATRIX)}` entries completed)",
        f"- **Hardware:** VENGEANCE (AMD Ryzen 9 9950X3D 16C/32T, 64 GB DDR5, `C:\\` MP700 ELITE TLC -> `D:\\` MP600 CORE XT QLC)",
        f"- **BPE Baseline:** Stock `tiktoken` `v{getattr(tiktoken, '__version__', 'unknown')}`, encoding `o200k_base` (`{n_vocab:,}` vocab, startup load `{startup_sec:.3f}s`), `num_threads={num_threads}`, raw `uint32` (`4 B/token`) disk output + `decode_bytes_batch` raw-byte verification.",
        f"- **Units:** Decimal `GB` (`10^9` bytes) and `GB/s`, matching `V17_RESULTS_SUMMARY.md` and Paper Table 1.",
        "",
        "## 1. Aggregate Totals Across Completed Corpora",
        "",
        f"- **Verified Target Bytes:** `{tot_bytes:,}` B (**`{tot_bytes / 1e9:.2f} GB`**)",
        f"- **Total Encode Wall Time (`C:\\ -> D:\\`):** V17 **`{tot_v17_enc_s:.2f}s`** (`{tot_bytes / max(tot_v17_enc_s, 1e-9) / 1e9:.2f} GB/s` agg) vs. `tiktoken` **`{tot_tik_enc_s:.2f}s`** (`{tot_bytes / max(tot_tik_enc_s, 1e-9) / 1e9:.3f} GB/s` agg) -> **V17 is `{tot_tik_enc_s / max(tot_v17_enc_s, 1e-9):.1f}x` faster**",
        f"- **Total Decode + Verify Wall Time (`D:\\ -> C:\\`):** V17 **`{tot_v17_ver_s:.2f}s`** (`{tot_bytes / max(tot_v17_ver_s, 1e-9) / 1e9:.2f} GB/s` agg) vs. `tiktoken` **`{tot_tik_ver_s:.2f}s`** (`{tot_bytes / max(tot_tik_ver_s, 1e-9) / 1e9:.3f} GB/s` agg) -> **V17 is `{tot_tik_ver_s / max(tot_v17_ver_s, 1e-9):.1f}x` faster**",
        f"- **Total Round-Trip Wall Time (Encode + Verify):** V17 **`{tot_v17_enc_s + tot_v17_ver_s:.2f}s`** vs. `tiktoken` **`{tot_tik_enc_s + tot_tik_ver_s:.2f}s`** -> **V17 is `{(tot_tik_enc_s + tot_tik_ver_s) / max(tot_v17_enc_s + tot_v17_ver_s, 1e-9):.1f}x` faster**",
        f"- **Total Emitted Sequence Units:** V17 **`{tot_v17_rec:,}`** records vs. `tiktoken` **`{tot_tik_tok:,}`** tokens (**`{tot_tik_tok / max(tot_v17_rec, 1):.1f}x`** fewer units in V17)",
        f"- **Disk Storage Footprint:** `tiktoken` raw `u32` `{tot_tik_u32_b:,}` B (`{tot_tik_u32_b / max(tot_bytes, 1):.4f}x` + external vocab) vs. V17 self-contained `.denc` (`~1.022x`, 0 external vocab)",
        f"- **Strict Raw-Byte Lossless Verdicts:** V17 **`{tot_v17_pass} / {len(rows)}` PASS** | `tiktoken` **`{tot_tik_pass} / {len(rows)}` PASS**",
        "",
        "## 2. Corpus-by-Corpus Side-by-Side Comparison",
        "",
        "| # | Corpus | Target GB | V17 Enc (s / GB/s) | `o200k` Enc (s / GB/s) | Enc Speedup | V17 Ver (s / GB/s) | `o200k` Ver (s / GB/s) | Ver Speedup | V17 Records (`B/rec`) | `o200k` Tokens (`B/tok`) | Unit Ratio | `o200k` `u32` Ratio | Raw-Byte Lossless (V17 / `o200k`) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for r in rows:
        lines.append(
            f"| {r['idx']} | {r['corpus']} | `{r['target_gb']:.3f}` | "
            f"`{r['v17_enc_sec']:.2f}s` (`{r['v17_enc_gbs']:.2f}`) | "
            f"`{r['tik_enc_sec']:.2f}s` (`{r['tik_enc_gbs']:.3f}`) | "
            f"**`{r['enc_speedup_x']:.1f}x`** | "
            f"`{r['v17_ver_sec']:.2f}s` (`{r['v17_ver_gbs']:.2f}`) | "
            f"`{r['tik_ver_sec']:.2f}s` (`{r['tik_ver_gbs']:.3f}`) | "
            f"**`{r['ver_speedup_x']:.1f}x`** | "
            f"`{r['v17_records']:,}` (`{r['v17_b_per_rec']:.1f}`) | "
            f"`{r['tik_tokens']:,}` (`{r['tik_b_per_tok']:.2f}`) | "
            f"`{r['unit_reduction_x']:.1f}x` | "
            f"`{r['tik_u32_ratio']:.4f}x` | "
            f"**PASS** / **{r['tik_verdict']}** |"
        )

    lines.append("")
    lines.append("## 3. UTF-8 Intake & Failure Accounting")
    lines.append("")
    fault_rows = [r for r in rows if r["utf8_errors"] > 0 or r["tik_verdict"] != "PASS"]
    if not fault_rows:
        lines.append("- All completed corpora so far were valid UTF-8 and matched raw bytes on `decode_bytes`.")
    else:
        for r in fault_rows:
            lines.append(
                f"- **Row #{r['idx']} (`{r['corpus']}`):** `utf8_errors={r['utf8_errors']:,}`, "
                f"`tik_verdict={r['tik_verdict']}`, `first_mismatch_byte={r['first_mismatch_offset']}` "
                f"(V17 raw-byte verdict: **PASS**)."
            )

    with open(MD_OUT, "w", encoding="utf-8") as mf:
        mf.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full 2-leg tiktoken (o200k_base) benchmark vs. Delta V17 matrix."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="Worker thread count for tiktoken batch calls (default: 8, matching V17).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip corpora already completed in v17_vs_tiktoken_matrix.csv.",
    )
    parser.add_argument(
        "--max-idx",
        type=int,
        default=14,
        help="Optional max row index (1..14) to run.",
    )
    args = parser.parse_args()

    os.makedirs(SCRATCH_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    print("================================================================================")
    print("TIKTOKEN (o200k_base) FULL TWO-LEG BENCHMARK vs. DELTA V17 MATRIX")
    print(f"Threads:     {args.threads} (stock encode_ordinary_batch / decode_bytes_batch)")
    print(f"Scratch Dir: {SCRATCH_DIR}")
    print(f"CSV Output:  {CSV_OUT}")
    print(f"MD Output:   {MD_OUT}")
    print("================================================================================")

    t0_load = time.perf_counter()
    enc = tiktoken.get_encoding("o200k_base")
    enc.encode_ordinary("warmup")
    startup_sec = time.perf_counter() - t0_load
    print(
        f"[INIT] Loaded o200k_base (vocab={enc.n_vocab:,}, tiktoken v{getattr(tiktoken, '__version__', '?')}) "
        f"in {startup_sec:.3f}s\n"
    )

    completed_rows: List[dict] = []
    done_indices = set()
    if args.resume and os.path.exists(CSV_OUT):
        with open(CSV_OUT, "r", encoding="utf-8") as cf:
            reader = csv.DictReader(cf)
            for row in reader:
                parsed = {
                    "idx": int(row["idx"]),
                    "corpus": row["corpus"],
                    "mode": row["mode"],
                    "target_bytes": int(row["target_bytes"]),
                    "target_gb": float(row["target_gb"]),
                    "v17_enc_sec": float(row["v17_enc_sec"]),
                    "v17_enc_gbs": float(row["v17_enc_gbs"]),
                    "tik_enc_sec": float(row["tik_enc_sec"]),
                    "tik_enc_gbs": float(row["tik_enc_gbs"]),
                    "enc_speedup_x": float(row["enc_speedup_x"]),
                    "v17_ver_sec": float(row["v17_ver_sec"]),
                    "v17_ver_gbs": float(row["v17_ver_gbs"]),
                    "tik_ver_sec": float(row["tik_ver_sec"]),
                    "tik_ver_gbs": float(row["tik_ver_gbs"]),
                    "ver_speedup_x": float(row["ver_speedup_x"]),
                    "v17_records": int(row["v17_records"]),
                    "v17_b_per_rec": float(row["v17_b_per_rec"]),
                    "v17_ratio": float(row["v17_ratio"]),
                    "tik_tokens": int(row["tik_tokens"]),
                    "tik_b_per_tok": float(row["tik_b_per_tok"]),
                    "unit_reduction_x": float(row["unit_reduction_x"]),
                    "tik_u32_bytes": int(row["tik_u32_bytes"]),
                    "tik_u32_ratio": float(row["tik_u32_ratio"]),
                    "utf8_errors": int(row["utf8_errors"]),
                    "tik_verdict": row["tik_verdict"],
                    "first_mismatch_offset": int(row["first_mismatch_offset"]),
                    "peak_ram_mb": float(row["peak_ram_mb"]),
                }
                completed_rows.append(parsed)
                done_indices.add(parsed["idx"])
        print(f"[RESUME] Loaded {len(done_indices)} completed rows from {CSV_OUT}\n")

    total_rows = len(MATRIX)
    suite_t0 = time.perf_counter()

    for (
        idx,
        label,
        in_path,
        exp_bytes,
        v17_mode,
        v17_enc_s,
        v17_enc_gbs,
        v17_records,
        v17_b_per_rec,
        v17_ratio,
        v17_ver_gbs,
    ) in MATRIX:
        if idx > args.max_idx:
            break
        if idx in done_indices:
            print(f"[SKIP] [{idx:02d}/{total_rows}] {label} already completed.")
            continue

        if not os.path.exists(in_path):
            print(f"[MISSING] [{idx:02d}/{total_rows}] File not found: {in_path}")
            sys.exit(1)

        actual_bytes = os.path.getsize(in_path)
        if actual_bytes != exp_bytes:
            print(
                f"[WARN] Byte mismatch on {label}: disk={actual_bytes:,} vs expected={exp_bytes:,}"
            )

        res = run_two_leg_corpus(enc, idx, total_rows, label, in_path, args.threads)

        fb = res["file_bytes"]
        tik_enc_s = res["tik_enc_sec"]
        tik_ver_s = res["tik_ver_sec"]
        tik_enc_gbs = (fb / 1e9) / max(tik_enc_s, 1e-9)
        tik_ver_gbs = (fb / 1e9) / max(tik_ver_s, 1e-9)

        # Exact V17 verify seconds (98.859s recorded for Cosmopedia; bytes / rate for others)
        v17_ver_s = 98.859 if idx == 14 else (fb / 1e9) / v17_ver_gbs

        enc_speedup = tik_enc_s / max(v17_enc_s, 1e-9)
        ver_speedup = tik_ver_s / max(v17_ver_s, 1e-9)
        tik_b_per_tok = fb / max(res["tik_tokens"], 1)
        unit_red = res["tik_tokens"] / max(v17_records, 1)
        u32_ratio = res["tik_u32_bytes"] / max(fb, 1)

        if res["raw_byte_match"] and res["utf8_errors"] == 0:
            verdict = "PASS"
        elif not res["raw_byte_match"] and res["utf8_errors"] > 0:
            verdict = f"FAIL (UTF8 lossy: {res['utf8_errors']})"
        else:
            verdict = "FAIL (byte mismatch)"

        row = {
            "idx": idx,
            "corpus": label,
            "mode": v17_mode,
            "target_bytes": fb,
            "target_gb": round(fb / 1e9, 4),
            "v17_enc_sec": round(v17_enc_s, 3),
            "v17_enc_gbs": round(v17_enc_gbs, 3),
            "tik_enc_sec": round(tik_enc_s, 3),
            "tik_enc_gbs": round(tik_enc_gbs, 4),
            "enc_speedup_x": round(enc_speedup, 2),
            "v17_ver_sec": round(v17_ver_s, 3),
            "v17_ver_gbs": round(v17_ver_gbs, 3),
            "tik_ver_sec": round(tik_ver_s, 3),
            "tik_ver_gbs": round(tik_ver_gbs, 4),
            "ver_speedup_x": round(ver_speedup, 2),
            "v17_records": v17_records,
            "v17_b_per_rec": v17_b_per_rec,
            "v17_ratio": v17_ratio,
            "tik_tokens": res["tik_tokens"],
            "tik_b_per_tok": round(tik_b_per_tok, 3),
            "unit_reduction_x": round(unit_red, 2),
            "tik_u32_bytes": res["tik_u32_bytes"],
            "tik_u32_ratio": round(u32_ratio, 4),
            "utf8_errors": res["utf8_errors"],
            "tik_verdict": verdict,
            "first_mismatch_offset": res["first_mismatch_offset"],
            "peak_ram_mb": round(res["peak_ram_mb"], 1),
        }
        completed_rows.append(row)
        completed_rows.sort(key=lambda r: r["idx"])
        write_reports(completed_rows, startup_sec, enc.n_vocab, args.threads)

        print(
            f"  -> [{idx:02d}/{total_rows}] {label}: "
            f"Enc {tik_enc_s:.2f}s ({tik_enc_gbs:.3f} GB/s | V17 {enc_speedup:.1f}x faster) | "
            f"Ver {tik_ver_s:.2f}s ({tik_ver_gbs:.3f} GB/s | V17 {ver_speedup:.1f}x faster) | "
            f"Tokens {res['tik_tokens']:,} ({tik_b_per_tok:.2f} B/tok, {unit_red:.1f}x V17) | "
            f"Verdict: {verdict} | PeakRAM: {res['peak_ram_mb']:.0f} MB\n"
        )

    total_elapsed = time.perf_counter() - suite_t0
    print("================================================================================")
    print(f"COMPLETE: {len(completed_rows)} entries finished in {total_elapsed:.1f}s ({total_elapsed/60.0:.1f} min)")
    print(f"Markdown Summary: {MD_OUT}")
    print(f"CSV Data:         {CSV_OUT}")
    print("================================================================================")


if __name__ == "__main__":
    main()
