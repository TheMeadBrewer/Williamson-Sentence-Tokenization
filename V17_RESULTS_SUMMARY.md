# Delta V17 — Test & Corpus Run Summary

**Workspace:** `.\`
**Scratch Output:** `scratch\` (`C:` read -> `D:` write)
**Pre-Fix Reference Archive:** `D:\Delta_V17_prefix_ref\` (`delta_v17_prefix.exe` + `PREFIX_BUILD_MANIFEST.json` + pre-fix logs/DENCs)
**Hardware:** VENGEANCE — AMD Ryzen 9 9950X3D (`16C / 32T`, `128 MB` L3, X3D Turbo Mode OFF), 64 GB RAM, `C:\` Corsair MP700 ELITE (TLC), `D:\` Corsair MP600 CORE XT (QLC)
**Build Profile:** `cargo build --release --workspace --bins` with `.cargo\config.toml` (`rustflags = ["-C", "target-cpu=native"]`), thin LTO, `codegen-units = 1`, 8 workers, `chunk = 2 MB` (`2,097,152` B), `seam_lookahead = 4,096` B, `buffer_slots = 64`
**Suite Runner & Log:** `Delta_V17\run_v17_suite.ps1` (`PreEncoded = $false` across all 14 rows) -> `Delta_V17\v17_suite_log.txt`
**Last Updated:** December 16, 2026 (Unified 14-Entry / 13-Corpus Post-Indentation-Fix Release Matrix — 100% Lossless Verified)

---

## 1. Verification Gates (Steps 0–2)

| Gate | Scope | Status | Key Result |
| :--- | :--- | :--- | :--- |
| **Gate 1** | Verifier Negative Corruption Suite | **PASS** | `decode_denc_v17` & `verify_denc_v17` (0 deps); exit `0`/`1`/`2` two-verdict contract proven |
| **Gate 2** | Empirical `ProseWrapPrior` Lock | **PASS** | Locked Margin-Relative Rule A (`>=8` nonempty lines, `>=15%` lowercase wraps): `0/260` Wikitext FP; `14,184/14,326` (`99.01%`) raw Gutenberg |
| **Gate 3** | Multi-Worker Seam & Incoming-Indent Cap Determinism | **PASS** | `workers=1 == workers=8` bit-for-bit across `4 KB` (`512 B` lookahead) & `2 MB` (`4,096 B` lookahead) seams (Soft/Hard Prose, Carroll/dialogue indents, Cap Cases A–D + EOF guard, Code, Entropic, forced `C=1`) |
| **Gate 4** | Dialogue (`16A`/`16B`), UTF-8 Quotes, `B7`, `F2`, `172`, `2A`, & `last_nl + 1` Indent Ownership | **PASS** | Curly/ASCII quotes, all 20 `B7` abbrevs, `F2` (`U.K.`, `U.S.A.`, `torch.Tensor`, `Media.Vision` whole), Claude 172 paragraph-break `DELTA: 2` precedence, Option 2A platen/verse outdent rule, & incoming-line indentation ownership |
| **Gate 5** | `V16_DO_NOT_UNLEARN_LEDGER` (`A1–C8`, `F3`) | **PASS** | All unit tests + `A1–C8` regressions + `F3` 2,048 B Code/Entropic cap + UTF-8 whale cuts + `AVX-2 == scalar` exact parity |
| **Gate 6** | Multi-Part `ForcedSplit` Chain Tags | **PASS** | `[delta=origin(2), C=1] -> [delta=0, C=1] -> [delta=0, C=0]` verified on capitalized paragraph after `.\n` |
| **Gate 7** | SRP, Code Bypass, Structure-First Mode Detector, & Provenance | **PASS** | `--no-srp`, `--keep-srp`, `--srp-text`, `--provenance`, code bypass, streamed SHA-256, & 17-target empirical mode-detector verification (`7/7 Prose`, `5/5 Code`, `5/5 Entropic`) |

---

## 2. Unified 14-Entry / 13-Corpus Release Matrix (`C:` -> `scratch\`, `PreEncoded = $false`)

**Aggregate Verified Totals (14 / 14 PASS — 100% Lossless, Single Suite Run `2026-12-16 12:30:53–12:35:38`):**
- **Total Verified Target Bytes:** `211,399,530,721` bytes (**`211.40 GB`**) across 14 verified suite runs (`208,665,860,593` B = `208.67 GB` unique-corpus baseline with `crawl_chunk_01.txt` SRP-lite; `208,513,019,991` B = `208.51 GB` with SRP-text).
- **Total Verified Records:** `2,218,348,548` records (**`2.22B`**) across all 14 runs (`2,195,508,913` unique-corpus baseline with SRP-lite; `2,008,741,869` across the 8 Prose runs totaling `202,257,982,766` B = `202.26 GB`, `100.69` B/rec).
- **Verdict:** **14 / 14** `VERIFY BYTES: PASS` (exact byte match + `0xE0` sentinel) and `VERIFY FORMAT: PASS` (strict lattice & cap invariants).

| # | Corpus | Verified Target Bytes | Detected Mode | Flags / Path | Encode Time | Encode Speed | Records | B/Rec | Ratio | Seam Fallbacks | Forced Splits | Max Record | Verify Time / Speed | Verdict (`BYTES` / `FORMAT`) |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| 1 | `flores200_all_utf8.txt` *(408 lang files)* | `79,501,643` (`0.080 GB`) | Prose (`3/5`) | `--no-srp` | `0.096s` | **0.83 GB/s** | `446,105` | `178.2` | `1.0147x` | `18 / 38` (`47.37%`) | `0` | `1,714 B` | `0.051s` / `1.57 GB/s` | **PASS / PASS** |
| 2 | `enwik8` *(raw Wikipedia XML)* | `100,000,000` (`0.100 GB`) | Entropic (`3/5`) | `--no-srp` | `0.082s` | **1.22 GB/s** | `1,128,266` | `88.6` | `1.0130x` | `0 / 48` (`0.00%`) | `242` | `2,048 B` | `0.087s` / `1.15 GB/s` | **PASS / PASS** |
| 3 | `rust_main_combined.txt` | `257,937,571` (`0.258 GB`) | Code (`5/5`) | `--no-srp` | `0.157s` | **1.64 GB/s** | `7,267,618` | `35.5` | `1.0281x` | `0 / 123` (`0.00%`) | `5,016` | `2,048 B` | `0.398s` / `0.65 GB/s` | **PASS / PASS** |
| 4 | `wikitext103_full.txt` | `544,063,276` (`0.544 GB`) | Prose (`5/5`) | `--no-srp` | `0.255s` | **2.13 GB/s** | `4,020,653` | `135.3` | `1.0183x` | `0 / 260` (`0.00%`) | `4` | `2,048 B` | `0.353s` / `1.54 GB/s` | **PASS / PASS** |
| 5 | `enwik9` *(raw Wikipedia XML)* | `1,000,000,000` (`1.000 GB`) | Entropic (`3/5`) | `--no-srp` | `0.491s` | **2.03 GB/s** | `13,148,859` | `76.1` | `1.0149x` | `0 / 477` (`0.00%`) | `1,833` | `2,048 B` | `0.848s` / `1.18 GB/s` | **PASS / PASS** |
| 6 | `pile_1gb.txt` | `1,073,741,824` (`1.074 GB`) | Entropic (`5/5`) | `--no-srp` | `0.500s` | **2.15 GB/s** | `12,385,743` | `86.7` | `1.0015x` | `0 / 512` (`0.00%`) | `21,900` | `2,048 B` | `0.836s` / `1.28 GB/s` | **PASS / PASS** |
| 7 | `linux_combined.txt` | `1,384,924,987` (`1.385 GB`) | Code (`5/5`) | `--no-srp` | `0.612s` | **2.26 GB/s** | `36,568,143` | `37.9` | `1.0264x` | `0 / 661` (`0.00%`) | `0` | `1,291 B` | `1.984s` / `0.70 GB/s` | **PASS / PASS** |
| 8 | `crawl_chunk_01.txt` *(SRP-lite)* | `2,886,510,730` (`2.887 GB`)¹ | Prose (`5/5`) | `--keep-srp` | `0.886s` | **3.26 GB/s** | `22,845,075` | `126.4` | `1.0192x` | `8 / 1,377` (`0.58%`) | `198` | `2,048 B` | `2.018s` / `1.43 GB/s` | **PASS / PASS** *(SRP-lite unescaped; lossless vs. SRP target)* |
| 9 | `crawl_chunk_01.txt` *(SRP-text)* | `2,733,670,128` (`2.734 GB`)² | Prose (`5/5`) | `--srp-text --keep-srp` | `1.003s` | **2.72 GB/s** | `22,839,635` | `119.7` | `1.0200x` | `4 / 1,304` (`0.31%`) | `195` | `2,048 B` | `1.986s` / `1.38 GB/s` | **PASS / PASS** *(SRP text-extracted; lossless vs. extracted text)* |
| 10 | `python_codeparrot.txt` | `5,324,943,573` (`5.325 GB`) | Code (`5/5`) | `--no-srp` | `2.306s` | **2.31 GB/s** | `139,108,050` | `38.3` | `1.0001x` | `0 / 2,540` (`0.00%`) | `298` | `2,048 B` | `8.049s` / `0.66 GB/s` | **PASS / PASS** |
| 11 | `fineweb_edu_10gb.txt` *(2.25M docs)* | `10,737,421,948` (`10.737 GB`) | Prose (`5/5`) | `--no-srp` | `4.449s` | **2.41 GB/s** | `102,565,322` | `104.7` | `1.0221x` | `6 / 5,120` (`0.12%`) | `1,975` | `2,049 B` | `8.027s` / `1.34 GB/s` | **PASS / PASS** |
| 12 | `pg19_full.txt` *(28,752 books)* | `11,508,800,876` (`11.509 GB`) | Prose (`5/5`) | `--no-srp` | `5.343s` | **2.15 GB/s** | `110,323,554` | `104.3` | `1.0220x` | `3 / 5,488` (`0.05%`) | `11,030` | `2,051 B` | `8.627s` / `1.33 GB/s` | **PASS / PASS** |
| 13 | `gutenberg_raw_hardwrapped.txt` | `30,043,798,380` (`30.044 GB`) | Prose (`5/5`) | `--no-srp` | `12.611s` | **2.38 GB/s** | `285,534,756` | `105.2` | `1.0218x` | `43 / 14,326` (`0.30%`) | `56,372` | `2,064 B` | `20.371s` / `1.47 GB/s` | **PASS / PASS** |
| 14 | `smollm_cosmopedia-v2.txt` | `143,724,215,785` (`143.724 GB`) | Prose (`5/5`) | `--no-srp` | `80.363s`³ | **1.79 GB/s**³ | `1,460,166,769` | `98.4` | `1.0234x` | `2 / 68,531` (`0.00%`) | `5,526` | `2,050 B` | `99.390s` / `1.45 GB/s` | **PASS / PASS** |

¹ **`crawl_chunk_01.txt` (SRP-lite):** Raw input `2,901,049,464` B (`2.90 GB`) -> SRP-lite unescaped `14,536,958` escape sequences in place -> `2,886,510,730` B (`2.887 GB`) target (SHA-256 `eacf278e6060a392cf6cb1b4fd3f4e2269e8ee852cde7afd2e1b144dfe0e15aa`), emitting `2,941,997,951` output `.denc` bytes. Encode timer (`0.886s`, `3.26 GB/s`) starts after SRP (`2.2s`). Verified lossless against the SRP-lite target.
² **`crawl_chunk_01.txt` (SRP-text):** Raw input `2,901,049,464` B (`2.90 GB`) -> SRP-text extracted `"text"` field with `0` skipped lines (`14,548,397` escapes replaced) -> `2,733,670,128` B (`2.734 GB`) target (SHA-256 `2cc9346db0ff5887af163371bf346a1a881f16c6ffa57b0d5740e597da92a62c`), emitting `2,788,433,680` output `.denc` bytes. Encode timer (`1.003s`, `2.72 GB/s`) starts after SRP (`3.8s`). Verified lossless against the SRP-text extracted target.
³ **`smollm_cosmopedia-v2.txt`:** Encoded and verified directly inside `run_v17_suite.ps1` (`PreEncoded = $false`), writing `147,093,268,414` output bytes (`1.0234x`, `+2.34%`) from `143,724,215,785` input bytes in `80.363s` (`1.79 GB/s`) and verifying byte-for-byte + strict format in `99.390s` (`1.45 GB/s`).

*(Separate untreated control observation: encoding raw JSONL `crawl_chunk_01.txt` with `--no-srp` bypassed SRP and routed `Entropic (5/5)` -> `1,941,480` records, `1,494.2 B/rec`, `907,967` forced splits, `2,048 B` max, `PASS / PASS` against the raw `2,901,049,464` B file.)*

---

## 3. Pre-Fix vs. Post-Fix Prose Indentation Comparison (`S009`, `December 16, 2026`)

Updating `scanner.rs` (`resolve_prose_ws_emit_end`) so cross-line boundary whitespace cuts at `last_nl + 1` (keeping horizontal indentation `' '`, `'\t'`, `0x0B`, `0x0C` on the incoming physical line with the record it indents, while leaving Code and Entropic untouched) produced the following exact deltas against the archived December 13 pre-fix build (`D:\Delta_V17_prefix_ref\delta_v17_prefix.exe`, `scanner.rs` SHA-256 `95388bd6...`):

- **Carroll Figure 2 (`pg12.txt` lines 437–448, `403 B`):** Records `0–4` unchanged (`79, 48, 82, 38, 16` B); Records `5–8` shifted from `[43, 34, 35, 28]` B to **`[39, 38, 31, 32]` B** so lines 2 and 4 of *Jabberwocky* own their 4 leading spaces (`"    Did gyre..."`, `"    And the mome..."`).
- **Record-Count Stability Across `202.26 GB` of Prose:**
  - `FLORES-200` (`446,105`), `WikiText-103` (`4,020,653`), `Crawl · lite` (`22,845,075`), `Crawl · text` (`22,839,635`), and `FineWeb-Edu` (`102,565,322`): **`0` record-count change** (exact parity).
  - `PG-19`: `110,323,573 -> 110,323,554` (**`-19` records**, `-0.000017%`; max payload dropped `2,086 B -> 2,051 B`).
  - `Gutenberg`: `285,534,757 -> 285,534,756` (**`-1` record** across `30.04 GB` / `285.5M` records, `-6,472` vs. the earlier `285,541,228` pre-seam revision; max payload dropped `2,106 B -> 2,064 B`).
  - `Cosmopedia`: `1,460,166,767 -> 1,460,166,769` (**`+2` records** across `143.72 GB` / `1.46B` records; output bytes `147,093,332,233 -> 147,093,268,414`; max payload `2,051 B -> 2,050 B`).
  - **Net 8-Prose-Run Delta:** `2,008,741,887 -> 2,008,741,869` (**`-18` records** across `2.01 billion` records; mean record size unchanged at `100.69` source bytes).
