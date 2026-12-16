# Williamson Sentence Tokenization

**Delta V17 · Rust · MIT** · [Read the paper and specification](WST_V17_1.0.md)

WST groups prose into sentence-scale units and code into physical lines. It preserves the source bytes and records how each span relates to the preceding one. It needs no trained vocabulary.

When a novel wraps at the right margin, does the sentence end there? WST records a judgment about the break while keeping the original text available for inspection.

## Try the 403-byte Carroll example

From the repository root in PowerShell with a Rust MSVC toolchain, run

```powershell
cargo test --locked --workspace
cargo build --locked --release --workspace --bins
.\target\release\delta_v17.exe examples\carroll403.txt carroll.denc --mode prose --no-srp --workers 8
.\target\release\decode_denc_v17.exe --verify examples\carroll403.txt carroll.denc
```

Expect nine records, 403 matching bytes and PASS for both byte and format verification. The four spaces at the start of each indented verse line belong to that line. See [example output](examples/WST_V17_PAPER_EXAMPLES_RAW_DUMP.txt).

## Measurements

The [V17 suite](V17_RESULTS_SUMMARY.md) passed byte and format checks on 14 targets from 13 corpora. The [suite log](v17_suite_log.txt) and [comparison matrix](benchmarks/v17_vs_tiktoken_matrix.csv) document file-to-file performance. The experiment measures encoding. Whether sentence framing improves learning remains open.

The full benchmark scripts require separately acquired corpora. Run from the repository root with inputs under `TrainingCorpus` and a dedicated empty `scratch` directory. Review paths and available disk space first. The suite writes large outputs and removes intermediate files after verification. Local paths in the released scripts and logs have been shortened. The Python comparison uses tiktoken 0.12.0 on Windows.

## Independent review

Please report the build revision, mode, worker count and both verifier verdicts. For a boundary disagreement, include a short shareable input and the break you expected.

[MIT license](LICENSE) · Matthew Williamson
