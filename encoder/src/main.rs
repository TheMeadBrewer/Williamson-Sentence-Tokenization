// main.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// DENC Encoder CLI
//
// Usage:
//   delta_v17 <input_file> <output_file> [--verbose|-v] [--no-srp] [--keep-srp]
//             [--srp-text] [--provenance] [--workers <N>] [--mode <prose|code|entropic>]
//
// Verum Super Omnia

use std::env;

use delta_v17::denc_pipeline::{try_encode_pipeline_with_config, PipelineConfig};
use delta_v17::mode_detector::DencMode;
use delta_v17::srp::SrpOptions;

fn print_usage() {
    eprintln!(
        "Usage: delta_v17 <input_file> <output_file> [--verbose|-v] [--no-srp] \
         [--keep-srp] [--srp-text] [--provenance] [--workers <N>] [--mode <prose|code|entropic>]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 {
        print_usage();
        std::process::exit(1);
    }

    let input_path = &args[1];
    let output_path = &args[2];

    let mut verbose = false;
    let mut srp_opts = SrpOptions::default();
    let mut num_workers = delta_v17::denc_pipeline::NUM_WORKERS;
    let mut mode_override: Option<DencMode> = None;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--verbose" | "-v" => {
                verbose = true;
                i += 1;
            }
            "--no-srp" => {
                srp_opts.no_srp = true;
                i += 1;
            }
            "--keep-srp" => {
                srp_opts.keep_srp = true;
                i += 1;
            }
            "--srp-text" => {
                srp_opts.srp_text = true;
                i += 1;
            }
            "--provenance" => {
                srp_opts.provenance = true;
                i += 1;
            }
            "--workers" => {
                if i + 1 >= args.len() {
                    eprintln!("ERROR: --workers requires a positive integer argument");
                    print_usage();
                    std::process::exit(1);
                }
                match args[i + 1].parse::<usize>() {
                    Ok(n) if n >= 1 => {
                        num_workers = n;
                    }
                    _ => {
                        eprintln!(
                            "ERROR: invalid --workers value '{}' (must be integer >= 1)",
                            args[i + 1]
                        );
                        std::process::exit(1);
                    }
                }
                i += 2;
            }
            "--mode" => {
                if i + 1 >= args.len() {
                    eprintln!("ERROR: --mode requires one of: prose, code, entropic");
                    print_usage();
                    std::process::exit(1);
                }
                match DencMode::from_cli_str(&args[i + 1]) {
                    Some(m) => {
                        mode_override = Some(m);
                    }
                    None => {
                        eprintln!(
                            "ERROR: invalid --mode '{}' (expected prose, code, or entropic)",
                            args[i + 1]
                        );
                        std::process::exit(1);
                    }
                }
                i += 2;
            }
            other => {
                eprintln!("ERROR: unknown CLI flag '{}'", other);
                print_usage();
                std::process::exit(1);
            }
        }
    }

    if srp_opts.no_srp && srp_opts.srp_text {
        eprintln!("ERROR: --no-srp and --srp-text cannot be combined");
        std::process::exit(1);
    }

    let config = PipelineConfig {
        num_workers,
        srp_opts,
        mode_override,
        verbose,
        ..PipelineConfig::default()
    };

    if let Err(err) = try_encode_pipeline_with_config(input_path, output_path, config) {
        eprintln!("ERROR: {}", err);
        std::process::exit(1);
    }
}
