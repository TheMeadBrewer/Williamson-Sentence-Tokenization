// intake.rs
// Delta v17 — Williamson Sentence Tokenization (WST)
// Unified File Identity Record & 64-Bit OS Mmap Loader
//
// Closes Findings #7, #11, #13 and implements Ledger B5 & F1:
//   - Retires the unwired 10 GB LoadStrategy::Streaming fork (Ledger F1).
//   - Serves as the single source of truth for original_path, file_size,
//     and B5-compliant lowercase extension across SRP bypass, mode_detector,
//     and provenance sidecars.
//
// Verum Super Omnia

use std::fs::File;
use std::path::Path;
use memmap2::Mmap;

/// Locked source-code extension set shared by Pre-SRP bypass (Decision 3 / Finding #11)
/// and `mode_detector` strong Code priors.
pub const CODE_EXTENSIONS: &[&str] = &[
    "rs", "py", "cpp", "js", "java", "go", "c", "h", "sh", "bat", "cmd",
];

/// FileIntake captures immutable file identity metadata for the target input file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileIntake {
    pub original_path: String,
    pub file_size: u64,
    /// Lowercase extension without leading dot (e.g., "rs", "gitignore").
    pub extension: Option<String>,
}

/// Extract extension from filename string (Ledger B5).
/// - Hidden files: ".gitignore" -> Some("gitignore")
/// - Normal: "file.RS" -> Some("rs")
/// - Compound: "archive.tar.gz" -> Some("gz")
/// - No extension: "LICENSE" -> None
/// - Trailing dot: "file." -> None
pub fn extract_extension(name: &str) -> Option<String> {
    if name.starts_with('.') && !name.get(1..).map_or(false, |s| s.contains('.')) {
        let hidden = &name[1..];
        if hidden.is_empty() {
            None
        } else {
            Some(hidden.to_ascii_lowercase())
        }
    } else {
        name.rsplit_once('.')
            .map(|(_, ext)| ext.to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    }
}

/// Returns true iff `ext` (case-insensitive, without leading dot) is a locked
/// source-code extension that must bypass SRP unconditionally and take a Code prior.
#[inline]
pub fn is_code_extension(ext: Option<&str>) -> bool {
    match ext {
        Some(e) => CODE_EXTENSIONS.iter().any(|&c| c.eq_ignore_ascii_case(e)),
        None => false,
    }
}

/// Opens a file, measures size, and extracts its B5-compliant lowercase extension.
///
/// Contracts:
/// - Leading-dot filenames (e.g., ".gitignore") return the name as the extension ("gitignore").
/// - Fails with specific error prefixes for open or metadata failures.
pub fn get_file_intake(path: &str) -> Result<FileIntake, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open file: {}", e))?;
    let metadata = file
        .metadata()
        .map_err(|e| format!("Failed to get metadata: {}", e))?;
    let file_size = metadata.len();

    let extension = Path::new(path)
        .file_name()
        .and_then(|os_str| os_str.to_str())
        .and_then(extract_extension);

    Ok(FileIntake {
        original_path: path.to_string(),
        file_size,
        extension,
    })
}

/// Creates a unified 64-bit read-only OS memory map of the target file (Ledger F1).
///
/// Note: Callers should handle 0-byte files prior to mapping (empty files cannot
/// be mapped on all OS kernels and emit an empty DENC container directly).
pub fn load_mmap(path: &str) -> Result<Mmap, String> {
    let file = File::open(path).map_err(|e| format!("Failed to mmap file: {}", e))?;
    unsafe { Mmap::map(&file).map_err(|e| format!("Failed to mmap file: {}", e)) }
}

/// Preserved V16 floor alias for `load_mmap` (Ledger Rule 3).
#[inline]
pub fn load_direct(path: &str) -> Result<Mmap, String> {
    load_mmap(path)
}

/// Prints timestamped intake metadata to stderr.
pub fn log_intake(intake: &FileIntake) {
    use std::time::SystemTime;
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() % 86400;
    let ts = format!(
        "[{:02}:{:02}:{:02}]",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    );

    let human_size = if intake.file_size >= 1_000_000_000_000 {
        format!("{:.2} TB", intake.file_size as f64 / 1e12)
    } else if intake.file_size >= 1_000_000_000 {
        format!("{:.2} GB", intake.file_size as f64 / 1e9)
    } else if intake.file_size >= 1_000_000 {
        format!("{:.2} MB", intake.file_size as f64 / 1e6)
    } else {
        format!("{:.2} KB", intake.file_size as f64 / 1e3)
    };

    eprintln!("{} file:     {}", ts, intake.original_path);
    eprintln!("{} size:     {} ({})", ts, intake.file_size, human_size);
    eprintln!("{} strategy: Unified64BitMmap", ts);
    eprintln!(
        "{} ext:      {}",
        ts,
        intake.extension.as_deref().unwrap_or("(none)")
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn make_temp_file(content: &[u8]) -> (std::path::PathBuf, usize) {
        let mut path = std::env::temp_dir();
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        path.push(format!(
            "delta_v17_intake_test_{}_{}.tmp",
            std::process::id(),
            seq
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(content).unwrap();
        let len = content.len();
        (path, len)
    }

    #[test]
    fn test_get_file_intake_valid() {
        let (path, len) = make_temp_file(b"test data");
        let path_str = path.to_str().unwrap();
        let intake = get_file_intake(path_str).unwrap();
        assert_eq!(intake.original_path, path_str);
        assert_eq!(intake.file_size, len as u64);
        assert_eq!(intake.extension.as_deref(), Some("tmp"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_missing_file() {
        let err = get_file_intake("non_existent_file_delta_v17.txt")
            .err()
            .unwrap();
        assert!(err.starts_with("Failed to open file: "));
    }

    #[test]
    fn test_extensions() {
        assert_eq!(extract_extension("test.RS"), Some("rs".to_string()));
        assert_eq!(extract_extension("LICENSE"), None);
        assert_eq!(
            extract_extension(".gitignore"),
            Some("gitignore".to_string())
        );
        assert_eq!(extract_extension(".bashrc.bak"), Some("bak".to_string()));
        assert_eq!(extract_extension("."), None);
        assert_eq!(extract_extension("file"), None);
        assert_eq!(extract_extension("file."), None);
        assert_eq!(extract_extension("archive.tar.gz"), Some("gz".to_string()));
    }

    #[test]
    fn test_is_code_extension() {
        for &ext in CODE_EXTENSIONS {
            assert!(is_code_extension(Some(ext)));
        }
        assert!(is_code_extension(Some("RS")));
        assert!(is_code_extension(Some("Py")));
        assert!(!is_code_extension(Some("txt")));
        assert!(!is_code_extension(Some("json")));
        assert!(!is_code_extension(Some("jsonl")));
        assert!(!is_code_extension(Some("md")));
        assert!(!is_code_extension(None));
    }

    #[test]
    fn test_load_direct_and_mmap() {
        let (path, _) = make_temp_file(b"hello world");
        let mmap = load_direct(path.to_str().unwrap()).unwrap();
        assert_eq!(&mmap[..], b"hello world");
        let mmap2 = load_mmap(path.to_str().unwrap()).unwrap();
        assert_eq!(&mmap2[..], b"hello world");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_load_direct_missing() {
        let err = load_direct("no_such_file_v17.bin").err().unwrap();
        assert!(err.starts_with("Failed to mmap file: "));
    }
}
