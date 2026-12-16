// record_writer.rs
// Delta v16 — Williamson Sentence Tokenization (WST)
// Section: Record Writer
// Locked Spec — Tetrad Final — March 07, 2026
// Verum Super Omnia

use std::fs::File;
use std::io::{self, BufWriter, Write};

// ────────────────────────────────────────────────────────────────────────────────
// Record Writer: tag + varint(len) + payload
// Header written at construction, single 0xE0 sentinel on finish
// ────────────────────────────────────────────────────────────────────────────────

pub struct RecordWriter {
    inner: BufWriter<File>,
}

impl RecordWriter {
    /// Opens file, writes DENC header (magic + version 0x01 + header_len=0)
    pub fn new(path: impl AsRef<std::path::Path>, buf_capacity: usize) -> io::Result<Self> {
        let file = File::create(path)?;
        let mut inner = BufWriter::with_capacity(buf_capacity, file);

        // Header: DENC + version + varint 0x00
        inner.write_all(b"DENC")?;
        inner.write_all(&[0x01])?;  // version
        inner.write_all(&[0x00])?;  // header_len varint=0

        Ok(Self { inner })
    }

    /// Convenience constructor with default 128 KiB buffer
    pub fn new_default(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        Self::new(path, 128 * 1024)
    }

    /// Writes one record: tag + varint(len) + payload
    /// Rejects tag 0xE0 (reserved for END sentinel)
    pub fn write_record(&mut self, tag: u8, payload: &[u8]) -> io::Result<()> {
        if tag == 0xE0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "0xE0 is reserved for END sentinel",
            ));
        }

        self.inner.write_all(&[tag])?;

        // Base-128 varint length
        let mut len = payload.len() as u64;
        loop {
            let mut byte = (len & 0x7F) as u8;
            len >>= 7;
            if len != 0 {
                byte |= 0x80;
            }
            self.inner.write_all(&[byte])?;
            if len == 0 {
                break;
            }
        }

        self.inner.write_all(payload)?;
        Ok(())
    }

    /// Writes pre-formatted bytes directly — for use by the pipeline committer
    /// which has already encoded tag + varint + payload into a slot buffer.
    pub fn write_raw(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.write_all(data)
    }

    /// Writes END sentinel (single byte 0xE0) and flushes
    pub fn finish(mut self) -> io::Result<()> {
        self.inner.write_all(&[0xE0])?;
        self.inner.flush()?;
        Ok(())
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Unit Tests (std-only, unique temp file names)
// ────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{remove_file, File as StdFile};
    use std::io::Read;
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        use std::time::SystemTime;
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let mut path = std::env::temp_dir();
        path.push(format!("{}_{}_{}", name, pid, nanos));
        path
    }

    #[test]
    fn header_and_sentinel() {
        let path = temp_path("denc_test");
        let mut w = RecordWriter::new(&path, 8192).unwrap();

        w.write_record(0x01, b"hello").unwrap();
        w.finish().unwrap();

        let mut f = StdFile::open(&path).unwrap();
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();

        // DENC 01 00 01 05 hello E0
        assert_eq!(buf, b"DENC\x01\x00\x01\x05hello\xE0");

        remove_file(&path).ok();
    }

    #[test]
    fn varint_long_length() {
        let path = temp_path("denc_varint");
        let mut w = RecordWriter::new(&path, 8192).unwrap();

        let payload = vec![b'x'; 300];
        w.write_record(0x42, &payload).unwrap();
        w.finish().unwrap();

        let mut f = StdFile::open(&path).unwrap();
        let mut buf = [0u8; 9];
        f.read_exact(&mut buf).unwrap();

        // DENC 01 00 42 AC 02
        assert_eq!(&buf, b"DENC\x01\x00B\xAC\x02");

        remove_file(&path).ok();
    }

    #[test]
    fn rejects_reserved_tag() {
        let path = temp_path("denc_reject");
        let mut w = RecordWriter::new(&path, 8192).unwrap();

        let err = w.write_record(0xE0, b"invalid").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("reserved for END sentinel"));

        remove_file(&path).ok();
    }
}
