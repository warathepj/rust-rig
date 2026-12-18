use std::path::Path;

use super::RagError;

pub const MAX_DOCUMENT_BYTES: usize = 1024 * 1024;
pub const MAX_TITLE_CHARS: usize = 200;
const MAX_FILENAME_CHARS: usize = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentFormat {
    Markdown,
    Text,
}

impl DocumentFormat {
    pub fn from_filename(filename: &str) -> Result<Self, RagError> {
        let extension = Path::new(filename)
            .extension()
            .and_then(|value| value.to_str())
            .map(str::to_ascii_lowercase);

        match extension.as_deref() {
            Some("md" | "markdown") => Ok(Self::Markdown),
            Some("txt") => Ok(Self::Text),
            _ => Err(RagError::unsupported_document_type()),
        }
    }

    pub fn is_markdown(self) -> bool {
        matches!(self, Self::Markdown)
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Text => "txt",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedDocument {
    pub source_filename: String,
    pub title: String,
    pub format: DocumentFormat,
    pub content: String,
}

pub fn validate_document(
    filename: &str,
    title: Option<&str>,
    bytes: &[u8],
) -> Result<ValidatedDocument, RagError> {
    let source_filename = validate_filename(filename)?;
    let format = DocumentFormat::from_filename(&source_filename)?;

    if bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(RagError::document_too_large());
    }

    if bytes.is_empty() {
        return Err(RagError::invalid("document must not be empty"));
    }

    let content = std::str::from_utf8(bytes)
        .map_err(|_| RagError::invalid("document must be valid UTF-8 text"))?
        .to_owned();

    if content.trim().is_empty() {
        return Err(RagError::invalid(
            "document must contain non-whitespace content",
        ));
    }

    let title = match title.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => value.to_owned(),
        None => source_filename.clone(),
    };

    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(RagError::invalid(format!(
            "document title must be at most {MAX_TITLE_CHARS} characters"
        )));
    }

    if title.chars().any(char::is_control) {
        return Err(RagError::invalid(
            "document title must not contain control characters",
        ));
    }

    Ok(ValidatedDocument {
        source_filename,
        title,
        format,
        content,
    })
}

fn validate_filename(raw: &str) -> Result<String, RagError> {
    let filename = raw.trim();

    if filename.is_empty() {
        return Err(RagError::invalid("document filename must not be empty"));
    }

    if filename.chars().count() > MAX_FILENAME_CHARS {
        return Err(RagError::invalid(format!(
            "document filename must be at most {MAX_FILENAME_CHARS} characters"
        )));
    }

    if filename == "."
        || filename == ".."
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
        || filename.chars().any(char::is_control)
    {
        return Err(RagError::invalid(
            "document filename must be a plain file name without path components",
        ));
    }

    Ok(filename.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_markdown_and_text_extensions_case_insensitively() {
        assert_eq!(
            DocumentFormat::from_filename("notes.md").unwrap(),
            DocumentFormat::Markdown
        );
        assert_eq!(
            DocumentFormat::from_filename("notes.MARKDOWN").unwrap(),
            DocumentFormat::Markdown
        );
        assert_eq!(
            DocumentFormat::from_filename("notes.txt").unwrap(),
            DocumentFormat::Text
        );
    }

    #[test]
    fn rejects_unsupported_extensions() {
        for filename in ["notes.pdf", "notes", "notes.html", "notes.md.exe"] {
            let error = validate_document(filename, None, b"hello").unwrap_err();
            assert_eq!(
                error.kind(),
                super::super::RagErrorKind::UnsupportedDocumentType
            );
        }
    }

    #[test]
    fn rejects_path_traversal_and_empty_filenames() {
        for filename in [
            "../notes.md",
            "dir/notes.md",
            "dir\\notes.md",
            "",
            "..",
            ".",
        ] {
            let error = validate_document(filename, None, b"hello").unwrap_err();
            assert_eq!(error.kind(), super::super::RagErrorKind::InvalidDocument);
        }
    }

    #[test]
    fn rejects_empty_and_invalid_utf8_documents() {
        let empty = validate_document("notes.md", None, b"").unwrap_err();
        assert_eq!(empty.kind(), super::super::RagErrorKind::InvalidDocument);

        let whitespace = validate_document("notes.md", None, b" \n\t ").unwrap_err();
        assert_eq!(
            whitespace.kind(),
            super::super::RagErrorKind::InvalidDocument
        );

        let invalid_utf8 = validate_document("notes.md", None, &[0xff, 0xfe]).unwrap_err();
        assert_eq!(
            invalid_utf8.kind(),
            super::super::RagErrorKind::InvalidDocument
        );
    }

    #[test]
    fn rejects_documents_over_the_size_limit() {
        let bytes = vec![b'a'; MAX_DOCUMENT_BYTES + 1];
        let error = validate_document("notes.txt", None, &bytes).unwrap_err();
        assert_eq!(error.kind(), super::super::RagErrorKind::DocumentTooLarge);
    }

    #[test]
    fn defaults_title_to_filename_and_accepts_an_explicit_title() {
        let default_title = validate_document("rust-notes.md", Some("  "), b"# Ownership").unwrap();
        assert_eq!(default_title.title, "rust-notes.md");
        assert_eq!(default_title.source_filename, "rust-notes.md");
        assert_eq!(default_title.format, DocumentFormat::Markdown);

        let explicit =
            validate_document("rust-notes.md", Some("  Rust Notes  "), b"content").unwrap();
        assert_eq!(explicit.title, "Rust Notes");
    }

    #[test]
    fn rejects_oversized_titles() {
        let title = "a".repeat(MAX_TITLE_CHARS + 1);
        let error = validate_document("notes.md", Some(&title), b"content").unwrap_err();
        assert_eq!(error.kind(), super::super::RagErrorKind::InvalidDocument);
    }
}
