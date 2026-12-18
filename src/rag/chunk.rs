#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkOptions {
    pub max_chars: usize,
    pub overlap_chars: usize,
}

impl ChunkOptions {
    pub fn new(max_chars: usize, overlap_chars: usize) -> Self {
        Self {
            max_chars,
            overlap_chars,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentChunk {
    pub chunk_index: usize,
    pub heading: Option<String>,
    pub content: String,
}

pub fn chunk_document(content: &str, markdown: bool, options: ChunkOptions) -> Vec<DocumentChunk> {
    if options.max_chars == 0 {
        return Vec::new();
    }

    let max_chars = options.max_chars;
    let overlap_chars = options.overlap_chars.min(max_chars.saturating_sub(1));
    let sections = if markdown {
        split_markdown_sections(content)
    } else {
        vec![Section {
            heading: None,
            body: content.to_owned(),
        }]
    };

    let mut chunks = Vec::new();
    for section in sections {
        let body = section.body.trim();
        if body.is_empty() {
            continue;
        }

        for piece in window_text(body, max_chars, overlap_chars) {
            chunks.push(DocumentChunk {
                chunk_index: chunks.len(),
                heading: section.heading.clone(),
                content: piece,
            });
        }
    }

    chunks
}

#[derive(Debug)]
struct Section {
    heading: Option<String>,
    body: String,
}

fn split_markdown_sections(content: &str) -> Vec<Section> {
    let mut sections = Vec::new();
    let mut heading_stack: Vec<(u8, String)> = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_body = String::new();
    let mut fence: Option<(char, usize)> = None;

    for raw_line in content.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);

        if let Some((marker, count)) = fence {
            current_body.push_str(raw_line);
            if is_closing_fence(line.trim_start(), marker, count) {
                fence = None;
            }
            continue;
        }

        if let Some((marker, count)) = opening_fence(line.trim_start()) {
            fence = Some((marker, count));
            current_body.push_str(raw_line);
            continue;
        }

        if let Some((level, heading)) = parse_heading(line) {
            if !current_body.trim().is_empty() {
                sections.push(Section {
                    heading: current_heading.clone(),
                    body: std::mem::take(&mut current_body),
                });
            } else {
                current_body.clear();
            }

            while heading_stack
                .last()
                .is_some_and(|(existing_level, _)| *existing_level >= level)
            {
                heading_stack.pop();
            }
            heading_stack.push((level, heading.to_owned()));
            current_heading = Some(
                heading_stack
                    .iter()
                    .map(|(_, text)| text.as_str())
                    .collect::<Vec<_>>()
                    .join(" > "),
            );
        } else {
            current_body.push_str(raw_line);
        }
    }

    if !current_body.trim().is_empty() {
        sections.push(Section {
            heading: current_heading,
            body: current_body,
        });
    }

    sections
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let trimmed = line.trim_start();
    let level = trimmed.chars().take_while(|&ch| ch == '#').count();
    if !(1..=6).contains(&level) {
        return None;
    }

    let rest = &trimmed[level..];
    let first = rest.chars().next()?;
    if first != ' ' && first != '\t' {
        return None;
    }

    let heading = rest.trim().trim_end_matches('#').trim();
    if heading.is_empty() {
        None
    } else {
        Some((level as u8, heading))
    }
}

fn opening_fence(trimmed: &str) -> Option<(char, usize)> {
    let marker = trimmed.chars().next()?;
    if marker != '`' && marker != '~' {
        return None;
    }

    let count = trimmed.chars().take_while(|&ch| ch == marker).count();
    (count >= 3).then_some((marker, count))
}

fn is_closing_fence(trimmed: &str, marker: char, count: usize) -> bool {
    let run = trimmed.chars().take_while(|&ch| ch == marker).count();
    run >= count && trimmed[run..].trim().is_empty()
}

fn window_text(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.trim().to_owned()];
    }

    let mut chunks = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let mut end = start.saturating_add(max_chars).min(chars.len());
        if end < chars.len() {
            end = choose_boundary(&chars, start, end);
        }

        let piece: String = chars[start..end].iter().collect();
        let piece = piece.trim();
        if !piece.is_empty() {
            chunks.push(piece.to_owned());
        }

        if end >= chars.len() {
            break;
        }

        let next_start = end.saturating_sub(overlap_chars).max(start + 1);
        start = next_start;
    }

    chunks
}

fn choose_boundary(chars: &[char], start: usize, proposed_end: usize) -> usize {
    let minimum_end = (start + 1).max(start + (proposed_end - start) / 2);

    // Prefer a blank-line paragraph boundary, then a line break, then a
    // sentence boundary, then whitespace, and finally a hard character cut.
    if let Some(index) = (minimum_end..proposed_end)
        .rev()
        .find(|&index| chars[index] == '\n' && chars.get(index + 1) == Some(&'\n'))
    {
        return index;
    }

    if let Some(index) = (minimum_end..proposed_end)
        .rev()
        .find(|&index| chars[index] == '\n')
    {
        return index;
    }

    if let Some(index) = (minimum_end..proposed_end).rev().find(|&index| {
        is_sentence_punctuation(chars[index])
            && chars.get(index + 1).is_none_or(|next| next.is_whitespace())
    }) {
        return index + 1;
    }

    if let Some(index) = (minimum_end..proposed_end)
        .rev()
        .find(|&index| chars[index].is_whitespace())
    {
        return index;
    }

    proposed_end
}

fn is_sentence_punctuation(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '。' | '！' | '？')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(max_chars: usize, overlap_chars: usize) -> ChunkOptions {
        ChunkOptions::new(max_chars, overlap_chars)
    }

    #[test]
    fn empty_input_produces_no_chunks() {
        assert!(chunk_document("   \n\n ", true, options(100, 10)).is_empty());
        assert!(chunk_document("content", true, options(0, 0)).is_empty());
    }

    #[test]
    fn short_documents_become_a_single_chunk() {
        let chunks = chunk_document("Hello Rust", false, options(1000, 150));
        assert_eq!(
            chunks,
            vec![DocumentChunk {
                chunk_index: 0,
                heading: None,
                content: "Hello Rust".to_owned(),
            }]
        );
    }

    #[test]
    fn markdown_headings_become_metadata_and_heading_trail() {
        let markdown = "# Rust\nIntro.\n\n## Ownership\nRules.\n\n### Borrowing\nShared or mutable.\n\n## Cargo\nBuild tool.\n";
        let chunks = chunk_document(markdown, true, options(1000, 0));

        assert_eq!(chunks.len(), 4);
        assert_eq!(chunks[0].heading.as_deref(), Some("Rust"));
        assert_eq!(chunks[0].content, "Intro.");
        assert_eq!(chunks[1].heading.as_deref(), Some("Rust > Ownership"));
        assert_eq!(chunks[1].content, "Rules.");
        assert_eq!(
            chunks[2].heading.as_deref(),
            Some("Rust > Ownership > Borrowing")
        );
        assert_eq!(chunks[3].heading.as_deref(), Some("Rust > Cargo"));
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.chunk_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
    }

    #[test]
    fn headings_inside_code_fences_are_not_section_headings() {
        let markdown = "# Real\n```md\n# Not a heading\n```\nAfter.\n";
        let chunks = chunk_document(markdown, true, options(1000, 0));

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].heading.as_deref(), Some("Real"));
        assert!(chunks[0].content.contains("# Not a heading"));
        assert!(chunks[0].content.contains("After."));
    }

    #[test]
    fn zero_overlap_with_multibyte_text_respects_character_limit() {
        let text = "🙂".repeat(25);
        let chunks = chunk_document(&text, false, options(10, 0));

        assert_eq!(chunks.len(), 3);
        for chunk in &chunks {
            assert!(chunk.content.chars().count() <= 10);
            assert!(chunk.content.chars().all(|ch| ch == '🙂'));
        }
        assert_eq!(chunks[0].content.len(), "🙂".len() * 10);
    }

    #[test]
    fn long_text_overlaps_and_never_exceeds_max_chars() {
        let paragraph = "Rust ownership prevents data races. Borrowing keeps memory safe. ";
        let text = paragraph.repeat(20);
        let chunks = chunk_document(&text, false, options(120, 30));

        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.content.chars().count() <= 120);
        }

        for pair in chunks.windows(2) {
            let previous_len = pair[0].content.chars().count();
            assert!(previous_len > 30);
            let suffix: String = pair[0]
                .content
                .chars()
                .skip(previous_len.saturating_sub(30))
                .collect();
            let suffix = suffix.trim();
            assert!(!suffix.is_empty());
            assert!(pair[1].content.contains(suffix));
        }
    }

    #[test]
    fn paragraph_boundaries_are_preferred_when_splitting() {
        let text = format!(
            "{}\n\n{}",
            "a".repeat(70),
            "Second paragraph with useful details."
        );
        let chunks = chunk_document(&text, false, options(100, 10));

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].content, "a".repeat(70));
        assert!(chunks[1].content.contains("Second paragraph"));
    }

    #[test]
    fn markdown_and_text_split_long_sections_the_same_way() {
        let text = "Sentence one is here. Sentence two follows. Sentence three ends it.";
        let text_chunks = chunk_document(text, false, options(35, 5));
        let markdown_chunks = chunk_document(text, true, options(35, 5));

        assert_eq!(
            text_chunks
                .iter()
                .map(|chunk| &chunk.content)
                .collect::<Vec<_>>(),
            markdown_chunks
                .iter()
                .map(|chunk| &chunk.content)
                .collect::<Vec<_>>()
        );
    }
}
