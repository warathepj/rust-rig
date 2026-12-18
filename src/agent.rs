use std::fmt;
use std::future::Future;

use rig::agent::{Agent, AgentBuilder};
use rig::completion::PromptError;
use rig::providers::openai::OpenAI;
use rig::providers::openrouter;

use crate::config::Config;

pub const TUTOR_PREAMBLE: &str = "คุณคือ Rust Tutor ตอบคำถามเกี่ยวกับ Rust เป็นภาษาไทย \
อย่างกระชับ ถูกต้อง และยกตัวอย่างโค้ดเมื่อจำเป็น";

pub const RAG_PREAMBLE: &str = "คุณคือ Rust Tutor ที่ตอบคำถามจากเอกสารอ้างอิงที่ผู้ใช้ให้มา \
ใช้ข้อมูลจากแหล่งอ้างอิงที่มีหมายเลขเท่านั้น ห้ามแต่งข้อเท็จจริงเพิ่มเติม \
อ้างอิงแหล่งที่มาทุกครั้งที่ใช้ข้อมูลด้วยรูปแบบ [1], [2] ตามหมายเลขแหล่งอ้างอิง \
หากแหล่งอ้างอิงไม่มีคำตอบ ให้บอกอย่างชัดเจนว่าไม่พบข้อมูลในเอกสาร \
ตอบเป็นภาษาไทยอย่างกระชับ ถูกต้อง และยกตัวอย่างโค้ดเมื่อจำเป็น";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TutorErrorKind {
    Provider,
    Other,
}

impl TutorErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TutorError {
    kind: TutorErrorKind,
}

impl TutorError {
    pub fn new(kind: TutorErrorKind) -> Self {
        Self { kind }
    }

    pub fn kind(self) -> TutorErrorKind {
        self.kind
    }
}

impl fmt::Display for TutorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            TutorErrorKind::Provider => write!(f, "the model provider request failed"),
            TutorErrorKind::Other => write!(f, "the tutor request failed"),
        }
    }
}

impl std::error::Error for TutorError {}

pub trait Tutor: Send + Sync + 'static {
    fn answer(&self, question: String) -> impl Future<Output = Result<String, TutorError>> + Send;

    fn answer_with_context(
        &self,
        question: String,
        context: String,
    ) -> impl Future<Output = Result<String, TutorError>> + Send;
}

pub struct RigTutor {
    client: OpenAI,
    model_name: String,
}

impl RigTutor {
    pub fn from_config(config: &Config) -> Self {
        Self {
            client: openrouter::new(config.openrouter_api_key()),
            model_name: config.model_name.clone(),
        }
    }

    fn build_agent(&self, preamble: &str) -> Agent {
        let model = self.client.completion(&self.model_name);
        AgentBuilder::new(model)
            .name("rust-tutor")
            .preamble(preamble)
            .build()
    }
}

impl Tutor for RigTutor {
    async fn answer(&self, question: String) -> Result<String, TutorError> {
        let agent = self.build_agent(TUTOR_PREAMBLE);
        let response = agent
            .prompt(question)
            .await
            .map_err(|error| TutorError::new(map_prompt_error(&error)))?;

        Ok(response.output())
    }

    async fn answer_with_context(
        &self,
        question: String,
        context: String,
    ) -> Result<String, TutorError> {
        let agent = self.build_agent(RAG_PREAMBLE);
        let prompt = build_rag_prompt(&question, &context);
        let response = agent
            .prompt(prompt)
            .await
            .map_err(|error| TutorError::new(map_prompt_error(&error)))?;

        Ok(response.output())
    }
}

pub fn build_rag_prompt(question: &str, context: &str) -> String {
    format!(
        "Sources:\n{context}\n\nQuestion: {question}\n\n\
         Answer using only the numbered sources above and cite them like [1]. \
         If the sources do not contain the answer, say that no relevant information was found."
    )
}

fn map_prompt_error(error: &PromptError) -> TutorErrorKind {
    match error {
        // Rig can surface a dispatch failure either directly or as a report.
        PromptError::Provider(_) | PromptError::Report(_) => TutorErrorKind::Provider,
        _ => TutorErrorKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rag_prompt_contains_context_and_question() {
        let prompt = build_rag_prompt("What is ownership?", "[1] Notes\nOwnership is unique.");
        assert!(prompt.contains("[1] Notes"));
        assert!(prompt.contains("Ownership is unique."));
        assert!(prompt.contains("What is ownership?"));
        assert!(prompt.contains("cite them like [1]"));
    }
}
