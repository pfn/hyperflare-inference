/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI & vLLM-Omni Speech HTTP API (`/v1/audio/speech`, `/v1/audio/voices`)
//! backed by autoregressive `AUDIO_PCM_F32` streaming and a filesystem voice store.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    body::Body,
    extract::{Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    HttpState, ServingRuntime, http,
    protocol::Protocol,
    runtime::{GenerationEvent, ModelRuntime, Prompt},
};
use crate::{
    AdmissionError, Error, Result,
    model::{CoreParameters, Modality, PreparedAudioInput, PromptData, SamplingParameters},
};

/// Maximum aggregate bytes retained in the custom voice store (1 GiB).
pub const DEFAULT_VOICE_STORE_MAX_BYTES: u64 = 1 << 30;
/// Maximum number of stored custom voices.
pub const DEFAULT_VOICE_STORE_MAX_VOICES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRecord {
    pub id: String,
    pub object: String,
    pub name: String,
    pub created_at: u64,
    pub sample_rate: u32,
    pub channels: u8,
    pub samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

/// Filesystem-indexed store for uploaded zero-shot voice-cloning references.
///
/// Each voice is persisted as `<dir>/<id>.json` and `<dir>/<id>.wav`.
pub struct VoiceStore {
    dir: PathBuf,
    max_bytes: u64,
    max_voices: usize,
    counter: AtomicU64,
    lock: Mutex<()>,
}

impl VoiceStore {
    pub fn new(dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&dir)
            .map_err(|e| Error::from(format!("failed to create audio voices directory: {e}")))?;
        Ok(Self {
            dir,
            max_bytes: DEFAULT_VOICE_STORE_MAX_BYTES,
            max_voices: DEFAULT_VOICE_STORE_MAX_VOICES,
            counter: AtomicU64::new(1),
            lock: Mutex::new(()),
        })
    }

    fn next_id(&self) -> String {
        let now = unix_now_secs();
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("voice_{now:x}_{seq:04x}")
    }

    fn validate_id(id: &str) -> Result<()> {
        if !id.starts_with("voice_")
            || id.len() > 80
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        Ok(())
    }

    fn meta_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn wav_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.wav"))
    }

    pub fn list(&self) -> Vec<VoiceRecord> {
        let _guard = self.lock.lock().unwrap();
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(record) = serde_json::from_slice::<VoiceRecord>(&bytes) {
                    if self.wav_path(&record.id).is_file() {
                        out.push(record);
                    }
                }
            }
        }
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        out
    }

    pub fn get(&self, id: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        Self::validate_id(id)?;
        let _guard = self.lock.lock().unwrap();
        let meta_path = self.meta_path(id);
        let wav_path = self.wav_path(id);
        if !meta_path.is_file() || !wav_path.is_file() {
            return Ok(None);
        }
        let meta_bytes = fs::read(&meta_path)
            .map_err(|e| Error::from(format!("failed to read voice metadata: {e}")))?;
        let record: VoiceRecord = serde_json::from_slice(&meta_bytes)
            .map_err(|e| Error::from(format!("corrupt voice metadata: {e}")))?;
        let wav_bytes = fs::read(&wav_path)
            .map_err(|e| Error::from(format!("failed to read voice audio: {e}")))?;
        let decoded = tinymp4::decode_wav(&wav_bytes)
            .map_err(|e| Error::from(format!("corrupt stored voice WAV: {e}")))?;
        let samples_per_channel = decoded.planar.len() / usize::from(decoded.channels).max(1);
        let audio = PreparedAudioInput {
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples_per_channel,
            planar: decoded.planar,
        };
        Ok(Some((record, audio)))
    }

    pub fn insert(
        &self,
        name: String,
        ref_text: Option<String>,
        audio: &PreparedAudioInput,
    ) -> Result<VoiceRecord> {
        let _guard = self.lock.lock().unwrap();
        let existing = self.list_unlocked();
        if existing.len() >= self.max_voices {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store is full; delete unused voices first",
            ));
        }
        let wav_bytes = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            planar: &audio.planar,
        })
        .map_err(|e| Error::from(format!("failed to encode reference WAV: {e}")))?;
        let current_bytes: u64 = existing
            .iter()
            .filter_map(|r| fs::metadata(self.wav_path(&r.id)).ok().map(|m| m.len()))
            .sum();
        if current_bytes.saturating_add(wav_bytes.len() as u64) > self.max_bytes {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store byte quota exceeded; delete unused voices first",
            ));
        }
        let id = self.next_id();
        let record = VoiceRecord {
            id: id.clone(),
            object: "audio.voice".to_owned(),
            name,
            created_at: unix_now_secs(),
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            samples: audio.samples_per_channel,
            ref_text,
        };
        let meta_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| Error::from(format!("failed to serialize voice metadata: {e}")))?;
        atomic_write(&self.wav_path(&id), &wav_bytes)?;
        atomic_write(&self.meta_path(&id), &meta_bytes)?;
        Ok(record)
    }

    pub fn delete(&self, id: &str) -> Result<bool> {
        Self::validate_id(id)?;
        let _guard = self.lock.lock().unwrap();
        let meta_path = self.meta_path(id);
        let wav_path = self.wav_path(id);
        if !meta_path.is_file() && !wav_path.is_file() {
            return Ok(false);
        }
        let _ = fs::remove_file(&meta_path);
        let _ = fs::remove_file(&wav_path);
        Ok(true)
    }

    fn list_unlocked(&self) -> Vec<VoiceRecord> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(record) = serde_json::from_slice::<VoiceRecord>(&bytes) {
                    out.push(record);
                }
            }
        }
        out
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut file = fs::File::create(&tmp)
        .map_err(|e| Error::from(format!("failed to create temp file: {e}")))?;
    file.write_all(bytes)
        .map_err(|e| Error::from(format!("failed to write temp file: {e}")))?;
    file.sync_all()
        .map_err(|e| Error::from(format!("failed to sync temp file: {e}")))?;
    fs::rename(&tmp, path).map_err(|e| Error::from(format!("failed to rename temp file: {e}")))?;
    Ok(())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioResponseFormat {
    Wav,
    Pcm,
    Flac,
}

impl AudioResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("wav").trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "pcm" => Ok(Self::Pcm),
            "flac" => Ok(Self::Flac),
            "mp3" | "opus" | "aac" => Err(Error::admission(
                AdmissionError::Feature,
                "unsupported audio response_format; supported formats are wav, pcm, and flac",
            )),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unknown audio response_format {other:?}"),
            )),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::Flac => "audio/flac",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamFormat {
    Audio,
    Sse,
}

impl StreamFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("audio").trim().to_ascii_lowercase().as_str() {
            "audio" => Ok(Self::Audio),
            "sse" => Ok(Self::Sse),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported stream_format {other:?}; expected \"audio\" or \"sse\""),
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VoiceSelector {
    Name(String),
    Object { id: String },
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    input: String,
    #[serde(default)]
    voice: Option<VoiceSelector>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_format: Option<String>,
    #[serde(default)]
    ref_audio: Option<String>,
    #[serde(default)]
    ref_text: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    core_parameters: Option<CoreParameters>,
}

fn require_audio_speech(state: &HttpState) -> Result<&Arc<ModelRuntime>> {
    if !state.capabilities.produces(Modality::Audio) || state.capabilities.audio_outputs.is_empty()
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio speech generation is not supported by this model core",
        ));
    }
    match &state.runtime {
        ServingRuntime::Text { model, .. } => Ok(model),
        ServingRuntime::Diffusion(_) => Err(Error::admission(
            AdmissionError::Feature,
            "autoregressive audio speech generation is not supported by this model core",
        )),
    }
}

fn decode_and_prepare_reference_audio(
    state: &HttpState,
    wav_bytes: &[u8],
) -> Result<PreparedAudioInput> {
    let speech = state.capabilities.speech.as_ref().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        )
    })?;
    if !speech.voice_cloning {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    let decoded = tinymp4::decode_wav(wav_bytes).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid reference WAV audio: {e}"),
        )
    })?;
    let planar = tinymp4::resample_planar_f32(
        &decoded.planar,
        decoded.channels,
        decoded.sample_rate,
        speech.audio_input_channels,
        speech.audio_input_sample_rate,
    )
    .map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("failed to resample reference audio: {e}"),
        )
    })?;
    let samples = planar.len() / usize::from(speech.audio_input_channels).max(1);
    if samples < 16 || samples > speech.audio_input_max_samples {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "reference audio length ({samples} samples at {} Hz) must be between 16 and {} samples",
                speech.audio_input_sample_rate, speech.audio_input_max_samples
            ),
        ));
    }
    Ok(PreparedAudioInput {
        sample_rate: speech.audio_input_sample_rate,
        channels: speech.audio_input_channels,
        planar,
        samples_per_channel: samples,
    })
}

fn decode_base64_audio(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_, b64)) = rest.split_once(";base64,") else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "ref_audio data URI must be base64-encoded",
            ));
        };
        b64
    } else {
        trimmed
    };
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("invalid base64 in ref_audio: {e}"),
            )
        })
}

fn error_response(error: &Error) -> Response {
    let status = match error {
        Error::Admission(AdmissionError::Invalid(_))
        | Error::Admission(AdmissionError::Feature(_)) => StatusCode::BAD_REQUEST,
        Error::Admission(AdmissionError::Capacity(_)) => StatusCode::TOO_MANY_REQUESTS,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    http::error(Protocol::Chat, status, error.to_string())
}

/// `GET /v1/audio/voices`
pub(super) async fn list_voices(State(state): State<Arc<HttpState>>) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let speech = state.capabilities.speech.as_ref();
    let uploaded = state
        .voice_store
        .as_ref()
        .map(|store| store.list())
        .unwrap_or_default();
    let body = json!({
        "voices": speech.map(|s| s.voices.clone()).unwrap_or_default(),
        "default_voice": speech.map(|s| s.default_voice.clone()).unwrap_or_default(),
        "languages": speech.map(|s| s.languages.clone()).unwrap_or_default(),
        "default_language": speech.map(|s| s.default_language.clone()).unwrap_or_default(),
        "supports_instructions": speech.is_some_and(|s| s.supports_instructions),
        "voice_cloning": speech.is_some_and(|s| s.voice_cloning),
        "uploaded_voices": uploaded,
    });
    (StatusCode::OK, Json(body)).into_response()
}

/// `POST /v1/audio/voices`
pub(super) async fn create_voice(
    State(state): State<Arc<HttpState>>,
    mut multipart: Multipart,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(speech) = state.capabilities.speech.as_ref().filter(|s| s.voice_cloning) else {
        return error_response(
            &Error::admission(
                AdmissionError::Feature,
                "voice cloning is not supported by this model core",
            ),
        );
    };
    let Some(store) = state.voice_store.as_ref() else {
        return error_response(
            &Error::admission(
                AdmissionError::Feature,
                "custom voice storage is not configured",
            ),
        );
    };

    let mut name: Option<String> = None;
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut ref_text: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let field_name = field.name().unwrap_or("").to_owned();
        match field_name.as_str() {
            "name" => match field.text().await {
                Ok(text) => name = Some(text.trim().to_owned()),
                Err(e) => {
                    return error_response(
                        &Error::admission(AdmissionError::Invalid, format!("invalid name: {e}")),
                    );
                }
            },
            "audio_sample" => match field.bytes().await {
                Ok(bytes) => audio_bytes = Some(bytes.to_vec()),
                Err(e) => {
                    return error_response(
                        &Error::admission(
                            AdmissionError::Invalid,
                            format!("failed to read audio_sample: {e}"),
                        ),
                    );
                }
            },
            "ref_text" => match field.text().await {
                Ok(text) => {
                    let trimmed = text.trim().to_owned();
                    if !trimmed.is_empty() {
                        ref_text = Some(trimmed);
                    }
                }
                Err(e) => {
                    return error_response(
                        &Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid ref_text: {e}"),
                        ),
                    );
                }
            },
            // Accepted for OpenAI SDK compatibility.
            "type" | "consent" => {
                let _ = field.bytes().await;
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    let Some(name) = name.filter(|n| !n.is_empty()) else {
        return error_response(
            &Error::admission(AdmissionError::Invalid, "name is required"),
        );
    };
    let Some(wav_bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        return error_response(
            &Error::admission(AdmissionError::Invalid, "audio_sample is required"),
        );
    };
    if ref_text.is_some() && !speech.supports_ref_text {
        return error_response(
            &Error::admission(
                AdmissionError::Feature,
                "ref_text is not supported by this model core",
            ),
        );
    }

    let prepared = match decode_and_prepare_reference_audio(&state, &wav_bytes) {
        Ok(audio) => audio,
        Err(error) => return error_response(&error),
    };
    match store.insert(name, ref_text, &prepared) {
        Ok(record) => (StatusCode::OK, Json(record)).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `DELETE /v1/audio/voices/{voice_id}`
pub(super) async fn delete_voice(
    State(state): State<Arc<HttpState>>,
    AxumPath(voice_id): AxumPath<String>,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(store) = state.voice_store.as_ref() else {
        return error_response(
            &Error::admission(
                AdmissionError::Feature,
                "custom voice storage is not configured",
            ),
        );
    };
    match store.delete(&voice_id) {
        Ok(true) => (
            StatusCode::OK,
            Json(json!({
                "id": voice_id,
                "object": "audio.voice.deleted",
                "deleted": true,
            })),
        )
            .into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("voice {voice_id:?} not found"),
                    "type": "invalid_request_error",
                    "code": "not_found",
                }
            })),
        )
            .into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/audio/speech`
pub(super) async fn create_speech(
    State(state): State<Arc<HttpState>>,
    request: Request,
) -> Response {
    let body = match axum::body::to_bytes(request.into_body(), state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(e) => {
            return error_response(
                &Error::admission(AdmissionError::Invalid, format!("invalid request body: {e}")),
            );
        }
    };
    let req: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(e) => {
            return error_response(
                &Error::admission(AdmissionError::Invalid, format!("invalid JSON: {e}")),
            );
        }
    };
    match handle_speech(state, req).await {
        Ok(response) => response,
        Err(error) => error_response(&error),
    }
}

async fn handle_speech(
    state: Arc<HttpState>,
    req: SpeechRequest,
) -> Result<Response> {
    let runtime = require_audio_speech(&state)?.clone();
    if let Some(model) = req.model.as_deref() {
        if !state.served_names.iter().any(|name| name == model) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("unknown model {model:?}"),
            ));
        }
    }
    if req.input.trim().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input text must not be empty",
        ));
    }

    let format = AudioResponseFormat::parse(req.response_format.as_deref())?;
    let stream_format = StreamFormat::parse(req.stream_format.as_deref())?;
    let streaming = req.stream.unwrap_or(false) || stream_format == StreamFormat::Sse;

    let speech = state.capabilities.speech.as_ref();
    let audio_variant = state
        .capabilities
        .audio_outputs
        .iter()
        .find(|v| v.default_variant)
        .or_else(|| state.capabilities.audio_outputs.first())
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "no audio output variant declared by this model core",
            )
        })?
        .clone();

    if req.instructions.as_deref().is_some_and(|s| !s.is_empty())
        && !speech.is_some_and(|s| s.supports_instructions)
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "instructions are not supported by this model core",
        ));
    }

    // Resolve voice (preset or uploaded custom voice) and inline ref_audio.
    let mut voice_index: Option<i32> = None;
    let mut audio_reference: Option<PreparedAudioInput> = None;
    let mut resolved_ref_text: Option<String> = req.ref_text.clone();

    if let Some(ref_audio_b64) = req.ref_audio.as_deref() {
        let wav_bytes = decode_base64_audio(ref_audio_b64)?;
        audio_reference = Some(decode_and_prepare_reference_audio(&state, &wav_bytes)?);
    }

    match req.voice {
        Some(VoiceSelector::Object { id }) => {
            if audio_reference.is_some() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "cannot specify both a custom voice id and inline ref_audio",
                ));
            }
            let Some(store) = state.voice_store.as_ref() else {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "custom voice storage is not configured",
                ));
            };
            let Some((record, audio)) = store.get(&id)? else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("custom voice {id:?} not found"),
                ));
            };
            audio_reference = Some(audio);
            if resolved_ref_text.is_none() {
                resolved_ref_text = record.ref_text;
            }
        }
        Some(VoiceSelector::Name(name)) => {
            if let Some(voices) = speech.map(|s| &s.voices) {
                if let Some(idx) = voices.iter().position(|v| v == &name) {
                    voice_index = Some(idx as i32);
                } else if name.starts_with("voice_") {
                    if audio_reference.is_some() {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            "cannot specify both a custom voice id and inline ref_audio",
                        ));
                    }
                    let Some(store) = state.voice_store.as_ref() else {
                        return Err(Error::admission(
                            AdmissionError::Feature,
                            "custom voice storage is not configured",
                        ));
                    };
                    let Some((record, audio)) = store.get(&name)? else {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!("voice {name:?} not found"),
                        ));
                    };
                    audio_reference = Some(audio);
                    if resolved_ref_text.is_none() {
                        resolved_ref_text = record.ref_text;
                    }
                } else if !voices.is_empty() {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unknown voice {name:?}"),
                    ));
                }
            }
        }
        None => {
            if audio_reference.is_none() {
                if let Some(s) = speech {
                    if !s.default_voice.is_empty() {
                        voice_index = s
                            .voices
                            .iter()
                            .position(|v| v == &s.default_voice)
                            .map(|i| i as i32);
                    }
                }
            }
        }
    }

    if resolved_ref_text.is_some() && !speech.is_some_and(|s| s.supports_ref_text) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported by this model core",
        ));
    }

    let mut language_index: Option<i32> = None;
    if let Some(s) = speech {
        if !s.languages.is_empty() {
            let lang = req
                .language
                .as_deref()
                .filter(|l| !l.is_empty())
                .unwrap_or(s.default_language.as_str());
            if !lang.is_empty() {
                let idx = s
                    .languages
                    .iter()
                    .position(|l| l.eq_ignore_ascii_case(lang))
                    .ok_or_else(|| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("unsupported language {lang:?}"),
                        )
                    })?;
                language_index = Some(idx as i32);
            }
        }
    }

    let mut requested_core_params = req.core_parameters.unwrap_or_default();
    if let Some(speed) = req.speed {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "speed must be a positive finite number",
            ));
        }
        if runtime.config().contract.core_parameter("speed").is_some() {
            requested_core_params.insert("speed".to_owned(), speed);
        } else if (speed - 1.0).abs() > 1e-4 {
            return Err(Error::admission(
                AdmissionError::Feature,
                "speed adjustment is not supported by this model core",
            ));
        }
    }
    let core_parameters = runtime
        .config()
        .contract
        .resolve_core_parameters(&requested_core_params)?;

    let defaults = &runtime.config().sampling_defaults;
    let sampling = SamplingParameters {
        seed: req.seed.unwrap_or(defaults.seed),
        temperature: req.temperature.unwrap_or(defaults.temperature),
        top_k: req.top_k.unwrap_or(defaults.top_k),
        top_p: req.top_p.unwrap_or(defaults.top_p),
        min_p: defaults.min_p,
        repetition_penalty: req
            .repetition_penalty
            .unwrap_or(defaults.repetition_penalty),
        presence_penalty: defaults.presence_penalty,
        frequency_penalty: defaults.frequency_penalty,
    };
    sampling.validate()?;

    let mut prompt_text = req.input;
    if let Some(ref_text) = resolved_ref_text.as_deref().filter(|s| !s.is_empty()) {
        prompt_text = format!("{ref_text}\n{prompt_text}");
    }
    if let Some(inst) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        prompt_text = format!("{inst}\n{prompt_text}");
    }
    let encoding = state
        .frontend
        .tokenizer()
        .encode(prompt_text, true)
        .map_err(|e| Error::admission(AdmissionError::Invalid, format!("tokenization failed: {e}")))?;
    let tokens: Vec<u32> = encoding.get_ids().to_vec();
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input produced zero tokens",
        ));
    }

    let max_new_tokens = req
        .max_tokens
        .unwrap_or_else(|| {
            runtime
                .config()
                .limits
                .max_sequence_tokens
                .saturating_sub(tokens.len())
                .min(4096) as u32
        })
        .max(1);

    let prompt = Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: PromptData {
            voice_index,
            language_index,
            audio_reference,
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        grammar_reasoning: None,
        tml_guard: None,
        ignore_eos: false,
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        preserve_message_anchor: false,
    };

    let mut generation = runtime.generate(prompt)?;

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-audio-sample-rate",
        audio_variant.sample_rate.to_string().parse().unwrap(),
    );
    headers.insert(
        "x-audio-channels",
        audio_variant.channels.to_string().parse().unwrap(),
    );

    if !streaming {
        let mut channels_planar: Vec<Vec<f32>> =
            vec![Vec::new(); audio_variant.channels as usize];
        let mut sr = audio_variant.sample_rate;
        let mut ch_count = audio_variant.channels;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk {
                    sample_rate,
                    channels,
                    planar,
                } => {
                    sr = sample_rate;
                    ch_count = channels;
                    let c = channels as usize;
                    let n = planar.len() / c.max(1);
                    if channels_planar.len() != c {
                        channels_planar = vec![Vec::new(); c];
                    }
                    for ch in 0..c {
                        channels_planar[ch].extend_from_slice(&planar[ch * n..(ch + 1) * n]);
                    }
                }
                GenerationEvent::Finished { .. } => {
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    return Err(e);
                }
                _ => {}
            }
        }
        let mut combined = Vec::new();
        for ch in &channels_planar {
            combined.extend_from_slice(ch);
        }
        let encoded = match format {
            AudioResponseFormat::Wav => tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                sample_rate: sr,
                channels: ch_count,
                planar: &combined,
            })
            .map_err(|e| Error::from(format!("WAV encode failed: {e}")))?,
            AudioResponseFormat::Pcm => tinymp4::encode_pcm_s16le(sr, ch_count, &combined)
                .map_err(|e| Error::from(format!("PCM encode failed: {e}")))?,
            AudioResponseFormat::Flac => {
                if combined.is_empty() {
                    tinymp4::FlacStreamEncoder::new(sr, ch_count)
                        .and_then(|e| e.header())
                        .map_err(|e| Error::from(format!("FLAC init failed: {e}")))?
                } else {
                    tinymp4::encode_verbatim_flac(tinymp4::AudioPcmF32 {
                        sample_rate: sr,
                        channels: ch_count,
                        planar: &combined,
                    })
                    .map_err(|e| Error::from(format!("FLAC encode failed: {e}")))?
                    .to_standalone_flac()
                }
            }
        };
        headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
        headers.insert(
            header::CONTENT_LENGTH,
            encoded.len().to_string().parse().unwrap(),
        );
        return Ok((StatusCode::OK, headers, encoded).into_response());
    }

    if stream_format == StreamFormat::Sse {
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        let stream = async_stream::stream! {
            let mut flac_enc = if format == AudioResponseFormat::Flac {
                tinymp4::FlacStreamEncoder::new(audio_variant.sample_rate, audio_variant.channels).ok()
            } else {
                None
            };
            let mut sent_header = false;
            while let Some(event) = generation.events.recv().await {
                match event {
                    GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                        let mut bytes = Vec::new();
                        if !sent_header {
                            sent_header = true;
                            match format {
                                AudioResponseFormat::Wav => {
                                    if let Ok(h) = tinymp4::encode_wav_header(sample_rate, channels, None) {
                                        bytes.extend_from_slice(&h);
                                    }
                                }
                                AudioResponseFormat::Flac => {
                                    if let Some(Ok(h)) = flac_enc.as_ref().map(|e| e.header()) {
                                        bytes.extend_from_slice(&h);
                                    }
                                }
                                AudioResponseFormat::Pcm => {}
                            }
                        }
                        let chunk_bytes = match format {
                            AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                                tinymp4::encode_pcm_s16le(sample_rate, channels, &planar).unwrap_or_default()
                            }
                            AudioResponseFormat::Flac => {
                                flac_enc.as_mut().and_then(|e| e.push_chunk(&planar).ok()).unwrap_or_default()
                            }
                        };
                        bytes.extend_from_slice(&chunk_bytes);
                        if !bytes.is_empty() {
                            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                            let payload = json!({
                                "type": "speech.audio.delta",
                                "audio": b64,
                            });
                            yield Ok::<_, std::io::Error>(format!("event: speech.audio.delta\ndata: {payload}\n\n"));
                        }
                    }
                    GenerationEvent::Finished { prompt_tokens, generated_tokens, .. } => {
                        generation.complete_output();
                        let payload = json!({
                            "type": "speech.audio.done",
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": generated_tokens,
                                "total_tokens": prompt_tokens + generated_tokens as usize,
                            }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: speech.audio.done\ndata: {payload}\n\n"));
                        break;
                    }
                    GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                        let payload = json!({
                            "type": "error",
                            "error": { "message": e.to_string() }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                        break;
                    }
                    _ => {}
                }
            }
        };
        return Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response());
    }

    // Raw chunked binary audio stream (`stream: true`, `stream_format: "audio"`).
    headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
    let stream = async_stream::stream! {
        let mut flac_enc = if format == AudioResponseFormat::Flac {
            tinymp4::FlacStreamEncoder::new(audio_variant.sample_rate, audio_variant.channels).ok()
        } else {
            None
        };
        match format {
            AudioResponseFormat::Wav => {
                if let Ok(h) = tinymp4::encode_wav_header(audio_variant.sample_rate, audio_variant.channels, None) {
                    yield Ok::<_, std::io::Error>(h.to_vec());
                }
            }
            AudioResponseFormat::Flac => {
                if let Some(Ok(h)) = flac_enc.as_ref().map(|e| e.header()) {
                    yield Ok::<_, std::io::Error>(h);
                }
            }
            AudioResponseFormat::Pcm => {}
        }
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                    let bytes = match format {
                        AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                            tinymp4::encode_pcm_s16le(sample_rate, channels, &planar).unwrap_or_default()
                        }
                        AudioResponseFormat::Flac => {
                            flac_enc.as_mut().and_then(|e| e.push_chunk(&planar).ok()).unwrap_or_default()
                        }
                    };
                    if !bytes.is_empty() {
                        yield Ok::<_, std::io::Error>(bytes);
                    }
                }
                GenerationEvent::Finished { .. } => {
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_) => {
                    break;
                }
                _ => {}
            }
        }
    };
    Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_store_roundtrip_and_path_traversal_rejection() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-test-{}-{}",
            std::process::id(),
            unix_now_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = VoiceStore::new(dir.clone()).unwrap();
        let audio = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 64,
            planar: (0..64).map(|i| (i as f32 / 64.0) * 0.5).collect(),
        };
        let record = store
            .insert("alice".to_owned(), Some("hello world".to_owned()), &audio)
            .unwrap();
        assert!(record.id.starts_with("voice_"));
        assert_eq!(record.object, "audio.voice");
        assert_eq!(record.name, "alice");
        assert_eq!(record.ref_text.as_deref(), Some("hello world"));

        let listed = store.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, record.id);

        let (loaded_rec, loaded_audio) = store.get(&record.id).unwrap().unwrap();
        assert_eq!(loaded_rec.id, record.id);
        assert_eq!(loaded_audio.sample_rate, 24_000);
        assert_eq!(loaded_audio.channels, 1);
        assert_eq!(loaded_audio.samples_per_channel, 64);

        assert!(store.get("../etc/passwd").is_err());
        assert!(store.delete("voice_../../bad").is_err());

        assert!(store.delete(&record.id).unwrap());
        assert!(!store.delete(&record.id).unwrap());
        assert!(store.list().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn response_format_and_stream_format_parsing() {
        assert_eq!(AudioResponseFormat::parse(None).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("wav")).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("pcm")).unwrap(), AudioResponseFormat::Pcm);
        assert_eq!(AudioResponseFormat::parse(Some("flac")).unwrap(), AudioResponseFormat::Flac);
        assert!(matches!(
            AudioResponseFormat::parse(Some("mp3")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("opus")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("aac")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert_eq!(StreamFormat::parse(None).unwrap(), StreamFormat::Audio);
        assert_eq!(StreamFormat::parse(Some("sse")).unwrap(), StreamFormat::Sse);
        assert!(StreamFormat::parse(Some("bogus")).is_err());
    }
}
