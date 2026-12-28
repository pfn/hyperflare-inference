/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Prepared frontend syntax and image layouts construct shared request data.

use crate::{
    Result,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageProcessor, RgbImage},
        within_ordinary,
    },
    model::{ModelConfig, PreparedInput, PromptData, contract::ImageLayoutKind},
};
use serde_json::{Map, Value};

pub fn prepare_input(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: Vec<RgbImage>,
) -> Result<PreparedInput> {
    let images = if images.is_empty() { vec![] } else {
        let processor = processor.ok_or("image processing is unavailable")?;
        images.into_iter().map(|image| Ok(crate::frontend::images::ImageInput {
            description: processor.describe_image(&image)?,
            source: crate::frontend::images::ImageSource::Decoded(std::sync::Arc::new(image)),
        })).collect::<Result<Vec<_>>>()?
    };
    prepare_image_inputs(config, frontend, processor, rendered, images, Vec::new())
}

pub fn prepare_image_inputs(
    config: &ModelConfig,
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    inputs: Vec<crate::frontend::images::ImageInput>,
    videos: Vec<crate::frontend::images::VideoInput>,
) -> Result<PreparedInput> {
    let images = inputs.iter().map(|i| i.description.clone()).collect::<Vec<_>>();
    if rendered
        .token_ids
        .iter()
        .any(|token| config.contract.frontend.rejected_tokens.contains(token))
    {
        return Err("prompt contains an input token outside the prepared frontend contract".into());
    }
    if !videos.is_empty()
        && !matches!(
            config.contract.frontend.image_layout,
            Some(ImageLayoutKind::Qwen) | Some(ImageLayoutKind::Windowed)
        )
    {
        return Err("prepared input contract does not support video inputs".into());
    }
    // The prompt form is the layout's: Qwen stamps each temporal pair with
    // its midpoint; Muse Glimmer stamps it with its first frame. A layout
    // without video expansion rejects videos via the layout match below.
    let video_expansions = match config.contract.frontend.image_layout {
        Some(ImageLayoutKind::Qwen) => videos
            .iter()
            .map(|video| {
                Ok(crate::frontend::images::VideoExpansion {
                    geometry: video.description.geometry,
                    identity: video.description.identity,
                    group_prefixes: video
                        .pair_times
                        .iter()
                        .map(|time| frontend.encode(&format!("<{:.1} seconds>", *time), false))
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?,
        Some(ImageLayoutKind::Windowed) => videos
            .iter()
            .map(|video| {
                Ok(crate::frontend::images::VideoExpansion {
                    geometry: video.description.geometry,
                    identity: video.description.identity,
                    group_prefixes: video
                        .pair_start_times
                        .iter()
                        .map(|time| frontend.encode(&format!("Time: {:.1}s", *time), false))
                        .collect::<Result<Vec<_>>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?,
        _ => {
            if !videos.is_empty() {
                return Err("prepared input contract does not support video inputs".into());
            }
            Vec::new()
        }
    };
    let mut prepared = match config.contract.frontend.image_layout {
        Some(ImageLayoutKind::Bracketed | ImageLayoutKind::Windowed) => {
            crate::frontend::images::layouts::bracketed::prepare_input(
                frontend,
                processor,
                rendered,
                &images,
                &video_expansions,
                config.contract.frontend.image_tokens.as_ref(),
            )?
        }
        Some(ImageLayoutKind::RowBroken) => crate::frontend::images::layouts::row_broken::prepare_input(
            frontend,
            processor,
            rendered,
            &images,
            config.contract.frontend.image_tokens.as_ref(),
        )?,
        Some(ImageLayoutKind::Glm) => crate::frontend::images::layouts::glm::prepare_input(
            frontend,
            processor,
            rendered,
            &images,
            config.contract.frontend.position_dimensions,
        )?,
        Some(ImageLayoutKind::ClassToken) => crate::frontend::images::layouts::class_token::prepare_input(
            config.contract.frontend.image_tokens.as_ref()
                .ok_or("class-token image layout requires a prepared feature token")?.feature_token,
            processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Qwen) => crate::frontend::images::layouts::qwen::prepare_input(
            frontend, processor, rendered, &images, &video_expansions,
        )?,
        Some(ImageLayoutKind::Moonvit) => crate::frontend::images::layouts::moonvit::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Radio) => crate::frontend::images::layouts::radio::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Step) => crate::frontend::images::layouts::step::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::Mimo) => crate::frontend::images::layouts::mimo::prepare_input(
            frontend, processor, rendered, &images,
        )?,
        Some(ImageLayoutKind::DeepseekRowMajor) => {
            crate::frontend::images::layouts::deepseek::prepare_row_major_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        Some(ImageLayoutKind::Deepseek) => {
            crate::frontend::images::layouts::deepseek::prepare_input(
                config.contract.vocabulary,
                frontend,
                processor,
                rendered,
                &images,
            )?
        }
        None => {
            if !images.is_empty() || !videos.is_empty() {
                return Err("prepared input contract has no image layout".into());
            }
            PreparedInput {
                tokens: rendered.token_ids.clone(),
                token_expansions: vec![],
                expansion_inputs: vec![],
                data: PromptData {
                    positions: if config.contract.frontend.position_dimensions == 3 {
                        (0..rendered.token_ids.len())
                            .map(|p| [p as i64; 3])
                            .collect()
                    } else {
                        vec![]
                    },
                    ..Default::default()
                },
                conditioning: vec![],
                conditioned_inputs: vec![],
            }
        }
    };
    if prepared.token_expansions.len() != inputs.len() + videos.len() {
        return Err("image expansions do not match input descriptions".into());
    }
    // Videos chunk across vision inputs when one input cannot hold the whole
    // clip: the placeholder still expands once (the layout's prompt form over
    // every pair), and the expanded span splits at pair boundaries into
    // adjacent conditioned inputs with contiguous feature ranges. The model
    // sees the full duration up to its feature budget instead of a silently
    // truncated prefix.
    let mut video_chunks: Vec<
        Vec<(crate::frontend::images::ImageInput, crate::frontend::images::ImageGeometry, usize)>,
    > = Vec::new();
    if !videos.is_empty() {
        let limits = processor.ok_or("image processing is unavailable")?;
        for (video_index, video) in videos.iter().enumerate() {
            let pairs = video.description.geometry.grid_thw[0] as usize;
            let tokens_per_pair = video.description.geometry.tokens / pairs;
            let pairs_per_chunk =
                limits.limits().max_patches_per_image / (video.description.geometry.patches / pairs);
            if pairs_per_chunk == 0 {
                return Err("video frames exceed the model's per-input vision capacity".into());
            }
            let expansion = &video_expansions[video_index];
            let mut chunks = Vec::new();
            let mut start_pair = 0usize;
            while start_pair < pairs {
                let chunk_pairs = (pairs - start_pair).min(pairs_per_chunk);
                let geometry = limits.video_geometry(
                    chunk_pairs,
                    video.description.width,
                    video.description.height,
                )?;
                let frame_range = start_pair * 2..(start_pair + chunk_pairs) * 2;
                let chunk_input = crate::frontend::images::ImageInput {
                    description: crate::frontend::images::ImageDescription {
                        identity: limits.semantic_video_identity(&video.frames[frame_range.clone()]),
                        width: video.description.width,
                        height: video.description.height,
                        geometry,
                        video_chunk_timestamps_ms: Vec::new(),
                        video_chunk_identities: Vec::new(),
                    },
                    source: crate::frontend::images::ImageSource::VideoFrames(
                        std::sync::Arc::new(video.frames[frame_range].to_vec()),
                    ),
                };
                let prefix_tokens: usize = expansion.group_prefixes
                    [start_pair..start_pair + chunk_pairs]
                    .iter()
                    .map(|prefix| prefix.len())
                    .sum();
                // Tokens one chunk's slice of the expansion inserts: its pairs'
                // prefixes and features plus one separator-or-end marker per
                // pair. The first chunk also opens the block with vid_start
                // (the last closes it with vid_end, the same count as the
                // separator it replaces).
                let inserted = match config.contract.frontend.image_layout {
                    Some(ImageLayoutKind::Qwen) => {
                        chunk_pairs * (tokens_per_pair + 2) + prefix_tokens
                    }
                    _ => {
                        chunk_pairs * (tokens_per_pair + 1) + prefix_tokens
                            + usize::from(start_pair == 0)
                    }
                };
                chunks.push((chunk_input, geometry, inserted));
                start_pair += chunk_pairs;
            }
            video_chunks.push(chunks);
        }
    }
    if !images.is_empty() || !videos.is_empty() {
        let processor = std::sync::Arc::new(processor.ok_or("image processing is unavailable")?.clone());
        let mut combined: Vec<(crate::frontend::images::ImageInput, crate::frontend::images::ImageGeometry)> =
            inputs
                .into_iter()
                .map(|input| {
                    let geometry = input.description.geometry;
                    (input, geometry)
                })
                .collect();
        for chunks in &video_chunks {
            for (chunk_input, chunk_geometry, _) in chunks {
                combined.push((chunk_input.clone(), *chunk_geometry));
            }
        }
        // Conditioned inputs follow prompt placeholder order; the layout maps each
        // expansion to its input, and a chunked video fans one expansion out to
        // its chunks: the chunks tile the expansion's token span, while the
        // offset for later placeholders shifts by the whole expansion. Without
        // the mapping every expansion is an image.
        // Flat chunk index base per video: chunks follow images in combined order.
        let mut chunk_base = Vec::with_capacity(video_chunks.len());
        let mut cursor = images.len();
        for chunks in &video_chunks {
            chunk_base.push(cursor);
            cursor += chunks.len();
        }
        let mut order = Vec::with_capacity(prepared.expansion_inputs.len());
        let mut spans = Vec::with_capacity(order.capacity());
        let mut expansion_offset = 0usize;
        // Layouts without an expansion map treat every expansion as an image,
        // in placeholder order.
        if prepared.expansion_inputs.is_empty() {
            for (index, entry) in prepared.token_expansions.iter().enumerate() {
                order.push(index);
                spans.push((entry.0 + expansion_offset, entry.1));
                expansion_offset += entry.1;
            }
        }
        for (entry, expansion) in prepared.token_expansions.iter().zip(&prepared.expansion_inputs) {
            match expansion {
                crate::frontend::images::ExpansionInput::Image(index) => {
                    order.push(*index);
                    spans.push((entry.0 + expansion_offset, entry.1));
                    expansion_offset += entry.1;
                }
                crate::frontend::images::ExpansionInput::Video(index) => {
                    let mut span_start = entry.0 + expansion_offset;
                    for (chunk_ordinal, (_, _, inserted)) in video_chunks[*index].iter().enumerate() {
                        order.push(chunk_base[*index] + chunk_ordinal);
                        spans.push((span_start, inserted - 1));
                        span_start += inserted;
                    }
                    expansion_offset += video_chunks[*index]
                        .iter()
                        .map(|(_, _, inserted)| inserted - 1)
                        .sum::<usize>();
                }
            }
        }
        let mut feature_offset = 0;
        for ((start, additional), input_index) in spans.iter().zip(&order) {
            let (input, geometry) = &combined[*input_index];
            let span_start = *start;
            let span_end = *start + additional + 1;
            if let crate::frontend::images::ImageSource::VideoClip(clip) = &input.source {
                let chunks = usize::try_from(geometry.grid_thw[0])
                    .ok()
                    .filter(|&c| c >= 1)
                    .ok_or("invalid video temporal chunk count")?;
                let chunk_patches = geometry.patches / chunks;
                let chunk_tokens = geometry.tokens / chunks;
                let chunk_geometry = crate::frontend::images::ImageGeometry {
                    height: geometry.height,
                    width: geometry.width,
                    grid_thw: [1, geometry.grid_thw[1], geometry.grid_thw[2]],
                    patches: chunk_patches,
                    tokens: chunk_tokens,
                };
                // Split timestamped-bracketed video spans into per-chunk
                // `PreparedImageInput` entries so every chunk executes in an
                // independent vision attention sequence.
                let mut pos = span_start;
                for chunk in 0..chunks {
                    while pos < span_end && prepared.data.vision_token_indices[pos] < 0 {
                        pos += 1;
                    }
                    let run_start = pos;
                    let run_end = run_start + chunk_tokens;
                    if run_end > span_end
                        || prepared.data.vision_token_indices[run_start..run_end]
                            .iter()
                            .any(|&idx| idx < 0)
                    {
                        return Err("video chunk token span does not match frame geometry".into());
                    }
                    pos = run_end;
                    let frame_start = chunk * clip.chunk_frames();
                    let frame_end = (frame_start + clip.chunk_frames()).min(clip.frame_count());
                    let identity = input
                        .description
                        .video_chunk_identities
                        .get(chunk)
                        .copied()
                        .ok_or("missing video chunk identity")?;
                    prepared.conditioned_inputs.push(
                        crate::frontend::images::PreparedImageInput::new(
                            crate::frontend::images::ImageInput {
                                description: crate::frontend::images::ImageDescription {
                                    identity,
                                    width: input.description.width,
                                    height: input.description.height,
                                    geometry: chunk_geometry,
                                    video_chunk_timestamps_ms: Vec::new(),
                                    video_chunk_identities: Vec::new(),
                                },
                                source: crate::frontend::images::ImageSource::VideoChunk {
                                    clip: clip.clone(),
                                    frame_range: frame_start..frame_end,
                                },
                            },
                            run_start..run_end,
                            feature_offset..feature_offset + chunk_tokens,
                            processor.clone(),
                        ),
                    );
                    feature_offset += chunk_tokens;
                }
                if prepared.data.vision_token_indices[pos..span_end]
                    .iter()
                    .any(|&idx| idx >= 0)
                {
                    return Err("video chunk token span has unexpected trailing visual tokens".into());
                }
            } else {
                prepared.conditioned_inputs.push(crate::frontend::images::PreparedImageInput::new(
                    input.clone(),
                    span_start..span_end,
                    feature_offset..feature_offset + geometry.tokens,
                    processor.clone(),
                ));
                feature_offset += geometry.tokens;
            }
        }
    }
    super::validate_prompt_data(config, &prepared.tokens, &prepared.data)?;
    validate_conditioned_inputs(config, &prepared.tokens, &prepared.data, &prepared.conditioned_inputs)?;
    Ok(prepared)
}

pub(crate) fn validate_conditioned_inputs(
    config: &ModelConfig, tokens: &[u32], data: &PromptData,
    inputs: &[crate::frontend::images::PreparedImageInput],
) -> Result<()> {
    let mut token_end = 0;
    let mut feature_end = 0;
    let vision = &config.contract.vision;
    for input in inputs {
        if input.token_span.start < token_end || input.token_span.start >= input.token_span.end
            || input.token_span.end > tokens.len() || input.feature_range.start != feature_end
            || input.feature_range.end.checked_sub(feature_end) != Some(input.geometry.tokens)
            || input.geometry.tokens == 0 || input.geometry.tokens > vision.features_per_request
            || input.geometry.patches > vision.patch_capacities.last().copied().unwrap_or(0)
            || input.geometry.tokens.checked_mul(vision.patches_per_feature) != Some(input.geometry.patches)
            || input.feature_range.end > tokens.len() || input.feature_range.end > i32::MAX as usize
        {
            return Err("conditioned input spans or features violate prompt geometry".into());
        }
        let indices = data.vision_token_indices.get(input.token_span.clone())
            .ok_or("conditioned input has no prompt feature indices")?;
        let mut seen = vec![false; input.geometry.tokens];
        for index in indices.iter().copied().filter(|index| *index >= 0) {
            let local = (index as usize).checked_sub(feature_end)
                .filter(|local| *local < seen.len()).ok_or("conditioned feature belongs to another input")?;
            if std::mem::replace(&mut seen[local], true) {
                return Err("conditioned feature appears more than once in the prompt".into());
            }
        }
        if seen.iter().any(|seen| !seen) {
            return Err("conditioned input features are absent from its prompt span".into());
        }
        token_end = input.token_span.end;
        feature_end = input.feature_range.end;
    }
    if data.vision_token_indices.iter().filter(|index| **index >= 0).count() != feature_end {
        return Err("prompt features are not owned by conditioned input spans".into());
    }
    Ok(())
}

/// Reasoning delimiters that the tokenizer encodes as one token which decodes back
/// to the delimiter, for output parsers that gate on token identity. Generated text
/// spells them in ordinary pieces when it mentions them, so only the token delimits.
/// Grammars and output parsers must share one derivation.
pub fn reasoning_delimiter_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<(u32, String)>> {
    let Some(reasoning) = syntax
        .reasoning
        .as_ref()
        .filter(|_| crate::output::OutputPipeline::gates_reasoning_tokens(syntax))
    else {
        return Ok(vec![]);
    };
    let mut tokens = Vec::new();
    for marker in [&reasoning.open, &reasoning.close] {
        if let [id] = frontend.encode(marker, false)?[..] {
            if frontend.decode(&[id], false)? == *marker {
                tokens.push((id, marker.clone()));
            }
        }
    }
    Ok(tokens)
}

/// The added tokens of the markers that the prepared syntax names: its reasoning delimiters and
/// terminal markers, the delimiters of the tool-call parser kind it selects, and its image feature
/// and span tokens. Request text that spells one must stay ordinary text even when the tokenizer does not
/// mark the token special and the chat template does not name it.
pub fn declared_control_tokens(
    frontend: &Frontend,
    syntax: &super::contract::FrontendContract,
) -> Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for marker in crate::output::OutputPipeline::declared_markers(syntax) {
        tokens.extend(frontend.encode(marker, false)?);
    }
    tokens.extend(syntax.image_tokens.iter().flat_map(super::contract::ImageTokenLayout::token_ids));
    Ok(tokens)
}

/// Whether the last reasoning close (a token position) follows the end of the last turn boundary
/// sequence in `tokens` and the last reasoning open.
fn closed_after_turn_boundary(
    tokens: &[u32],
    boundaries: &[Vec<u32>],
    opened: Option<usize>,
    closed: Option<usize>,
) -> bool {
    let boundary = boundaries
        .iter()
        .filter_map(|ids| {
            tokens
                .windows(ids.len())
                .rposition(|window| window == ids.as_slice())
                .map(|at| at + ids.len())
        })
        .max()
        .unwrap_or(0);
    closed.is_some_and(|close| close >= boundary && opened.is_none_or(|open| close > open))
}

/// `delimiters` comes from `reasoning_delimiter_tokens` for this frontend and contract.
pub fn prepare_output(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &Map<String, Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<crate::output::OutputConfig> {
    prepare_output_state(
        config, frontend, rendered, messages, options, structured, delimiters,
    )
    .map(|(output, _)| output)
}

/// [`prepare_output`], plus whether the open assistant turn of the prompt already closed
/// reasoning (a thinking-off template, or a continued message past its reasoning). The flag
/// uses the same provenance as the output start: template-written text, or control tokens.
pub fn prepare_output_state(
    config: &ModelConfig,
    frontend: &Frontend,
    rendered: &RenderedPrompt,
    messages: &[Value],
    options: &Map<String, Value>,
    structured: bool,
    delimiters: &[(u32, String)],
) -> Result<(crate::output::OutputConfig, bool)> {
    let syntax = &config.contract.frontend;
    let effective = |name: &str| {
        options
            .get(name)
            .or_else(|| frontend.template_default(name))
    };
    let continuation = effective("continue_final_message")
        .is_some_and(|v| v == &Value::Bool(true) || v.as_str().is_some_and(|s| !s.is_empty()));
    let open_assistant = effective("add_generation_prompt") == Some(&Value::Bool(true))
        || (continuation && messages.last().is_some_and(|m| m["role"] == "assistant"));
    // Markers are found in the rendered text, skipping a spelling that request text wrote
    // completely. A marker the template builds from request fields (`'<|im_start|>' + role`)
    // has template-written bytes and stays a marker.
    let text = rendered.text.as_str();
    let ordinary = rendered.ordinary.as_slice();
    let find_last = |marker: &str, from: usize| {
        text[from..]
            .rmatch_indices(marker)
            .map(|(at, _)| from + at..from + at + marker.len())
            .find(|range| !within_ordinary(ordinary, range.start, range.end))
    };
    let starts = |at: usize, marker: &str| {
        text[at..].starts_with(marker) && !within_ordinary(ordinary, at, at + marker.len())
    };
    let body_start = open_assistant
        .then(|| find_last(&syntax.assistant_marker, 0))
        .flatten()
        .map(|marker| marker.end);
    let prefix = body_start.filter(|&body_start| {
        !syntax
            .message_end_markers
            .iter()
            .any(|end| find_last(end, body_start).is_some())
    });
    // A template may resume the assistant turn after an embedded tool response.
    let resumed = body_start.map(|body_start| {
        syntax
            .message_end_markers
            .iter()
            .filter_map(|end| find_last(end, body_start).map(|marker| marker.end))
            .max()
            .unwrap_or(body_start)
    });
    let mut reasoning = syntax.reasoning.as_ref().is_some_and(|r| {
        resumed.is_some_and(|from| {
            find_last(&r.open, from).is_some_and(|open| {
                find_last(&r.close, from).is_none_or(|close| open.start > close.start)
            })
        })
    });
    let mut closed = !reasoning
        && syntax
            .reasoning
            .as_ref()
            .is_some_and(|r| resumed.is_some_and(|from| find_last(&r.close, from).is_some()));
    if let Some(r) = syntax
        .reasoning
        .as_ref()
        .filter(|r| r.kind == super::contract::ReasoningParserKind::XtmlThink)
    {
        // Ordinary XTML text can spell a delimiter without containing its control tokens.
        let last_marker = |marker: &str| -> Result<Option<usize>> {
            let ids = frontend.encode(marker, false)?;
            if ids.is_empty() {
                return Err("reasoning delimiters must encode to nonempty token sequences".into());
            }
            Ok(rendered
                .token_ids
                .windows(ids.len())
                .rposition(|tokens| tokens == ids))
        };
        let opened = last_marker(&r.open)?;
        let closed_at = last_marker(&r.close)?;
        // Token segments leave the rendered text without ordinary spans, so the turn boundary
        // comes from control-token sequences, like the delimiters themselves.
        let mut boundaries = Vec::new();
        for marker in std::iter::once(&syntax.assistant_marker).chain(&syntax.message_end_markers) {
            if let Ok(ids) = frontend.encode(marker, false)
                && !ids.is_empty()
            {
                boundaries.push(ids);
            }
        }
        closed = open_assistant
            && closed_after_turn_boundary(&rendered.token_ids, &boundaries, opened, closed_at);
        reasoning =
            open_assistant && opened.is_some_and(|open| closed_at.is_none_or(|close| open > close));
    }
    let tools = options
        .get("tools")
        .or_else(|| frontend.template_default("tools"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !tools.is_empty() && syntax.tools.is_none() {
        return Err("tool parsing is not prepared".into());
    }
    let markers = syntax
        .tools
        .as_ref()
        .map_or_else(Vec::new, crate::output::OutputPipeline::envelope_markers);
    let mut control_tokens = markers
        .iter()
        .map(|&marker| {
            let ids = frontend.encode(marker, false)?;
            if ids.len() != 1 {
                return Err("output envelope delimiters must each occupy one tokenizer token".into());
            }
            Ok((ids[0], marker.to_owned()))
        })
        .collect::<Result<Vec<_>>>()?;
    if syntax.tools.as_ref().is_some_and(|tool| tool.kind == super::contract::ToolParserKind::Dsml) {
        let tokenizer = frontend.tokenizer();
        for name in crate::output::dsml::CONTROL_MARKERS {
            if let Some(&id) = tokenizer.get_added_vocabulary().get_vocab().get(name) {
                if !delimiters.iter().any(|(existing, _)| *existing == id) {
                    control_tokens.push((id, name.to_owned()));
                }
            }
        }
    }
    control_tokens.extend_from_slice(delimiters);
    let recipient = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::Atem);
    if recipient {
        reasoning = prefix.is_some_and(|from| starts(from, " to=self<|message|>"));
    }
    let content_headers = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::TmlJson);
    let delimited_args = syntax.tools.as_ref().is_some_and(|t| t.kind == super::contract::ToolParserKind::DelimitedArgsJson);
    let start = if content_headers {
        // The last framing token generated as a control token decides whether the
        // prompt ends between frames, inside a header, or inside a frame body.
        crate::output::tml::prompt_start(&rendered.token_ids, &control_tokens)
    } else if delimited_args {
        if open_assistant && let Some(r) = syntax.reasoning.as_ref() {
            let mut boundaries = Vec::new();
            for marker in [&syntax.assistant_marker]
                .into_iter()
                .chain(syntax.message_end_markers.iter())
            {
                if let Ok(ids) = frontend.encode(marker, false)
                    && !ids.is_empty()
                    && !boundaries.contains(&ids)
                {
                    boundaries.push(ids);
                }
            }
            let (start, prompt_closed) = crate::output::delimited_args::prompt_reasoning(
                &rendered.token_ids,
                &control_tokens,
                &boundaries,
                &r.open,
                &r.close,
            );
            closed = prompt_closed;
            start
        } else {
            closed = false;
            crate::output::tagged::OutputStart::Content
        }
    } else if recipient && !open_assistant {
        crate::output::tagged::OutputStart::RecipientFrame
    } else if recipient && prefix.is_some_and(|from| find_last("<|message|>", from).is_none()) {
        crate::output::tagged::OutputStart::RecipientHeader
    } else if recipient && prefix.is_some_and(|from| {
        starts(from, " to=") && ![" to=self<|message|>", " to=user<|message|>", " to=commentary<|message|>"].iter().any(|m| starts(from, m))
    }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if !tools.is_empty()
        && syntax.tools.as_ref().is_some_and(|tool| {
            tool.kind == super::contract::ToolParserKind::Dsml
                && prefix.is_some_and(|from| {
                    let open = if tool.tag_separator == " " {
                        "<｜DSML｜ calls>"
                    } else {
                        "<｜DSML｜tool_calls>"
                    };
                    let body_end = from + text[from..].trim_end().len();
                    text[from..body_end].ends_with(open)
                        && !within_ordinary(ordinary, body_end - open.len(), body_end)
                })
        }) {
        crate::output::tagged::OutputStart::ToolBody
    } else if reasoning {
        crate::output::tagged::OutputStart::Reasoning
    } else {
        crate::output::tagged::OutputStart::Content
    };
    let output = crate::output::OutputConfig {
        syntax: syntax.clone(),
        control_tokens,
        content: crate::output::tagged::OutputConfig {
            structured,
            start,
            tools,
        },
    };
    Ok((
        output,
        closed && start == crate::output::tagged::OutputStart::Content,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reasoning_closes_only_after_the_last_turn_boundary_and_open() {
        let boundaries = vec![vec![7, 8], vec![9]];
        // [open, close] inside the current turn after boundary [7, 8].
        assert!(closed_after_turn_boundary(
            &[1, 7, 8, 4, 5],
            &boundaries,
            Some(3),
            Some(4)
        ));
        // A close from an earlier turn, before boundary 9, does not count.
        assert!(!closed_after_turn_boundary(
            &[1, 5, 9, 2],
            &boundaries,
            None,
            Some(1)
        ));
        // Reasoning reopened after the close stays open.
        assert!(!closed_after_turn_boundary(
            &[7, 8, 5, 4],
            &boundaries,
            Some(3),
            Some(2)
        ));
        assert!(!closed_after_turn_boundary(
            &[7, 8, 2],
            &boundaries,
            None,
            None
        ));
    }

    fn image_frontend() -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!("flare-image-history-{}-{}", std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id)).collect();
        let model = tokenizers::models::bpe::BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.add_special_tokens([
            "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
            "<|patch|>", "<|video|>", "<|image_start|>", "<|image_end|>",
            "<|vid_start|>", "<|vid_frame_separator|>", "<|vid_end|>",
            "<｜deepseek_image｜>", "<|media_pad|>", "<|media_begin|>", "<|media_content|>",
            "<|media_end|>", "<im_patch>", "<patch_start>", "<patch_end>", "<patch_newline>",
            "<im_start>", "<im_end>", "<image>", "<img>", "</img>",
            "<|image|>", "<|image>", "<image|>",
            "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
            "[IMG]", "[IMG_BREAK]", "[IMG_END]",
        ].map(|text| tokenizers::AddedToken::from(text, true))).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name); std::fs::write(&path, bytes).unwrap();
            Asset { range: None, path, sha256: format!("{:x}", Sha256::digest(bytes)) }
        };
        let frontend = Frontend::load(FrontendAssets {
            tokenizer: asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
            tokens: Default::default(), chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
        }, Map::new()).unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn every_image_layout_describes_history_larger_than_the_feature_window() {
        use crate::frontend::images::{DeepseekRowMajorImageSettings, ImageSettings,
            MaxSidePatchMergeImageSettings, MimoImageSettings, QwenImageSettings,
            WindowedPatchImageSettings};
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let profiles = [
            (ImageLayoutKind::Qwen, ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 4096, max_pixels: 65536, position_side: 48,
                image_token_id: token("<|image_pad|>"), video_token_id: token("<|video_pad|>"), ..Default::default() }), "<|image_pad|>", 4),
            (ImageLayoutKind::Mimo, ImageSettings::Mimo(MimoImageSettings {
                min_pixels: 4096, max_pixels: 65536, image_mean: [0.5; 3], image_std: [0.5; 3],
            }), "<|image_pad|>", 4),
            (ImageLayoutKind::Deepseek, ImageSettings::Deepseek4 {}, "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::DeepseekRowMajor, ImageSettings::DeepseekRowMajor(
                DeepseekRowMajorImageSettings { min_pixels: 46656, max_tokens: 1024,
                    max_width_height_ratio: None }), "<｜deepseek_image｜>", 9),
            (ImageLayoutKind::Moonvit, ImageSettings::Moonvit {}, "<|media_pad|>", 4),
            (ImageLayoutKind::Step, ImageSettings::Step {}, "<im_patch>", 16),
            (ImageLayoutKind::Radio, ImageSettings::Radio {}, "<image>", 4),
            (ImageLayoutKind::ClassToken, ImageSettings::PaddedGrid {}, "<image>", 4),
            (ImageLayoutKind::RowBroken, ImageSettings::MaxSidePatchMerge(MaxSidePatchMergeImageSettings {
                patch_size: 14, spatial_merge_size: 2, max_image_size: 1540,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "[IMG]".into(), image_break_token: "[IMG_BREAK]".into(),
                image_end_token: "[IMG_END]".into(),
            }), "[IMG]", 4),
            (ImageLayoutKind::Windowed, ImageSettings::WindowedPatch(WindowedPatchImageSettings {
                max_image_tokens: 4096,
                image_mean: [0.5; 3], image_std: [0.5; 3],
                envelope: Some(crate::frontend::images::ImageEnvelopeTokens {
                    start_token: "<img>".into(),
                    end_token: "</img>".into(),
                }),
                video_token_id: None,
            }), "<image>", 4),

        ];
        for (layout, settings, placeholder, merge) in profiles {
            let initial = ImageProcessor::load(settings.clone(), Default::default()).unwrap();
            let geometry = initial.geometry(64, 64).unwrap();
            let mut config = super::super::tests::config();
            config.limits.max_sequence_tokens = 8192;
            config.limits.prefill_chunk_size = 4096;
            config.contract.vocabulary = 1000;
            config.contract.input_vocabulary = 1005;
            config.contract.vision = crate::model::VisionCapabilities {
                feature_slots: 4, features_per_request: geometry.tokens,
                max_images: 1, patches_per_feature: merge, patch_capacities: vec![geometry.patches],
                patch_features: 0,
            };
            let syntax = &mut config.contract.frontend;
            syntax.image_layout = Some(layout);
            syntax.position_dimensions = if layout == ImageLayoutKind::Qwen { 3 } else { 0 };
            syntax.rejected_tokens.clear();
            syntax.image_tokens = Some(ImageTokenLayout {
                feature_token: match layout { ImageLayoutKind::Deepseek => 1002,
                    ImageLayoutKind::DeepseekRowMajor => 1001, _ => token(placeholder) },
                span: match layout {
                    ImageLayoutKind::Deepseek => Some(ImageSpan { start_token: 1000, end_token: 1004,
                        max_tokens: 4096, interior_tokens: vec![1003], unscoped_tokens: vec![1001] }),
                    ImageLayoutKind::DeepseekRowMajor => Some(ImageSpan { start_token: 1000, end_token: 1003,
                        max_tokens: 4096, interior_tokens: vec![1002], unscoped_tokens: vec![] }),
                    _ => None,
                },
                video_feature_token: None,
            });
            let limits = crate::frontend::images::ImageLimits {
                max_images: config.limits.max_sequence_tokens,
                max_total_patches: config.limits.max_sequence_tokens * merge,
                max_patches_per_image: geometry.patches, patches_per_feature: merge,
                ..Default::default()
            };
            let processor = ImageProcessor::load(settings, limits).unwrap();
            let text = format!("a{placeholder}b{placeholder}c{placeholder}d");
            let rendered = RenderedPrompt { message_boundaries: Vec::new(), token_ids: frontend.encode(&text, false).unwrap(),
                text, image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![] };
            let images = (0..3).map(|i| RgbImage::new(64, 64, vec![i; 64 * 64 * 3]).unwrap()).collect();
            let prepared = prepare_input(&config, &frontend, Some(&processor), &rendered, images).unwrap();
            assert_eq!(prepared.conditioned_inputs.len(), 3, "{layout:?}");
            for (index, input) in prepared.conditioned_inputs.iter().enumerate() {
                assert_eq!(input.feature_range, index * geometry.tokens..(index + 1) * geometry.tokens);
                assert_eq!(input.geometry, geometry);
            }
            assert_eq!(prepared.data.vision_token_indices.iter().copied().max(), Some((3 * geometry.tokens - 1) as i32));
            assert_eq!(processor.preparation_counts().prepared_images, 0);
            assert!(prepared.tokens.len() < config.limits.max_sequence_tokens);
            let mut malformed = prepared.data.clone();
            let first = malformed.vision_token_indices.iter_mut().find(|index| **index >= 0).unwrap();
            *first = geometry.tokens as i32;
            assert!(validate_conditioned_inputs(&config, &prepared.tokens, &malformed,
                &prepared.conditioned_inputs).is_err());
            let mut oversized = config.clone();
            oversized.contract.vision.features_per_request -= 1;
            assert!(validate_conditioned_inputs(&oversized, &prepared.tokens, &prepared.data,
                &prepared.conditioned_inputs).is_err());
        }
    }

    #[test]
    fn xtml_continuation_distinguishes_literal_channel_markers() {
        use crate::frontend::{Asset, FrontendAssets};
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use sha2::{Digest, Sha256};

        let root = std::env::temp_dir().join(format!("flare-xtml-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                ["<|open|>", "<|close|>", "<|sep|>"]
                    .map(|text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|open|>message role=\"assistant\"<|sep|>".into();
        syntax.message_end_markers = vec!["<|close|>message<|sep|>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::Xtml;
        let reason = syntax.reasoning.as_mut().unwrap();
        reason.kind = ReasoningParserKind::XtmlThink;
        reason.open = "<|open|>think<|sep|>".into();
        reason.close = "<|close|>think<|sep|>".into();
        config.contract.frontend = syntax;
        for (protocol, literal, expected) in [
            (
                "<|open|>think<|sep|>",
                "literal <|close|>think<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|>",
                "literal <|close|>message<|sep|>",
                true,
            ),
            (
                "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>",
                "literal <|open|>think<|sep|>",
                false,
            ),
        ] {
            let prefix = config.contract.frontend.assistant_marker.clone() + protocol;
            let mut token_ids = frontend.encode(&prefix, false).unwrap();
            token_ids.extend(literal.bytes().map(u32::from));
            let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: prefix + literal,
                token_ids,
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"assistant", "content":literal})],
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                expected,
                "{literal}"
            );
        }
    }

    /// ASCII byte tokens 0..128, then `added` as non-special tokens from 128.
    fn ascii_frontend(added: &[&str]) -> Frontend {
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_tokens(
                added
                    .iter()
                    .map(|text| tokenizers::AddedToken::from(*text, false))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        tokenizer_frontend(&tokenizer)
    }

    fn tokenizer_frontend(tokenizer: &tokenizers::Tokenizer) -> Frontend {
        use crate::frontend::{Asset, FrontendAssets};
        use sha2::{Digest, Sha256};
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-ascii-frontend-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn declared_markers_are_controls_that_request_text_cannot_spell() {
        use super::super::contract::{ImageSpan, ImageTokenLayout};
        // The tokenizer marks none of these special and the template names none of them.
        let declared = [
            "<think>", "</think>", "<tool_call>", "</tool_call>", "<feature>", "<begin>", "<end>",
            "<row>",
        ];
        let added = [&declared[..], &["/nothink"]].concat();
        let frontend = ascii_frontend(&added);
        let id = |text: &str| frontend.encode(text, false).unwrap()[0];
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.image_tokens = Some(ImageTokenLayout {
            feature_token: id("<feature>"),
            span: Some(ImageSpan {
                start_token: id("<begin>"),
                end_token: id("<end>"),
                max_tokens: 4,
                interior_tokens: vec![id("<row>")],
                unscoped_tokens: vec![],
            }),
            video_feature_token: None,
        });
        let content = added.join(" ");
        let render = |frontend: &Frontend| {
            frontend
                .render_chat(&[json!({"role": "user", "content": content})], &Map::new())
                .unwrap()
                .token_ids
        };
        let count = |ids: &[u32], text: &str| ids.iter().filter(|token| **token == id(text)).count();
        let lexical = render(&frontend);
        assert!(declared.iter().all(|text| count(&lexical, text) == 1), "{lexical:?}");
        let tokens = declared_control_tokens(&frontend, &syntax).unwrap();
        assert!(declared.iter().all(|text| tokens.contains(&id(text))), "{tokens:?}");
        assert!(!tokens.contains(&id("/nothink")));
        let ids = render(&ascii_frontend(&added).with_controls(tokens));
        for text in declared {
            assert_eq!(count(&ids, text), 0, "{text}");
        }
        assert_eq!(count(&ids, "/nothink"), 1);
    }

    #[test]
    fn single_token_reasoning_delimiters_gate_generated_output() {
        use crate::output::{Event, Input, OutputPipeline, Termination};
        let mut config = super::super::tests::config();
        config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
            include_str!("../../tests/support/contracts/qwen38.json"),
        )
        .unwrap()
        .frontend;
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            image_sources: vec![], video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
            text: format!("{}<think>\n", config.contract.frontend.assistant_marker),
            token_ids: vec![],
        };
        let options = json!({"add_generation_prompt":true});
        let prepare = |frontend: &Frontend| {
            prepare_output(
                &config,
                frontend,
                &rendered,
                &[],
                options.as_object().unwrap(),
                false,
                &reasoning_delimiter_tokens(frontend, &config.contract.frontend).unwrap(),
            )
            .unwrap()
        };
        assert!(prepare(&ascii_frontend(&[])).control_tokens.is_empty());
        let frontend = ascii_frontend(&["<think>", "</think>"]);
        let output = prepare(&frontend);
        assert_eq!(
            output.content.start,
            crate::output::tagged::OutputStart::Reasoning
        );
        assert_eq!(
            output.control_tokens,
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]
        );
        let unknown = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".to_owned(), 0)].into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let unknown = tokenizer_frontend(&tokenizers::Tokenizer::new(unknown));
        assert_eq!(unknown.encode("</think>", false).unwrap(), [0]);
        assert!(prepare(&unknown).control_tokens.is_empty());
        let mut dsml = config.contract.frontend.clone();
        dsml.tools = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap()
        .frontend
        .tools;
        assert_eq!(reasoning_delimiter_tokens(&frontend, &dsml).unwrap(),
            [(128, "<think>".to_owned()), (129, "</think>".to_owned())]);
        let spelled = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
        let tokens = [
            spelled("Quote </think> here.\n"),
            vec![129],
            spelled("\n\nWrite <think> too."),
        ]
        .concat();
        let mut parser = OutputPipeline::new(output);
        let mut events = Vec::new();
        for token in tokens {
            events.extend(parser.push(Input::Token(token)).unwrap());
            events.extend(
                parser
                    .push(Input::Text(&frontend.decode(&[token], false).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(parser.finish(Termination::Eos).unwrap());
        let text = |reasoning: bool| -> String {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Reasoning(text) if reasoning => Some(text.as_str()),
                    Event::Content(text) if !reasoning => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(text(true), "Quote </think> here.");
        assert_eq!(text(false), "Write <think> too.");
    }

    #[test]
    fn initial_reasoning_uses_only_an_open_assistant_prefix() {
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract =
            serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json"))
                .unwrap();
        config.contract.frontend = prepared.frontend;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/frontend/qwen38.json"
        )))
        .unwrap();
        for (name, reasoning) in [
            ("generation_prompt", true),
            ("thinking_disabled", false),
            ("assistant_continuation", false),
            ("reasoning_continuation", true),
            ("continuation_trailing_spaces", false),
            ("continuation_text_blocks", false),
        ] {
            let case = fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|case| case["name"] == name)
                .unwrap();
            let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                text: case["rendered"].as_str().unwrap().into(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                case["messages"].as_array().unwrap(),
                case["options"].as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(
                output.content.start == crate::output::tagged::OutputStart::Reasoning,
                reasoning,
                "{name}"
            );
        }
        for role in ["user", "tool"] {
            let messages = vec![json!({"role":role,"content":"literal <think>"})];
            for (options, suffix, expected) in [
                (json!({}), "", false),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n",
                    false,
                ),
                (
                    json!({"add_generation_prompt":true}),
                    "<|im_start|>assistant\n<think>\n",
                    true,
                ),
            ] {
                let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                    image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<|im_start|>{role}\nliteral <think><|im_end|>\n{suffix}"),
                    token_ids: vec![],
                };
                assert_eq!(
                    prepare_output(
                        &config,
                        &frontend,
                        &rendered,
                        &messages,
                        options.as_object().unwrap(),
                        false,
                        &[],
                    )
                    .unwrap()
                    .content
                    .start
                        == crate::output::tagged::OutputStart::Reasoning,
                    expected
                );
            }
        }
        let messages = vec![json!({"role":"user","content":"<think>"})];
        let rendered = RenderedPrompt { message_boundaries: Vec::new(),
            image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
            text: "<|im_start|>user\n<think>".into(),
            token_ids: vec![],
        };
        assert!(
            prepare_output(
                &config,
                &frontend,
                &rendered,
                &messages,
                json!({"continue_final_message":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap()
            .content
            .start
                != crate::output::tagged::OutputStart::Reasoning
        );
    }

    #[test]
    fn output_start_follows_the_open_dsml_assistant_suffix() {
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let prepared: crate::model::PreparedContract = serde_json::from_str(include_str!(
            "../../tests/support/contracts/deepseek41.json"
        ))
        .unwrap();
        config.contract.frontend = prepared.frontend;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        for separator in ["", " "] {
            config
                .contract
                .frontend
                .tools
                .as_mut()
                .unwrap()
                .tag_separator = separator.into();
            let open = if separator.is_empty() {
                "<｜DSML｜tool_calls>"
            } else {
                "<｜DSML｜ calls>"
            };
            for (suffix, expected) in [
                (format!("</think>\n\n{open}\n"), OutputStart::ToolBody),
                ("<think>".into(), OutputStart::Reasoning),
                ("</think>".into(), OutputStart::Content),
            ] {
                let rendered = RenderedPrompt { message_boundaries: Vec::new(),
                    image_sources: vec![], video_sources: vec![], image_checkpoint_hints: vec![], ordinary: vec![],
                    text: format!("<｜User｜>Hello<｜Assistant｜>{suffix}"),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hello"})],
                    options.as_object().unwrap(),
                    true,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{suffix}");
                let envelope = crate::output::OutputPipeline::grammar_envelope(&output).unwrap();
                assert_eq!(envelope.tool_body_start, expected == OutputStart::ToolBody);
            }
        }
    }

    #[test]
    fn reasoning_resumes_after_an_embedded_tool_response() {
        use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart;
        let frontend = crate::server::output::tests::frontend(&["x"]);
        let mut config = super::super::tests::config();
        let mut syntax = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        syntax.assistant_marker = "<|turn>model\n".into();
        syntax.message_end_markers = vec!["<turn|>".into(), "<|tool_response>".into()];
        syntax.tools.as_mut().unwrap().kind = ToolParserKind::GemmaCall;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec![],
        });
        config.contract.frontend = syntax;
        let call = "<|turn>user\nHi<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|>\
                    <|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>";
        for (text, expected) in [
            (format!("{call}<|channel>thought\n"), OutputStart::Reasoning),
            (call.into(), OutputStart::Content),
            (
                "<|turn>user\n<|channel>thought<turn|>\n<|turn>model\n".into(),
                OutputStart::Content,
            ),
            (
                "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>".into(),
                OutputStart::Content,
            ),
        ] {
            let rendered = RenderedPrompt {
                message_boundaries: Vec::new(),
                image_sources: vec![], video_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary: vec![],
                text: text.clone(),
                token_ids: vec![],
            };
            let output = prepare_output(
                &config,
                &frontend,
                &rendered,
                &[json!({"role":"user","content":"Hi"})],
                json!({"add_generation_prompt":true}).as_object().unwrap(),
                false,
                &[],
            )
            .unwrap();
            assert_eq!(output.content.start, expected, "{text}");
        }
    }

    #[test]
    fn request_text_that_spells_a_marker_does_not_set_the_output_start() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{Content, Reasoning, RecipientHeader, ToolBody};
        let frontend = image_frontend();
        let contract = |json: &str| {
            serde_json::from_str::<crate::model::PreparedContract>(json).unwrap().frontend
        };
        let qwen = contract(include_str!("../../tests/support/contracts/qwen38.json"));
        let mut deepseek = contract(include_str!("../../tests/support/contracts/deepseek41.json"));
        deepseek.tools.as_mut().unwrap().tag_separator.clear();
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        // `text` ends with a marker; `spelled` is its last occurrence, which the request may have
        // written instead of the template.
        for (frontend_syntax, text, spelled, templated, requested) in [
            (qwen.clone(), "<|im_start|>assistant\n<think>\n", "<think>", Reasoning, Content),
            (qwen.clone(), "<|im_start|>assistant\n<think>\n<|im_end|>", "<|im_end|>", Content, Reasoning),
            (
                qwen.clone(),
                "<|im_start|>assistant\n<think>\n<|im_start|>assistant\n",
                "<|im_start|>assistant\n",
                Content,
                Reasoning,
            ),
            (atem, "<|start|>assistant to=self<|message|>", " to=self<|message|>", Reasoning, RecipientHeader),
            (
                deepseek,
                "<｜User｜>Hello<｜Assistant｜></think>\n\n<｜DSML｜tool_calls>\n",
                "<｜DSML｜tool_calls>",
                ToolBody,
                Content,
            ),
        ] {
            let mut config = super::super::tests::config();
            config.contract.frontend = frontend_syntax;
            let at = text.rfind(spelled).unwrap();
            for (ordinary, expected) in [(vec![], templated), (vec![at..at + spelled.len()], requested)] {
                let rendered = RenderedPrompt {
                    message_boundaries: Vec::new(),
                    image_sources: vec![], video_sources: vec![],
                    image_checkpoint_hints: vec![],
                    ordinary,
                    text: text.into(),
                    token_ids: vec![],
                };
                let options = json!({"add_generation_prompt":true,"tools":tools});
                let output = prepare_output(
                    &config,
                    &frontend,
                    &rendered,
                    &[json!({"role":"user","content":"Hi"})],
                    options.as_object().unwrap(),
                    false,
                    &[],
                )
                .unwrap();
                assert_eq!(output.content.start, expected, "{text:?} {:?}", rendered.ordinary);
            }
        }
    }

    /// A marker is skipped only when request text spelled all of it. Templates build markers from
    /// request fields (`'<|im_start|>' + message.role`, ` to=` + `message.recipient`); the start
    /// is then the one the same text has when no request ranges are recorded.
    #[test]
    fn markers_built_from_request_fields_give_the_start_of_a_prompt_without_ranges() {
        use crate::model::contract::{ReasoningParserKind, ToolParserKind};
        use crate::output::tagged::OutputStart::{self, Content, Reasoning, ToolBody};
        let frontend = image_frontend();
        let qwen = serde_json::from_str::<crate::model::PreparedContract>(include_str!(
            "../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
        let mut atem = qwen.clone();
        atem.assistant_marker = "<|start|>assistant".into();
        atem.reasoning.as_mut().unwrap().kind = ReasoningParserKind::RecipientHeaders;
        atem.tools.as_mut().unwrap().kind = ToolParserKind::Atem;
        let user = json!({"role":"user","content":"Hi"});
        let reply = json!({"role":"assistant","content":"plan"});
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        let start = |syntax: &crate::model::contract::FrontendContract, text: &str, ordinary: Vec<std::ops::Range<usize>>, messages: &[Value], options: Value| {
            let mut config = super::super::tests::config();
            config.contract.frontend = syntax.clone();
            let rendered = RenderedPrompt {
                message_boundaries: Vec::new(),
                image_sources: vec![], video_sources: vec![],
                image_checkpoint_hints: vec![],
                ordinary,
                text: text.into(),
                token_ids: vec![],
            };
            prepare_output(&config, &frontend, &rendered, messages, options.as_object().unwrap(), false, &[])
                .unwrap()
                .content
                .start
        };
        let span = |text: &str, part: &str| {
            let at = text.rfind(part).unwrap();
            at..at + part.len()
        };
        // ChatML: the role inside the header and the continued message are request text.
        let text = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nplan";
        let ordinary = vec![span(text, "Hi"), span(text, "assistant"), span(text, "plan")];
        let continued = json!({"continue_final_message": true});
        for ranges in [vec![], ordinary] {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone(), reply.clone()], continued.clone());
            assert_eq!(actual, Reasoning, "{ranges:?}");
        }
        // Atem: the recipient inside ` to=<recipient><|message|>` is request text.
        for (recipient, expected) in
            [("self", Reasoning), ("user", Content), ("commentary", Content), ("lookup", ToolBody)]
        {
            let text = format!("<|start|>assistant to={recipient}<|message|>");
            let options = json!({"add_generation_prompt": true, "tools": tools});
            for ranges in [vec![], vec![span(&text, recipient)]] {
                let actual = start(&atem, &text, ranges.clone(), &[user.clone()], options.clone());
                assert_eq!(actual, expected, "{text:?} {ranges:?}");
            }
        }
        // A marker inside one longer request range is skipped; one that template bytes complete is not.
        let text = "<|im_start|>assistant\n<think>\nsay: <|im_start|>assistant\n";
        let options = json!({"add_generation_prompt": true});
        let cases: [(Vec<std::ops::Range<usize>>, OutputStart); 3] = [
            (vec![], Content),
            (vec![span(text, "say: <|im_start|>assistant\n")], Reasoning),
            (vec![span(text, "say: <|im_start|>assist")], Content),
        ];
        for (ranges, expected) in cases {
            let actual = start(&qwen, text, ranges.clone(), &[user.clone()], options.clone());
            assert_eq!(actual, expected, "{ranges:?}");
        }
    }

    #[test]
    fn bracketed_layout_emits_atomic_spans_only_when_contract_declares_them() {
        use crate::frontend::images::{
            AreaBudgetImageSettings, ImageLimits, ImageSettings, PatchMergeImageSettings,
        };
        use crate::model::contract::{ImageSpan, ImageTokenLayout};
        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let image_token = token("<|image|>");
        let start_token = token("<|image>");
        let end_token = token("<image|>");
        let area_budget_proc = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens: 280,
            }),
            ImageLimits {
                max_patches_per_image: 2520,
                max_total_patches: 5040,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let image = RgbImage::new(91, 37, vec![128; 91 * 37 * 3]).unwrap();
        // 91x37 under max_soft_tokens=280 resizes to 260 soft tokens (262-token envelope).
        let text = "Compare <|image|> and <|image|>".to_string();
        let rendered = RenderedPrompt {
            token_ids: frontend.encode(&text, false).unwrap(),
            message_boundaries: vec![],
            text,
            image_sources: vec![], video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 4096;
        config.limits.prefill_chunk_size = 512;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1000;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 560,
            max_images: 2,
            patches_per_feature: 9,
            patch_capacities: vec![2520, 5040],
            patch_features: 768,
        };
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        config.contract.frontend.position_dimensions = 0;
        config.contract.frontend.rejected_tokens.clear();
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_token,
            span: Some(ImageSpan {
                start_token,
                end_token,
                max_tokens: 282,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
            video_feature_token: None,
        });

        let prepared = prepare_input(
            &config,
            &frontend,
            Some(&area_budget_proc),
            &rendered,
            vec![image.clone(), image.clone()],
        )
        .unwrap();
        assert_eq!(prepared.data.spans.len(), 2);
        for ((span, input), event) in prepared
            .data
            .spans
            .iter()
            .zip(&prepared.conditioned_inputs)
            .zip(&prepared.conditioning)
        {
            assert_eq!(span, &input.token_span);
            assert_eq!(event.position, span.start as u64);
            assert_eq!(span.len(), 262);
            assert_eq!(prepared.tokens[span.start], start_token);
            assert_eq!(prepared.tokens[span.end - 1], end_token);
            assert!(
                prepared.tokens[span.start + 1..span.end - 1]
                    .iter()
                    .all(|id| *id == image_token)
            );
        }

        // Empty images still reject prompts containing the feature placeholder token.
        assert!(
            prepare_input(&config, &frontend, Some(&area_budget_proc), &rendered, vec![])
                .is_err()
        );

        // A valid 64-aligned chunk size smaller than the 262-token span is rejected.
        let mut small_chunk = config.clone();
        small_chunk.limits.prefill_chunk_size = 256;
        assert!(
            prepare_input(
                &small_chunk,
                &frontend,
                Some(&area_budget_proc),
                &rendered,
                vec![image.clone(), image.clone()],
            )
            .is_err()
        );

        // Span-less Bracketed rejects a processor with no envelope tokens (e.g. AreaBudget).
        let mut missing_env = config.clone();
        missing_env.contract.frontend.image_tokens.as_mut().unwrap().span = None;
        assert!(
            prepare_input(
                &missing_env,
                &frontend,
                Some(&area_budget_proc),
                &rendered,
                vec![image.clone(), image.clone()],
            )
            .is_err()
        );

        // Without declared atomic spans, PatchMerge resolves its envelope tokens and leaves data.spans empty.
        let mut pm_config = super::super::tests::config();
        pm_config.limits.max_sequence_tokens = 4096;
        pm_config.limits.prefill_chunk_size = 640;
        pm_config.contract.vocabulary = 1000;
        pm_config.contract.input_vocabulary = 1000;
        pm_config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 1152,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![2304, 4608],
            patch_features: 0,
        };
        pm_config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        pm_config.contract.frontend.position_dimensions = 0;
        pm_config.contract.frontend.rejected_tokens.clear();
        pm_config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: image_token,
            span: None,
            video_feature_token: None,
        });
        let pm_proc = ImageProcessor::load(
            ImageSettings::PatchMerge(PatchMergeImageSettings {
                patch_size: 14,
                min_pixels: 3136,
                max_pixels: 451_584,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                image_token: "<|image|>".into(),
                start_token: "<|image>".into(),
                end_token: "<image|>".into(),
            }),
            ImageLimits {
                max_patches_per_image: 2304,
                max_total_patches: 4608,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let pm_image = RgbImage::new(56, 56, vec![128; 56 * 56 * 3]).unwrap();
        let prepared = prepare_input(
            &pm_config,
            &frontend,
            Some(&pm_proc),
            &rendered,
            vec![pm_image.clone(), pm_image],
        )
        .unwrap();
        assert!(prepared.data.spans.is_empty());
        for (event, input) in prepared.conditioning.iter().zip(&prepared.conditioned_inputs) {
            assert_eq!(event.position, (input.token_span.start + 1) as u64);
        }
    }

    #[test]
    fn windowed_video_expands_into_muse_form() {
        use crate::frontend::images::video_windowed::VideoInput;
        use crate::frontend::images::{
            ImageEnvelopeTokens, ImageLimits, ImageSettings, WindowedPatchImageSettings,
        };
        use crate::model::contract::{ImagePreparationKind, ImageTokenLayout};
        use std::sync::Arc;

        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let settings = ImageSettings::WindowedPatch(WindowedPatchImageSettings {
            max_image_tokens: 4096,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            envelope: Some(ImageEnvelopeTokens {
                start_token: "<|image_start|>".into(),
                end_token: "<|image_end|>".into(),
            }),
            video_token_id: Some(token("<|video|>")),
        });
        // 64x64 frames resize to 84x84: one 6x6 patch grid per frame, so each
        // temporal pair renders S = 3x3 = 9 merged video tokens.
        let frames: Vec<RgbImage> = (0..4)
            .map(|seed| RgbImage::new(64, 64, vec![seed * 60 + 10; 64 * 64 * 3]).unwrap())
            .collect();
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_patches_per_image: 72,
                max_total_patches: 8192 * 4,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let geometry = processor.video_geometry(2, 64, 64).unwrap();
        assert_eq!(geometry.grid_thw, [2, 6, 6]);
        assert_eq!(geometry.tokens, 18);
        let segment_tokens = geometry.tokens / geometry.grid_thw[0] as usize;
        let identity = processor.semantic_video_identity(&frames);
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        // validate_prompt_data gates feature-bearing tokens on the contract's
        // video token; production populates it from the processor at load.
        config.video_feature_token = Some(token("<|video|>"));
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: geometry.tokens,
            max_images: 1,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        let syntax = &mut config.contract.frontend;
        syntax.image_layout = Some(ImageLayoutKind::Windowed);
        syntax.image_preparation = Some(ImagePreparationKind::WindowedPatch);
        syntax.position_dimensions = 0;
        syntax.rejected_tokens.clear();
        syntax.image_tokens = Some(ImageTokenLayout {
            feature_token: token("<|patch|>"),
            span: None,
            video_feature_token: Some(token("<|video|>")),
        });
        let text = "a<|video|>b";
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            token_ids: frontend.encode(text, false).unwrap(),
            text: text.into(),
            image_sources: vec![],
            video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let videos = vec![VideoInput {
            description: crate::frontend::images::ImageDescription {
                identity,
                width: 64,
                height: 64,
                geometry,
                video_chunk_timestamps_ms: Vec::new(),
                video_chunk_identities: Vec::new(),
            },
            frames: Arc::new(frames),
            pair_times: vec![0.2, 0.6],
            pair_start_times: vec![0.0, 0.4],
        }];
        let prepared =
            prepare_image_inputs(&config, &frontend, Some(&processor), &rendered, vec![], videos)
                .unwrap();
        assert_eq!(prepared.conditioned_inputs.len(), 1);
        assert_eq!(prepared.conditioned_inputs[0].geometry, geometry);
        assert_eq!(prepared.conditioned_inputs[0].feature_range, 0..geometry.tokens);

        // The expansion replaces the template's bare <|video|> with the
        // reference Muse form: vid_start, per pair its first-frame timestamp
        // and merged video tokens, frame separators between pairs, vid_end.
        let (vs, sep, ve, vt) = (
            token("<|vid_start|>"),
            token("<|vid_frame_separator|>"),
            token("<|vid_end|>"),
            token("<|video|>"),
        );
        let prefixes: Vec<Vec<u32>> = ["Time: 0.0s", "Time: 0.4s"]
            .iter()
            .map(|t| frontend.encode(t, false).unwrap())
            .collect();
        let mut expected = vec![token("a"), vs];
        for (group, prefix) in prefixes.iter().enumerate() {
            expected.extend_from_slice(prefix);
            expected.extend(std::iter::repeat_n(vt, segment_tokens));
            if group + 1 < prefixes.len() {
                expected.push(sep);
            }
        }
        expected.push(ve);
        expected.push(token("b"));
        assert_eq!(prepared.tokens, expected);

        // Feature indices run across both pairs in stream order; the markers,
        // timestamps, and separators carry none.
        let feature_positions: Vec<usize> = prepared
            .data
            .vision_token_indices
            .iter()
            .enumerate()
            .filter(|(_, index)| **index >= 0)
            .map(|(position, _)| position)
            .collect();
        assert_eq!(feature_positions.len(), geometry.tokens);
        for (feature, position) in feature_positions.iter().enumerate() {
            assert_eq!(prepared.data.vision_token_indices[*position], feature as i32);
        }
        assert!(prepared.data.spans.is_empty());

        // One conditioning event for the whole clip, at its first video token.
        assert_eq!(prepared.conditioning.len(), 1);
        assert_eq!(prepared.conditioning[0].identity, identity);
        let first_video = 2 + prefixes[0].len(); // a, vid_start, prefix...
        assert_eq!(prepared.conditioning[0].position, first_video as u64);

        // The placeholder maps to the whole inserted run.
        assert_eq!(prepared.token_expansions, vec![(1, expected.len() - 3)]);
    }

    #[test]
    fn windowed_video_chunks_across_vision_inputs() {
        // The same clip as windowed_video_expands_into_muse_form, but the
        // per-input patch cap fits exactly one temporal pair: the pairs split
        // into two conditioned inputs sharing one expansion, with adjacent
        // token spans and contiguous feature ranges. The prompt form and the
        // feature stream are identical to the single-input path.
        use crate::frontend::images::video_windowed::VideoInput;
        use crate::frontend::images::{
            ImageEnvelopeTokens, ImageLimits, ImageSettings, WindowedPatchImageSettings,
        };
        use crate::model::contract::{ImagePreparationKind, ImageTokenLayout};
        use std::sync::Arc;

        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let settings = ImageSettings::WindowedPatch(WindowedPatchImageSettings {
            max_image_tokens: 4096,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            envelope: Some(ImageEnvelopeTokens {
                start_token: "<|image_start|>".into(),
                end_token: "<|image_end|>".into(),
            }),
            video_token_id: Some(token("<|video|>")),
        });
        let frames: Vec<RgbImage> = (0..4)
            .map(|seed| RgbImage::new(64, 64, vec![seed * 60 + 10; 64 * 64 * 3]).unwrap())
            .collect();
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_patches_per_image: 36,
                max_total_patches: 8192 * 4,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let geometry = crate::frontend::images::ImageGeometry {
            height: 84,
            width: 84,
            grid_thw: [2, 6, 6],
            patches: 72,
            tokens: 18,
        };
        let identity = processor.semantic_video_identity(&frames);
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        config.video_feature_token = Some(token("<|video|>"));
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: geometry.tokens,
            max_images: 1,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        let syntax = &mut config.contract.frontend;
        syntax.image_layout = Some(ImageLayoutKind::Windowed);
        syntax.image_preparation = Some(ImagePreparationKind::WindowedPatch);
        syntax.position_dimensions = 0;
        syntax.rejected_tokens.clear();
        syntax.image_tokens = Some(ImageTokenLayout {
            feature_token: token("<|patch|>"),
            span: None,
            video_feature_token: Some(token("<|video|>")),
        });
        let text = "a<|video|>b";
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            token_ids: frontend.encode(text, false).unwrap(),
            text: text.into(),
            image_sources: vec![],
            video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let videos = vec![VideoInput {
            description: crate::frontend::images::ImageDescription {
                identity,
                width: 64,
                height: 64,
                geometry,
                video_chunk_timestamps_ms: Vec::new(),
                video_chunk_identities: Vec::new(),
            },
            frames: Arc::new(frames),
            pair_times: vec![0.2, 0.6],
            pair_start_times: vec![0.0, 0.4],
        }];
        let prepared =
            prepare_image_inputs(&config, &frontend, Some(&processor), &rendered, vec![], videos)
                .unwrap();
        assert_eq!(prepared.conditioned_inputs.len(), 2);
        let first = &prepared.conditioned_inputs[0];
        let second = &prepared.conditioned_inputs[1];
        assert_eq!(first.geometry.grid_thw, [1, 6, 6]);
        assert_eq!(second.geometry.grid_thw, [1, 6, 6]);
        assert_eq!(first.geometry.tokens, 9);
        assert_eq!(second.geometry.tokens, 9);
        assert_eq!(first.feature_range, 0..9);
        assert_eq!(second.feature_range, 9..18);
        assert_eq!(first.token_span.end, second.token_span.start);
        let (vs, sep, ve, vt) = (
            token("<|vid_start|>"),
            token("<|vid_frame_separator|>"),
            token("<|vid_end|>"),
            token("<|video|>"),
        );
        let prefixes: Vec<Vec<u32>> = ["Time: 0.0s", "Time: 0.4s"]
            .iter()
            .map(|t| frontend.encode(t, false).unwrap())
            .collect();
        // One conditioning event for the whole clip, at its first feature token.
        assert_eq!(prepared.conditioning.len(), 1);
        assert_eq!(prepared.conditioning[0].identity, identity);
        assert_eq!(
            prepared.conditioning[0].position,
            first.token_span.start as u64 + 1 + prefixes[0].len() as u64
        );
        let mut expected = vec![token("a"), vs];
        for (group, prefix) in prefixes.iter().enumerate() {
            expected.extend_from_slice(prefix);
            expected.extend(std::iter::repeat_n(vt, 9));
            if group + 1 < prefixes.len() {
                expected.push(sep);
            }
        }
        expected.push(ve);
        expected.push(token("b"));
        assert_eq!(prepared.tokens, expected);
        assert_eq!(
            prepared.data.vision_token_indices.iter().filter(|i| **i >= 0).count(),
            18
        );
    }

    #[test]
    fn qwen_video_expands_into_per_pair_timestamp_segments() {
        use crate::frontend::images::video_windowed::VideoInput;
        use crate::frontend::images::{ImageLimits, ImageSettings, QwenImageSettings};
        use std::sync::Arc;

        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let settings = ImageSettings::Qwen(QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: token("<|image_pad|>"),
            video_token_id: token("<|video_pad|>"),
        });
        // 64x64 frames sit at the 4096-pixel floor: one 4x4 patch grid per frame,
        // so each temporal pair renders S = 2x2 = 4 video tokens.
        let frames: Vec<RgbImage> = (0..4)
            .map(|seed| RgbImage::new(64, 64, vec![seed * 60 + 10; 64 * 64 * 3]).unwrap())
            .collect();
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_patches_per_image: 32,
                max_total_patches: 8192 * 4,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let geometry = processor.video_geometry(2, 64, 64).unwrap();
        assert_eq!(geometry.grid_thw, [2, 4, 4]);
        assert_eq!(geometry.tokens, 8);
        let identity = processor.semantic_video_identity(&frames);
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: geometry.tokens,
            max_images: 1,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        let syntax = &mut config.contract.frontend;
        syntax.image_layout = Some(ImageLayoutKind::Qwen);
        syntax.position_dimensions = 3;
        syntax.rejected_tokens.clear();
        let text = "a<|vision_start|><|video_pad|><|vision_end|>b";
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            token_ids: frontend.encode(text, false).unwrap(),
            text: text.into(),
            image_sources: vec![],
            video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let timestamps = ["<0.2 seconds>", "<0.6 seconds>"];
        let videos = vec![VideoInput {
            description: crate::frontend::images::ImageDescription {
                identity,
                width: 64,
                height: 64,
                geometry,
                video_chunk_timestamps_ms: Vec::new(),
                video_chunk_identities: Vec::new(),
            },
            frames: Arc::new(frames),
            pair_times: vec![0.2, 0.6],
            pair_start_times: vec![0.0, 0.4],
        }];
        let prepared =
            prepare_image_inputs(&config, &frontend, Some(&processor), &rendered, vec![], videos)
                .unwrap();
        assert_eq!(prepared.conditioned_inputs.len(), 1);
        assert_eq!(prepared.conditioned_inputs[0].geometry, geometry);
        assert_eq!(prepared.conditioned_inputs[0].feature_range, 0..8);

        // The expansion replaces the template's single vision-marker triple with
        // the reference per-pair form: timestamp text, vision start, merged video
        // tokens, vision end.
        let (vs, ve, vp) = (
            token("<|vision_start|>"),
            token("<|vision_end|>"),
            token("<|video_pad|>"),
        );
        let encoded: Vec<Vec<u32>> = timestamps
            .iter()
            .map(|t| frontend.encode(t, false).unwrap())
            .collect();
        let mut expected = vec![token("a")];
        for ts in &encoded {
            expected.extend_from_slice(ts);
            expected.push(vs);
            expected.extend(std::iter::repeat_n(vp, 4));
            expected.push(ve);
        }
        expected.push(token("b"));
        assert_eq!(prepared.tokens, expected);

        // Image-identical MRoPE: the temporal row is constant per segment while
        // the height and width rows advance over the merged 2x2 grid. Segment 0's
        // stream index and temporal value coincide; afterwards the merged-grid
        // advance and the inter-segment text separate them.
        let k = encoded[0].len() as i64;
        let base0 = 1 + k + 1;
        let base1_index = base0 + 4 + 1 + k + 1;
        let base1_value = base0 + 2 + 1 + k + 1;
        for (index_base, value_base, offset) in [(base0, base0, 0), (base1_index, base1_value, 1)] {
            for p in 0..4u32 {
                let index = index_base as usize + p as usize;
                assert_eq!(prepared.data.positions[index][0], value_base, "segment {offset} pad {p}");
                assert_eq!(
                    prepared.data.positions[index][1],
                    value_base + (p / 2) as i64,
                    "segment {offset} pad {p}"
                );
                assert_eq!(
                    prepared.data.positions[index][2],
                    value_base + (p % 2) as i64,
                    "segment {offset} pad {p}"
                );
            }
        }
        // Text around the video and the timestamp text advance linearly.
        assert_eq!(prepared.data.positions[0][0], 0);
        assert_eq!(prepared.data.positions[1][0], 1);
        let last = prepared.data.positions.len() - 1;
        assert_eq!(prepared.data.positions[last][0], base1_value + 3);
        // Every video token owns one feature index, in stream order.
        let video_positions: Vec<usize> = prepared
            .data
            .vision_token_indices
            .iter()
            .enumerate()
            .filter(|(_, index)| **index >= 0)
            .map(|(position, _)| position)
            .collect();
        assert_eq!(video_positions.len(), 8);
        for (feature, position) in video_positions.iter().enumerate() {
            assert_eq!(prepared.data.vision_token_indices[*position], feature as i32);
        }
        // One conditioning event for the whole clip, at its first video token.
        assert_eq!(prepared.conditioning.len(), 1);
        assert_eq!(prepared.conditioning[0].identity, identity);
        assert_eq!(prepared.conditioning[0].position, base0 as u64);
    }

    #[test]
    fn qwen_video_chunks_across_vision_inputs() {
        // One temporal pair per vision input: the two pairs become two
        // conditioned inputs, while the prompt form and the per-pair MRoPE
        // positions stay identical to the single-input path.
        use crate::frontend::images::video_windowed::VideoInput;
        use crate::frontend::images::{ImageLimits, ImageSettings, QwenImageSettings};
        use std::sync::Arc;

        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let settings = ImageSettings::Qwen(QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: token("<|image_pad|>"),
            video_token_id: token("<|video_pad|>"),
        });
        let frames: Vec<RgbImage> = (0..4)
            .map(|seed| RgbImage::new(64, 64, vec![seed * 60 + 10; 64 * 64 * 3]).unwrap())
            .collect();
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_patches_per_image: 16,
                max_total_patches: 8192 * 4,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        // The full-clip geometry, built directly: video_geometry(2, ..) would
        // trip the one-pair per-input cap this test exercises.
        let geometry = crate::frontend::images::ImageGeometry {
            height: 56,
            width: 56,
            grid_thw: [2, 4, 4],
            patches: 32,
            tokens: 8,
        };
        let identity = processor.semantic_video_identity(&frames);
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        config.video_feature_token = Some(token("<|video_pad|>"));
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: geometry.tokens,
            max_images: 1,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        let syntax = &mut config.contract.frontend;
        syntax.image_layout = Some(ImageLayoutKind::Qwen);
        syntax.position_dimensions = 3;
        syntax.rejected_tokens.clear();
        let text = "a<|vision_start|><|video_pad|><|vision_end|>b";
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            token_ids: frontend.encode(text, false).unwrap(),
            text: text.into(),
            image_sources: vec![],
            video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let videos = vec![VideoInput {
            description: crate::frontend::images::ImageDescription {
                identity,
                width: 64,
                height: 64,
                geometry,
                video_chunk_timestamps_ms: Vec::new(),
                video_chunk_identities: Vec::new(),
            },
            frames: Arc::new(frames),
            pair_times: vec![0.2, 0.6],
            pair_start_times: vec![0.0, 0.4],
        }];
        let prepared =
            prepare_image_inputs(&config, &frontend, Some(&processor), &rendered, vec![], videos)
                .unwrap();
        assert_eq!(prepared.conditioned_inputs.len(), 2);
        let first = &prepared.conditioned_inputs[0];
        let second = &prepared.conditioned_inputs[1];
        assert_eq!(first.geometry.grid_thw, [1, 4, 4]);
        assert_eq!(second.geometry.grid_thw, [1, 4, 4]);
        assert_eq!(first.feature_range, 0..4);
        assert_eq!(second.feature_range, 4..8);
        assert_eq!(first.token_span.end, second.token_span.start);
        assert_eq!(prepared.conditioning.len(), 1);
        // The expanded prompt is the unchanged per-pair form.
        let (vs, ve, vp) = (
            token("<|vision_start|>"),
            token("<|vision_end|>"),
            token("<|video_pad|>"),
        );
        let timestamps = ["<0.2 seconds>", "<0.6 seconds>"];
        let mut expected = vec![token("a")];
        for ts in timestamps.iter() {
            expected.extend(frontend.encode(ts, false).unwrap());
            expected.push(vs);
            expected.extend(std::iter::repeat_n(vp, 4));
            expected.push(ve);
        }
        expected.push(token("b"));
        assert_eq!(prepared.tokens, expected);
        assert_eq!(
            prepared.data.vision_token_indices.iter().filter(|i| **i >= 0).count(),
            8
        );
    }

    #[test]
    fn qwen_mixed_image_and_video_inputs_follow_prompt_order() {
        use crate::frontend::images::video_windowed::VideoInput;
        use crate::frontend::images::{ImageInput, ImageLimits, ImageSettings, ImageSource, QwenImageSettings};
        use std::sync::Arc;

        let frontend = image_frontend();
        let token = |text: &str| frontend.encode(text, false).unwrap()[0];
        let settings = ImageSettings::Qwen(QwenImageSettings {
            min_pixels: 4096,
            max_pixels: 65536,
            position_side: 48,
            image_token_id: token("<|image_pad|>"),
            video_token_id: token("<|video_pad|>"),
        });
        let frames: Vec<RgbImage> = (0..4)
            .map(|seed| RgbImage::new(64, 64, vec![seed * 60 + 10; 64 * 64 * 3]).unwrap())
            .collect();
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                max_patches_per_image: 32,
                max_total_patches: 8192 * 4,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        let geometry = processor.video_geometry(2, 64, 64).unwrap();
        let mut config = super::super::tests::config();
        config.limits.max_sequence_tokens = 8192;
        config.limits.prefill_chunk_size = 4096;
        config.contract.vocabulary = 1000;
        config.contract.input_vocabulary = 1005;
        config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 4,
            features_per_request: 12,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![geometry.patches],
            patch_features: 0,
        };
        let syntax = &mut config.contract.frontend;
        syntax.image_layout = Some(ImageLayoutKind::Qwen);
        syntax.position_dimensions = 3;
        syntax.rejected_tokens.clear();
        let text = "a<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>b";
        let rendered = RenderedPrompt {
            message_boundaries: Vec::new(),
            token_ids: frontend.encode(text, false).unwrap(),
            text: text.into(),
            image_sources: vec![],
            video_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let image = RgbImage::new(64, 64, vec![7; 64 * 64 * 3]).unwrap();
        let images = vec![ImageInput {
            description: processor.describe_image(&image).unwrap(),
            source: ImageSource::Decoded(Arc::new(image)),
        }];
        let videos = vec![VideoInput {
            description: crate::frontend::images::ImageDescription {
                identity: processor.semantic_video_identity(&frames),
                width: 64,
                height: 64,
                geometry,
                video_chunk_timestamps_ms: Vec::new(),
                video_chunk_identities: Vec::new(),
            },
            frames: Arc::new(frames),
            pair_times: vec![0.2, 0.6],
            pair_start_times: vec![0.0, 0.4],
        }];
        let prepared = prepare_image_inputs(
            &config, &frontend, Some(&processor), &rendered, images, videos,
        )
        .unwrap();
        // The image precedes the video in the prompt, so its feature range comes first.
        assert_eq!(prepared.conditioned_inputs.len(), 2);
        assert_eq!(prepared.conditioned_inputs[0].geometry.grid_thw, [1, 4, 4]);
        assert_eq!(prepared.conditioned_inputs[1].geometry.grid_thw, [2, 4, 4]);
        assert_eq!(prepared.conditioned_inputs[0].feature_range, 0..4);
        assert_eq!(prepared.conditioned_inputs[1].feature_range, 4..12);
        assert!(
            prepared.conditioned_inputs[0].token_span.end
                <= prepared.conditioned_inputs[1].token_span.start
        );
        assert_eq!(
            prepared
                .data
                .vision_token_indices
                .iter()
                .filter(|index| **index >= 0)
                .count(),
            12
        );
        assert_eq!(prepared.conditioning.len(), 2);
    }
}
