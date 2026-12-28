/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::model::PromptData;
use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ExpansionInput, ImageDescription, ImageProcessor, VideoExpansion},
    },
    model::PreparedInput,
};

fn one_token(mut tokens: Vec<u32>) -> Result<u32> {
    if tokens.len() == 1 {
        Ok(tokens.pop().expect("length was checked"))
    } else {
        Err("placeholder must encode to one token".into())
    }
}

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    videos: &[VideoExpansion],
) -> Result<PreparedInput> {
    let image_pad = one_token(frontend.encode("<|image_pad|>", false)?)?;
    let video_pad = one_token(frontend.encode("<|video_pad|>", false)?)?;
    if videos.is_empty() {
        return prepare_input_native(frontend, processor, rendered, images);
    }
    let (tokens, positions, vision_token_indices, conditioning, token_expansions, expansion_inputs) =
        if images.is_empty() && videos.is_empty() {
            if rendered
                .token_ids
                .iter()
                .any(|id| *id == image_pad || *id == video_pad)
            {
                return Err(
                    "image/video placeholders require matching supported image inputs".into(),
                );
            }
            let positions = (0..rendered.token_ids.len())
                .map(|position| [position as i64; 3])
                .collect();
            let indices = vec![-1; rendered.token_ids.len()];
            (
                rendered.token_ids.clone(),
                positions,
                indices,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let processor = processor.ok_or("image processing is unavailable")?;
            let processed = if images.is_empty() {
                crate::frontend::images::ProcessedImages::default()
            } else {
                processor.describe_inputs(images)?
            };
            let expanded =
                processor.expand_prompt(frontend, &rendered.token_ids, &processed, videos)?;
            let positions = (0..expanded.token_ids.len())
                .map(|position| {
                    [
                        expanded.position_ids[1][position],
                        expanded.position_ids[2][position],
                        expanded.position_ids[3][position],
                    ]
                })
                .collect();
            // One conditioning event per input, at the first token of its feature
            // span. A video contributes one event for the whole clip: every
            // segment's features derive from the same decoded video.
            let mut conditioning = Vec::with_capacity(images.len() + videos.len());
            let mut image = 0;
            let mut video = 0;
            let mut video_segments = 0usize;
            for (position, kind) in expanded.mm_token_type_ids.iter().enumerate() {
                match *kind {
                    1 if position == 0 || expanded.mm_token_type_ids[position - 1] != 1 => {
                        let source = &images[image];
                        conditioning.push(ConditioningEvent {
                            position: position as u64,
                            identity: source.identity,
                        });
                        image += 1;
                    }
                    2 if position == 0 || expanded.mm_token_type_ids[position - 1] != 2 => {
                        if video_segments == 0 {
                            conditioning.push(ConditioningEvent {
                                position: position as u64,
                                identity: videos[video].identity,
                            });
                        }
                        video_segments += 1;
                        if video_segments == videos[video].geometry.grid_thw[0] as usize {
                            video += 1;
                            video_segments = 0;
                        }
                    }
                    _ => {}
                }
            }
            if image != images.len() || video != videos.len() {
                return Err("expanded vision spans do not match input count".into());
            }
            let mut index = 0;
            let indices = expanded
                .mm_token_type_ids
                .iter()
                .map(|kind| {
                    if *kind == 1 || *kind == 2 {
                        let value = index;
                        index += 1;
                        value
                    } else {
                        -1
                    }
                })
                .collect();
            let mut token_expansions = Vec::with_capacity(images.len() + videos.len());
            let mut expansion_inputs = Vec::with_capacity(images.len() + videos.len());
            let mut image = 0;
            let mut video = 0;
            for (position, token) in rendered.token_ids.iter().enumerate() {
                if *token == image_pad {
                    let description = images
                        .get(image)
                        .ok_or("image placeholders exceed prepared images")?;
                    token_expansions.push((position, description.geometry.tokens - 1));
                    expansion_inputs.push(ExpansionInput::Image(image));
                    image += 1;
                } else if *token == video_pad {
                    let video_expansion = videos
                        .get(video)
                        .ok_or("video placeholders exceed prepared videos")?;
                    // Qwen form: per group, timestamp text + vision markers
                    // around the group's S video tokens.
                    let pairs = video_expansion.geometry.grid_thw[0] as usize;
                    let segment_tokens = video_expansion.geometry.tokens / pairs;
                    let inserted: usize = video_expansion
                        .group_prefixes
                        .iter()
                        .map(|ts| ts.len() + segment_tokens + 2)
                        .sum();
                    token_expansions.push((position, inserted - 1));
                    expansion_inputs.push(ExpansionInput::Video(video));
                    video += 1;
                }
            }
            if image != images.len() || video != videos.len() {
                return Err("prompt placeholders do not match prepared inputs".into());
            }
            (
                expanded.token_ids,
                positions,
                indices,
                conditioning,
                token_expansions,
                expansion_inputs,
            )
        };
    Ok(PreparedInput {
        tokens,
        token_expansions,
        expansion_inputs,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: Vec::new(),
            ..PromptData::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

fn prepare_input_native(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let image_ids = frontend.encode("<|image_pad|>", false)?;
    let video_ids = frontend.encode("<|video_pad|>", false)?;
    let placeholders = [image_ids.clone(), video_ids.clone()].concat();
    let (tokens, positions, vision_token_indices, conditioning, token_expansions) = if images.is_empty() {
        if rendered
            .token_ids
            .iter()
            .any(|id| placeholders.contains(id))
        {
            return Err("image/video placeholders require matching supported image inputs".into());
        }
        let positions = (0..rendered.token_ids.len())
            .map(|position| [position as i64; 3])
            .collect();
        let indices = vec![-1; rendered.token_ids.len()];
        (
            rendered.token_ids.clone(),
            positions,
            indices,
            Vec::new(),
            Vec::new(),
        )
    } else {
        let processor = processor.ok_or("image processing is unavailable")?;
        let processed = processor.describe_inputs(images)?;
        let use_timestamps = processor.video_config().is_some_and(|cfg| {
            cfg.framing == crate::frontend::images::video::VideoFramingKind::TimestampedBracketed
        });
        let timestamps: Vec<Option<&[u64]>> = images
            .iter()
            .map(|desc| {
                (use_timestamps && !desc.video_chunk_timestamps_ms.is_empty())
                    .then_some(desc.video_chunk_timestamps_ms.as_slice())
            })
            .collect();
        let expanded = processor.expand_prompt_with_timestamps(
            frontend,
            &rendered.token_ids,
            &processed,
            &timestamps,
        )?;
        if expanded.item_expansions.len() != images.len() {
            return Err("expanded image/video spans do not match input count".into());
        }
        let positions = (0..expanded.token_ids.len())
            .map(|position| {
                [
                    expanded.position_ids[1][position],
                    expanded.position_ids[2][position],
                    expanded.position_ids[3][position],
                ]
            })
            .collect();
        let mut conditioning = Vec::new();
        let mut token_expansions = Vec::with_capacity(images.len());
        for (desc, span) in images.iter().zip(&expanded.item_expansions) {
            token_expansions.push((span.original_index, span.additional_tokens));
            if desc.is_video() {
                for (chunk, &pos) in span.chunk_starts.iter().enumerate() {
                    let identity = desc
                        .video_chunk_identities
                        .get(chunk)
                        .copied()
                        .unwrap_or(desc.identity);
                    conditioning.push(ConditioningEvent {
                        position: pos as u64,
                        identity,
                    });
                }
            } else {
                let &pos = span
                    .chunk_starts
                    .first()
                    .ok_or("expanded image span is missing its start position")?;
                conditioning.push(ConditioningEvent {
                    position: pos as u64,
                    identity: desc.identity,
                });
            }
        }
        let mut index = 0i32;
        let indices = expanded
            .mm_token_type_ids
            .iter()
            .map(|kind| {
                if *kind == 1 || *kind == 2 {
                    let value = index;
                    index += 1;
                    value
                } else {
                    -1
                }
            })
            .collect();
        (
            expanded.token_ids,
            positions,
            indices,
            conditioning,
            token_expansions,
        )
    };
    Ok(PreparedInput {
        expansion_inputs: Vec::new(),
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: Vec::new(),
            ..PromptData::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}
