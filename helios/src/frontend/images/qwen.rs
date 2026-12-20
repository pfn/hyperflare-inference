/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Qwen image profile, learned position interpolation and multimodal prompt positions.

use super::*;

#[derive(Clone)]
pub(super) struct QwenProcessor {
    pub(super) patches: patches::PatchProcessor,
    pub(super) position_side: usize,
    pub(super) image_token_id: u32,
    pub(super) video_token_id: u32,
}

impl QwenProcessor {
    pub(super) fn load(settings: &QwenImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.min_pixels == 0
            || settings.max_pixels < settings.min_pixels
            || settings.position_side != 48
            || settings.image_token_id == settings.video_token_id
        {
            return Err("invalid prepared Qwen image settings".into());
        }
        Ok(Self {
            patches: patches::PatchProcessor {
                limits,
                patch_size: PATCH,
                min_pixels: settings.min_pixels,
                max_pixels: settings.max_pixels,
                normalization: patches::Normalization::Symmetric,
                resize: resize::resize,
            },
            position_side: settings.position_side,
            image_token_id: settings.image_token_id,
            video_token_id: settings.video_token_id,
        })
    }

    pub fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        let mut result = self.patches.process(images)?;
        self.interpolate(&mut result);
        Ok(result)
    }

    /// Packs a sampled frame sequence as one video vision input, with the same
    /// learned-position interpolation the image path applies.
    pub fn process_frames(&self, frames: &[RgbImage]) -> Result<ProcessedImages> {
        let mut result = self.patches.process_frames(frames)?;
        self.interpolate(&mut result);
        Ok(result)
    }

    /// Maps every patch position onto the learned `position_side` grid.
    fn interpolate(&self, result: &mut ProcessedImages) {
        let side = self.position_side;
        let mut start = 0;
        result
            .interpolation_indices
            .reserve_exact(result.position_ids.len());
        result
            .interpolation_weights
            .reserve_exact(result.position_ids.len());
        for geometry in &result.geometry {
            let grid_h = geometry.height / PATCH;
            let grid_w = geometry.width / PATCH;
            for &[row, col] in &result.position_ids[start..start + geometry.patches] {
                let (yi, yw) = interpolation_axis(row as usize, grid_h, side);
                let (xi, xw) = interpolation_axis(col as usize, grid_w, side);
                result.interpolation_indices.push([
                    (yi[0] * side + xi[0]) as i64,
                    (yi[0] * side + xi[1]) as i64,
                    (yi[1] * side + xi[0]) as i64,
                    (yi[1] * side + xi[1]) as i64,
                ]);
                result.interpolation_weights.push([
                    yw[0] * xw[0],
                    yw[0] * xw[1],
                    yw[1] * xw[0],
                    yw[1] * xw[1],
                ]);
            }
            start += geometry.patches;
        }
    }

    /// Expands the image and video placeholders in already rendered chat tokens,
    /// in input order. Inputs contain no padding; the scheduler adds padding
    /// outside logical lengths.
    ///
    /// Each video expands into the reference per-pair form
    /// `<{seconds}><|vision_start|><|video_pad|>×S<|vision_end|>`: the compat
    /// template renders one `<|vision_start|><|video_pad|><|vision_end|>` per
    /// video part, and the expansion replaces that triple, so every temporal
    /// pair gets its own timestamp text and vision markers.
    pub fn expand_prompt(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
        videos: &[super::VideoExpansion],
    ) -> Result<ImagePrompt> {
        if frontend.encode(IMAGE_TOKEN, false)? != [self.image_token_id] {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image token ID does not match tokenizer",
            ))));
        }
        let image_placeholders = prompt_token_ids
            .iter()
            .filter(|id| **id == self.image_token_id)
            .count();
        if image_placeholders != images.geometry.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image placeholder count does not match prepared images",
            ))));
        }
        let video_placeholders = prompt_token_ids
            .iter()
            .filter(|id| **id == self.video_token_id)
            .count();
        if video_placeholders != videos.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video placeholder count does not match prepared videos",
            ))));
        }
        let vision_markers = (video_placeholders > 0)
            .then(|| -> Result<(u32, u32)> {
                let start = match frontend.encode("<|vision_start|>", false)?.as_slice() {
                    [id] => *id,
                    _ => {
                        return Err(Error::frontend(FrontendError::Input(Failure::new(
                            "vision start must encode to one token",
                        ))))
                    }
                };
                let end = match frontend.encode("<|vision_end|>", false)?.as_slice() {
                    [id] => *id,
                    _ => {
                        return Err(Error::frontend(FrontendError::Input(Failure::new(
                            "vision end must encode to one token",
                        ))))
                    }
                };
                Ok((start, end))
            })
            .transpose()?;
        // Vision runs in prompt order: (expected modality, post-merge height, width).
        let mut runs: Vec<(i32, i64, i64)> = Vec::new();
        let mut token_ids = Vec::new();
        let mut mm_token_type_ids: Vec<i32> = Vec::new();
        let mut image_geometries = images.geometry.iter();
        let mut video_expansions = videos.iter();
        let mut index = 0;
        while index < prompt_token_ids.len() {
            let id = prompt_token_ids[index];
            if id == self.image_token_id {
                let geometry = image_geometries.next().expect("placeholder count was checked");
                token_ids.extend(std::iter::repeat_n(self.image_token_id, geometry.tokens));
                mm_token_type_ids.extend(std::iter::repeat_n(1, geometry.tokens));
                runs.push((
                    1,
                    geometry.grid_thw[1] / MERGE as i64,
                    geometry.grid_thw[2] / MERGE as i64,
                ));
                index += 1;
            } else if id == self.video_token_id {
                let video = video_expansions.next().expect("placeholder count was checked");
                let (vision_start, vision_end) =
                    vision_markers.expect("video placeholders were checked");
                let pairs = video.geometry.grid_thw[0] as usize;
                if video.group_prefixes.len() != pairs {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "video timestamp count does not match its temporal pairs",
                    ))));
                }
                let height = video.geometry.grid_thw[1] / MERGE as i64;
                let width = video.geometry.grid_thw[2] / MERGE as i64;
                let segment_tokens = (height * width) as usize;
                if video.geometry.tokens != pairs * segment_tokens {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "video token count does not match its temporal pairs",
                    ))));
                }
                if index == 0
                    || prompt_token_ids[index - 1] != vision_start
                    || prompt_token_ids.get(index + 1) != Some(&vision_end)
                    || token_ids.last() != Some(&vision_start)
                {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "video placeholder requires an enclosing vision start and end",
                    ))));
                }
                // The template's single vision markers enclose the whole video;
                // every temporal pair gets its own.
                token_ids.pop();
                mm_token_type_ids.pop();
                for timestamp in &video.group_prefixes {
                    token_ids.extend_from_slice(timestamp);
                    mm_token_type_ids.extend(std::iter::repeat_n(0, timestamp.len()));
                    token_ids.push(vision_start);
                    mm_token_type_ids.push(0);
                    token_ids.extend(std::iter::repeat_n(self.video_token_id, segment_tokens));
                    mm_token_type_ids.extend(std::iter::repeat_n(2, segment_tokens));
                    token_ids.push(vision_end);
                    mm_token_type_ids.push(0);
                    runs.push((2, height, width));
                }
                index += 2;
            } else {
                token_ids.push(id);
                mm_token_type_ids.push(0);
                index += 1;
            }
        }
        let mut positions: [Vec<i64>; 4] =
            std::array::from_fn(|_| Vec::with_capacity(token_ids.len()));
        positions[0].extend((0..token_ids.len()).map(|position| position as i64));
        let (mut offset, mut current, mut run) = (0, 0i64, 0);
        while offset < token_ids.len() {
            let modality = mm_token_type_ids[offset];
            let end = offset
                + mm_token_type_ids[offset..]
                    .iter()
                    .take_while(|value| **value == modality)
                    .count();
            if modality == 0 {
                for row in &mut positions[1..] {
                    row.extend((0..end - offset).map(|index| current + index as i64));
                }
                current += (end - offset) as i64;
            } else {
                let &(expected, height, width) = runs.get(run).ok_or_else(|| {
                    Error::frontend(FrontendError::Input(Failure::new(
                        "expanded vision span has no prepared grid",
                    )))
                })?;
                if expected != modality || end - offset != (height * width) as usize {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "expanded vision span does not match its grid",
                    ))));
                }
                for y in 0..height {
                    for x in 0..width {
                        positions[1].push(current);
                        positions[2].push(current + y);
                        positions[3].push(current + x);
                    }
                }
                current += height.max(width);
                run += 1;
            }
            offset = end;
        }
        if run != runs.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "prepared vision input was not consumed by prompt",
            ))));
        }
        Ok(ImagePrompt {
            rope_delta: current - token_ids.len() as i64,
            token_ids,
            mm_token_type_ids,
            position_ids: positions,
        })
    }
}

fn interpolation_axis(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let source = index as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
    let floor = source.floor();
    let distance = source - floor;
    (
        [floor as usize, (floor as usize + 1).min(side - 1)],
        [1.0 - distance, 1.0 - (distance - 1.0).abs()],
    )
}
