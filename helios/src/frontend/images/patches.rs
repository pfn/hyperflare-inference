/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Area-bounded resizing and spatially grouped RGB patch packing.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Normalization {
    Symmetric,
    Channel { mean: [f32; 3], std: [f32; 3] },
    ScaledChannel { mean: [f32; 3], std: [f32; 3] },
}

#[derive(Clone)]
pub(super) struct PatchProcessor {
    pub(super) limits: ImageLimits,
    pub(super) patch_size: usize,
    pub(super) min_pixels: usize,
    pub(super) max_pixels: usize,
    pub(super) normalization: Normalization,
    pub(super) resize: fn(&RgbImage, usize, usize) -> Vec<u8>,
}

impl PatchProcessor {
    pub(super) fn pixel_width(&self) -> usize {
        3 * 2 * self.patch_size * self.patch_size
    }

    pub fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        check_input_extent(self.limits, width, height)?;
        if width.max(height) as f64 / width.min(height) as f64 > 200.0 {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image aspect ratio exceeds 200",
            ))));
        }
        let factor = (self.patch_size * MERGE) as f64;
        let (h, w) = (height as f64, width as f64);
        let mut target_h = ((h / factor).round_ties_even() * factor).max(factor);
        let mut target_w = ((w / factor).round_ties_even() * factor).max(factor);
        if target_h * target_w > self.max_pixels as f64 {
            let beta = (h * w / self.max_pixels as f64).sqrt();
            target_h = ((h / beta / factor).floor() * factor).max(factor);
            target_w = ((w / beta / factor).floor() * factor).max(factor);
        } else if target_h * target_w < self.min_pixels as f64 {
            let beta = (self.min_pixels as f64 / (h * w)).sqrt();
            target_h = (h * beta / factor).ceil() * factor;
            target_w = (w * beta / factor).ceil() * factor;
        }
        let (height, width) = (target_h as usize, target_w as usize);
        let patches = height / self.patch_size * (width / self.patch_size);
        check_image_patches(self.limits, patches)?;
        Ok(ImageGeometry {
            height,
            width,
            grid_thw: [
                1,
                (height / self.patch_size) as i64,
                (width / self.patch_size) as i64,
            ],
            patches,
            tokens: patches / (MERGE * MERGE),
        })
    }

    pub fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        Ok((
            geometry,
            (self.resize)(image, geometry.width, geometry.height),
        ))
    }

    /// Packs a sampled frame sequence as temporal pairs for video input.
    ///
    /// Consecutive frames form pairs; each pair packs exactly like an image
    /// except the temporal dimension sources the pair's two frames instead of
    /// duplicating one frame. An odd frame count repeats the last frame before
    /// pairing, matching the reference processor's index padding. The whole
    /// clip packs as one vision input: one geometry with grid
    /// `[pairs, height / patch_size, width / patch_size]` and one cu_seqlens
    /// span, so the vision tower attends across the full clip.
    pub fn process_frames(&self, frames: &[RgbImage]) -> Result<ProcessedImages> {
        if frames.is_empty() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video frame sequence is empty",
            ))));
        }
        let mut padded: Vec<&RgbImage> = frames.iter().collect();
        if padded.len() % 2 == 1 {
            padded.push(padded.last().expect("non-empty frame sequence"));
        }
        let first = padded[0];
        let frame_geometry = self.geometry(first.width, first.height)?;
        for frame in &padded[1..] {
            if frame.width != first.width || frame.height != first.height {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "video frames do not share one source size",
                ))));
            }
        }
        let pairs = padded.len() / 2;
        let total = frame_geometry
            .patches
            .checked_mul(pairs)
            .ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("patch count overflow"))))?;
        self.limits.check_batch(1, total)?;
        let pixel_width = self.pixel_width();
        let mut result = ProcessedImages {
            pixel_values: Vec::with_capacity(
                total
                    .checked_mul(pixel_width)
                    .ok_or(Error::frontend(FrontendError::Input(Failure::new(
                        "patch buffer extent overflow",
                    ))))?,
            ),
            geometry: vec![ImageGeometry {
                height: frame_geometry.height,
                width: frame_geometry.width,
                grid_thw: [
                    pairs as i64,
                    frame_geometry.grid_thw[1],
                    frame_geometry.grid_thw[2],
                ],
                patches: total,
                tokens: total / (MERGE * MERGE),
            }],
            position_ids: Vec::with_capacity(total),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0],
            cu_window_seqlens: vec![],
            reverse_index: vec![],
        };
        result.reserve_outputs(total, pixel_width, false, 1, 2)?;
        let normalized: [Vec<f32>; 3] = std::array::from_fn(|channel| {
            (0..256)
                .map(|value| match self.normalization {
                    Normalization::Symmetric => (value as f32 - 127.5) / 127.5,
                    Normalization::ScaledChannel { mean, std } => {
                        (value as f32 - mean[channel] * 255.) / (std[channel] * 255.)
                    }
                    Normalization::Channel { mean, std } => {
                        (value as f32 * (1.0 / 255.0) - mean[channel]) / std[channel]
                    }
                })
                .collect()
        });
        let resized: Vec<Vec<u8>> = padded
            .iter()
            .map(|frame| (self.resize)(frame, frame_geometry.width, frame_geometry.height))
            .collect();
        let grid_h = frame_geometry.height / self.patch_size;
        let grid_w = frame_geometry.width / self.patch_size;
        for pair in 0..pairs {
            let (even_frame, odd_frame) = (&resized[pair * 2], &resized[pair * 2 + 1]);
            for by in 0..grid_h / MERGE {
                for bx in 0..grid_w / MERGE {
                    for dy in 0..MERGE {
                        for dx in 0..MERGE {
                            let (row, col) = (by * MERGE + dy, bx * MERGE + dx);
                            result.position_ids.push([row as i64, col as i64]);
                            for channel in 0..3 {
                                for frame in [even_frame, odd_frame] {
                                    for y in 0..self.patch_size {
                                        for x in 0..self.patch_size {
                                            let byte = frame[((row * self.patch_size + y)
                                                * frame_geometry.width
                                                + col * self.patch_size
                                                + x)
                                                * 3
                                                + channel];
                                            result
                                                .pixel_values
                                                .push(normalized[channel][byte as usize]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        result
            .cu_seqlens
            .push(result.cu_seqlens.last().unwrap() + total as i32);
        Ok(result)
    }

    pub fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.limits.check_batch(images.len(), 0)?;
        let geometry: Vec<_> = images
            .iter()
            .map(|image| self.geometry(image.width, image.height))
            .collect::<Result<_>>()?;
        let total: usize = geometry
            .iter()
            .try_fold(0usize, |sum, image| sum.checked_add(image.patches))
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new("patch count overflow")))
            })?;
        self.limits.check_batch(images.len(), total)?;
        let pixel_width = self.pixel_width();
        let mut result = ProcessedImages {
            pixel_values: Vec::with_capacity(
                total
                    .checked_mul(pixel_width)
                    .ok_or(Error::frontend(FrontendError::Input(Failure::new(
                        "patch buffer extent overflow",
                    ))))?,
            ),
            geometry,
            position_ids: Vec::with_capacity(total),
            interpolation_indices: Vec::new(),
            interpolation_weights: Vec::new(),
            cu_seqlens: vec![0],
            cu_window_seqlens: vec![],
            reverse_index: vec![],
        };
        result.reserve_outputs(total, pixel_width, false, images.len(), images.len() + 1)?;
        let normalized: [Vec<f32>; 3] = std::array::from_fn(|channel| {
            (0..256)
                .map(|value| match self.normalization {
                    Normalization::Symmetric => (value as f32 - 127.5) / 127.5,
                    Normalization::ScaledChannel { mean, std } => {
                        (value as f32 - mean[channel] * 255.) / (std[channel] * 255.)
                    }
                    Normalization::Channel { mean, std } => {
                        (value as f32 * (1.0 / 255.0) - mean[channel]) / std[channel]
                    }
                })
                .collect()
        });
        for (image, geometry) in images.iter().zip(&result.geometry) {
            let pixels = (self.resize)(image, geometry.width, geometry.height);
            let grid_h = geometry.height / self.patch_size;
            let grid_w = geometry.width / self.patch_size;
            for by in 0..grid_h / MERGE {
                for bx in 0..grid_w / MERGE {
                    for dy in 0..MERGE {
                        for dx in 0..MERGE {
                            let (row, col) = (by * MERGE + dy, bx * MERGE + dx);
                            result.position_ids.push([row as i64, col as i64]);
                            for channel in 0..3 {
                                for _temporal in 0..2 {
                                    for y in 0..self.patch_size {
                                        for x in 0..self.patch_size {
                                            let byte = pixels[((row * self.patch_size + y)
                                                * geometry.width
                                                + col * self.patch_size
                                                + x)
                                                * 3
                                                + channel];
                                            result
                                                .pixel_values
                                                .push(normalized[channel][byte as usize]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            result
                .cu_seqlens
                .push(result.cu_seqlens.last().unwrap() + geometry.patches as i32);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;

    fn identity_resize(image: &RgbImage, width: usize, height: usize) -> Vec<u8> {
        assert_eq!((image.width(), image.height()), (width, height));
        image.pixels().to_vec()
    }

    fn processor() -> PatchProcessor {
        PatchProcessor {
            limits: ImageLimits::default(),
            patch_size: 16,
            min_pixels: 1024,
            max_pixels: 1 << 20,
            normalization: Normalization::Symmetric,
            resize: identity_resize,
        }
    }

    fn solid_frame(width: usize, height: usize, value: u8) -> RgbImage {
        RgbImage::new(width, height, vec![value; width * height * 3]).expect("solid frame")
    }

    #[test]
    fn pairs_two_frames_and_reports_the_video_grid() {
        let frames = [solid_frame(64, 64, 100), solid_frame(64, 64, 200)];
        let processed = processor().process_frames(&frames).expect("pack");
        assert_eq!(processed.geometry.len(), 1);
        let geometry = &processed.geometry[0];
        assert_eq!(geometry.grid_thw, [1, 4, 4]);
        assert_eq!(geometry.patches, 16);
        assert_eq!(geometry.tokens, 4);
        assert_eq!(processed.cu_seqlens, vec![0, 16]);
        assert_eq!(processed.position_ids.len(), 16);
        assert_eq!(processed.pixel_values.len(), 16 * 1536);
        assert_eq!(&processed.position_ids[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);
        // Patch (0, 0) is the first 1536 values: [channel][temporal][y][x].
        // Temporal slot 0 carries frame A's pixel, slot 1 frame B's.
        let slot = |temporal: usize| processed.pixel_values[temporal * 256];
        assert_eq!(slot(0), (100.0 - 127.5) / 127.5);
        assert_eq!(slot(1), (200.0 - 127.5) / 127.5);
    }

    #[test]
    fn pads_an_odd_frame_count_by_repeating_the_last() {
        let frames = [
            solid_frame(64, 64, 50),
            solid_frame(64, 64, 60),
            solid_frame(64, 64, 70),
        ];
        let processed = processor().process_frames(&frames).expect("pack");
        assert_eq!(processed.geometry[0].grid_thw[0], 2);
        // Both pairs share one vision sequence; cu_window_seqlens separates slices.
        assert_eq!(processed.cu_seqlens, vec![0, 32]);
        // Pair 1 repeats frame 70 in both temporal slots of patch (0, 0).
        let base = 16 * 1536;
        assert_eq!(
            processed.pixel_values[base],
            processed.pixel_values[base + 256]
        );
        assert_eq!(processed.pixel_values[base], (70.0 - 127.5) / 127.5);
    }

    #[test]
    fn rejects_mismatched_frame_sizes_and_empty_sequences() {
        let frames = [solid_frame(64, 64, 100), solid_frame(32, 32, 100)];
        assert!(processor().process_frames(&frames).is_err());
        assert!(processor().process_frames(&[]).is_err());
    }
}
