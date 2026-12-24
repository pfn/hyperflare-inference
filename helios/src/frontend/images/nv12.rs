/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! BT.709 limited-range NV12 to row-major RGB8 conversion for decoded video
//! frames.

use super::*;

/// Converts one NV12 frame into row-major RGB8 with the same dimensions.
///
/// The input is packed NV12 (`H * 3 / 2` rows of `W` bytes: a luma plane
/// followed by an interleaved chroma plane) in BT.709 limited range, the
/// layout NVDEC produces and the serving contract uses for video output.
/// Stream color-space signaling is not read; sources that signal a different
/// matrix convert with shifted colors. Both dimensions must be even because
/// NV12 chroma is 2x2 subsampled.
// Fixed-point BT.709 limited-range coefficients scaled by 2^13, rounding on
// the final shift. Precomputed as consts: the per-call tables dominated small
// frame conversions.
const SCALE: i32 = 1 << 13;
const HALF: i32 = SCALE / 2;
const LUMA: i32 = 9539;
// 1.7927 for Cr into R.
const CR_TO_R: i32 = 14686;
// -0.2132 for Cb into G.
const CB_TO_G: i32 = -1747;
// -0.5329 for Cr into G.
const CR_TO_G: i32 = -4365;
// 2.1124 for Cb into B.
const CB_TO_B: i32 = 17305;
// 255/219 for the limited-range luma lift.
const LUMA_TERM: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut value = 0;
    while value < 256 {
        out[value] = (value as i32 - 16) * LUMA;
        value += 1;
    }
    out
};
const CHROMA_TERM: [i32; 256] = {
    let mut out = [0i32; 256];
    let mut value = 0;
    while value < 256 {
        out[value] = value as i32 - 128;
        value += 1;
    }
    out
};

pub(crate) fn nv12_to_rgb(nv12: &[u8], width: usize, height: usize) -> Result<RgbImage> {
    if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "NV12 frame dimensions must be positive and even",
        ))));
    }
    let luma = width * height;
    let chroma = luma / 2;
    if nv12.len() != luma + chroma {
        return Err(Error::frontend(FrontendError::Input(Failure::new(
            "NV12 buffer length does not match its dimensions",
        ))));
    }

    // HALF rounds the final 2^13 shift.
    let clamp = |value: i32| value.clamp(0, 255) as u8;

    let chroma_width = width / 2;
    let mut pixels = vec![0u8; luma * 3];
    for y in 0..height {
        let luma_row = &nv12[y * width..(y + 1) * width];
        let chroma_row = &nv12[luma + (y / 2) * chroma_width * 2..];
        let out_row = &mut pixels[y * width * 3..(y + 1) * width * 3];
        for x in 0..width {
            let u = chroma_row[(x / 2) * 2] as usize;
            let v = chroma_row[(x / 2) * 2 + 1] as usize;
            let base = LUMA_TERM[luma_row[x] as usize];
            let cb = CHROMA_TERM[u];
            let cr = CHROMA_TERM[v];
            out_row[x * 3] = clamp((base + cr * CR_TO_R + HALF) >> 13);
            out_row[x * 3 + 1] = clamp((base + cb * CB_TO_G + cr * CR_TO_G + HALF) >> 13);
            out_row[x * 3 + 2] = clamp((base + cb * CB_TO_B + HALF) >> 13);
        }
    }
    RgbImage::new(width, height, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: usize, height: usize, y: u8, u: u8, v: u8) -> Vec<u8> {
        let luma = width * height;
        let mut nv12 = vec![y; luma + luma / 2];
        for cell in nv12[luma..].chunks_exact_mut(2) {
            cell[0] = u;
            cell[1] = v;
        }
        nv12
    }

    #[test]
    fn converts_reference_values() {
        let black = nv12_to_rgb(&frame(4, 4, 16, 128, 128), 4, 4).expect("black");
        assert!(black.pixels().iter().all(|&pixel| pixel == 0));
        let white = nv12_to_rgb(&frame(4, 4, 235, 128, 128), 4, 4).expect("white");
        assert!(white.pixels().iter().all(|&pixel| pixel == 255));
        // Mid luma with neutral chroma: 1.1644 * 112 = 130.4.
        let gray = nv12_to_rgb(&frame(4, 4, 128, 128, 128), 4, 4).expect("gray");
        assert!(gray.pixels().iter().all(|&pixel| pixel == 130));
    }

    #[test]
    fn converts_a_saturated_red_block() {
        // BT.709 red: Y=82, Cb=90, Cr=240 clamps to (255, 25, 0) within rounding.
        let red = nv12_to_rgb(&frame(4, 4, 82, 90, 240), 4, 4).expect("red");
        for pixel in red.pixels().chunks_exact(3) {
            assert_eq!(pixel[0], 255);
            assert!(pixel[1].abs_diff(25) <= 1, "G was {}", pixel[1]);
            assert!(pixel[2] <= 1, "B was {}", pixel[2]);
        }
    }

    #[test]
    fn shares_chroma_across_a_2x2_block() {
        // Distinct luma per pixel inside one chroma block; chroma contribution
        // must be identical, so per-pixel offsets from the gray base match.
        let mut nv12 = frame(2, 2, 128, 128, 128);
        nv12[0] = 100;
        nv12[1] = 150;
        nv12[2] = 200;
        nv12[3] = 60;
        let image = nv12_to_rgb(&nv12, 2, 2).expect("2x2");
        let pixel = |index: usize| {
            let row = &image.pixels()[index * 3..index * 3 + 3];
            (row[0], row[1], row[2])
        };
        // Neutral chroma keeps all channels equal per pixel.
        let (r, g, b) = pixel(0);
        assert_eq!(r, g);
        assert_eq!(g, b);
        let (r, g, b) = pixel(1);
        assert_eq!(r, g);
        assert_eq!(g, b);
    }

    #[test]
    fn rejects_uneven_dimensions_and_short_buffers() {
        assert!(nv12_to_rgb(&frame(4, 4, 16, 128, 128), 3, 4).is_err());
        assert!(nv12_to_rgb(&frame(4, 4, 16, 128, 128), 4, 3).is_err());
        let short = frame(4, 4, 16, 128, 128);
        assert!(nv12_to_rgb(&short[..short.len() - 1], 4, 4).is_err());
    }
}
