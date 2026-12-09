// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
#[cfg(not(target_endian = "little"))]
use vortex_buffer::ByteBuffer;
use vortex_mask::Mask;

use crate::Frse;

pub(crate) mod between;
pub(crate) mod byte_length;
pub(crate) mod cast;
pub(crate) mod compare;
pub(crate) mod filter;
pub(crate) mod is_constant;
pub(crate) mod like;
pub(crate) mod list_contains;
pub(crate) mod mask;
pub(crate) mod min_max;
pub(crate) mod slice;
pub(crate) mod take;
pub(crate) mod uncompressed_size_in_bytes;

/// Extract raw bytes from a non-null `Utf8` or `Binary` constant scalar.
pub(crate) fn scalar_bytes(constant: &Scalar) -> Option<Vec<u8>> {
    match constant.dtype() {
        DType::Utf8(_) => constant
            .as_utf8()
            .value()
            .map(|value| value.as_bytes().to_vec()),
        DType::Binary(_) => constant
            .as_binary()
            .value()
            .map(|value| value.as_slice().to_vec()),
        _ => None,
    }
}

/// Convert an FRSE 64-bit LSB-first block bitmap into a Vortex [`BitBuffer`]
/// covering `array`'s logical slice (`slice_start..slice_stop`).
pub(crate) fn bitmap_to_bit_buffer(array: ArrayView<'_, Frse>, words: Vec<u64>) -> BitBuffer {
    let data = array.data();
    let unsliced_len = data.unsliced_n_rows();
    if array.is_empty() {
        return BitBuffer::empty();
    }
    #[cfg(target_endian = "little")]
    let bytes = Buffer::from(words).into_byte_buffer();
    #[cfg(not(target_endian = "little"))]
    let bytes = {
        let mut out = Vec::with_capacity(size_of_val(words.as_slice()));
        for word in words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        ByteBuffer::from(out)
    };
    let full = BitBuffer::new(bytes, unsliced_len);
    if data.is_unsliced() {
        full
    } else {
        full.slice(data.slice_range())
    }
}

/// Block-level active-row selection mask aligned to the underlying unsliced FRSE block.
pub(crate) enum BlockSelectionMask {
    /// No rows are selected; filter output is all-false without touching the block.
    AllFalse,
    /// All rows are selected (or no matching selection mask is active).
    AllTrue,
    /// Packed 64-bit LSB-first words covering `0..unsliced_n_rows`.
    Words(Vec<u64>),
}

impl BlockSelectionMask {
    pub(crate) fn as_words(&self) -> Option<&[u64]> {
        match self {
            Self::Words(words) => Some(words.as_slice()),
            Self::AllTrue | Self::AllFalse => None,
        }
    }
}

/// Convert [`ExecutionCtx::selection_mask`] into a [`BlockSelectionMask`] adjusted for
/// `array`'s logical slice (`slice_start..slice_stop`).
pub(crate) fn selection_mask_for_block(
    array: ArrayView<'_, Frse>,
    ctx: &ExecutionCtx,
) -> BlockSelectionMask {
    let Some(mask) = ctx.selection_mask() else {
        return BlockSelectionMask::AllTrue;
    };
    if mask.len() != array.len() {
        return BlockSelectionMask::AllTrue;
    }
    match mask {
        Mask::AllTrue(_) => BlockSelectionMask::AllTrue,
        Mask::AllFalse(_) => BlockSelectionMask::AllFalse,
        Mask::Values(values) => {
            let data = array.data();
            let unsliced_len = data.unsliced_n_rows();
            let word_count = unsliced_len.div_ceil(64);
            if data.is_unsliced() {
                let words: Vec<u64> = values
                    .bit_buffer()
                    .chunks()
                    .iter_padded()
                    .take(word_count)
                    .collect();
                BlockSelectionMask::Words(words)
            } else {
                let slice_start = data.slice_start();
                let base_word = slice_start / 64;
                let bit_shift = slice_start % 64;
                let mask_word_count = array.len().div_ceil(64);
                let tail_bits = array.len() % 64;
                let last_mask = if tail_bits == 0 {
                    u64::MAX
                } else {
                    (1u64 << tail_bits) - 1
                };
                let mut words = vec![0u64; word_count];
                for (i, raw_word) in values
                    .bit_buffer()
                    .chunks()
                    .iter_padded()
                    .take(mask_word_count)
                    .enumerate()
                {
                    let w = if i + 1 == mask_word_count {
                        raw_word & last_mask
                    } else {
                        raw_word
                    };
                    if w == 0 {
                        continue;
                    }
                    if bit_shift == 0 {
                        words[base_word + i] = w;
                    } else {
                        words[base_word + i] |= w << bit_shift;
                        if base_word + i + 1 < word_count {
                            words[base_word + i + 1] |= w >> (64 - bit_shift);
                        }
                    }
                }
                BlockSelectionMask::Words(words)
            }
        }
    }
}
