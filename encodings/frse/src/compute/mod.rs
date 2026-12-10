// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use frse::BlockFilter;
use frse::FrseBlock;
use frse::FrseError;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
#[cfg(not(target_endian = "little"))]
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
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

/// Run a compressed-domain [`BlockFilter`] operation over `array`'s logical slice with optional
/// upstream selection-mask pushdown, converting the resulting bitmap into a Vortex [`BitBuffer`].
pub(crate) fn run_block_filter(
    array: ArrayView<'_, Frse>,
    block: &FrseBlock,
    sel_words: Option<&[u64]>,
    op_name: &str,
    run: impl FnOnce(&BlockFilter<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
) -> VortexResult<BitBuffer> {
    let mut words = Vec::new();
    let mut filter = block.filter().with_row_range(array.data().slice_u32_range()?);
    if let Some(sel) = sel_words {
        filter = filter.with_selection_mask(sel);
    }
    run(&filter, &mut words).map_err(|e| vortex_err!("FRSE {op_name} filter failed: {e}"))?;
    Ok(bitmap_to_bit_buffer(array, words))
}

/// Convert a slice-relative FRSE 64-bit LSB-first bitmap into a Vortex [`BitBuffer`]
/// covering `0..array.len()`.
pub(crate) fn bitmap_to_bit_buffer(array: ArrayView<'_, Frse>, words: Vec<u64>) -> BitBuffer {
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
    BitBuffer::new(bytes, array.len())
}

/// Slice-relative active-row selection mask covering `0..array.len()`.
pub(crate) enum BlockSelectionMask {
    /// No rows are selected; filter output is all-false without touching the block.
    AllFalse,
    /// All rows are selected (or no matching selection mask is active).
    AllTrue,
    /// Packed 64-bit LSB-first words covering `0..array.len()`.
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

/// Convert [`ExecutionCtx::selection_mask`] into a slice-relative [`BlockSelectionMask`].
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
            let word_count = array.len().div_ceil(64);
            let words: Vec<u64> = values
                .bit_buffer()
                .chunks()
                .iter_padded()
                .take(word_count)
                .collect();
            BlockSelectionMask::Words(words)
        }
    }
}
