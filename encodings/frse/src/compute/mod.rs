// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use frse::FrseError;
use frse::FrsePage;
use frse::PageFilter;
use vortex_array::ArrayView;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
#[cfg(not(target_endian = "little"))]
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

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

/// Run a compressed-domain [`PageFilter`] operation over `array`'s logical slice, converting
/// the resulting bitmap into a Vortex [`BitBuffer`].
pub(crate) fn run_page_filter(
    array: ArrayView<'_, Frse>,
    page: FrsePage<'_>,
    op_name: &str,
    run: impl FnOnce(&PageFilter<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
) -> VortexResult<BitBuffer> {
    let mut words = Vec::new();
    let filter = page.filter().with_row_range(array.data().slice_u32_range()?);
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
