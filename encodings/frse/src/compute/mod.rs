// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
#[cfg(not(target_endian = "little"))]
use vortex_buffer::ByteBuffer;

use crate::Frse;

pub(crate) mod between;
pub(crate) mod byte_length;
pub(crate) mod cast;
pub(crate) mod compare;
pub(crate) mod filter;
pub(crate) mod like;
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
