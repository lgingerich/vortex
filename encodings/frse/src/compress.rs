// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression entry points for the FRSE encoding.

use frse::CodecConfig;
use frse::EncodeInput;
use frse::EncodeOptions;
use frse::FrseCodec;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::scalar::Scalar;
use vortex_buffer::Alignment;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::AllOr;

use crate::Frse;
use crate::FrseData;

/// Compress any [`ArrayRef`] whose canonical form is a `Utf8` or `Binary` array using FRSE.
///
/// All-null inputs are returned as a [`ConstantArray`].
pub fn frse_compress(
    array: &ArrayRef,
    config: CodecConfig,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let array = array.clone().execute::<VarBinViewArray>(ctx)?;
    let len = array.len();
    let validity = array.validity()?;
    let mask = validity.execute_mask(len, ctx)?;
    if len > 0 && matches!(mask.bit_buffer(), AllOr::None) {
        return Ok(ConstantArray::new(Scalar::null(array.dtype().clone()), len).into_array());
    }

    let views = array.views();
    let buffers: Vec<_> = array
        .data_buffers()
        .as_ref()
        .iter()
        .map(|b| b.as_host())
        .collect();

    let mut slices: Vec<&[u8]> = Vec::with_capacity(len);
    match mask.bit_buffer() {
        AllOr::All => {
            for view in views.iter() {
                let bytes = if view.is_inlined() {
                    view.as_inlined().value()
                } else {
                    let view_ref = view.as_view();
                    &buffers[view_ref.buffer_index as usize][view_ref.as_range()]
                };
                slices.push(bytes);
            }
        }
        AllOr::None => {
            // Only reachable when len == 0.
        }
        AllOr::Some(bits) => {
            for (idx, view) in views.iter().enumerate() {
                if !bits.value(idx) {
                    slices.push(&[]);
                } else if view.is_inlined() {
                    slices.push(view.as_inlined().value());
                } else {
                    let view_ref = view.as_view();
                    slices.push(&buffers[view_ref.buffer_index as usize][view_ref.as_range()]);
                }
            }
        }
    }

    let input = match mask.bit_buffer() {
        AllOr::All | AllOr::None => EncodeInput::slices(&slices),
        AllOr::Some(bits) => {
            EncodeInput::slices(&slices).with_validity_at(bits.inner().as_slice(), bits.offset() as u64)
        }
    };

    let codec = FrseCodec::with_config(config);
    let block = codec
        .encode_with(input, EncodeOptions::new())
        .map_err(|e| vortex_err!("FRSE encoding failed: {e}"))?;
    let wire_bytes = wire_bytes_to_buffer(&block.to_bytes());
    let data = FrseData::from_block(wire_bytes, block);
    let encoded = Frse::try_new(array.dtype().clone(), data, validity)?;
    Ok(encoded.into_array())
}

fn wire_bytes_to_buffer(wire: &[u8]) -> BufferHandle {
    let mut aligned = ByteBufferMut::with_capacity_aligned(wire.len(), Alignment::new(8));
    aligned.extend_from_slice(wire);
    BufferHandle::new_host(aligned.freeze())
}
