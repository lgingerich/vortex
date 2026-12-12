// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Compression entry points for the FRSE encoding.

use frse::CodecConfig;
use frse::EncodeInput;
use frse::FrseEncoder;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::buffer::BufferHandle;
use vortex_array::scalar::Scalar;
use vortex_buffer::ByteBuffer;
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

    let (raw_views, remainder) = array.views_handle().as_host().as_slice().as_chunks::<16>();
    debug_assert!(
        remainder.is_empty(),
        "VarBinView views buffer byte length must be a multiple of 16"
    );
    let buffer_slices: Vec<&[u8]> = array
        .data_buffers()
        .as_ref()
        .iter()
        .map(|b| b.as_host().as_slice())
        .collect();

    let input = match mask.bit_buffer() {
        AllOr::All | AllOr::None => EncodeInput::views(raw_views, &buffer_slices),
        AllOr::Some(bits) => EncodeInput::views(raw_views, &buffer_slices)
            .with_validity_at(bits.inner().as_slice(), bits.offset() as u64),
    };

    // Vortex persists nullability in `FrseSlots::validity_child`; omit the duplicate `[0] VALIDITY`
    // section from `wire_bytes` while still passing `input`'s validity so null views are never read.
    let mut encoder = FrseEncoder::with_config(config.with_store_validity(false));
    let buf = encoder
        .encode(input)
        .map_err(|e| vortex_err!("FRSE encoding failed: {e}"))?;
    let wire_bytes = BufferHandle::new_host(ByteBuffer::from(buf.into_inner()));
    let data = FrseData::from_buf(wire_bytes)?;
    let encoded = Frse::try_new(array.dtype().clone(), data, validity)?;
    Ok(encoded.into_array())
}
