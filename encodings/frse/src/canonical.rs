// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Canonicalization of [`FrseArray`](crate::FrseArray) into [`VarBinViewArray`].

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::Frse;
use crate::whole_dictionary::canonicalize_whole_dictionary;

/// Decode the logical slice of `array` into flat `(data, offsets)` buffers.
pub(crate) fn decode_frse_slice(array: ArrayView<'_, Frse>) -> VortexResult<(Vec<u8>, Vec<u32>)> {
    let data = array.data();
    let len = array.len();
    if len == 0 {
        return Ok((Vec::new(), vec![0]));
    }
    let block = data.block()?;
    let mut out_bytes = Vec::new();
    let mut offsets = Vec::new();
    if data.is_unsliced() {
        block.decode().all(&mut out_bytes, &mut offsets);
    } else {
        block
            .decode()
            .range(data.slice_u32_range()?, &mut out_bytes, &mut offsets)
            .map_err(|e| vortex_err!("FRSE range decode failed: {e}"))?;
    }
    Ok((out_bytes, offsets))
}

/// Decodes an [`Frse`] array into a canonical [`VarBinViewArray`].
pub(super) fn canonicalize_frse(
    array: ArrayView<'_, Frse>,
    _ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = array.array().validity()?;
    if array.is_empty() {
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(
                Buffer::empty(),
                Arc::from([]),
                array.dtype().clone(),
                validity,
            )
            .into_array()
        });
    }

    let block = array.data().block()?;
    if let Some(dict_len) = block.whole_dictionary_count()
        && dict_len > 0
        && let Some(wd) = block.as_whole_dictionary()
    {
        return canonicalize_whole_dictionary(array, wd, validity);
    }

    let (out_bytes, offsets) = decode_frse_slice(array)?;
    let (buffers, views) =
        build_views_from_offsets(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &offsets);
    Ok(unsafe {
        VarBinViewArray::new_unchecked(views, Arc::from(buffers), array.dtype().clone(), validity)
            .into_array()
    })
}
