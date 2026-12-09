// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Helpers for exposing FRSE `WholeDictionary` blocks as Vortex [`DictArray`]s and
//! zero-expansion [`VarBinViewArray`]s.

use std::sync::Arc;

use frse::WholeDictionaryExport;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::build_views::BinaryView;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_array::dtype::DType;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::Frse;

/// Unpack the dictionary IDs for `array`'s logical slice (`slice_start..slice_stop`).
pub(crate) fn unpack_slice_ids(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
) -> VortexResult<Vec<u32>> {
    let data = array.data();
    let len = array.len();
    let mut ids = vec![0u32; len];
    if len == 0 {
        return Ok(ids);
    }
    if data.is_unsliced() {
        wd.unpack_ids(&mut ids)
            .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids failed: {e}"))?;
    } else {
        let start = u32::try_from(data.slice_start())
            .map_err(|_| vortex_err!("FRSE slice_start overflows u32"))?;
        let stop = u32::try_from(data.slice_stop())
            .map_err(|_| vortex_err!("FRSE slice_stop overflows u32"))?;
        wd.unpack_ids_range(start..stop, &mut ids)
            .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;
    }
    Ok(ids)
}

/// Build the non-nullable [`VarBinViewArray`] of unique dictionary entries from `wd` in `O(D)`.
pub(crate) fn build_dictionary_values(
    wd: WholeDictionaryExport<'_>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    vortex_ensure!(
        wd.dictionary_count() > 0,
        "WholeDictionaryExport must have at least one entry"
    );
    let dict_bytes = ByteBuffer::copy_from(wd.dictionary_data());
    let (buffers, views) =
        build_views_from_offsets(0, MAX_BUFFER_LEN, dict_bytes, wd.dictionary_offsets());
    // SAFETY: `build_views_from_offsets` builds valid `BinaryView`s pointing into `buffers`,
    // and every anchor in `WholeDictionaryExport` is a valid non-null entry of `dtype`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(
            views,
            Arc::from(buffers),
            dtype.as_nonnullable(),
            Validity::NonNullable,
        )
        .into_array()
    })
}

/// Pack `u32` dictionary IDs into the narrowest unsigned integer [`PrimitiveArray`]
/// (`u8` when `dict_count <= 256`, `u16` when `dict_count <= 65536`, `u32` otherwise).
pub(crate) fn ids_to_codes_array(ids: Vec<u32>, dict_count: u32, validity: Validity) -> ArrayRef {
    if dict_count <= u32::from(u8::MAX) + 1 {
        let codes: Buffer<u8> = ids
            .into_iter()
            .map(|id| {
                debug_assert!(id < dict_count);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dict_count <= 256 guarantees id fits in u8"
                )]
                {
                    id as u8
                }
            })
            .collect();
        PrimitiveArray::new(codes, validity).into_array()
    } else if dict_count <= u32::from(u16::MAX) + 1 {
        let codes: Buffer<u16> = ids
            .into_iter()
            .map(|id| {
                debug_assert!(id < dict_count);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dict_count <= 65536 guarantees id fits in u16"
                )]
                {
                    id as u16
                }
            })
            .collect();
        PrimitiveArray::new(codes, validity).into_array()
    } else {
        PrimitiveArray::new(Buffer::from(ids), validity).into_array()
    }
}

/// Convert a `WholeDictionary` [`Frse`] array slice into a Vortex [`DictArray`].
pub(crate) fn whole_dictionary_to_dict_array(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
) -> VortexResult<DictArray> {
    let values = build_dictionary_values(wd, array.dtype())?;
    let ids = unpack_slice_ids(array, wd)?;
    let validity = array.array().validity()?;
    let codes = ids_to_codes_array(ids, wd.dictionary_count(), validity);
    DictArray::try_new(codes, values)
}

/// Canonicalize a `WholeDictionary` [`Frse`] array slice into a zero-expansion [`VarBinViewArray`]
/// sharing the dictionary's byte buffer(s).
pub(crate) fn canonicalize_whole_dictionary(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let dict_bytes = ByteBuffer::copy_from(wd.dictionary_data());
    let (buffers, anchor_views) =
        build_views_from_offsets(0, MAX_BUFFER_LEN, dict_bytes, wd.dictionary_offsets());
    let ids = unpack_slice_ids(array, wd)?;
    let anchor_views_slice = anchor_views.as_slice();
    let views: Buffer<BinaryView> = ids
        .into_iter()
        .map(|id| anchor_views_slice[id as usize])
        .collect();
    // SAFETY: Every gathered view came from `build_views_from_offsets` over `buffers`, and
    // `views.len() == array.len()` matches `validity`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(views, Arc::from(buffers), array.dtype().clone(), validity)
            .into_array()
    })
}
