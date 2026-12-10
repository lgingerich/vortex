// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Helpers for exposing FRSE `WholeDictionary` blocks as Vortex [`DictArray`]s and
//! zero-expansion [`VarBinViewArray`]s.

use std::ops::ControlFlow;
use std::ops::Range;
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
use vortex_array::dtype::NativePType;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::MaskValues;

use crate::Frse;
use crate::FrseData;

/// Stack chunk size for streaming `WholeDictionaryExport::unpack_ids_range` without heap
/// temporaries. Fits in L1 cache (4 KiB) and aligns with FRSE mini-block sizes.
const UNPACK_CHUNK_LEN: usize = 1024;

/// Memoized dictionary byte buffers and precomputed [`BinaryView`]s for a `WholeDictionary` block.
pub(crate) struct CachedDictViews {
    pub(crate) buffers: Arc<[ByteBuffer]>,
    pub(crate) views: Buffer<BinaryView>,
}

impl CachedDictViews {
    pub(crate) fn from_whole_dictionary(wd: WholeDictionaryExport<'_>) -> Self {
        let dict_bytes = ByteBuffer::copy_from(wd.dictionary_data());
        let (buffers, views) =
            build_views_from_offsets(0, MAX_BUFFER_LEN, dict_bytes, wd.dictionary_offsets());
        Self {
            buffers: Arc::from(buffers),
            views,
        }
    }
}

/// Build the non-nullable [`VarBinViewArray`] of unique dictionary entries from `data`'s
/// memoized dictionary views in `O(1)` after the first access.
pub(crate) fn build_dictionary_values(
    data: &FrseData,
    wd: WholeDictionaryExport<'_>,
    dtype: &DType,
) -> VortexResult<ArrayRef> {
    let cached = data.dict_views(wd)?;
    // SAFETY: `cached.views` were built by `build_views_from_offsets` over `cached.buffers`,
    // and every anchor in `WholeDictionaryExport` is a valid non-null entry of `dtype`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(
            cached.views.clone(),
            Arc::clone(&cached.buffers),
            dtype.as_nonnullable(),
            Validity::NonNullable,
        )
        .into_array()
    })
}

/// Unpack dictionary IDs for `array`'s logical slice directly into the narrowest unsigned integer
/// [`PrimitiveArray`] (`u8` when `dict_count <= 256`, `u16` when `dict_count <= 65536`, `u32`
/// otherwise) without intermediate `u32` staging buffers.
pub(crate) fn unpack_slice_codes(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let len = array.len();
    let dict_count = wd.dictionary_count();
    if dict_count <= u32::from(u8::MAX) + 1 {
        let mut ids = vec![0u8; len];
        if len > 0 {
            wd.unpack_ids_u8_range(array.data().slice_u32_range()?, &mut ids)
                .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_u8_range failed: {e}"))?;
        }
        Ok(PrimitiveArray::new(Buffer::from(ids), validity).into_array())
    } else if dict_count <= u32::from(u16::MAX) + 1 {
        let mut ids = vec![0u16; len];
        if len > 0 {
            wd.unpack_ids_u16_range(array.data().slice_u32_range()?, &mut ids)
                .map_err(|e| {
                    vortex_err!("FRSE WholeDictionary unpack_ids_u16_range failed: {e}")
                })?;
        }
        Ok(PrimitiveArray::new(Buffer::from(ids), validity).into_array())
    } else {
        let mut ids = vec![0u32; len];
        if len > 0 {
            wd.unpack_ids_range(array.data().slice_u32_range()?, &mut ids)
                .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;
        }
        Ok(PrimitiveArray::new(Buffer::from(ids), validity).into_array())
    }
}

fn filter_codes_typed<T: NativePType>(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
    values: &MaskValues,
    validity: Validity,
    mut unpack_range: impl FnMut(Range<u32>, &mut [T]) -> Result<(), frse::FrseError>,
    cast_id: impl Fn(u32) -> T,
) -> VortexResult<ArrayRef> {
    let true_count = values.true_count();
    let array_len = array.len();
    let slice_start = array.data().slice_u32_range()?.start;
    let mut codes = BufferMut::<T>::with_capacity(true_count);

    if true_count.saturating_mul(4) >= array_len {
        let slices = values.slices();
        let mut scratch = [T::default(); UNPACK_CHUNK_LEN];
        let mut chunk_rel_start = 0usize;
        let mut slice_idx = 0usize;

        while slice_idx < slices.len() && chunk_rel_start < array_len {
            let next_slice_start = slices[slice_idx].0;
            if next_slice_start >= chunk_rel_start + UNPACK_CHUNK_LEN {
                chunk_rel_start = next_slice_start - (next_slice_start % UNPACK_CHUNK_LEN);
            }
            let chunk_rel_end = (chunk_rel_start + UNPACK_CHUNK_LEN).min(array_len);
            let chunk_len = chunk_rel_end - chunk_rel_start;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + chunk_rel_end <= slice_stop <= u32::MAX"
            )]
            let abs_start = slice_start + chunk_rel_start as u32;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + chunk_rel_end <= slice_stop <= u32::MAX"
            )]
            let abs_end = slice_start + chunk_rel_end as u32;
            unpack_range(abs_start..abs_end, &mut scratch[..chunk_len])
                .map_err(|e| vortex_err!("FRSE WholeDictionary unpack_ids_range failed: {e}"))?;

            while slice_idx < slices.len() {
                let (s, e) = slices[slice_idx];
                if s >= chunk_rel_end {
                    break;
                }
                let lo = s.max(chunk_rel_start) - chunk_rel_start;
                let hi = e.min(chunk_rel_end) - chunk_rel_start;
                codes.extend_from_slice(&scratch[lo..hi]);
                if e <= chunk_rel_end {
                    slice_idx += 1;
                } else {
                    break;
                }
            }
            chunk_rel_start = chunk_rel_end;
        }
    } else {
        for &idx in values.indices() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "slice_start + idx < slice_stop <= u32::MAX"
            )]
            let row_id = slice_start + idx as u32;
            let id = wd
                .id_at(row_id)
                .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
            codes.push(cast_id(id));
        }
    }

    Ok(PrimitiveArray::new(codes.freeze(), validity).into_array())
}

/// Filter dictionary IDs for `array`'s logical slice by `values` directly into the narrowest
/// unsigned integer [`PrimitiveArray`] with a single output allocation.
pub(crate) fn filter_whole_dictionary_codes(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
    values: &MaskValues,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let dict_count = wd.dictionary_count();
    if dict_count <= u32::from(u8::MAX) + 1 {
        filter_codes_typed(
            array,
            wd,
            values,
            validity,
            |range, out| wd.unpack_ids_u8_range(range, out),
            |id| {
                debug_assert!(id < dict_count);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dict_count <= 256 guarantees id fits in u8"
                )]
                {
                    id as u8
                }
            },
        )
    } else if dict_count <= u32::from(u16::MAX) + 1 {
        filter_codes_typed(
            array,
            wd,
            values,
            validity,
            |range, out| wd.unpack_ids_u16_range(range, out),
            |id| {
                debug_assert!(id < dict_count);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "dict_count <= 65536 guarantees id fits in u16"
                )]
                {
                    id as u16
                }
            },
        )
    } else {
        filter_codes_typed(
            array,
            wd,
            values,
            validity,
            |range, out| wd.unpack_ids_range(range, out),
            |id| id,
        )
    }
}

fn take_codes_typed<T: NativePType>(
    wd: WholeDictionaryExport<'_>,
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    validity: Validity,
    cast_id: impl Fn(u32) -> T,
) -> VortexResult<ArrayRef> {
    let codes = match valid_positions {
        None => {
            let mut buf = BufferMut::<T>::with_capacity(row_ids.len());
            for &row_id in row_ids {
                let id = wd
                    .id_at(row_id)
                    .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
                buf.push(cast_id(id));
            }
            buf.freeze()
        }
        Some(positions) => {
            let mut buf = BufferMut::<T>::zeroed(out_len);
            let slice = buf.as_mut_slice();
            for (k, &pos) in positions.iter().enumerate() {
                let id = wd
                    .id_at(row_ids[k])
                    .map_err(|e| vortex_err!("FRSE WholeDictionary id_at failed: {e}"))?;
                slice[pos] = cast_id(id);
            }
            buf.freeze()
        }
    };
    Ok(PrimitiveArray::new(codes, validity).into_array())
}

/// Gather dictionary IDs for `row_ids` directly into the narrowest unsigned integer
/// [`PrimitiveArray`] with a single output allocation.
pub(crate) fn take_whole_dictionary_codes(
    wd: WholeDictionaryExport<'_>,
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let dict_count = wd.dictionary_count();
    if dict_count <= u32::from(u8::MAX) + 1 {
        take_codes_typed(wd, row_ids, valid_positions, out_len, validity, |id| {
            debug_assert!(id < dict_count);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "dict_count <= 256 guarantees id fits in u8"
            )]
            {
                id as u8
            }
        })
    } else if dict_count <= u32::from(u16::MAX) + 1 {
        take_codes_typed(wd, row_ids, valid_positions, out_len, validity, |id| {
            debug_assert!(id < dict_count);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "dict_count <= 65536 guarantees id fits in u16"
            )]
            {
                id as u16
            }
        })
    } else {
        take_codes_typed(wd, row_ids, valid_positions, out_len, validity, |id| id)
    }
}

/// Convert a `WholeDictionary` [`Frse`] array slice into a Vortex [`DictArray`].
pub(crate) fn whole_dictionary_to_dict_array(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
) -> VortexResult<DictArray> {
    let values = build_dictionary_values(array.data(), wd, array.dtype())?;
    let validity = array.array().validity()?;
    let codes = unpack_slice_codes(array, wd, validity)?;
    DictArray::try_new(codes, values)
}

/// Canonicalize a `WholeDictionary` [`Frse`] array slice into a zero-expansion [`VarBinViewArray`]
/// sharing the memoized dictionary byte buffer(s).
pub(crate) fn canonicalize_whole_dictionary(
    array: ArrayView<'_, Frse>,
    wd: WholeDictionaryExport<'_>,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    let cached = array.data().dict_views(wd)?;
    let anchor_views = cached.views.as_slice();
    let len = array.len();
    let mut views = BufferMut::<BinaryView>::with_capacity(len);
    if len > 0 {
        let ControlFlow::Continue(()) = wd
            .try_for_each_id_chunk(array.data().slice_u32_range()?, |ids| {
                views.extend(ids.iter().map(|&id| anchor_views[id as usize]));
                ControlFlow::<std::convert::Infallible>::Continue(())
            })
            .map_err(|e| vortex_err!("FRSE WholeDictionary try_for_each_id_chunk failed: {e}"))?;
    }
    // SAFETY: Every gathered view came from `build_views_from_offsets` over `cached.buffers`, and
    // `views.len() == array.len()` matches `validity`.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(
            views.freeze(),
            Arc::clone(&cached.buffers),
            array.dtype().clone(),
            validity,
        )
        .into_array()
    })
}
