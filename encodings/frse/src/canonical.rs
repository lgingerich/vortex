// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Canonicalization of [`FrseArray`](crate::FrseArray) into [`VarBinViewArray`].

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::Frse;

/// Convert a `Vec<u128>` of little-endian German-string views into a [`Buffer<BinaryView>`]
/// without copying on little-endian targets.
#[inline]
pub(crate) fn u128_vec_to_views(views: Vec<u128>) -> Buffer<BinaryView> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `BinaryView` is `#[repr(C, align(16))]` with the same 16-byte size and
        // alignment as `u128`, and every `u128` bit pattern is a valid `BinaryView`
        // (`le_bytes: [u8; 16]`). On little-endian targets, `u128` memory layout matches
        // `BinaryView::le_bytes`.
        unsafe { Buffer::from(views).transmute() }
    }
    #[cfg(target_endian = "big")]
    {
        views.into_iter().map(BinaryView::from).collect()
    }
}

/// Decode the logical slice of `array` into flat `(data, offsets)` buffers.
pub(crate) fn decode_frse_slice(array: ArrayView<'_, Frse>) -> VortexResult<(Vec<u8>, Vec<u32>)> {
    let data = array.data();
    let len = array.len();
    if len == 0 {
        return Ok((Vec::new(), vec![0]));
    }
    let page = data.page();
    let mut out_bytes = Vec::new();
    let mut offsets = Vec::new();
    if data.is_unsliced() {
        page.decode().all(&mut out_bytes, &mut offsets);
    } else {
        page.decode()
            .range(data.slice_u32_range(), &mut out_bytes, &mut offsets)
            .map_err(|e| vortex_err!("FRSE range decode failed: {e}"))?;
    }
    Ok((out_bytes, offsets))
}

/// Build `u128` German-string dictionary views and track whether any entry is outlined (> 12B).
pub(crate) fn build_dict_views(
    dict_data: &[u8],
    count: usize,
    ranges: impl Iterator<Item = (u32, u32)>,
) -> (Vec<u128>, bool) {
    let mut dict_views = Vec::with_capacity(count);
    let mut has_outlined = false;
    for (start, end) in ranges {
        let entry = &dict_data[start as usize..end as usize];
        has_outlined |= entry.len() > BinaryView::MAX_INLINED_SIZE;
        dict_views.push(BinaryView::make_view(entry, 0, start).as_u128());
    }
    (dict_views, has_outlined)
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

    let data = array.data();
    let page = data.page();
    let range = data.slice_u32_range();

    if let Some(wd) = page.whole_dictionary() {
        let dict = if let (Some(flat_range), Some(dict_data)) =
            (wd.flat_bytes_range(), wd.dictionary_data())
        {
            (flat_range.len() <= MAX_BUFFER_LEN).then(|| {
                let dict_count = wd.dictionary_count();
                let mut start = wd.dictionary_offset(0).unwrap_or(0);
                let (dict_views, has_outlined) = build_dict_views(
                    dict_data,
                    dict_count as usize,
                    (0..dict_count).map(|id| {
                        let end = wd.dictionary_offset(id + 1).unwrap_or(start);
                        let span = (start, end);
                        start = end;
                        span
                    }),
                );
                let buffer = has_outlined.then(|| data.wire_bytes().slice(flat_range));
                (dict_views, buffer)
            })
        } else {
            let mut dict_data = Vec::new();
            let mut dict_offsets = Vec::new();
            wd.materialize_dict(&mut dict_data, &mut dict_offsets);
            (dict_data.len() <= MAX_BUFFER_LEN).then(|| {
                let (dict_views, has_outlined) = build_dict_views(
                    &dict_data,
                    wd.dictionary_count() as usize,
                    dict_offsets.windows(2).map(|w| (w[0], w[1])),
                );
                let buffer = has_outlined.then(|| ByteBuffer::from(dict_data));
                (dict_views, buffer)
            })
        };

        if let Some((dict_views, buffer)) = dict {
            let mut views = Vec::with_capacity(array.len());
            wd.gather_views_range(range, &dict_views, 0, &mut views)
                .map_err(|e| vortex_err!("FRSE whole-dict view gather failed: {e}"))?;

            let buffers: Arc<[ByteBuffer]> = match buffer {
                Some(buf) => Arc::from([buf]),
                None => Arc::from([]),
            };
            return Ok(unsafe {
                VarBinViewArray::new_unchecked(
                    u128_vec_to_views(views),
                    buffers,
                    array.dtype().clone(),
                    validity,
                )
                .into_array()
            });
        }
    }

    if (page.total_raw_bytes() as usize) <= MAX_BUFFER_LEN {
        let mut out_bytes = Vec::new();
        let mut views = Vec::new();
        let has_outlined = page
            .decode()
            .range_views(range, 0, &mut out_bytes, &mut views)
            .map_err(|e| vortex_err!("FRSE view decode failed: {e}"))?;
        let buffers: Arc<[ByteBuffer]> = if has_outlined {
            Arc::from([ByteBuffer::from(out_bytes)])
        } else {
            Arc::from([])
        };
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(
                u128_vec_to_views(views),
                buffers,
                array.dtype().clone(),
                validity,
            )
            .into_array()
        });
    }

    let (out_bytes, offsets) = decode_frse_slice(array)?;
    let (buffers, views) =
        build_views_from_offsets(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &offsets);
    Ok(unsafe {
        VarBinViewArray::new_unchecked(views, Arc::from(buffers), array.dtype().clone(), validity)
            .into_array()
    })
}
