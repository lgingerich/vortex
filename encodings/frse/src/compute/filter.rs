// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use frse::WholeDictView;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_buffer::BufferMut;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;
use vortex_mask::MaskValues;

use crate::Frse;
use crate::FrseArrayExt;
use crate::canonical::build_dict_views;
use crate::canonical::u128_vec_to_views;

impl FilterKernel for Frse {
    fn filter(
        array: ArrayView<'_, Self>,
        mask: &Mask,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        match mask {
            Mask::AllTrue(_) => Ok(Some(array.array().clone())),
            Mask::AllFalse(_) => {
                let sliced_data = array.data().with_slice(0..0)?;
                let sliced_validity = array.array_validity().slice(0..0)?;
                Ok(Some(
                    Frse::try_new(array.dtype().clone(), sliced_data, sliced_validity)?
                        .into_array(),
                ))
            }
            Mask::Values(values) => {
                let true_count = values.true_count();
                // For dense masks (>= 50% selectivity), fall back to Vortex's default
                // `Filter::execute` path: `canonicalize_frse` uses full SIMD batch decoding
                // (4-way ILP symbol decode, SIMD radix, single-memcpy raw, or 64-row miniblock
                // whole-dict view gather) and `filter_varbinview` compacts the 16-byte views
                // in-place without copying string payloads.
                if true_count.saturating_mul(2) >= array.len() {
                    return Ok(None);
                }

                let page = array.data().page();
                if let Some(wd) = page.whole_dictionary()
                    && let Some(filtered) = filter_whole_dictionary(array, wd, values, mask)?
                {
                    return Ok(Some(filtered));
                }

                let slice_start = array.data().slice_start();
                let mut row_ids = Vec::with_capacity(true_count);
                for_each_selected_index(values, |idx| {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "idx < array.len() <= u32::MAX and slice_start + idx < slice_stop <= u32::MAX"
                    )]
                    row_ids.push(slice_start + idx as u32);
                    Ok(())
                })?;

                let validity = array.array_validity().filter(mask)?;
                if (page.total_raw_bytes() as usize) <= MAX_BUFFER_LEN {
                    let mut out_bytes = Vec::new();
                    let mut views = Vec::new();
                    let has_outlined = page
                        .decode()
                        .indices_views(&row_ids, 0, &mut out_bytes, &mut views)
                        .map_err(|e| vortex_err!("FRSE filter view decode failed: {e}"))?;
                    let buffers: Arc<[ByteBuffer]> = if has_outlined {
                        Arc::from([ByteBuffer::from(out_bytes)])
                    } else {
                        Arc::from([])
                    };
                    return Ok(Some(
                        unsafe {
                            VarBinViewArray::new_unchecked(
                                u128_vec_to_views(views),
                                buffers,
                                array.dtype().clone(),
                                validity,
                            )
                        }
                        .into_array(),
                    ));
                }

                let mut out_bytes = Vec::new();
                let mut offsets = Vec::new();
                page.decode()
                    .indices(&row_ids, &mut out_bytes, &mut offsets)
                    .map_err(|e| vortex_err!("FRSE filter decode failed: {e}"))?;

                let (buffers, views) = build_views_from_offsets(
                    0,
                    MAX_BUFFER_LEN,
                    ByteBuffer::from(out_bytes),
                    &offsets,
                );
                Ok(Some(
                    unsafe {
                        VarBinViewArray::new_unchecked(
                            views,
                            Arc::from(buffers),
                            array.dtype().clone(),
                            validity,
                        )
                    }
                    .into_array(),
                ))
            }
        }
    }
}

/// Zero-copy / single-materialization sparse filter for `WholeDictionary` pages.
///
/// Returns `Ok(None)` when the dictionary is compact and the mask is so sparse that decoding only
/// the surviving entries via `page.decode().indices(...)` is cheaper than materializing the whole
/// dictionary.
fn filter_whole_dictionary(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    values: &MaskValues,
    mask: &Mask,
) -> VortexResult<Option<ArrayRef>> {
    let true_count = values.true_count();
    let dict_count = wd.dictionary_count() as usize;
    let slice_start = array.data().slice_start();

    if let (Some(flat_range), Some(dict_data)) = (wd.flat_bytes_range(), wd.dictionary_data()) {
        if flat_range.len() > MAX_BUFFER_LEN {
            return Ok(None);
        }

        if true_count < dict_count {
            let mut views = BufferMut::<BinaryView>::with_capacity(true_count);
            let mut has_outlined = false;
            for_each_selected_index(values, |idx| {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < array.len() <= u32::MAX and slice_start + idx < slice_stop <= u32::MAX"
                )]
                let dict_id = wd
                    .id_at(slice_start + idx as u32)
                    .map_err(|e| vortex_err!("FRSE whole-dict id_at failed: {e}"))?;
                let start = wd.dictionary_offset(dict_id).unwrap_or(0);
                let end = wd.dictionary_offset(dict_id + 1).unwrap_or(start);
                let entry = &dict_data[start as usize..end as usize];
                has_outlined |= entry.len() > BinaryView::MAX_INLINED_SIZE;
                views.push(BinaryView::make_view(entry, 0, start));
                Ok(())
            })?;

            let buffers: Arc<[ByteBuffer]> = if has_outlined {
                Arc::from([array.data().wire_bytes().slice(flat_range)])
            } else {
                Arc::from([])
            };
            let validity = array.array_validity().filter(mask)?;
            return Ok(Some(
                unsafe {
                    VarBinViewArray::new_unchecked(
                        views.freeze(),
                        buffers,
                        array.dtype().clone(),
                        validity,
                    )
                }
                .into_array(),
            ));
        }

        let mut start = wd.dictionary_offset(0).unwrap_or(0);
        let (dict_views, has_outlined) = build_dict_views(
            dict_data,
            dict_count,
            (0..wd.dictionary_count()).map(|id| {
                let end = wd.dictionary_offset(id + 1).unwrap_or(start);
                let span = (start, end);
                start = end;
                span
            }),
        );
        let views = gather_selected_dict_views(wd, slice_start, values, &dict_views)?;
        let buffers: Arc<[ByteBuffer]> = if has_outlined {
            Arc::from([array.data().wire_bytes().slice(flat_range)])
        } else {
            Arc::from([])
        };
        let validity = array.array_validity().filter(mask)?;
        return Ok(Some(
            unsafe {
                VarBinViewArray::new_unchecked(
                    u128_vec_to_views(views),
                    buffers,
                    array.dtype().clone(),
                    validity,
                )
            }
            .into_array(),
        ));
    }

    // Compact dictionary (`FrontCoded16` / `SymbolFlat` / `FrontCodedSymbol16`):
    // materialize the dictionary once and gather views when enough rows survive to amortize it.
    let materialize_threshold = (dict_count / 2).max(32);
    if true_count < materialize_threshold {
        return Ok(None);
    }

    let mut dict_data = Vec::new();
    let mut dict_offsets = Vec::new();
    wd.materialize_dict(&mut dict_data, &mut dict_offsets);
    if dict_data.len() > MAX_BUFFER_LEN {
        return Ok(None);
    }

    let (dict_views, has_outlined) = build_dict_views(
        &dict_data,
        dict_count,
        dict_offsets.windows(2).map(|w| (w[0], w[1])),
    );
    let views = gather_selected_dict_views(wd, slice_start, values, &dict_views)?;
    let buffers: Arc<[ByteBuffer]> = if has_outlined {
        Arc::from([ByteBuffer::from(dict_data)])
    } else {
        Arc::from([])
    };
    let validity = array.array_validity().filter(mask)?;
    Ok(Some(
        unsafe {
            VarBinViewArray::new_unchecked(
                u128_vec_to_views(views),
                buffers,
                array.dtype().clone(),
                validity,
            )
        }
        .into_array(),
    ))
}

fn gather_selected_dict_views(
    wd: WholeDictView<'_>,
    slice_start: u32,
    values: &MaskValues,
    dict_views: &[u128],
) -> VortexResult<Vec<u128>> {
    let mut views = Vec::with_capacity(values.true_count());
    for_each_selected_index(values, |idx| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "idx < array.len() <= u32::MAX and slice_start + idx < slice_stop <= u32::MAX"
        )]
        let dict_id = wd
            .id_at(slice_start + idx as u32)
            .map_err(|e| vortex_err!("FRSE whole-dict id_at failed: {e}"))?;
        views.push(dict_views[dict_id as usize]);
        Ok(())
    })?;
    Ok(views)
}

#[inline]
fn for_each_selected_index(
    values: &MaskValues,
    mut f: impl FnMut(usize) -> VortexResult<()>,
) -> VortexResult<()> {
    if let Some(indices) = values.cached_indices() {
        for &idx in indices {
            f(idx)?;
        }
    } else if let Some(slices) = values.cached_slices() {
        for &(start, end) in slices {
            for idx in start..end {
                f(idx)?;
            }
        }
    } else {
        for idx in values.bit_buffer().set_indices() {
            f(idx)?;
        }
    }
    Ok(())
}
