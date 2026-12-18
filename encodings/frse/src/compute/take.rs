// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use frse::WholeDictView;
use num_traits::ToPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::dict::take_referenced;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_array::match_each_integer_ptype;
use vortex_array::validity::Validity;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Frse;
use crate::FrseArrayExt;
use crate::canonical::build_dict_views;
use crate::canonical::u128_vec_to_views;

/// Below this many rows, dense takes decode the whole block rather than building a row bitmap.
const MIN_GATHER_LEN: usize = 1024;

/// Gather rows directly when there are fewer indices than one fourth of the array length.
const SPARSE_TAKE_DENOMINATOR: usize = 4;

impl TakeExecute for Frse {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if indices.len().saturating_mul(SPARSE_TAKE_DENOMINATOR) >= array.len() {
            if array.len() < MIN_GATHER_LEN {
                return Ok(None);
            }
            return take_referenced(
                array.array(),
                indices,
                Some(compressed_payload_bytes(array)),
                ctx,
                |referenced, ctx| take_direct(array, referenced, ctx),
            );
        }
        take_direct(array, indices, ctx).map(Some)
    }
}

/// Estimates the compressed payload size in bytes for the logical slice of `array`.
fn compressed_payload_bytes(array: ArrayView<'_, Frse>) -> u64 {
    let data = array.data();
    let payload = (data.wire_bytes().len() as u64).saturating_sub(data.fixed_overhead_bytes());
    if data.is_unsliced() {
        payload
    } else {
        let total_rows = u128::from(data.unsliced_n_rows().max(1));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "array.len() <= unsliced_n_rows, so scaled payload <= payload <= u64::MAX"
        )]
        let scaled = (u128::from(payload) * array.len() as u128 / total_rows) as u64;
        scaled
    }
}

/// Decodes the requested row indices directly from the FRSE page into a [`VarBinViewArray`].
fn take_direct(
    array: ArrayView<'_, Frse>,
    indices: &ArrayRef,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let dtype = array
        .dtype()
        .clone()
        .union_nullability(indices.dtype().nullability());
    let validity = array.array_validity().take(indices)?;

    if indices.is_empty() {
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(Buffer::empty(), Arc::from([]), dtype, validity)
        }
        .into_array());
    }

    let indices_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
    let indices_mask = indices_prim
        .validity()?
        .execute_mask(indices_prim.len(), ctx)?;

    if matches!(indices_mask, Mask::AllFalse(_)) {
        let lengths = vec![0u32; indices_prim.len()];
        let (buffers, views) = build_views(0, MAX_BUFFER_LEN, ByteBuffer::empty(), &lengths);
        return Ok(unsafe {
            VarBinViewArray::new_unchecked(views, Arc::from(buffers), dtype, validity)
        }
        .into_array());
    }

    let slice_start = array.data().slice_start();
    let array_len = array.len();
    let (row_ids, valid_positions) = match_each_integer_ptype!(indices_prim.ptype(), |P| {
        collect_row_ids(
            indices_prim.as_slice::<P>(),
            &indices_mask,
            slice_start,
            array_len,
        )?
    });

    let page = array.data().page();
    if let Some(wd) = page.whole_dictionary()
        && let Some(taken) = take_whole_dictionary(
            array,
            wd,
            &row_ids,
            valid_positions.as_deref(),
            indices_prim.len(),
            &dtype,
            &validity,
        )?
    {
        return Ok(taken);
    }

    let mut out_bytes = Vec::new();
    let mut dense_views = Vec::new();
    match page
        .decode()
        .indices_views(&row_ids, 0, &mut out_bytes, &mut dense_views)
    {
        Ok(has_outlined) if out_bytes.len() <= MAX_BUFFER_LEN => {
            let views = match valid_positions {
                None => dense_views,
                Some(positions) => {
                    let mut scattered = vec![0u128; indices_prim.len()];
                    for (k, &pos) in positions.iter().enumerate() {
                        scattered[pos] = dense_views[k];
                    }
                    scattered
                }
            };
            let buffers: Arc<[ByteBuffer]> = if has_outlined {
                Arc::from([ByteBuffer::from(out_bytes)])
            } else {
                Arc::from([])
            };
            return Ok(unsafe {
                VarBinViewArray::new_unchecked(u128_vec_to_views(views), buffers, dtype, validity)
            }
            .into_array());
        }
        Ok(_) | Err(frse::FrseError::OffsetOverflow { .. }) => {}
        Err(e) => return Err(vortex_err!("FRSE take decode failed: {e}")),
    }

    out_bytes.clear();
    let mut offsets = Vec::new();
    page.decode()
        .indices(&row_ids, &mut out_bytes, &mut offsets)
        .map_err(|e| vortex_err!("FRSE take decode failed: {e}"))?;

    let (buffers, views) = match valid_positions {
        None => build_views_from_offsets(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &offsets),
        Some(positions) => {
            let mut lengths = vec![0u32; indices_prim.len()];
            for (k, &pos) in positions.iter().enumerate() {
                lengths[pos] = offsets[k + 1] - offsets[k];
            }
            build_views(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &lengths)
        }
    };
    Ok(
        unsafe { VarBinViewArray::new_unchecked(views, Arc::from(buffers), dtype, validity) }
            .into_array(),
    )
}

/// Zero-copy / single-materialization take for `WholeDictionary` pages.
///
/// Mirrors `filter_whole_dictionary`: shares the wire flat-dictionary buffer (or materializes a
/// compact dictionary once when enough rows are taken) and gathers 16-byte views without copying
/// string payloads.
fn take_whole_dictionary(
    array: ArrayView<'_, Frse>,
    wd: WholeDictView<'_>,
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    dtype: &vortex_array::dtype::DType,
    validity: &Validity,
) -> VortexResult<Option<ArrayRef>> {
    let dict_count = wd.dictionary_count() as usize;

    if let (Some(flat_range), Some(dict_data)) = (wd.flat_bytes_range(), wd.dictionary_data()) {
        if flat_range.len() > MAX_BUFFER_LEN {
            return Ok(None);
        }

        if row_ids.len() < dict_count {
            let mut has_outlined = false;
            let views = gather_take_views(row_ids, valid_positions, out_len, |row_id| {
                let dict_id = wd
                    .id_at(row_id)
                    .map_err(|e| vortex_err!("FRSE whole-dict id_at failed: {e}"))?;
                let start = wd.dictionary_offset(dict_id).unwrap_or(0);
                let end = wd.dictionary_offset(dict_id + 1).unwrap_or(start);
                let entry = &dict_data[start as usize..end as usize];
                has_outlined |= entry.len() > BinaryView::MAX_INLINED_SIZE;
                Ok(BinaryView::make_view(entry, 0, start).as_u128())
            })?;
            let buffers: Arc<[ByteBuffer]> = if has_outlined {
                Arc::from([array.data().wire_bytes().slice(flat_range)])
            } else {
                Arc::from([])
            };
            return Ok(Some(
                unsafe {
                    VarBinViewArray::new_unchecked(
                        u128_vec_to_views(views),
                        buffers,
                        dtype.clone(),
                        validity.clone(),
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
        let views = gather_take_views(row_ids, valid_positions, out_len, |row_id| {
            let dict_id = wd
                .id_at(row_id)
                .map_err(|e| vortex_err!("FRSE whole-dict id_at failed: {e}"))?;
            Ok(dict_views[dict_id as usize])
        })?;
        let buffers: Arc<[ByteBuffer]> = if has_outlined {
            Arc::from([array.data().wire_bytes().slice(flat_range)])
        } else {
            Arc::from([])
        };
        return Ok(Some(
            unsafe {
                VarBinViewArray::new_unchecked(
                    u128_vec_to_views(views),
                    buffers,
                    dtype.clone(),
                    validity.clone(),
                )
            }
            .into_array(),
        ));
    }

    let materialize_threshold = (dict_count / 2).max(32);
    if row_ids.len() < materialize_threshold {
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
    let views = gather_take_views(row_ids, valid_positions, out_len, |row_id| {
        let dict_id = wd
            .id_at(row_id)
            .map_err(|e| vortex_err!("FRSE whole-dict id_at failed: {e}"))?;
        Ok(dict_views[dict_id as usize])
    })?;
    let buffers: Arc<[ByteBuffer]> = if has_outlined {
        Arc::from([ByteBuffer::from(dict_data)])
    } else {
        Arc::from([])
    };
    Ok(Some(
        unsafe {
            VarBinViewArray::new_unchecked(
                u128_vec_to_views(views),
                buffers,
                dtype.clone(),
                validity.clone(),
            )
        }
        .into_array(),
    ))
}

fn gather_take_views(
    row_ids: &[u32],
    valid_positions: Option<&[usize]>,
    out_len: usize,
    mut view_for_row: impl FnMut(u32) -> VortexResult<u128>,
) -> VortexResult<Vec<u128>> {
    match valid_positions {
        None => {
            let mut views = Vec::with_capacity(row_ids.len());
            for &row_id in row_ids {
                views.push(view_for_row(row_id)?);
            }
            Ok(views)
        }
        Some(positions) => {
            let mut views = vec![0u128; out_len];
            for (&row_id, &pos) in row_ids.iter().zip(positions.iter()) {
                views[pos] = view_for_row(row_id)?;
            }
            Ok(views)
        }
    }
}

fn collect_row_ids<P: ToPrimitive + Copy>(
    indices: &[P],
    mask: &Mask,
    slice_start: u32,
    array_len: usize,
) -> VortexResult<(Vec<u32>, Option<Vec<usize>>)> {
    match mask {
        Mask::AllTrue(_) => {
            let mut row_ids = Vec::with_capacity(indices.len());
            for &idx in indices {
                let idx = idx
                    .to_usize()
                    .ok_or_else(|| vortex_err!("FRSE take index negative or overflows usize"))?;
                if idx >= array_len {
                    return Err(vortex_err!(
                        "FRSE take index {idx} out of bounds for len {array_len}"
                    ));
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < array_len <= u32::MAX and slice_start + idx < slice_stop <= u32::MAX"
                )]
                row_ids.push(slice_start + idx as u32);
            }
            Ok((row_ids, None))
        }
        Mask::AllFalse(_) => Ok((Vec::new(), Some(Vec::new()))),
        Mask::Values(values) => {
            let valid_indices = values.indices();
            let mut row_ids = Vec::with_capacity(valid_indices.len());
            let mut positions = Vec::with_capacity(valid_indices.len());
            for &pos in valid_indices {
                let idx = indices[pos]
                    .to_usize()
                    .ok_or_else(|| vortex_err!("FRSE take index negative or overflows usize"))?;
                if idx >= array_len {
                    return Err(vortex_err!(
                        "FRSE take index {idx} out of bounds for len {array_len}"
                    ));
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "idx < array_len <= u32::MAX and slice_start + idx < slice_stop <= u32::MAX"
                )]
                row_ids.push(slice_start + idx as u32);
                positions.push(pos);
            }
            Ok((row_ids, Some(positions)))
        }
    }
}
