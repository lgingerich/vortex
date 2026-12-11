// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use num_traits::ToPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::dict::take_referenced;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_array::arrays::varbinview::build_views::build_views_from_offsets;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Frse;
use crate::FrseArrayExt;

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

    let mut out_bytes = Vec::new();
    let mut offsets = Vec::new();
    array
        .data()
        .page()
        .decode()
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
