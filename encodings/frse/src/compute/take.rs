// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use num_traits::ToPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::dict::TakeExecute;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::Buffer;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Frse;
use crate::FrseArrayExt;
use crate::whole_dictionary::build_dictionary_values;
use crate::whole_dictionary::ids_to_codes_array;

impl TakeExecute for Frse {
    fn take(
        array: ArrayView<'_, Self>,
        indices: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = array
            .dtype()
            .clone()
            .union_nullability(indices.dtype().nullability());
        let validity = array.array_validity().take(indices)?;

        if indices.is_empty() {
            return Ok(Some(
                unsafe {
                    VarBinViewArray::new_unchecked(Buffer::empty(), Arc::from([]), dtype, validity)
                }
                .into_array(),
            ));
        }

        let indices_prim = indices.clone().execute::<PrimitiveArray>(ctx)?;
        let indices_mask = indices_prim
            .validity()?
            .execute_mask(indices_prim.len(), ctx)?;

        if matches!(indices_mask, Mask::AllFalse(_)) {
            let lengths = vec![0u32; indices_prim.len()];
            let (buffers, views) = build_views(0, MAX_BUFFER_LEN, ByteBuffer::empty(), &lengths);
            return Ok(Some(
                unsafe {
                    VarBinViewArray::new_unchecked(views, Arc::from(buffers), dtype, validity)
                }
                .into_array(),
            ));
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

        let block = array.data().block()?;
        if let Some(wd) = block.as_whole_dictionary() {
            let dict_count = wd.dictionary_count();
            if dict_count > 0 && indices_prim.len() > dict_count as usize {
                let taken_ids = match valid_positions {
                    None => {
                        let mut ids = Vec::with_capacity(row_ids.len());
                        for &row_id in &row_ids {
                            let id = wd.id_at(row_id).map_err(|e| {
                                vortex_err!("FRSE WholeDictionary id_at failed: {e}")
                            })?;
                            ids.push(id);
                        }
                        ids
                    }
                    Some(positions) => {
                        let mut ids = vec![0u32; indices_prim.len()];
                        for (k, &pos) in positions.iter().enumerate() {
                            ids[pos] = wd.id_at(row_ids[k]).map_err(|e| {
                                vortex_err!("FRSE WholeDictionary id_at failed: {e}")
                            })?;
                        }
                        ids
                    }
                };
                let dict_values = build_dictionary_values(wd, &dtype)?;
                let codes = ids_to_codes_array(taken_ids, dict_count, validity);
                return Ok(Some(DictArray::try_new(codes, dict_values)?.into_array()));
            }
        }

        let mut out_bytes = Vec::new();
        let mut offsets = Vec::new();
        block
            .decode()
            .indices(&row_ids, &mut out_bytes, &mut offsets)
            .map_err(|e| vortex_err!("FRSE take decode failed: {e}"))?;

        let lengths = match valid_positions {
            None => offsets
                .windows(2)
                .map(|w| w[1] - w[0])
                .collect::<Vec<u32>>(),
            Some(positions) => {
                let mut lengths = vec![0u32; indices_prim.len()];
                for (k, &pos) in positions.iter().enumerate() {
                    lengths[pos] = offsets[k + 1] - offsets[k];
                }
                lengths
            }
        };

        let (buffers, views) =
            build_views(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &lengths);
        Ok(Some(
            unsafe { VarBinViewArray::new_unchecked(views, Arc::from(buffers), dtype, validity) }
                .into_array(),
        ))
    }
}

fn collect_row_ids<P: ToPrimitive + Copy>(
    indices: &[P],
    mask: &Mask,
    slice_start: usize,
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
                let row_id = u32::try_from(slice_start + idx)
                    .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?;
                row_ids.push(row_id);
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
                let row_id = u32::try_from(slice_start + idx)
                    .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?;
                row_ids.push(row_id);
                positions.push(pos);
            }
            Ok((row_ids, Some(positions)))
        }
    }
}
