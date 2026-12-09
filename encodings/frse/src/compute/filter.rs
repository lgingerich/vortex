// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::filter::FilterKernel;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_mask::Mask;

use crate::Frse;
use crate::FrseArrayExt;
use crate::whole_dictionary::build_dictionary_values;
use crate::whole_dictionary::filter_whole_dictionary_codes;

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
                let block = array.data().block()?;
                let true_count = values.true_count();
                if let Some(wd) = block.as_whole_dictionary() {
                    let dict_count = wd.dictionary_count();
                    let dict_len = dict_count as usize;
                    if dict_count > 0 && true_count > dict_len {
                        let dict_values = build_dictionary_values(array.data(), wd, array.dtype())?;
                        let validity = array.array_validity().filter(mask)?;
                        let codes = filter_whole_dictionary_codes(array, wd, values, validity)?;
                        return Ok(Some(DictArray::try_new(codes, dict_values)?.into_array()));
                    }
                }

                let mut out_bytes = Vec::new();
                let mut offsets = Vec::new();
                if array.data().is_unsliced() {
                    let words: Vec<u64> = values.bit_buffer().chunks().iter_padded().collect();
                    block
                        .decode()
                        .mask(&words, &mut out_bytes, &mut offsets)
                        .map_err(|e| vortex_err!("FRSE filter mask decode failed: {e}"))?;
                } else {
                    let slice_start = array.data().slice_start();
                    let mut row_ids = Vec::with_capacity(values.true_count());
                    for &idx in values.indices() {
                        let row_id = u32::try_from(slice_start + idx)
                            .map_err(|_| vortex_err!("FRSE filter row_id overflows u32"))?;
                        row_ids.push(row_id);
                    }
                    block
                        .decode()
                        .indices(&row_ids, &mut out_bytes, &mut offsets)
                        .map_err(|e| vortex_err!("FRSE filter decode failed: {e}"))?;
                }

                let lengths: Vec<u32> = offsets.windows(2).map(|w| w[1] - w[0]).collect();
                let (buffers, views) =
                    build_views(0, MAX_BUFFER_LEN, ByteBuffer::from(out_bytes), &lengths);
                let validity = array.array_validity().filter(mask)?;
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
