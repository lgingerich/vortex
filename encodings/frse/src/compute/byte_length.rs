// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_buffer::BufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_functions::byte_length::ByteLengthKernel;

use crate::Frse;
use crate::FrseArrayExt;

impl ByteLengthKernel for Frse {
    fn byte_length(
        array: ArrayView<'_, Self>,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let len = array.len();
        if len == 0 {
            return Ok(Some(
                PrimitiveArray::new(BufferMut::<u64>::empty().freeze(), array.array_validity())
                    .into_array(),
            ));
        }

        let slice_start = array.data().slice_start();
        let slice_stop = array.data().slice_stop();
        let start_u32 = u32::try_from(slice_start)
            .map_err(|_| vortex_err!("FRSE slice_start overflows u32"))?;
        let stop_u32 = u32::try_from(slice_stop)
            .map_err(|_| vortex_err!("FRSE slice_stop overflows u32"))?;

        let block = array.data().block()?;
        let rows = block.rows();

        let mut lengths = BufferMut::<u64>::with_capacity(len);
        const CHUNK: u32 = 1024;
        let mut chunk_buf = [0u32; CHUNK as usize];
        let mut cursor = start_u32;
        while cursor < stop_u32 {
            let chunk_len = (stop_u32 - cursor).min(CHUNK);
            let chunk_end = cursor + chunk_len;
            let chunk_slice = &mut chunk_buf[..chunk_len as usize];
            rows.byte_lengths_range(cursor..chunk_end, chunk_slice)
                .map_err(|e| {
                    vortex_err!("FRSE byte_lengths_range failed for {cursor}..{chunk_end}: {e}")
                })?;
            lengths.extend(chunk_slice.iter().map(|&n| u64::from(n)));
            cursor = chunk_end;
        }

        Ok(Some(
            PrimitiveArray::new(lengths.freeze(), array.array_validity()).into_array(),
        ))
    }
}
