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
        let block = array.data().block()?;
        let rows = block.rows();
        let slice_start = array.data().slice_start();
        let len = array.len();

        let mut lengths = BufferMut::<u64>::with_capacity(len);
        for i in 0..len {
            let row_id = u32::try_from(slice_start + i)
                .map_err(|_| vortex_err!("FRSE row_id overflows u32"))?;
            let byte_len = rows
                .byte_len(row_id)
                .map_err(|e| vortex_err!("FRSE byte_len failed at row {row_id}: {e}"))?;
            lengths.push(u64::from(byte_len));
        }

        Ok(Some(
            PrimitiveArray::new(lengths.freeze(), array.array_validity()).into_array(),
        ))
    }
}
