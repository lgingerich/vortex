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

        let start_u32 = array.data().slice_start();
        let stop_u32 = array.data().slice_stop();

        let page = array.data().page();
        let rows = page.rows();

        let mut raw_lengths = vec![0u32; len];
        rows.byte_lengths_range(start_u32..stop_u32, &mut raw_lengths)
            .map_err(|e| {
                vortex_err!("FRSE byte_lengths_range failed for {start_u32}..{stop_u32}: {e}")
            })?;

        let mut lengths = BufferMut::<u64>::with_capacity(len);
        lengths.extend_trusted(raw_lengths.into_iter().map(u64::from));

        Ok(Some(
            PrimitiveArray::new(lengths.freeze(), array.array_validity()).into_array(),
        ))
    }
}
