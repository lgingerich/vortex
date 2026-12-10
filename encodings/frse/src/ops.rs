// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::ProbeState;
use vortex_array::arrays::varbin::varbin_scalar;
use vortex_array::scalar::Scalar;
use vortex_array::vtable::OperationsVTable;
use vortex_buffer::ByteBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_err;

use crate::Frse;

/// Reusable scratch buffer kept across repeated scalar probes of an [`Frse`] array.
#[derive(Default)]
pub struct FrseProbeState {
    row_buf: Vec<u8>,
}

impl OperationsVTable<Frse> for Frse {
    type ProbeState = FrseProbeState;

    fn probe_scalar(
        state: &mut ProbeState<'_, Frse>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        let array = state.array();
        if !state.is_valid(index, ctx)? {
            return Ok(Scalar::null(array.dtype().clone()));
        }

        let page = array.data().page();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "index < array.len() <= u32::MAX and slice_start + index < slice_stop <= u32::MAX"
        )]
        let row_id = array.data().slice_start() + index as u32;

        let (retained, _) = state.split();
        let mut local_buf;
        let row_buf = match retained {
            Some(s) => &mut s.row_buf,
            None => {
                local_buf = Vec::new();
                &mut local_buf
            }
        };
        let is_non_null = page
            .decode()
            .row(row_id, row_buf)
            .map_err(|e| vortex_err!("FRSE row {row_id} decode failed: {e}"))?;
        if !is_non_null {
            return Ok(Scalar::null(array.dtype().clone()));
        }
        Ok(varbin_scalar(
            ByteBuffer::copy_from(row_buf.as_slice()),
            array.dtype(),
        ))
    }

    fn scalar_at(
        array: ArrayView<'_, Frse>,
        index: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Scalar> {
        Self::probe_scalar(&mut ProbeState::once(array), index, ctx)
    }
}
