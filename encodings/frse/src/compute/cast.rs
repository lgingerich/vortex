// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::Frse;

fn can_zero_copy_cast(src: &DType, dst: &DType) -> bool {
    src.eq_ignore_nullability(dst)
}

fn rewrap_with_validity(
    array: ArrayView<'_, Frse>,
    dtype: &DType,
    validity: Validity,
) -> VortexResult<ArrayRef> {
    Ok(Frse::try_new(dtype.clone(), array.data().clone(), validity)?.into_array())
}

impl CastReduce for Frse {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>> {
        if !can_zero_copy_cast(array.dtype(), dtype) {
            return Ok(None);
        }
        let validity = array.array().validity()?;
        let Some(new_validity) =
            validity.trivially_cast_nullability(dtype.nullability(), array.array().len())?
        else {
            return Ok(None);
        };
        Ok(Some(rewrap_with_validity(array, dtype, new_validity)?))
    }
}

impl CastKernel for Frse {
    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        if !can_zero_copy_cast(array.dtype(), dtype) {
            return Ok(None);
        }
        let new_validity = array.array().validity()?.cast_nullability(
            dtype.nullability(),
            array.array().len(),
            ctx,
        )?;
        Ok(Some(rewrap_with_validity(array, dtype, new_validity)?))
    }
}
