// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::DictArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar_fn::builtin::cast::CastKernel;
use vortex_array::scalar_fn::builtin::cast::CastReduce;
use vortex_array::scalar_fn::builtin::cast::cast_is_infallible_for_values;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;

use crate::Frse;
use crate::whole_dictionary::build_dictionary_values;
use crate::whole_dictionary::unpack_slice_codes;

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
        if can_zero_copy_cast(array.dtype(), dtype) {
            let validity = array.array().validity()?;
            let Some(new_validity) =
                validity.trivially_cast_nullability(dtype.nullability(), array.array().len())?
            else {
                return Ok(None);
            };
            return Ok(Some(rewrap_with_validity(array, dtype, new_validity)?));
        }

        if !cast_is_infallible_for_values(array.dtype(), dtype) {
            return Ok(None);
        }

        let validity = array.array().validity()?;
        if !dtype.is_nullable() && !validity.definitely_no_nulls() {
            return Ok(None);
        }

        let block = array.data().block()?;
        let Some(dict_len) = block.whole_dictionary_count() else {
            return Ok(None);
        };
        if dict_len == 0 || dict_len >= array.len() {
            return Ok(None);
        }
        let Some(wd) = block.as_whole_dictionary() else {
            return Ok(None);
        };

        let values = build_dictionary_values(array.data(), wd, array.dtype())?;
        let casted_values = values.cast(dtype.clone())?;
        let codes_validity = if dtype.is_nullable() {
            validity
        } else {
            Validity::NonNullable
        };
        let codes = unpack_slice_codes(array, wd, codes_validity)?;
        Ok(Some(DictArray::try_new(codes, casted_values)?.into_array()))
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
