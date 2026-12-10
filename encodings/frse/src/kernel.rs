// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayRef;
use vortex_array::ArrayVTable;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Dict;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::Filter;
use vortex_array::arrays::ScalarFn;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::dict::DictArraySlotsExt;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::arrays::scalar_fn::AnyScalarFn;
use vortex_array::arrays::scalar_fn::ScalarFnArrayExt;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::kernel::ExecuteParentKernel;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
use vortex_array::scalar_fn::builtin::mask::Mask as MaskFn;
use vortex_array::scalar_fn::builtin::pack::Pack;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_functions::between::Between;
use vortex_functions::between::BetweenExecuteAdaptor;
use vortex_functions::byte_length::ByteLength;
use vortex_functions::byte_length::ByteLengthExecuteAdaptor;
use vortex_functions::like::Like;
use vortex_functions::like::LikeExecuteAdaptor;
use vortex_functions::list_contains::InList;
use vortex_functions::list_contains::ListContains;
use vortex_functions::list_contains::ListContainsElementExecuteAdaptor;
use vortex_session::VortexSession;

use crate::Frse;
use crate::whole_dictionary::whole_dictionary_to_dict_array;

pub(super) fn initialize(session: &VortexSession) {
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(Cast.id(), Frse, CastExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(Filter.id(), Frse, FilterExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(Dict.id(), Frse, TakeExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(Compare.id(), Frse, CompareExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(Between.id(), Frse, BetweenExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(Like.id(), Frse, LikeExecuteAdaptor(Frse));
    for membership in [ListContains.id(), InList.id()] {
        kernels.register_execute_parent_kernel(
            membership,
            Frse,
            ListContainsElementExecuteAdaptor(Frse),
        );
    }
    kernels.register_execute_parent_kernel(ByteLength.id(), Frse, ByteLengthExecuteAdaptor(Frse));
    kernels.register_execute_parent_kernel(
        AnyScalarFn.id(),
        Frse,
        FrseWholeDictionaryScalarFnPushDownKernel,
    );
}

/// Push down non-native scalar functions onto the unique values of a `WholeDictionary` FRSE block
/// during execution (avoiding buffer unpacking in metadata-only reduce passes).
#[derive(Debug)]
struct FrseWholeDictionaryScalarFnPushDownKernel;

impl ExecuteParentKernel<Frse> for FrseWholeDictionaryScalarFnPushDownKernel {
    type Parent = AnyScalarFn;

    fn execute_parent(
        &self,
        array: ArrayView<'_, Frse>,
        parent: ArrayView<'_, ScalarFn>,
        child_idx: usize,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let scalar_fn = parent.scalar_fn();

        // Preserve pack expressions and never intercept scalar functions that have dedicated
        // Frse compressed-domain kernels or reduce rules.
        if scalar_fn.is::<Pack>()
            || scalar_fn.is::<Cast>()
            || scalar_fn.is::<MaskFn>()
            || scalar_fn.is::<Compare>()
            || scalar_fn.is::<Between>()
            || scalar_fn.is::<Like>()
            || scalar_fn.is::<ListContains>()
            || scalar_fn.is::<InList>()
            || scalar_fn.is::<ByteLength>()
        {
            return Ok(None);
        }

        let signature = scalar_fn.signature();

        // A fallible function could fail on an unreferenced dictionary entry (e.g., from a slice
        // or a dummy entry referenced only by null rows) that row-wise evaluation would never
        // visit.
        if !signature.is_infallible() {
            return Ok(None);
        }

        let other_children_are_constant = parent
            .iter_children()
            .enumerate()
            .all(|(idx, child)| idx == child_idx || child.is::<Constant>());
        if !other_children_are_constant {
            return Ok(None);
        }

        // Before this rewrite, a null code supplies null for this argument while constant
        // arguments retain their values. After the rewrite, the null code masks the function's
        // result, which is equivalent only for a strict function.
        let validity = array.array().validity()?;
        let has_nulls = array.dtype().is_nullable()
            && !matches!(validity, Validity::NonNullable | Validity::AllValid);
        if has_nulls && !signature.is_strict() {
            return Ok(None);
        }

        let Some(wd) = array.data().whole_dictionary_for_len(array.len(), false) else {
            return Ok(None);
        };

        let dict = whole_dictionary_to_dict_array(array, wd)?;
        let values = dict.values();
        let values_len = values.len();

        let mut value_children = Vec::with_capacity(parent.nchildren());
        for (idx, child) in parent.iter_children().enumerate() {
            if idx == child_idx {
                value_children.push(values.clone());
            } else {
                let scalar = child.as_::<Constant>().scalar().clone();
                value_children.push(ConstantArray::new(scalar, values_len).into_array());
            }
        }

        let transformed_values =
            ScalarFnArray::try_new(scalar_fn.clone(), value_children)?.into_array();

        if !signature.is_strict() && dict.codes().dtype().is_nullable() {
            let non_nullable_codes = dict.codes().cast(dict.codes().dtype().as_nonnullable())?;
            let transformed_dict =
                DictArray::try_new(non_nullable_codes, transformed_values)?.into_array();
            return Ok(Some(transformed_dict.cast(parent.dtype().clone())?));
        }

        let transformed_dict = DictArray::try_new(dict.codes().clone(), transformed_values)?;
        Ok(Some(transformed_dict.into_array()))
    }
}
