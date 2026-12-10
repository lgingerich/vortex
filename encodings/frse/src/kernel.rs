// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_array::ArrayVTable;
use vortex_array::arrays::Dict;
use vortex_array::arrays::Filter;
use vortex_array::arrays::dict::TakeExecuteAdaptor;
use vortex_array::arrays::filter::FilterExecuteAdaptor;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::builtin::cast::Cast;
use vortex_array::scalar_fn::builtin::cast::CastExecuteAdaptor;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareExecuteAdaptor;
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
}
