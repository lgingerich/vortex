// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex string and binary array encoding backed by [FRSE](frse)
//! (Framed Residual String Encoding), with compressed-domain pushdown for
//! comparisons, ranges, `LIKE`/`ILIKE`, `take`, `filter`, `slice`, `cast`,
//! `byte_length`, `min_max`, and `uncompressed_size_in_bytes`.
//!
//! See [`frse_compress`] for the compression entry point and [`FrseArray`]
//! for the encoded representation.

mod array;
mod canonical;
mod compress;
mod compute;
mod kernel;
mod ops;
mod rules;
#[cfg(test)]
mod tests;
mod whole_dictionary;

pub use array::*;
pub use compress::*;
pub use frse::AnchorMode;
pub use frse::CodecConfig;
pub use frse::CodecError;
pub use frse::FrseBlock;
pub use frse::FrseCodec;
pub use frse::ReadOptions;
pub use frse::ResidualMode;
use vortex_array::ArrayVTable;
use vortex_array::aggregate_fn::AggregateFnVTable;
use vortex_array::aggregate_fn::fns::is_constant::IsConstant;
use vortex_array::aggregate_fn::fns::min_max::MinMax;
use vortex_array::aggregate_fn::fns::uncompressed_size_in_bytes::UncompressedSizeInBytes;
use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Initialize FRSE encoding and all pushdown kernels in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(Frse, Frse);
    kernel::initialize(session);
    session.aggregate_fns().register_aggregate_kernel(
        Frse.id(),
        Some(UncompressedSizeInBytes.id()),
        &compute::uncompressed_size_in_bytes::FrseUncompressedSizeKernel,
    );
    session.aggregate_fns().register_aggregate_kernel(
        Frse.id(),
        Some(MinMax.id()),
        &compute::min_max::FrseMinMaxKernel,
    );
    session.aggregate_fns().register_aggregate_kernel(
        Frse.id(),
        Some(IsConstant.id()),
        &compute::is_constant::FrseIsConstantKernel,
    );
    rules::register_parent_rules(session);
}
