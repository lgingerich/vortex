// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Vortex string and binary array encoding backed by [FRSE](frse)
//! (Framed Residual String Encoding).
//!
//! See [`frse_compress`] for the compression entry point and [`FrseArray`]
//! for the encoded representation.

mod array;
mod canonical;
mod compress;
mod ops;
#[cfg(test)]
mod tests;

pub use array::*;
pub use compress::*;
pub use frse::AnchorMode;
pub use frse::CodecConfig;
pub use frse::CodecError;
pub use frse::FrseBlock;
pub use frse::FrseCodec;
pub use frse::ReadOptions;
pub use frse::ResidualMode;
use vortex_array::session::SessionRegisterExt;
use vortex_session::VortexSession;

/// Initialize FRSE encoding in the given session.
pub fn initialize(session: &VortexSession) {
    session.register_array(Frse, Frse);
}
