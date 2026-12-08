// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FRSE (Framed Residual String Encoding) string compression scheme.

use vortex_array::ArrayId;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_error::VortexResult;
use vortex_frse::CodecConfig;
use vortex_frse::Frse;
use vortex_frse::frse_compress;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Adaptive, queryable FRSE string compression scheme.
///
/// Each block automatically chooses between whole-value dictionary, prefix framing,
/// bounded-alphabet SIMD radix packing, learned zero-escape symbol phrases, or raw
/// storage while preserving `O(1)` random access and compressed-domain filtering.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct FrseScheme {
    config: Option<CodecConfig>,
}

impl FrseScheme {
    /// Default FRSE scheme using [`CodecConfig::default`].
    pub const DEFAULT: Self = Self { config: None };

    /// Creates an FRSE scheme with an explicit [`CodecConfig`].
    pub const fn new(config: CodecConfig) -> Self {
        Self {
            config: Some(config),
        }
    }

    /// The [`CodecConfig`] used by this scheme.
    pub fn config(&self) -> CodecConfig {
        self.config.unwrap_or_default()
    }
}

impl Scheme for FrseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.frse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Frse.id()]
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Deferred(DeferredEstimate::Sample)
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        _compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let config = self.config();
        Encoded::of_leaf(data.array().clone(), move |input, exec_ctx| {
            frse_compress(&input, config, exec_ctx)
        })
    }
}

#[cfg(test)]
mod tests {
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::assert_arrays_eq;
    use vortex_error::VortexResult;
    use vortex_frse::Frse;
    use vortex_session::VortexSession;

    use crate::BtrBlocksCompressorBuilder;
    use crate::schemes::string::FrseScheme;

    #[test]
    fn test_frse_scheme_compress_roundtrip() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let uuids: Vec<Option<String>> = (0u64..1024)
            .map(|i| {
                if i % 17 == 0 {
                    None
                } else {
                    Some(format!(
                        "{:08x}-{:04x}-4{:03x}-a{:03x}-{:012x}",
                        i as u32,
                        (i >> 8) as u16,
                        i & 0x0fff,
                        (i * 7) & 0x0fff,
                        i.wrapping_mul(0x9E37_79B9_7F4A) & 0xffff_ffff_ffff
                    ))
                }
            })
            .collect();
        let input = VarBinViewArray::from_iter_nullable_str(uuids).into_array();

        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FrseScheme::DEFAULT)
            .build();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(compressed.is::<Frse>());
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }
}
