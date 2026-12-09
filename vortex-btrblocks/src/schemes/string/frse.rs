// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FRSE (Framed Residual String Encoding) string compression scheme.

use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_error::VortexResult;
use vortex_frse::CodecConfig;
use vortex_frse::Frse;
use vortex_frse::ResidualMode;
use vortex_frse::frse_compress;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Adaptive, queryable FRSE string and binary compression scheme.
///
/// By default under BtrBlocks, whole-column dictionary coding is disabled
/// (`CodecConfig::default().with_whole_dictionary(false)`) so `StringDictScheme` owns
/// dictionary encoding (with cascaded `BitPacked`/`RLE` codes and Vortex `Dict` pushdown)
/// while FRSE competes as a framed/prefix/radix/symbol string codec.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct FrseScheme {
    config: Option<CodecConfig>,
}

impl FrseScheme {
    /// Default FRSE scheme for BtrBlocks (`whole_dictionary = false`).
    pub const DEFAULT: Self = Self { config: None };

    /// Creates an FRSE scheme with an explicit [`CodecConfig`].
    pub const fn new(config: CodecConfig) -> Self {
        Self {
            config: Some(config),
        }
    }

    /// The [`CodecConfig`] used by this scheme.
    pub fn config(&self) -> CodecConfig {
        self.config
            .unwrap_or_else(|| CodecConfig::default().with_whole_dictionary(false))
    }
}

impl Scheme for FrseScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.string.frse"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8() || canonical.dtype().is_binary()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![Frse.id()]
    }

    /// Fixed per-block wire header, symbol dictionary, and radix alphabet tables that do not
    /// grow with the number of rows.
    fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
        compressed.as_opt::<Frse>().map_or(0, |frse| {
            let Ok(block) = frse.data().block() else {
                return 0;
            };
            let mut fixed: u64 = 11 + if block.has_checksum() { 4 } else { 0 };
            if block.uses_external_seed() {
                fixed += 16;
            } else {
                let sym_count = u64::from(block.symbol_count());
                if sym_count > 0 {
                    // Symbol table header (4 B) + 1 B length + ~4 B average phrase per symbol.
                    fixed += 4 + sym_count * 5;
                }
            }
            fixed += match block.residual_mode() {
                ResidualMode::Nibble16 => 20,
                ResidualMode::SkeletonNibble16 => 64,
                ResidualMode::Radix64 => 68,
                _ => 0,
            };
            fixed.min(frse.wire_bytes().len() as u64)
        })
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
        compress_ctx: &CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let mut config = self.config();
        if compress_ctx.is_sample()
            && self.config.is_none()
            && let Ok(sample_cfg) = config
                .with_train_rounds(2)
                .and_then(|c| c.with_symbols_max(256))
        {
            config = sample_cfg;
        }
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
                        i & 0xffff_ffff,
                        (i >> 8) & 0xffff,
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
        assert!(crate::Scheme::fixed_nbytes(&FrseScheme::DEFAULT, &compressed) > 0);
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_frse_scheme_binary_and_no_whole_dictionary() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        assert!(!FrseScheme::DEFAULT.config().whole_dictionary());

        // Binary input matches FrseScheme.
        let bins: Vec<&[u8]> = (0..256)
            .map(|i| match i % 4 {
                0 => b"\x00\x01\xffalpha".as_slice(),
                1 => b"\x00\x01\xffbeta".as_slice(),
                2 => b"\x00\x01\xffgamma".as_slice(),
                _ => b"\x00\x01\xffdelta".as_slice(),
            })
            .collect();
        let input = VarBinViewArray::from_iter_bin(bins).into_array();

        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FrseScheme::DEFAULT)
            .build();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(compressed.is::<Frse>());
        assert_ne!(
            compressed.as_::<Frse>().data().block()?.anchor_mode(),
            vortex_frse::AnchorMode::WholeDictionary
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }
}
