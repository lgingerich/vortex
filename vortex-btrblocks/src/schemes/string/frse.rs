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
        compressed
            .as_opt::<Frse>()
            .map_or(0, |frse| frse.data().fixed_overhead_bytes())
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
        let sample_scale = compress_ctx.sample_scale();
        let config = if sample_scale > 1 {
            self.config().with_sample_scale(sample_scale)
        } else {
            self.config()
        };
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
        assert!(
            compressed
                .as_::<Frse>()
                .data()
                .page()
                .whole_dictionary()
                .is_none()
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_frse_scheme_sampling_passes_sample_scale() -> VortexResult<()> {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        use vortex_array::ArrayId;
        use vortex_array::ArrayRef;
        use vortex_array::Canonical;
        use vortex_array::ExecutionCtx;
        use vortex_compressor::scheme::CompressionEstimate;

        use crate::ArrayAndStats;
        use crate::CompressorContext;
        use crate::Encoded;
        use crate::Scheme;

        static ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SAMPLE_SCALE_SEEN: AtomicUsize = AtomicUsize::new(0);
        static FINAL_SCALE_SEEN: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct ObservingFrseScheme;

        impl Scheme for ObservingFrseScheme {
            fn scheme_name(&self) -> &'static str {
                FrseScheme::DEFAULT.scheme_name()
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                FrseScheme::DEFAULT.matches(canonical)
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                FrseScheme::DEFAULT.produced_encodings()
            }

            fn fixed_nbytes(&self, compressed: &ArrayRef) -> u64 {
                FrseScheme::DEFAULT.fixed_nbytes(compressed)
            }

            fn expected_compression_ratio(
                &self,
                data: &ArrayAndStats,
                compress_ctx: CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                FrseScheme::DEFAULT.expected_compression_ratio(data, compress_ctx, exec_ctx)
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                compress_ctx: &CompressorContext,
                exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                let call_idx = ENCODE_CALLS.fetch_add(1, Ordering::Relaxed);
                if call_idx == 0 {
                    SAMPLE_SCALE_SEEN.store(compress_ctx.sample_scale(), Ordering::Relaxed);
                } else {
                    FINAL_SCALE_SEEN.store(compress_ctx.sample_scale(), Ordering::Relaxed);
                }
                FrseScheme::DEFAULT.encode(data, compress_ctx, exec_ctx)
            }
        }

        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let rows = 16_384u64;
        let urls: Vec<String> = (0..rows)
            .map(|i| {
                format!(
                    "https://api.example.com/v2/tenants/{:03}/events/{:08x}",
                    i % 128,
                    i.wrapping_mul(0x9E37_79B9) & 0xffff_ffff
                )
            })
            .collect();
        let input = VarBinViewArray::from_iter_str(urls).into_array();

        ENCODE_CALLS.store(0, Ordering::Relaxed);
        SAMPLE_SCALE_SEEN.store(0, Ordering::Relaxed);
        FINAL_SCALE_SEEN.store(0, Ordering::Relaxed);
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&ObservingFrseScheme)
            .build();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(compressed.is::<Frse>());
        assert_arrays_eq!(compressed, input, &mut ctx);

        assert_eq!(ENCODE_CALLS.load(Ordering::Relaxed), 2);
        assert_eq!(SAMPLE_SCALE_SEEN.load(Ordering::Relaxed), 16);
        assert_eq!(FINAL_SCALE_SEEN.load(Ordering::Relaxed), 1);
        Ok(())
    }
}
