// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! FRSE (Framed Residual String Encoding) string compression scheme.

use vortex_aggregates::uncompressed_size_in_bytes::uncompressed_size_in_bytes;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::VTable;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_frse::CodecConfig;
use vortex_frse::CompressionLevel;
use vortex_frse::Frse;
use vortex_frse::frse_compress;
use vortex_frse::frse_estimate;

use crate::ArrayAndStats;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;

/// Row-count cutoff matching `vortex_compressor`'s whole-input sample window (`64 * 16 = 1024`),
/// below which [`DeferredEstimate::Sample`] compresses the entire array once and reuses the output.
const WHOLE_INPUT_SAMPLE_ROWS_MAX: usize = 1024;
/// Minimum non-sample chunk size for FRSE in BtrBlocks. Tiny arrays (e.g. 10-row enum dictionary
/// value tables) can beat `VarBinView`'s 16 B/row view header by a few dozen bytes while adding
/// page-open and decode overhead on every batch; leave them as zero-cost `VarBinView`.
const MIN_FRSE_ROWS: usize = 64;
const MIN_FRSE_UNCOMPRESSED_BYTES: usize = 1024;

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
        self.config.unwrap_or_else(|| {
            CodecConfig::default()
                .with_compression_level(CompressionLevel::Best)
                .with_whole_dictionary(false)
        })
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
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        if !compress_ctx.is_sample()
            && (data.array().len() < MIN_FRSE_ROWS
                || uncompressed_size_in_bytes(data.array(), exec_ctx).unwrap_or(0)
                    < MIN_FRSE_UNCOMPRESSED_BYTES)
        {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }
        // Small arrays (<= 1024 rows) and nested sample trials run `DeferredEstimate::Sample` so
        // BtrBlocks compresses the array once and reuses the exact output if FRSE wins.
        if compress_ctx.is_sample() || data.array().len() <= WHOLE_INPUT_SAMPLE_ROWS_MAX {
            return CompressionEstimate::Deferred(DeferredEstimate::Sample);
        }
        // Larger chunks estimate directly against the full array via `FrseEncoder::estimate`
        // (block-wide strided sampling + out-of-sample validation), so `U12` dictionary budgets
        // scale to the true chunk byte volume without sample memorization bias.
        let config = self.config();
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |_compressor, data, _best_so_far, _compress_ctx, exec_ctx| {
                let Ok(before) = uncompressed_size_in_bytes(data.array(), exec_ctx) else {
                    return Ok(EstimateVerdict::Skip);
                };
                if before == 0 {
                    return Ok(EstimateVerdict::Skip);
                }
                let Some(after) = frse_estimate(data.array(), config, exec_ctx)? else {
                    return Ok(EstimateVerdict::Skip);
                };
                if after == 0 {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(before as f64 / after as f64))
            },
        )))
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
    fn test_frse_scheme_uses_callback_estimate_for_large_and_reuses_small() -> VortexResult<()> {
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
                ENCODE_CALLS.fetch_add(1, Ordering::Relaxed);
                FINAL_SCALE_SEEN.store(compress_ctx.sample_scale(), Ordering::Relaxed);
                FrseScheme::DEFAULT.encode(data, compress_ctx, exec_ctx)
            }
        }

        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let make_urls = |rows: u64| {
            let urls: Vec<String> = (0..rows)
                .map(|i| {
                    format!(
                        "https://api.example.com/v2/tenants/{:03}/events/{:08x}",
                        i % 128,
                        i.wrapping_mul(0x9E37_79B9) & 0xffff_ffff
                    )
                })
                .collect();
            VarBinViewArray::from_iter_str(urls).into_array()
        };

        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&ObservingFrseScheme)
            .build();

        // Large array (> 1024 rows): estimates via DeferredEstimate::Callback (`frse_estimate`),
        // then calls `encode` exactly once on the full array.
        let large_input = make_urls(16_384);
        ENCODE_CALLS.store(0, Ordering::Relaxed);
        FINAL_SCALE_SEEN.store(0, Ordering::Relaxed);
        let compressed = compressor.compress(&large_input, &mut ctx)?;
        assert!(compressed.is::<Frse>());
        assert_arrays_eq!(compressed, large_input, &mut ctx);
        assert_eq!(ENCODE_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(FINAL_SCALE_SEEN.load(Ordering::Relaxed), 1);

        // Small array (<= 1024 rows): DeferredEstimate::Sample compresses whole input once and
        // reuses the output without re-encoding.
        let small_input = make_urls(512);
        ENCODE_CALLS.store(0, Ordering::Relaxed);
        FINAL_SCALE_SEEN.store(0, Ordering::Relaxed);
        let compressed_small = compressor.compress(&small_input, &mut ctx)?;
        assert!(compressed_small.is::<Frse>());
        assert_arrays_eq!(compressed_small, small_input, &mut ctx);
        assert_eq!(ENCODE_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(FINAL_SCALE_SEEN.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[test]
    fn test_frse_estimate_tracks_prose_and_avoids_random_overfit() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();
        let config = FrseScheme::DEFAULT.config();

        // High-vocabulary prose (~1.4 MiB): full-array OOS estimate tracks U12 compress closely.
        let vocab: Vec<String> = (0..1600usize).map(|i| format!("term{i:04}")).collect();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let prose: Vec<String> = (0..16_384usize)
            .map(|_| {
                let mut s = String::with_capacity(96);
                for w in 0..10 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    if w > 0 {
                        s.push(' ');
                    }
                    s.push_str(&vocab[((rng >> 33) as usize) % vocab.len()]);
                }
                s
            })
            .collect();
        let prose_arr = VarBinViewArray::from_iter_str(prose).into_array();
        let est = vortex_frse::frse_estimate(&prose_arr, config, &mut ctx)?
            .expect("non-empty prose estimate");
        let actual = vortex_frse::frse_compress(&prose_arr, config, &mut ctx)?.nbytes();
        assert!(
            est.abs_diff(actual) * 100 <= actual * 8,
            "prose frse_estimate ({est}) should track actual nbytes ({actual}) within 8%"
        );

        // Random incompressible binary (~512 KiB): must not overfit and falsely claim compression.
        let rand_bins: Vec<Vec<u8>> = (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(64);
                for _ in 0..8 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.extend_from_slice(&rng.to_le_bytes());
                }
                row
            })
            .collect();
        let rand_arr = VarBinViewArray::from_iter_bin(rand_bins).into_array();
        let rand_est = vortex_frse::frse_estimate(&rand_arr, config, &mut ctx)?
            .expect("non-empty binary estimate");
        let rand_actual = vortex_frse::frse_compress(&rand_arr, config, &mut ctx)?.nbytes();
        assert!(
            rand_est.abs_diff(rand_actual) * 100 <= rand_actual * 5,
            "random binary frse_estimate ({rand_est}) should track actual nbytes ({rand_actual}) within 5%"
        );
        Ok(())
    }

    #[test]
    fn test_frse_scheme_skips_tiny_enum_dictionary() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_frse::initialize(&session);
        let mut ctx = session.create_execution_ctx();

        let services = [
            "cart", "checkout", "payment", "auth", "search", "catalog", "shipping", "billing",
            "profile", "orders",
        ];
        let input = VarBinViewArray::from_iter_str(services).into_array();
        let compressor = BtrBlocksCompressorBuilder::empty()
            .with_new_scheme(&FrseScheme::DEFAULT)
            .build();
        let compressed = compressor.compress(&input, &mut ctx)?;
        assert!(
            !compressed.is::<Frse>(),
            "tiny 10-row enum dictionary must stay VarBinView rather than wrapping in Frse"
        );
        assert_arrays_eq!(compressed, input, &mut ctx);
        Ok(())
    }
}
