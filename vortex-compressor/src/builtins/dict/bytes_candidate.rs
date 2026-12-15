// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Bounded trial compression for variable-width dictionary selection.
//!
//! Ordinary samples can miss repeated values when a column has thousands of distinct values, so
//! a sample-based estimate under-rates dictionaries for those columns. This module instead
//! builds one bounded dictionary candidate from the complete input.
//!
//! Before paying for that trial, a distributed probe of complete values estimates the number of
//! distinct values in the whole input. A cost model turns that estimate into an optimistic
//! compression ratio, and the trial runs only when that ratio could beat the best estimate so
//! far. A probe that cannot finish within its budget, and a dictionary too large for the trial,
//! fall back to the ordinary sample estimator.
//!
//! The trial's completed output is kept. The compression phase reuses it if the dictionary wins,
//! and the compressor falls back to it if another scheme wins but produces a larger output.

use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::VarBinView;
use vortex_array::arrays::varbinview::BinaryView;
use vortex_array::builders::dict::DictConstraints;
use vortex_array::builders::dict::codes_ptype_for_max_len;
use vortex_array::builders::dict::dict_encode_by_frequency_with_constraints;
use vortex_error::VortexResult;
use vortex_mask::AllOr;
use vortex_mask::Mask;
use vortex_utils::aliases::hash_map::HashMap;

use super::dictionary_encoded;
use crate::CascadingCompressor;
use crate::compressor::TrialOutput;
use crate::compressor::estimate_compression_ratio_with_sampling;
use crate::compressor::exact_uncompressed_size;
use crate::compressor::sample_slices;
use crate::scheme::CompressionEstimate;
use crate::scheme::CompressorContext;
use crate::scheme::DeferredEstimate;
use crate::scheme::EstimateScore;
use crate::scheme::EstimateVerdict;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;

/// Limits the number of entries so that trial codes remain two bytes wide.
const MAX_DICTIONARY_ENTRIES: usize = 1 << u16::BITS;

/// Holds the width of a trial dictionary's codes.
const TRIAL_CODE_BYTES: usize = codes_ptype_for_max_len(MAX_DICTIONARY_ENTRIES as u64).byte_width();

/// Limits the value and view storage in a trial dictionary.
///
/// This is larger than the 1 MiB that `DictLayoutConstraints` gives a dictionary shared across a
/// column's chunks: one array's dictionary of 50,000 28-byte values still beats FSST, and a
/// smaller limit would hand it back to sampling, which cannot see that.
const MAX_DICTIONARY_BYTES: usize = 1 << 22;

/// Limits code storage while the trial scans the complete input.
const MAX_DICTIONARY_CODE_BYTES: usize = 1 << 24;

/// Limits complete input bytes hashed while constructing a trial dictionary.
const MAX_DICTIONARY_INPUT_BYTES: usize = 1 << 28;

/// Limits complete value bytes hashed by the preliminary probe.
const MAX_PROBE_BYTES: usize = 1 << 20;

/// Samples this many adjacent rows from each probe range.
const PROBE_RANGE_SIZE: u32 = 64;

/// Distributes this many probe ranges across the input.
const PROBE_RANGE_COUNT: u32 = 128;

/// Samples this many adjacent rows from each range in the head probe that screens out unique
/// inputs before the full probe.
const HEAD_PROBE_RANGE_SIZE: u32 = 16;

/// Minimum adjacent rows per probe range when shrinking the probe to fit [`MAX_PROBE_BYTES`].
///
/// Keeping at least two adjacent rows per range preserves adjacent-pair run estimation while
/// allowing the probe to stay within [`MAX_PROBE_BYTES`] on long-string columns (up to ~4 KiB
/// mean length across [`PROBE_RANGE_COUNT`] ranges).
const MIN_PROBE_RANGE_SIZE: u32 = 2;

/// Requires a head probe this large before it may reject an incomplete input.
///
/// A distributed sample of 1024 values without a single repeat means the input holds hundreds of
/// thousands of distinct values, or nearly one per row.
const MIN_HEAD_PROBE_ROWS: usize = 1024;

/// Bounds how well a string scheme compresses a dictionary's values.
///
/// Dictionary values are distinct, so a scheme can only shrink them one value at a time. FSST
/// writes a 1-byte code for at most 8 bytes and OnPair a 2-byte code for at most 16, so neither
/// can exceed 8× on them, however well it compresses the repetitive input.
const MAX_VALUES_RATIO: f64 = 8.0;

/// Returns a deferred estimate that can reuse a completed dictionary result.
pub(super) fn bytes_dictionary_estimate(scheme: &'static dyn Scheme) -> CompressionEstimate {
    CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
        move |compressor, data, best_so_far, compress_ctx, exec_ctx| {
            estimate_bytes_dictionary(
                scheme,
                compressor,
                data,
                best_so_far,
                compress_ctx,
                exec_ctx,
            )
        },
    )))
}

/// Resolves the deferred dictionary estimate.
fn estimate_bytes_dictionary(
    scheme: &'static dyn Scheme,
    compressor: &CascadingCompressor,
    data: &ArrayAndStats,
    best_so_far: Option<EstimateScore>,
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<EstimateVerdict> {
    let profile = InputProfile::new(data, exec_ctx)?;
    let array = data.array_as_varbinview();
    if profile.valid_rows == 0 {
        return Ok(EstimateVerdict::Skip);
    }

    let head = ProbeSample::new_bounded(
        &array,
        &profile.validity,
        HEAD_PROBE_RANGE_SIZE,
        MIN_PROBE_RANGE_SIZE,
    );
    if let Some(head) = &head
        && head.is_unique()
        && admit_trial(&profile, head, best_so_far) == Admission::Reject
    {
        return Ok(EstimateVerdict::Skip);
    }

    let sample = match head {
        // If the head probe already covered the whole array or had to shrink below
        // `HEAD_PROBE_RANGE_SIZE` to stay inside `MAX_PROBE_BYTES`, no wider range can fit.
        Some(head) if head.complete || head.range_size < HEAD_PROBE_RANGE_SIZE => Some(head),
        Some(head) => ProbeSample::new_bounded(
            &array,
            &profile.validity,
            PROBE_RANGE_SIZE,
            head.range_size.saturating_mul(2),
        )
        .or(Some(head)),
        None => None,
    };
    let Some(sample) = sample else {
        return sample_verdict(
            scheme,
            compressor,
            data,
            best_so_far,
            compress_ctx,
            exec_ctx,
        );
    };
    match admit_trial(&profile, &sample, best_so_far) {
        Admission::Trial => {}
        Admission::Reject => return Ok(EstimateVerdict::Skip),
        Admission::TooLarge => {
            return sample_verdict(
                scheme,
                compressor,
                data,
                best_so_far,
                compress_ctx,
                exec_ctx,
            );
        }
    }

    let Some(dictionary) = build_candidate(data.array(), exec_ctx)? else {
        return sample_verdict(
            scheme,
            compressor,
            data,
            best_so_far,
            compress_ctx,
            exec_ctx,
        );
    };
    let compressed = compressor.compress_encoded(
        scheme.id(),
        dictionary_encoded(scheme, &dictionary),
        &compress_ctx,
        exec_ctx,
    )?;
    let score = EstimateScore::from_sample_sizes(profile.uncompressed_nbytes, compressed.nbytes());
    // Keep the trial even when its ratio loses: the compressor prefers it to a winner whose
    // actual output turns out larger.
    data.get_or_insert_with(|| TrialOutput {
        scheme: scheme.id(),
        array: compressed,
    });
    if !score_is_best(score, best_so_far) {
        return Ok(EstimateVerdict::Skip);
    }
    Ok(score_verdict(score))
}

/// Runs the ordinary sample estimate and applies the current threshold.
fn sample_verdict(
    scheme: &'static dyn Scheme,
    compressor: &CascadingCompressor,
    data: &ArrayAndStats,
    best_so_far: Option<EstimateScore>,
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<EstimateVerdict> {
    let score =
        estimate_compression_ratio_with_sampling(compressor, scheme, data, compress_ctx, exec_ctx)?;
    if score_is_best(score, best_so_far) {
        Ok(score_verdict(score))
    } else {
        Ok(EstimateVerdict::Skip)
    }
}

/// Returns whether a score is valid and beats the current best score.
fn score_is_best(score: EstimateScore, best_so_far: Option<EstimateScore>) -> bool {
    score.is_valid() && best_so_far.is_none_or(|best| score.beats(best))
}

/// Converts a score into a terminal estimate.
fn score_verdict(score: EstimateScore) -> EstimateVerdict {
    match score {
        EstimateScore::FiniteCompression(ratio) => EstimateVerdict::Ratio(ratio),
        EstimateScore::ZeroBytes => EstimateVerdict::Skip,
    }
}

/// Describes the complete input with one pass over its views.
struct InputProfile {
    /// Counts all rows, including nulls.
    rows: usize,
    /// Counts non-null rows.
    valid_rows: usize,
    /// Sums the lengths of non-null values.
    value_bytes: usize,
    /// Measures the bytes the rows reference, as every other estimate measures its input.
    uncompressed_nbytes: u64,
    /// Marks non-null rows.
    validity: Mask,
}

impl InputProfile {
    /// Profiles the complete input.
    fn new(data: &ArrayAndStats, exec_ctx: &mut ExecutionCtx) -> VortexResult<Self> {
        let array = data.array_as_varbinview();
        let validity = array.validity()?.execute_mask(array.len(), exec_ctx)?;
        let views = array.views();
        let value_bytes = match validity.bit_buffer() {
            AllOr::All => views.iter().map(|view| view.len() as usize).sum(),
            AllOr::None => 0,
            AllOr::Some(bits) => bits
                .set_indices()
                .map(|index| views[index].len() as usize)
                .sum(),
        };

        Ok(Self {
            rows: array.len(),
            valid_rows: validity.true_count(),
            value_bytes,
            uncompressed_nbytes: exact_uncompressed_size(data.array(), exec_ctx)?,
            validity,
        })
    }
}

/// Summarizes complete values from distributed ranges of the input.
#[derive(Debug, PartialEq)]
struct ProbeSample {
    /// Adjacent rows requested per probe range for this sample.
    range_size: u32,
    /// Counts probed non-null rows.
    rows: usize,
    /// Counts distinct probed non-null values.
    distinct: usize,
    /// Sums the byte lengths of distinct probed non-null values.
    distinct_value_bytes: usize,
    /// Counts distinct values that occur exactly once in the probe.
    singletons: usize,
    /// Sums the byte lengths of distinct values that occur exactly once in the probe.
    singleton_value_bytes: usize,
    /// Counts distinct values that occur exactly twice in the probe.
    doubletons: usize,
    /// Counts adjacent row pairs within a probe range.
    adjacent_pairs: usize,
    /// Counts adjacent row pairs within a probe range that hold different values.
    adjacent_changes: usize,
    /// Reports whether the probe covered every row of the input.
    complete: bool,
}

impl ProbeSample {
    /// Probes up to `max_range_size` adjacent rows from each range, halving the range size down to
    /// [`MIN_PROBE_RANGE_SIZE`] when needed to stay within [`MAX_PROBE_BYTES`]. Returns `None` if
    /// even the minimum range size exceeds [`MAX_PROBE_BYTES`].
    #[cfg(test)]
    fn new(
        array: &ArrayView<'_, VarBinView>,
        validity: &Mask,
        max_range_size: u32,
    ) -> Option<Self> {
        Self::new_bounded(array, validity, max_range_size, MIN_PROBE_RANGE_SIZE)
    }

    /// Probes the largest power-of-two range size in `[min_range_size, max_range_size]` whose
    /// non-null value bytes fit within [`MAX_PROBE_BYTES`], or returns `None` if none fits.
    fn new_bounded(
        array: &ArrayView<'_, VarBinView>,
        validity: &Mask,
        max_range_size: u32,
        min_range_size: u32,
    ) -> Option<Self> {
        let views = array.views();
        let ProbeRanges {
            range_size,
            ranges,
            complete,
        } = fit_probe_ranges(array, validity, max_range_size, min_range_size)?;

        let mut counts = HashMap::<&[u8], u32>::new();
        let mut adjacent_pairs = 0;
        let mut adjacent_changes = 0;
        for (start, end) in ranges {
            let mut previous = None;
            for index in start..end {
                let value = validity
                    .value(index)
                    .then(|| view_bytes(array, &views[index]));
                if let Some(previous) = previous {
                    adjacent_pairs += 1;
                    adjacent_changes += usize::from(previous != value);
                }
                previous = Some(value);
                if let Some(value) = value {
                    *counts.entry(value).or_default() += 1;
                }
            }
        }

        let mut rows = 0usize;
        let mut distinct_value_bytes = 0usize;
        let mut singletons = 0usize;
        let mut singleton_value_bytes = 0usize;
        let mut doubletons = 0usize;
        for (&value, &count) in &counts {
            rows += count as usize;
            distinct_value_bytes += value.len();
            if count == 1 {
                singletons += 1;
                singleton_value_bytes += value.len();
            } else if count == 2 {
                doubletons += 1;
            }
        }
        if rows == 0 {
            return None;
        }
        Some(Self {
            range_size,
            rows,
            distinct: counts.len(),
            distinct_value_bytes,
            singletons,
            singleton_value_bytes,
            doubletons,
            adjacent_pairs,
            adjacent_changes,
            complete,
        })
    }

    /// Reports whether every probed value is distinct, in a probe large enough to tell.
    fn is_unique(&self) -> bool {
        self.distinct == self.rows && (self.complete || self.rows >= MIN_HEAD_PROBE_ROWS)
    }

    /// Estimates the number of distinct non-null values in the complete input.
    ///
    /// Uses the Chao1 estimator bounded by the Good-Turing finite-population ceiling
    /// `distinct + (valid_rows - rows) * (singletons / rows)`. Asymptotic Chao1 can jump to
    /// `valid_rows` (100% unique) on bimodal "hot constant + unique tail" inputs where
    /// `doubletons == 0`; the Good-Turing ceiling bounds unseen entries by the sampled singleton
    /// rate applied to the remaining unsampled rows while preserving Chao1 everywhere else.
    fn estimated_distinct(&self, valid_rows: usize) -> f64 {
        let distinct = self.distinct as f64;
        if self.complete {
            return distinct;
        }
        let singletons = self.singletons as f64;
        let doubletons = self.doubletons as f64;
        let chao1_unseen = if self.doubletons > 0 {
            singletons * singletons / (2.0 * doubletons)
        } else {
            singletons * (singletons - 1.0) / 2.0
        };
        let remaining_rows = valid_rows.saturating_sub(self.rows) as f64;
        let finite_unseen_cap = remaining_rows * (singletons / self.rows as f64);
        let unseen = chao1_unseen.min(finite_unseen_cap);
        (distinct + unseen).min(valid_rows as f64)
    }

    /// Estimates the total byte length of all distinct non-null values in the complete input.
    ///
    /// Exact when the probe covered every row. Otherwise, combines the observed distinct bytes
    /// with Chao1's unseen-entry count scaled by the smaller of the singleton and distinct mean
    /// lengths. This stays accurate under bimodal length skew in either direction (hot short
    /// constants mixed with long unique payloads, or hot long constants mixed with short tails)
    /// while remaining conservative against single-outlier distortion.
    fn estimated_distinct_bytes(&self, profile: &InputProfile) -> f64 {
        if self.complete {
            return self.distinct_value_bytes as f64;
        }
        let distinct = self.estimated_distinct(profile.valid_rows);
        let unseen = (distinct - self.distinct as f64).max(0.0);
        let distinct_mean = self.distinct_value_bytes as f64 / self.distinct as f64;
        let tail_mean = if self.singletons > 0 {
            (self.singleton_value_bytes as f64 / self.singletons as f64).min(distinct_mean)
        } else {
            distinct_mean
        };
        (self.distinct_value_bytes as f64 + unseen * tail_mean).min(profile.value_bytes as f64)
    }

    /// Estimates the fraction of rows that start a new run of equal values.
    fn run_start_fraction(&self) -> f64 {
        if self.adjacent_pairs == 0 {
            return 1.0;
        }
        (self.adjacent_changes as f64 / self.adjacent_pairs as f64)
            .max(1.0 / f64::from(self.range_size))
    }
}

/// Stratified row ranges selected for a probe within [`MAX_PROBE_BYTES`].
struct ProbeRanges {
    /// Adjacent rows requested per probe range.
    range_size: u32,
    /// Half-open row ranges into the probed array.
    ranges: Vec<(usize, usize)>,
    /// Whether `ranges` covers every row of the array.
    complete: bool,
}

/// Selects the largest power-of-two range size in `[min_range_size, max_range_size]` whose
/// sampled non-null value bytes fit within [`MAX_PROBE_BYTES`].
fn fit_probe_ranges(
    array: &ArrayView<'_, VarBinView>,
    validity: &Mask,
    max_range_size: u32,
    min_range_size: u32,
) -> Option<ProbeRanges> {
    let views = array.views();
    let mut range_size = max_range_size;
    loop {
        if range_size < min_range_size {
            return None;
        }
        let ranges = sample_slices(array.len(), range_size, PROBE_RANGE_COUNT);
        let complete = matches!(ranges.as_slice(), [(0, end)] if *end == array.len());
        let probe_bytes = ranges
            .iter()
            .flat_map(|&(start, end)| start..end)
            .filter(|&index| validity.value(index))
            .map(|index| views[index].len() as usize)
            .sum::<usize>();
        if probe_bytes <= MAX_PROBE_BYTES {
            return Some(ProbeRanges {
                range_size,
                ranges,
                complete,
            });
        }
        let next = range_size / 2;
        if next < min_range_size {
            return None;
        }
        range_size = next;
    }
}

/// Decides whether to build a trial dictionary.
#[derive(Debug, PartialEq, Eq)]
enum Admission {
    /// Builds the trial dictionary.
    Trial,
    /// Rejects Dictionary because it cannot beat the best estimate so far.
    Reject,
    /// Leaves the decision to sampling because the trial would exceed its bounds.
    ///
    /// A dictionary larger than the trial allows can still win with wider codes.
    TooLarge,
}

/// Applies the trial bounds and the cost model.
fn admit_trial(
    profile: &InputProfile,
    sample: &ProbeSample,
    best_so_far: Option<EstimateScore>,
) -> Admission {
    let best_ratio = match best_so_far {
        Some(EstimateScore::FiniteCompression(ratio)) => ratio.max(1.0),
        Some(EstimateScore::ZeroBytes) => return Admission::Reject,
        None => 1.0,
    };
    let distinct = sample.estimated_distinct(profile.valid_rows);
    let distinct_bytes = sample.estimated_distinct_bytes(profile);
    let has_nulls = profile.valid_rows < profile.rows;
    let entries = distinct + f64::from(u8::from(has_nulls));
    let values_ratio = best_ratio.min(MAX_VALUES_RATIO);
    if optimistic_ratio(profile, sample, entries, distinct_bytes, values_ratio) <= best_ratio {
        return Admission::Reject;
    }

    if entries > MAX_DICTIONARY_ENTRIES as f64
        || distinct_bytes > MAX_DICTIONARY_BYTES as f64
        || profile.value_bytes > MAX_DICTIONARY_INPUT_BYTES
        || profile.rows.saturating_mul(TRIAL_CODE_BYTES) > MAX_DICTIONARY_CODE_BYTES
    {
        return Admission::TooLarge;
    }
    Admission::Trial
}

/// Estimates the compression ratio of a dictionary with `entries` values occupying
/// `distinct_bytes` of value payload.
///
/// The model assumes dictionary values compress by `values_ratio`, and that codes compress to their
/// bit width over the runs the probe saw.
fn optimistic_ratio(
    profile: &InputProfile,
    sample: &ProbeSample,
    entries: f64,
    distinct_bytes: f64,
    values_ratio: f64,
) -> f64 {
    let values_bytes = distinct_bytes + entries * size_of::<BinaryView>() as f64;
    let code_bits = entries.max(2.0).log2().ceil();
    let code_bytes = profile.rows as f64 * sample.run_start_fraction() * code_bits / 8.0;
    profile.uncompressed_nbytes as f64 / (values_bytes / values_ratio + code_bytes).max(1.0)
}

/// Builds a dictionary within the trial storage bounds, or returns `None` if it exceeds them.
fn build_candidate(
    array: &ArrayRef,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Option<DictArray>> {
    let constraints = DictConstraints {
        max_bytes: MAX_DICTIONARY_BYTES,
        max_len: MAX_DICTIONARY_ENTRIES,
    };
    dict_encode_by_frequency_with_constraints(array, &constraints, exec_ctx)
}

/// Returns the complete value referenced by a binary view.
fn view_bytes<'a>(array: &'a ArrayView<'a, VarBinView>, view: &'a BinaryView) -> &'a [u8] {
    if view.is_inlined() {
        view.as_inlined().value()
    } else {
        let reference = view.as_view();
        &array.buffer(reference.buffer_index as usize)[reference.as_range()]
    }
}

#[cfg(test)]
mod tests;
