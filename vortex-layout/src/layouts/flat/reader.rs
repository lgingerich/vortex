// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ops::BitAnd;
use std::ops::Range;
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use tracing::trace;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::MaskFuture;
use vortex_array::VortexSessionExecute;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldMask;
use vortex_array::scalar_fn::builtin::boolean::Boolean;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::not::Not;
use vortex_array::serde::SerializedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_expr::ArrayExprExt;
use vortex_expr::BoundExpression;
use vortex_functions::between::Between;
use vortex_functions::like::Like;
use vortex_functions::list_contains::InList;
use vortex_functions::list_contains::ListContains;
use vortex_mask::Mask;
use vortex_session::VortexSession;

use crate::layouts::SharedArrayFuture;
use crate::layouts::flat::FlatLayout;
use crate::reader::LayoutReader;
use crate::reader::RowSplits;
use crate::reader::SplitRange;
use crate::segments::SegmentSource;

/// The threshold of mask density below which we will evaluate the expression only over the
/// selected rows, and above which we evaluate the expression over all rows and then select
/// after.
// TODO(ngates): more experimentation is needed, and this should probably be dynamic based on the
//  actual expression? Perhaps all expressions are given a selection mask to decide for themselves?
const EXPR_EVAL_THRESHOLD: f64 = 0.2;

pub struct FlatReader {
    name: Arc<str>,
    segment_source: Arc<dyn SegmentSource>,
    inner: Arc<FlatReaderInner>,
}

/// The layout and session that evaluations borrow through one per-reader `Arc`. The session,
/// array context and dtype are shared across a file's readers, so cloning them per evaluation
/// would contend on their reference counts across scan threads.
struct FlatReaderInner {
    layout: FlatLayout,
    session: VortexSession,
}

impl FlatReader {
    pub(crate) fn new(
        layout: FlatLayout,
        name: Arc<str>,
        segment_source: Arc<dyn SegmentSource>,
        session: VortexSession,
    ) -> Self {
        Self {
            name,
            segment_source,
            inner: Arc::new(FlatReaderInner { layout, session }),
        }
    }

    /// Register the segment request and return a future that would resolve into the deserialised array.
    fn array_future(&self) -> SharedArrayFuture {
        let row_count = usize::try_from(self.inner.layout.row_count())
            .vortex_expect("row count must fit in usize");

        // We create the segment_fut here to ensure we give the segment reader visibility into
        // how to prioritize this segment, even if the `array` future has already been initialized.
        // This is gross... see the function's TODO for a maybe better solution?
        let segment_fut = self.segment_source.request(self.inner.layout.segment_id());

        let inner = Arc::clone(&self.inner);
        async move {
            let segment = segment_fut.await?;
            let layout = &inner.layout;
            let parts = if let Some(array_tree) = layout.array_tree() {
                // Use the pre-stored flatbuffer from layout metadata combined with segment buffers.
                SerializedArray::from_flatbuffer_and_segment(array_tree.clone(), segment)?
            } else {
                // Parse the flatbuffer from the segment itself.
                SerializedArray::try_from(segment)?
            };
            parts
                .decode(
                    layout.dtype(),
                    row_count,
                    layout.array_ctx(),
                    &inner.session,
                )
                .map_err(Arc::new)
        }
        .boxed()
        .shared()
    }
}

impl LayoutReader for FlatReader {
    fn name(&self) -> &Arc<str> {
        &self.name
    }

    fn dtype(&self) -> &DType {
        self.inner.layout.dtype()
    }

    fn row_count(&self) -> u64 {
        self.inner.layout.row_count()
    }

    fn register_splits(
        &self,
        _field_mask: &[FieldMask],
        split_range: &SplitRange,
        splits: &mut RowSplits,
    ) -> VortexResult<()> {
        split_range.check_bounds(self.inner.layout.row_count())?;
        splits.push(split_range.root_row_range().end);
        Ok(())
    }

    fn pruning_evaluation(
        &self,
        _row_range: &Range<u64>,
        _expr: &BoundExpression,
        mask: Mask,
    ) -> VortexResult<MaskFuture> {
        Ok(MaskFuture::ready(mask))
    }

    fn filter_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<MaskFuture> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();
        let inner = Arc::clone(&self.inner);

        Ok(MaskFuture::new(mask.len(), async move {
            // TODO(ngates): if the mask density is low enough, or if the mask is dense within a range
            //  (as often happens with zone map pruning), then we could slice/filter the array prior
            //  to evaluating the expression.
            let mut array = array.clone().await?;
            let mask = mask.await?;
            let supports_selection_mask = array.supports_selection_mask();

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            let mask_density = mask.density();
            let array_mask = if supports_selection_mask
                && !mask.all_true()
                && (mask_density >= EXPR_EVAL_THRESHOLD || supports_selection_mask_expr(&expr))
            {
                if mask.all_false() {
                    return Ok(mask);
                }
                let array = array.apply_bound(&expr)?;
                let mut ctx = inner
                    .session
                    .create_execution_ctx()
                    .with_selection_mask(mask.clone());
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;

                mask.bitand(&array_mask)
            } else if mask_density < EXPR_EVAL_THRESHOLD {
                // We have the choice to apply the filter or the expression first, we apply the
                // expression first so that it can try pushing down itself and then the filter
                // after this.
                let array = array.apply_bound(&expr)?;
                let array = array.filter(mask.clone())?;
                let mut ctx = inner.session.create_execution_ctx();
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;

                mask.intersect_by_rank(&array_mask)
            } else {
                // Run over the full array, with a simpler bitand at the end.
                let array = array.apply_bound(&expr)?;
                let mut ctx = inner.session.create_execution_ctx();
                let array_mask = array.fill_null(false)?.execute::<Mask>(&mut ctx)?;

                mask.bitand(&array_mask)
            };

            trace!(
                "Flat mask evaluation {} - {} (mask = {}) => {}",
                name,
                expr,
                mask_density,
                array_mask.density(),
            );

            Ok(array_mask)
        }))
    }

    fn projection_evaluation(
        &self,
        row_range: &Range<u64>,
        expr: &BoundExpression,
        mask: MaskFuture,
    ) -> VortexResult<BoxFuture<'static, VortexResult<ArrayRef>>> {
        let row_range = usize::try_from(row_range.start)
            .vortex_expect("Row range begin must fit within FlatLayout size")
            ..usize::try_from(row_range.end)
                .vortex_expect("Row range end must fit within FlatLayout size");
        let name = Arc::clone(&self.name);
        let array = self.array_future();
        let expr = expr.clone();

        Ok(async move {
            trace!("Flat array evaluation {} - {}", name, expr);

            // Wait for the mask first: a chunk without selected rows needs no decode.
            let mask = mask.await?;
            if mask.all_false() {
                return Canonical::try_empty(expr.dtype()).map(IntoArray::into_array);
            }

            let mut array = array.clone().await?;

            // Slice the array based on the row mask.
            if row_range.start > 0 || row_range.end < array.len() {
                array = array.slice(row_range.clone())?;
            }

            // First apply the filter to the array.
            // NOTE(ngates): we *must* filter first before applying the expression, as the
            // expression may depend on the filtered rows being removed e.g.
            //  `CAST(a, u8) WHERE a < 256`
            if !mask.all_true() {
                array = array.filter(mask)?;
            }

            // Evaluate the projection expression.
            array = array.apply_bound(&expr)?;

            Ok(array)
        }
        .boxed())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn is_root_or_literal(expr: &BoundExpression) -> bool {
    match expr {
        BoundExpression::Root { .. } => true,
        BoundExpression::Scalar { scalar_fn, .. } => scalar_fn.is::<Literal>(),
    }
}

fn supports_selection_mask_expr(expr: &BoundExpression) -> bool {
    match expr {
        BoundExpression::Root { .. } => true,
        BoundExpression::Scalar {
            scalar_fn,
            children,
            ..
        } => {
            if scalar_fn.is::<Literal>() {
                true
            } else if scalar_fn.is::<Compare>()
                || scalar_fn.is::<Like>()
                || scalar_fn.is::<Between>()
                || scalar_fn.is::<ListContains>()
                || scalar_fn.is::<InList>()
            {
                children.iter().all(is_root_or_literal)
            } else if scalar_fn.is::<Boolean>() || scalar_fn.is::<Not>() {
                children.iter().all(supports_selection_mask_expr)
            } else {
                false
            }
        }
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use vortex_array::ArrayContext;
    use vortex_array::IntoArray;
    use vortex_array::MaskFuture;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::gt;
    use vortex_expr::lit;
    use vortex_expr::root;
    use vortex_io::runtime::single::block_on;
    use vortex_io::session::RuntimeSessionExt;

    use crate::LayoutStrategy;
    use crate::layouts::flat::writer::FlatLayoutStrategy;
    use crate::segments::TestSegments;
    use crate::sequence::SequenceId;
    use crate::sequence::SequentialArrayStreamExt;
    use crate::test::new_session;

    #[test]
    fn flat_identity() -> VortexResult<()> {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await?;

            assert_eq!(
                format!("{}", layout),
                "vortex.flat(i32?, rows=5, segments=[0])"
            );

            let reader = layout.new_reader("".into(), segments, &session, &Default::default())?;
            let expr = root().bind(reader.dtype())?;
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into()?),
                )?
                .await?;

            assert_arrays_eq!(result, array, &mut ctx);

            Ok(())
        })
    }

    #[test]
    fn flat_expr() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();

            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = gt(root(), lit(3i32)).bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(
                    &(0..layout.row_count()),
                    &expr,
                    MaskFuture::new_true(layout.row_count().try_into().unwrap()),
                )
                .unwrap()
                .await
                .unwrap();

            let expected = BoolArray::from_iter([false, false, false, true, true].map(Some));
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_unaligned_row_mask() {
        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            let mut ctx = session.create_execution_ctx();
            let array_ctx = ArrayContext::empty();
            let segments = Arc::new(TestSegments::default());
            let (ptr, eof) = SequenceId::root().split();
            let array =
                PrimitiveArray::new(buffer![1, 2, 3, 4, 5], Validity::AllValid).into_array();
            let layout = FlatLayoutStrategy::default()
                .write_stream(
                    array_ctx.into(),
                    Arc::<TestSegments>::clone(&segments),
                    array.to_array_stream().sequenced(ptr),
                    eof,
                    &session,
                )
                .await
                .unwrap();

            let reader = layout
                .new_reader("".into(), segments, &session, &Default::default())
                .unwrap();
            let expr = root().bind(reader.dtype()).unwrap();
            let result = reader
                .projection_evaluation(&(2..4), &expr, MaskFuture::new_true(2))
                .unwrap()
                .await
                .unwrap();

            let expected = PrimitiveArray::new(buffer![3i32, 4], Validity::AllValid).into_array();
            assert_arrays_eq!(result, expected, &mut ctx);
        })
    }

    #[test]
    fn flat_filter_evaluation_frse_selection_mask() -> VortexResult<()> {
        use vortex_array::arrays::VarBinArray;
        use vortex_array::dtype::DType;
        use vortex_array::dtype::Nullability;
        use vortex_expr::and;
        use vortex_expr::not_eq;
        use vortex_frse::CodecConfig;
        use vortex_frse::frse_compress;
        use vortex_functions::like::Like;
        use vortex_functions::like::LikeOptions;
        use vortex_mask::Mask;

        block_on(|handle| async {
            let session = new_session().with_handle(handle);
            vortex_frse::initialize(&session);
            let mut ctx = session.create_execution_ctx();

            let n = 200usize;
            let strings: Vec<Option<String>> = (0..n)
                .map(|i| {
                    if i % 13 == 0 {
                        None
                    } else if i % 4 == 0 {
                        Some(format!("https://example.com/google/page/{i:04}"))
                    } else {
                        Some(format!("https://example.com/other/page/{i:04}"))
                    }
                })
                .collect();
            let raw = VarBinArray::from_iter(
                strings.iter().map(|s| s.as_deref()),
                DType::Utf8(Nullability::Nullable),
            )
            .into_array();
            let frse = frse_compress(&raw, CodecConfig::default(), &mut ctx)?;

            let write_flat = |arr: vortex_array::ArrayRef| {
                let session = session.clone();
                async move {
                    let array_ctx = ArrayContext::empty();
                    let segments = Arc::new(TestSegments::default());
                    let (ptr, eof) = SequenceId::root().split();
                    let layout = FlatLayoutStrategy::default()
                        .write_stream(
                            array_ctx.into(),
                            Arc::<TestSegments>::clone(&segments),
                            arr.to_array_stream().sequenced(ptr),
                            eof,
                            &session,
                        )
                        .await?;
                    layout.new_reader("col".into(), segments, &session, &Default::default())
                }
            };

            let frse_reader = write_flat(frse).await?;
            let raw_reader = write_flat(raw).await?;

            let like_expr = vortex_expr::ScalarFnExprExt::new_expr(
                &Like,
                LikeOptions::default(),
                [root(), lit("%google%")],
            );
            let expr = and(
                like_expr,
                not_eq(root(), lit("https://example.com/google/page/0000")),
            )
            .bind(frse_reader.dtype())?;

            for range in [0u64..n as u64, 17u64..183u64] {
                let len = usize::try_from(range.end - range.start).unwrap();
                for mask in [
                    Mask::from_iter((0..len).map(|i| i % 20 == 0)), // sparse (< 0.2)
                    Mask::from_iter((0..len).map(|i| i % 2 == 0)),  // dense (>= 0.2)
                    Mask::new_false(len),
                    Mask::new_true(len),
                ] {
                    let actual = frse_reader
                        .filter_evaluation(&range, &expr, MaskFuture::ready(mask.clone()))?
                        .await?;
                    let expected = raw_reader
                        .filter_evaluation(&range, &expr, MaskFuture::ready(mask))?
                        .await?;
                    assert_eq!(actual, expected);
                }
            }
            Ok(())
        })
    }
}
