//! Sparse matrix products for a prepared graph. A row is always accumulated
//! in increasing neighbour order, independently of storage and scheduling.

use super::BLOCK;
use crate::Network;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

// Each tile stores both within-tile indices in one u32. Wide tiles give
// more independent tasks at medium sizes (12 row bits, 18 column bits).
// For large graphs, square tiles keep both vector slices at 512 KiB.
#[derive(Clone, Copy, Debug)]
pub(super) enum Shape {
    Wide,
    Square,
}

const SIDE: usize = 1 << 16;
const WIDE_BITS: u32 = 18;

impl Shape {
    fn height(self) -> usize {
        match self {
            Self::Wide => 4 * BLOCK,
            Self::Square => SIDE,
        }
    }

    fn column_bits(self) -> u32 {
        match self {
            Self::Wide => WIDE_BITS,
            Self::Square => 16,
        }
    }

    fn accumulate(self, dst: &mut [f64], src: &[f64], entries: &[u32]) {
        match self {
            Self::Wide => {
                for &e in entries {
                    dst[(e >> WIDE_BITS) as usize] += src[e as usize % (1 << WIDE_BITS)];
                }
            }
            Self::Square => {
                // In full tiles the u16 indices are in range by construction.
                // Expose the extents to the compiler without unsafe indexing.
                if let (Ok(a), Ok(b)) = (
                    <&mut [f64; SIDE]>::try_from(&mut *dst),
                    <&[f64; SIDE]>::try_from(src),
                ) {
                    for &e in entries {
                        a[(e >> 16) as usize] += b[e as u16 as usize];
                    }
                } else {
                    for &e in entries {
                        dst[(e >> 16) as usize] += src[e as u16 as usize];
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
pub(super) enum Matrix {
    Rows {
        offsets: Vec<usize>,
        columns: Vec<u32>,
    },
    Tiles {
        offsets: Vec<usize>,
        entries: Vec<u32>,
        shape: Shape,
    },
}

impl Matrix {
    pub(super) fn rows<N, E>(g: &Network<N, E>) -> Self {
        let mut offsets = Vec::with_capacity(g.node_count() + 1);
        let mut columns = Vec::with_capacity(g.edge_count() * 2);
        offsets.push(0);
        for row in g.rows() {
            columns.extend(row.iter().map(|link| link.node));
            offsets.push(columns.len());
        }
        Self::Rows { offsets, columns }
    }

    pub(super) fn tiles<N, E>(g: &Network<N, E>, shape: Shape) -> Self {
        let n = g.node_count();
        let height = shape.height();
        let bits = shape.column_bits();
        let width = 1usize << bits;
        let stride = n.div_ceil(width);
        let mut offsets = vec![0usize; n.div_ceil(height) * stride + 1];
        for (u, row) in g.rows().enumerate() {
            let start = u / height * stride;
            if stride == 1 {
                offsets[start + 1] += row.len();
            } else {
                for link in row {
                    offsets[start + 1 + link.node as usize / width] += 1;
                }
            }
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        // Count by destination above, then scatter by source below.
        // Undirected adjacency is symmetric and visiting v in order gives
        // exactly the same addition order as the sorted row for u.
        let mut pos = offsets.clone();
        let mut entries = vec![0u32; g.edge_count() * 2];
        for (v, row) in g.rows().enumerate() {
            let column = v / width;
            let source = (v % width) as u32;
            for link in row {
                let u = link.node as usize;
                let slot = &mut pos[u / height * stride + column];
                entries[*slot] = (((u % height) as u32) << bits) | source;
                *slot += 1;
            }
        }
        Self::Tiles {
            offsets,
            entries,
            shape,
        }
    }

    fn block_height(&self) -> usize {
        match self {
            Self::Rows { .. } => 4 * BLOCK,
            Self::Tiles { shape, .. } => shape.height(),
        }
    }

    fn multiply<const SHIFT: bool>(&self, input: &[f64], i: usize, dst: &mut [f64]) {
        let start = i * self.block_height();
        match self {
            Self::Rows { offsets, columns } => {
                for (j, val) in dst.iter_mut().enumerate() {
                    let u = start + j;
                    let mut sum = if SHIFT { input[u] } else { 0. };
                    for &v in &columns[offsets[u]..offsets[u + 1]] {
                        sum += input[v as usize];
                    }
                    *val = sum;
                }
            }
            Self::Tiles {
                offsets,
                entries,
                shape,
            } => {
                let width = 1usize << shape.column_bits();
                let stride = input.len().div_ceil(width);
                if SHIFT {
                    dst.copy_from_slice(&input[start..start + dst.len()]);
                } else {
                    dst.fill(0.);
                }
                for (j, src) in input.chunks(width).enumerate() {
                    let t = i * stride + j;
                    let part = &entries[offsets[t]..offsets[t + 1]];
                    shape.accumulate(dst, src, part);
                }
            }
        }
    }

    // One writer per output tile. Reduction boundaries are independent of
    // the tile size, the execution order and the number of threads.
    pub(super) fn apply<const SHIFT: bool>(
        &self,
        input: &[f64],
        out: &mut [f64],
        partial: &mut [f64],
        scores: Option<&mut [f64]>,
        finish: impl Fn(usize, &mut [f64], Option<&mut [f64]>) -> f64 + Sync,
    ) -> f64 {
        let height = self.block_height();
        let process = |i: usize, dst: &mut [f64], sums: &mut [f64], mut raw: Option<&mut [f64]>| {
            self.multiply::<SHIFT>(input, i, dst);
            for (b, (chunk, sum)) in dst.chunks_mut(BLOCK).zip(sums).enumerate() {
                let k = b * BLOCK;
                let values = raw.as_deref_mut().map(|s| &mut s[k..k + chunk.len()]);
                *sum = finish(i * height + k, chunk, values);
            }
        };
        #[cfg(feature = "parallel")]
        if out.len() >= 16 * BLOCK && rayon::current_num_threads() > 1 {
            let tiles = out
                .par_chunks_mut(height)
                .zip(partial.par_chunks_mut(height / BLOCK))
                .enumerate();
            if let Some(raw) = scores {
                tiles
                    .zip(raw.par_chunks_mut(height))
                    .for_each(|((i, (d, s)), r)| process(i, d, s, Some(r)));
            } else {
                tiles.for_each(|(i, (d, s))| process(i, d, s, None));
            }
            return partial.iter().sum();
        }
        let mut scores = scores;
        for (i, (d, s)) in out
            .chunks_mut(height)
            .zip(partial.chunks_mut(height / BLOCK))
            .enumerate()
        {
            let start = i * height;
            let raw = scores
                .as_deref_mut()
                .map(|r| &mut r[start..start + d.len()]);
            process(i, d, s, raw);
        }
        partial.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::centrality::spectral::{Spectral, spectral};
    use crate::{Generator, generate};

    fn product<const SHIFT: bool>(matrix: &Matrix, x: &[f64]) -> Vec<f64> {
        let mut y = vec![f64::NAN; x.len()];
        for (i, dst) in y.chunks_mut(matrix.block_height()).enumerate() {
            matrix.multiply::<SHIFT>(x, i, dst);
        }
        y
    }

    #[test]
    fn both_tile_shapes_preserve_order_across_column_and_row_boundaries() {
        let n = (1 << WIDE_BITS) + 1_033;
        let points = [
            0,
            1,
            4_095,
            4_096,
            65_535,
            65_536,
            65_537,
            131_071,
            262_143,
            262_144,
            n - 1,
        ];
        let g = Network::from_edges(
            n,
            points
                .iter()
                .enumerate()
                .flat_map(|(i, &u)| points[..i].iter().map(move |&v| (v, u))),
        )
        .unwrap();
        // Non-associative sums distinguish a wrong neighbour order.
        let mut x = vec![0.0; n as usize];
        for (i, &v) in points.iter().enumerate() {
            x[v as usize] = [1e18, 1., -1e18, 2.][i % 4];
        }
        let rows = Matrix::rows(&g);
        for shape in [Shape::Square, Shape::Wide] {
            let tiles = Matrix::tiles(&g, shape);
            assert_eq!(product::<false>(&rows, &x), product::<false>(&tiles, &x));
            assert_eq!(product::<true>(&rows, &x), product::<true>(&tiles, &x));
        }
    }

    #[test]
    fn compact_rows_and_tiles_produce_the_same_scores_and_stopping_step() {
        use std::rc::Rc;
        let g = generate(8_199, Generator::ScaleFree { seed: 499 })
            .unwrap()
            .with_attributes(Rc::new, |u, v| Rc::new((u, v)));
        let mut plan = spectral(&g);
        let all = |p: &Spectral| {
            [
                p.pagerank(0.85, 300, 1e-12).unwrap(),
                p.eigenvector(1000, 1e-10).unwrap(),
                p.katz(0.001, 1., 100, 1e-10).unwrap(),
            ]
        };
        plan.matrix = Matrix::rows(&g);
        let reference = all(&plan);
        for shape in [Shape::Square, Shape::Wide] {
            plan.matrix = Matrix::tiles(&g, shape);
            assert_eq!(all(&plan), reference);
        }
    }
}
