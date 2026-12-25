//! Dense and sparse-dense kernels shared by the walk metrics. All matrices
//! are row-major. The public size limits bound both scratch space and work.
use crate::centrality::Error;
const PACKED_SQUARE_MIN_K: usize = 24;

// The same sparse-dense product appears in the Taylor polynomial (with
// an identity bias, symmetric output) and the two walk recurrences (with
// dense biases). A panel is reused between every multiply in a solve.
pub(super) struct Adjacency<'a> {
    pub(super) offsets: &'a [usize],
    pub(super) columns: &'a [usize],
}

impl Adjacency<'_> {
    #[inline]
    fn row(&self, i: usize) -> &[usize] {
        &self.columns[self.offsets[i]..self.offsets[i + 1]]
    }

    #[inline]
    fn panel_sum<const W: usize>(&self, i: usize, panel: &[[f64; W]]) -> [f64; W] {
        let mut sum = [0.; W];
        let (pairs, tail) = self.row(i).as_chunks::<2>();
        for &[a, b] in pairs {
            let (a, b) = (&panel[a], &panel[b]);
            for c in 0..W {
                sum[c] += a[c] + b[c];
            }
        }
        for &v in tail {
            let row = &panel[v];
            for c in 0..W {
                sum[c] += row[c];
            }
        }

        sum
    }

    /// For symmetric A, diagonal entry i of exp(A) is the squared norm
    /// of column i of exp(A/2). Evaluate a panel of identity columns at
    /// a time, carrying just two n by W buffers through the entire series.
    pub(super) fn diagonal(
        &self,
        comp: &[usize],
        scores: &mut [f64],
        degree: usize,
    ) -> Result<(), Error> {
        const W: usize = 16;
        let n = comp.len();
        let mut cur = vec![[0.; W]; n];
        let mut next = cur.clone();
        for (panel, nodes) in comp.chunks(W).enumerate() {
            let start = panel * W;
            cur.fill([0.; W]);
            for j in 0..nodes.len() {
                cur[start + j][j] = 1.;
            }
            for p in (1..=degree).rev() {
                let scale = 0.5 / p as f64;
                for (i, dst) in next.iter_mut().enumerate() {
                    let sum = self.panel_sum(i, &cur);
                    for j in 0..W {
                        dst[j] = scale * sum[j];
                    }
                }
                for j in 0..nodes.len() {
                    next[start + j][j] += 1.;
                }
                std::mem::swap(&mut cur, &mut next);
            }
            let mut norm2 = [0.; W];
            for v in &cur {
                for j in 0..W {
                    norm2[j] += v[j] * v[j];
                }
            }
            for (&node, value) in nodes.iter().zip(norm2) {
                if !value.is_finite() {
                    return Err(Error::Overflow);
                }
                scores[node] = value;
            }
        }
        Ok(())
    }

    /// A positive vector x gives rho(A)^2 <= max_i (A^2 x)_i / x_i.
    /// Apply this bound three times on a connected component without
    /// isolates. Integer walk counts through length six fit in u64
    /// (each starting node has at most 511^6 walks).
    pub(super) fn norm_bound(&self) -> f64 {
        let n = self.offsets.len() - 1;
        let mut x = [1u64; super::SUBGRAPH_LIMIT];
        let mut y = [0u64; super::SUBGRAPH_LIMIT];
        let mut mx = 0.0_f64;
        for _ in 0..3 {
            for (i, total) in y[..n].iter_mut().enumerate() {
                *total = self.row(i).iter().map(|&v| x[v]).sum();
            }
            mx = 0.;
            for (i, value) in x[..n].iter_mut().enumerate() {
                let next = self.row(i).iter().map(|&v| y[v]).sum::<u64>();
                mx = mx.max(next as f64 / *value as f64);
                *value = next;
            }
        }
        mx.sqrt() * (1. + 8. * f64::EPSILON)
    }

    pub(super) fn product<const TRIANGULAR: bool>(
        &self,
        src: &[f64],
        dst: &mut [f64],
        bias: &[f64],
        scale: f64,
        pack: &mut Vec<f64>,
    ) {
        let n = self.offsets.len() - 1;
        let panel = if TRIANGULAR {
            n >= 32 && self.columns.len() >= 16 * n
        } else {
            n >= 16 && self.columns.len() >= 6 * n
        };
        if !panel {
            for i in 0..n {
                let col = if TRIANGULAR { i } else { 0 };
                let start = i * n + col;
                let dst = &mut dst[start..(i + 1) * n];
                let neighbor = |v: usize| &src[v * n + col..(v + 1) * n];
                #[inline(always)]
                fn store<const T: bool>(
                    dst: &mut [f64],
                    bias: &[f64],
                    scale: f64,
                    start: usize,
                    sum: impl Fn(usize) -> f64,
                ) {
                    if T {
                        for (j, val) in dst.iter_mut().enumerate() {
                            *val = scale * sum(j);
                        }
                    } else {
                        for (j, (val, add)) in dst.iter_mut().zip(&bias[start..]).enumerate() {
                            *val = scale * sum(j) + *add;
                        }
                    }
                }
                match self.row(i) {
                    [] => store::<TRIANGULAR>(dst, bias, scale, start, |_| 0.),
                    &[a] => {
                        let a = neighbor(a);
                        store::<TRIANGULAR>(dst, bias, scale, start, |j| a[j]);
                    }
                    &[a, b] => {
                        let (a, b) = (neighbor(a), neighbor(b));
                        store::<TRIANGULAR>(dst, bias, scale, start, |j| a[j] + b[j]);
                    }
                    &[a, b, c] => {
                        let (a, b, c) = (neighbor(a), neighbor(b), neighbor(c));
                        store::<TRIANGULAR>(dst, bias, scale, start, |j| a[j] + b[j] + c[j]);
                    }
                    &[a, b, c, d] => {
                        let (a, b, c, d) = (neighbor(a), neighbor(b), neighbor(c), neighbor(d));
                        store::<TRIANGULAR>(dst, bias, scale, start, |j| {
                            (a[j] + b[j]) + (c[j] + d[j])
                        });
                    }
                    row => {
                        dst.fill(0.);
                        let (groups, tail) = row.as_chunks::<4>();
                        for &[a, b, c, d] in groups {
                            let (a, b, c, d) = (neighbor(a), neighbor(b), neighbor(c), neighbor(d));
                            for j in 0..n - col {
                                dst[j] += (a[j] + b[j]) + (c[j] + d[j]);
                            }
                        }
                        for &v in tail {
                            for (y, x) in dst.iter_mut().zip(neighbor(v)) {
                                *y += x;
                            }
                        }
                        if TRIANGULAR {
                            for x in dst {
                                *x *= scale;
                            }
                        } else {
                            for (x, add) in dst.iter_mut().zip(&bias[start..]) {
                                *x = scale * *x + *add;
                            }
                        }
                    }
                }
            }
        } else if n <= 256 {
            self.panels::<16, TRIANGULAR>(src, dst, bias, scale, pack);
        } else {
            self.panels::<8, TRIANGULAR>(src, dst, bias, scale, pack);
        }
        if TRIANGULAR {
            for i in 0..n {
                dst[i * n + i] += 1.;
            }
            mirror_upper_blocked(dst, n);
        }
    }

    // One contiguous panel of W columns fits in 32 KiB at the size limit.
    // The W sums are independent. In the triangular case only output rows
    // touching or above this panel's diagonal need to be evaluated.
    fn panels<const W: usize, const TRIANGULAR: bool>(
        &self,
        src: &[f64],
        dst: &mut [f64],
        bias: &[f64],
        scale: f64,
        pack: &mut Vec<f64>,
    ) {
        let n = self.offsets.len() - 1;
        pack.resize(n * W, 0.);
        let (panel, _) = pack.as_chunks_mut::<W>();
        for col in (0..n).step_by(W) {
            let width = (n - col).min(W);
            for (p, r) in panel.iter_mut().zip(src.chunks_exact(n)) {
                p[..width].copy_from_slice(&r[col..col + width]);
            }
            let rows = if TRIANGULAR { col + width } else { n };
            for i in 0..rows {
                let sum = self.panel_sum(i, panel);
                let start = i * n + col;
                let row = &mut dst[start..start + width];
                if width == W {
                    if TRIANGULAR {
                        for j in 0..W {
                            row[j] = scale * sum[j];
                        }
                    } else {
                        let shift = &bias[start..start + W];
                        for j in 0..W {
                            row[j] = scale * sum[j] + shift[j];
                        }
                    }
                } else if TRIANGULAR {
                    for (x, y) in row.iter_mut().zip(sum) {
                        *x = scale * y;
                    }
                } else {
                    for ((x, y), add) in row.iter_mut().zip(sum).zip(&bias[start..]) {
                        *x = scale * y + *add;
                    }
                }
            }
        }
    }
}

pub(super) fn transpose_blocked(src: &[f64], dst: &mut [f64], n: usize) {
    const B: usize = 32;
    for ii in (0..n).step_by(B) {
        let ie = (ii + B).min(n);
        let rows = ie - ii;
        for jj in (0..n).step_by(B) {
            let je = (jj + B).min(n);
            let cols = je - jj;
            let mut tile = [[0.0_f64; B]; B];
            for r in 0..rows {
                let srow = &src[(ii + r) * n + jj..(ii + r) * n + je];
                for c in 0..cols {
                    tile[c][r] = srow[c];
                }
            }
            for c in 0..cols {
                dst[(jj + c) * n + ii..(jj + c) * n + ie].copy_from_slice(&tile[c][..rows]);
            }
        }
    }
}

fn mirror_upper_blocked(dst: &mut [f64], k: usize) {
    const B: usize = 32;
    for ii in (0..k).step_by(B) {
        let ie = (ii + B).min(k);
        for i in ii..ie {
            for j in (i + 1)..ie {
                dst[j * k + i] = dst[i * k + j];
            }
        }
        for jj in ((ii + B)..k).step_by(B) {
            let je = (jj + B).min(k);
            let mut tile = [[0.0_f64; B]; B];
            let rows = ie - ii;
            let cols = je - jj;
            for r in 0..rows {
                let src_row = &dst[(ii + r) * k + jj..(ii + r) * k + je];
                for c in 0..cols {
                    tile[c][r] = src_row[c];
                }
            }
            for c in 0..cols {
                dst[(jj + c) * k + ii..(jj + c) * k + ie].copy_from_slice(&tile[c][..rows]);
            }
        }
    }
}

// Zero-pad any incomplete panels to keep the arithmetic identical at the boundary.
fn pack_cols<const W: usize>(
    src: &[f64],
    k: usize,
    p0: usize,
    kc: usize,
    col0: usize,
    cols: usize,
    pack: &mut [f64],
) {
    let full = cols / W;
    let rem = cols % W;
    let stride = kc * W;
    for p in 0..kc {
        let row = &src[(p0 + p) * k + col0..(p0 + p) * k + col0 + cols];
        for b in 0..full {
            let off = b * stride + p * W;
            pack[off..off + W].copy_from_slice(&row[b * W..b * W + W]);
        }
        if rem > 0 {
            let off = full * stride + p * W;
            pack[off..off + rem].copy_from_slice(&row[full * W..cols]);
            pack[off + rem..off + W].fill(0.0);
        }
    }
}

#[inline(always)]
fn store_row<const NR: usize>(
    c: &[f64; NR],
    dst: &mut [f64],
    off: usize,
    lim: usize,
    first_k: bool,
) {
    if first_k {
        if lim == NR {
            dst[off..off + NR].copy_from_slice(c);
        } else {
            dst[off..off + lim].copy_from_slice(&c[..lim]);
        }
    } else if lim == NR {
        let d = &mut dst[off..off + NR];
        for j in 0..NR {
            d[j] += c[j];
        }
    } else {
        let d = &mut dst[off..off + lim];
        for j in 0..lim {
            d[j] += c[j];
        }
    }
}

#[inline(always)]
fn outer<const N: usize>(dst: &mut [f64; N], a: f64, b: &[f64; N]) {
    for j in 0..N {
        dst[j] += a * b[j];
    }
}

// Accumulate A^T A in the upper triangle of a symmetric matrix A. Row and
// column panels share storage when M == N. Blocking the reduction keeps
// the active panels small, including when n=512. There is no fast math.
fn blocked_square<const M: usize, const N: usize>(
    src: &[f64],
    dst: &mut [f64],
    n: usize,
    scratch: &mut Vec<f64>,
) -> Result<(), Error> {
    const DEPTH: usize = 128;
    let block = if M == N { 32 } else { 24 };
    let packed = n.next_multiple_of(N) * n.min(DEPTH);
    scratch.resize(packed + if M == N { 0 } else { block * n.min(DEPTH) }, 0.);
    let (b, a) = scratch.split_at_mut(packed);
    for p in (0..n).step_by(DEPTH) {
        let d = (n - p).min(DEPTH);
        pack_cols::<N>(src, n, p, d, 0, n, b);
        for first in (0..n).step_by(block) {
            let count = (n - first).min(block);
            let strip = if M == N {
                &b[first * d..]
            } else {
                pack_cols::<M>(src, n, p, d, first, count, a);
                &*a
            };
            for j in (first..n).step_by(N) {
                let rhs = b[j * d..(j + N) * d].as_chunks::<N>().0;
                let width = (n - j).min(N);
                let end = (first + count).min(j + N);
                for i in (first..end).step_by(M) {
                    let offset = (i - first) * d;
                    let lhs = strip[offset..offset + M * d].as_chunks::<M>().0;
                    // Keep the independent row accumulators in registers. A dynamic
                    // loop over a two-dimensional array spills on AVX2.
                    let [mut a, mut b, mut c, mut d0, mut e, mut f] = [[0.; N]; 6];
                    for (left, right) in lhs.iter().zip(rhs) {
                        let right = *right;
                        outer(&mut a, left[0], &right);
                        outer(&mut b, left[1], &right);
                        outer(&mut c, left[2], &right);
                        outer(&mut d0, left[3], &right);
                        if M == 6 {
                            outer(&mut e, left[4], &right);
                            outer(&mut f, left[5], &right);
                        }
                    }
                    let rows = (n - i).min(M);
                    let pos = i * n + j;
                    store_row(&a, dst, pos, width, p == 0);
                    if rows > 1 {
                        store_row(&b, dst, pos + n, width, p == 0);
                    }
                    if rows > 2 {
                        store_row(&c, dst, pos + 2 * n, width, p == 0);
                    }
                    if rows > 3 {
                        store_row(&d0, dst, pos + 3 * n, width, p == 0);
                    }
                    if rows > 4 {
                        store_row(&e, dst, pos + 4 * n, width, p == 0);
                    }
                    if rows > 5 {
                        store_row(&f, dst, pos + 5 * n, width, p == 0);
                    }
                }
            }
        }
    }
    mirror_upper_blocked(dst, n);
    if dst.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Overflow)
    }
}

pub(super) fn square_sym(
    src: &[f64],
    dst: &mut [f64],
    k: usize,
    pack: &mut Vec<f64>,
) -> Result<(), Error> {
    if k < PACKED_SQUARE_MIN_K {
        return square_sym_small(src, dst, k);
    }
    if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        blocked_square::<6, 8>(src, dst, k, pack)
    } else {
        blocked_square::<4, 4>(src, dst, k, pack)
    }
}

fn square_sym_small(src: &[f64], dst: &mut [f64], k: usize) -> Result<(), Error> {
    let stop = k / 4 * 4;
    for i in (0..stop).step_by(4) {
        let span = k - i;
        let mut rows = dst[i * k..(i + 4) * k].chunks_exact_mut(k);
        let a = &mut rows.next().unwrap()[i..];
        let b = &mut rows.next().unwrap()[i..];
        let c = &mut rows.next().unwrap()[i..];
        let d = &mut rows.next().unwrap()[i..];
        a.fill(0.0);
        b.fill(0.0);
        c.fill(0.0);
        d.fill(0.0);
        for row in src.chunks_exact(k) {
            let r = &row[i..];
            let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
            for j in 0..span {
                let v = r[j];
                a[j] += x * v;
                b[j] += y * v;
                c[j] += z * v;
                d[j] += w * v;
            }
        }
    }
    for i in stop..k {
        let out = &mut dst[i * k + i..(i + 1) * k];
        out.fill(0.0);
        for row in src.chunks_exact(k) {
            let x = row[i];
            for (v, &y) in out.iter_mut().zip(&row[i..]) {
                *v += x * y;
            }
        }
    }
    for i in 0..k {
        for j in i..k {
            let v = dst[i * k + j];
            if !v.is_finite() {
                return Err(Error::Overflow);
            }
            dst[j * k + i] = v;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_product_handles_biases_partial_panels_and_reused_storage() {
        let mut pack = vec![f64::NAN; 4096];
        for (n, radius) in [
            (7usize, 1),
            (12, 4),
            (19, 6),
            (33, 14),
            (71, 3),
            (111, 12),
            (128, 9),
            (257, 10),
            (512, 10),
            (17, 7),
        ] {
            // End each graph with two isolates. Banded rows exercise both
            // boundaries, odd/even lengths and the low-degree special cases.
            let mut offsets = vec![0];
            let mut columns = vec![];
            for i in 0..n {
                if i < n - 2 {
                    columns.extend((0..n - 2).filter(|&j| i != j && i.abs_diff(j) <= radius));
                }
                offsets.push(columns.len());
            }
            let adj = Adjacency {
                offsets: &offsets,
                columns: &columns,
            };
            // Dyadic inputs keep the reference exact under any summation order.
            let src: Vec<_> = (0..n * n).map(|p| ((p * 19) % 103) as f64 / 16.).collect();
            let bias: Vec<_> = (0..n * n).map(|p| ((p * 13) % 47) as f64 / 4.).collect();
            let mut full = vec![f64::NAN; n * n];
            let mut sym = full.clone();
            adj.product::<false>(&src, &mut full, &bias, 0.125, &mut pack);
            adj.product::<true>(&src, &mut sym, &[], 0.125, &mut pack);
            for i in 0..n {
                for j in 0..n {
                    let sum: f64 = columns[offsets[i]..offsets[i + 1]]
                        .iter()
                        .map(|k| src[k * n + j])
                        .sum();
                    assert_eq!(full[i * n + j], bias[i * n + j] + 0.125 * sum);
                    if j >= i {
                        assert_eq!(sym[i * n + j], f64::from(i == j) + 0.125 * sum);
                        assert_eq!(sym[j * n + i], sym[i * n + j]);
                    }
                }
            }
        }
    }

    fn ref_square(src: &[f64], k: usize) -> Vec<f64> {
        let mut out = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += src[i * k + p] * src[p * k + j];
                }
                out[i * k + j] = sum;
            }
        }
        out
    }

    #[test]
    fn square_sym_matches_reference_across_sizes_and_tails() {
        let mut pack = Vec::new();
        for k in [
            1usize, 2, 3, 4, 5, 7, 8, 15, 16, 23, 24, 25, 29, 31, 32, 33, 48, 63, 64, 65, 96, 127,
            128, 129, 137, 192,
        ] {
            let mut src = vec![0.0; k * k];
            for i in 0..k {
                src[i * k + i] = 1.0 + (i as f64 + 1.0) / (k as f64 * 4.0);
                for j in (i + 1)..k {
                    let v = (((i * 13 + j * 29 + 7) % 97) as f64) / (97.0 * k as f64);
                    src[i * k + j] = v;
                    src[j * k + i] = v;
                }
            }
            let expected = ref_square(&src, k);
            let mut actual = vec![f64::NAN; k * k];
            square_sym(&src, &mut actual, k, &mut pack).unwrap();
            // The two register layouts must accumulate every dot product in
            // the same order, including across reduction blocks.
            if k >= PACKED_SQUARE_MIN_K {
                let mut other = vec![f64::NAN; k * k];
                blocked_square::<4, 4>(&src, &mut other, k, &mut pack).unwrap();
                assert_eq!(actual, other);
                blocked_square::<6, 8>(&src, &mut other, k, &mut pack).unwrap();
                assert_eq!(actual, other);
            }
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(actual[i * k + j], actual[j * k + i], "asymmetry k={k}");
                    let a = actual[i * k + j];
                    let e = expected[i * k + j];
                    let diff = (a - e).abs();
                    assert!(
                        diff <= 1e-13 * e.abs().max(1.0),
                        "k={k} ({i},{j}): actual={a:.16e}, expected={e:.16e}, diff={diff:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn square_sym_detects_overflow_and_nonfinite() {
        let mut pack = Vec::new();
        for k in [5usize, 24, 37, 64] {
            let src = vec![1.0e200; k * k];
            let mut dst = vec![0.0; k * k];
            assert_eq!(
                square_sym(&src, &mut dst, k, &mut pack),
                Err(Error::Overflow)
            );

            let mut nan_src = vec![0.0; k * k];
            nan_src[0] = f64::NAN;
            assert_eq!(
                square_sym(&nan_src, &mut dst, k, &mut pack),
                Err(Error::Overflow)
            );

            let mut inf_src = vec![0.0; k * k];
            inf_src[(k - 1) * k + (k - 1)] = f64::INFINITY;
            assert_eq!(
                square_sym(&inf_src, &mut dst, k, &mut pack),
                Err(Error::Overflow)
            );
        }
    }
}
