use crate::{Neighbor, Network, NetworkError};
use std::ops::Range;

impl<N, E> Network<N, E> {
    /// Multiply the unweighted adjacency matrix by `K` columns at once.
    ///
    /// Each row of `x` contains all `K` values for one node. The same layout is
    /// used for `out`. Row `i` of the result is the sum of the input rows of
    /// the neighbours of `i`. Isolates get zeros. Edge payloads are ignored.
    ///
    /// This sparse matrix product uses the existing adjacency, allocates no
    /// workspace and visits each neighbourhood once in increasing node order.
    /// Adjacent columns can be vectorised without reordering any sum. For a
    /// single column (`K = 1`) this is a matrix–vector product.
    ///
    /// Both slices must have one row per node and `K` must be positive.
    /// A shape error leaves the output untouched. Values follow ordinary
    /// floating-point arithmetic, including infinities and NaNs.
    ///
    /// ```
    /// let g = networky::Network::from_edges(4, [(0, 1), (1, 2)])?;
    /// let x = [[1., 8.], [2., 4.], [3., 2.], [4., 1.]];
    /// let mut y = [[0.; 2]; 4];
    /// g.adjacency_mul_into(&x, &mut y)?;
    /// assert_eq!(y, [[2., 4.], [4., 10.], [2., 4.], [0., 0.]]);
    /// # Ok::<(), networky::NetworkError>(())
    /// ```
    #[inline]
    pub fn adjacency_mul_into<const K: usize>(
        &self,
        x: &[[f64; K]],
        out: &mut [[f64; K]],
    ) -> Result<(), NetworkError> {
        self.write_rows::<K, false>(x, out, |_| 1.)
    }

    /// Weighted form of [`Self::adjacency_mul_into`].
    ///
    /// The function `weight` projects an edge payload to a scalar once per
    /// direction, shared by every column. Signed weights are allowed. There
    /// is no implicit normalisation or diagonal term.
    ///
    /// ```
    /// let g = networky::Network::from_parts(vec![(); 3], [(2, 0, -2.), (1, 0, 0.5)])?;
    /// let mut y = [[0.]; 3];
    /// g.adjacency_mul_by_into(&[[4.], [8.], [3.]], &mut y, |w| *w)?;
    /// assert_eq!(y, [[-2.], [2.], [-8.]]);
    /// # Ok::<(), networky::NetworkError>(())
    /// ```
    #[inline]
    pub fn adjacency_mul_by_into<const K: usize>(
        &self,
        x: &[[f64; K]],
        out: &mut [[f64; K]],
        weight: impl Fn(&E) -> f64,
    ) -> Result<(), NetworkError> {
        self.write_rows::<K, true>(x, out, |link| weight(&self.edges()[link.edge as usize]))
    }

    /// Stream rows of the unweighted product in node order, e.g. to combine
    /// neighbour sums with a node's own value without a second full memory pass.
    /// The input layout and summation order match [`Self::adjacency_mul_into`].
    ///
    /// ```
    /// let g = networky::Network::from_edges(3, [(0, 1), (0, 2)])?;
    /// let x = [[4., 8.], [1., 2.], [3., 4.]];
    /// let mut rows = g.neighbor_sums(&x)?;
    /// assert_eq!(rows.next(), Some([4., 6.]));
    /// assert_eq!(rows.len(), 2);
    /// # Ok::<(), networky::NetworkError>(())
    /// ```
    #[inline]
    pub fn neighbor_sums<const K: usize>(
        &self,
        x: &[[f64; K]],
    ) -> Result<impl ExactSizeIterator<Item = [f64; K]>, NetworkError> {
        Ok(self
            .neighbor_sums_with_degree(x, 0..self.node_count())?
            .map(|(_, sum)| sum))
    }

    /// Stream `(degree, sum)` for a range of output rows. The input still
    /// covers every node because neighbours may lie outside the range.
    ///
    /// The iterator starts at the first requested row in constant time.
    /// This lets workers share one adjacency and write disjoint output
    /// slices. Each sum uses the same order as [`Self::neighbor_sums`].
    ///
    /// ```
    /// let g = networky::Network::from_edges(4, [(0, 1), (0, 2)])?;
    /// let x = [[4., 8.], [1., 2.], [3., 4.], [3., 7.]];
    /// let mut rows = g.neighbor_sums_with_degree(&x, 2..4)?;
    /// assert_eq!(rows.next(), Some((1, [4., 8.])));
    /// assert_eq!(rows.next(), Some((0, [0., 0.])));
    /// # Ok::<(), networky::NetworkError>(())
    /// ```
    #[inline]
    pub fn neighbor_sums_with_degree<const K: usize>(
        &self,
        x: &[[f64; K]],
        nodes: Range<usize>,
    ) -> Result<impl ExactSizeIterator<Item = (usize, [f64; K])>, NetworkError> {
        self.sums::<K, false>(x, nodes, |_| 1.)
    }

    #[inline]
    fn write_rows<const K: usize, const WEIGHTED: bool>(
        &self,
        x: &[[f64; K]],
        out: &mut [[f64; K]],
        weight: impl Fn(&Neighbor) -> f64,
    ) -> Result<(), NetworkError> {
        let sums = self.sums::<K, WEIGHTED>(x, 0..self.node_count(), weight)?;
        if out.len() != self.node_count() {
            return Err(NetworkError::InvalidParameter {
                field: "rows",
                reason: "output length must match the node count",
            });
        }
        for (dst, (_, row)) in out.iter_mut().zip(sums) {
            *dst = row;
        }
        Ok(())
    }

    #[inline]
    fn sums<const K: usize, const WEIGHTED: bool>(
        &self,
        x: &[[f64; K]],
        nodes: Range<usize>,
        weight: impl Fn(&Neighbor) -> f64,
    ) -> Result<impl ExactSizeIterator<Item = (usize, [f64; K])>, NetworkError> {
        if K == 0 {
            return Err(NetworkError::InvalidParameter {
                field: "columns",
                reason: "must be positive",
            });
        }
        if x.len() != self.node_count() {
            return Err(NetworkError::InvalidParameter {
                field: "rows",
                reason: "input length must match the node count",
            });
        }

        if nodes.start > nodes.end || nodes.end > x.len() {
            return Err(NetworkError::InvalidParameter {
                field: "rows",
                reason: "output range must be within the network",
            });
        }
        let t = &self.topology;
        Ok(t.offsets[nodes.start..=nodes.end]
            .windows(2)
            .map(move |offset| {
                let row = &t.neighbors[offset[0]..offset[1]];
                let mut dst = [0.; K];
                if WEIGHTED {
                    for link in row {
                        let w = weight(link);
                        let src = &x[link.node as usize];
                        for j in 0..K {
                            dst[j] += w * src[j];
                        }
                    }
                } else {
                    for link in row {
                        let src = &x[link.node as usize];
                        for j in 0..K {
                            dst[j] += src[j];
                        }
                    }
                }
                (row.len(), dst)
            }))
    }
}
