//! Galil–Edmonds primal-dual Blossom maximum-weight matching for general graphs.
//!
//! Follows the structure of Joris van Rantwijk's Python implementation, as distributed in
//! NetworkX. See `LICENSE-THIRD-PARTY`.

use super::*;

// ============================================================================
// 5. General-Graph Maximum-Weight Matching (Edmonds / Galil Primal-Dual Blossom)
// ============================================================================

trait BlossomWeight: Copy + PartialOrd {
    const ZERO: Self;
    const MAX_VAL: Self;
    fn is_zero(self) -> bool;
    fn is_neg(self) -> bool;
    fn is_le_zero(self) -> bool;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn double(self) -> Self;
    fn half(self) -> Self;
    fn max_val(self, rhs: Self) -> Self;
    fn min_val(self, rhs: Self) -> Self;
}

impl BlossomWeight for f64 {
    const ZERO: Self = 0.0;
    const MAX_VAL: Self = f64::INFINITY;

    #[inline]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline]
    fn is_neg(self) -> bool {
        self < 0.0
    }
    #[inline]
    fn is_le_zero(self) -> bool {
        self <= 0.0
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn double(self) -> Self {
        2.0 * self
    }
    #[inline]
    fn half(self) -> Self {
        self * 0.5
    }
    #[inline]
    fn max_val(self, rhs: Self) -> Self {
        self.max(rhs)
    }
    #[inline]
    fn min_val(self, rhs: Self) -> Self {
        self.min(rhs)
    }
}

impl BlossomWeight for i128 {
    const ZERO: Self = 0;
    const MAX_VAL: Self = i128::MAX;

    #[inline]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline]
    fn is_neg(self) -> bool {
        self < 0
    }
    #[inline]
    fn is_le_zero(self) -> bool {
        self <= 0
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn double(self) -> Self {
        self << 1
    }
    #[inline]
    fn half(self) -> Self {
        debug_assert_eq!(self & 1, 0, "odd half-step {self} in integer blossom solver");
        self >> 1
    }
    #[inline]
    fn max_val(self, rhs: Self) -> Self {
        self.max(rhs)
    }
    #[inline]
    fn min_val(self, rhs: Self) -> Self {
        self.min(rhs)
    }
}

struct WeightedBlossomSolver<W: BlossomWeight> {
    n: usize,
    max_cardinality: bool,
    // Edge data: edge k connects endpoint[2*k] and endpoint[2*k + 1] with weights[k].
    endpoint: Vec<usize>,
    weights: Vec<W>,
    // Flat CSR adjacency of half-edges leaving vertex v (endpoint[p] is neighbor, endpoint[p^1] == v).
    adj_offsets: Vec<usize>,
    adj_halfedges: Vec<usize>,
    // Matching state: mate[v] is half-edge p with endpoint[p] == partner (or NONE_USIZE).
    mate: Vec<usize>,
    // Alternating forest labels for vertices (0..n) and non-trivial blossoms (n..2*n).
    label: Vec<u8>,
    labelend: Vec<usize>,
    // Blossom hierarchy.
    inblossom: Vec<usize>,
    blossomparent: Vec<usize>,
    blossomchilds: Vec<Vec<usize>>,
    blossombase: Vec<usize>,
    blossomendps: Vec<Vec<usize>>,
    bestedge: Vec<usize>,
    blossombestedges: Vec<Option<Vec<usize>>>,
    unusedblossoms: Vec<usize>,
    // Dual variables: dualvar[0..n] for vertices, dualvar[n..2*n] for non-trivial blossoms.
    dualvar: Vec<W>,
    // Stage scratch.
    allowedge: Vec<bool>,
    queue: Vec<usize>,
    // Reusable scratch for O(V^3) blossom best-edge merging and leaf/path traversal.
    b2b_edge: Vec<usize>,
    b2b_touched: Vec<usize>,
    leaf_stack: Vec<usize>,
    scan_path: Vec<usize>,
}

impl<W: BlossomWeight> WeightedBlossomSolver<W> {
    fn new(n: usize, edges: &[(u32, u32, W)], max_cardinality: bool) -> Self {
        let m = edges.len();
        let mut endpoint = Vec::with_capacity(2 * m);
        let mut weights = Vec::with_capacity(m);
        let mut counts = vec![0usize; n + 1];
        let mut max_weight = edges.first().map_or(W::ZERO, |e| e.2);

        for &(u, v, w) in edges {
            endpoint.push(u as usize);
            endpoint.push(v as usize);
            weights.push(w);
            counts[u as usize + 1] += 1;
            counts[v as usize + 1] += 1;
            if w > max_weight {
                max_weight = w;
            }
        }
        for i in 1..=n {
            counts[i] += counts[i - 1];
        }
        let mut cursor = counts[..n].to_vec();
        let mut adj_halfedges = vec![0usize; 2 * m];
        for (k, &(u, v, _)) in edges.iter().enumerate() {
            let pu = cursor[u as usize];
            adj_halfedges[pu] = 2 * k + 1; // endpoint[2*k + 1] == v
            cursor[u as usize] = pu + 1;
            let pv = cursor[v as usize];
            adj_halfedges[pv] = 2 * k; // endpoint[2*k] == u
            cursor[v as usize] = pv + 1;
        }

        let mut blossombase = vec![NONE_USIZE; 2 * n];
        for (i, slot) in blossombase.iter_mut().take(n).enumerate() {
            *slot = i;
        }
        let mut dualvar = vec![W::ZERO; 2 * n];
        for slot in dualvar.iter_mut().take(n) {
            *slot = max_weight;
        }

        Self {
            n,
            max_cardinality,
            endpoint,
            weights,
            adj_offsets: counts,
            adj_halfedges,
            mate: vec![NONE_USIZE; n],
            label: vec![0; 2 * n],
            labelend: vec![NONE_USIZE; 2 * n],
            inblossom: (0..n).collect(),
            blossomparent: vec![NONE_USIZE; 2 * n],
            blossomchilds: vec![Vec::new(); 2 * n],
            blossombase,
            blossomendps: vec![Vec::new(); 2 * n],
            bestedge: vec![NONE_USIZE; 2 * n],
            blossombestedges: vec![None; 2 * n],
            unusedblossoms: (n..2 * n).rev().collect(),
            dualvar,
            allowedge: vec![false; m],
            queue: Vec::with_capacity(n),
            b2b_edge: vec![NONE_USIZE; 2 * n],
            b2b_touched: Vec::with_capacity(n),
            leaf_stack: Vec::with_capacity(n),
            scan_path: Vec::with_capacity(n),
        }
    }

    #[inline]
    fn slack(&self, k: usize) -> W {
        let u = self.endpoint[2 * k];
        let v = self.endpoint[2 * k + 1];
        self.dualvar[u]
            .add(self.dualvar[v])
            .sub(self.weights[k].double())
    }

    fn collect_blossom_leaves(&mut self, root: usize, out: &mut Vec<usize>) {
        if root < self.n {
            out.push(root);
            return;
        }
        self.leaf_stack.clear();
        self.leaf_stack.push(root);
        while let Some(b) = self.leaf_stack.pop() {
            if b < self.n {
                out.push(b);
            } else {
                for &c in self.blossomchilds[b].iter().rev() {
                    self.leaf_stack.push(c);
                }
            }
        }
    }

    fn assign_label(&mut self, w: usize, t: u8, p: usize) {
        let b = self.inblossom[w];
        debug_assert!(self.label[w] == 0 && self.label[b] == 0);
        self.label[w] = t;
        self.label[b] = t;
        self.labelend[w] = p;
        self.labelend[b] = p;
        self.bestedge[w] = NONE_USIZE;
        self.bestedge[b] = NONE_USIZE;

        if t == 1 {
            // S-blossom: push all leaf vertices directly to BFS queue without temp Vec.
            if b < self.n {
                self.queue.push(b);
            } else {
                self.leaf_stack.clear();
                self.leaf_stack.push(b);
                while let Some(cur) = self.leaf_stack.pop() {
                    if cur < self.n {
                        self.queue.push(cur);
                    } else {
                        for &c in self.blossomchilds[cur].iter().rev() {
                            self.leaf_stack.push(c);
                        }
                    }
                }
            }
        } else if t == 2 {
            // T-blossom: label the mate of b's base as S.
            let base = self.blossombase[b];
            let mp = self.mate[base];
            debug_assert!(mp != NONE_USIZE);
            self.assign_label(self.endpoint[mp], 1, mp ^ 1);
        }
    }

    fn scan_blossom(&mut self, mut v: usize, mut w: usize) -> usize {
        self.scan_path.clear();
        let mut base = NONE_USIZE;

        while v != NONE_USIZE || w != NONE_USIZE {
            let b = self.inblossom[v];
            if self.label[b] & 4 != 0 {
                base = self.blossombase[b];
                break;
            }
            debug_assert!(self.label[b] == 1);
            self.scan_path.push(b);
            self.label[b] = 5;

            if self.labelend[b] == NONE_USIZE {
                v = NONE_USIZE;
            } else {
                let tv = self.endpoint[self.labelend[b]];
                let tb = self.inblossom[tv];
                debug_assert!(self.label[tb] == 2);
                v = self.endpoint[self.labelend[tb]];
            }

            if w != NONE_USIZE {
                std::mem::swap(&mut v, &mut w);
            }
        }

        for i in 0..self.scan_path.len() {
            let b = self.scan_path[i];
            self.label[b] = 1;
        }
        base
    }

    fn add_blossom(&mut self, base: usize, k: usize) {
        let mut v = self.endpoint[2 * k];
        let mut w = self.endpoint[2 * k + 1];
        let bb = self.inblossom[base];
        let mut bv = self.inblossom[v];
        let mut bw = self.inblossom[w];

        let b = self.unusedblossoms.pop().expect("at most n blossoms exist");
        self.blossombase[b] = base;
        self.blossomparent[b] = NONE_USIZE;
        self.blossomparent[bb] = b;

        let mut path = Vec::new();
        let mut endps = Vec::new();

        while bv != bb {
            self.blossomparent[bv] = b;
            path.push(bv);
            endps.push(self.labelend[bv]);
            debug_assert!(
                self.label[bv] == 2
                    || (self.label[bv] == 1
                        && self.labelend[bv] == self.mate[self.blossombase[bv]])
            );
            v = self.endpoint[self.labelend[bv]];
            bv = self.inblossom[v];
        }
        path.push(bb);
        path.reverse();
        endps.reverse();
        endps.push(2 * k);

        while bw != bb {
            self.blossomparent[bw] = b;
            path.push(bw);
            endps.push(self.labelend[bw] ^ 1);
            debug_assert!(
                self.label[bw] == 2
                    || (self.label[bw] == 1
                        && self.labelend[bw] == self.mate[self.blossombase[bw]])
            );
            w = self.endpoint[self.labelend[bw]];
            bw = self.inblossom[w];
        }

        debug_assert!(self.label[bb] == 1);
        self.label[b] = 1;
        self.labelend[b] = self.labelend[bb];
        self.dualvar[b] = W::ZERO;

        self.blossomchilds[b] = path;
        self.blossomendps[b] = endps;

        // Relabel all vertices inside b; newly S-labeled vertices from former T-subblossoms enter queue.
        let mut leaves = Vec::new();
        self.collect_blossom_leaves(b, &mut leaves);
        for &leaf in &leaves {
            if self.label[self.inblossom[leaf]] == 2 {
                self.queue.push(leaf);
            }
            self.inblossom[leaf] = b;
        }

        // Compute blossombestedges[b] by merging sub-blossom best-edge lists in O(V).
        self.b2b_touched.clear();
        let child_count = self.blossomchilds[b].len();
        for ci in 0..child_count {
            let bv = self.blossomchilds[b][ci];
            let cand_edges: Vec<usize> = if let Some(list) = self.blossombestedges[bv].take() {
                list
            } else {
                let mut sub_leaves = Vec::new();
                self.collect_blossom_leaves(bv, &mut sub_leaves);
                let mut edges_out = Vec::new();
                for leaf in sub_leaves {
                    for &p in
                        &self.adj_halfedges[self.adj_offsets[leaf]..self.adj_offsets[leaf + 1]]
                    {
                        edges_out.push(p >> 1);
                    }
                }
                edges_out
            };

            for edge_k in cand_edges {
                let mut ei = self.endpoint[2 * edge_k];
                let mut ej = self.endpoint[2 * edge_k + 1];
                if self.inblossom[ej] == b {
                    std::mem::swap(&mut ei, &mut ej);
                }
                let bj = self.inblossom[ej];
                if bj != b && self.label[bj] == 1 {
                    let cur = self.b2b_edge[bj];
                    if cur == NONE_USIZE {
                        self.b2b_touched.push(bj);
                        self.b2b_edge[bj] = edge_k;
                    } else if self.slack(edge_k) < self.slack(cur) {
                        self.b2b_edge[bj] = edge_k;
                    }
                }
            }
            self.bestedge[bv] = NONE_USIZE;
        }

        let mut best_list = Vec::with_capacity(self.b2b_touched.len());
        let mut best_k = NONE_USIZE;
        let mut best_slack = W::MAX_VAL;
        for i in 0..self.b2b_touched.len() {
            let bj = self.b2b_touched[i];
            let edge_k = self.b2b_edge[bj];
            self.b2b_edge[bj] = NONE_USIZE;
            best_list.push(edge_k);
            let s = self.slack(edge_k);
            if best_k == NONE_USIZE || s < best_slack {
                best_k = edge_k;
                best_slack = s;
            }
        }
        self.bestedge[b] = best_k;
        self.blossombestedges[b] = Some(best_list);
    }

    fn expand_blossom(&mut self, b: usize, endstage: bool) {
        let children = std::mem::take(&mut self.blossomchilds[b]);
        let endps = std::mem::take(&mut self.blossomendps[b]);

        for &s in &children {
            self.blossomparent[s] = NONE_USIZE;
            if s < self.n {
                self.inblossom[s] = s;
            } else if endstage && self.dualvar[s].is_zero() {
                self.expand_blossom(s, endstage);
            } else {
                let mut leaves = Vec::new();
                self.collect_blossom_leaves(s, &mut leaves);
                for leaf in leaves {
                    self.inblossom[leaf] = s;
                }
            }
        }

        if !endstage && self.label[b] == 2 {
            debug_assert!(self.labelend[b] != NONE_USIZE);
            let entrychild = self.inblossom[self.endpoint[self.labelend[b] ^ 1]];
            let mut j = children
                .iter()
                .position(|&c| c == entrychild)
                .expect("entrychild must be in blossom children");
            let len = children.len();

            let (jstep_is_fwd, endptrick) = if j % 2 == 1 {
                (true, 0usize)
            } else {
                (false, 1usize)
            };

            let mut p = self.labelend[b];
            while j != 0 {
                // Relabel T-subblossom and its matched S-subblossom along the even-length path to base.
                self.label[self.endpoint[p ^ 1]] = 0;
                let edge_idx = if jstep_is_fwd { endps[j] } else { endps[j - 1] };
                self.label[self.endpoint[edge_idx ^ endptrick ^ 1]] = 0;
                self.assign_label(self.endpoint[p ^ 1], 2, p);

                self.allowedge[edge_idx >> 1] = true;
                j = if jstep_is_fwd { (j + 1) % len } else { j - 1 };

                let next_edge_idx = if jstep_is_fwd { endps[j] } else { endps[j - 1] };
                self.allowedge[next_edge_idx >> 1] = true;
                p = next_edge_idx ^ endptrick;
                j = if jstep_is_fwd { (j + 1) % len } else { j - 1 };
            }

            // Label the base sub-blossom T (its external mate is already S).
            let bv = children[0];
            let entry_base = self.endpoint[p ^ 1];
            self.label[entry_base] = 2;
            self.label[bv] = 2;
            self.labelend[entry_base] = p;
            self.labelend[bv] = p;
            self.bestedge[bv] = NONE_USIZE;

            // Remaining sub-blossoms around the other side of the cycle become unlabeled.
            let mut k_idx = if jstep_is_fwd { 1 } else { len - 1 };
            while children[k_idx] != entrychild {
                let bv = children[k_idx];
                if self.label[bv] != 1 {
                    let mut leaves = Vec::new();
                    self.collect_blossom_leaves(bv, &mut leaves);
                    let mut labeled_leaf = NONE_USIZE;
                    for &leaf in &leaves {
                        if self.label[leaf] != 0 {
                            labeled_leaf = leaf;
                            break;
                        }
                    }
                    if labeled_leaf != NONE_USIZE {
                        self.label[labeled_leaf] = 0;
                        let base_v = self.blossombase[bv];
                        if self.mate[base_v] != NONE_USIZE {
                            self.label[self.endpoint[self.mate[base_v]]] = 0;
                        }
                        self.assign_label(labeled_leaf, 2, self.labelend[labeled_leaf]);
                    }
                }
                k_idx = if jstep_is_fwd {
                    (k_idx + 1) % len
                } else {
                    k_idx - 1
                };
            }
        }

        self.label[b] = 0;
        self.labelend[b] = NONE_USIZE;
        self.blossombase[b] = NONE_USIZE;
        self.bestedge[b] = NONE_USIZE;
        self.blossombestedges[b] = None;
        self.unusedblossoms.push(b);
    }

    fn augment_blossom(&mut self, b: usize, v: usize) {
        let mut t = v;
        while self.blossomparent[t] != b {
            t = self.blossomparent[t];
        }
        if t >= self.n {
            self.augment_blossom(t, v);
        }

        let len = self.blossomchilds[b].len();
        let i = self.blossomchilds[b]
            .iter()
            .position(|&c| c == t)
            .expect("subblossom t must be in blossomchilds[b]");

        let (fwd, endptrick) = if i % 2 == 1 {
            (true, 0usize)
        } else {
            (false, 1usize)
        };

        let mut j = i;
        while j != 0 {
            j = if fwd { (j + 1) % len } else { j - 1 };
            let t1 = self.blossomchilds[b][j];
            let p_raw = if fwd {
                self.blossomendps[b][j]
            } else {
                self.blossomendps[b][j - 1]
            };
            let p = p_raw ^ endptrick;
            if t1 >= self.n {
                self.augment_blossom(t1, self.endpoint[p]);
            }
            j = if fwd { (j + 1) % len } else { j - 1 };
            let t2 = self.blossomchilds[b][j];
            if t2 >= self.n {
                self.augment_blossom(t2, self.endpoint[p ^ 1]);
            }
            self.mate[self.endpoint[p]] = p ^ 1;
            self.mate[self.endpoint[p ^ 1]] = p;
        }

        self.blossomchilds[b].rotate_left(i);
        self.blossomendps[b].rotate_left(i);
        self.blossombase[b] = self.blossombase[self.blossomchilds[b][0]];
    }

    fn augment_matching(&mut self, k: usize) {
        let v = self.endpoint[2 * k];
        let w = self.endpoint[2 * k + 1];

        for &(mut s, mut p) in &[(v, 2 * k + 1), (w, 2 * k)] {
            loop {
                let bs = self.inblossom[s];
                debug_assert!(self.label[bs] == 1);
                if bs >= self.n {
                    self.augment_blossom(bs, s);
                }
                self.mate[s] = p;
                if self.labelend[bs] == NONE_USIZE {
                    break;
                }
                let t = self.endpoint[self.labelend[bs]];
                let bt = self.inblossom[t];
                debug_assert!(self.label[bt] == 2);
                s = self.endpoint[self.labelend[bt]];
                let j = self.endpoint[self.labelend[bt] ^ 1];
                if bt >= self.n {
                    self.augment_blossom(bt, j);
                }
                self.mate[j] = self.labelend[bt];
                p = self.labelend[bt] ^ 1;
            }
        }
    }

    fn solve_internal(&mut self) {
        let n = self.n;
        for _stage in 0..n {
            self.label.fill(0);
            self.bestedge.fill(NONE_USIZE);
            for slot in self.blossombestedges.iter_mut().skip(n) {
                *slot = None;
            }
            self.allowedge.fill(false);
            self.queue.clear();

            for v in 0..n {
                if self.mate[v] == NONE_USIZE && self.label[self.inblossom[v]] == 0 {
                    self.assign_label(v, 1, NONE_USIZE);
                }
            }
            if self.queue.is_empty() {
                break;
            }

            let mut augmented = false;
            loop {
                while let Some(v) = self.queue.pop() {
                    if self.label[self.inblossom[v]] != 1 {
                        continue;
                    }
                    let start = self.adj_offsets[v];
                    let end = self.adj_offsets[v + 1];
                    for idx in start..end {
                        let p = self.adj_halfedges[idx];
                        let k = p >> 1;
                        let w = self.endpoint[p];
                        if self.inblossom[v] == self.inblossom[w] {
                            continue;
                        }
                        let mut kslack = W::ZERO;
                        if !self.allowedge[k] {
                            kslack = self.slack(k);
                            if kslack.is_le_zero() {
                                self.allowedge[k] = true;
                            }
                        }
                        if self.allowedge[k] {
                            if self.label[self.inblossom[w]] == 0 {
                                self.assign_label(w, 2, p ^ 1);
                            } else if self.label[self.inblossom[w]] == 1 {
                                let base = self.scan_blossom(v, w);
                                if base != NONE_USIZE {
                                    self.add_blossom(base, k);
                                } else {
                                    self.augment_matching(k);
                                    augmented = true;
                                    break;
                                }
                            } else if self.label[w] == 0 {
                                // w is inside a T-blossom; remember best entry label for expansion.
                                self.label[w] = 2;
                                self.labelend[w] = p ^ 1;
                            }
                        } else if self.label[self.inblossom[w]] == 1 {
                            let b = self.inblossom[v];
                            if self.bestedge[b] == NONE_USIZE
                                || kslack < self.slack(self.bestedge[b])
                            {
                                self.bestedge[b] = k;
                            }
                        } else if self.label[w] == 0
                            && (self.bestedge[w] == NONE_USIZE
                                || kslack < self.slack(self.bestedge[w]))
                        {
                            self.bestedge[w] = k;
                        }
                    }
                    if augmented {
                        break;
                    }
                }

                if augmented {
                    break;
                }

                // Compute minimum primal-dual step `delta`.
                let mut delta_type: i32 = -1;
                let mut delta = W::MAX_VAL;
                let mut delta_edge = NONE_USIZE;
                let mut delta_blossom = NONE_USIZE;

                if !self.max_cardinality {
                    delta_type = 1;
                    delta = self.dualvar[0];
                    for &dv in &self.dualvar[1..n] {
                        if dv < delta {
                            delta = dv;
                        }
                    }
                }

                // Delta2: minimum slack edge from S-vertex to unlabeled vertex.
                for v in 0..n {
                    if self.label[self.inblossom[v]] == 0 && self.bestedge[v] != NONE_USIZE {
                        let d = self.slack(self.bestedge[v]);
                        if delta_type == -1 || d < delta {
                            delta = d;
                            delta_type = 2;
                            delta_edge = self.bestedge[v];
                        }
                    }
                }

                // Delta3: minimum half-slack edge between two distinct top-level S-blossoms.
                for b in 0..2 * n {
                    if self.blossomparent[b] == NONE_USIZE
                        && self.label[b] == 1
                        && self.bestedge[b] != NONE_USIZE
                    {
                        let d = self.slack(self.bestedge[b]).half();
                        if delta_type == -1 || d < delta {
                            delta = d;
                            delta_type = 3;
                            delta_edge = self.bestedge[b];
                        }
                    }
                }

                // Delta4: minimum half-dual of a top-level non-trivial T-blossom.
                for b in n..2 * n {
                    if self.blossombase[b] != NONE_USIZE && self.blossomparent[b] == NONE_USIZE && self.label[b] == 2 {
                        let d = self.dualvar[b].half();
                        if delta_type == -1 || d < delta {
                            delta = d;
                            delta_type = 4;
                            delta_blossom = b;
                        }
                    }
                }

                if delta_type == -1 {
                    debug_assert!(self.max_cardinality);
                    delta_type = 1;
                    delta = self.dualvar[..n]
                        .iter()
                        .copied()
                        .fold(W::MAX_VAL, W::min_val)
                        .max_val(W::ZERO);
                }

                // Apply dual update (clamped against negative numerical drift).
                let step = if delta.is_neg() { W::ZERO } else { delta };
                for v in 0..n {
                    let lbl = self.label[self.inblossom[v]];
                    if lbl == 1 {
                        self.dualvar[v] = self.dualvar[v].sub(step);
                    } else if lbl == 2 {
                        self.dualvar[v] = self.dualvar[v].add(step);
                    }
                }
                let two_step = step.double();
                for b in n..2 * n {
                    if self.blossombase[b] != NONE_USIZE && self.blossomparent[b] == NONE_USIZE {
                        if self.label[b] == 1 {
                            self.dualvar[b] = self.dualvar[b].add(two_step);
                        } else if self.label[b] == 2 {
                            self.dualvar[b] = self.dualvar[b].sub(two_step);
                        }
                    }
                }

                match delta_type {
                    1 => break,
                    2 => {
                        self.allowedge[delta_edge] = true;
                        let mut i = self.endpoint[2 * delta_edge];
                        let j = self.endpoint[2 * delta_edge + 1];
                        if self.label[self.inblossom[i]] == 0 {
                            i = j;
                        }
                        debug_assert!(self.label[self.inblossom[i]] == 1);
                        self.queue.push(i);
                    }
                    3 => {
                        self.allowedge[delta_edge] = true;
                        let i = self.endpoint[2 * delta_edge];
                        debug_assert!(self.label[self.inblossom[i]] == 1);
                        self.queue.push(i);
                    }
                    4 => {
                        self.expand_blossom(delta_blossom, false);
                    }
                    _ => unreachable!(),
                }
            }

            if !augmented {
                break;
            }

            // End of stage: expand top-level S-blossoms with zero dual variable.
            for b in n..2 * n {
                if self.blossomparent[b] == NONE_USIZE
                    && self.blossombase[b] != NONE_USIZE
                    && self.label[b] == 1
                    && self.dualvar[b].is_le_zero()
                {
                    self.expand_blossom(b, true);
                }
            }
        }
    }

    fn solve(mut self) -> Vec<usize> {
        self.solve_internal();
        let n = self.n;
        let mut out_mate = vec![NONE_USIZE; n];
        for v in 0..n {
            if self.mate[v] != NONE_USIZE {
                out_mate[v] = self.endpoint[self.mate[v]];
            }
        }
        out_mate
    }
}

/// Compute an exact maximum-weight matching on an arbitrary (possibly non-bipartite)
/// undirected [`Network`] using Edmonds / Galil's primal-dual Blossom algorithm.
///
/// - `max_cardinality = false`: matches `nx.max_weight_matching(G, maxcardinality=False)`.
/// - `max_cardinality = true`: matches `nx.max_weight_matching(G, maxcardinality=True)`
///   (maximum weight among all maximum-cardinality matchings, including negative weights).
pub fn max_weight_matching<N, E>(
    net: &Network<N, E>,
    mut weight_fn: impl FnMut(&E) -> f64,
    max_cardinality: bool,
) -> Result<(Matching, f64), MatchingError> {
    let n = net.node_count();
    let m = net.edge_count();
    let mut edges = Vec::with_capacity(m);
    for (&(u, v), data) in net.endpoints().iter().zip(net.edges().iter()) {
        let w = weight_fn(data);
        if !w.is_finite() {
            return Err(MatchingError::InvalidWeight);
        }
        if max_cardinality || w > 0.0 {
            edges.push((u, v, w));
        }
    }

    if n < 2 || edges.is_empty() {
        return Ok((
            Matching {
                pairs: Vec::new(),
                mate: vec![None; n],
            },
            0.0,
        ));
    }

    // Use exact i128 dual arithmetic whenever all weights are exact integers
    // safely representable in i128 (eliminates f64 slack loss for |w| >= 2^52).
    const MAX_EXACT_INT_F64: f64 = (1i128 << 100) as f64;
    let all_exact_int = edges
        .iter()
        .all(|&(_, _, w)| w.fract() == 0.0 && w.abs() <= MAX_EXACT_INT_F64);

    let mate_raw = if all_exact_int {
        let int_edges: Vec<(u32, u32, i128)> = edges
            .iter()
            .map(|&(u, v, w)| (u, v, w as i128))
            .collect();
        WeightedBlossomSolver::new(n, &int_edges, max_cardinality).solve()
    } else {
        WeightedBlossomSolver::new(n, &edges, max_cardinality).solve()
    };
    let matching = Matching::from_mate_usize(&mate_raw);
    let total_weight = matching.weight_by(net, |e| weight_fn(e))?;
    Ok((matching, total_weight))
}

#[cfg(test)]
#[path = "tests.rs"]
mod dual_optimality_tests;
