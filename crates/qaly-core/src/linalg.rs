//! Dense linear algebra, compensated summation, online moments, and special statistical
//! functions in pure base Rust (`f64`).
//!
//! Implements the numerical stability primitives specified in Section 1.1 of `docs/MATH_SPEC.md`:
//! - Row-major dense [`Matrix`] with partial-pivoting LU factorization/solve/inversion,
//!   Cholesky decomposition/solve, Householder QR decomposition, and symmetric Jacobi
//!   eigendecomposition.
//! - [`NeumaierSum`] compensated summation and [`WelfordAccumulator`] online variance (`n - 1`).
//! - Log-sum-exp, Cody (1969) `erfc`/`erfcx`, standard normal PDF/CDF/SF/inverse CDF (AS 241),
//!   extreme-tail log-CDF and inverse Mills ratios (Laplace CF + `erfcx`), Lanczos `ln_gamma`,
//!   regularized incomplete Gamma/Beta, chi-square / Student-t / F tail probabilities, and
//!   Hyndman–Fan Type 7 quantiles.

use crate::error::{QalyError, QalyResult};

const SINGULAR_PIVOT_TOL: f64 = 1e-14;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const SQRT_HALF_PI: f64 = 1.253_314_137_315_500_3;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Dense row-major matrix of IEEE-754 `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows x cols` matrix filled with `0.0`.
    pub fn zeros(rows: usize, cols: usize) -> QalyResult<Self> {
        let len = rows.checked_mul(cols).ok_or(QalyError::InvalidParameter {
            name: "dimensions",
            detail: "rows * cols overflowed usize".to_string(),
        })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Creates a `n x n` identity matrix.
    pub fn identity(n: usize) -> QalyResult<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Constructs a matrix from a flat row-major vector, verifying exact length and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> QalyResult<Self> {
        let expected = rows.checked_mul(cols).ok_or(QalyError::InvalidParameter {
            name: "dimensions",
            detail: "rows * cols overflowed usize".to_string(),
        })?;
        if data.len() != expected {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::from_row_major",
                expected: format!("{rows} x {cols} = {expected}"),
                actual: data.len().to_string(),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(QalyError::NonFiniteValue {
                context: "Matrix::from_row_major",
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns the number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns an immutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable slice of the underlying row-major storage.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns element `(row, col)` with bounds checking.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> QalyResult<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::get",
                expected: format!("row < {}, col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets element `(row, col)` with bounds and finiteness checking.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> QalyResult<()> {
        if row >= self.rows || col >= self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::set",
                expected: format!("row < {}, col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        if !value.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "Matrix::set",
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns an immutable view of row `row`.
    #[inline]
    pub fn row(&self, row: usize) -> QalyResult<&[f64]> {
        if row >= self.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::row",
                expected: format!("row < {}", self.rows),
                actual: row.to_string(),
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Returns the transpose `self^T` using cache-blocked 16x16 tiles for large matrices.
    pub fn transpose(&self) -> QalyResult<Self> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        const TILE: usize = 16;
        if self.rows * self.cols < 4_096 {
            for r in 0..self.rows {
                let row_off = r * self.cols;
                for c in 0..self.cols {
                    out.data[c * self.rows + r] = self.data[row_off + c];
                }
            }
            return Ok(out);
        }
        let mut r0 = 0;
        while r0 < self.rows {
            let r_end = (r0 + TILE).min(self.rows);
            let mut c0 = 0;
            while c0 < self.cols {
                let c_end = (c0 + TILE).min(self.cols);
                for r in r0..r_end {
                    let row_off = r * self.cols;
                    for c in c0..c_end {
                        out.data[c * self.rows + r] = self.data[row_off + c];
                    }
                }
                c0 += TILE;
            }
            r0 += TILE;
        }
        Ok(out)
    }

    /// Computes matrix-vector product `self * v` into a pre-allocated output slice `out`
    /// using 4x-unrolled inner products (zero heap allocations).
    pub fn matvec_into(&self, v: &[f64], out: &mut [f64]) -> QalyResult<()> {
        if v.len() != self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matvec_into(v)",
                expected: self.cols.to_string(),
                actual: v.len().to_string(),
            });
        }
        if out.len() != self.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matvec_into(out)",
                expected: self.rows.to_string(),
                actual: out.len().to_string(),
            });
        }
        for (r, dst) in out.iter_mut().enumerate() {
            let row_slice = &self.data[r * self.cols..(r + 1) * self.cols];
            *dst = dot_unrolled4(row_slice, v);
        }
        Ok(())
    }

    /// Computes matrix-vector product `self * v`.
    pub fn matvec(&self, v: &[f64]) -> QalyResult<Vec<f64>> {
        if v.len() != self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matvec",
                expected: self.cols.to_string(),
                actual: v.len().to_string(),
            });
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row_slice = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut acc = NeumaierSum::new();
            for (a, b) in row_slice.iter().zip(v.iter()) {
                acc.add(a * b);
            }
            out.push(acc.total());
        }
        Ok(out)
    }

    /// Computes matrix-matrix product `self * rhs` into a pre-allocated output matrix
    /// using cache-blocked/tiled `i-k-j` loops (`32 x 32 x 64`) and 4x-unrolled row AXPY kernels.
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> QalyResult<()> {
        if self.cols != rhs.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matmul_into(rhs)",
                expected: format!("rhs.rows == {}", self.cols),
                actual: rhs.rows.to_string(),
            });
        }
        if out.rows != self.rows || out.cols != rhs.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matmul_into(out)",
                expected: format!("{} x {}", self.rows, rhs.cols),
                actual: format!("{} x {}", out.rows, out.cols),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        out.data.fill(0.0);

        if m * k_dim * n < 4_096 {
            for i in 0..m {
                let out_row = &mut out.data[i * n..(i + 1) * n];
                for k in 0..k_dim {
                    let aik = self.data[i * k_dim + k];
                    if aik == 0.0 {
                        continue;
                    }
                    let rhs_row = &rhs.data[k * n..(k + 1) * n];
                    axpy_unrolled4(aik, rhs_row, out_row);
                }
            }
            return Ok(());
        }

        // L1-resident cache blocking (32 x 32 x 64 => RHS tile = 16 KB, out tile = 16 KB).
        const BM: usize = 32;
        const BK: usize = 32;
        const BN: usize = 64;
        let mut i0 = 0;
        while i0 < m {
            let i_end = (i0 + BM).min(m);
            let mut k0 = 0;
            while k0 < k_dim {
                let k_end = (k0 + BK).min(k_dim);
                let mut j0 = 0;
                while j0 < n {
                    let j_end = (j0 + BN).min(n);
                    for i in i0..i_end {
                        let out_tile = &mut out.data[i * n + j0..i * n + j_end];
                        let a_row_off = i * k_dim;
                        for k in k0..k_end {
                            let aik = self.data[a_row_off + k];
                            if aik == 0.0 {
                                continue;
                            }
                            let rhs_tile = &rhs.data[k * n + j0..k * n + j_end];
                            axpy_unrolled4(aik, rhs_tile, out_tile);
                        }
                    }
                    j0 += BN;
                }
                k0 += BK;
            }
            i0 += BM;
        }
        Ok(())
    }

    /// Computes matrix-matrix product `self * rhs` with cache-blocked/tiled 4x-unrolled row AXPY kernels.
    pub fn matmul(&self, rhs: &Self) -> QalyResult<Self> {
        if self.cols != rhs.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::matmul",
                expected: format!("rhs.rows == {}", self.cols),
                actual: rhs.rows.to_string(),
            });
        }
        let mut out = Self::zeros(self.rows, rhs.cols)?;
        self.matmul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Scales every entry of the matrix by a finite scalar `alpha`.
    pub fn scale(&self, alpha: f64) -> QalyResult<Self> {
        if !alpha.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "Matrix::scale",
            });
        }
        let data = self.data.iter().map(|&v| v * alpha).collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Computes in-place Doolittle LU decomposition with partial pivoting, returning `(lu, perm)`.
    fn lu_decompose(&self, context: &'static str) -> QalyResult<(Vec<f64>, Vec<usize>)> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(QalyError::DimensionMismatch {
                context,
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        let mut lu = self.data.clone();
        let mut perm: Vec<usize> = (0..n).collect();

        // Precompute matrix infinity norm scale for relative singularity threshold.
        let mut max_entry = 0.0_f64;
        for &v in &lu {
            if !v.is_finite() {
                return Err(QalyError::NonFiniteValue { context });
            }
            let av = v.abs();
            if av > max_entry {
                max_entry = av;
            }
        }
        if max_entry == 0.0 {
            return Err(QalyError::SingularMatrix {
                context,
                pivot_index: 0,
                pivot_value: 0.0,
            });
        }

        let mut max_diag = 0.0_f64;
        for k in 0..n {
            // Find largest pivot in column k at or below row k.
            let mut pivot_row = k;
            let mut pivot_abs = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let candidate = lu[i * n + k].abs();
                if candidate > pivot_abs {
                    pivot_abs = candidate;
                    pivot_row = i;
                }
            }

            if pivot_abs > max_diag {
                max_diag = pivot_abs;
            }
            let threshold = SINGULAR_PIVOT_TOL * max_diag.max(max_entry);
            if !pivot_abs.is_finite() || pivot_abs <= threshold {
                return Err(QalyError::SingularMatrix {
                    context,
                    pivot_index: k,
                    pivot_value: lu[pivot_row * n + k],
                });
            }

            if pivot_row != k {
                perm.swap(k, pivot_row);
                for j in 0..n {
                    lu.swap(k * n + j, pivot_row * n + j);
                }
            }

            let pivot = lu[k * n + k];
            let (top_rows, bottom_rows) = lu.split_at_mut((k + 1) * n);
            let pivot_tail = &top_rows[k * n + (k + 1)..(k + 1) * n];
            for row_i in bottom_rows.chunks_exact_mut(n) {
                let factor = row_i[k] / pivot;
                row_i[k] = factor;
                axpy_unrolled4(-factor, pivot_tail, &mut row_i[(k + 1)..n]);
            }
        }

        // Verify final U diagonal ratio.
        let mut u_max = 0.0_f64;
        for k in 0..n {
            let av = lu[k * n + k].abs();
            if av > u_max {
                u_max = av;
            }
        }
        for k in 0..n {
            let av = lu[k * n + k].abs();
            if !av.is_finite() || av <= SINGULAR_PIVOT_TOL * u_max {
                return Err(QalyError::SingularMatrix {
                    context,
                    pivot_index: k,
                    pivot_value: lu[k * n + k],
                });
            }
        }

        Ok((lu, perm))
    }

    /// Back-solves `P A x = P b` into pre-allocated `x` given factorized `(lu, perm)`.
    fn lu_solve_into_with_factors(
        n: usize,
        lu: &[f64],
        perm: &[usize],
        b: &[f64],
        x: &mut [f64],
        context: &'static str,
    ) -> QalyResult<()> {
        // Forward substitution: L y = P b (unit lower diagonal).
        for i in 0..n {
            let bi = b[perm[i]];
            if !bi.is_finite() {
                return Err(QalyError::NonFiniteValue { context });
            }
            let mut acc = NeumaierSum::new();
            acc.add(bi);
            for j in 0..i {
                acc.add(-lu[i * n + j] * x[j]);
            }
            x[i] = acc.total();
        }
        // Backward substitution: U x = y.
        for i in (0..n).rev() {
            let mut acc = NeumaierSum::new();
            acc.add(x[i]);
            for j in (i + 1)..n {
                acc.add(-lu[i * n + j] * x[j]);
            }
            let val = acc.total() / lu[i * n + i];
            if !val.is_finite() {
                return Err(QalyError::NonFiniteValue { context });
            }
            x[i] = val;
        }
        Ok(())
    }

    /// Back-solves `P A x = P b` given factorized `(lu, perm)`.
    fn lu_solve_with_factors(
        n: usize,
        lu: &[f64],
        perm: &[usize],
        b: &[f64],
        context: &'static str,
    ) -> QalyResult<Vec<f64>> {
        let mut x = vec![0.0; n];
        Self::lu_solve_into_with_factors(n, lu, perm, b, &mut x, context)?;
        Ok(x)
    }

    /// Solves the square linear system `A x = b` via LU factorization with partial pivoting.
    pub fn solve_lu(&self, b: &[f64]) -> QalyResult<Vec<f64>> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::solve_lu",
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        if b.len() != self.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::solve_lu",
                expected: self.rows.to_string(),
                actual: b.len().to_string(),
            });
        }
        let (lu, perm) = self.lu_decompose("Matrix::solve_lu")?;
        Self::lu_solve_with_factors(self.rows, &lu, &perm, b, "Matrix::solve_lu")
    }

    /// Inverts a square matrix via partial-pivoting LU factorization with workspace reuse.
    pub fn invert_lu(&self) -> QalyResult<Self> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::invert_lu",
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        let (lu, perm) = self.lu_decompose("Matrix::invert_lu")?;
        let mut inv = Self::zeros(n, n)?;
        let mut e = vec![0.0; n];
        let mut x = vec![0.0; n];
        for col in 0..n {
            e[col] = 1.0;
            Self::lu_solve_into_with_factors(n, &lu, &perm, &e, &mut x, "Matrix::invert_lu")?;
            e[col] = 0.0;
            for row in 0..n {
                inv.data[row * n + col] = x[row];
            }
        }
        Ok(inv)
    }

    /// Computes the lower-triangular Cholesky factor `L` such that `A = L L^T`.
    pub fn cholesky(&self) -> QalyResult<Self> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::cholesky",
                expected: "non-empty square symmetric matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        let mut l = Self::zeros(n, n)?;
        for i in 0..n {
            for j in 0..=i {
                let mut acc = NeumaierSum::new();
                for k in 0..j {
                    acc.add(l.data[i * n + k] * l.data[j * n + k]);
                }
                let a_ij = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                if i == j {
                    let diag = a_ij - acc.total();
                    if !diag.is_finite() || diag <= 0.0 {
                        return Err(QalyError::NonPositiveDefinite {
                            context: "Matrix::cholesky",
                            index: i,
                        });
                    }
                    l.data[i * n + i] = diag.sqrt();
                } else {
                    let val = (a_ij - acc.total()) / l.data[j * n + j];
                    if !val.is_finite() {
                        return Err(QalyError::NonFiniteValue {
                            context: "Matrix::cholesky",
                        });
                    }
                    l.data[i * n + j] = val;
                }
            }
        }
        Ok(l)
    }

    /// Solves the symmetric positive-definite linear system `A x = b` via Cholesky `L L^T x = b`.
    pub fn solve_cholesky(&self, b: &[f64]) -> QalyResult<Vec<f64>> {
        if b.len() != self.rows {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::solve_cholesky",
                expected: self.rows.to_string(),
                actual: b.len().to_string(),
            });
        }
        let n = self.rows;
        if b.iter().any(|v| !v.is_finite()) {
            return Err(QalyError::NonFiniteValue {
                context: "Matrix::solve_cholesky(b)",
            });
        }
        let l = self.cholesky()?;
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut acc = NeumaierSum::new();
            acc.add(b[i]);
            for j in 0..i {
                acc.add(-l.data[i * n + j] * y[j]);
            }
            let yi = acc.total() / l.data[i * n + i];
            if !yi.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "Matrix::solve_cholesky(y)",
                });
            }
            y[i] = yi;
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut acc = NeumaierSum::new();
            acc.add(y[i]);
            for j in (i + 1)..n {
                acc.add(-l.data[j * n + i] * x[j]);
            }
            let xi = acc.total() / l.data[i * n + i];
            if !xi.is_finite() {
                return Err(QalyError::NonFiniteValue {
                    context: "Matrix::solve_cholesky(x)",
                });
            }
            x[i] = xi;
        }
        Ok(x)
    }

    /// Computes thin Householder QR factorization `A = Q R` for `m >= n` (`Q: m x n`, `R: n x n`)
    /// using `O(m n)` workspace (backward reflector accumulation without forming an `m x m` matrix).
    pub fn qr_householder(&self) -> QalyResult<(Self, Self)> {
        if self.rows == 0 || self.cols == 0 || self.rows < self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::qr_householder",
                expected: "rows >= cols > 0".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        let m = self.rows;
        let n = self.cols;
        let mut r_work = self.data.clone();
        let mut betas = vec![0.0_f64; n];
        let mut v_store = vec![0.0_f64; m * n];

        for k in 0..n {
            let mut max_abs = 0.0_f64;
            for i in k..m {
                let av = r_work[i * n + k].abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                continue;
            }
            let mut norm_sq = 0.0_f64;
            for i in k..m {
                let s = r_work[i * n + k] / max_abs;
                norm_sq += s * s;
            }
            let norm_x = max_abs * norm_sq.sqrt();
            let x0 = r_work[k * n + k];
            let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };

            let v_col = &mut v_store[k * m..(k + 1) * m];
            v_col[k] = x0 - alpha;
            for i in (k + 1)..m {
                v_col[i] = r_work[i * n + k];
            }
            let v_slice = &v_col[k..m];
            let v_norm_sq = dot_unrolled4(v_slice, v_slice);
            if v_norm_sq == 0.0 || !v_norm_sq.is_finite() {
                continue;
            }
            let beta = 2.0 / v_norm_sq;
            betas[k] = beta;

            // Apply H_k = I - beta v v^T from the left to R[k..m, k..n]
            for j in k..n {
                let mut dot_vj = 0.0;
                for i in k..m {
                    dot_vj += v_col[i] * r_work[i * n + j];
                }
                let scale = beta * dot_vj;
                for i in k..m {
                    r_work[i * n + j] -= scale * v_col[i];
                }
            }
        }

        // Accumulate thin Q = H_0 H_1 ... H_{n-1} [I_n; 0] backward in O(m n^2) flops, O(m n) memory.
        let mut q_thin = Self::zeros(m, n)?;
        for i in 0..n {
            q_thin.data[i * n + i] = 1.0;
        }
        for k in (0..n).rev() {
            let beta = betas[k];
            if beta == 0.0 {
                continue;
            }
            let v_col = &v_store[k * m..(k + 1) * m];
            for j in k..n {
                let mut dot_vq = 0.0;
                for i in k..m {
                    dot_vq += v_col[i] * q_thin.data[i * n + j];
                }
                let scale = beta * dot_vq;
                for i in k..m {
                    q_thin.data[i * n + j] -= scale * v_col[i];
                }
            }
        }

        let mut r_mat = Self::zeros(n, n)?;
        for i in 0..n {
            for j in i..n {
                r_mat.data[i * n + j] = r_work[i * n + j];
            }
        }
        Ok((q_thin, r_mat))
    }

    /// Computes all eigenvalues (ascending) and orthonormal eigenvectors (columns) of a real
    /// symmetric matrix via cyclic Jacobi rotations to `1e-13` precision.
    pub fn symmetric_eigen_jacobi(&self) -> QalyResult<(Vec<f64>, Self)> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::symmetric_eigen_jacobi",
                expected: "non-empty square symmetric matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        let mut a = vec![0.0; n * n];
        let mut scale = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let raw_ij = self.data[i * n + j];
                let raw_ji = self.data[j * n + i];
                if !raw_ij.is_finite() || !raw_ji.is_finite() {
                    return Err(QalyError::NonFiniteValue {
                        context: "Matrix::symmetric_eigen_jacobi",
                    });
                }
                let val = 0.5 * (raw_ij + raw_ji);
                a[i * n + j] = val;
                let av = val.abs();
                if av > scale {
                    scale = av;
                }
            }
        }
        let mut v = Self::identity(n)?;
        let max_sweeps = 100 * n * n + 100;
        let tol = 1e-14 * scale;
        let mut converged = false;
        let mut final_max_off = 0.0_f64;

        for _ in 0..max_sweeps {
            // Find largest off-diagonal entry.
            let mut p = 0;
            let mut q = 0;
            let mut max_off = 0.0_f64;
            for i in 0..n {
                for j in (i + 1)..n {
                    let val = a[i * n + j].abs();
                    if val > max_off {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            final_max_off = max_off;
            if max_off <= tol {
                converged = true;
                break;
            }
            let app = a[p * n + p];
            let aqq = a[q * n + q];
            let apq = a[p * n + q];
            let tau = (aqq - app) / (2.0 * apq);
            let hypot_tau = tau.hypot(1.0);
            let t = if tau >= 0.0 {
                1.0 / (tau + hypot_tau)
            } else {
                -1.0 / (-tau + hypot_tau)
            };
            let c = 1.0 / t.hypot(1.0);
            let s = t * c;

            a[p * n + p] = app - t * apq;
            a[q * n + q] = aqq + t * apq;
            a[p * n + q] = 0.0;
            a[q * n + p] = 0.0;

            for k in 0..n {
                if k != p && k != q {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
            }
            for k in 0..n {
                let vkp = v.data[k * n + p];
                let vkq = v.data[k * n + q];
                v.data[k * n + p] = c * vkp - s * vkq;
                v.data[k * n + q] = s * vkp + c * vkq;
            }
        }
        if !converged {
            return Err(QalyError::ConvergenceFailure {
                algorithm: "Matrix::symmetric_eigen_jacobi",
                iterations: max_sweeps,
                metric: final_max_off,
            });
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            a[i * n + i]
                .partial_cmp(&a[j * n + j])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut evals = Vec::with_capacity(n);
        let mut evecs = Self::zeros(n, n)?;
        for (new_col, &old_col) in order.iter().enumerate() {
            evals.push(a[old_col * n + old_col]);
            for row in 0..n {
                evecs.data[row * n + new_col] = v.data[row * n + old_col];
            }
        }
        Ok((evals, evecs))
    }

    /// Estimates the 1-norm condition number `||A||_1 * ||A^{-1}||_1` given `A` and `A^{-1}`.
    pub fn condition_number_1(&self, inverse: &Self) -> QalyResult<f64> {
        if self.rows != self.cols || inverse.rows != self.rows || inverse.cols != self.cols {
            return Err(QalyError::DimensionMismatch {
                context: "Matrix::condition_number_1",
                expected: format!("square {} x {}", self.rows, self.rows),
                actual: format!("{} x {}", inverse.rows, inverse.cols),
            });
        }
        let norm_a = self.norm_1();
        let norm_inv = inverse.norm_1();
        Ok(norm_a * norm_inv)
    }

    /// Computes the matrix 1-norm (maximum absolute column sum).
    pub fn norm_1(&self) -> f64 {
        let mut max_col = 0.0_f64;
        for c in 0..self.cols {
            let mut acc = NeumaierSum::new();
            for r in 0..self.rows {
                acc.add(self.data[r * self.cols + c].abs());
            }
            if acc.total() > max_col {
                max_col = acc.total();
            }
        }
        max_col
    }
}

/// Fast 4x-unrolled inner product `sum_i a[i] * b[i]` using four independent scalar
/// accumulators so LLVM auto-vectorizes across Apple Silicon NEON (`fmla.2d`) and
/// x86_64 AVX2 (`vfmadd231pd`) while reducing pairwise rounding error.
#[inline]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut rem = 0.0_f64;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        rem += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

/// Fast 4x-unrolled `y[i] += alpha * x[i]` kernel structured for LLVM SIMD auto-vectorization.
#[inline]
pub fn axpy_unrolled4(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let (x_chunks, x_rem) = x[..n].as_chunks::<4>();
    let (y_chunks, y_rem) = y[..n].as_chunks_mut::<4>();
    for (cx, cy) in x_chunks.iter().zip(y_chunks.iter_mut()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (&xv, yv) in x_rem.iter().zip(y_rem.iter_mut()) {
        *yv += alpha * xv;
    }
}

/// Fast 4x-unrolled in-place scalar multiplication `y[i] *= alpha`.
#[inline]
pub fn scale_slice_unrolled4(alpha: f64, y: &mut [f64]) {
    let (chunks, rem) = y.as_chunks_mut::<4>();
    for cy in chunks {
        cy[0] *= alpha;
        cy[1] *= alpha;
        cy[2] *= alpha;
        cy[3] *= alpha;
    }
    for yv in rem {
        *yv *= alpha;
    }
}

/// Zero-allocation Cholesky SPD linear solver `A x = b` operating on flat row-major slices.
pub(crate) fn solve_spd_flat(
    n: usize,
    a_sym: &[f64],
    b: &[f64],
    l_buf: &mut [f64],
    y_buf: &mut [f64],
    x_out: &mut [f64],
) -> QalyResult<()> {
    l_buf[..n * n].fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let sum = dot_unrolled4(&l_buf[i * n..i * n + j], &l_buf[j * n..j * n + j]);
            let a_ij = 0.5 * (a_sym[i * n + j] + a_sym[j * n + i]);
            if i == j {
                let diag = a_ij - sum;
                if !diag.is_finite() || diag <= 0.0 {
                    return Err(QalyError::NonPositiveDefinite {
                        context: "solve_spd_flat",
                        index: i,
                    });
                }
                l_buf[i * n + i] = diag.sqrt();
            } else {
                let val = (a_ij - sum) / l_buf[j * n + j];
                if !val.is_finite() {
                    return Err(QalyError::NonFiniteValue {
                        context: "solve_spd_flat",
                    });
                }
                l_buf[i * n + j] = val;
            }
        }
    }
    for i in 0..n {
        let sum = dot_unrolled4(&l_buf[i * n..i * n + i], &y_buf[..i]);
        y_buf[i] = (b[i] - sum) / l_buf[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = 0.0_f64;
        for j in (i + 1)..n {
            sum += l_buf[j * n + i] * x_out[j];
        }
        let val = (y_buf[i] - sum) / l_buf[i * n + i];
        if !val.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "solve_spd_flat",
            });
        }
        x_out[i] = val;
    }
    Ok(())
}

/// Zero-allocation partial-pivoting LU linear solver `A x = b` operating on flat row-major slices.
pub(crate) fn solve_lu_flat(
    n: usize,
    a: &[f64],
    b: &[f64],
    lu_buf: &mut [f64],
    perm_buf: &mut [usize],
    x_out: &mut [f64],
) -> QalyResult<()> {
    if n == 0 {
        return Err(QalyError::DimensionMismatch {
            context: "solve_lu_flat",
            expected: "n > 0".to_string(),
            actual: "0".to_string(),
        });
    }
    lu_buf[..n * n].copy_from_slice(&a[..n * n]);
    for (idx, p) in perm_buf[..n].iter_mut().enumerate() {
        *p = idx;
    }
    let mut max_entry = 0.0_f64;
    for &v in &lu_buf[..n * n] {
        if !v.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "solve_lu_flat",
            });
        }
        let av = v.abs();
        if av > max_entry {
            max_entry = av;
        }
    }
    if max_entry == 0.0 {
        return Err(QalyError::SingularMatrix {
            context: "solve_lu_flat",
            pivot_index: 0,
            pivot_value: 0.0,
        });
    }
    let mut max_diag = 0.0_f64;
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = lu_buf[k * n + k].abs();
        for i in (k + 1)..n {
            let candidate = lu_buf[i * n + k].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = i;
            }
        }
        if pivot_abs > max_diag {
            max_diag = pivot_abs;
        }
        if !pivot_abs.is_finite() || pivot_abs <= SINGULAR_PIVOT_TOL * max_diag.max(max_entry) {
            return Err(QalyError::SingularMatrix {
                context: "solve_lu_flat",
                pivot_index: k,
                pivot_value: lu_buf[pivot_row * n + k],
            });
        }
        if pivot_row != k {
            perm_buf.swap(k, pivot_row);
            for j in 0..n {
                lu_buf.swap(k * n + j, pivot_row * n + j);
            }
        }
        let pivot = lu_buf[k * n + k];
        let (top_rows, bottom_rows) = lu_buf[..n * n].split_at_mut((k + 1) * n);
        let pivot_tail = &top_rows[k * n + (k + 1)..(k + 1) * n];
        for row_i in bottom_rows.chunks_exact_mut(n) {
            let factor = row_i[k] / pivot;
            row_i[k] = factor;
            axpy_unrolled4(-factor, pivot_tail, &mut row_i[(k + 1)..n]);
        }
    }
    let mut u_max = 0.0_f64;
    for k in 0..n {
        let av = lu_buf[k * n + k].abs();
        if av > u_max {
            u_max = av;
        }
    }
    for k in 0..n {
        let av = lu_buf[k * n + k].abs();
        if !av.is_finite() || av <= SINGULAR_PIVOT_TOL * u_max {
            return Err(QalyError::SingularMatrix {
                context: "solve_lu_flat",
                pivot_index: k,
                pivot_value: lu_buf[k * n + k],
            });
        }
    }
    Matrix::lu_solve_into_with_factors(
        n,
        &lu_buf[..n * n],
        &perm_buf[..n],
        b,
        x_out,
        "solve_lu_flat",
    )
}

/// Fast inline log-sum-exp specialized for small component slices (`C <= 8`) with fallback.
#[inline]
pub(crate) fn log_sum_exp_small(values: &[f64]) -> QalyResult<f64> {
    let len = values.len();
    if len == 0 {
        return Err(QalyError::EmptyInput {
            context: "log_sum_exp_small",
        });
    }
    if len > 8 {
        return log_sum_exp(values);
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(QalyError::NonFiniteValue {
                context: "log_sum_exp_small",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Ok(max_val);
    }
    let mut s = 0.0_f64;
    for &v in values {
        s += (v - max_val).exp();
    }
    Ok(max_val + s.ln())
}

/// Fused single-pass log-sum-exp and softmax probability evaluation into `probs_out`,
/// eliminating the redundant second wave of `.exp()` calls per observation.
#[inline]
pub(crate) fn softmax_and_lse_small(values: &[f64], probs_out: &mut [f64]) -> QalyResult<f64> {
    let len = values.len();
    if len == 0 {
        return Err(QalyError::EmptyInput {
            context: "softmax_and_lse_small",
        });
    }
    if len > 8 {
        let lse = log_sum_exp(values)?;
        if lse.is_finite() {
            for (dst, &v) in probs_out[..len].iter_mut().zip(values.iter()) {
                *dst = (v - lse).exp();
            }
        }
        return Ok(lse);
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(QalyError::NonFiniteValue {
                context: "softmax_and_lse_small",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Ok(max_val);
    }
    let mut s = 0.0_f64;
    for (dst, &v) in probs_out[..len].iter_mut().zip(values.iter()) {
        let e = (v - max_val).exp();
        *dst = e;
        s += e;
    }
    let inv_s = 1.0 / s;
    for dst in &mut probs_out[..len] {
        *dst *= inv_s;
    }
    Ok(max_val + s.ln())
}

/// Compensated inner product of two equal-length slices.
pub fn dot(a: &[f64], b: &[f64]) -> QalyResult<f64> {
    if a.len() != b.len() {
        return Err(QalyError::DimensionMismatch {
            context: "dot",
            expected: a.len().to_string(),
            actual: b.len().to_string(),
        });
    }
    let mut acc = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc.add(x * y);
    }
    Ok(acc.total())
}

/// Computes the Euclidean 2-norm `||v||_2` with overflow-safe scaling.
pub fn norm_2(v: &[f64]) -> f64 {
    let mut scale = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > scale {
            scale = ax;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let mut acc = NeumaierSum::new();
    for &x in v {
        let r = x / scale;
        acc.add(r * r);
    }
    scale * acc.total().sqrt()
}

/// Computes the infinity norm `max_i |v_i|`.
pub fn norm_inf(v: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > m {
            m = ax;
        }
    }
    m
}

/// Neumaier (1974) improved Kahan–Babuška compensated summation accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeumaierSum {
    sum: f64,
    compensation: f64,
}

impl NeumaierSum {
    /// Creates a zero-initialized accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds one term with rounding compensation.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.compensation += (self.sum - t) + value;
        } else {
            self.compensation += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated total sum.
    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.compensation
    }
}

/// Welford (1962) numerically stable single-pass mean and variance accumulator.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordAccumulator {
    count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl WelfordAccumulator {
    /// Creates an empty Welford accumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Incorporates one finite observation into the running moments.
    #[inline]
    pub fn push(&mut self, value: f64) -> QalyResult<()> {
        if !value.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "WelfordAccumulator::push",
            });
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        Ok(())
    }

    /// Returns the number of accumulated observations.
    #[inline]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Returns the running arithmetic mean, or `None` if empty.
    #[inline]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns the Bessel-corrected sample variance (`m2 / (n - 1)`), or `None` if `n < 2`.
    #[inline]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some((self.m2 / ((self.count - 1) as f64)).max(0.0))
        }
    }

    /// Returns the Bessel-corrected sample standard deviation, or `None` if `n < 2`.
    #[inline]
    pub fn sample_sd(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }

    /// Returns the observed minimum, or `None` if empty.
    #[inline]
    pub fn min(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.min)
        }
    }

    /// Returns the observed maximum, or `None` if empty.
    #[inline]
    pub fn max(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.max)
        }
    }
}

/// Computes the numerically stable log-sum-exp of a non-empty slice of finite values.
pub fn log_sum_exp(values: &[f64]) -> QalyResult<f64> {
    if values.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "log_sum_exp",
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            return Err(QalyError::NonFiniteValue {
                context: "log_sum_exp",
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Ok(max_val);
    }
    let mut acc = NeumaierSum::new();
    for &v in values {
        acc.add((v - max_val).exp());
    }
    Ok(max_val + acc.total().ln())
}

/// Cody (1969) rational Chebyshev evaluation of `erf(x)` (mode 0), `erfc(x)` (mode 1),
/// and scaled complementary error function `erfcx(x) = exp(x^2) erfc(x)` (mode 2).
///
/// Achieves `< 1.5e-15` relative error across the full IEEE-754 `f64` domain.
#[allow(clippy::excessive_precision)]
fn calerf(arg: f64, mode: u8) -> f64 {
    const THRESH: f64 = 0.46875;
    const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1; // 1 / sqrt(pi)
    const XBIG: f64 = 26.543;
    const XHUGE: f64 = 6.71e7;
    const XMAX: f64 = 2.53e307;

    const A: [f64; 5] = [
        3.161_123_743_870_565_60e00,
        1.138_641_541_510_501_56e02,
        3.774_852_376_853_020_21e02,
        3.209_377_589_138_469_47e03,
        1.857_777_061_846_031_53e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412_09e01,
        2.440_246_379_344_441_73e02,
        1.282_616_526_077_372_28e03,
        2.844_236_833_439_170_62e03,
    ];
    const C: [f64; 9] = [
        5.641_884_969_886_700_89e-1,
        8.883_149_794_388_375_94e00,
        6.611_919_063_714_162_95e01,
        2.986_351_381_974_001_31e02,
        8.819_522_212_417_690_90e02,
        1.712_047_612_634_070_58e03,
        2.051_078_377_826_071_47e03,
        1.230_339_354_797_997_25e03,
        2.153_115_354_744_038_46e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_47e01,
        1.176_939_508_913_124_99e02,
        5.371_811_018_620_098_58e02,
        1.621_389_574_566_690_19e03,
        3.290_799_235_733_459_63e03,
        4.362_619_090_143_247_16e03,
        3.439_367_674_143_721_64e03,
        1.230_339_354_803_749_42e03,
    ];
    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1,
        3.603_448_999_498_044_39e-1,
        1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2,
        6.587_491_615_298_378_03e-4,
        1.631_538_713_730_209_78e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e00,
        1.872_952_849_923_460_47e00,
        5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2,
        2.335_204_976_268_691_85e-3,
    ];

    let x = arg;
    let y = x.abs();
    let mut result: f64;

    if y <= THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        result = x * (xnum + A[3]) / (xden + B[3]);
        if mode != 0 {
            result = 1.0 - result;
        }
        if mode == 2 {
            result *= (y * y).exp();
        }
        return result;
    } else if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        result = (xnum + C[7]) / (xden + D[7]);
        if mode != 2 {
            let ysq = (y * 16.0).trunc() / 16.0;
            let del = (y - ysq) * (y + ysq);
            result *= (-ysq * ysq).exp() * (-del).exp();
        }
    } else {
        result = 0.0;
        if y >= XBIG && (mode != 2 || y >= XMAX) {
            // Underflow to 0 for erfc / erfcx
        } else if y >= XHUGE && mode == 2 {
            result = SQRPI / y;
        } else {
            let ysq = 1.0 / (y * y);
            let mut xnum = P[5] * ysq;
            let mut xden = ysq;
            for i in 0..4 {
                xnum = (xnum + P[i]) * ysq;
                xden = (xden + Q[i]) * ysq;
            }
            result = ysq * (xnum + P[4]) / (xden + Q[4]);
            result = (SQRPI - result) / y;
            if mode != 2 {
                let ysq = (y * 16.0).trunc() / 16.0;
                let del = (y - ysq) * (y + ysq);
                result *= (-ysq * ysq).exp() * (-del).exp();
            }
        }
    }

    if mode == 0 {
        result = (0.5 - result) + 0.5;
        if x < 0.0 {
            result = -result;
        }
    } else if mode == 1 {
        if x < 0.0 {
            result = 2.0 - result;
        }
    } else if x < 0.0 {
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        result = 2.0 * (ysq * ysq).exp() * del.exp() - result;
    }

    result
}

/// Evaluates the complementary error function `erfc(x)` to `< 1.5e-15` accuracy.
#[inline]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == f64::NEG_INFINITY {
        return 2.0;
    }
    calerf(x, 1)
}

/// Evaluates the scaled complementary error function `erfcx(x) = exp(x^2) erfc(x)`.
#[inline]
pub fn erfcx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x < -26.63 {
        return f64::INFINITY;
    }
    calerf(x, 2)
}

/// Evaluates Mills ratio `R(u) = (1 - Phi(u)) / phi(u)` for `u > 0` stably for all `u > 0`.
///
/// For `u > 8.0`, evaluates via Laplace's continued fraction (modified Lentz's algorithm),
/// achieving full IEEE-754 precision even at `u = 1e6`.
#[inline]
fn mills_ratio_pos(u: f64) -> f64 {
    if u > 8.0 {
        // Laplace continued fraction: R(u) = 1 / (u + 1 / (u + 2 / (u + 3 / ...)))
        // Modified Lentz's method with a_n = n (n >= 1), b_n = u.
        const TINY: f64 = 1e-300;
        let mut f = u;
        let mut c = f;
        let mut d = 0.0_f64;
        for n in 1..=200 {
            let a = n as f64;
            d = u + a * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = u + a / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        1.0 / f
    } else {
        SQRT_HALF_PI * erfcx(u * INV_SQRT_2)
    }
}

/// Computes the standard normal probability density function `phi(z)`.
#[inline]
pub fn norm_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Computes the standard normal cumulative distribution function `Phi(z)` to near-machine accuracy.
pub fn norm_cdf(z: f64) -> QalyResult<f64> {
    if z.is_nan() {
        return Err(QalyError::NonFiniteValue {
            context: "norm_cdf",
        });
    }
    if z == f64::INFINITY {
        return Ok(1.0);
    }
    if z == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    Ok(0.5 * erfc(-z * INV_SQRT_2))
}

/// Computes the standard normal survival function `1 - Phi(z) = Phi(-z)` without cancellation.
pub fn norm_sf(z: f64) -> QalyResult<f64> {
    if z.is_nan() {
        return Err(QalyError::NonFiniteValue { context: "norm_sf" });
    }
    if z == f64::INFINITY {
        return Ok(0.0);
    }
    if z == f64::NEG_INFINITY {
        return Ok(1.0);
    }
    Ok(0.5 * erfc(z * INV_SQRT_2))
}

/// Computes `ln Phi(z)` stably even in the extreme lower tail (`z < -8`) via Laplace continued fraction.
pub fn log_norm_cdf(z: f64) -> QalyResult<f64> {
    if z.is_nan() {
        return Err(QalyError::NonFiniteValue {
            context: "log_norm_cdf",
        });
    }
    if z == f64::INFINITY {
        return Ok(0.0);
    }
    if z == f64::NEG_INFINITY {
        return Ok(f64::NEG_INFINITY);
    }
    if z < -8.0 {
        let u = -z;
        let r = mills_ratio_pos(u);
        Ok(-HALF_LN_2PI - 0.5 * z * z + r.ln())
    } else if z > 8.0 {
        // ln(1 - Phi(-z)) = ln_1p(-sf(z))
        let sf = 0.5 * erfc(z * INV_SQRT_2);
        Ok((-sf).ln_1p())
    } else {
        Ok((0.5 * erfc(-z * INV_SQRT_2)).ln())
    }
}

/// Computes `ln(1 - Phi(z))` stably even in the extreme upper tail (`z > 8`).
pub fn log_norm_sf(z: f64) -> QalyResult<f64> {
    if z.is_nan() {
        return Err(QalyError::NonFiniteValue {
            context: "log_norm_sf",
        });
    }
    log_norm_cdf(-z)
}

/// Computes the lower inverse Mills ratio `phi(z) / Phi(z)` stably across all finite `z`.
pub fn inv_mills_lower(z: f64) -> QalyResult<f64> {
    if !z.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "inv_mills_lower",
        });
    }
    if z >= 0.0 {
        // Phi(z) >= 0.5; direct ratio is completely stable and underflows smoothly to 0.
        let cdf = 0.5 * erfc(-z * INV_SQRT_2);
        Ok(norm_pdf(z) / cdf)
    } else {
        // For z < 0, let u = -z > 0: phi(z)/Phi(z) = phi(u)/bar_Phi(u) = 1 / R(u).
        Ok(1.0 / mills_ratio_pos(-z))
    }
}

/// Computes the upper inverse Mills ratio `phi(z) / (1 - Phi(z))` stably across all finite `z`.
pub fn inv_mills_upper(z: f64) -> QalyResult<f64> {
    if !z.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "inv_mills_upper",
        });
    }
    inv_mills_lower(-z)
}

/// Computes `(ln Phi(z), phi(z) / Phi(z))` in a single special-function evaluation,
/// eliminating duplicate `erfc`/`erfcx`/Laplace-CF evaluations on censored observations.
#[inline]
pub(crate) fn log_norm_cdf_and_inv_mills_lower(z: f64) -> QalyResult<(f64, f64)> {
    if !z.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "log_norm_cdf_and_inv_mills_lower",
        });
    }
    if z >= 0.0 {
        if z > 8.0 {
            let sf = 0.5 * erfc(z * INV_SQRT_2);
            let ln_cdf = (-sf).ln_1p();
            let cdf = 1.0 - sf;
            Ok((ln_cdf, norm_pdf(z) / cdf))
        } else {
            let cdf = 0.5 * erfc(-z * INV_SQRT_2);
            Ok((cdf.ln(), norm_pdf(z) / cdf))
        }
    } else {
        let r = mills_ratio_pos(-z);
        let ln_cdf = -HALF_LN_2PI - 0.5 * z * z + r.ln();
        Ok((ln_cdf, 1.0 / r))
    }
}

/// Computes `(ln(1 - Phi(z)), phi(z) / (1 - Phi(z)))` in a single special-function evaluation.
#[inline]
pub(crate) fn log_norm_sf_and_inv_mills_upper(z: f64) -> QalyResult<(f64, f64)> {
    if !z.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "log_norm_sf_and_inv_mills_upper",
        });
    }
    log_norm_cdf_and_inv_mills_lower(-z)
}

/// Computes `(Phi(z), 1 - Phi(z))` in a single `erfc` evaluation without catastrophic cancellation.
#[inline]
pub(crate) fn norm_cdf_and_sf(z: f64) -> QalyResult<(f64, f64)> {
    if z.is_nan() {
        return Err(QalyError::NonFiniteValue {
            context: "norm_cdf_and_sf",
        });
    }
    if z == f64::INFINITY {
        return Ok((1.0, 0.0));
    }
    if z == f64::NEG_INFINITY {
        return Ok((0.0, 1.0));
    }
    if z >= 0.0 {
        let sf = 0.5 * erfc(z * INV_SQRT_2);
        Ok((1.0 - sf, sf))
    } else {
        let cdf = 0.5 * erfc(-z * INV_SQRT_2);
        Ok((cdf, 1.0 - cdf))
    }
}

/// Computes the standard normal inverse CDF `Phi^{-1}(p)` using Wichura's Algorithm AS 241
/// (`< 1e-15` accuracy across `(0, 1)`).
#[allow(clippy::excessive_precision)]
pub fn norm_inv_cdf(p: f64) -> QalyResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(QalyError::InvalidParameter {
            name: "p",
            detail: format!("probability must be strictly inside (0, 1), got {p}"),
        });
    }

    const A0: f64 = 3.387_132_872_796_366_608_0e0;
    const A1: f64 = 1.331_416_678_917_843_774_5e2;
    const A2: f64 = 1.971_590_950_306_551_442_7e3;
    const A3: f64 = 1.373_169_376_550_946_112_5e4;
    const A4: f64 = 4.592_195_393_154_987_145_7e4;
    const A5: f64 = 6.726_577_092_700_870_085_3e4;
    const A6: f64 = 3.343_057_558_358_812_810_5e4;
    const A7: f64 = 2.509_080_928_730_122_672_7e3;

    const B1: f64 = 4.231_333_070_160_091_125_2e1;
    const B2: f64 = 6.871_870_074_920_579_083_0e2;
    const B3: f64 = 5.394_196_021_424_751_107_7e3;
    const B4: f64 = 2.121_379_430_158_659_586_7e4;
    const B5: f64 = 3.930_789_580_009_271_061_0e4;
    const B6: f64 = 2.872_908_573_572_194_267_4e4;
    const B7: f64 = 5.226_495_278_852_854_561_0e3;

    const C0: f64 = 1.423_437_110_749_683_577_34e0;
    const C1: f64 = 4.630_337_846_156_545_295_90e0;
    const C2: f64 = 5.769_497_221_460_691_405_50e0;
    const C3: f64 = 3.647_848_324_763_204_605_04e0;
    const C4: f64 = 1.270_458_252_452_368_382_58e0;
    const C5: f64 = 2.417_807_251_774_506_117_70e-1;
    const C6: f64 = 2.272_384_498_926_918_458_33e-2;
    const C7: f64 = 7.745_450_142_783_414_076_40e-4;

    const D1: f64 = 2.053_191_626_637_758_821_87e0;
    const D2: f64 = 1.676_384_830_183_803_849_40e0;
    const D3: f64 = 6.897_673_349_851_000_045_50e-1;
    const D4: f64 = 1.481_039_764_274_800_745_90e-1;
    const D5: f64 = 1.519_866_656_361_645_719_66e-2;
    const D6: f64 = 5.475_938_084_995_344_946_00e-4;
    const D7: f64 = 1.050_750_071_644_416_843_24e-9;

    const E0: f64 = 6.657_904_643_501_103_777_20e0;
    const E1: f64 = 5.463_784_911_164_114_369_90e0;
    const E2: f64 = 1.784_826_539_917_291_335_80e0;
    const E3: f64 = 2.965_605_718_285_048_912_30e-1;
    const E4: f64 = 2.653_218_952_657_612_309_30e-2;
    const E5: f64 = 1.242_660_947_388_078_438_60e-3;
    const E6: f64 = 2.711_555_568_743_487_578_15e-5;
    const E7: f64 = 2.010_334_399_292_288_132_65e-7;

    const F1: f64 = 5.998_322_065_558_879_376_90e-1;
    const F2: f64 = 1.369_298_809_227_358_053_10e-1;
    const F3: f64 = 1.487_536_129_085_061_485_25e-2;
    const F4: f64 = 7.868_691_311_456_132_591_00e-4;
    const F5: f64 = 1.846_318_317_510_054_681_80e-5;
    const F6: f64 = 1.421_511_758_316_445_888_70e-7;
    const F7: f64 = 2.044_263_103_389_939_785_64e-15;

    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        let num = ((((((A7 * r + A6) * r + A5) * r + A4) * r + A3) * r + A2) * r + A1) * r + A0;
        let den = ((((((B7 * r + B6) * r + B5) * r + B4) * r + B3) * r + B2) * r + B1) * r + 1.0;
        return Ok(q * num / den);
    }

    let r_tail = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r_tail.ln()).sqrt();
    let val = if r <= 5.0 {
        let s = r - 1.6;
        let num = ((((((C7 * s + C6) * s + C5) * s + C4) * s + C3) * s + C2) * s + C1) * s + C0;
        let den = ((((((D7 * s + D6) * s + D5) * s + D4) * s + D3) * s + D2) * s + D1) * s + 1.0;
        num / den
    } else {
        let s = r - 5.0;
        let num = ((((((E7 * s + E6) * s + E5) * s + E4) * s + E3) * s + E2) * s + E1) * s + E0;
        let den = ((((((F7 * s + F6) * s + F5) * s + F4) * s + F3) * s + F2) * s + F1) * s + 1.0;
        num / den
    };
    Ok(if q < 0.0 { -val } else { val })
}

/// Evaluates `ln Gamma(x)` for `x > 0` using the Lanczos approximation (`g = 7, n = 9`, `< 1e-14`).
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> QalyResult<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "x",
            detail: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    Ok(HALF_LN_2PI + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Evaluates the upper regularized incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`.
pub fn regularized_gamma_q(a: f64, x: f64) -> QalyResult<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "a, x",
            detail: format!("requires a > 0 and x >= 0, got a={a}, x={x}"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let gln = ln_gamma(a)?;
    if x < a + 1.0 {
        // Series representation for P(a, x), return 1 - P(a, x)
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..2000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - gln).exp();
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        // Continued fraction (Lentz) for Q(a, x)
        const FPMIN: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=2000 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let q = (-x + a * x.ln() - gln).exp() * h;
        Ok(q.clamp(0.0, 1.0))
    }
}

/// Evaluates the chi-square upper-tail survival probability `P(Chi^2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> QalyResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "df",
            detail: format!("chi2 df must be > 0, got {df}"),
        });
    }
    if !x.is_finite() {
        return Err(QalyError::NonFiniteValue { context: "chi2_sf" });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_gamma_q(0.5 * df, 0.5 * x)
}

/// Evaluates the regularized incomplete beta function `I_x(a, b)` via Lentz's continued fraction.
pub fn regularized_beta_inc(x: f64, a: f64, b: f64) -> QalyResult<f64> {
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "a, b",
            detail: format!("beta parameters must be > 0, got a={a}, b={b}"),
        });
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(QalyError::InvalidParameter {
            name: "x",
            detail: format!("x must be in [0, 1], got {x}"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(a, b, x) / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x) / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=1000 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Evaluates the two-sided Student-t p-value `P(|T_df| >= |t|)`.
pub fn student_t_two_sided_p(t_stat: f64, df: f64) -> QalyResult<f64> {
    if !t_stat.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "t_stat, df",
            detail: format!("requires finite t_stat and df > 0, got t={t_stat}, df={df}"),
        });
    }
    let x = df / (df + t_stat * t_stat);
    regularized_beta_inc(x, 0.5 * df, 0.5)
}

/// Evaluates the upper-tail F-distribution survival probability `P(F_{d1, d2} >= f_stat)`.
pub fn f_sf(f_stat: f64, d1: f64, d2: f64) -> QalyResult<f64> {
    if !f_stat.is_finite() || !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(QalyError::InvalidParameter {
            name: "f_stat, d1, d2",
            detail: format!(
                "requires finite f_stat and d1,d2 > 0, got f={f_stat}, d1={d1}, d2={d2}"
            ),
        });
    }
    if f_stat <= 0.0 {
        return Ok(1.0);
    }
    let x = d2 / (d2 + d1 * f_stat);
    regularized_beta_inc(x, 0.5 * d2, 0.5 * d1)
}

/// Computes the Hyndman & Fan (1996) Type 7 quantile from a **pre-sorted** slice.
pub fn quantile_type7_sorted(sorted: &[f64], prob: f64) -> QalyResult<f64> {
    if sorted.is_empty() {
        return Err(QalyError::EmptyInput {
            context: "quantile_type7_sorted",
        });
    }
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(QalyError::InvalidParameter {
            name: "prob",
            detail: format!("probability must be in [0, 1], got {prob}"),
        });
    }
    let n = sorted.len();
    if n == 1 {
        if !sorted[0].is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "quantile_type7_sorted",
            });
        }
        return Ok(sorted[0]);
    }
    let h = prob * ((n - 1) as f64);
    let idx = h.floor() as usize;
    let frac = h - (idx as f64);
    let next = (idx + 1).min(n - 1);
    let lo = sorted[idx];
    let hi = sorted[next];
    if !lo.is_finite() || !hi.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "quantile_type7_sorted",
        });
    }
    Ok((1.0 - frac) * lo + frac * hi)
}

/// Computes an exact Hyndman–Fan Type 7 quantile on an **unsorted** slice in expected `O(n)`
/// time via `select_nth_unstable_by` without performing a full `O(n log n)` sort.
#[inline]
pub(crate) fn quantile_type7_select(values: &mut [f64], prob: f64) -> QalyResult<f64> {
    let n = values.len();
    if n == 0 {
        return Err(QalyError::EmptyInput {
            context: "quantile_type7_select",
        });
    }
    if n == 1 {
        if !values[0].is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "quantile_type7_select",
            });
        }
        return Ok(values[0]);
    }
    let h = prob * ((n - 1) as f64);
    let idx = h.floor() as usize;
    let frac = h - (idx as f64);
    let (_, lo_ref, right) = values.select_nth_unstable_by(idx, f64::total_cmp);
    let lo = *lo_ref;
    if frac == 0.0 || idx + 1 >= n {
        if !lo.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "quantile_type7_select",
            });
        }
        return Ok(lo);
    }
    let mut hi = right[0];
    for &v in &right[1..] {
        if v.total_cmp(&hi).is_lt() {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "quantile_type7_select",
        });
    }
    Ok((1.0 - frac) * lo + frac * hi)
}

/// Computes `(mean, sample_sd, q025, median, q975)` in `O(n)` expected time using
/// division-free 4x-unrolled two-pass moments and partial quickselect (zero full sort).
pub fn summary_mean_sd_ui95_unsorted(values: &mut [f64]) -> QalyResult<(f64, f64, f64, f64, f64)> {
    let n = values.len();
    if n == 0 {
        return Err(QalyError::EmptyInput {
            context: "summary_mean_sd_ui95_unsorted",
        });
    }
    let (chunks, rem) = values.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut sr = 0.0_f64;
    for &v in rem {
        sr += v;
    }
    let total = ((s0 + s1) + (s2 + s3)) + sr;
    if !total.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "summary_mean_sd_ui95_unsorted",
        });
    }
    let mean = total / (n as f64);

    let sd = if n < 2 {
        0.0
    } else {
        let mut v0 = 0.0_f64;
        let mut v1 = 0.0_f64;
        let mut v2 = 0.0_f64;
        let mut v3 = 0.0_f64;
        for c in chunks {
            let d0 = c[0] - mean;
            let d1 = c[1] - mean;
            let d2 = c[2] - mean;
            let d3 = c[3] - mean;
            v0 += d0 * d0;
            v1 += d1 * d1;
            v2 += d2 * d2;
            v3 += d3 * d3;
        }
        let mut vr = 0.0_f64;
        for &v in rem {
            let d = v - mean;
            vr += d * d;
        }
        let m2 = ((v0 + v1) + (v2 + v3)) + vr;
        if !m2.is_finite() {
            return Err(QalyError::NonFiniteValue {
                context: "summary_mean_sd_ui95_unsorted(var)",
            });
        }
        (m2 / ((n - 1) as f64)).max(0.0).sqrt()
    };

    // Partition in ascending order: q0.025, then q0.50 on upper suffix, then q0.975 on upper suffix.
    if n == 1 {
        let x = values[0];
        return Ok((mean, 0.0, x, x, x));
    }
    let q025 = quantile_type7_select(values, 0.025)?;
    let idx_lo = (0.025 * ((n - 1) as f64)).floor() as usize;
    let hi_start = (idx_lo + 1).min(n - 1);
    let h_med = 0.50 * ((n - 1) as f64);
    let idx_med = h_med.floor() as usize;
    let median = if idx_med >= hi_start {
        let sub_med = &mut values[hi_start..];
        let local_idx = idx_med - hi_start;
        let frac = h_med - (idx_med as f64);
        let (_, lo_ref, right) = sub_med.select_nth_unstable_by(local_idx, f64::total_cmp);
        let lo = *lo_ref;
        if frac == 0.0 || right.is_empty() {
            lo
        } else {
            let mut hi = right[0];
            for &v in &right[1..] {
                if v.total_cmp(&hi).is_lt() {
                    hi = v;
                }
            }
            (1.0 - frac) * lo + frac * hi
        }
    } else {
        quantile_type7_select(values, 0.50)?
    };
    let med_next = (idx_med + 1).min(n - 1);
    let h_hi = 0.975 * ((n - 1) as f64);
    let idx_hi = h_hi.floor() as usize;
    let q975 = if idx_hi >= med_next {
        let sub_hi = &mut values[med_next..];
        let local_idx = idx_hi - med_next;
        let frac = h_hi - (idx_hi as f64);
        let (_, lo_ref, right) = sub_hi.select_nth_unstable_by(local_idx, f64::total_cmp);
        let lo = *lo_ref;
        if frac == 0.0 || right.is_empty() {
            lo
        } else {
            let mut hi = right[0];
            for &v in &right[1..] {
                if v.total_cmp(&hi).is_lt() {
                    hi = v;
                }
            }
            (1.0 - frac) * lo + frac * hi
        }
    } else {
        quantile_type7_select(values, 0.975)?
    };
    if !q025.is_finite() || !median.is_finite() || !q975.is_finite() {
        return Err(QalyError::NonFiniteValue {
            context: "summary_mean_sd_ui95_unsorted(quantiles)",
        });
    }
    Ok((mean, sd, q025, median, q975))
}
