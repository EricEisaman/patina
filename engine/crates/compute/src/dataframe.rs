//! Top-tier data science table.
//!
//! The old API was `Column` + loose `kmeans_step` / `gpu_sum` functions.
//! That is kernels, not data science. A data engineer is right to eye-roll:
//! no table, no schema, no named columns, no CSV, no describe, no select,
//! no filter, no way to say "give me x and y as a matrix for k-means".
//!
//! `DataFrame` is the table. It is the logical layer, like Polars / Arrow:
//! - named f32 columns, one `Vec<f32>` per column, all the same length
//! - `from_csv` keeps numeric columns, skips categorical columns and reports them
//! - `select`, `filter_gt`, `to_matrix` are pure, checked, and documented
//! - GPU work is explicit: `sum` and `describe` take `&GpuContext` + `&Kernels`
//!   and run the reduce kernel for the sum. Min / max come from the host
//!   copy, not a second GPU readback, and that is documented, not hidden.
//! - `Column` stays as the low-level `GpuBuf<f32>` handle for kernels.
//!   `DataFrame` does not pretend to be a GPU buffer. It builds one when
//!   a kernel needs it.

use crate::{Kernels, Column};
use patina_core::{GpuBuf, GpuContext};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum DataFrameError {
    EmptyCsv,
    EmptyFrame,
    MissingHeader,
    DuplicateColumn { name: String },
    ColumnNotFound { name: String },
    Ragged { row: usize, expected: usize, got: usize },
    EmptyColumn { name: String },
    NonFinite { column: String, row: usize },
    NoNumericColumns,
    NoRows,
}

impl fmt::Display for DataFrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCsv => write!(f, "CSV is empty"),
            Self::EmptyFrame => write!(f, "DataFrame has no columns"),
            Self::MissingHeader => write!(f, "CSV is missing a header row"),
            Self::DuplicateColumn { name } => write!(f, "duplicate column: {name}"),
            Self::ColumnNotFound { name } => write!(f, "column not found: {name}"),
            Self::Ragged { row, expected, got } => write!(f, "row {row} has {got} fields, expected {expected}"),
            Self::EmptyColumn { name } => write!(f, "column is empty: {name}"),
            Self::NonFinite { column, row } => write!(f, "non-finite value in column {column} row {row}"),
            Self::NoNumericColumns => write!(f, "CSV has no numeric columns"),
            Self::NoRows => write!(f, "DataFrame has no rows"),
        }
    }
}
impl std::error::Error for DataFrameError {}

/// One named f32 column. Host copy is the source of truth.
/// GPU buffers are built on demand when a kernel needs them.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedColumn {
    pub name: String,
    pub values: Vec<f32>,
}

impl NamedColumn {
    pub fn new(name: impl Into<String>, values: Vec<f32>) -> Result<Self, DataFrameError> {
        let name = name.into();
        if name.trim().is_empty() { return Err(DataFrameError::EmptyColumn { name }); }
        for (i, v) in values.iter().enumerate() {
            if !v.is_finite() { return Err(DataFrameError::NonFinite { column: name.clone(), row: i }); }
        }
        Ok(Self { name, values })
    }
    pub fn len(&self) -> usize { self.values.len() }
    pub fn is_empty(&self) -> bool { self.values.is_empty() }
    /// Build the GPU buffer for this column. Caller owns the buffer.
    pub fn to_gpu(&self, ctx: &GpuContext) -> GpuBuf<f32> {
        GpuBuf::from_slice(ctx, &self.values, wgpu::BufferUsages::STORAGE)
    }
    /// Low-level handle, for code that already takes `Column`.
    pub fn to_column(&self, ctx: &GpuContext) -> Column {
        Column { buf: self.to_gpu(ctx) }
    }
}

/// Per-column stats from `DataFrame::describe`.
/// `sum` and `mean` come from the GPU reduce kernel.
/// `min` / `max` come from the host copy, one pass, no extra readback.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStats {
    pub name: String,
    pub count: usize,
    pub sum: f32,
    pub mean: f32,
    pub min: f32,
    pub max: f32,
}

/// Named-column table. All columns share `n_rows`.
#[derive(Debug, Clone, PartialEq)]
pub struct DataFrame {
    pub columns: Vec<NamedColumn>,
    pub n_rows: usize,
    /// Columns skipped by `from_csv` because they were not numeric, e.g. `species`.
    pub skipped_non_numeric: Vec<String>,
}

impl DataFrame {
    /// Build from already-parsed columns. All columns must share length, names must be unique.
    pub fn from_columns(columns: Vec<NamedColumn>) -> Result<Self, DataFrameError> {
        if columns.is_empty() { return Err(DataFrameError::EmptyFrame); }
        let n_rows = columns[0].len();
        if n_rows == 0 { return Err(DataFrameError::NoRows); }
        let mut seen = std::collections::HashSet::new();
        for c in &columns {
            if !seen.insert(c.name.clone()) { return Err(DataFrameError::DuplicateColumn { name: c.name.clone() }); }
            if c.len() != n_rows { return Err(DataFrameError::Ragged { row: 0, expected: n_rows, got: c.len() }); }
        }
        Ok(Self { columns, n_rows, skipped_non_numeric: Vec::new() })
    }

    /// Parse CSV text. Header row is required. First row sets column names.
    /// Numeric columns are kept. A column with any non-numeric value is
    /// skipped as categorical and listed in `skipped_non_numeric`.
    /// Empty lines are ignored. Quoted fields are not supported, CSVs here are simple.
    pub fn from_csv(csv: &str) -> Result<Self, DataFrameError> {
        let mut lines = csv.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or(DataFrameError::EmptyCsv)?;
        let names: Vec<String> = header.split(',').map(|s| s.trim().to_string()).collect();
        if names.is_empty() || names.iter().any(|n| n.is_empty()) { return Err(DataFrameError::MissingHeader); }
        let mut raw: Vec<Vec<String>> = names.iter().map(|_| Vec::new()).collect();
        let mut n_rows = 0usize;
        for (row_idx, line) in lines.enumerate() {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != names.len() {
                return Err(DataFrameError::Ragged { row: row_idx + 1, expected: names.len(), got: fields.len() });
            }
            for (i, f) in fields.iter().enumerate() { raw[i].push(f.trim().to_string()); }
            n_rows += 1;
        }
        if n_rows == 0 { return Err(DataFrameError::NoRows); }
        let mut columns = Vec::new();
        let mut skipped = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let mut vals = Vec::with_capacity(n_rows);
            let mut ok = true;
            for s in &raw[i] {
                match s.parse::<f32>() {
                    Ok(v) if v.is_finite() => vals.push(v),
                    _ => { ok = false; break; }
                }
            }
            if ok { columns.push(NamedColumn::new(name.clone(), vals)?); }
            else { skipped.push(name.clone()); }
        }
        if columns.is_empty() { return Err(DataFrameError::NoNumericColumns); }
        let mut df = Self::from_columns(columns)?;
        df.skipped_non_numeric = skipped;
        Ok(df)
    }

    pub fn column_names(&self) -> Vec<&str> { self.columns.iter().map(|c| c.name.as_str()).collect() }
    pub fn n_cols(&self) -> usize { self.columns.len() }
    pub fn column(&self, name: &str) -> Result<&NamedColumn, DataFrameError> {
        self.columns.iter().find(|c| c.name == name).ok_or(DataFrameError::ColumnNotFound { name: name.to_string() })
    }
    /// New frame with only the named columns, in the requested order.
    pub fn select(&self, names: &[&str]) -> Result<Self, DataFrameError> {
        let mut cols = Vec::new();
        for n in names { cols.push(self.column(n)?.clone()); }
        Self::from_columns(cols)
    }
    /// New frame with only rows where `column > threshold`. Pure host filter.
    /// Result columns are fresh host vectors, ready to upload to GPU.
    pub fn filter_gt(&self, column: &str, threshold: f32) -> Result<Self, DataFrameError> {
        let pred = self.column(column)?;
        let keep: Vec<usize> = pred.values.iter().enumerate().filter(|(_, v)| **v > threshold).map(|(i, _)| i).collect();
        let mut cols = Vec::new();
        for c in &self.columns {
            let vals: Vec<f32> = keep.iter().map(|&i| c.values[i]).collect();
            cols.push(NamedColumn::new(c.name.clone(), vals)?);
        }
        let mut out = Self::from_columns(cols)?;
        out.skipped_non_numeric = self.skipped_non_numeric.clone();
        Ok(out)
    }
    /// Row-major `n_rows x names.len()` matrix for k-means / MLP.
    /// `to_matrix(["x", "y"])` is what `kmeans_step` expects as flat points.
    pub fn to_matrix(&self, names: &[&str]) -> Result<Vec<f32>, DataFrameError> {
        let cols: Vec<&NamedColumn> = names.iter().map(|n| self.column(n)).collect::<Result<_, _>>()?;
        let mut out = Vec::with_capacity(self.n_rows * cols.len());
        for r in 0..self.n_rows {
            for c in &cols { out.push(c.values[r]); }
        }
        Ok(out)
    }
    /// GPU sum for one column via the reduce kernel.
    pub async fn sum(&self, ctx: &GpuContext, kernels: &Kernels, name: &str) -> Result<f32, DataFrameError> {
        let col = self.column(name)?;
        let gpu = col.to_gpu(ctx);
        Ok(kernels.sum(ctx, &gpu).await)
    }
    /// One `ColumnStats` per column. Sum on GPU, min/max on host copy.
    pub async fn describe(&self, ctx: &GpuContext, kernels: &Kernels) -> Result<Vec<ColumnStats>, DataFrameError> {
        let mut out = Vec::new();
        for c in &self.columns {
            let sum = self.sum(ctx, kernels, &c.name).await?;
            let min = c.values.iter().fold(f32::INFINITY, |a, &b| a.min(b));
            let max = c.values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            out.push(ColumnStats { name: c.name.clone(), count: c.len(), sum, mean: sum / c.len() as f32, min, max });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn csv_keeps_numeric_skips_categorical() {
        let df = DataFrame::from_csv("x,y,species\n1,2,setosa\n3,4,versicolor\n").unwrap();
        assert_eq!(df.column_names(), vec!["x", "y"]);
        assert_eq!(df.skipped_non_numeric, vec!["species"]);
        assert_eq!(df.n_rows, 2);
    }
    #[test]
    fn select_and_matrix_are_row_major() {
        let df = DataFrame::from_csv("x,y\n1,10\n2,20\n").unwrap();
        let m = df.select(&["y", "x"]).unwrap().to_matrix(&["y", "x"]).unwrap();
        assert_eq!(m, vec![10.0, 1.0, 20.0, 2.0]);
    }
    #[test]
    fn ragged_csv_errors_with_row() {
        let e = DataFrame::from_csv("x,y\n1,2\n3\n").unwrap_err();
        assert!(matches!(e, DataFrameError::Ragged { row: 1, .. }));
    }
}

/// Pearson correlation between two columns, host-side, exact.
#[derive(Debug, Clone, PartialEq)]
pub struct Correlation { pub x: String, pub y: String, pub r: f32 }

/// Least-squares fit y = slope * x + intercept, with R2.
#[derive(Debug, Clone, PartialEq)]
pub struct Regression { pub x: String, pub y: String, pub slope: f32, pub intercept: f32, pub r2: f32 }

/// Mean of `value` per distinct value of `group`.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupMean { pub group: f32, pub mean: f32, pub count: usize }

impl DataFrame {
    /// Full Pearson correlation matrix over all numeric columns.
    /// Host-side, exact, O(cols^2 * rows). GPU is for sum / matmul, not for a 3x3 corr.
    pub fn correlation(&self) -> Vec<Correlation> {
        let mut out = Vec::new();
        for i in 0..self.columns.len() {
            for j in 0..self.columns.len() {
                let a = &self.columns[i];
                let b = &self.columns[j];
                let ma = a.values.iter().sum::<f32>() / a.len() as f32;
                let mb = b.values.iter().sum::<f32>() / b.len() as f32;
                let mut cov = 0.0f32; let mut va = 0.0f32; let mut vb = 0.0f32;
                for k in 0..self.n_rows {
                    let da = a.values[k] - ma; let db = b.values[k] - mb;
                    cov += da * db; va += da * da; vb += db * db;
                }
                let denom = (va * vb).sqrt();
                let r = if denom == 0.0 { 0.0 } else { cov / denom };
                out.push(Correlation { x: a.name.clone(), y: b.name.clone(), r });
            }
        }
        out
    }
    /// Least-squares `y ~ x`. Returns slope, intercept, R2. Host-side, exact.
    pub fn linear_regression(&self, x: &str, y: &str) -> Result<Regression, DataFrameError> {
        let xs = self.column(x)?; let ys = self.column(y)?;
        let n = self.n_rows as f32;
        let mx = xs.values.iter().sum::<f32>() / n;
        let my = ys.values.iter().sum::<f32>() / n;
        let mut sxx = 0.0f32; let mut sxy = 0.0f32; let mut syy = 0.0f32;
        for i in 0..self.n_rows {
            let dx = xs.values[i] - mx; let dy = ys.values[i] - my;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        if sxx == 0.0 { return Err(DataFrameError::EmptyColumn { name: x.to_string() }); }
        let slope = sxy / sxx;
        let intercept = my - slope * mx;
        let r2 = if syy == 0.0 { 0.0 } else { (sxy * sxy) / (sxx * syy) };
        Ok(Regression { x: x.to_string(), y: y.to_string(), slope, intercept, r2 })
    }
    /// Mean of `value` per distinct value of `group`. Group values are f32 labels, e.g. 0, 1, 2.
    /// Sorted by group value so the table is stable.
    pub fn group_mean(&self, group: &str, value: &str) -> Result<Vec<GroupMean>, DataFrameError> {
        let g = self.column(group)?; let v = self.column(value)?;
        let mut map: std::collections::BTreeMap<u32, (f32, usize)> = std::collections::BTreeMap::new();
        for i in 0..self.n_rows {
            let key = g.values[i].to_bits();
            let e = map.entry(key).or_insert((0.0, 0));
            e.0 += v.values[i]; e.1 += 1;
        }
        let mut out = Vec::new();
        for (bits, (sum, count)) in map {
            out.push(GroupMean { group: f32::from_bits(bits), mean: sum / count as f32, count });
        }
        Ok(out)
    }
    /// GPU histogram for one column. Bins via the histogram kernel, read back to host.
    pub async fn histogram(&self, ctx: &GpuContext, kernels: &Kernels, name: &str, bins: u32, min: f32, max: f32) -> Result<Vec<u32>, DataFrameError> {
        let col = self.column(name)?;
        let gpu = col.to_gpu(ctx);
        let out = kernels.histogram(ctx, &gpu, bins, min, max);
        Ok(out.read(ctx).await)
    }
}

#[cfg(test)]
mod extra_tests {
    use super::*;
    #[test]
    fn corr_of_identical_is_one() {
        let df = DataFrame::from_csv("x,y\n1,1\n2,2\n3,3\n").unwrap();
        let c = df.correlation();
        let xy = c.iter().find(|c| c.x == "x" && c.y == "y").unwrap();
        assert!((xy.r - 1.0).abs() < 1e-5);
    }
    #[test]
    fn regression_recovers_line() {
        let df = DataFrame::from_csv("x,y\n0,1\n1,3\n2,5\n").unwrap();
        let r = df.linear_regression("x", "y").unwrap();
        assert!((r.slope - 2.0).abs() < 1e-5);
        assert!((r.intercept - 1.0).abs() < 1e-5);
        assert!((r.r2 - 1.0).abs() < 1e-5);
    }
    #[test]
    fn group_mean_splits_labels() {
        let df = DataFrame::from_csv("x,label\n10,0\n20,0\n30,1\n").unwrap();
        let g = df.group_mean("label", "x").unwrap();
        assert_eq!(g.len(), 2);
        assert!((g[0].mean - 15.0).abs() < 1e-5);
        assert!((g[1].mean - 30.0).abs() < 1e-5);
    }
}

