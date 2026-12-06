//! Compiled numeric kernel for bondpricer.
//!
//! Three entry points, each a line-for-line port of the NumPy reference so the two backends can
//! be compared: batched yield evaluation, batched safeguarded-Newton yield solve, and the
//! Hull-White lattice value.  Rows are stored in CSR layout (flat arrays plus offsets), so there is
//! no zero padding.  Rows are independent and every row accumulates left to right, which makes a
//! result bitwise independent of thread count and of which other rows share the batch.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const MAX_ITER: usize = 200;
const X_TOL: f64 = 1e-15;

#[derive(Clone, Copy)]
struct Eval {
    price: f64,
    d1: f64,
    d2: f64,
    mac_num: f64,
}

/// Dirty price and analytic derivatives for one row.
///
/// With g = 1 + w*y/f (w = 0 for compounding rows, so g == 1 exactly): P = D / g where D is the
/// compound sum; derivatives follow by the quotient rule.  Same algebra as the NumPy kernel.
#[inline]
fn eval_row(y: f64, expo: &[f64], cash: &[f64], freq: f64, simple_w: f64) -> Eval {
    let base = 1.0 + y / freq;
    let lb = base.ln();
    let (mut d, mut s1, mut s2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&e, &c) in expo.iter().zip(cash.iter()) {
        let pv = c * (-e * lb).exp();
        d += pv;
        s1 += pv * e;
        s2 += pv * (e * (e + 1.0));
    }
    let d1 = -s1 / (freq * base);
    let d2 = s2 / (freq * freq * base * base);
    let g = 1.0 + simple_w * y / freq;
    let gp = simple_w / freq;
    let price = d / g;
    let dp = d1 / g - d * gp / (g * g);
    let ddp = d2 / g - 2.0 * d1 * gp / (g * g) + 2.0 * d * gp * gp / (g * g * g);
    Eval {
        price,
        d1: dp,
        d2: ddp,
        mac_num: -dp * freq * base,
    }
}

/// Safeguarded Newton for a strictly decreasing f(y) = P(y) - target: keep a sign-change
/// bracket and bisect whenever the Newton step leaves it.  Mirrors `rtsafe_decreasing`.
#[allow(clippy::too_many_arguments)]
fn solve_row(
    target: f64,
    f_tol: f64,
    expo: &[f64],
    cash: &[f64],
    freq: f64,
    simple_w: f64,
    lo: f64,
    hi: f64,
    x0: f64,
) -> (f64, bool) {
    let f_at = |x: f64| {
        let e = eval_row(x, expo, cash, freq, simple_w);
        (e.price - target, e.d1)
    };
    let (f_lo, _) = f_at(lo);
    let (f_hi, _) = f_at(hi);
    let x_start = x0.clamp(lo + 1e-9, hi - 1e-9);
    if !(f_lo.is_finite() && f_hi.is_finite() && f_lo > 0.0 && f_hi < 0.0) {
        return (x_start, false);
    }
    let (mut lo_a, mut hi_a, mut x) = (lo, hi, x_start);
    for _ in 0..MAX_ITER {
        let (f, df) = f_at(x);
        if f.abs() <= f_tol {
            return (x, true);
        }
        if f > 0.0 {
            lo_a = x;
        } else {
            hi_a = x;
        }
        let newton = x - f / df;
        let use_bisect = !newton.is_finite() || newton <= lo_a || newton >= hi_a || df == 0.0;
        let x_new = if use_bisect {
            0.5 * (lo_a + hi_a)
        } else {
            newton
        };
        let scale = X_TOL * 1.0_f64.max(x.abs());
        if (x_new - x).abs() <= scale || (hi_a - lo_a) <= scale {
            return (x, true);
        }
        x = x_new;
    }
    (x, false)
}

fn check_csr(offsets: &[i64], n_flat: usize, n_rows: usize) -> PyResult<()> {
    if offsets.len() != n_rows + 1 || offsets[0] != 0 || offsets[n_rows] as usize != n_flat {
        return Err(PyValueError::new_err(
            "offsets must have n_rows + 1 entries spanning the flat arrays",
        ));
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err("offsets must be non-decreasing"));
    }
    Ok(())
}

fn row_slice<'a>(flat: &'a [f64], offsets: &[i64], i: usize) -> &'a [f64] {
    &flat[offsets[i] as usize..offsets[i + 1] as usize]
}

type SolveOut<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>);

type EvalOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Batched dirty price, dP/dy, d2P/dy2 and sum(pv * exponent) for CSR rows.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn yield_evaluate<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<f64>,
    expo: PyReadonlyArray1<f64>,
    cash: PyReadonlyArray1<f64>,
    offsets: PyReadonlyArray1<i64>,
    freq: PyReadonlyArray1<f64>,
    simple_w: PyReadonlyArray1<f64>,
) -> PyResult<EvalOut<'py>> {
    let (y, expo, cash) = (y.as_slice()?, expo.as_slice()?, cash.as_slice()?);
    let (offsets, freq, sw) = (offsets.as_slice()?, freq.as_slice()?, simple_w.as_slice()?);
    let n = y.len();
    if freq.len() != n || sw.len() != n || expo.len() != cash.len() {
        return Err(PyValueError::new_err("array length mismatch"));
    }
    check_csr(offsets, cash.len(), n)?;
    let out: Vec<Eval> = py.detach(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                eval_row(
                    y[i],
                    row_slice(expo, offsets, i),
                    row_slice(cash, offsets, i),
                    freq[i],
                    sw[i],
                )
            })
            .collect()
    });
    Ok((
        out.iter()
            .map(|e| e.price)
            .collect::<Vec<_>>()
            .into_pyarray(py),
        out.iter()
            .map(|e| e.d1)
            .collect::<Vec<_>>()
            .into_pyarray(py),
        out.iter()
            .map(|e| e.d2)
            .collect::<Vec<_>>()
            .into_pyarray(py),
        out.iter()
            .map(|e| e.mac_num)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    ))
}

/// Batched yield solve.  Rows with `mode_price` false pass `target` through as the yield.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn yield_solve<'py>(
    py: Python<'py>,
    target: PyReadonlyArray1<f64>,
    mode_price: PyReadonlyArray1<bool>,
    expo: PyReadonlyArray1<f64>,
    cash: PyReadonlyArray1<f64>,
    offsets: PyReadonlyArray1<i64>,
    freq: PyReadonlyArray1<f64>,
    simple_w: PyReadonlyArray1<f64>,
    lo: f64,
    hi: f64,
    x0: f64,
) -> PyResult<SolveOut<'py>> {
    let (target, mode) = (target.as_slice()?, mode_price.as_slice()?);
    let (expo, cash, offsets) = (expo.as_slice()?, cash.as_slice()?, offsets.as_slice()?);
    let (freq, sw) = (freq.as_slice()?, simple_w.as_slice()?);
    let n = target.len();
    if mode.len() != n || freq.len() != n || sw.len() != n || expo.len() != cash.len() {
        return Err(PyValueError::new_err("array length mismatch"));
    }
    check_csr(offsets, cash.len(), n)?;
    let out: Vec<(f64, bool)> = py.detach(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                if !mode[i] {
                    return (target[i], true);
                }
                let f_tol = 1e-12 * 1.0_f64.max(target[i]);
                solve_row(
                    target[i],
                    f_tol,
                    row_slice(expo, offsets, i),
                    row_slice(cash, offsets, i),
                    freq[i],
                    sw[i],
                    lo,
                    hi,
                    x0,
                )
            })
            .collect()
    });
    Ok((
        out.iter().map(|r| r.0).collect::<Vec<_>>().into_pyarray(py),
        out.iter().map(|r| r.1).collect::<Vec<_>>().into_pyarray(py),
    ))
}

struct Step {
    dt: f64,
    dx: f64,
    j0: i64,         // index of the first node at this step
    child: Vec<i64>, // centre child index per node, in the next step's index space
    pu: Vec<f64>,
    pm: Vec<f64>,
    pd: Vec<f64>,
    n_nodes: usize,
}

fn build_steps(times: &[f64], a: f64, sigma: f64) -> Result<(Vec<Step>, i64, usize), String> {
    let mut steps: Vec<Step> = Vec::with_capacity(times.len().saturating_sub(1));
    let (mut j0, mut n_nodes, mut dx) = (0_i64, 1_usize, 0.0_f64);
    for w in times.windows(2) {
        let dt = w[1] - w[0];
        let var = if a < 1e-12 {
            sigma * sigma * dt
        } else {
            sigma * sigma * (1.0 - (-2.0 * a * dt).exp()) / (2.0 * a)
        };
        let dxn = (3.0 * var).sqrt();
        let (mut child, mut pu, mut pm, mut pd) = (
            Vec::with_capacity(n_nodes),
            Vec::with_capacity(n_nodes),
            Vec::with_capacity(n_nodes),
            Vec::with_capacity(n_nodes),
        );
        let (mut kmin, mut kmax) = (i64::MAX, i64::MIN);
        for m in 0..n_nodes {
            let j = j0 + m as i64;
            let mu = j as f64 * dx * (-a * dt).exp();
            let k = (mu / dxn).round_ties_even() as i64;
            let e = (mu - k as f64 * dxn) / dxn;
            let (u, d, mid) = (
                (1.0 / 3.0 + e * e + e) / 2.0,
                (1.0 / 3.0 + e * e - e) / 2.0,
                2.0 / 3.0 - e * e,
            );
            if u.min(d).min(mid) < -1e-12 {
                return Err("negative branching probability".to_string());
            }
            kmin = kmin.min(k);
            kmax = kmax.max(k);
            child.push(k);
            pu.push(u);
            pm.push(mid);
            pd.push(d);
        }
        steps.push(Step {
            dt,
            dx,
            j0,
            child,
            pu,
            pm,
            pd,
            n_nodes,
        });
        j0 = kmin - 1;
        n_nodes = (kmax - kmin + 3) as usize;
        dx = dxn;
    }
    Ok((steps, j0, n_nodes))
}

/// Hull-White lattice value of a cash-flow stream with optional Bermudan exercise.
///
/// `p` are the discount factors at `times` (any OAS shift already applied); `cash[i]` is paid at
/// lattice time i; `ex_kind[i]` is 0 none, 1 issuer call, 2 holder put with price `ex_price[i]`.
/// Returns (value with exercise, value without exercise), sharing one calibration.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hw_value(
    py: Python<'_>,
    times: PyReadonlyArray1<f64>,
    a: f64,
    sigma: f64,
    p: PyReadonlyArray1<f64>,
    cash: PyReadonlyArray1<f64>,
    ex_kind: PyReadonlyArray1<i64>,
    ex_price: PyReadonlyArray1<f64>,
) -> PyResult<(f64, f64)> {
    let (times, p, cash) = (times.as_slice()?, p.as_slice()?, cash.as_slice()?);
    let (ex_kind, ex_price) = (ex_kind.as_slice()?, ex_price.as_slice()?);
    let n = times.len().saturating_sub(1);
    if n == 0
        || p.len() != n + 1
        || cash.len() != n + 1
        || ex_kind.len() != n + 1
        || ex_price.len() != n + 1
    {
        return Err(PyValueError::new_err(
            "lattice arrays must have n + 1 entries and n >= 1",
        ));
    }
    if sigma <= 0.0 || a < 0.0 {
        return Err(PyValueError::new_err(
            "Hull-White needs sigma > 0 and a >= 0",
        ));
    }
    py.detach(|| -> Result<(f64, f64), String> {
        let (steps, final_j0, final_n) = build_steps(times, a, sigma)?;
        // Forward induction: alpha_i makes the tree discount bond to t_{i+1} match p[i+1].
        let mut alpha = vec![0.0_f64; n];
        let mut q = vec![1.0_f64];
        for (i, s) in steps.iter().enumerate() {
            let mut sum = 0.0;
            for (m, &qm) in q.iter().enumerate() {
                sum += qm * (-((s.j0 + m as i64) as f64) * s.dx * s.dt).exp();
            }
            alpha[i] = (sum / p[i + 1]).ln() / s.dt;
            let (next_j0, next_n) = if i + 1 < n {
                (steps[i + 1].j0, steps[i + 1].n_nodes)
            } else {
                (final_j0, final_n)
            };
            let mut qn = vec![0.0_f64; next_n];
            for (m, &qm) in q.iter().enumerate() {
                let w = qm * (-(alpha[i] + (s.j0 + m as i64) as f64 * s.dx) * s.dt).exp();
                let c = (s.child[m] - next_j0) as usize;
                qn[c + 1] += w * s.pu[m];
                qn[c] += w * s.pm[m];
                qn[c - 1] += w * s.pd[m];
            }
            q = qn;
        }
        let run = |with_exercise: bool| -> f64 {
            let mut v = vec![cash[n]; final_n];
            for i in (0..n).rev() {
                let s = &steps[i];
                let next_j0 = if i + 1 < n { steps[i + 1].j0 } else { final_j0 };
                let mut nv = Vec::with_capacity(s.n_nodes);
                for m in 0..s.n_nodes {
                    let c = (s.child[m] - next_j0) as usize;
                    let cont = s.pu[m] * v[c + 1] + s.pm[m] * v[c] + s.pd[m] * v[c - 1];
                    let mut val =
                        cont * (-(alpha[i] + (s.j0 + m as i64) as f64 * s.dx) * s.dt).exp();
                    if with_exercise {
                        match ex_kind[i] {
                            1 => val = val.min(ex_price[i]),
                            2 => val = val.max(ex_price[i]),
                            _ => {}
                        }
                    }
                    nv.push(val + cash[i]);
                }
                v = nv;
            }
            v[0]
        };
        Ok((run(true), run(false)))
    })
    .map_err(PyValueError::new_err)
}

#[pyfunction]
fn thread_count() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn bondpricer_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(yield_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(yield_solve, m)?)?;
    m.add_function(wrap_pyfunction!(hw_value, m)?)?;
    m.add_function(wrap_pyfunction!(thread_count, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_bond_prices_at_par() {
        // 2 semiannual 5% coupons at 5% yield on a coupon date: price 100
        let expo = [1.0, 2.0];
        let cash = [2.5, 102.5];
        let e = eval_row(0.05, &expo, &cash, 2.0, 0.0);
        assert!((e.price - 100.0).abs() < 1e-12);
    }

    #[test]
    fn solve_recovers_yield_and_is_bitwise_repeatable() {
        let expo: Vec<f64> = (0..20).map(|k| 0.37 + k as f64).collect();
        let mut cash = vec![3.0; 20];
        cash[19] += 100.0;
        let target = eval_row(0.043, &expo, &cash, 2.0, 0.0).price;
        let (y1, ok1) = solve_row(
            target,
            1e-12 * target,
            &expo,
            &cash,
            2.0,
            0.0,
            -0.5,
            10.0,
            0.05,
        );
        let (y2, _) = solve_row(
            target,
            1e-12 * target,
            &expo,
            &cash,
            2.0,
            0.0,
            -0.5,
            10.0,
            0.05,
        );
        assert!(ok1 && (y1 - 0.043).abs() < 1e-12 && y1.to_bits() == y2.to_bits());
    }

    #[test]
    fn simple_stub_derivatives_match_finite_differences() {
        let expo = [0.0, 1.0, 2.0, 3.0];
        let cash = [2.0, 2.0, 2.0, 102.0];
        let (y, h) = (0.05, 1e-6);
        let e = eval_row(y, &expo, &cash, 2.0, 0.4);
        let (up, dn) = (
            eval_row(y + h, &expo, &cash, 2.0, 0.4),
            eval_row(y - h, &expo, &cash, 2.0, 0.4),
        );
        assert!((e.d1 - (up.price - dn.price) / (2.0 * h)).abs() < 1e-6);
    }
}
