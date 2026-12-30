//! Continuous uniform distribution, U(a, b) on the interval x in [a, b]
use crate::traits::{
    Cdf, DiscreteDistr, Entropy, HasDensity, InverseCdf, Kurtosis, Mean,
    Median, Parameterized, Sampleable, Skewness, Support, Variance,
};
use num::{FromPrimitive, Integer, ToPrimitive};
use rand::Rng;
use rand_distr::uniform::SampleUniform;
use std::fmt;
use std::sync::OnceLock;

pub trait DuParam: Integer + Copy {}
impl<T> DuParam for T where T: Integer + Copy {}

/// The number of values in [a, b]
fn n_values<T: DuParam + ToPrimitive>(a: T, b: T) -> f64 {
    b.to_f64().unwrap() - a.to_f64().unwrap() + 1.0
}

/// [Discrete uniform distribution](https://en.wikipedia.org/wiki/Discrete_uniform_distribution),
/// U(a, b) on the interval x in [a, b]
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Serialize, rkyv::Deserialize, rkyv::Archive)
)]
#[cfg_attr(feature = "serde1", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde1", serde(rename_all = "snake_case"))]
pub struct DiscreteUniform<T: DuParam> {
    a: T,
    b: T,
    /// Cached ln(b - a + 1)
    #[cfg_attr(feature = "serde1", serde(skip))]
    #[cfg_attr(feature = "rkyv", rkyv(with = rkyv::with::Skip))]
    ln_n_values: OnceLock<f64>,
}

impl<T: DuParam> PartialEq for DiscreteUniform<T> {
    fn eq(&self, other: &Self) -> bool {
        self.a == other.a && self.b == other.b
    }
}

impl<T: DuParam> Eq for DiscreteUniform<T> {}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "rkyv",
    derive(rkyv::Serialize, rkyv::Deserialize, rkyv::Archive)
)]
#[cfg_attr(feature = "serde1", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde1", serde(rename_all = "snake_case"))]
pub enum DiscreteUniformError {
    /// a is greater than or equal to b
    InvalidInterval,
}

pub struct DiscreteUniformParameters<T: DuParam> {
    pub a: T,
    pub b: T,
}

impl<T: DuParam> Parameterized for DiscreteUniform<T> {
    type Parameters = DiscreteUniformParameters<T>;

    fn emit_params(&self) -> Self::Parameters {
        Self::Parameters {
            a: self.a(),
            b: self.b(),
        }
    }

    fn from_params(params: Self::Parameters) -> Self {
        Self::new_unchecked(params.a, params.b)
    }
}

impl<T: DuParam> DiscreteUniform<T> {
    /// Create a new discreet uniform distribution
    ///
    /// # Arguments
    /// - a: lower bound
    /// - b : upper bound
    #[inline]
    pub fn new(a: T, b: T) -> Result<Self, DiscreteUniformError> {
        if a < b {
            Ok(Self::new_unchecked(a, b))
        } else {
            Err(DiscreteUniformError::InvalidInterval)
        }
    }

    /// Creates a new `DiscreteUniform` without checking whether the parameters
    /// are valid.
    #[inline]
    pub fn new_unchecked(a: T, b: T) -> Self {
        Self {
            a,
            b,
            ln_n_values: OnceLock::new(),
        }
    }

    /// Get lower bound parameter, a
    ///
    /// # Example
    ///
    /// ```rust
    /// # use rv::dist::DiscreteUniform;
    /// let du = DiscreteUniform::new(1_u8, 22_u8).unwrap();
    /// assert_eq!(du.a(), 1);
    /// ```
    #[inline]
    pub fn a(&self) -> T {
        self.a
    }

    /// Get upper bound parameter, a
    ///
    /// # Example
    ///
    /// ```rust
    /// # use rv::dist::DiscreteUniform;
    /// let du = DiscreteUniform::new(1_u8, 22_u8).unwrap();
    /// assert_eq!(du.b(), 22);
    /// ```
    #[inline]
    pub fn b(&self) -> T {
        self.b
    }
}

impl<T: DuParam + ToPrimitive> DiscreteUniform<T> {
    /// Evaluate or fetch cached ln(b - a + 1)
    #[inline]
    fn ln_n_values(&self) -> f64 {
        *self
            .ln_n_values
            .get_or_init(|| n_values(self.a, self.b).ln())
    }
}

impl<T> From<&DiscreteUniform<T>> for String
where
    T: DuParam + fmt::Display,
{
    fn from(u: &DiscreteUniform<T>) -> String {
        format!("DiscreteUniform({}, {})", u.a, u.b)
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
impl<T> fmt::Display for DiscreteUniform<T>
where
    T: DuParam + fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", String::from(self))
    }
}

impl<X, T> HasDensity<X> for DiscreteUniform<T>
where
    T: DuParam + SampleUniform + Copy + ToPrimitive,
    X: Integer + From<T>,
{
    fn ln_f(&self, x: &X) -> f64 {
        if *x >= X::from(self.a) && *x <= X::from(self.b) {
            -self.ln_n_values()
        } else {
            f64::NEG_INFINITY
        }
    }
}

impl<X, T> Sampleable<X> for DiscreteUniform<T>
where
    T: DuParam + SampleUniform + Copy,
    X: Integer + From<T>,
{
    fn draw<R: Rng>(&self, rng: &mut R) -> X {
        let d = rand::distr::Uniform::new_inclusive(self.a, self.b)
            .expect("By construction, this should be valid");
        X::from(rng.sample(d))
    }

    fn sample<R: Rng>(&self, n: usize, rng: &mut R) -> Vec<X> {
        let d = rand::distr::Uniform::new_inclusive(self.a, self.b)
            .expect("By construction, this should be valid");
        rng.sample_iter(&d).take(n).map(X::from).collect()
    }
}

impl<X, T> Support<X> for DiscreteUniform<T>
where
    X: Integer + From<T>,
    T: DuParam,
{
    fn supports(&self, x: &X) -> bool {
        X::from(self.a) <= *x && X::from(self.b) >= *x
    }
}

impl<X, T> DiscreteDistr<X> for DiscreteUniform<T>
where
    X: Integer + From<T>,
    T: DuParam + SampleUniform + Into<f64> + ToPrimitive,
{
}

impl<T> Entropy for DiscreteUniform<T>
where
    T: DuParam + ToPrimitive,
{
    fn entropy(&self) -> f64 {
        self.ln_n_values()
    }
}

impl<T> Mean<f64> for DiscreteUniform<T>
where
    T: DuParam + SampleUniform + Into<f64>,
{
    fn mean(&self) -> Option<f64> {
        let m = ((self.b + self.a).into()) / 2.0;
        Some(m)
    }
}

impl<T> Median<f64> for DiscreteUniform<T>
where
    T: DuParam + SampleUniform + Into<f64>,
{
    fn median(&self) -> Option<f64> {
        let m: f64 = (self.b + self.a).into() / 2.0;
        Some(m)
    }
}

impl<T> Variance<f64> for DiscreteUniform<T>
where
    T: DuParam + SampleUniform + ToPrimitive,
{
    fn variance(&self) -> Option<f64> {
        let n = n_values(self.a, self.b);
        Some(n.mul_add(n, -1.0) / 12.0)
    }
}

impl<X, T> Cdf<X> for DiscreteUniform<T>
where
    X: Integer + From<T> + ToPrimitive + Copy,
    T: DuParam + SampleUniform + ToPrimitive,
{
    fn cdf(&self, x: &X) -> f64 {
        if *x < X::from(self.a) {
            0.0
        } else if *x >= X::from(self.b) {
            1.0
        } else {
            let xf: f64 = (*x).to_f64().unwrap();
            let a: f64 = self.a.to_f64().unwrap();
            let b: f64 = self.b.to_f64().unwrap();

            (xf - a + 1.0) / (b - a + 1.0)
        }
    }
}

impl<X, T> InverseCdf<X> for DiscreteUniform<T>
where
    X: Integer + From<T> + FromPrimitive,
    T: DuParam + SampleUniform + ToPrimitive,
{
    fn invcdf(&self, p: f64) -> X {
        // The smallest x for which cdf(x) >= p
        let n = n_values(self.a, self.b);
        let k = ((p * n).ceil() - 1.0).clamp(0.0, (n - 1.0).max(0.0));
        // p * n can round up past a whole number, which puts k one too high
        let k = if k > 0.0 && k / n >= p { k - 1.0 } else { k };
        X::from(self.a) + X::from_f64(k).unwrap()
    }
}

impl<T: DuParam> Skewness for DiscreteUniform<T> {
    fn skewness(&self) -> Option<f64> {
        Some(0.0)
    }
}

impl<T: DuParam + ToPrimitive> Kurtosis for DiscreteUniform<T> {
    fn kurtosis(&self) -> Option<f64> {
        let n = n_values(self.a, self.b);
        let n2 = n * n;
        Some(-1.2 * (n2 + 1.0) / (n2 - 1.0))
    }
}

impl std::error::Error for DiscreteUniformError {}

#[cfg_attr(coverage_nightly, coverage(off))]
impl fmt::Display for DiscreteUniformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInterval => {
                write!(f, "a (lower) is greater than or equal to b (upper)")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::misc::ks_test;
    use crate::test_basic_impls;

    const TOL: f64 = 1E-12;
    const KS_PVAL: f64 = 0.2;
    const N_TRIES: usize = 5;

    test_basic_impls!(
        u32,
        DiscreteUniform<u32>,
        DiscreteUniform::new(0_u32, 10_u32).unwrap()
    );

    #[test]
    fn new() {
        let u = DiscreteUniform::new(0, 10).unwrap();
        assert!(u.a == 0);
        assert!(u.b == 10);
    }

    #[test]
    fn new_rejects_a_equal_to_b() {
        assert!(DiscreteUniform::new(5, 5).is_err());
    }

    #[test]
    fn new_rejects_a_gt_b() {
        assert!(DiscreteUniform::new(5, 1).is_err());
    }

    #[test]
    fn mean() {
        let m: f64 = DiscreteUniform::new(0, 10).unwrap().mean().unwrap();
        assert::close(m, 5.0, TOL);
    }

    #[test]
    fn median() {
        let m: f64 = DiscreteUniform::new(0, 10).unwrap().median().unwrap();
        assert::close(m, 5.0, TOL);
    }

    #[test]
    fn variance() {
        let v: f64 = DiscreteUniform::new(0, 10).unwrap().variance().unwrap();
        assert::close(v, 10.0, TOL);
    }

    #[test]
    fn entropy() {
        let h: f64 = DiscreteUniform::new(2, 4).unwrap().entropy();
        assert::close(h, 3.0_f64.ln(), TOL);
    }

    #[test]
    fn ln_pmf() {
        let u = DiscreteUniform::new(0, 10).unwrap();
        assert::close(u.ln_pmf(&2_u8), -(11.0_f64.ln()), TOL);
    }

    #[test]
    fn moments_and_entropy_agree_with_pmf() {
        let u = DiscreteUniform::new(3_u8, 9_u8).unwrap();
        let sum = |f: &dyn Fn(f64) -> f64| -> f64 {
            (0..=20_u8).map(|x| u.pmf(&x) * f(f64::from(x))).sum()
        };
        let mean: f64 = u.mean().unwrap();
        let var: f64 = u.variance().unwrap();
        assert::close(sum(&|_| 1.0), 1.0, TOL);
        assert::close(sum(&|x| x), mean, TOL);
        assert::close(sum(&|x| (x - mean).powi(2)), var, TOL);
        assert::close(
            sum(&|x| (x - mean).powi(4)) / (var * var) - 3.0,
            u.kurtosis().unwrap(),
            TOL,
        );
        assert::close(sum(&|_| 7.0_f64.ln()), u.entropy(), TOL);
    }

    #[test]
    fn invcdf_is_smallest_x_with_cdf_at_least_p() {
        let u = DiscreteUniform::new(0_u32, 9_u32).unwrap();
        for (p, x) in [
            (0.0, 0),
            (0.05, 0),
            (0.1, 0),
            (0.11, 1),
            (0.95, 9),
            (1.0, 9),
        ] {
            let y: u32 = u.invcdf(p);
            assert_eq!(y, x);
        }
    }

    #[test]
    fn cdf() {
        let u = DiscreteUniform::new(0_u32, 10_u32).unwrap();
        assert::close(u.cdf(&0_u32), 1.0 / 11.0, TOL);
        assert::close(u.cdf(&5_u32), 6.0 / 11.0, TOL);
        assert::close(u.cdf(&10_u32), 1.0, TOL);
    }

    #[test]
    fn cdf_inv_cdf_ident() {
        let mut rng = rand::rng();
        let ru = rand::distr::Uniform::new_inclusive(0_u32, 100_u32).unwrap();
        let u = DiscreteUniform::new(0_u32, 100_u32).unwrap();
        for _ in 0..100 {
            let x: u32 = rng.sample(ru);
            let cdf = u.cdf(&x);
            let y: u32 = u.invcdf(cdf);
            assert!(x == y);
        }
    }

    #[test]
    fn invcdf_inverts_cdf_for_every_value() {
        for b in 1..200_u32 {
            let u = DiscreteUniform::new(0, b).unwrap();
            for x in 0..=b {
                let y: u32 = u.invcdf(u.cdf(&x));
                assert_eq!(y, x, "b = {b}");
            }
        }
    }

    #[test]
    fn cached_value_does_not_affect_equality() {
        let u = DiscreteUniform::new(0_u32, 10_u32).unwrap();
        let v = u.clone();
        let _ = u.ln_pmf(&2_u32);
        assert_eq!(u, v);
    }

    #[cfg(feature = "serde1")]
    #[test]
    fn cached_value_is_not_serialized() {
        let u = DiscreteUniform::new(0_u32, 10_u32).unwrap();
        let _ = u.ln_pmf(&2_u32);
        let yaml = serde_yaml::to_string(&u).unwrap();
        assert!(!yaml.contains("ln_n_values"), "{yaml}");
        let v: DiscreteUniform<u32> = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(v.ln_pmf(&2_u32), u.ln_pmf(&2_u32));
    }

    #[test]
    fn draw_test() {
        let mut rng = rand::rng();
        let u = DiscreteUniform::new(0_u32, 100_u32).unwrap();
        let cdf = |x: u64| u.cdf(&x);

        // test is flaky, try a few times
        let passes = (0..N_TRIES).fold(0, |acc, _| {
            let xs: Vec<u64> = u.sample(1000, &mut rng);
            let (_, p) = ks_test(&xs, cdf);
            if p > KS_PVAL { acc + 1 } else { acc }
        });
        assert!(passes > 0);
    }

    #[test]
    fn emit_and_from_params_are_identity() {
        let dist_a = DiscreteUniform::new(0_u32, 10_u32).unwrap();
        let dist_b = DiscreteUniform::from_params(dist_a.emit_params());
        assert_eq!(dist_a, dist_b);
    }
}
