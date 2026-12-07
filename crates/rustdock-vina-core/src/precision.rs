use std::fmt;
use std::str::FromStr;

/// Controls numerical precision and fast-math trade-offs during stochastic search.
///
/// Final explicit refinement (`Vina::finalize_poses`) always runs in exact IEEE-754 `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchPrecision {
    /// Strict IEEE-754 `f64` bit-exact CPU search (matches reference arithmetic order and Boost MT19937).
    #[default]
    Exact,
    /// Approximate high-throughput search (fast RNG, relaxed math / Metal fast-math when enabled).
    /// Final explicit refinement still runs in exact `f64`.
    Fast,
}

impl SearchPrecision {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fast => "fast",
        }
    }

    #[inline]
    pub const fn is_fast(self) -> bool {
        matches!(self, Self::Fast)
    }
}

impl fmt::Display for SearchPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SearchPrecision {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "exact" => Ok(Self::Exact),
            "fast" => Ok(Self::Fast),
            _ => Err("--precision must be exact or fast".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_display_and_parse_roundtrip() {
        assert_eq!(SearchPrecision::default(), SearchPrecision::Exact);
        assert_eq!(SearchPrecision::Exact.as_str(), "exact");
        assert_eq!(SearchPrecision::Fast.as_str(), "fast");
        assert!(!SearchPrecision::Exact.is_fast());
        assert!(SearchPrecision::Fast.is_fast());
        assert_eq!(format!("{}", SearchPrecision::Exact), "exact");
        assert_eq!(format!("{}", SearchPrecision::Fast), "fast");
        assert_eq!(
            "exact".parse::<SearchPrecision>().unwrap(),
            SearchPrecision::Exact
        );
        assert_eq!(
            "fast".parse::<SearchPrecision>().unwrap(),
            SearchPrecision::Fast
        );
        assert!("invalid".parse::<SearchPrecision>().is_err());
        assert!("EXACT".parse::<SearchPrecision>().is_err());
    }
}
