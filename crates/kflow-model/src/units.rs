//! Safe arithmetic expression and engineering unit parser for pure fluid CFD inputs.
//!
//! Accepts plain numbers (`2.5`), expressions (`= 15 / 2` or `12 * 5.4`), and
//! numbers with engineering units (`120 CFM`, `50 mm`, `2.5 m/s`, `15 L/min`, `1.2 kPa`).
//! Converts to KFlow's internal SI conventions:
//! - Length: `m`
//! - Velocity: `m/s`
//! - Volumetric flow rate: `m^3/s`
//! - Pressure: `Pa`

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantityKind {
    Length,
    Velocity,
    FlowRate,
    Pressure,
    Dimensionless,
}

impl QuantityKind {
    pub fn default_suffix(self) -> &'static str {
        match self {
            Self::Length => "m",
            Self::Velocity => "m/s",
            Self::FlowRate => "m³/s",
            Self::Pressure => "Pa",
            Self::Dimensionless => "",
        }
    }
}

/// Parses a user input string (with optional `=` prefix and trailing unit) into
/// KFlow's canonical SI unit for `kind`.
pub fn parse_quantity(input: &str, kind: QuantityKind) -> Result<f32, String> {
    let trimmed = input.trim().trim_start_matches('=').trim();
    if trimmed.is_empty() {
        return Err("empty input".into());
    }

    let bytes = trimmed.as_bytes();
    let mut split_idx = bytes.len();
    let mut i = bytes.len();
    while i > 0 {
        let ch = trimmed[..i].chars().next_back().unwrap();
        if ch.is_ascii_digit() || ch == ')' || ch == '.' {
            split_idx = i;
            break;
        }
        i -= ch.len_utf8();
    }

    let expr_part = trimmed[..split_idx].trim();
    let unit_part = trimmed[split_idx..].trim();
    if expr_part.is_empty() {
        return Err(format!("invalid number in `{input}`"));
    }

    let raw = eval_expr(expr_part)?;
    if !raw.is_finite() {
        return Err("non-finite value".into());
    }

    let v = convert_unit(raw, unit_part, kind)? as f32;
    if !v.is_finite() {
        return Err("value out of range".into());
    }
    Ok(v)
}

fn convert_unit(val: f64, unit: &str, kind: QuantityKind) -> Result<f64, String> {
    if unit.is_empty() {
        return Ok(val);
    }
    let u = unit.replace(' ', "");
    match kind {
        QuantityKind::Length => match u.to_ascii_lowercase().as_str() {
            "m" => Ok(val),
            "cm" => Ok(val * 1e-2),
            "mm" => Ok(val * 1e-3),
            "um" | "µm" => Ok(val * 1e-6),
            "in" | "inch" => Ok(val * 0.0254),
            "ft" => Ok(val * 0.3048),
            _ => Err(format!("unknown length unit `{unit}`")),
        },
        QuantityKind::Velocity => match u.to_ascii_lowercase().as_str() {
            "m/s" | "mps" => Ok(val),
            "cm/s" => Ok(val * 1e-2),
            "mm/s" => Ok(val * 1e-3),
            "km/h" | "kmh" | "kph" => Ok(val / 3.6),
            "mph" => Ok(val * 0.44704),
            "ft/min" | "fpm" => Ok(val * 0.00508),
            _ => Err(format!("unknown velocity unit `{unit}`")),
        },
        QuantityKind::FlowRate => match u.to_ascii_lowercase().as_str() {
            "m3/s" | "m³/s" | "cms" => Ok(val),
            "m3/h" | "m³/h" | "cmh" => Ok(val / 3600.0),
            "l/min" | "lpm" => Ok(val / 60_000.0),
            "l/s" => Ok(val * 1e-3),
            "cfm" => Ok(val * 0.000_471_947_45),
            _ => Err(format!("unknown flow rate unit `{unit}`")),
        },
        QuantityKind::Pressure => match u.to_ascii_lowercase().as_str() {
            "pa" => Ok(val),
            "kpa" => Ok(val * 1e3),
            "mpa" => Ok(val * 1e6),
            "bar" => Ok(val * 1e5),
            "mbar" | "hpa" => Ok(val * 100.0),
            "atm" => Ok(val * 101_325.0),
            "mmh2o" | "mmaq" => Ok(val * 9.80665),
            "psi" => Ok(val * 6894.757),
            _ => Err(format!("unknown pressure unit `{unit}`")),
        },
        QuantityKind::Dimensionless => {
            if u == "%" {
                Ok(val * 0.01)
            } else {
                Err(format!("unexpected unit `{unit}`"))
            }
        }
    }
}

/// Maximum nesting of parentheses / unary signs accepted by the expression parser.
/// Prevents stack overflow (process abort) on pathological user input like `((((...` .
const MAX_EXPR_DEPTH: usize = 64;

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.s.len() && self.s[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.s.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            if op == b'+' || op == b'-' {
                self.pos += 1;
                let rhs = self.parse_term()?;
                lhs = if op == b'+' { lhs + rhs } else { lhs - rhs };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_factor()?;
        while let Some(op) = self.peek() {
            if op == b'*' || op == b'/' {
                self.pos += 1;
                let rhs = self.parse_factor()?;
                if op == b'/' && rhs.abs() < 1e-30 {
                    return Err("division by zero".into());
                }
                lhs = if op == b'*' { lhs * rhs } else { lhs / rhs };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        self.depth += 1;
        if self.depth > MAX_EXPR_DEPTH {
            return Err("expression nested too deeply".into());
        }
        let out = self.parse_factor_inner();
        self.depth -= 1;
        out
    }

    fn parse_factor_inner(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_factor()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }
            Some(b'(') => {
                self.pos += 1;
                let val = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("unclosed parenthesis".into());
                }
                self.pos += 1;
                Ok(val)
            }
            Some(_) => self.parse_number(),
            None => Err("unexpected end of expression".into()),
        }
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.s.len()
            && (self.s[self.pos].is_ascii_digit() || self.s[self.pos] == b'.')
        {
            self.pos += 1;
        }
        if self.pos < self.s.len() && (self.s[self.pos] == b'e' || self.s[self.pos] == b'E') {
            self.pos += 1;
            if self.pos < self.s.len() && (self.s[self.pos] == b'+' || self.s[self.pos] == b'-') {
                self.pos += 1;
            }
            while self.pos < self.s.len() && self.s[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos == start {
            return Err("expected number".into());
        }
        let token = std::str::from_utf8(&self.s[start..self.pos]).map_err(|e| e.to_string())?;
        token.parse::<f64>().map_err(|e| e.to_string())
    }
}

fn eval_expr(expr: &str) -> Result<f64, String> {
    if expr.len() > 4096 {
        return Err("expression too long".into());
    }
    let mut p = Parser {
        s: expr.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_expr()?;
    p.skip_ws();
    if p.pos != p.s.len() {
        return Err(format!("unexpected trailing characters in `{expr}`"));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_units_and_expressions() {
        assert!((parse_quantity("1.5 kPa", QuantityKind::Pressure).unwrap() - 1500.0).abs() < 1e-3);
        // Pathological nesting must be rejected gracefully instead of overflowing the stack
        let deep = format!("{}1{}", "(".repeat(5000), ")".repeat(5000));
        assert!(parse_quantity(&deep, QuantityKind::Velocity).is_err());
        let signs = format!("{}5 m/s", "-".repeat(3000));
        assert!(parse_quantity(&signs, QuantityKind::Velocity).is_err());
        assert!(parse_quantity("1 / 0 m/s", QuantityKind::Velocity).is_err());
        assert!((parse_quantity("120 CFM", QuantityKind::FlowRate).unwrap() - 0.0566337).abs() < 1e-4);
        assert!((parse_quantity("50 mm", QuantityKind::Length).unwrap() - 0.05).abs() < 1e-6);
        assert!((parse_quantity("36 km/h", QuantityKind::Velocity).unwrap() - 10.0).abs() < 1e-4);
        assert!(
            (parse_quantity("= (10 + 5) * 2 m/s", QuantityKind::Velocity).unwrap() - 30.0).abs()
                < 1e-5
        );
    }
}
