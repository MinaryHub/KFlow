//! Safe arithmetic expression and engineering unit parser for CFD/thermal inputs.
//!
//! Accepts plain numbers (`2.5`), expressions (`= 65 / 2` or `12 * 5.4`), and
//! numbers with engineering units (`65 W`, `25 C`, `300 K`, `120 CFM`, `50 mm`,
//! `2.5 m/s`, `15 L/min`, `1.2 kPa`). Never calls `eval`; parses via a small
//! recursive-descent parser and converts to KFlow's internal SI conventions:
//! - Length: `m`
//! - Velocity: `m/s`
//! - Volumetric flow rate: `m^3/s`
//! - Temperature: `°C` (Celsius at UI/model boundary; solver converts `K = °C + 273.15` where needed)
//! - Temperature difference: `K` (= `Δ°C`)
//! - Power / Heat rate: `W`
//! - Pressure: `Pa`

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantityKind {
    Length,
    Velocity,
    FlowRate,
    TemperatureC,
    Power,
    Pressure,
    Dimensionless,
}

impl QuantityKind {
    pub fn default_suffix(self) -> &'static str {
        match self {
            Self::Length => "m",
            Self::Velocity => "m/s",
            Self::FlowRate => "m³/s",
            Self::TemperatureC => "°C",
            Self::Power => "W",
            Self::Pressure => "Pa",
            Self::Dimensionless => "",
        }
    }
}

/// Parses a user input string (with optional `=` prefix and trailing unit) into
/// KFlow's canonical unit for `kind`.
pub fn parse_quantity(input: &str, kind: QuantityKind) -> Result<f32, String> {
    let trimmed = input.trim().trim_start_matches('=').trim();
    if trimmed.is_empty() {
        return Err("empty input".into());
    }

    // Split numeric expression prefix from trailing unit characters.
    // Note: units can start after the last digit or closing parenthesis, except
    // scientific notation `1e-5` / `1E+3`.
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

    convert_unit(raw, unit_part, kind).map(|v| v as f32)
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
        QuantityKind::TemperatureC => match u.as_str() {
            "C" | "°C" | "℃" | "c" => Ok(val),
            "K" | "k" => Ok(val - 273.15),
            "F" | "°F" | "℉" | "f" => Ok((val - 32.0) * (5.0 / 9.0)),
            _ => Err(format!("unknown temperature unit `{unit}`")),
        },
        QuantityKind::Power => match u.to_ascii_lowercase().as_str() {
            "w" => Ok(val),
            "mw" => Ok(val * 1e-3),
            "kw" => Ok(val * 1e3),
            "btu/h" | "btuh" => Ok(val * 0.293_071_07),
            _ => Err(format!("unknown power unit `{unit}`")),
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

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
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
    let mut p = Parser {
        s: expr.as_bytes(),
        pos: 0,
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
        assert!((parse_quantity("65 W", QuantityKind::Power).unwrap() - 65.0).abs() < 1e-5);
        assert!((parse_quantity("= 0.065 kW", QuantityKind::Power).unwrap() - 65.0).abs() < 1e-4);
        assert!((parse_quantity("300 K", QuantityKind::TemperatureC).unwrap() - 26.85).abs() < 1e-2);
        assert!((parse_quantity("50 mm", QuantityKind::Length).unwrap() - 0.05).abs() < 1e-6);
        assert!((parse_quantity("36 km/h", QuantityKind::Velocity).unwrap() - 10.0).abs() < 1e-4);
        assert!(
            (parse_quantity("= (10 + 5) * 2 m/s", QuantityKind::Velocity).unwrap() - 30.0).abs()
                < 1e-5
        );
    }
}
