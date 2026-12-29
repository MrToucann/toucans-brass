//! Physical-modelling percussion: damped modal banks excited by short filtered noise strikes.
//! Deterministic mono buffers at `RATE`, peak-normalised, ending in silence.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use crate::audio::{self, CasingKind, RATE};
use crate::brass::{Rng, SurfaceType};

pub const VARIANTS: usize = 4;
const PEAK: f32 = 0.9;
const MS: f32 = RATE as f32 / 1000.0;
/// Inharmonic mode ratios of a thin-walled brass tube.
const BRASS_MODES: [f32; 12] = [1.00, 1.37, 1.79, 2.24, 2.68, 3.19, 3.63, 4.17, 4.71, 5.29, 5.93, 6.61];

/// RBJ cookbook biquad.
#[derive(Default)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    x: [f32; 2],
    y: [f32; 2],
}

impl Biquad {
    fn lowpass(freq: f32, q: f32) -> Self {
        let mut f = Self::default();
        let (cos, alpha) = Self::angle(freq, q);
        f.set([(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0], cos, alpha);
        f
    }

    fn bandpass(freq: f32, q: f32) -> Self {
        let mut f = Self::default();
        f.tune(freq, q);
        f
    }

    /// Retunes as a bandpass without clearing the filter state.
    fn tune(&mut self, freq: f32, q: f32) {
        let (cos, alpha) = Self::angle(freq, q);
        self.set([alpha, 0.0, -alpha], cos, alpha);
    }

    fn angle(freq: f32, q: f32) -> (f32, f32) {
        let w = TAU * freq / RATE as f32;
        (w.cos(), w.sin() / (2.0 * q))
    }

    fn set(&mut self, b: [f32; 3], cos: f32, alpha: f32) {
        let a0 = 1.0 + alpha;
        self.b = b.map(|v| v / a0);
        self.a = [-2.0 * cos / a0, (1.0 - alpha) / a0];
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.b[1] * self.x[0] + self.b[2] * self.x[1]
            - self.a[0] * self.y[0]
            - self.a[1] * self.y[1];
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

struct Canvas {
    out: Vec<f32>,
    rng: Rng,
}

impl Canvas {
    fn new(length_ms: f32, seed: usize) -> Self {
        let seed = (seed as u32 + 1).wrapping_mul(0x9E37_79B9);
        Self { out: vec![0.0; (length_ms * MS) as usize], rng: Rng::seeded(seed) }
    }

    fn jitter(&mut self, value: f32, amount: f32) -> f32 {
        value * self.rng.range(1.0 - amount, 1.0 + amount)
    }

    /// One exponentially damped resonance; `tau_ms` is its e-folding time.
    fn mode(&mut self, at_ms: f32, freq: f32, amp: f32, tau_ms: f32) {
        if freq >= 0.45 * RATE as f32 {
            return;
        }
        let start = (at_ms * MS) as usize;
        let len = (7.0 * tau_ms * MS) as usize;
        for (i, sample) in self.out.iter_mut().skip(start).take(len).enumerate() {
            let t = i as f32 / MS;
            *sample += (TAU * freq * t / 1000.0).sin() * amp * (-t / tau_ms).exp();
        }
    }

    /// Filtered noise transient scaled so its peak is `amp`.
    fn strike(&mut self, at_ms: f32, mut filter: Biquad, amp: f32, tau_ms: f32) {
        let start = (at_ms * MS) as usize;
        // Extra tail lets narrow filters ring out.
        let len = ((8.0 * tau_ms + 3.0) * MS) as usize;
        let burst: Vec<f32> = (0..len)
            .map(|i| filter.run(self.rng.range(-1.0, 1.0) * (-(i as f32 / MS) / tau_ms).exp()))
            .collect();
        let peak = burst.iter().fold(0.0f32, |m, s| m.max(s.abs())).max(1e-6);
        for (sample, b) in self.out.iter_mut().skip(start).zip(burst) {
            *sample += b * amp / peak;
        }
    }

    /// Droplet: an upward chirp with matching swept noise, then a splash hiss.
    fn plop(&mut self, amp: f32, pitch: f32) {
        let pitch = self.jitter(pitch, 0.08);
        let mut filter = Biquad::bandpass(900.0 * pitch, 4.0);
        let sweep_ms = self.rng.range(30.0, 45.0);
        let mut phase = 0.0f32;
        for (i, sample) in self.out.iter_mut().enumerate() {
            let t = i as f32 / MS;
            let freq = pitch * (900.0 + 1500.0 * (t / sweep_ms).min(1.0));
            filter.tune(freq, 4.0);
            phase = (phase + TAU * freq / RATE as f32) % TAU;
            let env = (t / 2.0).min(1.0) * (-t / 22.0).exp();
            let noise = filter.run(self.rng.range(-1.0, 1.0));
            *sample += amp * env * (0.8 * phase.sin() + noise);
        }
        let hiss = self.rng.range(4000.0, 6000.0);
        self.strike(4.0, Biquad::bandpass(hiss, 1.1), 0.3 * amp, 12.0);
    }

    fn lowpass(&mut self, freq: f32) {
        let mut filter = Biquad::lowpass(freq, FRAC_1_SQRT_2);
        for sample in &mut self.out {
            *sample = filter.run(*sample);
        }
    }

    fn finish(mut self) -> Vec<f32> {
        let peak = self.out.iter().fold(0.0f32, |m, s| m.max(s.abs())).max(1e-6);
        let len = self.out.len();
        let fade = (len / 5).max(1);
        for (i, sample) in self.out.iter_mut().enumerate() {
            *sample *= PEAK / peak * ((len - 1 - i) as f32 / fade as f32).min(1.0);
        }
        self.out
    }
}

/// The ringing brass tube itself: fast-damped high modes over a longer upper-mid shimmer.
fn ring(c: &mut Canvas, at_ms: f32, base: f32, amp: f32, damping: f32) {
    for (i, ratio) in BRASS_MODES.into_iter().enumerate() {
        let freq = c.jitter(base * ratio, 0.015);
        let level = amp * c.rng.range(0.5, 1.0) / (1.0 + 0.22 * i as f32);
        let tau = if i < 3 {
            c.rng.range(35.0, 85.0)
        } else {
            c.jitter(28.0 - 2.4 * (i - 3) as f32, 0.1).clamp(6.0, 28.0)
        };
        c.mode(at_ms, freq, 0.3 * level, tau * damping);
    }
}

fn brass(c: &mut Canvas, base: f32, surface: SurfaceType) {
    use SurfaceType as S;
    match surface {
        S::Concrete => {
            ring(c, 0.0, base, 1.0, 1.0);
            let mineral = c.rng.range(6000.0, 10_000.0);
            c.strike(0.0, Biquad::bandpass(mineral, 1.2), 0.9, 0.25);
            let click = c.jitter(1800.0, 0.1);
            c.strike(0.0, Biquad::bandpass(click, 3.0), 0.3, 0.3);
            let mut at = 0.0;
            let mut level = 0.28;
            for _ in 0..1 + usize::from(c.rng.range(0.0, 1.0) > 0.5) {
                at += c.rng.range(15.0, 17.5);
                ring(c, at, base * 1.03, level, 0.4);
                c.strike(at, Biquad::bandpass(mineral, 1.2), level, 0.15);
                level *= 0.5;
            }
        }
        S::Metal => {
            ring(c, 0.0, base, 1.0, 1.15);
            let ping = c.rng.range(7000.0, 12_000.0);
            c.strike(0.0, Biquad::bandpass(ping, 1.6), 1.0, 0.2);
            for amp in [0.22, 0.14] {
                let plate = c.rng.range(700.0, 1400.0);
                let tau = c.rng.range(45.0, 75.0);
                c.mode(0.0, plate, amp, tau);
            }
        }
        S::Wood => {
            ring(c, 0.0, base, 0.35, 0.45);
            for (lo, hi, amp) in [(280.0, 420.0, 0.8), (450.0, 650.0, 0.5)] {
                let knock = c.rng.range(lo, hi);
                let tau = c.rng.range(14.0, 26.0);
                c.mode(0.0, knock, amp, tau);
            }
            c.strike(0.0, Biquad::lowpass(2600.0, 0.8), 0.5, 0.3);
        }
        S::DirtGravel => {
            ring(c, 0.0, base, 0.28, 0.22);
            let mut at = 0.0;
            for i in 0..2 + c.rng.range(0.0, 2.99) as usize {
                let grit = c.rng.range(2500.0, 6500.0);
                let level = c.rng.range(0.5, 0.9) / (1.0 + 0.3 * i as f32);
                c.strike(at, Biquad::bandpass(grit, 2.5), level, 0.3);
                at += c.rng.range(2.0, 9.0);
            }
        }
        S::Soft => {
            ring(c, 0.0, base, 0.02, 0.15);
            let cut = c.rng.range(600.0, 950.0);
            c.strike(0.0, Biquad::lowpass(cut, FRAC_1_SQRT_2), 0.9, 4.0);
            let thud = c.rng.range(110.0, 180.0);
            c.mode(0.0, thud, 0.5, 9.0);
            c.lowpass(1100.0);
        }
        S::Water => c.plop(0.6, base / 4200.0),
        S::Cabin => {
            // Damped brass ping over a hollow ABS console.
            ring(c, 0.0, base, 0.5, 0.4);
            let console = c.rng.range(1050.0, 1350.0);
            c.mode(0.0, console, 0.8, 18.0);
            c.strike(0.0, Biquad::bandpass(console, 3.0), 0.4, 0.5);
            c.lowpass(7000.0);
        }
    }
}

/// Plastic tube body with a faint brass base.
fn hull(c: &mut Canvas, surface: SurfaceType) {
    use SurfaceType as S;
    if surface == S::Water {
        c.plop(0.7, 0.75);
        return;
    }
    let knock = |c: &mut Canvas, at: f32, level: f32| {
        for (freq, amp) in [(560.0, 0.7), (910.0, 0.5), (1430.0, 0.3)] {
            let freq = c.jitter(freq, 0.1);
            let tau = c.rng.range(15.0, 35.0) / 3.0;
            c.mode(at, freq, amp * level, tau);
        }
        c.strike(at, Biquad::bandpass(1100.0, 0.9), 0.5 * level, 0.6);
        for amp in [0.12, 0.08] {
            let clink = c.rng.range(3500.0, 6000.0);
            c.mode(at, clink, amp * level, 7.0);
        }
    };
    knock(c, 0.0, 1.0);
    match surface {
        S::Concrete | S::Metal => {
            let edge = c.rng.range(4500.0, 8000.0);
            c.strike(0.0, Biquad::bandpass(edge, 1.3), 0.5, 0.25);
            let at = c.rng.range(12.0, 28.0);
            knock(c, at, 0.35);
            if surface == S::Metal {
                let plate = c.rng.range(700.0, 1400.0);
                c.mode(0.0, plate, 0.25, 40.0);
            }
        }
        S::Wood => {
            let body = c.rng.range(280.0, 450.0);
            c.mode(0.0, body, 0.7, 22.0);
        }
        S::DirtGravel => {
            for _ in 0..2 {
                let grit = c.rng.range(2500.0, 5000.0);
                let at = c.rng.range(1.0, 14.0);
                c.strike(at, Biquad::bandpass(grit, 2.5), 0.3, 0.3);
            }
            c.lowpass(4000.0);
        }
        S::Soft => c.lowpass(700.0),
        S::Water => {}
        S::Cabin => {
            let console = c.rng.range(1050.0, 1350.0);
            c.mode(0.0, console, 0.6, 18.0);
            c.lowpass(5000.0);
        }
    }
}

pub fn casing(kind: CasingKind, surface: SurfaceType, variant: usize) -> Vec<f32> {
    use SurfaceType as S;
    let seed = (kind as usize * SurfaceType::ALL.len() + surface as usize) * VARIANTS + variant;
    let large = kind == CasingKind::LargeBrass;
    let length = match surface {
        S::Concrete | S::Metal if kind != CasingKind::ShotgunHull => 280.0,
        S::Concrete | S::Metal => 170.0,
        S::Wood | S::Cabin => 150.0,
        S::DirtGravel | S::Soft => 90.0,
        S::Water => 160.0,
    };
    let mut c = Canvas::new(if large { length * 1.25 } else { length }, seed);
    // Spread the variants across the pitch range so neighbours never coincide.
    let spread = (variant as f32 + c.rng.range(0.2, 0.8)) / VARIANTS as f32;
    match kind {
        CasingKind::SmallBrass => brass(&mut c, 3600.0 + 1200.0 * spread, surface),
        CasingKind::LargeBrass => brass(&mut c, 2700.0 + 1000.0 * spread, surface),
        CasingKind::ShotgunHull => hull(&mut c, surface),
    }
    let mut out = c.finish();
    audio::normalize_clink(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(buf: &[f32], max_peak: f32) {
        let peak = buf.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let rms = (buf.iter().map(|s| s * s).sum::<f32>() / buf.len() as f32).sqrt();
        assert!(buf.iter().all(|s| s.is_finite()));
        assert!(peak > 0.1 && peak <= max_peak, "{peak}");
        assert!(rms > 0.01, "{rms}");
        assert_eq!(buf.last(), Some(&0.0));
    }

    /// Energy of the first difference relative to the signal: higher means brighter.
    fn brightness(buf: &[f32]) -> f32 {
        let diff: f32 = buf.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
        diff / buf.iter().map(|s| s * s).sum::<f32>()
    }

    #[test]
    fn every_variant_is_bounded_audible_and_distinct() {
        let mut all: Vec<Vec<f32>> = Vec::new();
        for kind in CasingKind::ALL {
            for surface in SurfaceType::ALL {
                all.extend((0..VARIANTS).map(|v| casing(kind, surface, v)));
            }
        }
        for (i, buf) in all.iter().enumerate() {
            check(buf, 0.502);
            assert!(all.iter().skip(i + 1).all(|other| other != buf));
        }
    }

    #[test]
    fn soft_ground_is_muffled() {
        for kind in CasingKind::ALL {
            for v in 0..VARIANTS {
                let soft = brightness(&casing(kind, SurfaceType::Soft, v));
                let hard = brightness(&casing(kind, SurfaceType::Concrete, v));
                assert!(soft * 4.0 < hard, "{kind:?} {v}: {soft} {hard}");
            }
        }
    }
}
