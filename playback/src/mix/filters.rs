//! Unconditionally stable `f64` stereo filters for DJ transitions.
//!
//! References:
//! - Andrew Simper (Cytomic, 2013), *Linear Trapezoidal Integrated State Variable Filter*.
//! - Vadim Zavalishin (2018), *The Art of VA Filter Design*.
//! - Siegfried Linkwitz (1976), *Active Crossover Networks for Noncoincident Drivers*, JAES 24(1).

use std::f64::consts::{PI, SQRT_2};

use super::spec::{EqTopology, FilterMode};
use crate::SAMPLE_RATE;

/// 2-pole stereo Cytomic Topology-Preserving Transform (TPT) State Variable Filter.
///
/// Safe under per-sample cutoff and resonance modulation without coefficient-jump pops.
#[derive(Debug, Clone)]
pub struct TptSvf2 {
    ic1: [f64; 2],
    ic2: [f64; 2],
    g: f64,
    k: f64,
    a1: f64,
    a2: f64,
    a3: f64,
}

impl TptSvf2 {
    pub fn new(cutoff_hz: f64, q: f64) -> Self {
        let mut s = Self {
            ic1: [0.0; 2],
            ic2: [0.0; 2],
            g: 0.0,
            k: SQRT_2,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
        };
        s.set_params(cutoff_hz, q);
        s
    }

    pub fn reset(&mut self) {
        self.ic1 = [0.0; 2];
        self.ic2 = [0.0; 2];
    }

    #[inline]
    pub fn set_params(&mut self, cutoff_hz: f64, q: f64) {
        let fs = f64::from(SAMPLE_RATE);
        let fc = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(15.0, 0.45 * fs)
        } else {
            1000.0
        };
        let q = if q.is_finite() {
            q.clamp(0.5, 12.0)
        } else {
            std::f64::consts::FRAC_1_SQRT_2
        };
        self.g = (PI * fc / fs).tan();
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    #[inline]
    fn tick_raw(&mut self, ch: usize, v0: f64) -> (f64, f64, f64) {
        let v0 = if v0.is_finite() { v0 } else { 0.0 };
        let v3 = v0 - self.ic2[ch];
        let v1 = self.a1 * self.ic1[ch] + self.a2 * v3;
        let v2 = self.ic2[ch] + self.a2 * self.ic1[ch] + self.a3 * v3;
        self.ic1[ch] = 2.0 * v1 - self.ic1[ch];
        self.ic2[ch] = 2.0 * v2 - self.ic2[ch];
        (v0, v1, v2)
    }

    #[inline]
    pub fn process_lowpass(&mut self, frame: [f64; 2]) -> [f64; 2] {
        let (_, _, l) = self.tick_raw(0, frame[0]);
        let (_, _, r) = self.tick_raw(1, frame[1]);
        [l, r]
    }

    #[inline]
    pub fn process_highpass(&mut self, frame: [f64; 2]) -> [f64; 2] {
        let (v0_l, v1_l, v2_l) = self.tick_raw(0, frame[0]);
        let (v0_r, v1_r, v2_r) = self.tick_raw(1, frame[1]);
        [v0_l - self.k * v1_l - v2_l, v0_r - self.k * v1_r - v2_r]
    }

    /// 2nd-order all-pass `H_AP(s) = (s^2 - k s + 1) / (s^2 + k s + 1)`.
    #[inline]
    pub fn process_allpass(&mut self, frame: [f64; 2]) -> [f64; 2] {
        let (v0_l, v1_l, _) = self.tick_raw(0, frame[0]);
        let (v0_r, v1_r, _) = self.tick_raw(1, frame[1]);
        [v0_l - 2.0 * self.k * v1_l, v0_r - 2.0 * self.k * v1_r]
    }
}

/// Phase-matched 4th-order Linkwitz-Riley (`LR4`) 3-band stereo DJ isolator.
///
/// Splits input into Low (`< low_hz`), Mid (`low_hz..high_hz`), and High (`> high_hz`).
/// Because `LP4(f) + HP4(f) = AP2(f)`, passing the low band through a matching 2nd-order
/// Butterworth all-pass at `high_hz` yields an exact all-pass unity magnitude sum
/// (`|Low + Mid + High| = 1.0`) across DC..Nyquist when all band gains equal `1.0`,
/// while supporting full band kill (`gain = 0.0`) with zero coefficient modulation.
#[derive(Debug, Clone)]
pub struct LinkwitzRiley3Band {
    low_lp1: TptSvf2,
    low_lp2: TptSvf2,
    low_ap_high: TptSvf2,
    mh_hp1: TptSvf2,
    mh_hp2: TptSvf2,
    mid_lp1: TptSvf2,
    mid_lp2: TptSvf2,
    high_hp1: TptSvf2,
    high_hp2: TptSvf2,
    gains: [f64; 3],
    smooth_coeff: f64,
}

impl LinkwitzRiley3Band {
    pub fn new(low_hz: f64, high_hz: f64) -> Self {
        Self::new_primed(low_hz, high_hz, [1.0, 1.0, 1.0])
    }

    pub fn new_primed(low_hz: f64, high_hz: f64, initial_gains: [f64; 3]) -> Self {
        let butterworth_q = std::f64::consts::FRAC_1_SQRT_2;
        // 3 ms 1-pole gain smoother eliminates zipper noise on abrupt curves.
        let smooth_coeff = (-1.0 / (0.003 * f64::from(SAMPLE_RATE))).exp();
        let gains = initial_gains.map(|g| {
            if g.is_finite() {
                g.clamp(0.0, 4.0)
            } else {
                1.0
            }
        });
        Self {
            low_lp1: TptSvf2::new(low_hz, butterworth_q),
            low_lp2: TptSvf2::new(low_hz, butterworth_q),
            low_ap_high: TptSvf2::new(high_hz, butterworth_q),
            mh_hp1: TptSvf2::new(low_hz, butterworth_q),
            mh_hp2: TptSvf2::new(low_hz, butterworth_q),
            mid_lp1: TptSvf2::new(high_hz, butterworth_q),
            mid_lp2: TptSvf2::new(high_hz, butterworth_q),
            high_hp1: TptSvf2::new(high_hz, butterworth_q),
            high_hp2: TptSvf2::new(high_hz, butterworth_q),
            gains,
            smooth_coeff,
        }
    }

    pub fn reset(&mut self) {
        self.low_lp1.reset();
        self.low_lp2.reset();
        self.low_ap_high.reset();
        self.mh_hp1.reset();
        self.mh_hp2.reset();
        self.mid_lp1.reset();
        self.mid_lp2.reset();
        self.high_hp1.reset();
        self.high_hp2.reset();
        self.gains = [1.0, 1.0, 1.0];
    }

    #[inline]
    pub fn process(&mut self, frame: [f64; 2], target_gains: [f64; 3]) -> [f64; 2] {
        let frame = [
            if frame[0].is_finite() { frame[0] } else { 0.0 },
            if frame[1].is_finite() { frame[1] } else { 0.0 },
        ];
        for (g, &target) in self.gains.iter_mut().zip(target_gains.iter()) {
            let clamped = if target.is_finite() {
                target.clamp(0.0, 4.0)
            } else {
                1.0
            };
            *g = self.smooth_coeff * *g + (1.0 - self.smooth_coeff) * clamped;
        }

        let low = self.low_ap_high.process_allpass(
            self.low_lp2
                .process_lowpass(self.low_lp1.process_lowpass(frame)),
        );
        let midhigh = self
            .mh_hp2
            .process_highpass(self.mh_hp1.process_highpass(frame));
        let mid = self
            .mid_lp2
            .process_lowpass(self.mid_lp1.process_lowpass(midhigh));
        let high = self
            .high_hp2
            .process_highpass(self.high_hp1.process_highpass(midhigh));

        [
            low[0] * self.gains[0] + mid[0] * self.gains[1] + high[0] * self.gains[2],
            low[1] * self.gains[0] + mid[1] * self.gains[1] + high[1] * self.gains[2],
        ]
    }
}

/// Cytomic 2-pole stereo TPT shelf/bell biquad. Reduces to exact `H(z) = 1` at 0 dB.
#[derive(Debug, Clone)]
struct TptShelfBell {
    ic1: [f64; 2],
    ic2: [f64; 2],
    base_g: f64,
    q: f64,
}

impl TptShelfBell {
    fn new(fc: f64, q: f64) -> Self {
        let fs = f64::from(SAMPLE_RATE);
        let fc = if fc.is_finite() {
            fc.clamp(15.0, 0.45 * fs)
        } else {
            1000.0
        };
        let q = if q.is_finite() {
            q.clamp(0.3, 12.0)
        } else {
            std::f64::consts::FRAC_1_SQRT_2
        };
        Self {
            ic1: [0.0; 2],
            ic2: [0.0; 2],
            base_g: (PI * fc / fs).tan(),
            q,
        }
    }

    fn reset(&mut self) {
        self.ic1 = [0.0; 2];
        self.ic2 = [0.0; 2];
    }

    #[inline]
    fn tick(&mut self, ch: usize, v0: f64, g: f64, k: f64, m: [f64; 3]) -> f64 {
        let v0 = if v0.is_finite() { v0 } else { 0.0 };
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = v0 - self.ic2[ch];
        let v1 = a1 * self.ic1[ch] + a2 * v3;
        let v2 = self.ic2[ch] + a2 * self.ic1[ch] + a3 * v3;
        self.ic1[ch] = 2.0 * v1 - self.ic1[ch];
        self.ic2[ch] = 2.0 * v2 - self.ic2[ch];
        m[0] * v0 + m[1] * v1 + m[2] * v2
    }

    #[inline]
    fn process_low_shelf(&mut self, frame: [f64; 2], gain_db: f64) -> [f64; 2] {
        let db = if gain_db.is_finite() {
            gain_db.clamp(-48.0, 12.0)
        } else {
            0.0
        };
        let a = 10.0_f64.powf(db / 40.0);
        let g = self.base_g / a.sqrt();
        let k = 1.0 / self.q;
        let m = [1.0, k * (a - 1.0), a * a - 1.0];
        [
            self.tick(0, frame[0], g, k, m),
            self.tick(1, frame[1], g, k, m),
        ]
    }

    #[inline]
    fn process_bell(&mut self, frame: [f64; 2], gain_db: f64) -> [f64; 2] {
        let db = if gain_db.is_finite() {
            gain_db.clamp(-48.0, 12.0)
        } else {
            0.0
        };
        let a = 10.0_f64.powf(db / 40.0);
        let g = self.base_g;
        let k = 1.0 / (self.q * a);
        let m = [1.0, k * (a * a - 1.0), 0.0];
        [
            self.tick(0, frame[0], g, k, m),
            self.tick(1, frame[1], g, k, m),
        ]
    }

    #[inline]
    fn process_high_shelf(&mut self, frame: [f64; 2], gain_db: f64) -> [f64; 2] {
        let db = if gain_db.is_finite() {
            gain_db.clamp(-48.0, 12.0)
        } else {
            0.0
        };
        let a = 10.0_f64.powf(db / 40.0);
        let g = self.base_g * a.sqrt();
        let k = 1.0 / self.q;
        let m = [a * a, k * (1.0 - a) * a, 1.0 - a * a];
        [
            self.tick(0, frame[0], g, k, m),
            self.tick(1, frame[1], g, k, m),
        ]
    }
}

/// Default DJ resonance Q for stage 1 of [`DeckFilter`] when a curve's resonance knob is at
/// neutral `0.5` (or absent): paired with a Butterworth stage 2 (`Q = 1/sqrt(2)`), this produces
/// a warm ~`+1.84 dB` resonant shoulder and clean 24 dB/oct rolloff characteristic of club mixers.
pub const DJ_NEUTRAL_FILTER_Q: f64 = 1.35;

/// 3-band stereo TPT shelving/bell EQ (gains specified in linear ratio, smoothed linearly).
///
/// The low band cascades two 2nd-order TPT low shelves at `low_hz * 0.5` (~100 Hz) taking half
/// the dB gain each: this reproduces an LR4 24 dB/oct bass kill (`-24 dB @ 100 Hz`, `-5.9 dB @ 200 Hz`,
/// `-1.5 dB @ 300 Hz`) so vocals and snare stay full during bass swaps, while remaining an exact
/// algebraic identity (`H(z) = 1`) at unity `0 dB`.
#[derive(Debug, Clone)]
pub struct TptShelving3Band {
    low1: TptShelfBell,
    low2: TptShelfBell,
    mid: TptShelfBell,
    high: TptShelfBell,
    gains_lin: [f64; 3],
    smooth_coeff: f64,
}

impl TptShelving3Band {
    pub fn new(low_hz: f64, mid_hz: f64, high_hz: f64) -> Self {
        Self::new_primed(low_hz, mid_hz, high_hz, [1.0, 1.0, 1.0])
    }

    pub fn new_primed(
        low_hz: f64,
        mid_hz: f64,
        high_hz: f64,
        initial_linear_gains: [f64; 3],
    ) -> Self {
        let shelf_q = std::f64::consts::FRAC_1_SQRT_2;
        // Wider mid bell (`Q = 0.5`) joins smoothly with the 2.5 kHz high shelf without a
        // 3 kHz vocal-presence ridge on `eq1` mid+high cuts.
        let mid_q = 0.5;
        let smooth_coeff = (-1.0 / (0.003 * f64::from(SAMPLE_RATE))).exp();
        let low_shelf_hz = (low_hz * 0.5).max(30.0);
        let gains_lin = initial_linear_gains.map(|lin| {
            if lin.is_finite() {
                lin.clamp(0.0, 4.0)
            } else {
                1.0
            }
        });
        Self {
            low1: TptShelfBell::new(low_shelf_hz, shelf_q),
            low2: TptShelfBell::new(low_shelf_hz, shelf_q),
            mid: TptShelfBell::new(mid_hz, mid_q),
            high: TptShelfBell::new(high_hz, shelf_q),
            gains_lin,
            smooth_coeff,
        }
    }

    pub fn reset(&mut self) {
        self.low1.reset();
        self.low2.reset();
        self.mid.reset();
        self.high.reset();
        self.gains_lin = [1.0; 3];
    }

    #[inline]
    fn lin_to_db(lin: f64) -> f64 {
        if (lin - 1.0).abs() < 1e-12 {
            0.0
        } else if lin <= 1e-4 {
            -48.0
        } else {
            (20.0 * lin.log10()).clamp(-48.0, 12.0)
        }
    }

    #[inline]
    pub fn process_linear_gains(&mut self, frame: [f64; 2], target_linear: [f64; 3]) -> [f64; 2] {
        let frame = [
            if frame[0].is_finite() { frame[0] } else { 0.0 },
            if frame[1].is_finite() { frame[1] } else { 0.0 },
        ];
        for (g_lin, &target) in self.gains_lin.iter_mut().zip(target_linear.iter()) {
            let clamped = if target.is_finite() {
                target.clamp(0.0, 4.0)
            } else {
                1.0
            };
            *g_lin = self.smooth_coeff * *g_lin + (1.0 - self.smooth_coeff) * clamped;
        }
        let low_half_db = Self::lin_to_db(self.gains_lin[0]) * 0.5;
        let mid_db = Self::lin_to_db(self.gains_lin[1]);
        let high_db = Self::lin_to_db(self.gains_lin[2]);
        let f = self.low1.process_low_shelf(frame, low_half_db);
        let f = self.low2.process_low_shelf(f, low_half_db);
        let f = self.mid.process_bell(f, mid_db);
        self.high.process_high_shelf(f, high_db)
    }
}

/// Unified 3-band deck equalizer supporting either `LR4` isolator or `TPT` shelving.
#[derive(Debug, Clone)]
pub enum DeckEq {
    Isolator(Box<LinkwitzRiley3Band>),
    Shelving(Box<TptShelving3Band>),
}

impl DeckEq {
    pub fn new(topology: EqTopology) -> Self {
        Self::new_primed(topology, [1.0, 1.0, 1.0])
    }

    pub fn new_primed(topology: EqTopology, initial_linear_gains: [f64; 3]) -> Self {
        match topology {
            EqTopology::LinkwitzRileyIsolator { low_hz, high_hz } => Self::Isolator(Box::new(
                LinkwitzRiley3Band::new_primed(low_hz, high_hz, initial_linear_gains),
            )),
            EqTopology::TptShelving {
                low_hz,
                mid_hz,
                high_hz,
            } => Self::Shelving(Box::new(TptShelving3Band::new_primed(
                low_hz,
                mid_hz,
                high_hz,
                initial_linear_gains,
            ))),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Isolator(eq) => eq.reset(),
            Self::Shelving(eq) => eq.reset(),
        }
    }

    #[inline]
    pub fn process(&mut self, frame: [f64; 2], target_linear_gains: [f64; 3]) -> [f64; 2] {
        match self {
            Self::Isolator(eq) => eq.process(frame, target_linear_gains),
            Self::Shelving(eq) => eq.process_linear_gains(frame, target_linear_gains),
        }
    }
}

/// Modulated 4-pole (24 dB/oct) stereo low-pass / high-pass DJ filter with per-sample
/// log-cutoff smoothing and click-free bypass crossfading.
///
/// Stage 1 carries the target resonance `Q` while Stage 2 runs at Butterworth `Q = 1/sqrt(2)`,
/// delivering a clean 24 dB/oct DJ rolloff with smooth resonant character and guaranteed stability.
#[derive(Debug, Clone)]
pub struct DeckFilter {
    svf1: TptSvf2,
    svf2: TptSvf2,
    mode: FilterMode,
    log_cutoff: f64,
    q: f64,
    wet: f64,
    cutoff_smooth: f64,
    wet_smooth: f64,
}

impl DeckFilter {
    pub fn new() -> Self {
        Self::new_primed(FilterMode::Bypass, 1000.0, DJ_NEUTRAL_FILTER_Q)
    }

    /// Construct a filter primed directly at `(initial_mode, initial_cutoff_hz, initial_q)`
    /// so incoming decks starting with a low-pass or high-pass sweep never emit a cold-start
    /// dry burst on Beat 1.
    pub fn new_primed(initial_mode: FilterMode, initial_cutoff_hz: f64, initial_q: f64) -> Self {
        let fs = f64::from(SAMPLE_RATE);
        let fc = if initial_cutoff_hz.is_finite() {
            initial_cutoff_hz.clamp(15.0, 0.45 * fs)
        } else {
            1000.0
        };
        let q = if initial_q.is_finite() {
            initial_q.clamp(0.5, 10.0)
        } else {
            DJ_NEUTRAL_FILTER_Q
        };
        let active = initial_mode != FilterMode::Bypass;
        Self {
            svf1: TptSvf2::new(fc, q),
            svf2: TptSvf2::new(fc, std::f64::consts::FRAC_1_SQRT_2),
            mode: initial_mode,
            log_cutoff: fc.ln(),
            q,
            wet: if active { 1.0 } else { 0.0 },
            cutoff_smooth: (-1.0 / (0.005 * fs)).exp(),
            wet_smooth: (-1.0 / (0.010 * fs)).exp(),
        }
    }

    pub fn reset(&mut self) {
        self.svf1.reset();
        self.svf2.reset();
        self.mode = FilterMode::Bypass;
        self.wet = 0.0;
    }

    #[inline]
    pub fn process(
        &mut self,
        frame: [f64; 2],
        target_mode: FilterMode,
        target_cutoff_hz: f64,
        target_q: f64,
    ) -> [f64; 2] {
        let frame = [
            if frame[0].is_finite() { frame[0] } else { 0.0 },
            if frame[1].is_finite() { frame[1] } else { 0.0 },
        ];
        let fs = f64::from(SAMPLE_RATE);
        let fc = if target_cutoff_hz.is_finite() {
            target_cutoff_hz.clamp(15.0, 0.45 * fs)
        } else {
            self.log_cutoff.exp()
        };
        let q = if target_q.is_finite() {
            target_q.clamp(0.5, 10.0)
        } else {
            self.q
        };

        // Never flip instantaneously between LowPass and HighPass while wet; fade through
        // dry (`wet -> 0`), reset the SVF integrators, snap the new mode/cutoff, then fade in.
        let switching_mode = target_mode != FilterMode::Bypass
            && self.mode != FilterMode::Bypass
            && target_mode != self.mode;

        let target_wet = if target_mode == FilterMode::Bypass || (switching_mode && self.wet > 1e-3)
        {
            0.0
        } else {
            if self.mode == FilterMode::Bypass || self.wet <= 1e-3 {
                if self.mode != target_mode {
                    self.svf1.reset();
                    self.svf2.reset();
                }
                self.mode = target_mode;
                self.log_cutoff = fc.ln();
                self.q = q;
            }
            1.0
        };

        self.wet = self.wet_smooth * self.wet + (1.0 - self.wet_smooth) * target_wet;
        if self.wet < 1e-6 && target_mode == FilterMode::Bypass {
            self.wet = 0.0;
            self.mode = FilterMode::Bypass;
            self.svf1.reset();
            self.svf2.reset();
            return frame;
        }

        // Freeze cutoff and resonance while fading out to Bypass or across a mode switch so
        // dummy bypass cutoffs never sweep back through the audible midband while still wet.
        if target_wet > 0.0 {
            self.log_cutoff =
                self.cutoff_smooth * self.log_cutoff + (1.0 - self.cutoff_smooth) * fc.ln();
            self.q = self.cutoff_smooth * self.q + (1.0 - self.cutoff_smooth) * q;
        }
        let smoothed_fc = self.log_cutoff.exp();
        self.svf1.set_params(smoothed_fc, self.q);
        self.svf2
            .set_params(smoothed_fc, std::f64::consts::FRAC_1_SQRT_2);

        let filtered = match self.mode {
            FilterMode::LowPass => {
                let s1 = self.svf1.process_lowpass(frame);
                self.svf2.process_lowpass(s1)
            }
            FilterMode::HighPass => {
                let s1 = self.svf1.process_highpass(frame);
                self.svf2.process_highpass(s1)
            }
            FilterMode::Bypass => frame,
        };

        let w = self.wet;
        let dry = 1.0 - w;
        [
            dry * frame[0] + w * filtered[0],
            dry * frame[1] + w * filtered[1],
        ]
    }
}

impl Default for DeckFilter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compute magnitude response `|H(f)|` via DFT of an impulse response.
    fn dft_mag_db(ir: &[f64], freq_hz: f64) -> f64 {
        let w = 2.0 * PI * freq_hz / f64::from(SAMPLE_RATE);
        let mut re = 0.0;
        let mut im = 0.0;
        for (n, &x) in ir.iter().enumerate() {
            let angle = w * n as f64;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        let mag = (re * re + im * im).sqrt().max(1e-12);
        20.0 * mag.log10()
    }

    #[test]
    fn lr4_3band_isolator_has_flat_unity_sum_and_full_bass_kill() {
        let n = 8192;
        let mut eq = LinkwitzRiley3Band::new(250.0, 2500.0);
        let mut ir_unity = vec![0.0; n];
        for (i, slot) in ir_unity.iter_mut().enumerate() {
            let x = if i == 0 { 1.0 } else { 0.0 };
            *slot = eq.process([x, x], [1.0, 1.0, 1.0])[0];
        }

        // All-pass unity sum must hold within +/- 0.05 dB across DC..Nyquist, including crossovers.
        for &f in &[30.0, 100.0, 250.0, 700.0, 2500.0, 8000.0, 16000.0] {
            let db = dft_mag_db(&ir_unity, f);
            assert!(
                db.abs() < 0.05,
                "LR4 unity sum deviated at {f} Hz: {db:.4} dB"
            );
        }

        // With low band killed (0.0), settle smoother then measure impulse response.
        let mut eq_kill = LinkwitzRiley3Band::new(250.0, 2500.0);
        for _ in 0..4096 {
            eq_kill.process([0.0, 0.0], [0.0, 1.0, 1.0]);
        }
        let mut ir_kill = vec![0.0; n];
        for (i, slot) in ir_kill.iter_mut().enumerate() {
            let x = if i == 0 { 1.0 } else { 0.0 };
            *slot = eq_kill.process([x, x], [0.0, 1.0, 1.0])[0];
        }
        let sub_db = dft_mag_db(&ir_kill, 40.0);
        let high_db = dft_mag_db(&ir_kill, 8000.0);
        assert!(
            sub_db < -30.0,
            "expected deep bass kill at 40 Hz, got {sub_db:.2} dB"
        );
        assert!(
            high_db.abs() < 0.2,
            "high band disturbed by bass kill: {high_db:.2} dB"
        );
    }

    #[test]
    fn tpt_shelving_is_exact_identity_at_unity() {
        let mut eq = TptShelving3Band::new(200.0, 1000.0, 4000.0);
        for i in 0..2048 {
            let t = i as f64 / f64::from(SAMPLE_RATE);
            let s = (2.0 * PI * 440.0 * t).sin();
            let out = eq.process_linear_gains([s, -s], [1.0, 1.0, 1.0]);
            assert!((out[0] - s).abs() < 1e-12);
            assert!((out[1] + s).abs() < 1e-12);
        }
    }

    #[test]
    fn deck_filter_remains_finite_and_stable_under_rapid_sweep() {
        let mut filt = DeckFilter::new();
        let n = SAMPLE_RATE as usize; // 1 second sweep 20 Hz -> 18 kHz -> 20 Hz at high Q
        for i in 0..n {
            let u = i as f64 / n as f64;
            let fc = if u < 0.5 {
                20.0 * (900.0_f64).powf(u * 2.0)
            } else {
                18_000.0 * (1.0 / 900.0_f64).powf((u - 0.5) * 2.0)
            };
            let mode = if u < 0.5 {
                FilterMode::LowPass
            } else {
                FilterMode::HighPass
            };
            let x = (2.0 * PI * 220.0 * (i as f64 / f64::from(SAMPLE_RATE))).sin();
            let y = filt.process([x, x], mode, fc, 6.0);
            assert!(y[0].is_finite() && y[1].is_finite());
            assert!(y[0].abs() < 20.0 && y[1].abs() < 20.0);
        }
    }

    /// Measure steady-state gain in dB of an arbitrary stereo filter at `freq_hz` after settling.
    fn steady_state_gain_db<F>(freq_hz: f64, mut process_sample: F) -> f64
    where
        F: FnMut([f64; 2]) -> [f64; 2],
    {
        let fs = f64::from(SAMPLE_RATE);
        let settle = 4096usize;
        let measure = 4096usize;
        let mut sum_in2 = 0.0_f64;
        let mut sum_out2 = 0.0_f64;
        for i in 0..(settle + measure) {
            let x = (2.0 * PI * freq_hz * i as f64 / fs).sin();
            let y = process_sample([x, x]);
            if i >= settle {
                sum_in2 += x * x;
                sum_out2 += y[0] * y[0];
            }
        }
        let ratio = (sum_out2 / sum_in2.max(1e-18)).sqrt().max(1e-12);
        20.0 * ratio.log10()
    }

    #[test]
    fn lr4_3band_isolator_analytical_crossovers_slopes_and_per_band_accuracy() {
        let n = 16_384;
        // 1. All-pass unity sum across 15 log-spaced frequencies (25 Hz..18 kHz).
        let mut eq = LinkwitzRiley3Band::new(250.0, 2500.0);
        let mut ir_unity = vec![0.0; n];
        for (i, slot) in ir_unity.iter_mut().enumerate() {
            let x = if i == 0 { 1.0 } else { 0.0 };
            *slot = eq.process([x, x], [1.0, 1.0, 1.0])[0];
        }
        for &f in &[
            25.0, 50.0, 100.0, 180.0, 250.0, 400.0, 700.0, 1200.0, 2000.0, 2500.0, 4000.0, 7000.0,
            10_000.0, 14_000.0, 18_000.0,
        ] {
            let db = dft_mag_db(&ir_unity, f);
            assert!(db.abs() < 0.05, "LR4 unity deviated at {f} Hz: {db:.4} dB");
        }

        // 2. Solo each band and verify exact -6.02 dB crossover points and 24 dB/oct rolloff.
        let solo_ir = |gains: [f64; 3]| -> Vec<f64> {
            let mut e = LinkwitzRiley3Band::new(250.0, 2500.0);
            for _ in 0..4096 {
                e.process([0.0, 0.0], gains);
            }
            let mut ir = vec![0.0; n];
            for (i, slot) in ir.iter_mut().enumerate() {
                let x = if i == 0 { 1.0 } else { 0.0 };
                *slot = e.process([x, x], gains)[0];
            }
            ir
        };
        let ir_low = solo_ir([1.0, 0.0, 0.0]);
        let ir_mid = solo_ir([0.0, 1.0, 0.0]);
        let ir_high = solo_ir([0.0, 0.0, 1.0]);

        // LR4 crossover points are exactly -6.02 dB.
        assert!((dft_mag_db(&ir_low, 250.0) - (-6.02)).abs() < 0.2);
        assert!((dft_mag_db(&ir_mid, 250.0) - (-6.02)).abs() < 0.2);
        assert!((dft_mag_db(&ir_mid, 2500.0) - (-6.02)).abs() < 0.2);
        assert!((dft_mag_db(&ir_high, 2500.0) - (-6.02)).abs() < 0.2);

        // 24 dB/oct stopband slopes (2 octaves past crossover <= -44 dB).
        assert!(dft_mag_db(&ir_low, 1000.0) < -44.0);
        assert!(dft_mag_db(&ir_mid, 62.5) < -44.0);
        assert!(dft_mag_db(&ir_mid, 10_000.0) < -44.0);
        assert!(dft_mag_db(&ir_high, 625.0) < -44.0);

        // 3. Per-band boost/cut accuracy against the exact analytical LR4 sum
        //    |g_low * H_lp(f) + g_mid * H_hp(f)*H_lp2(f) + g_high * H_hp(f)*H_hp2(f)|.
        for &(band_idx, center_hz, target_db) in &[
            (0usize, 60.0_f64, 6.0_f64),
            (0, 60.0, -12.0),
            (1, 800.0, 6.0),
            (1, 800.0, -12.0),
            (2, 10_000.0, 6.0),
            (2, 10_000.0, -12.0),
        ] {
            let mut gains = [1.0, 1.0, 1.0];
            gains[band_idx] = 10.0_f64.powf(target_db / 20.0);
            let h_lp1 = 1.0 / (1.0 + (center_hz / 250.0).powi(4));
            let h_hp1 = 1.0 - h_lp1;
            let h_lp2 = 1.0 / (1.0 + (center_hz / 2500.0).powi(4));
            let h_hp2 = 1.0 - h_lp2;
            let expected_mag =
                gains[0] * h_lp1 + gains[1] * h_hp1 * h_lp2 + gains[2] * h_hp1 * h_hp2;
            let expected_db = 20.0 * expected_mag.log10();

            let mut e = LinkwitzRiley3Band::new(250.0, 2500.0);
            let measured = steady_state_gain_db(center_hz, |f| e.process(f, gains));
            assert!(
                (measured - expected_db).abs() < 0.2,
                "LR4 band {band_idx} at {center_hz} Hz expected {expected_db:.2} dB got {measured:.2} dB"
            );
        }
    }

    #[test]
    fn tpt_shelving_analytical_gains_and_boost_cut_complementarity() {
        // 1. Exact steady-state gain accuracy for low shelf (30 Hz), mid bell (1 kHz), high shelf (14 kHz).
        for &(band_idx, probe_hz, target_db) in &[
            (0, 30.0, 6.0_f64),
            (0, 30.0, -12.0),
            (0, 30.0, -24.0),
            (1, 1000.0, 6.0),
            (1, 1000.0, -12.0),
            (2, 14_000.0, 6.0),
            (2, 14_000.0, -12.0),
        ] {
            let mut gains = [1.0, 1.0, 1.0];
            gains[band_idx] = 10.0_f64.powf(target_db / 20.0);
            let mut eq = TptShelving3Band::new(200.0, 1000.0, 4000.0);
            let measured = steady_state_gain_db(probe_hz, |f| eq.process_linear_gains(f, gains));
            assert!(
                (measured - target_db).abs() < 0.6,
                "TPT shelf band {band_idx} at {probe_hz} Hz target {target_db} dB got {measured:.2} dB"
            );
        }

        // 2. Complementarity law: cascading +G dB followed by -G dB restores 0 dB across the spectrum.
        let boost = [2.0, 2.0, 2.0]; // +6.02 dB
        let cut = [0.5, 0.5, 0.5]; // -6.02 dB
        for &f in &[40.0, 150.0, 400.0, 1000.0, 3000.0, 8000.0, 14_000.0] {
            let mut eq_a = TptShelving3Band::new(200.0, 1000.0, 4000.0);
            let mut eq_b = TptShelving3Band::new(200.0, 1000.0, 4000.0);
            let db = steady_state_gain_db(f, |x| {
                let y = eq_a.process_linear_gains(x, boost);
                eq_b.process_linear_gains(y, cut)
            });
            assert!(
                db.abs() < 0.15,
                "TPT shelving +6/-6 complementarity failed at {f} Hz: {db:.4} dB"
            );
        }
    }

    #[test]
    fn eq_low_kill_preserves_mids_and_eq1_cuts_stay_flat_through_vocal_presence() {
        // 1. Cascaded 2x 100 Hz TPT low-shelf bass kill must match LR4's 24 dB/oct curve:
        //    deep kill at <= 100 Hz while leaving vocal fundamentals & snare body (>= 300 Hz) full!
        let measure_kill = |hz: f64| -> f64 {
            let mut eq = TptShelving3Band::new_primed(200.0, 1000.0, 2500.0, [0.0, 1.0, 1.0]);
            steady_state_gain_db(hz, |x| eq.process_linear_gains(x, [0.0, 1.0, 1.0]))
        };
        let db_40 = measure_kill(40.0);
        let db_100 = measure_kill(100.0);
        let db_200 = measure_kill(200.0);
        let db_300 = measure_kill(300.0);
        let db_400 = measure_kill(400.0);
        assert!(db_40 < -40.0, "40 Hz sub must be killed: {db_40:.2} dB");
        assert!(db_100 < -23.0, "100 Hz bass must be killed: {db_100:.2} dB");
        assert!(
            db_200 > -7.0 && db_200 < -4.5,
            "200 Hz crossover expected ~-5.9 dB, got {db_200:.2} dB"
        );
        assert!(
            db_300 > -2.0,
            "300 Hz snare/vocal body hollowed out: {db_300:.2} dB"
        );
        assert!(
            db_400 > -0.7,
            "400 Hz lower mids hollowed out: {db_400:.2} dB"
        );

        // 2. eq1 mid+high cut (raw 0.2 -> linear 0.4, -7.96 dB) must stay flat across 1..8 kHz
        //    with no +4 dB vocal-presence ridge at 3 kHz.
        let mut eq1_dbs = Vec::new();
        for &hz in &[1000.0, 2000.0, 3000.0, 4000.0, 8000.0] {
            let mut eq = TptShelving3Band::new_primed(200.0, 1000.0, 2500.0, [1.0, 0.4, 0.4]);
            let db = steady_state_gain_db(hz, |x| eq.process_linear_gains(x, [1.0, 0.4, 0.4]));
            eq1_dbs.push((hz, db));
        }
        let min_db = eq1_dbs
            .iter()
            .map(|&(_, d)| d)
            .fold(f64::INFINITY, f64::min);
        let max_db = eq1_dbs
            .iter()
            .map(|&(_, d)| d)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_db - min_db < 2.0,
            "eq1 mid+high cut left vocal-presence ridge across 1..8 kHz: {eq1_dbs:?}"
        );
    }

    #[test]
    fn deck_filter_analytical_lp_hp_resonance_bypass_freeze_and_mode_flip() {
        let butterworth_q = std::f64::consts::FRAC_1_SQRT_2;

        // 1. Settled 4-pole Linkwitz-Riley (Q1 = Q2 = 0.7071) LowPass at 1 kHz: -6.02 dB at fc, 24 dB/oct stopband.
        let mut lp = DeckFilter::new();
        let lp_pass = steady_state_gain_db(100.0, |x| {
            lp.process(x, FilterMode::LowPass, 1000.0, butterworth_q)
        });
        let lp_fc = steady_state_gain_db(1000.0, |x| {
            lp.process(x, FilterMode::LowPass, 1000.0, butterworth_q)
        });
        let lp_2x = steady_state_gain_db(2000.0, |x| {
            lp.process(x, FilterMode::LowPass, 1000.0, butterworth_q)
        });
        let lp_4x = steady_state_gain_db(4000.0, |x| {
            lp.process(x, FilterMode::LowPass, 1000.0, butterworth_q)
        });
        assert!(lp_pass.abs() < 0.2, "LP passband={lp_pass:.2} dB");
        assert!((lp_fc - (-6.02)).abs() < 0.25, "LP fc={lp_fc:.2} dB");
        assert!((lp_2x - (-24.6)).abs() < 0.8, "LP 2*fc={lp_2x:.2} dB");
        assert!((lp_4x - (-48.2)).abs() < 1.2, "LP 4*fc={lp_4x:.2} dB");

        // 2. Settled 4-pole Linkwitz-Riley HighPass at 1 kHz: symmetric response.
        let mut hp = DeckFilter::new();
        let hp_pass = steady_state_gain_db(8000.0, |x| {
            hp.process(x, FilterMode::HighPass, 1000.0, butterworth_q)
        });
        let hp_fc = steady_state_gain_db(1000.0, |x| {
            hp.process(x, FilterMode::HighPass, 1000.0, butterworth_q)
        });
        let hp_half = steady_state_gain_db(500.0, |x| {
            hp.process(x, FilterMode::HighPass, 1000.0, butterworth_q)
        });
        assert!(hp_pass.abs() < 0.2, "HP passband={hp_pass:.2} dB");
        assert!((hp_fc - (-6.02)).abs() < 0.25, "HP fc={hp_fc:.2} dB");
        assert!((hp_half - (-24.6)).abs() < 0.8, "HP fc/2={hp_half:.2} dB");

        // 3. Resonant peak law: at Q1 = 4.0 + Butterworth Q2, |H(fc)| ~= 20*log10(4/sqrt(2)) = +9.03 dB.
        let mut res = DeckFilter::new();
        let peak_db =
            steady_state_gain_db(1000.0, |x| res.process(x, FilterMode::LowPass, 1000.0, 4.0));
        let expected_q4_db = 20.0 * (4.0 * butterworth_q).log10();
        assert!(
            (peak_db - expected_q4_db).abs() < 0.5,
            "resonant peak at Q=4 got {peak_db:.2} dB (expected ~{expected_q4_db:.2} dB)"
        );

        // 3b. DJ neutral resonance (`DJ_NEUTRAL_FILTER_Q`) gives a gentle +1.0..+2.5 dB shoulder.
        let mut max_dj_db = f64::NEG_INFINITY;
        for &probe_hz in &[600.0, 700.0, 780.0, 840.0, 900.0, 1000.0] {
            let mut dj = DeckFilter::new();
            let db = steady_state_gain_db(probe_hz, |x| {
                dj.process(x, FilterMode::LowPass, 1000.0, DJ_NEUTRAL_FILTER_Q)
            });
            max_dj_db = max_dj_db.max(db);
        }
        assert!(
            (1.0..=2.5).contains(&max_dj_db),
            "DJ neutral Q shoulder peak out of warm club-mixer range: {max_dj_db:+.2} dB"
        );

        // 4. Bypass cutoff-freeze regression: engaging LP wide open at 18 kHz and then switching
        // to Bypass with dummy cutoff 1000 Hz must NOT pull 6 kHz down during the 10 ms fade-out.
        let fs = f64::from(SAMPLE_RATE);
        let mut bf = DeckFilter::new();
        for i in 0..4096 {
            let s = (2.0 * PI * 6000.0 * i as f64 / fs).sin();
            bf.process([s, s], FilterMode::LowPass, 18_000.0, butterworth_q);
        }
        let mut min_env = 1.0_f64;
        let mut win_sum = 0.0_f64;
        for i in 0..2048 {
            let s = (2.0 * PI * 6000.0 * (4096 + i) as f64 / fs).sin();
            let y = bf.process([s, s], FilterMode::Bypass, 1000.0, butterworth_q);
            win_sum += y[0] * y[0];
            if (i + 1) % 128 == 0 {
                let rms = (win_sum / 128.0).sqrt();
                min_env = min_env.min(rms / std::f64::consts::FRAC_1_SQRT_2);
                win_sum = 0.0;
            }
        }
        assert!(
            min_env > 0.85,
            "bypass fade pulled 18 kHz LP down toward dummy 1 kHz cutoff (min_env={min_env:.3})"
        );

        // 5. Abrupt LowPass -> HighPass mode flip must crossfade through dry without a step click.
        let mut mf = DeckFilter::new();
        let mut prev = 0.0_f64;
        let mut max_step = 0.0_f64;
        for i in 0..6000 {
            let t = i as f64 / fs;
            let s = 0.5 * (2.0 * PI * 120.0 * t).sin() + 0.3 * (2.0 * PI * 2000.0 * t).sin();
            let mode = if i < 2000 {
                FilterMode::LowPass
            } else {
                FilterMode::HighPass
            };
            let y = mf.process([s, s], mode, 500.0, butterworth_q);
            if i > 100 {
                max_step = max_step.max((y[0] - prev).abs());
            }
            prev = y[0];
        }
        assert!(
            max_step < 0.12,
            "abrupt LP->HP mode flip produced step click: max_step={max_step:.4}"
        );
    }

    #[test]
    fn all_filters_stereo_independence_and_adversarial_edge_cases() {
        let fs = f64::from(SAMPLE_RATE);

        // 1. Stereo channel independence: signal on Left only must leak exact 0.0 to Right.
        let mut lr4 = LinkwitzRiley3Band::new(250.0, 2500.0);
        let mut tpt = TptShelving3Band::new(200.0, 1000.0, 4000.0);
        let mut flt = DeckFilter::new();
        for i in 0..1024 {
            let s = (2.0 * PI * 330.0 * i as f64 / fs).sin();
            let y1 = lr4.process([s, 0.0], [0.2, 1.5, 0.7]);
            let y2 = tpt.process_linear_gains([s, 0.0], [0.2, 1.5, 0.7]);
            let y3 = flt.process([s, 0.0], FilterMode::LowPass, 800.0, 2.5);
            assert_eq!(y1[1], 0.0, "LR4 leaked L->R");
            assert_eq!(y2[1], 0.0, "TPT shelving leaked L->R");
            assert_eq!(y3[1], 0.0, "DeckFilter leaked L->R");
        }

        // 2. Adversarial NaN/Inf/subnormal/extreme parameters must never poison filter state.
        let mut lr4 = LinkwitzRiley3Band::new(250.0, 2500.0);
        let mut tpt = TptShelving3Band::new(-50.0, 1e9, f64::NAN);
        let mut flt = DeckFilter::new();
        let nasty_frames = [
            [f64::NAN, f64::INFINITY],
            [f64::NEG_INFINITY, 1e-300],
            [-1e-300, 10.0],
            [0.0, -10.0],
        ];
        for &frame in &nasty_frames {
            let y1 = lr4.process(frame, [f64::NAN, f64::INFINITY, -5.0]);
            let y2 = tpt.process_linear_gains(frame, [f64::NAN, 0.0, f64::INFINITY]);
            let y3 = flt.process(frame, FilterMode::HighPass, f64::NAN, f64::INFINITY);
            assert!(y1[0].is_finite() && y1[1].is_finite());
            assert!(y2[0].is_finite() && y2[1].is_finite());
            assert!(y3[0].is_finite() && y3[1].is_finite());
        }
        // Verify clean recovery on normal sine wave afterwards.
        for i in 0..512 {
            let s = 0.5 * (2.0 * PI * 440.0 * i as f64 / fs).sin();
            let y1 = lr4.process([s, s], [1.0, 1.0, 1.0]);
            let y2 = tpt.process_linear_gains([s, s], [1.0, 1.0, 1.0]);
            let y3 = flt.process([s, s], FilterMode::LowPass, 2000.0, 0.707);
            assert!(y1[0].is_finite() && y1[0].abs() < 5.0);
            assert!(y2[0].is_finite() && y2[0].abs() < 5.0);
            assert!(y3[0].is_finite() && y3[0].abs() < 5.0);
        }
    }
}
