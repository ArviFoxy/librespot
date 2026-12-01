//! Zero-overshoot 2 ms lookahead brickwall safety limiter for dual-deck Mix transitions.
//!
//! Decoupled from [`crate::player::MasterLimiter`] so upstream `NormalisationMethod::Dynamic`
//! and normal single-track playback stay untouched, while full-overlap Mix transitions (where
//! both decks sit at 0 dB under default `normalisation = false`) never hard-clip, never pump at
//! quiet software volumes, and never carry stale gain reduction across transitions.

use std::collections::VecDeque;

use crate::{NUM_CHANNELS, SAMPLE_RATE};

const CHANNELS: usize = NUM_CHANNELS as usize;

/// Lookahead window length in stereo frames (~2.0 ms at 44.1 kHz).
pub const LOOKAHEAD_FRAMES: usize = 88;

/// Brickwall ceiling in linear amplitude (`-0.5 dBFS`).
pub const CEILING_LINEAR: f64 = 0.944_060_876_285_923_4;

/// Lookahead brickwall safety limiter owned by [`crate::mix::ActiveTransition`].
///
/// Uses an O(1) monotonic sliding-window minimum over [`LOOKAHEAD_FRAMES`], a two-stage
/// program-dependent release envelope (50 ms fast / 250 ms slow), and an `L`-frame moving
/// average smoother. Whenever a peak arrives at sample `t`, the minimum stays `<= ceiling / pk`
/// for all `L` samples `[t, t + L - 1]`, guaranteeing `g_smooth <= ceiling / pk` at the exact
/// instant sample `t` exits the delay line (0.0% overshoot) while keeping bit-exact `1.0x`
/// passthrough whenever `|sample * volume| <= CEILING_LINEAR`.
#[derive(Debug, Clone)]
pub struct TransitionLimiter {
    delay_buf: VecDeque<[f64; 2]>,
    /// Monotonic queue of `(sample_index, raw_required_gain)` for O(1) sliding-window minimum.
    min_deque: VecDeque<(u64, f64)>,
    /// Circular buffer of the last `LOOKAHEAD_FRAMES` released envelope gains for smoothing.
    gain_window: [f64; LOOKAHEAD_FRAMES],
    gain_pos: usize,
    /// Number of entries in `gain_window` currently `< 1.0`, enabling bit-exact 1.0x bypass.
    active_count: usize,
    sample_idx: u64,
    g_fast: f64,
    g_slow: f64,
    rel_fast: f64,
    att_slow: f64,
    rel_slow: f64,
}

impl TransitionLimiter {
    pub fn new() -> Self {
        let fs = f64::from(SAMPLE_RATE);
        Self {
            delay_buf: VecDeque::with_capacity(LOOKAHEAD_FRAMES + 4),
            min_deque: VecDeque::with_capacity(LOOKAHEAD_FRAMES + 4),
            gain_window: [1.0; LOOKAHEAD_FRAMES],
            gain_pos: 0,
            active_count: 0,
            sample_idx: 0,
            g_fast: 1.0,
            g_slow: 1.0,
            rel_fast: (-1.0 / (0.050 * fs)).exp(),
            att_slow: (-1.0 / (0.020 * fs)).exp(),
            rel_slow: (-1.0 / (0.250 * fs)).exp(),
        }
    }

    /// Number of stereo frames currently held in the internal lookahead delay line.
    #[inline]
    pub fn buffered_frames(&self) -> usize {
        self.delay_buf.len()
    }

    /// Update lookahead gain state with one volume-scaled stereo frame and return the current
    /// smoothed gain multiplier in `(0.0, 1.0]`.
    #[inline]
    fn step_gain(&mut self, frame: [f64; 2]) -> f64 {
        let pk = frame[0].abs().max(frame[1].abs());
        let g_raw = if pk.is_finite() && pk > CEILING_LINEAR {
            (CEILING_LINEAR / pk).clamp(1e-6, 1.0)
        } else {
            1.0
        };

        let idx = self.sample_idx;
        self.sample_idx += 1;

        while self.min_deque.back().is_some_and(|&(_, g)| g >= g_raw) {
            self.min_deque.pop_back();
        }
        self.min_deque.push_back((idx, g_raw));
        let window_start = idx.saturating_sub((LOOKAHEAD_FRAMES - 1) as u64);
        while self
            .min_deque
            .front()
            .is_some_and(|&(i, _)| i < window_start)
        {
            self.min_deque.pop_front();
        }
        let g_min = self.min_deque.front().map_or(1.0, |&(_, g)| g);

        // Two-stage program-dependent release:
        // - Fast envelope tracks downward instantaneously (guarantees g_env <= g_min) and recovers
        //   in 50 ms so isolated drum transients don't duck the following beat.
        // - Slow envelope attacks gently (20 ms) and releases in 250 ms so sustained loud overlaps
        //   hold steady without kick-rate pumping.
        if g_min < self.g_fast {
            self.g_fast = g_min;
        } else {
            self.g_fast = self.rel_fast * self.g_fast + (1.0 - self.rel_fast) * g_min;
            if self.g_fast > 1.0 - 1e-12 {
                self.g_fast = 1.0;
            }
        }
        if g_min < self.g_slow {
            self.g_slow = self.att_slow * self.g_slow + (1.0 - self.att_slow) * g_min;
        } else {
            self.g_slow = self.rel_slow * self.g_slow + (1.0 - self.rel_slow) * g_min;
            if self.g_slow > 1.0 - 1e-12 {
                self.g_slow = 1.0;
            }
        }
        let g_env = self.g_fast.min(self.g_slow);

        let old = self.gain_window[self.gain_pos];
        if old < 1.0 - 1e-12 {
            self.active_count = self.active_count.saturating_sub(1);
        }
        self.gain_window[self.gain_pos] = g_env;
        if g_env < 1.0 - 1e-12 {
            self.active_count += 1;
        }
        self.gain_pos = (self.gain_pos + 1) % LOOKAHEAD_FRAMES;

        if self.active_count == 0 {
            1.0
        } else {
            let sum: f64 = self.gain_window.iter().sum();
            (sum / LOOKAHEAD_FRAMES as f64).clamp(1e-6, 1.0)
        }
    }

    /// Process interleaved stereo `input` frames scaled by software `volume` (applied *before*
    /// peak detection), appending limited interleaved stereo samples to `out`.
    ///
    /// The first `LOOKAHEAD_FRAMES - 1` frames prime the internal lookahead queue; every
    /// subsequent frame emits one delayed, zero-overshoot limited stereo frame.
    pub fn process(&mut self, input: &[f64], volume: f64, out: &mut Vec<f64>) {
        let vol = if volume.is_finite() {
            volume.max(0.0)
        } else {
            1.0
        };
        for chunk in input.chunks_exact(CHANNELS) {
            let l = if chunk[0].is_finite() {
                chunk[0] * vol
            } else {
                0.0
            };
            let r = if chunk[1].is_finite() {
                chunk[1] * vol
            } else {
                0.0
            };
            let frame = [l, r];
            self.delay_buf.push_back(frame);
            let gain = self.step_gain(frame);

            if self.delay_buf.len() >= LOOKAHEAD_FRAMES {
                if let Some(delayed) = self.delay_buf.pop_front() {
                    out.push(delayed[0] * gain);
                    out.push(delayed[1] * gain);
                }
            }
        }
    }

    /// Drain all remaining buffered lookahead frames cleanly at transition completion or abort,
    /// optionally peeking into `peek_continuation` (raw post-exit Deck B PCM, unscaled by volume)
    /// so boundary peaks on the continuation stream are anticipated without consuming them.
    pub fn flush(&mut self, peek_continuation: &[f64], volume: f64, out: &mut Vec<f64>) {
        let vol = if volume.is_finite() {
            volume.max(0.0)
        } else {
            1.0
        };
        let remaining = self.delay_buf.len();
        for k in 0..remaining {
            let peek = if (k + 1) * CHANNELS <= peek_continuation.len() {
                let l = peek_continuation[k * CHANNELS];
                let r = peek_continuation[k * CHANNELS + 1];
                [
                    if l.is_finite() { l * vol } else { 0.0 },
                    if r.is_finite() { r * vol } else { 0.0 },
                ]
            } else {
                [0.0, 0.0]
            };
            let gain = self.step_gain(peek);
            if let Some(delayed) = self.delay_buf.pop_front() {
                out.push(delayed[0] * gain);
                out.push(delayed[1] * gain);
            }
        }
    }
}

impl Default for TransitionLimiter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn brickwall_holds_ceiling_with_zero_overshoot_even_on_frame_zero_spike() {
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 4;
        // Two loud -5.4 dBFS RMS club masters summed full-level (peaks up to +4.5 dBFS / 1.68 linear),
        // including an immediate +6 dBFS transient right on frame 0!
        let mut input = Vec::with_capacity(n_frames * CHANNELS);
        let beat_frames = (fs * 0.5) as usize;
        for i in 0..n_frames {
            let t = i as f64 / fs;
            let in_beat = i % beat_frames;
            let kick = if in_beat < 2205 {
                let env = (-(in_beat as f64) / 600.0).exp();
                1.65 * env * (2.0 * PI * 65.0 * in_beat as f64 / fs + PI / 2.0).sin()
            } else {
                0.0
            };
            let pad = 0.65 * (2.0 * PI * 220.0 * t).sin() + 0.45 * (2.0 * PI * 880.0 * t).sin();
            let s = kick + pad;
            input.push(s);
            input.push(s);
        }

        let mut lim = TransitionLimiter::new();
        let mut out = Vec::with_capacity(input.len());
        for chunk in input.chunks(512 * CHANNELS) {
            lim.process(chunk, 1.0, &mut out);
        }
        lim.flush(&[], 1.0, &mut out);

        assert_eq!(out.len(), input.len(), "zero samples dropped or added");
        let clipped_count = out.iter().filter(|&&s| s.abs() > 1.0).count();
        let max_abs = out.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert_eq!(
            clipped_count, 0,
            "expected 0 clipped samples, max={max_abs}"
        );
        assert!(
            max_abs <= CEILING_LINEAR + 1e-6,
            "exceeded -0.5 dBFS ceiling: max_abs={max_abs:.6} vs {CEILING_LINEAR:.6}"
        );
    }

    #[test]
    fn quiet_software_volume_is_bit_exact_transparent_with_zero_pumping() {
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = 4096;
        let mut input = Vec::with_capacity(n_frames * CHANNELS);
        for i in 0..n_frames {
            // Summed tracks peaking at +5.5 dBFS (1.9 linear) before software volume.
            let s = 1.9 * (2.0 * PI * 440.0 * i as f64 / fs).sin();
            input.push(s);
            input.push(s);
        }

        // At 0.2 software volume, scaled peak is 0.38 (well below -0.5 dBFS ceiling):
        // limiter must apply literally 1.0x gain (bit-exact transparent!).
        let volume = 0.2;
        let mut lim = TransitionLimiter::new();
        let mut out = Vec::with_capacity(input.len());
        lim.process(&input, volume, &mut out);
        lim.flush(&[], volume, &mut out);

        assert_eq!(out.len(), input.len());
        for (i, (&x, &y)) in input.iter().zip(out.iter()).enumerate() {
            assert!(
                (y - x * volume).abs() < 1e-12,
                "quiet volume sample {i} was modified: got {y}, expected {}",
                x * volume
            );
        }
    }
}
