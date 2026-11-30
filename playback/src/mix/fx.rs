//! Clean-room real-time DJ transition FX processors:
//! - [`BeatRollLooper`]: beat-synced seamless loop/roll capture and repeat with seam crossfade.
//! - [`DeckEcho`]: stereo interpolated feedback delay with band-limited feedback and BIBO stability.
//! - [`DeckReverb`]: 8-channel Hadamard Feedback Delay Network (FDN) with stereo all-pass input
//!   diffusion, analytical RT60 decay mapping, HF damping, and brightness tone shaping.

use std::f64::consts::{FRAC_PI_2, PI};

use crate::SAMPLE_RATE;

/// Maximum captured loop/roll duration in frames (16 s at 44.1 kHz, covers 4-bar loops down to 60 BPM).
const MAX_ROLL_FRAMES: usize = 16 * SAMPLE_RATE as usize;
/// Minimum loop/roll duration in frames (~5.8 ms) to prevent degenerate ultra-short buzzing.
const MIN_ROLL_FRAMES: usize = 256;
/// Raised-cosine seam crossfade length in frames (~2.9 ms) for click-free loop wrap.
const ROLL_SEAM_FRAMES: usize = 128;

/// Maximum stereo echo delay in frames (2.5 s at 44.1 kHz).
const MAX_ECHO_FRAMES: usize = (SAMPLE_RATE as usize * 5) / 2;

/// Mutually prime base FDN delay lengths in samples at 44.1 kHz (25 ms..67 ms at `room_size = 0.5`).
const FDN_BASE_DELAYS: [usize; 8] = [1103, 1277, 1481, 1693, 1933, 2207, 2531, 2953];
/// Maximum room-size delay multiplier (`room_size = 1.0` -> `1.5x` base length).
const FDN_MAX_ROOM_SCALE: f64 = 1.5;
/// Input stereo Schroeder all-pass diffuser lengths (left, right).
const DIFFUSER_L: [usize; 2] = [142, 379];
const DIFFUSER_R: [usize; 2] = [173, 419];
const DIFFUSER_GAIN: f64 = 0.5;
/// Hadamard `H_8` normalization factor (`1 / sqrt(8)`).
const HADAMARD_NORM: f64 = std::f64::consts::FRAC_1_SQRT_2 * 0.5;

#[inline]
fn sanitize(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

/// Smooth soft saturation: essentially linear for `|x| <= 0.5`, asymptotes smoothly at `+-2.0`.
#[inline]
fn soft_limit(x: f64) -> f64 {
    2.0 * (0.5 * x).tanh()
}

/// 1-pole low-pass smoothing coefficient for time constant `tau_sec`.
#[inline]
fn smooth_coeff(tau_sec: f64) -> f64 {
    (-1.0 / (tau_sec * f64::from(SAMPLE_RATE))).exp()
}

/// 1-pole low-pass cutoff coefficient for frequency `fc_hz`.
#[inline]
fn lp_coeff(fc_hz: f64) -> f64 {
    let clamped = fc_hz.clamp(20.0, 0.45 * f64::from(SAMPLE_RATE));
    (-2.0 * PI * clamped / f64::from(SAMPLE_RATE)).exp()
}

/// Beat-synced loop/roll processor (`audio.fade_out_roll_time_curves`).
///
/// Records incoming frames from transition start until one full `roll_time_ms` loop phrase
/// (plus a small seam-crossfade tail) has been captured, then repeats the captured loop
/// seamlessly with raised-cosine crossfading across every wrap boundary.
pub struct BeatRollLooper {
    buffer: Vec<[f64; 2]>,
    target_frames: usize,
    read_pos: usize,
    looping: bool,
}

impl BeatRollLooper {
    /// Construct a new looper targeting an initial loop length in milliseconds.
    pub fn new(initial_roll_ms: f64) -> Self {
        let target_frames = Self::ms_to_frames(initial_roll_ms);
        Self {
            buffer: Vec::with_capacity((target_frames + ROLL_SEAM_FRAMES).min(MAX_ROLL_FRAMES)),
            target_frames,
            read_pos: 0,
            looping: false,
        }
    }

    #[inline]
    fn ms_to_frames(ms: f64) -> usize {
        if !ms.is_finite() || ms <= 0.0 {
            return 0;
        }
        ((ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize)
            .clamp(MIN_ROLL_FRAMES, MAX_ROLL_FRAMES - ROLL_SEAM_FRAMES)
    }

    /// Returns `true` once the looper has captured a complete loop phrase and can sustain
    /// output even if the upstream decoder reaches EOF.
    #[inline]
    pub fn is_looping(&self) -> bool {
        self.looping
    }

    /// Process one stereo frame through the loop/roll processor.
    ///
    /// Pass `input = Some(frame)` during normal deck playback, or `None` if the upstream
    /// deck reached EOF while looping.
    pub fn process(&mut self, input: Option<[f64; 2]>, roll_ms: f64) -> [f64; 2] {
        let requested = Self::ms_to_frames(roll_ms);
        if requested == 0 {
            return input.unwrap_or([0.0, 0.0]);
        }

        if !self.looping {
            self.target_frames = requested;
            let frame = match input {
                Some(f) => [sanitize(f[0]), sanitize(f[1])],
                None => {
                    // Upstream hit EOF before filling the full requested loop: if we captured
                    // at least `MIN_ROLL_FRAMES`, loop what we captured cleanly.
                    if self.buffer.len() >= MIN_ROLL_FRAMES {
                        self.target_frames = self.buffer.len();
                        self.looping = true;
                        self.read_pos = 0;
                        return self.read_loop_frame(self.target_frames);
                    }
                    return [0.0, 0.0];
                }
            };
            if self.buffer.len() < MAX_ROLL_FRAMES {
                self.buffer.push(frame);
            }
            if self.buffer.len() >= self.target_frames {
                self.looping = true;
                self.read_pos = 0;
            }
            return frame;
        }

        // Capture a short seam-crossfade tail right after `target_frames` while live audio is still
        // available, so the first wrap and all subsequent wraps crossfade smoothly across the seam.
        if let Some(f) = input {
            let max_tail = (self.target_frames + ROLL_SEAM_FRAMES).min(MAX_ROLL_FRAMES);
            if self.buffer.len() < max_tail {
                self.buffer.push([sanitize(f[0]), sanitize(f[1])]);
            }
        }

        let active_len =
            requested.clamp(MIN_ROLL_FRAMES, self.buffer.len().min(self.target_frames));
        self.read_loop_frame(active_len)
    }

    fn read_loop_frame(&mut self, active_len: usize) -> [f64; 2] {
        if active_len == 0 || self.buffer.is_empty() {
            return [0.0, 0.0];
        }
        if self.read_pos >= active_len {
            self.read_pos %= active_len;
        }
        let pos = self.read_pos;
        let primary = self.buffer[pos];

        let seam = ROLL_SEAM_FRAMES.min(active_len / 4);
        let out = if seam > 0 && pos < seam {
            // Smooth equal-power fade-in from the post-loop tail (or loop end) into the loop start.
            let tail_idx = if active_len + pos < self.buffer.len() {
                active_len + pos
            } else {
                active_len - seam + pos
            };
            let tail = self.buffer[tail_idx];
            let alpha = (pos as f64 + 0.5) / seam as f64;
            let theta = alpha * FRAC_PI_2;
            let w_new = theta.sin();
            let w_old = theta.cos();
            [
                primary[0] * w_new + tail[0] * w_old,
                primary[1] * w_new + tail[1] * w_old,
            ]
        } else {
            primary
        };

        self.read_pos = (pos + 1) % active_len;
        out
    }
}

/// Stereo beat-synced feedback delay (`audio.fade_out_echo_*_curves`).
pub struct DeckEcho {
    buf_l: Vec<f64>,
    buf_r: Vec<f64>,
    write_pos: usize,
    // 1-pole feedback tone shaping (HP ~120 Hz + LP ~8 kHz)
    fb_hp_z: [f64; 2],
    fb_hp_a: f64,
    fb_lp_z: [f64; 2],
    fb_lp_a: f64,
    // Parameter smoothers (~5 ms)
    param_a: f64,
    sm_delay: f64,
    sm_feedback: f64,
    sm_send: f64,
    sm_dry_wet: f64,
    initialized: bool,
    // Tail RMS envelope tracker (~30 ms)
    tail_env_sq: f64,
    env_a: f64,
}

impl DeckEcho {
    pub fn new() -> Self {
        Self {
            buf_l: vec![0.0; MAX_ECHO_FRAMES],
            buf_r: vec![0.0; MAX_ECHO_FRAMES],
            write_pos: 0,
            fb_hp_z: [0.0; 2],
            fb_hp_a: lp_coeff(120.0),
            fb_lp_z: [0.0; 2],
            fb_lp_a: lp_coeff(8_000.0),
            param_a: smooth_coeff(0.005),
            sm_delay: 0.5 * f64::from(SAMPLE_RATE),
            sm_feedback: 0.67,
            sm_send: 1.0,
            sm_dry_wet: 0.0,
            initialized: false,
            tail_env_sq: 0.0,
            env_a: smooth_coeff(0.030),
        }
    }

    /// Process one stereo frame and return the **wet echo signal** (scaled by `dry_wet`),
    /// along with the smoothed `dry_wet` coefficient so the caller can blend dry/wet cleanly
    /// across parallel FX units.
    pub fn process_wet(
        &mut self,
        dry: [f64; 2],
        delay_ms: f64,
        feedback: f64,
        send_level: f64,
        dry_wet: f64,
    ) -> ([f64; 2], f64) {
        let delay_samples = (sanitize(delay_ms).clamp(10.0, 2_400.0) * f64::from(SAMPLE_RATE)
            / 1000.0)
            .clamp(1.0, (MAX_ECHO_FRAMES - 2) as f64);
        let fb_target = sanitize(feedback).clamp(0.0, 0.92);
        let send_target = sanitize(send_level).clamp(0.0, 1.0);
        let dw_target = sanitize(dry_wet).clamp(0.0, 1.0);

        if !self.initialized {
            self.sm_delay = delay_samples;
            self.sm_feedback = fb_target;
            self.sm_send = send_target;
            self.sm_dry_wet = dw_target;
            self.initialized = true;
        } else {
            let a = self.param_a;
            let b = 1.0 - a;
            self.sm_delay = a * self.sm_delay + b * delay_samples;
            self.sm_feedback = a * self.sm_feedback + b * fb_target;
            self.sm_send = a * self.sm_send + b * send_target;
            self.sm_dry_wet = a * self.sm_dry_wet + b * dw_target;
        }

        // Fractional linear-interpolated read at `write_pos - sm_delay`.
        let len = MAX_ECHO_FRAMES;
        let read_f = self.write_pos as f64 - self.sm_delay;
        let read_wrapped = read_f.rem_euclid(len as f64);
        let idx0 = read_wrapped as usize % len;
        let idx1 = (idx0 + 1) % len;
        let frac = read_wrapped - read_wrapped.floor();

        let dl = self.buf_l[idx0] + frac * (self.buf_l[idx1] - self.buf_l[idx0]);
        let dr = self.buf_r[idx0] + frac * (self.buf_r[idx1] - self.buf_r[idx0]);

        // Feedback tone filter: mild LP (~8 kHz) + HP (~120 Hz) to keep repeats clean and warm.
        let lp_l = (1.0 - self.fb_lp_a) * dl + self.fb_lp_a * self.fb_lp_z[0];
        let lp_r = (1.0 - self.fb_lp_a) * dr + self.fb_lp_a * self.fb_lp_z[1];
        self.fb_lp_z = [lp_l, lp_r];

        self.fb_hp_z[0] = (1.0 - self.fb_hp_a) * lp_l + self.fb_hp_a * self.fb_hp_z[0];
        self.fb_hp_z[1] = (1.0 - self.fb_hp_a) * lp_r + self.fb_hp_a * self.fb_hp_z[1];
        let fb_l = lp_l - self.fb_hp_z[0];
        let fb_r = lp_r - self.fb_hp_z[1];

        let in_l = sanitize(dry[0]) * self.sm_send;
        let in_r = sanitize(dry[1]) * self.sm_send;
        self.buf_l[self.write_pos] = soft_limit(in_l + fb_l * self.sm_feedback);
        self.buf_r[self.write_pos] = soft_limit(in_r + fb_r * self.sm_feedback);
        self.write_pos = (self.write_pos + 1) % len;

        let wet = [dl * self.sm_dry_wet, dr * self.sm_dry_wet];
        let inst_sq = 0.5 * (wet[0] * wet[0] + wet[1] * wet[1]);
        self.tail_env_sq = self.env_a * self.tail_env_sq + (1.0 - self.env_a) * inst_sq;
        (wet, self.sm_dry_wet)
    }

    /// Current RMS level of the wet echo output (used to detect when a post-overlap tail is silent).
    #[inline]
    pub fn tail_rms(&self) -> f64 {
        self.tail_env_sq.max(0.0).sqrt()
    }
}

impl Default for DeckEcho {
    fn default() -> Self {
        Self::new()
    }
}

struct AllpassStage {
    buf: Vec<f64>,
    pos: usize,
}

impl AllpassStage {
    fn new(delay: usize) -> Self {
        Self {
            buf: vec![0.0; delay.max(1)],
            pos: 0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let d = self.buf[self.pos];
        let v = x + DIFFUSER_GAIN * d;
        self.buf[self.pos] = v;
        self.pos = (self.pos + 1) % self.buf.len();
        d - DIFFUSER_GAIN * v
    }
}

/// 8-channel Hadamard Feedback Delay Network (FDN) stereo reverb
/// (`audio.fade_out_reverb_*_curves`).
pub struct DeckReverb {
    diff_l: [AllpassStage; 2],
    diff_r: [AllpassStage; 2],
    lines: [Vec<f64>; 8],
    line_pos: [usize; 8],
    damp_z: [f64; 8],
    bright_z: [f64; 2],
    dc_x: [f64; 2],
    dc_y: [f64; 2],
    dc_r: f64,
    // Parameter smoothers (~5 ms)
    param_a: f64,
    sm_send: f64,
    sm_dry_wet: f64,
    sm_damping: f64,
    sm_brightness: f64,
    sm_room_size: f64,
    initialized: bool,
    // Tail RMS envelope tracker (~30 ms)
    tail_env_sq: f64,
    env_a: f64,
}

impl DeckReverb {
    pub fn new() -> Self {
        let lines = std::array::from_fn(|i| {
            let max_len = ((FDN_BASE_DELAYS[i] as f64 * FDN_MAX_ROOM_SCALE).ceil() as usize) + 2;
            vec![0.0; max_len]
        });
        Self {
            diff_l: [
                AllpassStage::new(DIFFUSER_L[0]),
                AllpassStage::new(DIFFUSER_L[1]),
            ],
            diff_r: [
                AllpassStage::new(DIFFUSER_R[0]),
                AllpassStage::new(DIFFUSER_R[1]),
            ],
            lines,
            line_pos: [0; 8],
            damp_z: [0.0; 8],
            bright_z: [0.0; 2],
            dc_x: [0.0; 2],
            dc_y: [0.0; 2],
            dc_r: 1.0 - (2.0 * PI * 20.0 / f64::from(SAMPLE_RATE)),
            param_a: smooth_coeff(0.005),
            sm_send: 1.0,
            sm_dry_wet: 0.0,
            sm_damping: 0.1,
            sm_brightness: 0.6928,
            sm_room_size: 0.5,
            initialized: false,
            tail_env_sq: 0.0,
            env_a: smooth_coeff(0.030),
        }
    }

    /// In-place 8-point normalized Walsh-Hadamard orthogonal transform (`H_8 / sqrt(8)`).
    #[inline]
    fn hadamard8(v: &mut [f64; 8]) {
        // Stage 1 (stride 1)
        for i in (0..8).step_by(2) {
            let a = v[i];
            let b = v[i + 1];
            v[i] = a + b;
            v[i + 1] = a - b;
        }
        // Stage 2 (stride 2)
        for i in (0..8).step_by(4) {
            for j in 0..2 {
                let a = v[i + j];
                let b = v[i + j + 2];
                v[i + j] = a + b;
                v[i + j + 2] = a - b;
            }
        }
        // Stage 3 (stride 4) + unitary normalization
        for j in 0..4 {
            let a = v[j];
            let b = v[j + 4];
            v[j] = (a + b) * HADAMARD_NORM;
            v[j + 4] = (a - b) * HADAMARD_NORM;
        }
    }

    /// Process one stereo frame and return `(wet_scaled_by_dry_wet, smoothed_dry_wet)`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_wet(
        &mut self,
        dry: [f64; 2],
        brightness: f64,
        damping: f64,
        decay_time_ms: f64,
        room_size: f64,
        send_level: f64,
        dry_wet: f64,
    ) -> ([f64; 2], f64) {
        let bright_t = sanitize(brightness).clamp(0.0, 1.0);
        let damp_t = sanitize(damping).clamp(0.0, 1.0);
        let decay_sec = (sanitize(decay_time_ms) / 1000.0).clamp(0.1, 15.0);
        let room_t = sanitize(room_size).clamp(0.0, 1.0);
        let send_t = sanitize(send_level).clamp(0.0, 1.0);
        let dw_t = sanitize(dry_wet).clamp(0.0, 1.0);

        if !self.initialized {
            self.sm_brightness = bright_t;
            self.sm_damping = damp_t;
            self.sm_room_size = room_t;
            self.sm_send = send_t;
            self.sm_dry_wet = dw_t;
            self.initialized = true;
        } else {
            let a = self.param_a;
            let b = 1.0 - a;
            self.sm_brightness = a * self.sm_brightness + b * bright_t;
            self.sm_damping = a * self.sm_damping + b * damp_t;
            self.sm_room_size = a * self.sm_room_size + b * room_t;
            self.sm_send = a * self.sm_send + b * send_t;
            self.sm_dry_wet = a * self.sm_dry_wet + b * dw_t;
        }

        // Input send + 2-stage stereo all-pass diffusion.
        let mut xl = sanitize(dry[0]) * self.sm_send;
        let mut xr = sanitize(dry[1]) * self.sm_send;
        xl = self.diff_l[0].process(xl);
        xl = self.diff_l[1].process(xl);
        xr = self.diff_r[0].process(xr);
        xr = self.diff_r[1].process(xr);

        // Brightness input low-pass filter (`1.2 kHz`..`16 kHz` log-mapped).
        let bright_fc = 1_200.0 * (16_000.0 / 1_200.0_f64).powf(self.sm_brightness);
        let bright_a = lp_coeff(bright_fc);
        self.bright_z[0] = (1.0 - bright_a) * xl + bright_a * self.bright_z[0];
        self.bright_z[1] = (1.0 - bright_a) * xr + bright_a * self.bright_z[1];
        let in_l = self.bright_z[0];
        let in_r = self.bright_z[1];

        let room_scale = 0.5 + self.sm_room_size; // [0.5, 1.5], 1.0 at room_size = 0.5
        let damp_coeff = (self.sm_damping * 0.75).clamp(0.0, 0.85);
        let fs = f64::from(SAMPLE_RATE);

        let mut tapped = [0.0_f64; 8];
        let mut gains = [0.0_f64; 8];

        for i in 0..8 {
            let line = &self.lines[i];
            let cap = line.len();
            let delay_f = (FDN_BASE_DELAYS[i] as f64 * room_scale).clamp(64.0, (cap - 2) as f64);
            let read_f = (self.line_pos[i] as f64 - delay_f).rem_euclid(cap as f64);
            let idx0 = read_f as usize % cap;
            let idx1 = (idx0 + 1) % cap;
            let frac = read_f - read_f.floor();
            let raw = line[idx0] + frac * (line[idx1] - line[idx0]);

            // Analytical RT60 gain: `g_i = 10^(-3 * L_i / (fs * T60))`.
            let g = 10.0_f64
                .powf(-3.0 * delay_f / (fs * decay_sec))
                .clamp(0.0, 0.9985);
            gains[i] = g;

            // Per-line 1-pole HF damping filter.
            let damped = (1.0 - damp_coeff) * raw + damp_coeff * self.damp_z[i];
            self.damp_z[i] = damped;
            tapped[i] = damped;
        }

        // Decorrelated stereo readout before feedback mixing (unitary RMS scaling).
        const OUT_SCALE: f64 = HADAMARD_NORM;
        let wet_l_raw = (tapped[0] + tapped[1] - tapped[2] + tapped[3] + tapped[4] - tapped[5]
            + tapped[6]
            - tapped[7])
            * OUT_SCALE;
        let wet_r_raw = (tapped[0] - tapped[1] + tapped[2] + tapped[3] - tapped[4] + tapped[5]
            - tapped[6]
            + tapped[7])
            * OUT_SCALE;

        // 20 Hz DC blocker on wet output.
        let wet_l = wet_l_raw - self.dc_x[0] + self.dc_r * self.dc_y[0];
        let wet_r = wet_r_raw - self.dc_x[1] + self.dc_r * self.dc_y[1];
        self.dc_x = [wet_l_raw, wet_r_raw];
        self.dc_y = [wet_l, wet_r];

        // Orthogonal Hadamard feedback mixing + stereo injection (`1/sqrt(4)` energy-balanced).
        let mut mixed = tapped;
        Self::hadamard8(&mut mixed);
        let inj_l = in_l * 0.5;
        let inj_r = in_r * 0.5;
        for i in 0..8 {
            let inj = if i % 2 == 0 { inj_l } else { inj_r };
            let next = soft_limit(mixed[i] * gains[i] + inj);
            let pos = self.line_pos[i];
            self.lines[i][pos] = next;
            self.line_pos[i] = (pos + 1) % self.lines[i].len();
        }

        let wet = [wet_l * self.sm_dry_wet, wet_r * self.sm_dry_wet];
        let inst_sq = 0.5 * (wet[0] * wet[0] + wet[1] * wet[1]);
        self.tail_env_sq = self.env_a * self.tail_env_sq + (1.0 - self.env_a) * inst_sq;
        (wet, self.sm_dry_wet)
    }

    /// Current RMS level of the wet reverb output.
    #[inline]
    pub fn tail_rms(&self) -> f64 {
        self.tail_env_sq.max(0.0).sqrt()
    }
}

impl Default for DeckReverb {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_produces_timed_decaying_repeats_and_stays_bibo_stable() {
        let mut echo = DeckEcho::new();
        let delay_ms = 200.0; // 8820 frames at 44.1 kHz
        let delay_frames = (delay_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize;
        let feedback = 0.67;

        let mut out = Vec::with_capacity(delay_frames * 4);
        for i in 0..(delay_frames * 4) {
            // Short 1 kHz burst in first 100 frames (so feedback HP/LP passes cleanly).
            let dry = if i < 100 {
                let s = 0.8 * (2.0 * PI * 1_000.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
                [s, s]
            } else {
                [0.0, 0.0]
            };
            let (wet, dw) = echo.process_wet(dry, delay_ms, feedback, 1.0, 1.0);
            assert!((dw - 1.0).abs() < 1e-6);
            assert!(wet[0].is_finite() && wet[1].is_finite());
            out.push(wet[0]);
        }

        let peak_in = |start: usize, len: usize| -> f64 {
            out[start..start + len]
                .iter()
                .fold(0.0_f64, |m, &x| m.max(x.abs()))
        };
        let p1 = peak_in(delay_frames.saturating_sub(10), 140);
        let p2 = peak_in(2 * delay_frames - 10, 140);
        let p3 = peak_in(3 * delay_frames - 10, 140);
        let between = peak_in(delay_frames / 2, 100);

        assert!(between < 1e-6, "no echo before first delay: {between}");
        assert!(p1 > 0.7, "first echo repeat should be strong: {p1}");
        assert!(
            p2 > 0.3 && p2 < p1,
            "second echo should decay below first: p1={p1}, p2={p2}"
        );
        assert!(
            p3 > 0.15 && p3 < p2,
            "third echo should decay monotonically: p2={p2}, p3={p3}"
        );
    }

    #[test]
    fn reverb_fdn_is_unitary_stable_and_tracks_rt60_decay() {
        let mut rev = DeckReverb::new();
        let fs = SAMPLE_RATE as usize;

        // Excite with 50 ms of 1 kHz stereo burst, then feed silence for 2.5 s at T60 = 1.5 s.
        let mut peak_early = 0.0_f64;
        let mut peak_mid = 0.0_f64;
        let mut peak_late = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for i in 0..(fs * 3) {
            let dry = if i < fs / 20 {
                let s = 0.6 * (2.0 * PI * 1_000.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
                [s, -s * 0.8]
            } else {
                [0.0, 0.0]
            };
            let (wet, _) = rev.process_wet(dry, 0.6928, 0.1, 1_500.0, 0.5, 1.0, 1.0);
            assert!(wet[0].is_finite() && wet[1].is_finite());
            let amp = wet[0].abs().max(wet[1].abs());
            max_abs = max_abs.max(amp);
            if (fs / 10..fs / 5).contains(&i) {
                peak_early = peak_early.max(amp);
            } else if (fs..fs + fs / 10).contains(&i) {
                peak_mid = peak_mid.max(amp);
            } else if (2 * fs..2 * fs + fs / 10).contains(&i) {
                peak_late = peak_late.max(amp);
            }
        }

        assert!(max_abs < 3.0, "reverb must stay bounded: {max_abs}");
        assert!(
            peak_early > 0.05,
            "reverb must build wet energy: {peak_early}"
        );
        assert!(
            peak_mid < peak_early * 0.5 && peak_late < peak_mid * 0.5,
            "reverb tail must decay exponentially: early={peak_early}, mid={peak_mid}, late={peak_late}"
        );
    }

    #[test]
    fn beat_roll_looper_captures_and_repeats_without_discontinuity() {
        let roll_ms = 250.0; // 11025 frames
        let roll_frames = (roll_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize;
        let mut looper = BeatRollLooper::new(roll_ms);

        // Feed a smooth 88 Hz sine (exact integer cycles across 250 ms = 22 cycles).
        let mut out = Vec::with_capacity(roll_frames * 3);
        for i in 0..(roll_frames * 3) {
            let s = (2.0 * PI * 88.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
            // After 1.25 loops, alter input to 0.0 to prove output comes from captured loop.
            let inp = if i < roll_frames + ROLL_SEAM_FRAMES + 10 {
                Some([s, -s])
            } else {
                Some([0.0, 0.0])
            };
            let y = looper.process(inp, roll_ms);
            out.push(y[0]);
        }

        assert!(looper.is_looping());
        // Verify second repeat matches first loop interior and has no click spike at wrap seam.
        let seam_jump = (out[roll_frames] - out[roll_frames - 1]).abs();
        let normal_step = 2.0 * PI * 88.0 / f64::from(SAMPLE_RATE);
        assert!(
            seam_jump < normal_step * 2.5,
            "loop wrap seam must be click-free: jump={seam_jump}, step={normal_step}"
        );
        let repeat_rms = (out[2 * roll_frames..3 * roll_frames]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            / roll_frames as f64)
            .sqrt();
        assert!(
            repeat_rms > 0.65,
            "looped output must sustain energy after input stops: rms={repeat_rms}"
        );
    }
}
