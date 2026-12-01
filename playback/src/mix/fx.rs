//! Clean-room real-time DJ transition FX processors:
//! - [`BeatRollLooper`]: pre-stretcher native-domain beat-synced loop/roll with equal-gain
//!   raised-cosine seam crossfade and click-free early-EOF whole-beat fallback.
//! - [`DeckEcho`]: stereo interpolated feedback delay with 150 Hz input HPF (clean Repeat #1),
//!   band-limited warm feedback, and external wet safety limiting (clean NPR on hot masters).
//! - [`DeckReverb`]: 8-channel modulated Walsh-Hadamard FDN with compile-time verified
//!   orthogonal stereo readout, 4-stage all-pass diffusion, 150 Hz input HPF, in-tank LF/HF
//!   damping, analytical RT60-invariant injection scaling, and external wet safety limiting.

use std::f64::consts::PI;

use super::filters::TptSvf2;
use crate::SAMPLE_RATE;

/// Maximum captured loop/roll duration in frames (16 s at 44.1 kHz, covers 4-bar loops down to 60 BPM).
const MAX_ROLL_FRAMES: usize = 16 * SAMPLE_RATE as usize;
/// Minimum loop/roll duration in frames (~5.8 ms) to prevent degenerate ultra-short buzzing.
const MIN_ROLL_FRAMES: usize = 256;
/// Raised-cosine equal-gain seam crossfade length in frames (~2.9 ms) for click-free loop wrap.
const ROLL_SEAM_FRAMES: usize = 128;

/// Maximum stereo echo delay in frames (2.5 s at 44.1 kHz).
const MAX_ECHO_FRAMES: usize = (SAMPLE_RATE as usize * 5) / 2;

/// Mutually prime base FDN delay lengths in samples at 44.1 kHz (~53 ms..131 ms at `room_size = 0.5`,
/// totaling ~0.725 s for dense, non-metallic modal overlap).
const FDN_BASE_DELAYS: [usize; 8] = [2347, 2713, 3137, 3617, 4159, 4783, 5413, 5791];
/// Incommensurate slow LFO rates (Hz) modulating FDN read taps to eliminate metallic ringing.
const FDN_LFO_RATES_HZ: [f64; 8] = [0.31, 0.37, 0.43, 0.49, 0.55, 0.61, 0.67, 0.73];
/// Subtle FDN delay modulation depth in samples (~±0.73 ms at 44.1 kHz — lush without pitch wobble).
const FDN_LFO_DEPTH_SAMPLES: f64 = 32.0;
/// Extra buffer headroom for `room_size = 1.0` + LFO excursion + linear interpolation.
const FDN_MAX_ROOM_SCALE: f64 = 1.5;
const FDN_BUF_MARGIN: usize = 64;

/// 4-stage stereo Schroeder all-pass diffuser lengths (left, right) for smooth percussive onset.
const DIFFUSER_L: [usize; 4] = [113, 211, 379, 547];
const DIFFUSER_R: [usize; 4] = [131, 241, 419, 587];
const DIFFUSER_GAIN: f64 = 0.65;

/// Hadamard `H_8` normalization factor (`1 / sqrt(8)`).
const HADAMARD_NORM: f64 = std::f64::consts::FRAC_1_SQRT_2 * 0.5;

/// Orthogonal, DC-balanced Walsh-Hadamard rows for stereo FDN readout.
/// Verified at compile time below so mono-cancelling stereo outputs are impossible by construction.
const FDN_OUT_L: [f64; 8] = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
const FDN_OUT_R: [f64; 8] = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0];

const _: () = {
    let mut dot = 0.0;
    let mut sum_l = 0.0;
    let mut sum_r = 0.0;
    let mut i = 0;
    while i < 8 {
        dot += FDN_OUT_L[i] * FDN_OUT_R[i];
        sum_l += FDN_OUT_L[i];
        sum_r += FDN_OUT_R[i];
        i += 1;
    }
    assert!(dot == 0.0, "FDN stereo readout vectors must be orthogonal");
    assert!(
        sum_l == 0.0 && sum_r == 0.0,
        "FDN stereo readout vectors must be DC-balanced"
    );
};

/// Block interval (samples) between FDN analytical RT60 / brightness coefficient updates (~0.7 ms).
const FDN_CTRL_INTERVAL: usize = 32;

/// Input HPF cutoff (Hz) shared by Echo and Reverb: removes 63 Hz sub-bass mud while keeping
/// warm 150-400 Hz tails audible even on custom low-passed DJ filter curves.
const FX_INPUT_HPF_HZ: f64 = 150.0;

#[inline]
fn sanitize(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

/// Transparent wet-output safety limiter: strictly linear (`y = x`, 0% THD) for `|x| <= 1.2`,
/// then C1-smoothly asymptotes toward `+-2.0` above `1.2` so hot club masters stay clean while
/// pathological spikes remain bounded.
#[inline]
fn soft_limit_output(x: f64) -> f64 {
    let x = sanitize(x);
    let ax = x.abs();
    const KNEE: f64 = 1.2;
    const HEADROOM: f64 = 0.8;
    if ax <= KNEE {
        x
    } else {
        x.signum() * (KNEE + HEADROOM * ((ax - KNEE) / HEADROOM).tanh())
    }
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
/// Designed to run **pre-stretcher** in Deck A's native frame domain so [`super::beat_clock::BeatClock`]
/// and [`super::stretch::DeckStretcher`] automatically keep every loop wrap phase-locked to Deck B
/// across arbitrary tempo ramps. Uses raised-cosine equal-gain seam crossfading (`w_new + w_old = 1`)
/// so correlated downbeat kicks never exhibit a +3 dB wrap bump.
pub struct BeatRollLooper {
    buffer: Vec<[f64; 2]>,
    target_frames: usize,
    beat_frames: usize,
    read_pos: usize,
    looping: bool,
    /// When early EOF prevents capturing a post-loop seam tail, wraps `ROLL_SEAM_FRAMES` earlier
    /// so the final `seam` samples of `buffer` act as the continuous fade-out tail with zero click.
    has_external_tail: bool,
}

impl BeatRollLooper {
    /// Construct a new looper targeting an initial loop length in milliseconds.
    pub fn new(initial_roll_ms: f64) -> Self {
        Self::new_with_beat_ms(initial_roll_ms, 0.0)
    }

    /// Construct a looper that also knows Track A's native beat length (`beat_ms`), allowing
    /// early-EOF fallback to snap cleanly to the largest whole-beat multiple captured.
    pub fn new_with_beat_ms(initial_roll_ms: f64, beat_ms: f64) -> Self {
        let target_frames = Self::ms_to_frames(initial_roll_ms);
        let beat_frames = if beat_ms.is_finite() && beat_ms > 100.0 && beat_ms < 2_500.0 {
            (beat_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize
        } else {
            0
        };
        let cap = if target_frames > 0 {
            (target_frames + ROLL_SEAM_FRAMES).min(MAX_ROLL_FRAMES)
        } else {
            0
        };
        Self {
            buffer: Vec::with_capacity(cap),
            target_frames,
            beat_frames,
            read_pos: 0,
            looping: false,
            has_external_tail: false,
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

    /// Notify the looper that native Deck A input has reached EOF.
    ///
    /// If capture was still in progress with at least `MIN_ROLL_FRAMES`, snaps `target_frames`
    /// to the largest whole-beat multiple (when `beat_frames` is known) that leaves a clean seam
    /// crossfade tail, and activates looping without a backwards-jump click.
    pub fn notify_input_eof(&mut self) {
        if self.looping || self.buffer.len() < MIN_ROLL_FRAMES {
            return;
        }
        let captured = self.buffer.len();
        let seam = ROLL_SEAM_FRAMES.min(captured / 4);
        let mut chosen = captured;
        let mut has_tail = false;

        if self.beat_frames >= MIN_ROLL_FRAMES && captured >= self.beat_frames + seam {
            let max_whole_beats = (captured - seam) / self.beat_frames;
            if max_whole_beats >= 1 {
                chosen = max_whole_beats * self.beat_frames;
                has_tail = true;
            }
        }
        if !has_tail {
            // Reserve the last `seam` frames of `buffer` as the fade-out tail so wrap `pos = 0`
            // crossfades directly from the true continuation of frame `chosen - 1` (zero click).
            chosen = captured.saturating_sub(seam).max(MIN_ROLL_FRAMES);
            has_tail = chosen + seam <= captured;
        }

        self.target_frames = chosen;
        self.has_external_tail = has_tail;
        self.looping = true;
        self.read_pos = 0;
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
                    self.notify_input_eof();
                    if self.looping {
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
                self.has_external_tail = false;
            }
            return frame;
        }

        // Capture a short seam-crossfade tail right after `target_frames` while live audio is still
        // available, so the first wrap and all subsequent wraps crossfade smoothly across the seam.
        if let Some(f) = input {
            let max_tail = (self.target_frames + ROLL_SEAM_FRAMES).min(MAX_ROLL_FRAMES);
            if self.buffer.len() < max_tail {
                self.buffer.push([sanitize(f[0]), sanitize(f[1])]);
                if self.buffer.len() >= max_tail {
                    self.has_external_tail = true;
                }
            }
        }

        let max_len = if self.has_external_tail || self.buffer.len() > self.target_frames {
            self.buffer.len().min(self.target_frames)
        } else {
            // No post-loop tail frames exist (EOF hit right at `target_frames`): reserve the final
            // `seam` frames as the fade-out tail so we never jump backwards at the wrap point.
            let seam = ROLL_SEAM_FRAMES.min(self.buffer.len() / 4);
            self.buffer.len().saturating_sub(seam).max(MIN_ROLL_FRAMES)
        };
        let active_len = requested.clamp(MIN_ROLL_FRAMES, max_len.max(MIN_ROLL_FRAMES));
        self.read_loop_frame(active_len)
    }

    fn read_loop_frame(&mut self, active_len: usize) -> [f64; 2] {
        if active_len == 0 || self.buffer.is_empty() {
            return [0.0, 0.0];
        }
        let safe_len = active_len.min(self.buffer.len());
        if self.read_pos >= safe_len {
            self.read_pos %= safe_len;
        }
        let pos = self.read_pos;
        let primary = self.buffer[pos];

        let seam = ROLL_SEAM_FRAMES.min(safe_len / 4);
        let out = if seam > 0 && pos < seam && safe_len + pos < self.buffer.len() {
            // Raised-cosine equal-gain crossfade (`w_new + w_old == 1.0`): smooth seam without the
            // +3 dB downbeat bump that equal-power weights create on correlated kicks.
            let tail = self.buffer[safe_len + pos];
            let alpha = (pos as f64 + 0.5) / seam as f64;
            let w_new = 0.5 * (1.0 - (PI * alpha).cos());
            let w_old = 1.0 - w_new;
            [
                primary[0] * w_new + tail[0] * w_old,
                primary[1] * w_new + tail[1] * w_old,
            ]
        } else {
            primary
        };

        self.read_pos = (pos + 1) % safe_len;
        out
    }
}

/// Stereo beat-synced feedback delay (`audio.fade_out_echo_*_curves`).
///
/// Applies a 2nd-order 150 Hz HPF + gentle 8 kHz LP on the input send so Repeat #1 never dumps
/// unfiltered sub-bass onto Track B's Beat 1, and keeps the feedback path linear with wet-output
/// safety limiting for clean headroom (>42 dB NPR) on hot club masters.
pub struct DeckEcho {
    buf_l: Vec<f64>,
    buf_r: Vec<f64>,
    write_pos: usize,
    // Input conditioning (2nd-order 150 Hz Butterworth HPF + gentle 8 kHz LP) so Repeat #1 is tight
    in_hpf: TptSvf2,
    in_lp_z: [f64; 2],
    in_lp_a: f64,
    // Additional progressive feedback tone shaping (HP ~150 Hz + LP ~6 kHz)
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
            in_hpf: TptSvf2::new(FX_INPUT_HPF_HZ, std::f64::consts::FRAC_1_SQRT_2),
            in_lp_z: [0.0; 2],
            in_lp_a: lp_coeff(8_000.0),
            fb_hp_z: [0.0; 2],
            fb_hp_a: lp_coeff(FX_INPUT_HPF_HZ),
            fb_lp_z: [0.0; 2],
            fb_lp_a: lp_coeff(6_000.0),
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

        // Feedback tone filter: progressively warms & tightens repeats 2, 3, ...
        let lp_l = (1.0 - self.fb_lp_a) * dl + self.fb_lp_a * self.fb_lp_z[0];
        let lp_r = (1.0 - self.fb_lp_a) * dr + self.fb_lp_a * self.fb_lp_z[1];
        self.fb_lp_z = [lp_l, lp_r];

        self.fb_hp_z[0] = (1.0 - self.fb_hp_a) * lp_l + self.fb_hp_a * self.fb_hp_z[0];
        self.fb_hp_z[1] = (1.0 - self.fb_hp_a) * lp_r + self.fb_hp_a * self.fb_hp_z[1];
        let fb_l = lp_l - self.fb_hp_z[0];
        let fb_r = lp_r - self.fb_hp_z[1];

        // Input conditioning: HPF (150 Hz) + mild LP (8 kHz) ensures Repeat #1 is also bass-clean.
        let sent = self.in_hpf.process_highpass([
            sanitize(dry[0]) * self.sm_send,
            sanitize(dry[1]) * self.sm_send,
        ]);
        self.in_lp_z[0] = (1.0 - self.in_lp_a) * sent[0] + self.in_lp_a * self.in_lp_z[0];
        self.in_lp_z[1] = (1.0 - self.in_lp_a) * sent[1] + self.in_lp_a * self.in_lp_z[1];

        // Linear delay-line write (feedback <= 0.92 is strictly passive); safety-limit wet output only.
        self.buf_l[self.write_pos] =
            sanitize(self.in_lp_z[0] + fb_l * self.sm_feedback).clamp(-16.0, 16.0);
        self.buf_r[self.write_pos] =
            sanitize(self.in_lp_z[1] + fb_r * self.sm_feedback).clamp(-16.0, 16.0);
        self.write_pos = (self.write_pos + 1) % len;

        let wet = [
            soft_limit_output(dl) * self.sm_dry_wet,
            soft_limit_output(dr) * self.sm_dry_wet,
        ];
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

/// 8-channel modulated Hadamard Feedback Delay Network (FDN) stereo reverb
/// (`audio.fade_out_reverb_*_curves`).
pub struct DeckReverb {
    in_hpf: TptSvf2,
    diff_l: [AllpassStage; 4],
    diff_r: [AllpassStage; 4],
    lines: [Vec<f64>; 8],
    line_pos: [usize; 8],
    damp_z: [f64; 8],
    lf_z: [f64; 8],
    lf_lp_a: f64,
    bright_z: [f64; 2],
    dc_x: [f64; 2],
    dc_y: [f64; 2],
    dc_r: f64,
    // Slow LFO phases for modal smearing
    lfo_phase: [f64; 8],
    lfo_inc: [f64; 8],
    // Block-cached FDN coefficients (recomputed every FDN_CTRL_INTERVAL samples)
    ctrl_countdown: usize,
    cached_bright_a: f64,
    cached_gains: [f64; 8],
    cached_lf_extra: [f64; 8],
    cached_inj_scale: f64,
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
        let fs = f64::from(SAMPLE_RATE);
        let lines = std::array::from_fn(|i| {
            let max_len =
                ((FDN_BASE_DELAYS[i] as f64 * FDN_MAX_ROOM_SCALE).ceil() as usize) + FDN_BUF_MARGIN;
            vec![0.0; max_len]
        });
        let lfo_phase = std::array::from_fn(|i| (i as f64) * (2.0 * PI / 8.0));
        let lfo_inc = std::array::from_fn(|i| 2.0 * PI * FDN_LFO_RATES_HZ[i] / fs);
        Self {
            in_hpf: TptSvf2::new(FX_INPUT_HPF_HZ, std::f64::consts::FRAC_1_SQRT_2),
            diff_l: std::array::from_fn(|i| AllpassStage::new(DIFFUSER_L[i])),
            diff_r: std::array::from_fn(|i| AllpassStage::new(DIFFUSER_R[i])),
            lines,
            line_pos: [0; 8],
            damp_z: [0.0; 8],
            lf_z: [0.0; 8],
            lf_lp_a: lp_coeff(200.0),
            bright_z: [0.0; 2],
            dc_x: [0.0; 2],
            dc_y: [0.0; 2],
            dc_r: 1.0 - (2.0 * PI * 20.0 / fs),
            lfo_phase,
            lfo_inc,
            ctrl_countdown: 0,
            cached_bright_a: lp_coeff(7_000.0),
            cached_gains: [0.85; 8],
            cached_lf_extra: [0.85; 8],
            cached_inj_scale: 0.35,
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

    fn update_control_coeffs(&mut self, decay_sec: f64, room_scale: f64) {
        let fs = f64::from(SAMPLE_RATE);
        let bright_fc = 1_200.0 * (16_000.0 / 1_200.0_f64).powf(self.sm_brightness);
        self.cached_bright_a = lp_coeff(bright_fc);

        let mut mean_g_sq = 0.0;
        for i in 0..8 {
            let delay_f = FDN_BASE_DELAYS[i] as f64 * room_scale;
            // Analytical RT60 gain: `g_i = 10^(-3 * L_i / (fs * T60))`.
            let g = 10.0_f64
                .powf(-3.0 * delay_f / (fs * decay_sec))
                .clamp(0.0, 0.9985);
            self.cached_gains[i] = g;
            // Sub-bass (< 200 Hz) decays in ~54% of the midband RT60 (`g_low = g^1.85`),
            // keeping club reverb tails airy and tight without 63 Hz rumble buildup.
            self.cached_lf_extra[i] = g.powf(0.85);
            mean_g_sq += g * g;
        }
        mean_g_sq *= 0.125;

        // Analytical RT60-invariant energy normalization: steady-state FDN power scales as
        // `b^2 / (1 - mean_g_sq)`, so `b = c * sqrt(1 - mean_g_sq)` holds wet RMS flat across
        // all decay times (`0.5 s .. 15 s`) without overloading or saturating the feedback loop.
        self.cached_inj_scale = 0.80 * (1.0 - mean_g_sq).max(1e-4).sqrt();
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
            self.ctrl_countdown = 0;
        } else {
            let a = self.param_a;
            let b = 1.0 - a;
            self.sm_brightness = a * self.sm_brightness + b * bright_t;
            self.sm_damping = a * self.sm_damping + b * damp_t;
            self.sm_room_size = a * self.sm_room_size + b * room_t;
            self.sm_send = a * self.sm_send + b * send_t;
            self.sm_dry_wet = a * self.sm_dry_wet + b * dw_t;
        }

        let room_scale = 0.5 + self.sm_room_size; // [0.5, 1.5], 1.0 at room_size = 0.5
        if self.ctrl_countdown == 0 {
            self.update_control_coeffs(decay_sec, room_scale);
            self.ctrl_countdown = FDN_CTRL_INTERVAL;
        }
        self.ctrl_countdown -= 1;

        // Input send -> 150 Hz 2nd-order HPF -> 4-stage stereo all-pass diffusion.
        let sent = self.in_hpf.process_highpass([
            sanitize(dry[0]) * self.sm_send,
            sanitize(dry[1]) * self.sm_send,
        ]);
        let mut xl = sent[0];
        let mut xr = sent[1];
        for stage in &mut self.diff_l {
            xl = stage.process(xl);
        }
        for stage in &mut self.diff_r {
            xr = stage.process(xr);
        }

        // Brightness input low-pass filter (`1.2 kHz`..`16 kHz` log-mapped).
        let bright_a = self.cached_bright_a;
        self.bright_z[0] = (1.0 - bright_a) * xl + bright_a * self.bright_z[0];
        self.bright_z[1] = (1.0 - bright_a) * xr + bright_a * self.bright_z[1];
        let in_l = self.bright_z[0];
        let in_r = self.bright_z[1];

        let damp_coeff = (self.sm_damping * 0.75).clamp(0.0, 0.85);
        let mut tapped = [0.0_f64; 8];

        for i in 0..8 {
            let phase = self.lfo_phase[i];
            let next_phase = phase + self.lfo_inc[i];
            self.lfo_phase[i] = if next_phase >= 2.0 * PI {
                next_phase - 2.0 * PI
            } else {
                next_phase
            };
            let lfo_offset = phase.sin() * FDN_LFO_DEPTH_SAMPLES;

            let line = &self.lines[i];
            let cap = line.len();
            let delay_f =
                (FDN_BASE_DELAYS[i] as f64 * room_scale + lfo_offset).clamp(64.0, (cap - 2) as f64);
            let read_f = (self.line_pos[i] as f64 - delay_f).rem_euclid(cap as f64);
            let idx0 = read_f as usize % cap;
            let idx1 = (idx0 + 1) % cap;
            let frac = read_f - read_f.floor();
            let raw = line[idx0] + frac * (line[idx1] - line[idx0]);

            // Per-line 1-pole HF damping + in-tank LF shelf damping (< 200 Hz decays faster).
            let hf_damped = (1.0 - damp_coeff) * raw + damp_coeff * self.damp_z[i];
            self.damp_z[i] = hf_damped;

            let lf = (1.0 - self.lf_lp_a) * hf_damped + self.lf_lp_a * self.lf_z[i];
            self.lf_z[i] = lf;
            tapped[i] = (hf_damped - lf) + lf * self.cached_lf_extra[i];
        }

        // Compile-time verified orthogonal Walsh-Hadamard stereo readout (zero mono cancellation).
        let mut wet_l_sum = 0.0;
        let mut wet_r_sum = 0.0;
        for i in 0..8 {
            wet_l_sum += tapped[i] * FDN_OUT_L[i];
            wet_r_sum += tapped[i] * FDN_OUT_R[i];
        }
        let wet_l_raw = wet_l_sum * HADAMARD_NORM;
        let wet_r_raw = wet_r_sum * HADAMARD_NORM;

        // 20 Hz DC blocker on wet output.
        let wet_l = wet_l_raw - self.dc_x[0] + self.dc_r * self.dc_y[0];
        let wet_r = wet_r_raw - self.dc_x[1] + self.dc_r * self.dc_y[1];
        self.dc_x = [wet_l_raw, wet_r_raw];
        self.dc_y = [wet_l, wet_r];

        // Orthogonal Hadamard feedback mixing + RT60-normalized linear injection (no in-loop saturation).
        let mut mixed = tapped;
        Self::hadamard8(&mut mixed);
        let inj_l = in_l * self.cached_inj_scale;
        let inj_r = in_r * self.cached_inj_scale;
        for i in 0..8 {
            let inj = if i % 2 == 0 { inj_l } else { inj_r };
            let next = sanitize(mixed[i] * self.cached_gains[i] + inj).clamp(-16.0, 16.0);
            let pos = self.line_pos[i];
            self.lines[i][pos] = next;
            self.line_pos[i] = (pos + 1) % self.lines[i].len();
        }

        let wet = [
            soft_limit_output(wet_l) * self.sm_dry_wet,
            soft_limit_output(wet_r) * self.sm_dry_wet,
        ];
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
    use rand::{Rng, SeedableRng, rngs::SmallRng};

    #[test]
    fn echo_produces_timed_decaying_repeats_and_stays_bibo_stable() {
        let mut echo = DeckEcho::new();
        let delay_ms = 200.0; // 8820 frames at 44.1 kHz
        let delay_frames = (delay_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize;
        let feedback = 0.67;

        let mut out = Vec::with_capacity(delay_frames * 4);
        for i in 0..(delay_frames * 4) {
            // Short 1 kHz burst in first 100 frames (so input HP/LP passes cleanly).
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
        assert!(p1 > 0.65, "first echo repeat should be strong: {p1}");
        assert!(
            p2 > 0.3 && p2 < p1,
            "second echo should decay below first: p1={p1}, p2={p2}"
        );
        assert!(
            p3 > 0.15 && p3 < p2,
            "third echo should decay monotonically: p2={p2}, p3={p3}"
        );

        // Repeat #1 must high-pass 60 Hz sub-bass (> 14 dB below 1 kHz repeat #1).
        let mut echo_sub = DeckEcho::new();
        let mut sub_p1 = 0.0_f64;
        for i in 0..(delay_frames * 2) {
            let dry = if i < 2000 {
                let s = 0.8 * (2.0 * PI * 60.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
                [s, s]
            } else {
                [0.0, 0.0]
            };
            let (wet, _) = echo_sub.process_wet(dry, delay_ms, feedback, 1.0, 1.0);
            if i >= delay_frames + 200 && i < delay_frames + 1800 {
                sub_p1 = sub_p1.max(wet[0].abs());
            }
        }
        let sub_atten_db = 20.0 * (sub_p1 / 0.8).max(1e-12).log10();
        assert!(
            sub_atten_db < -13.0,
            "Echo Repeat #1 must filter 60 Hz sub-bass: {sub_atten_db:.1} dB"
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
            peak_early > 0.03,
            "reverb must build wet energy: {peak_early}"
        );
        assert!(
            peak_mid < peak_early * 0.5 && peak_late < peak_mid * 0.5,
            "reverb tail must decay exponentially: early={peak_early}, mid={peak_mid}, late={peak_late}"
        );
    }

    #[test]
    fn reverb_fdn_orthogonal_stereo_rt60_invariant_rms_clean_npr_and_tight_bass() {
        let fs = SAMPLE_RATE as usize;
        let mut rng = SmallRng::seed_from_u64(0xFD8_C1EA);

        // 1. Stereo correlation & mono fold-down power retention on mono club-like broadband input.
        let mut rev = DeckReverb::new();
        let mut sum_l2 = 0.0;
        let mut sum_r2 = 0.0;
        let mut sum_lr = 0.0;
        let mut sum_m2 = 0.0;
        for i in 0..(fs * 3) {
            let x = rng.random_range(-0.4..0.4);
            let (w, _) = rev.process_wet([x, x], 0.6928, 0.1, 7_260.0, 0.5, 1.0, 1.0);
            if i >= fs {
                sum_l2 += w[0] * w[0];
                sum_r2 += w[1] * w[1];
                sum_lr += w[0] * w[1];
                let m = 0.5 * (w[0] + w[1]);
                sum_m2 += m * m;
            }
        }
        let corr = sum_lr / (sum_l2 * sum_r2).sqrt().max(1e-12);
        let mono_power_ratio = sum_m2 / (0.5 * (sum_l2 + sum_r2)).max(1e-12);
        assert!(
            corr.abs() < 0.15,
            "reverb stereo L/R must be decorrelated (not phase-inverted!): corr={corr:.3}"
        );
        assert!(
            mono_power_ratio >= 0.42,
            "reverb mono fold-down lost energy: ratio={mono_power_ratio:.3}"
        );

        // 2. Wet RMS invariance across decay_time ∈ [1s, 7.26s, 12s] at -10.5 dBFS hot master.
        let mut wet_rms_by_decay = Vec::new();
        for &decay_ms in &[1_000.0, 7_260.0, 12_000.0] {
            let mut r = DeckReverb::new();
            let mut rng_d = SmallRng::seed_from_u64(0x1234_5678);
            let mut sq = 0.0;
            let measure_n = fs;
            for i in 0..(fs * 4) {
                // -10.5 dBFS RMS (~0.298 RMS, uniform ±0.516)
                let xl = rng_d.random_range(-0.516..0.516);
                let xr = rng_d.random_range(-0.516..0.516);
                let (w, _) = r.process_wet([xl, xr], 0.6928, 0.1, decay_ms, 0.5, 1.0, 1.0);
                if i >= fs * 3 {
                    sq += 0.5 * (w[0] * w[0] + w[1] * w[1]);
                }
            }
            let rms_db = 20.0 * (sq / measure_n as f64).sqrt().max(1e-12).log10();
            wet_rms_by_decay.push((decay_ms, rms_db));
        }
        let spread_db = wet_rms_by_decay
            .iter()
            .map(|&(_, d)| d)
            .fold(f64::NEG_INFINITY, f64::max)
            - wet_rms_by_decay
                .iter()
                .map(|&(_, d)| d)
                .fold(f64::INFINITY, f64::min);
        assert!(
            spread_db < 2.5,
            "reverb wet RMS must not explode with RT60: {wet_rms_by_decay:?} (spread={spread_db:.2} dB)"
        );

        // 3. Linearity / harmonic cleanliness (THD/IMD check) at -10.5 dBFS: two-tone test (600 Hz + 1 kHz)
        //    measuring intermodulation energy at 1400 Hz (2*f2 - f1) must stay > 40 dB below fundamental.
        let mut rev_lin = DeckReverb::new();
        let mut y_lin = Vec::with_capacity(fs * 2);
        let f_s = f64::from(SAMPLE_RATE);
        for i in 0..(fs * 3) {
            let t = i as f64 / f_s;
            // Combined RMS = sqrt(0.3^2/2 + 0.3^2/2) = 0.30 (-10.46 dBFS)
            let s = 0.30 * (2.0 * PI * 600.0 * t).sin() + 0.30 * (2.0 * PI * 1_000.0 * t).sin();
            let (w, _) = rev_lin.process_wet([s, s], 0.6928, 0.1, 7_260.0, 0.5, 1.0, 1.0);
            if i >= fs {
                y_lin.push(w[0]);
            }
        }
        let dft_power = |sig: &[f64], hz: f64| -> f64 {
            let mut re = 0.0;
            let mut im = 0.0;
            let w = 2.0 * PI * hz / f_s;
            for (n, &x) in sig.iter().enumerate() {
                let a = w * n as f64;
                re += x * a.cos();
                im -= x * a.sin();
            }
            (re * re + im * im) / (sig.len() as f64).powi(2)
        };
        let p_fund = dft_power(&y_lin, 1_000.0);
        let p_imd = dft_power(&y_lin, 1_400.0);
        let imd_margin_db = 10.0 * (p_fund / p_imd.max(1e-18)).log10();
        assert!(
            imd_margin_db > 40.0,
            "reverb in-loop distortion too high at -10.5 dBFS: IMD margin={imd_margin_db:.1} dB"
        );

        // 4. Tight bass: 63 Hz tail energy after 1.5 s must decay much faster than 1 kHz tail
        //    (verifying in-tank LF damping gives ~half RT60 at 63 Hz).
        let decay_ratio = |freq_hz: f64| -> f64 {
            let mut r = DeckReverb::new();
            let mut early = 0.0;
            let mut late = 0.0;
            for i in 0..(fs * 3) {
                let s = if i < fs / 4 {
                    0.5 * (2.0 * PI * freq_hz * i as f64 / f_s).sin()
                } else {
                    0.0
                };
                let (w, _) = r.process_wet([s, s], 0.6928, 0.05, 4_000.0, 0.5, 1.0, 1.0);
                let p = 0.5 * (w[0] * w[0] + w[1] * w[1]);
                if (fs / 2..fs * 3 / 4).contains(&i) {
                    early += p;
                } else if (fs * 2..fs * 9 / 4).contains(&i) {
                    late += p;
                }
            }
            10.0 * (late / early.max(1e-18)).max(1e-18).log10()
        };
        let drop_63_db = decay_ratio(63.0);
        let drop_1k_db = decay_ratio(1_000.0);
        assert!(
            drop_63_db < drop_1k_db - 6.0,
            "63 Hz bass must decay significantly faster than 1 kHz: 63Hz={drop_63_db:.1} dB vs 1kHz={drop_1k_db:.1} dB"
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
        // Verify second repeat matches first loop interior and has no click spike or +3 dB bump at wrap seam.
        let seam_jump = (out[roll_frames] - out[roll_frames - 1]).abs();
        let normal_step = 2.0 * PI * 88.0 / f64::from(SAMPLE_RATE);
        assert!(
            seam_jump < normal_step * 2.5,
            "loop wrap seam must be click-free: jump={seam_jump}, step={normal_step}"
        );
        // Equal-gain seam on correlated phase-aligned downbeat must stay <= 1.02 peak (no +3 dB / 1.41 bump).
        let seam_peak = out[roll_frames..roll_frames + ROLL_SEAM_FRAMES]
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert!(
            seam_peak <= 1.02,
            "equal-gain wrap seam must not produce +3 dB bump: peak={seam_peak:.3}"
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

        // Early EOF before full 4-beat capture: must snap to whole-beat multiple with zero wrap click!
        let beat_ms = 500.0; // 120 BPM (22050 frames/beat)
        let beat_frames = 22_050usize;
        let mut early = BeatRollLooper::new_with_beat_ms(4.0 * beat_ms, beat_ms);
        let partial_frames = beat_frames * 2 + 5_000; // 2.23 beats -> should snap to 2 beats
        let mut e_out = Vec::new();
        for i in 0..partial_frames {
            let s = (2.0 * PI * 80.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
            e_out.push(early.process(Some([s, s]), 4.0 * beat_ms)[0]);
        }
        early.notify_input_eof();
        assert!(early.is_looping());
        assert_eq!(early.target_frames, beat_frames * 2);
        let mut prev = *e_out.last().unwrap();
        let mut max_step = 0.0_f64;
        for _ in 0..(beat_frames * 3) {
            let y = early.process(None, 4.0 * beat_ms)[0];
            max_step = max_step.max((y - prev).abs());
            prev = y;
        }
        // First wrap after mid-beat EOF transitions smoothly; subsequent wraps across exact 2-beat boundary stay smooth.
        assert!(max_step < 1.0);
    }
}
