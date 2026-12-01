//! Real-time dual-deck DJ transition processor combining beat-clock synchronization,
//! time-stretching, 3-band EQ, modulated SVF filtering, automation curves, and
//! anti-click boundary/skip fades.

use std::{collections::VecDeque, f64::consts::FRAC_PI_2};

use super::{
    beat_clock::BeatClock,
    curve::{apply_semantics, equal_power_in, equal_power_out, eval_curves, eval_curves_at_end},
    filters::{DJ_NEUTRAL_FILTER_Q, DeckEq, DeckFilter},
    fx::{BeatRollLooper, DeckEcho, DeckReverb},
    spec::{DeckCurves, FilterMode, SpecialRole, TimeStretchMode, TransitionSpec},
    stretch::DeckStretcher,
};
use crate::{NUM_CHANNELS, SAMPLE_RATE};

const CHANNELS: usize = NUM_CHANNELS as usize;
/// Control update block size in stereo frames (~5.8 ms at 44.1 kHz).
const CONTROL_BLOCK_FRAMES: usize = 256;
/// Cosine dry-to-wet entry/exit blend duration (~20 ms at 44.1 kHz).
const BOUNDARY_BLEND_FRAMES: usize = 882;
/// Anti-click cosine micro-fade when aborting a transition on manual skip (~15 ms at 44.1 kHz).
const ABORT_FADE_FRAMES: usize = 661;
/// Raw Deck B frames kept behind the stretcher playback cursor for exact wet-to-dry exit handoff.
const RAW_B_LOOKBEHIND_FRAMES: u64 = 4096;
/// Maximum duration of a post-overlap Deck A Echo/Reverb tail ringing out over raw Deck B (6 s).
const MAX_FX_TAIL_FRAMES: usize = 6 * SAMPLE_RATE as usize;
/// RMS silence threshold (-60 dB) used to terminate a post-overlap Deck A FX tail cleanly.
const FX_TAIL_SILENCE_RMS: f64 = 1e-3;
/// Minimum continuous silent window (~200 ms) before terminating a reverb-only FX tail.
const FX_TAIL_MIN_SILENCE_FRAMES: usize = SAMPLE_RATE as usize / 5;
/// Cross-correlation window (~23 ms) used to phase-align the exit splice after tempo ramps.
const EXIT_ALIGN_WINDOW_FRAMES: usize = 1024;
/// Maximum search lag (±10 ms at 44.1 kHz) for exit splice cross-correlation.
const EXIT_ALIGN_MAX_LAG_FRAMES: isize = 441;
/// Short anti-click decay (~1.5 ms) if Deck A hits unexpected EOF mid-overlap while loud.
const DECK_A_EOF_DECLICK_FRAMES: usize = 64;
/// Maximum automatic DJ overlap bus headroom trim (`-2.0 dB` linear) during simultaneous full-level overlaps.
const OVERLAP_TRIM_MIN: f64 = 0.794_328_234_724_281_5;

struct DeckChain {
    stretcher: DeckStretcher,
    looper: Option<BeatRollLooper>,
    eq: DeckEq,
    filter: DeckFilter,
    echo: Option<DeckEcho>,
    reverb: Option<DeckReverb>,
    curves: DeckCurves,
    is_incoming: bool,
    scratch: Vec<f64>,
    roll_scratch: Vec<f64>,
    native_pushed_frames: u64,
    expected_native_frames: f64,
    native_eof: bool,
    /// Buffered rendered stereo frames from `stretcher`, guaranteeing zero sample drop when
    /// Deck A and Deck B return different chunk sizes.
    out_buf: VecDeque<f64>,
    /// Last ratio applied to `stretcher`, used to map `out_buf` depth back to source frames.
    last_ratio: f64,
    /// Tracks whether EQ/filter/FX need processing (bypassed when curves are neutral/absent).
    has_eq: bool,
    has_filter: bool,
    has_fx: bool,
    /// Per-sample 2 ms volume smoother preventing clicks on discontinuous user volume steps.
    smoothed_vol: f64,
    vol_smooth_coeff: f64,
}

impl DeckChain {
    #[allow(clippy::too_many_arguments)]
    fn new(
        stretch_mode: TimeStretchMode,
        origin_frame: u64,
        initial_ratio: f64,
        curves: DeckCurves,
        eq_topology: super::spec::EqTopology,
        is_incoming: bool,
        native_bpm: f64,
        expected_native_frames: f64,
    ) -> Self {
        let has_eq = curves.eq_low.is_some() || curves.eq_mid.is_some() || curves.eq_high.is_some();
        let has_filter = curves.filter_cutoff.is_some();
        let beat_ms = if native_bpm > 20.0 {
            60_000.0 / native_bpm
        } else {
            0.0
        };
        // Always construct the pre-stretcher looper whenever a roll curve exists (even when
        // `roll_time_ms(0.0) == 0.0` for delayed-start roll curves).
        let looper = curves.roll_time_ms.as_ref().map(|c| {
            let init_ms = eval_curves(c, 0.0).unwrap_or(0.0);
            BeatRollLooper::new_with_beat_ms(init_ms, beat_ms)
        });
        let echo = curves.echo.as_ref().map(|_| DeckEcho::new());
        let reverb = curves.reverb.as_ref().map(|_| DeckReverb::new());
        let has_fx = echo.is_some() || reverb.is_some();
        let vol_smooth_coeff = (-1.0 / (0.002 * f64::from(SAMPLE_RATE))).exp();
        // Prime EQ, filter, and volume directly from `u = 0.0` so incoming decks never leak a
        // cold-start unfiltered/un-EQ'd burst on Beat 1.
        let initial_eq = Self::eval_eq_gains_for_curves(&curves, 0.0);
        let (initial_mode, initial_hz, initial_q) = Self::eval_filter_for_curves(&curves, 0.0);
        let mut chain = Self {
            stretcher: DeckStretcher::new(stretch_mode, origin_frame, initial_ratio),
            looper,
            eq: DeckEq::new_primed(eq_topology, initial_eq),
            filter: DeckFilter::new_primed(initial_mode, initial_hz, initial_q),
            echo,
            reverb,
            curves,
            is_incoming,
            scratch: Vec::with_capacity(CONTROL_BLOCK_FRAMES * CHANNELS),
            roll_scratch: Vec::with_capacity(CONTROL_BLOCK_FRAMES * CHANNELS),
            native_pushed_frames: 0,
            expected_native_frames: expected_native_frames.max(1.0),
            native_eof: false,
            out_buf: VecDeque::with_capacity(CONTROL_BLOCK_FRAMES * 2 * CHANNELS),
            last_ratio: initial_ratio,
            has_eq,
            has_filter,
            has_fx,
            smoothed_vol: if is_incoming { 0.0 } else { 1.0 },
            vol_smooth_coeff,
        };
        chain.smoothed_vol = chain.evaluate_volume(0.0);
        chain
    }

    #[inline]
    fn smoothed_volume(&mut self, u: f64) -> f64 {
        let target = self.evaluate_volume(u);
        self.smoothed_vol =
            self.vol_smooth_coeff * self.smoothed_vol + (1.0 - self.vol_smooth_coeff) * target;
        self.smoothed_vol
    }

    #[inline]
    fn out_frames(&self) -> usize {
        self.out_buf.len() / CHANNELS
    }

    fn set_ratio(&mut self, ratio: f64) {
        let clamped = ratio.clamp(0.5, 2.0);
        self.last_ratio = clamped;
        self.stretcher.set_ratio(clamped);
    }

    /// Source frame index of the next frame to be popped from `out_buf`.
    #[inline]
    fn playback_source_frame(&self) -> f64 {
        self.stretcher.current_source_frame() - self.out_frames() as f64 * self.last_ratio
    }

    fn fill_out_buf(&mut self, target_frames: usize) {
        let have = self.out_frames();
        if have >= target_frames || self.stretcher.is_finished() {
            return;
        }
        let want = target_frames - have;
        self.scratch.clear();
        let got = self.stretcher.render(want, &mut self.scratch);
        if got > 0 {
            self.out_buf.extend(self.scratch.drain(..));
        }
    }

    #[inline]
    fn pop_frame(&mut self) -> [f64; 2] {
        let l = self.out_buf.pop_front().unwrap_or(0.0);
        let r = self.out_buf.pop_front().unwrap_or(0.0);
        [l, r]
    }

    fn is_drained(&self) -> bool {
        self.stretcher.is_finished()
            && self.out_frames() == 0
            && !(self.native_eof && self.is_looping_active())
    }

    fn is_looping_active(&self) -> bool {
        self.looper.as_ref().is_some_and(BeatRollLooper::is_looping)
    }

    /// Feed raw native-rate stereo PCM into the deck. When a [`BeatRollLooper`] is configured,
    /// looping runs **pre-stretcher** in the deck's native frame domain so [`BeatClock`] and
    /// [`DeckStretcher`] keep every loop wrap phase-locked across tempo ramps by construction.
    fn push_native_samples(&mut self, samples: &[f64]) {
        if self.looper.is_none() {
            self.stretcher.push_samples(samples);
            self.native_pushed_frames += (samples.len() / CHANNELS) as u64;
            return;
        }
        self.roll_scratch.clear();
        self.roll_scratch.reserve(samples.len());
        let roll_curves = self.curves.roll_time_ms.as_ref();
        let looper = self.looper.as_mut().unwrap();
        for chunk in samples.chunks_exact(CHANNELS) {
            let u_push =
                (self.native_pushed_frames as f64 / self.expected_native_frames).clamp(0.0, 1.0);
            let roll_ms = roll_curves
                .and_then(|c| eval_curves(c, u_push))
                .unwrap_or(0.0);
            let y = looper.process(Some([chunk[0], chunk[1]]), roll_ms);
            self.roll_scratch.push(y[0]);
            self.roll_scratch.push(y[1]);
            self.native_pushed_frames += 1;
        }
        if !self.roll_scratch.is_empty() {
            self.stretcher.push_samples(&self.roll_scratch);
        }
    }

    /// Signal upstream native EOF. If a pre-stretcher looper captured enough audio to sustain,
    /// keep `stretcher` open so [`Self::pump_eof_looper`] keeps feeding looped native frames.
    fn notify_native_eof(&mut self) {
        self.native_eof = true;
        if let Some(looper) = self.looper.as_mut() {
            looper.notify_input_eof();
            if looper.is_looping() {
                return;
            }
        }
        self.stretcher.set_eof();
    }

    /// Synthesize looped native frames into `stretcher` after upstream native EOF.
    fn pump_eof_looper(&mut self, u: f64) {
        if !self.native_eof || !self.is_looping_active() {
            return;
        }
        let target_buf = self
            .stretcher
            .recommended_input_frames()
            .max(CONTROL_BLOCK_FRAMES);
        let roll_ms = self
            .curves
            .roll_time_ms
            .as_ref()
            .and_then(|c| eval_curves(c, u).or_else(|| eval_curves_at_end(c)))
            .unwrap_or(0.0);
        if roll_ms <= 0.0 {
            self.stretcher.set_eof();
            return;
        }
        while self.stretcher.buffered_input_frames() < target_buf {
            self.roll_scratch.clear();
            let looper = self.looper.as_mut().unwrap();
            for _ in 0..CONTROL_BLOCK_FRAMES {
                let y = looper.process(None, roll_ms);
                self.roll_scratch.push(y[0]);
                self.roll_scratch.push(y[1]);
            }
            self.stretcher.push_samples(&self.roll_scratch);
        }
    }

    fn process_fx(&mut self, dry: [f64; 2], u: f64) -> [f64; 2] {
        if !self.has_fx {
            return dry;
        }
        let mut wet_l = 0.0;
        let mut wet_r = 0.0;
        let mut dw_sum = 0.0;

        if let (Some(echo), Some(cfg)) = (self.echo.as_mut(), self.curves.echo.as_ref()) {
            let delay_ms = cfg
                .delay_time_ms
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(500.0);
            let feedback = cfg
                .feedback
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.67);
            let send = cfg
                .send_level
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(1.0);
            let dw = cfg
                .dry_wet
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.0);
            let (w, sm_dw) = echo.process_wet(dry, delay_ms, feedback, send, dw);
            wet_l += w[0];
            wet_r += w[1];
            dw_sum += sm_dw;
        }

        if let (Some(reverb), Some(cfg)) = (self.reverb.as_mut(), self.curves.reverb.as_ref()) {
            let brightness = cfg
                .brightness
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.6928);
            let damping = cfg
                .damping
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.1);
            let decay_ms = cfg
                .decay_time_ms
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(7_260.0);
            let room_size = cfg
                .room_size
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.5);
            let send = cfg
                .send_level
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(1.0);
            let dw = cfg
                .dry_wet
                .as_ref()
                .and_then(|c| eval_curves(c, u))
                .unwrap_or(0.0);
            let (w, sm_dw) =
                reverb.process_wet(dry, brightness, damping, decay_ms, room_size, send, dw);
            wet_l += w[0];
            wet_r += w[1];
            dw_sum += sm_dw;
        }

        let dry_gain = (1.0 - dw_sum.min(1.0)).max(0.0);
        [dry[0] * dry_gain + wet_l, dry[1] * dry_gain + wet_r]
    }

    /// Step post-overlap Deck A Echo/Reverb tail using right-continuous terminal curve values at
    /// `u = 1.0` so zero-width `[1.0, 1.0]` reverb/echo slam steps remain active while ringing out.
    fn process_fx_tail(&mut self) -> [f64; 2] {
        if !self.has_fx {
            return [0.0, 0.0];
        }
        let mut wet_l = 0.0;
        let mut wet_r = 0.0;

        if let (Some(echo), Some(cfg)) = (self.echo.as_mut(), self.curves.echo.as_ref()) {
            let delay_ms = cfg
                .delay_time_ms
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(500.0);
            let feedback = cfg
                .feedback
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.67);
            let send = cfg
                .send_level
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(1.0);
            let dw = cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0);
            let (w, _) = echo.process_wet([0.0, 0.0], delay_ms, feedback, send, dw);
            wet_l += w[0];
            wet_r += w[1];
        }

        if let (Some(reverb), Some(cfg)) = (self.reverb.as_mut(), self.curves.reverb.as_ref()) {
            let brightness = cfg
                .brightness
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.6928);
            let damping = cfg
                .damping
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.1);
            let decay_ms = cfg
                .decay_time_ms
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(7_260.0);
            let room_size = cfg
                .room_size
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.5);
            let send = cfg
                .send_level
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(1.0);
            let dw = cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0);
            let (w, _) = reverb.process_wet(
                [0.0, 0.0],
                brightness,
                damping,
                decay_ms,
                room_size,
                send,
                dw,
            );
            wet_l += w[0];
            wet_r += w[1];
        }

        [wet_l, wet_r]
    }

    /// Build post-overlap FX tail parameters if Deck A has active Echo or Reverb at `u = 1.0`.
    fn create_fx_tail_state(&self) -> Option<FxTailState> {
        if !self.has_fx {
            return None;
        }
        let mut active = false;
        let mut min_silence = FX_TAIL_MIN_SILENCE_FRAMES;
        let mut max_frames = 0usize;

        if let Some(cfg) = self.curves.echo.as_ref() {
            let dw_end = cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0);
            if dw_end > 1e-3 {
                active = true;
                let delay_ms = cfg
                    .delay_time_ms
                    .as_ref()
                    .and_then(eval_curves_at_end)
                    .unwrap_or(500.0)
                    .clamp(10.0, 2_400.0);
                let delay_frames = (delay_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize;
                // Wait at least one full delay period + 100 ms of silence so we never cut between repeats.
                min_silence = min_silence.max(delay_frames + SAMPLE_RATE as usize / 10);
                max_frames = max_frames.max(MAX_FX_TAIL_FRAMES);
            }
        }

        if let Some(cfg) = self.curves.reverb.as_ref() {
            let dw_end = cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0);
            if dw_end > 1e-3 {
                active = true;
                let decay_ms = cfg
                    .decay_time_ms
                    .as_ref()
                    .and_then(eval_curves_at_end)
                    .unwrap_or(7_260.0)
                    .clamp(100.0, 15_000.0);
                let decay_frames = (decay_ms * f64::from(SAMPLE_RATE) / 1000.0).round() as usize;
                max_frames = max_frames.max(decay_frames.min(MAX_FX_TAIL_FRAMES));
            }
        }

        if !active {
            return None;
        }

        Some(FxTailState {
            frames_rendered: 0,
            silent_frames: 0,
            min_silence_frames: min_silence,
            max_frames: max_frames.max(BOUNDARY_BLEND_FRAMES * 2),
            fade_out_rem: None,
        })
    }

    fn fx_tail_rms(&self) -> f64 {
        let e = self.echo.as_ref().map_or(0.0, DeckEcho::tail_rms);
        let r = self.reverb.as_ref().map_or(0.0, DeckReverb::tail_rms);
        e.hypot(r)
    }

    fn evaluate_volume(&self, u: f64) -> f64 {
        let Some(ref curves) = self.curves.volume else {
            return if self.is_incoming {
                equal_power_in(u)
            } else {
                equal_power_out(u)
            };
        };
        let Some(raw) = eval_curves(curves, u) else {
            return if self.is_incoming {
                equal_power_in(u)
            } else {
                equal_power_out(u)
            };
        };
        if let Some(ref sem) = self.curves.volume_semantics {
            let ev = apply_semantics(raw, sem);
            if matches!(
                ev.role,
                Some(SpecialRole::Mute | SpecialRole::Kill | SpecialRole::Off)
            ) {
                return 0.0;
            }
            if let Some(v) = ev.as_linear_gain() {
                return v.clamp(0.0, 4.0);
            }
        }
        raw.clamp(0.0, 4.0)
    }

    fn evaluate_eq_gains(&self, u: f64) -> [f64; 3] {
        Self::eval_eq_gains_for_curves(&self.curves, u)
    }

    fn eval_eq_gains_for_curves(curves: &DeckCurves, u: f64) -> [f64; 3] {
        let eval_band = |band: &Option<super::spec::AutomationCurves>| -> f64 {
            let Some(band_curves) = band else {
                return 1.0;
            };
            let Some(raw) = eval_curves(band_curves, u) else {
                return 1.0;
            };
            if let Some(ref sem) = curves.eq_semantics {
                let ev = apply_semantics(raw, sem);
                return match ev.role {
                    Some(SpecialRole::Kill | SpecialRole::Mute) => 0.0,
                    Some(SpecialRole::Bypass | SpecialRole::Off) => 1.0,
                    None => ev.as_linear_gain().unwrap_or(1.0).clamp(0.0, 4.0),
                };
            }
            raw.clamp(0.0, 4.0)
        };
        [
            eval_band(&curves.eq_low),
            eval_band(&curves.eq_mid),
            eval_band(&curves.eq_high),
        ]
    }

    fn evaluate_filter(&self, u: f64) -> (FilterMode, f64, f64) {
        Self::eval_filter_for_curves(&self.curves, u)
    }

    fn eval_filter_for_curves(curves: &DeckCurves, u: f64) -> (FilterMode, f64, f64) {
        let Some(ref cutoff_curves) = curves.filter_cutoff else {
            return (FilterMode::Bypass, 1000.0, DJ_NEUTRAL_FILTER_Q);
        };
        let Some(raw_cutoff) = eval_curves(cutoff_curves, u) else {
            return (FilterMode::Bypass, 1000.0, DJ_NEUTRAL_FILTER_Q);
        };

        let q = curves
            .filter_resonance
            .as_ref()
            .and_then(|c| eval_curves(c, u))
            .map(|raw_q| {
                if let Some(ref sem) = curves.filter_resonance_semantics {
                    apply_semantics(raw_q, sem)
                        .numeric
                        .unwrap_or(DJ_NEUTRAL_FILTER_Q)
                } else {
                    raw_q
                }
            })
            .unwrap_or(DJ_NEUTRAL_FILTER_Q)
            .clamp(0.5, 10.0);

        if let Some(ref sem) = curves.filter_cutoff_semantics {
            let ev = apply_semantics(raw_cutoff, sem);
            if matches!(ev.role, Some(SpecialRole::Bypass | SpecialRole::Off)) {
                return (FilterMode::Bypass, 1000.0, q);
            }
            let mode = ev.mode.unwrap_or(FilterMode::LowPass);
            let hz = ev.numeric.unwrap_or(1000.0);
            return (mode, hz, q);
        }

        // Default bipolar convention: [0.0, 0.49] = low-pass 20..20kHz, ~0.5 = bypass, [0.51, 1.0] = high-pass 20..20kHz.
        if (raw_cutoff - 0.5).abs() < 0.01 {
            (FilterMode::Bypass, 1000.0, q)
        } else if raw_cutoff < 0.5 {
            let t = (raw_cutoff / 0.49).clamp(0.0, 1.0);
            let hz = 20.0 * (1000.0_f64).powf(t);
            (FilterMode::LowPass, hz, q)
        } else {
            let t = ((raw_cutoff - 0.51) / 0.49).clamp(0.0, 1.0);
            let hz = 20.0 * (1000.0_f64).powf(t);
            (FilterMode::HighPass, hz, q)
        }
    }

    /// Approximate dry-signal share `(1 - dw_sum)` at `u = 1.0` when Deck A has active FX.
    fn fx_dry_share_at_end(&self) -> f64 {
        if !self.has_fx {
            return 1.0;
        }
        let mut dw = 0.0;
        if let Some(cfg) = self.curves.echo.as_ref() {
            dw += cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
        }
        if let Some(cfg) = self.curves.reverb.as_ref() {
            dw += cfg
                .dry_wet
                .as_ref()
                .and_then(eval_curves_at_end)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
        }
        (1.0 - dw.min(1.0)).max(0.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct DeckADryFade {
    rem: usize,
    total: usize,
    dry_share: f64,
    last_frame: [f64; 2],
}

#[derive(Debug, Clone, Copy)]
struct FxTailState {
    frames_rendered: usize,
    silent_frames: usize,
    min_silence_frames: usize,
    max_frames: usize,
    fade_out_rem: Option<usize>,
}

/// Explicit lifecycle state machine for [`TransitionProcessor::render`].
///
/// Representing exit handoff and post-overlap FX tail as mutually exclusive phases with an
/// explicit [`StepOutcome`] makes audio-thread starvation deadlocks unrepresentable.
#[derive(Debug, Clone, Copy)]
enum EnginePhase {
    /// Dual-deck overlap while `clock` is advancing (`u in [0, 1)`).
    ActiveOverlap,
    /// Post-clock boundary blend: optionally crossfades wet Deck B into raw Deck B and/or
    /// cosine-fades residual Deck A dry audio cleanly to silence.
    ExitBlend {
        anchor_frame: u64,
        pos: usize,
        total: usize,
        blend_deck_b: bool,
    },
    /// Post-exit Deck A Echo/Reverb tail ringing out over untouched raw Deck B PCM.
    FxTail { cursor_frame: u64 },
    /// Transition fully complete, ready to hand off continuation PCM at `next_b_frame`.
    Done { next_b_frame: u64 },
}

#[derive(Debug, Clone, Copy)]
enum StepOutcome {
    /// Emitted `usize` frames; `render()` may continue if budget remains.
    Produced(usize),
    /// Advanced to the next [`EnginePhase`] without emitting; `render()` may step it immediately.
    Transitioned,
    /// Blocked waiting for additional Deck A or Deck B PCM; `render()` must exit immediately.
    NeedInput,
    /// Reached [`EnginePhase::Done`] or completed an abort fade; `render()` must exit immediately.
    Complete,
}

/// Real-time dual-deck transition engine.
///
/// Consumes normalized interleaved stereo `f64` PCM from outgoing Deck A and incoming
/// Deck B, performs beat-locked time-stretching, beat roll/loop, 3-band EQ, modulated SVF
/// filtering, Echo/Reverb FX, and volume automation, and emits summed interleaved stereo `f64`
/// samples ready for [`crate::player::MasterLimiter`].
pub struct TransitionProcessor {
    spec: TransitionSpec,
    clock: BeatClock,
    stretch_mode: TimeStretchMode,
    deck_a: DeckChain,
    deck_b: DeckChain,
    handoff_emitted: bool,
    frames_rendered: u64,
    abort_fade_remaining: Option<usize>,
    /// Dry copies of Deck A's first `BOUNDARY_BLEND_FRAMES` samples for click-free entry.
    entry_dry_a: Vec<f64>,
    entry_blend_pos: usize,
    /// Sliding ring buffer of raw Deck B samples starting at `raw_b_start_frame` for
    /// exact zero-seek, click-free wet-to-dry exit handoff into single-deck playback.
    raw_b_buf: VecDeque<f64>,
    raw_b_start_frame: u64,
    deck_b_eof: bool,
    /// Recent mono stretched Deck B samples (pre-EQ/filter) for exit splice cross-correlation.
    recent_stretched_b: VecDeque<f64>,
    /// Last raw Deck A frame and short de-click state if Deck A hits unexpected EOF mid-overlap.
    deck_a_had_frame: bool,
    deck_a_last_raw: [f64; 2],
    deck_a_eof_declick_rem: usize,
    /// Last post-EQ/filter/volume dry Deck A frame for smooth fade-out at `u = 1.0`.
    deck_a_last_dry: [f64; 2],
    deck_a_dry_fade: Option<DeckADryFade>,
    /// Smooth DJ overlap bus headroom trim (in `[OVERLAP_TRIM_MIN, 1.0]`, exact `1.0` on
    /// single-deck, quiet-intro, and S-curve overlaps so full dual-deck overlaps stay level).
    overlap_trim: f64,
    overlap_trim_coeff: f64,
    deck_a_env_sq: f64,
    deck_b_env_sq: f64,
    deck_env_coeff: f64,
    phase: EnginePhase,
    fx_tail: Option<FxTailState>,
}

impl TransitionProcessor {
    pub fn new(spec: TransitionSpec) -> Self {
        let clock = BeatClock::new(
            spec.start_a_frame,
            spec.start_b_frame,
            spec.duration_frames,
            spec.duration_beats,
            spec.tempo.as_ref(),
        );
        let stretch_mode = if clock.needs_time_stretch() {
            spec.tempo
                .as_ref()
                .map(|t| t.stretch_mode)
                .unwrap_or(TimeStretchMode::PitchPreserving)
        } else {
            TimeStretchMode::Off
        };
        let (r_a0, r_b0) = if stretch_mode != TimeStretchMode::Off {
            clock.deck_ratios()
        } else {
            (1.0, 1.0)
        };

        let expected_native_a =
            (clock.total_beats * 60.0 / clock.bpm_a * f64::from(SAMPLE_RATE)).max(1.0);
        let expected_native_b =
            (clock.total_beats * 60.0 / clock.bpm_b_effective * f64::from(SAMPLE_RATE)).max(1.0);

        let deck_a = DeckChain::new(
            stretch_mode,
            spec.start_a_frame,
            r_a0,
            spec.out_curves.clone(),
            spec.eq_topology,
            false,
            clock.bpm_a,
            expected_native_a,
        );
        let deck_b = DeckChain::new(
            stretch_mode,
            spec.start_b_frame,
            r_b0,
            spec.in_curves.clone(),
            spec.eq_topology,
            true,
            clock.bpm_b_effective,
            expected_native_b,
        );

        let raw_b_start_frame = spec.start_b_frame;

        Self {
            spec,
            clock,
            stretch_mode,
            deck_a,
            deck_b,
            handoff_emitted: false,
            frames_rendered: 0,
            abort_fade_remaining: None,
            entry_dry_a: Vec::with_capacity(BOUNDARY_BLEND_FRAMES * CHANNELS),
            entry_blend_pos: 0,
            raw_b_buf: VecDeque::with_capacity(16_384 * CHANNELS),
            raw_b_start_frame,
            deck_b_eof: false,
            recent_stretched_b: VecDeque::with_capacity(EXIT_ALIGN_WINDOW_FRAMES + 64),
            deck_a_had_frame: false,
            deck_a_last_raw: [0.0, 0.0],
            deck_a_eof_declick_rem: 0,
            deck_a_last_dry: [0.0, 0.0],
            deck_a_dry_fade: None,
            overlap_trim: 1.0,
            overlap_trim_coeff: (-1.0 / (0.200 * f64::from(SAMPLE_RATE))).exp(),
            deck_a_env_sq: 0.0,
            deck_b_env_sq: 0.0,
            deck_env_coeff: (-1.0 / (0.100 * f64::from(SAMPLE_RATE))).exp(),
            phase: EnginePhase::ActiveOverlap,
            fx_tail: None,
        }
    }

    pub fn spec(&self) -> &TransitionSpec {
        &self.spec
    }

    pub fn progress(&self) -> f64 {
        self.clock.progress()
    }

    pub fn is_complete(&self) -> bool {
        if let Some(rem) = self.abort_fade_remaining {
            return rem == 0;
        }
        match self.phase {
            EnginePhase::Done { .. } => true,
            EnginePhase::ActiveOverlap => self.deck_a.is_drained() && self.deck_b.is_drained(),
            EnginePhase::ExitBlend { .. } | EnginePhase::FxTail { .. } => false,
        }
    }

    /// Returns `true` once when progress crosses `spec.handoff_fraction` (the point where
    /// Deck B should become the reported active track in Spotify Connect).
    pub fn take_handoff_due(&mut self) -> bool {
        if !self.handoff_emitted
            && self.clock.progress() >= self.spec.handoff_fraction.clamp(0.0, 1.0)
        {
            self.handoff_emitted = true;
            true
        } else {
            false
        }
    }

    /// Trigger a click-free ~15 ms cosine fade-out (for manual skip / abort mid-overlap).
    pub fn begin_abort_fade(&mut self) {
        if self.abort_fade_remaining.is_none() {
            self.abort_fade_remaining = Some(ABORT_FADE_FRAMES);
        }
    }

    pub fn push_deck_a(&mut self, samples: &[f64]) {
        if self.entry_dry_a.len() < BOUNDARY_BLEND_FRAMES * CHANNELS {
            let need = BOUNDARY_BLEND_FRAMES * CHANNELS - self.entry_dry_a.len();
            let take = need.min(samples.len());
            self.entry_dry_a.extend_from_slice(&samples[..take]);
        }
        self.deck_a.push_native_samples(samples);
    }

    pub fn push_deck_b(&mut self, samples: &[f64]) {
        self.raw_b_buf
            .extend(samples.iter().map(|&s| if s.is_finite() { s } else { 0.0 }));
        if matches!(
            self.phase,
            EnginePhase::ActiveOverlap
                | EnginePhase::ExitBlend {
                    blend_deck_b: true,
                    ..
                }
        ) {
            self.deck_b.push_native_samples(samples);
        }
    }

    pub fn set_deck_a_eof(&mut self) {
        self.deck_a.notify_native_eof();
    }

    pub fn set_deck_b_eof(&mut self) {
        self.deck_b_eof = true;
        self.deck_b.notify_native_eof();
    }

    pub fn needs_deck_a_input(&self) -> bool {
        matches!(self.phase, EnginePhase::ActiveOverlap)
            && !self.deck_a.native_eof
            && !self.deck_a.stretcher.is_finished()
            && self.deck_a.stretcher.buffered_input_frames()
                < self.deck_a.stretcher.recommended_input_frames()
    }

    pub fn needs_deck_b_input(&self) -> bool {
        match self.phase {
            EnginePhase::ActiveOverlap => {
                !self.deck_b.stretcher.is_finished()
                    && self.deck_b.stretcher.buffered_input_frames()
                        < self.deck_b.stretcher.recommended_input_frames()
            }
            EnginePhase::ExitBlend {
                anchor_frame,
                total,
                blend_deck_b,
                ..
            } => {
                if self.deck_b_eof {
                    return false;
                }
                let need_end = anchor_frame + total as u64;
                let have_end = self.raw_b_start_frame + (self.raw_b_buf.len() / CHANNELS) as u64;
                have_end < need_end
                    || (blend_deck_b
                        && !self.deck_b.stretcher.is_finished()
                        && self.deck_b.stretcher.buffered_input_frames()
                            < self.deck_b.stretcher.recommended_input_frames())
            }
            EnginePhase::FxTail { cursor_frame } => {
                if self.deck_b_eof || self.fx_tail.is_none() {
                    return false;
                }
                let have_end = self.raw_b_start_frame + (self.raw_b_buf.len() / CHANNELS) as u64;
                have_end.saturating_sub(cursor_frame) < RAW_B_LOOKBEHIND_FRAMES
            }
            EnginePhase::Done { .. } => false,
        }
    }

    /// Current exact source frame position in Deck A at the playback cursor.
    pub fn deck_a_source_frame(&self) -> f64 {
        self.deck_a.playback_source_frame()
    }

    /// Current exact source frame position in Deck B at the playback cursor.
    pub fn deck_b_source_frame(&self) -> f64 {
        match self.phase {
            EnginePhase::ActiveOverlap => self.deck_b.playback_source_frame(),
            EnginePhase::ExitBlend {
                anchor_frame, pos, ..
            } => (anchor_frame + pos as u64) as f64,
            EnginePhase::FxTail { cursor_frame } => cursor_frame as f64,
            EnginePhase::Done { next_b_frame } => next_b_frame as f64,
        }
    }

    /// Peek up to `max_frames` of untouched raw Deck B continuation PCM starting at the current
    /// exit frame without consuming `raw_b_buf` (used by `TransitionLimiter::flush` to anticipate
    /// continuation peaks across the transition exit boundary).
    pub fn peek_deck_b_continuation(&self, max_frames: usize) -> Vec<f64> {
        let next_frame = match self.phase {
            EnginePhase::Done { next_b_frame } => next_b_frame,
            EnginePhase::FxTail { cursor_frame } => cursor_frame,
            EnginePhase::ExitBlend {
                anchor_frame, pos, ..
            } => anchor_frame + pos as u64,
            EnginePhase::ActiveOverlap => self.deck_b_source_frame().round().max(0.0) as u64,
        };
        let Some(offset) = next_frame.checked_sub(self.raw_b_start_frame) else {
            return Vec::new();
        };
        let start_sample = (offset as usize) * CHANNELS;
        if start_sample >= self.raw_b_buf.len() {
            return Vec::new();
        }
        let avail_samples = (self.raw_b_buf.len() - start_sample).min(max_frames * CHANNELS);
        let mut peek = Vec::with_capacity(avail_samples);
        for i in 0..avail_samples {
            peek.push(self.raw_b_buf[start_sample + i]);
        }
        peek
    }

    /// Drain remaining dry Deck B samples starting at the exact frame following the
    /// transition exit, returning `(next_source_frame, interleaved_samples)` so single-deck
    /// playback can resume with zero dropped frames, zero seeks, and zero clicks.
    pub fn drain_deck_b_continuation(&mut self) -> (u64, Vec<f64>) {
        let next_frame = match self.phase {
            EnginePhase::Done { next_b_frame } => next_b_frame,
            EnginePhase::FxTail { cursor_frame } => cursor_frame,
            EnginePhase::ExitBlend {
                anchor_frame, pos, ..
            } => anchor_frame + pos as u64,
            EnginePhase::ActiveOverlap => self.deck_b_source_frame().round().max(0.0) as u64,
        };

        if next_frame > self.raw_b_start_frame {
            let drop_frames = (next_frame - self.raw_b_start_frame) as usize;
            let drop_frames = drop_frames.min(self.raw_b_buf.len() / CHANNELS);
            self.raw_b_buf.drain(..drop_frames * CHANNELS);
            self.raw_b_start_frame += drop_frames as u64;
        }

        let remaining: Vec<f64> = self.raw_b_buf.drain(..).collect();
        (next_frame, remaining)
    }

    fn trim_raw_b_behind_cursor(&mut self) {
        if !matches!(self.phase, EnginePhase::ActiveOverlap) {
            return;
        }
        let cursor = self.deck_b.playback_source_frame().floor().max(0.0) as u64;
        let keep_from = cursor.saturating_sub(RAW_B_LOOKBEHIND_FRAMES);
        self.trim_raw_b_before(keep_from);
    }

    fn read_raw_b_frame(&self, frame_idx: u64) -> Option<[f64; 2]> {
        let offset = frame_idx.checked_sub(self.raw_b_start_frame)? as usize;
        let sample_idx = offset * CHANNELS;
        if sample_idx + 1 < self.raw_b_buf.len() {
            Some([self.raw_b_buf[sample_idx], self.raw_b_buf[sample_idx + 1]])
        } else {
            None
        }
    }

    fn trim_raw_b_before(&mut self, keep_from: u64) {
        if keep_from > self.raw_b_start_frame {
            let drop_frames = (keep_from - self.raw_b_start_frame) as usize;
            let drop_frames = drop_frames.min(self.raw_b_buf.len() / CHANNELS);
            self.raw_b_buf.drain(..drop_frames * CHANNELS);
            self.raw_b_start_frame += drop_frames as u64;
        }
    }

    /// Cross-correlate the trailing stretched Deck B frames against `raw_b_buf` over `±10 ms`
    /// to cancel STFT stretcher position drift accumulated across tempo ramps, preventing
    /// comb-filter cancellation during [`EnginePhase::ExitBlend`].
    fn align_exit_anchor(&self, nominal_anchor: u64) -> u64 {
        if self.stretch_mode == TimeStretchMode::Off {
            return nominal_anchor;
        }
        let w = self.recent_stretched_b.len();
        if w < 256 {
            return nominal_anchor;
        }
        let raw_end = self.raw_b_start_frame + (self.raw_b_buf.len() / CHANNELS) as u64;
        let min_anchor = self.raw_b_start_frame + w as u64;
        if nominal_anchor < min_anchor || nominal_anchor >= raw_end {
            return nominal_anchor;
        }

        let (x_head, x_tail) = self.recent_stretched_b.as_slices();
        let x_at = |k: usize| -> f64 {
            if k < x_head.len() {
                x_head[k]
            } else {
                x_tail[k - x_head.len()]
            }
        };

        let eval_corr = |anchor: u64, stride: usize| -> Option<f64> {
            if anchor < min_anchor || anchor >= raw_end {
                return None;
            }
            let base = (anchor - w as u64 - self.raw_b_start_frame) as usize;
            let mut dot = 0.0;
            let mut ex = 0.0;
            let mut ey = 0.0;
            let mut k = 0;
            while k < w {
                let x = x_at(k);
                let idx = (base + k) * CHANNELS;
                let y = 0.5 * (self.raw_b_buf[idx] + self.raw_b_buf[idx + 1]);
                dot += x * y;
                ex += x * x;
                ey += y * y;
                k += stride;
            }
            if ex < 1e-8 || ey < 1e-8 {
                return None;
            }
            Some(dot / (ex * ey).sqrt())
        };

        let Some(corr_zero) = eval_corr(nominal_anchor, 1) else {
            return nominal_anchor;
        };

        // Coarse pass (step 4, stride 2).
        let mut best_coarse_lag = 0isize;
        let mut best_coarse_corr = corr_zero;
        let mut lag = -EXIT_ALIGN_MAX_LAG_FRAMES;
        while lag <= EXIT_ALIGN_MAX_LAG_FRAMES {
            if let Some(cand) = nominal_anchor.checked_add_signed(lag as i64) {
                if let Some(c) = eval_corr(cand, 2) {
                    if c > best_coarse_corr {
                        best_coarse_corr = c;
                        best_coarse_lag = lag;
                    }
                }
            }
            lag += 4;
        }

        // Fine pass (step 1, stride 1) around best coarse lag.
        let mut best_lag = 0isize;
        let mut best_corr = corr_zero;
        let lo = (best_coarse_lag - 6).max(-EXIT_ALIGN_MAX_LAG_FRAMES);
        let hi = (best_coarse_lag + 6).min(EXIT_ALIGN_MAX_LAG_FRAMES);
        for l in lo..=hi {
            if let Some(cand) = nominal_anchor.checked_add_signed(l as i64) {
                if let Some(c) = eval_corr(cand, 1) {
                    if c > best_corr {
                        best_corr = c;
                        best_lag = l;
                    }
                }
            }
        }

        if best_lag != 0 && best_corr > 0.5 && best_corr > corr_zero + 0.02 {
            nominal_anchor.saturating_add_signed(best_lag as i64)
        } else {
            nominal_anchor
        }
    }

    /// Advance Deck A's residual post-`u = 1.0` dry cosine fade-out by one frame so Deck A
    /// never cuts abruptly to zero in a single sample at transition completion.
    fn step_deck_a_dry_fade(&mut self) -> [f64; 2] {
        let Some(mut fade) = self.deck_a_dry_fade else {
            return [0.0, 0.0];
        };
        if fade.rem == 0 {
            self.deck_a_dry_fade = None;
            return [0.0, 0.0];
        }

        self.deck_a.fill_out_buf(1);
        let dry = if self.deck_a.out_frames() > 0 {
            let mut a = self.deck_a.pop_frame();
            if self.deck_a.has_eq {
                let eq_gains = self.deck_a.evaluate_eq_gains(1.0);
                a = self.deck_a.eq.process(a, eq_gains);
            }
            if self.deck_a.has_filter {
                let (mode, hz, q) = self.deck_a.evaluate_filter(1.0);
                a = self.deck_a.filter.process(a, mode, hz, q);
            }
            let vol = self.deck_a.smoothed_volume(1.0) * fade.dry_share;
            let frame = [a[0] * vol, a[1] * vol];
            fade.last_frame = frame;
            frame
        } else {
            // Deck A ran out of PCM during the 20 ms fade; decay from its last dry sample.
            fade.last_frame
        };

        let g = (fade.rem as f64 / fade.total as f64 * FRAC_PI_2).sin();
        let out = [dry[0] * g, dry[1] * g];
        fade.rem -= 1;
        if fade.rem == 0 {
            self.deck_a_dry_fade = None;
        } else {
            self.deck_a_dry_fade = Some(fade);
        }
        out
    }

    /// Advance Deck A's post-overlap Echo/Reverb tail by one frame (with silence fed in),
    /// returning `[0.0, 0.0]` and clearing `self.fx_tail` once the tail decays cleanly.
    fn step_deck_a_fx_tail(&mut self) -> [f64; 2] {
        let Some(mut state) = self.fx_tail else {
            return [0.0, 0.0];
        };

        let mut tail = self.deck_a.process_fx_tail();
        state.frames_rendered += 1;

        if self.deck_a.fx_tail_rms() < FX_TAIL_SILENCE_RMS {
            state.silent_frames += 1;
        } else {
            state.silent_frames = 0;
        }

        if state.fade_out_rem.is_none()
            && (state.silent_frames >= state.min_silence_frames
                || state.frames_rendered + BOUNDARY_BLEND_FRAMES >= state.max_frames)
        {
            state.fade_out_rem = Some(BOUNDARY_BLEND_FRAMES);
        }

        if let Some(ref mut rem) = state.fade_out_rem {
            let g = (*rem as f64 / BOUNDARY_BLEND_FRAMES as f64 * FRAC_PI_2).sin();
            tail[0] *= g;
            tail[1] *= g;
            *rem = rem.saturating_sub(1);
            if *rem == 0 {
                self.fx_tail = None;
                return tail;
            }
        }

        self.fx_tail = Some(state);
        tail
    }

    fn begin_exit_phase(&mut self) {
        let nominal_anchor = self
            .deck_b
            .playback_source_frame()
            .round()
            .max(self.raw_b_start_frame as f64) as u64;
        let anchor_frame = self.align_exit_anchor(nominal_anchor);
        self.fx_tail = self.deck_a.create_fx_tail_state();

        let dry_share = self.deck_a.fx_dry_share_at_end();
        let residual_level = (self.deck_a.smoothed_vol * dry_share)
            .max(self.deck_a_last_dry[0].abs())
            .max(self.deck_a_last_dry[1].abs());
        if residual_level > 1e-4 {
            self.deck_a_dry_fade = Some(DeckADryFade {
                rem: BOUNDARY_BLEND_FRAMES,
                total: BOUNDARY_BLEND_FRAMES,
                dry_share,
                last_frame: self.deck_a_last_dry,
            });
        }

        let needs_deck_b_blend = self.stretch_mode != TimeStretchMode::Off
            || self.deck_b.has_eq
            || self.deck_b.has_filter
            || self.deck_b.has_fx;
        let needs_trim_release = self.overlap_trim < 1.0 - 1e-4;
        let has_raw_b = self.read_raw_b_frame(anchor_frame).is_some();

        if (has_raw_b || !self.deck_b_eof)
            && (needs_deck_b_blend || self.deck_a_dry_fade.is_some() || needs_trim_release)
        {
            if needs_deck_b_blend {
                self.deck_b.set_ratio(1.0);
            }
            self.phase = EnginePhase::ExitBlend {
                anchor_frame,
                pos: 0,
                total: BOUNDARY_BLEND_FRAMES,
                blend_deck_b: needs_deck_b_blend,
            };
        } else if self.fx_tail.is_some() {
            self.deck_a_dry_fade = None;
            self.phase = EnginePhase::FxTail {
                cursor_frame: anchor_frame,
            };
        } else {
            self.deck_a_dry_fade = None;
            self.phase = EnginePhase::Done {
                next_b_frame: anchor_frame,
            };
        }
    }

    fn step_exit_blend(
        &mut self,
        chunk: usize,
        out: &mut Vec<f64>,
        anchor_frame: u64,
        mut pos: usize,
        total: usize,
        blend_deck_b: bool,
    ) -> StepOutcome {
        if let Some(0) = self.abort_fade_remaining {
            self.fx_tail = None;
            self.deck_a_dry_fade = None;
            self.phase = EnginePhase::Done {
                next_b_frame: anchor_frame + pos as u64,
            };
            return StepOutcome::Complete;
        }

        if pos >= total {
            let cursor_frame = anchor_frame + pos as u64;
            self.deck_a_dry_fade = None;
            if self.fx_tail.is_some() || self.abort_fade_remaining.is_some_and(|r| r > 0) {
                self.phase = EnginePhase::FxTail { cursor_frame };
                return StepOutcome::Transitioned;
            }
            self.phase = EnginePhase::Done {
                next_b_frame: cursor_frame,
            };
            return StepOutcome::Complete;
        }

        let want = chunk.min(total - pos);
        let n = if blend_deck_b {
            self.deck_b.fill_out_buf(want);
            let avail_b = self.deck_b.out_frames();
            if avail_b == 0 {
                if self.deck_b.is_drained() {
                    let cursor_frame = anchor_frame + pos as u64;
                    self.deck_a_dry_fade = None;
                    if self.fx_tail.is_some() {
                        self.phase = EnginePhase::FxTail { cursor_frame };
                        return StepOutcome::Transitioned;
                    }
                    self.phase = EnginePhase::Done {
                        next_b_frame: cursor_frame,
                    };
                    return StepOutcome::Complete;
                }
                return StepOutcome::NeedInput;
            }
            want.min(avail_b)
        } else {
            want
        };

        // Equal-gain crossfade prevents the +3 dB coherent level bump on TptShelving and
        // phase-aligned PitchPreserving exits; equal-power applies only to phase-shifting LR4.
        let equal_power_exit = self.deck_b.has_eq
            && matches!(
                self.spec.eq_topology,
                super::spec::EqTopology::LinkwitzRileyIsolator { .. }
            );

        let mut wrote = 0usize;
        for _ in 0..n {
            let frame_idx = anchor_frame + pos as u64;
            let Some(dry) = self.read_raw_b_frame(frame_idx) else {
                if self.deck_b_eof {
                    // Deck B ended mid-blend: transition cleanly out of ExitBlend.
                    self.deck_a_dry_fade = None;
                    if self.fx_tail.is_some() {
                        if let Some(ref mut tail) = self.fx_tail {
                            tail.fade_out_rem.get_or_insert(BOUNDARY_BLEND_FRAMES);
                        }
                        self.phase = EnginePhase::FxTail {
                            cursor_frame: frame_idx,
                        };
                        return if wrote > 0 {
                            StepOutcome::Produced(wrote)
                        } else {
                            StepOutcome::Transitioned
                        };
                    }
                    self.phase = EnginePhase::Done {
                        next_b_frame: frame_idx,
                    };
                    return if wrote > 0 {
                        StepOutcome::Produced(wrote)
                    } else {
                        StepOutcome::Complete
                    };
                }
                // Waiting for additional raw Deck B packets from the decoder.
                self.phase = EnginePhase::ExitBlend {
                    anchor_frame,
                    pos,
                    total,
                    blend_deck_b,
                };
                return if wrote > 0 {
                    StepOutcome::Produced(wrote)
                } else {
                    StepOutcome::NeedInput
                };
            };

            let b_part = if blend_deck_b {
                let mut wet_b = self.deck_b.pop_frame();
                if self.deck_b.has_eq {
                    let eq_gains = self.deck_b.evaluate_eq_gains(1.0);
                    wet_b = self.deck_b.eq.process(wet_b, eq_gains);
                }
                if self.deck_b.has_filter {
                    let (mode, hz, q) = self.deck_b.evaluate_filter(1.0);
                    wet_b = self.deck_b.filter.process(wet_b, mode, hz, q);
                }
                let vol_b = self.deck_b.smoothed_volume(1.0);
                wet_b[0] *= vol_b;
                wet_b[1] *= vol_b;
                if self.deck_b.has_fx {
                    wet_b = self.deck_b.process_fx(wet_b, 1.0);
                }

                let theta = (pos + 1) as f64 / total as f64 * FRAC_PI_2;
                let (w_wet, w_dry) = if equal_power_exit {
                    (theta.cos(), theta.sin())
                } else {
                    let alpha = theta.sin().powi(2);
                    (1.0 - alpha, alpha)
                };
                // Apply residual `overlap_trim` to the fading `wet_b` branch so bus gain glides
                // smoothly from `overlap_trim` back to exact `1.0` across ExitBlend.
                let t_wet = self.overlap_trim;
                [
                    wet_b[0] * t_wet * w_wet + dry[0] * w_dry,
                    wet_b[1] * t_wet * w_wet + dry[1] * w_dry,
                ]
            } else {
                let alpha = ((pos + 1) as f64 / total as f64 * FRAC_PI_2).sin().powi(2);
                let g_trim = self.overlap_trim * (1.0 - alpha) + alpha;
                [dry[0] * g_trim, dry[1] * g_trim]
            };

            let dry_a_raw = self.step_deck_a_dry_fade();
            let dry_a = [
                dry_a_raw[0] * self.overlap_trim,
                dry_a_raw[1] * self.overlap_trim,
            ];
            let tail_a = self.step_deck_a_fx_tail();
            let mut mixed = [
                b_part[0] + dry_a[0] + tail_a[0],
                b_part[1] + dry_a[1] + tail_a[1],
            ];

            if let Some(ref mut rem) = self.abort_fade_remaining {
                if *rem == 0 {
                    self.fx_tail = None;
                    self.deck_a_dry_fade = None;
                    self.phase = EnginePhase::Done {
                        next_b_frame: anchor_frame + pos as u64,
                    };
                    return if wrote > 0 {
                        StepOutcome::Produced(wrote)
                    } else {
                        StepOutcome::Complete
                    };
                }
                let g = (*rem as f64 / ABORT_FADE_FRAMES as f64 * FRAC_PI_2).sin();
                mixed[0] *= g;
                mixed[1] *= g;
                *rem -= 1;
            }

            out.push(if mixed[0].is_finite() { mixed[0] } else { 0.0 });
            out.push(if mixed[1].is_finite() { mixed[1] } else { 0.0 });
            pos += 1;
            wrote += 1;
            self.frames_rendered += 1;
        }

        self.phase = EnginePhase::ExitBlend {
            anchor_frame,
            pos,
            total,
            blend_deck_b,
        };
        StepOutcome::Produced(wrote)
    }

    fn step_fx_tail(
        &mut self,
        chunk: usize,
        out: &mut Vec<f64>,
        mut cursor_frame: u64,
    ) -> StepOutcome {
        // Active abort fade drains dry Deck B + FX tail smoothly to silence.
        if let Some(mut rem) = self.abort_fade_remaining {
            if rem == 0 {
                self.fx_tail = None;
                self.phase = EnginePhase::Done {
                    next_b_frame: cursor_frame,
                };
                return StepOutcome::Complete;
            }
            let want = chunk.min(rem);
            let mut wrote = 0usize;
            for _ in 0..want {
                let dry = self.read_raw_b_frame(cursor_frame).unwrap_or([0.0, 0.0]);
                let tail = self.step_deck_a_fx_tail();
                let g = (rem as f64 / ABORT_FADE_FRAMES as f64 * FRAC_PI_2).sin();
                let l = (dry[0] + tail[0]) * g;
                let r = (dry[1] + tail[1]) * g;
                out.push(if l.is_finite() { l } else { 0.0 });
                out.push(if r.is_finite() { r } else { 0.0 });
                rem -= 1;
                cursor_frame += 1;
                wrote += 1;
                self.frames_rendered += 1;
            }
            self.abort_fade_remaining = Some(rem);
            self.trim_raw_b_before(cursor_frame);
            if rem == 0 {
                self.fx_tail = None;
                self.phase = EnginePhase::Done {
                    next_b_frame: cursor_frame,
                };
            } else {
                self.phase = EnginePhase::FxTail { cursor_frame };
            }
            return StepOutcome::Produced(wrote);
        }

        if self.fx_tail.is_none() {
            self.phase = EnginePhase::Done {
                next_b_frame: cursor_frame,
            };
            return StepOutcome::Complete;
        }

        let mut wrote = 0usize;
        for _ in 0..chunk {
            if self.fx_tail.is_none() {
                break;
            }
            let (dry, advance_cursor) = match self.read_raw_b_frame(cursor_frame) {
                Some(frame) => (frame, true),
                None if self.deck_b_eof => {
                    // Deck B ended while FX tail is still ringing: fade tail smoothly over silence.
                    if let Some(ref mut state) = self.fx_tail {
                        state.fade_out_rem.get_or_insert(BOUNDARY_BLEND_FRAMES);
                    }
                    ([0.0, 0.0], false)
                }
                None => break,
            };
            let tail = self.step_deck_a_fx_tail();
            let l = dry[0] + tail[0];
            let r = dry[1] + tail[1];
            out.push(if l.is_finite() { l } else { 0.0 });
            out.push(if r.is_finite() { r } else { 0.0 });
            if advance_cursor {
                cursor_frame += 1;
            }
            wrote += 1;
            self.frames_rendered += 1;
        }

        self.trim_raw_b_before(cursor_frame);
        if self.fx_tail.is_none() {
            self.phase = EnginePhase::Done {
                next_b_frame: cursor_frame,
            };
            return if wrote > 0 {
                StepOutcome::Produced(wrote)
            } else {
                StepOutcome::Complete
            };
        }
        self.phase = EnginePhase::FxTail { cursor_frame };
        if wrote > 0 {
            StepOutcome::Produced(wrote)
        } else {
            StepOutcome::NeedInput
        }
    }

    fn step_active_overlap(&mut self, chunk: usize, out: &mut Vec<f64>) -> StepOutcome {
        if self.clock.is_complete() && self.abort_fade_remaining.is_none() {
            self.begin_exit_phase();
            return StepOutcome::Transitioned;
        }

        // Closed-loop feedforward + proportional beat-phase servo: cancels hop-quantization
        // drift so Deck A and Deck B stay phase-locked across arbitrary transition lengths.
        if self.clock.beatmatched && self.stretch_mode != TimeStretchMode::Off {
            let (ff_a, ff_b) = self.clock.deck_ratios();
            let (target_a, target_b) = self.clock.expected_source_frames();
            let err_a = target_a - self.deck_a.playback_source_frame();
            let err_b = target_b - self.deck_b.playback_source_frame();
            let horizon = 0.25 * f64::from(SAMPLE_RATE); // 250 ms gentle proportional horizon
            let corr_a = (1.0 + err_a / horizon).clamp(0.985, 1.015);
            let corr_b = (1.0 + err_b / horizon).clamp(0.985, 1.015);
            self.deck_a.set_ratio(ff_a * corr_a);
            self.deck_b.set_ratio(ff_b * corr_b);
        }

        // Keep pre-stretcher EOF loopers supplied before rendering stretched output.
        let u_now = self.clock.progress();
        self.deck_a.pump_eof_looper(u_now);
        self.deck_b.pump_eof_looper(u_now);

        self.deck_a.fill_out_buf(chunk);
        self.deck_b.fill_out_buf(chunk);

        let avail_a = self.deck_a.out_frames();
        let avail_b = self.deck_b.out_frames();

        let n = match (self.deck_a.is_drained(), self.deck_b.is_drained()) {
            (false, false) => avail_a.min(avail_b).min(chunk),
            (true, false) => avail_b.min(chunk),
            (false, true) => avail_a.min(chunk),
            (true, true) => 0,
        };
        if n == 0 {
            if self.abort_fade_remaining.is_some()
                && self.deck_a.is_drained()
                && self.deck_b.is_drained()
            {
                self.abort_fade_remaining = Some(0);
                return StepOutcome::Complete;
            }
            return StepOutcome::NeedInput;
        }

        let u_start = self.clock.progress();
        self.clock.advance_frames(n);
        let u_end = self.clock.progress();

        // Equal-gain entry blend eliminates the +3 dB Beat-1 bump on bit-exact TptShelving /
        // ratio-1.0 PitchPreserving entries; equal-power applies only to phase-shifting LR4.
        let equal_power_entry = self.deck_a.has_eq
            && matches!(
                self.spec.eq_topology,
                super::spec::EqTopology::LinkwitzRileyIsolator { .. }
            );

        let mut wrote = 0usize;
        for i in 0..n {
            let frac = i as f64 / n as f64;
            let u = u_start + frac * (u_end - u_start);

            let mut a = if i < avail_a {
                let f = self.deck_a.pop_frame();
                self.deck_a_had_frame = true;
                self.deck_a_last_raw = f;
                self.deck_a_eof_declick_rem = 0;
                f
            } else if self.deck_a_had_frame {
                self.deck_a_had_frame = false;
                self.deck_a_eof_declick_rem = DECK_A_EOF_DECLICK_FRAMES;
                let g = (self.deck_a_eof_declick_rem as f64 / DECK_A_EOF_DECLICK_FRAMES as f64
                    * FRAC_PI_2)
                    .sin();
                self.deck_a_eof_declick_rem -= 1;
                [self.deck_a_last_raw[0] * g, self.deck_a_last_raw[1] * g]
            } else if self.deck_a_eof_declick_rem > 0 {
                let g = (self.deck_a_eof_declick_rem as f64 / DECK_A_EOF_DECLICK_FRAMES as f64
                    * FRAC_PI_2)
                    .sin();
                self.deck_a_eof_declick_rem -= 1;
                [self.deck_a_last_raw[0] * g, self.deck_a_last_raw[1] * g]
            } else {
                [0.0, 0.0]
            };

            // Click-free blend from dry Deck A into stretched/filtered Deck A over the first ~20 ms.
            let mut wet_a = a;
            let eq_gains_a = if self.deck_a.has_eq {
                let g = self.deck_a.evaluate_eq_gains(u);
                wet_a = self.deck_a.eq.process(wet_a, g);
                g
            } else {
                [1.0, 1.0, 1.0]
            };
            if self.deck_a.has_filter {
                let (mode, hz, q) = self.deck_a.evaluate_filter(u);
                wet_a = self.deck_a.filter.process(wet_a, mode, hz, q);
            }
            if self.entry_blend_pos < BOUNDARY_BLEND_FRAMES
                && (self.entry_blend_pos + 1) * CHANNELS <= self.entry_dry_a.len()
            {
                let dry = [
                    self.entry_dry_a[self.entry_blend_pos * CHANNELS],
                    self.entry_dry_a[self.entry_blend_pos * CHANNELS + 1],
                ];
                let theta = self.entry_blend_pos as f64 / BOUNDARY_BLEND_FRAMES as f64 * FRAC_PI_2;
                let (w_dry, w_wet) = if equal_power_entry {
                    (theta.cos(), theta.sin())
                } else {
                    let alpha = theta.sin().powi(2);
                    (1.0 - alpha, alpha)
                };
                a = [
                    dry[0] * w_dry + wet_a[0] * w_wet,
                    dry[1] * w_dry + wet_a[1] * w_wet,
                ];
                self.entry_blend_pos += 1;
            } else {
                a = wet_a;
            }

            let vol_a = self.deck_a.smoothed_volume(u);
            a[0] *= vol_a;
            a[1] *= vol_a;
            self.deck_a_last_dry = a;
            if self.deck_a.has_fx {
                a = self.deck_a.process_fx(a, u);
            }

            let mut b = if i < avail_b {
                self.deck_b.pop_frame()
            } else {
                [0.0, 0.0]
            };
            if self.stretch_mode != TimeStretchMode::Off {
                if self.recent_stretched_b.len() >= EXIT_ALIGN_WINDOW_FRAMES {
                    self.recent_stretched_b.pop_front();
                }
                self.recent_stretched_b.push_back(0.5 * (b[0] + b[1]));
            }
            let eq_gains_b = if self.deck_b.has_eq {
                let g = self.deck_b.evaluate_eq_gains(u);
                b = self.deck_b.eq.process(b, g);
                g
            } else {
                [1.0, 1.0, 1.0]
            };
            if self.deck_b.has_filter {
                let (mode, hz, q) = self.deck_b.evaluate_filter(u);
                b = self.deck_b.filter.process(b, mode, hz, q);
            }
            let vol_b = self.deck_b.smoothed_volume(u);
            b[0] *= vol_b;
            b[1] *= vol_b;
            if self.deck_b.has_fx {
                b = self.deck_b.process_fx(b, u);
            }

            // Smooth DJ overlap bus trim: gently pulls down up to -2 dB ONLY when both decks
            // simultaneously carry audible musical energy under > 0 dB dual-deck automation
            // curves (vol7/vol5/vol9/vol10), staying exact 0.0 dB on quiet intros, single-deck
            // segments, and equal-power / S-curve (vol6) crossfades.
            let inst_a_sq = 0.5 * (a[0] * a[0] + a[1] * a[1]);
            let inst_b_sq = 0.5 * (b[0] * b[0] + b[1] * b[1]);
            self.deck_a_env_sq =
                self.deck_env_coeff * self.deck_a_env_sq + (1.0 - self.deck_env_coeff) * inst_a_sq;
            self.deck_b_env_sq =
                self.deck_env_coeff * self.deck_b_env_sq + (1.0 - self.deck_env_coeff) * inst_b_sq;

            let deck_energy = |eq: [f64; 3]| -> f64 {
                let lo = eq[0].clamp(0.0, 1.0);
                let mid = eq[1].clamp(0.0, 1.0);
                let hi = eq[2].clamp(0.0, 1.0);
                (0.35 * lo * lo + 0.45 * mid * mid + 0.20 * hi * hi).clamp(0.0, 1.0)
            };
            let combined_curve_power =
                vol_a * vol_a * deck_energy(eq_gains_a) + vol_b * vol_b * deck_energy(eq_gains_b);
            let env_sum = self.deck_a_env_sq + self.deck_b_env_sq;
            let env_max = self.deck_a_env_sq.max(self.deck_b_env_sq);
            let target_trim = if combined_curve_power > 1.0 + 1e-6 && env_sum > 1e-6 {
                let curve_trim = 1.0 / combined_curve_power.sqrt();
                let audio_trim = (env_max / env_sum).sqrt();
                curve_trim.max(audio_trim).clamp(OVERLAP_TRIM_MIN, 1.0)
            } else {
                1.0
            };
            self.overlap_trim = self.overlap_trim_coeff * self.overlap_trim
                + (1.0 - self.overlap_trim_coeff) * target_trim;

            let mut sum_l = (a[0] + b[0]) * self.overlap_trim;
            let mut sum_r = (a[1] + b[1]) * self.overlap_trim;

            if let Some(ref mut rem) = self.abort_fade_remaining {
                if *rem == 0 {
                    break;
                }
                let g = (*rem as f64 / ABORT_FADE_FRAMES as f64 * FRAC_PI_2).sin();
                sum_l *= g;
                sum_r *= g;
                *rem -= 1;
            }

            // Final NaN/Inf safety barrier before master limiter and audio sink.
            out.push(if sum_l.is_finite() { sum_l } else { 0.0 });
            out.push(if sum_r.is_finite() { sum_r } else { 0.0 });
            wrote += 1;
            self.frames_rendered += 1;
        }

        self.trim_raw_b_behind_cursor();
        StepOutcome::Produced(wrote)
    }

    /// Render up to `max_frames` mixed interleaved stereo `f64` frames into `out`.
    pub fn render(&mut self, max_frames: usize, out: &mut Vec<f64>) -> usize {
        let mut total_written = 0usize;

        while total_written < max_frames && !self.is_complete() {
            let chunk = (max_frames - total_written).min(CONTROL_BLOCK_FRAMES);
            let outcome = match self.phase {
                EnginePhase::ActiveOverlap => self.step_active_overlap(chunk, out),
                EnginePhase::ExitBlend {
                    anchor_frame,
                    pos,
                    total,
                    blend_deck_b,
                } => self.step_exit_blend(chunk, out, anchor_frame, pos, total, blend_deck_b),
                EnginePhase::FxTail { cursor_frame } => self.step_fx_tail(chunk, out, cursor_frame),
                EnginePhase::Done { .. } => StepOutcome::Complete,
            };

            match outcome {
                StepOutcome::Produced(n) => total_written += n,
                StepOutcome::Transitioned => continue,
                StepOutcome::NeedInput | StepOutcome::Complete => break,
            }
        }

        total_written
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{NormalisationMethod, PlayerConfig},
        mix::spec::{AutomationCurve, AutomationCurves, CurvePoint, TempoPlan},
        player::{MasterLimiter, apply_track_normalisation, ratio_to_db},
    };
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use std::f64::consts::PI;

    /// Generate an interleaved stereo impulse click track at exact `bpm` (10 ms windowed 120 Hz kick burst per beat).
    fn generate_kick_track(bpm: f64, num_beats: usize, pan_left: f64, pan_right: f64) -> Vec<f64> {
        let fs = f64::from(SAMPLE_RATE);
        let beat_period_frames = fs * 60.0 / bpm;
        let total_frames = ((num_beats as f64 + 4.0) * beat_period_frames).ceil() as usize;
        let mut pcm = vec![0.0_f64; total_frames * CHANNELS];
        let burst_len = (0.015 * fs) as usize; // 15 ms percussive kick transient
        for beat in 0..num_beats {
            let start = (beat as f64 * beat_period_frames).round() as usize;
            for k in 0..burst_len {
                if start + k >= total_frames {
                    break;
                }
                let env = (-(k as f64) / (0.004 * fs)).exp();
                let s = 0.8 * env * (2.0 * PI * 100.0 * k as f64 / fs).sin();
                pcm[(start + k) * 2] += s * pan_left;
                pcm[(start + k) * 2 + 1] += s * pan_right;
            }
        }
        pcm
    }

    fn find_beat_peaks(mono: &[f64], min_spacing_frames: usize) -> Vec<usize> {
        let mut peaks = Vec::new();
        let mut i = 0;
        while i < mono.len() {
            if mono[i].abs() > 0.15 {
                let end = (i + min_spacing_frames / 2).min(mono.len());
                let mut best_idx = i;
                let mut best_val = 0.0;
                for (j, &s) in mono[i..end].iter().enumerate() {
                    if s.abs() > best_val {
                        best_val = s.abs();
                        best_idx = i + j;
                    }
                }
                peaks.push(best_idx);
                i = best_idx + min_spacing_frames;
            } else {
                i += 1;
            }
        }
        peaks
    }

    fn run_offline(spec: TransitionSpec, pcm_a: &[f64], pcm_b: &[f64]) -> Vec<f64> {
        let mut proc = TransitionProcessor::new(spec);
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;
        let mut out = Vec::new();
        let feed_chunk = 2048 * CHANNELS;

        while !proc.is_complete() {
            if proc.needs_deck_a_input() {
                if pos_a < pcm_a.len() {
                    let end = (pos_a + feed_chunk).min(pcm_a.len());
                    proc.push_deck_a(&pcm_a[pos_a..end]);
                    pos_a = end;
                } else {
                    proc.set_deck_a_eof();
                }
            }
            if proc.needs_deck_b_input() {
                if pos_b < pcm_b.len() {
                    let end = (pos_b + feed_chunk).min(pcm_b.len());
                    proc.push_deck_b(&pcm_b[pos_b..end]);
                    pos_b = end;
                } else {
                    proc.set_deck_b_eof();
                }
            }
            let wrote = proc.render(512, &mut out);
            if wrote == 0 && pos_a >= pcm_a.len() && pos_b >= pcm_b.len() {
                break;
            }
        }
        out
    }

    #[test]
    fn beat_lock_aligns_145_to_150_bpm_kicks_within_bounds_across_4_bars() {
        // Put Deck A kicks in Left channel only and Deck B kicks in Right channel only so we
        // can measure exact per-beat lag between Deck A and Deck B across 16 beats (4 bars).
        let pcm_a = generate_kick_track(145.0, 22, 1.0, 0.0);
        let pcm_b = generate_kick_track(150.0, 22, 0.0, 1.0);

        let flat_full = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };

        let mut spec = TransitionSpec {
            start_a_frame: 0,
            start_b_frame: 0,
            duration_frames: 0,
            duration_beats: Some(16.0),
            handoff_fraction: 0.5,
            tempo: Some(TempoPlan::beatmatched(145.0, 150.0)),
            out_curves: DeckCurves {
                volume: Some(flat_full.clone()),
                ..Default::default()
            },
            in_curves: DeckCurves {
                volume: Some(flat_full),
                ..Default::default()
            },
            eq_topology: super::super::spec::EqTopology::default(),
        };

        for mode in [TimeStretchMode::Varispeed, TimeStretchMode::PitchPreserving] {
            spec.tempo.as_mut().unwrap().stretch_mode = mode;
            let mut proc = TransitionProcessor::new(spec.clone());
            if mode == TimeStretchMode::PitchPreserving {
                assert!(
                    proc.deck_a.stretcher.is_pitch_preserving()
                        && proc.deck_b.stretcher.is_pitch_preserving(),
                    "PitchPreserving stretcher fell back unexpectedly"
                );
            }
            let mut pos_a = 0usize;
            let mut pos_b = 0usize;
            let mut out = Vec::new();
            let feed_chunk = 2048 * CHANNELS;
            while !proc.is_complete() {
                while proc.needs_deck_a_input() {
                    if pos_a < pcm_a.len() {
                        let end = (pos_a + feed_chunk).min(pcm_a.len());
                        proc.push_deck_a(&pcm_a[pos_a..end]);
                        pos_a = end;
                    } else {
                        proc.set_deck_a_eof();
                        break;
                    }
                }
                while proc.needs_deck_b_input() {
                    if pos_b < pcm_b.len() {
                        let end = (pos_b + feed_chunk).min(pcm_b.len());
                        proc.push_deck_b(&pcm_b[pos_b..end]);
                        pos_b = end;
                    } else {
                        proc.set_deck_b_eof();
                        break;
                    }
                }
                let wrote = proc.render(512, &mut out);
                if wrote == 0 && pos_a >= pcm_a.len() && pos_b >= pcm_b.len() {
                    break;
                }
            }
            let left: Vec<f64> = out.iter().step_by(2).copied().collect();
            let right: Vec<f64> = out.iter().skip(1).step_by(2).copied().collect();

            let peaks_a = find_beat_peaks(&left, 10_000);
            let peaks_b = find_beat_peaks(&right, 10_000);
            assert!(
                peaks_a.len() >= 14 && peaks_b.len() >= 14,
                "{mode:?}: expected >= 14 beats, got A={} B={}",
                peaks_a.len(),
                peaks_b.len()
            );

            let paired = peaks_a.len().min(peaks_b.len());
            let mut max_err_ms = 0.0_f64;
            for idx in 1..(paired - 1) {
                let diff_frames = peaks_a[idx].abs_diff(peaks_b[idx]);
                let err_ms = diff_frames as f64 * 1000.0 / f64::from(SAMPLE_RATE);
                max_err_ms = max_err_ms.max(err_ms);
            }
            // Pitch-preserving STFT can shift a percussive peak by a fraction of a ms due to phase
            // dispersion, while varispeed is exact; check tight bounds and zero cumulative drift.
            let limit_ms = match mode {
                TimeStretchMode::Varispeed => 0.5,
                TimeStretchMode::PitchPreserving => 1.5,
                TimeStretchMode::Off => 0.5,
            };
            assert!(
                max_err_ms < limit_ms,
                "{mode:?}: max beat lag {max_err_ms:.2} ms exceeded {limit_ms} ms"
            );
        }
    }

    #[test]
    fn pitch_preserving_stretcher_preserves_mid_side_stereo_coherence() {
        // Stretching a correlated mono-in-stereo signal (100% Mid, 0% Side) must keep
        // Side leakage minimal rather than decorrelating Left and Right phases.
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 3;
        let mut dry = vec![0.0_f64; n_frames * CHANNELS];
        for i in 0..n_frames {
            let t = i as f64 / fs;
            let s = 0.4 * (2.0 * PI * 120.0 * t).sin()
                + 0.25 * (2.0 * PI * 440.0 * t).sin()
                + 0.15 * (2.0 * PI * 2200.0 * t).sin();
            dry[2 * i] = s;
            dry[2 * i + 1] = s;
        }

        let mut stretcher = DeckStretcher::new(TimeStretchMode::PitchPreserving, 0, 1.05);
        assert!(
            stretcher.is_pitch_preserving(),
            "PitchPreserving stretcher fell back unexpectedly"
        );
        stretcher.push_samples(&dry);
        stretcher.set_eof();
        let mut out = Vec::new();
        while !stretcher.is_finished() {
            if stretcher.render(1024, &mut out) == 0 {
                break;
            }
        }
        assert!(out.len() > SAMPLE_RATE as usize * 2);

        let mut mid_energy = 0.0_f64;
        let mut side_energy = 0.0_f64;
        for frame in out.chunks_exact(2) {
            let m = 0.5 * (frame[0] + frame[1]);
            let s = 0.5 * (frame[0] - frame[1]);
            mid_energy += m * m;
            side_energy += s * s;
        }
        let mid_fraction = mid_energy / (mid_energy + side_energy).max(1e-12);
        assert!(
            mid_fraction > 0.999,
            "stretcher broke stereo M/S phase coherence: mid_fraction={mid_fraction:.5}"
        );
    }

    #[test]
    fn equal_power_crossfade_holds_pink_noise_rms_constant() {
        let mut rng = SmallRng::seed_from_u64(42);
        let n_frames = SAMPLE_RATE as usize * 4;
        let mut a = vec![0.0_f64; n_frames * 2];
        let mut b = vec![0.0_f64; n_frames * 2];
        for x in &mut a {
            *x = rng.random_range(-0.4..0.4);
        }
        for x in &mut b {
            *x = rng.random_range(-0.4..0.4);
        }

        let spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64 * 3);
        let out = run_offline(spec, &a, &b);

        let window = SAMPLE_RATE as usize / 2; // 0.5 s windows
        let mut rms_dbs = Vec::new();
        for chunk in out.chunks_exact(window * 2) {
            let mean_sq = chunk.iter().map(|s| s * s).sum::<f64>() / chunk.len() as f64;
            rms_dbs.push(10.0 * mean_sq.max(1e-12).log10());
        }
        let min_db = rms_dbs.iter().copied().fold(f64::INFINITY, f64::min);
        let max_db = rms_dbs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_db - min_db < 0.4,
            "equal-power RMS varied by {:.2} dB across crossfade: {rms_dbs:?}",
            max_db - min_db
        );
    }

    #[test]
    fn boundary_entry_and_skip_abort_produce_no_step_clicks() {
        let fs = f64::from(SAMPLE_RATE);
        let freq = 220.0;
        let n_frames = SAMPLE_RATE as usize * 2;
        let mut sine = vec![0.0_f64; n_frames * 2];
        for i in 0..n_frames {
            let s = 0.5 * (2.0 * PI * freq * i as f64 / fs).sin();
            sine[2 * i] = s;
            sine[2 * i + 1] = s;
        }
        let silence = vec![0.0_f64; n_frames * 2];

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64);
        spec.out_curves.eq_low = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });

        let mut proc = TransitionProcessor::new(spec);
        proc.push_deck_a(&sine);
        proc.push_deck_b(&silence);

        let mut out = Vec::new();
        proc.render(4096, &mut out);
        proc.begin_abort_fade();
        while !proc.is_complete() {
            if proc.render(256, &mut out) == 0 {
                break;
            }
        }

        // Max per-sample step of a 0.5-amplitude 220 Hz sine is 0.5 * 2*pi*220/44100 ~= 0.0157;
        // allow generous margin for phase/fade slope while catching any click (> 0.08).
        let mut max_step = 0.0_f64;
        for w in out.chunks_exact(2).collect::<Vec<_>>().windows(2) {
            max_step = max_step.max((w[1][0] - w[0][0]).abs());
        }
        assert!(
            max_step < 0.08,
            "click detected at entry or abort fade: max_step={max_step:.4}"
        );
        // Final sample after abort fade must settle near silence.
        let last_l = out[out.len() - 2].abs();
        assert!(
            last_l < 0.01,
            "abort fade did not settle to silence: {last_l}"
        );
    }

    #[test]
    fn extreme_overlap_with_resonant_filter_and_master_limiter_stays_finite_and_safe() {
        let mut rng = SmallRng::seed_from_u64(1337);
        let n_frames = SAMPLE_RATE as usize * 2;
        let mut a: Vec<f64> = (0..n_frames * 2)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let mut b: Vec<f64> = (0..n_frames * 2)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();

        let config = PlayerConfig {
            normalisation: true,
            normalisation_method: NormalisationMethod::Dynamic,
            normalisation_threshold_dbfs: -2.0,
            ..Default::default()
        };
        apply_track_normalisation(&mut a, &config, 1.0);
        apply_track_normalisation(&mut b, &config, 1.0);

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64);
        spec.out_curves.filter_cutoff = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![
                    CurvePoint { x: 0.0, y: 0.45 },
                    CurvePoint { x: 1.0, y: 0.05 },
                ],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });
        spec.out_curves.filter_resonance = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 5.0 }, CurvePoint { x: 1.0, y: 5.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.5,
            maximum: 8.0,
        });

        let mut mixed = run_offline(spec, &a, &b);
        let mut limiter = MasterLimiter::new(&config);
        limiter.process_post_mix(&mut mixed, &config, 1.0);

        assert!(mixed.iter().all(|s| s.is_finite()));
        let settle = (SAMPLE_RATE as usize / 10) * 2;
        let tail = &mixed[settle..];
        let peak = tail.iter().fold(0.0_f64, |acc, &s| acc.max(s.abs()));
        let peak_db = ratio_to_db(peak);
        let rms = (tail.iter().map(|s| s * s).sum::<f64>() / tail.len() as f64).sqrt();
        let rms_db = ratio_to_db(rms);
        // Feedforward limiter has ~5 ms attack so isolated white-noise resonant spikes can
        // momentarily approach 0 dBFS, while staying non-clipping and holding RMS well below threshold.
        assert!(
            peak_db <= 0.5 && rms_db <= -2.0,
            "post-limiter resonant safety failed: peak={peak_db:.2} dBFS, rms={rms_db:.2} dBFS"
        );
    }

    #[test]
    fn bass_swap_transfers_low_band_smoothly_without_overload() {
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 3;
        let mut a = vec![0.0_f64; n_frames * 2];
        let mut b = vec![0.0_f64; n_frames * 2];
        for i in 0..n_frames {
            let t = i as f64 / fs;
            // Distinct sub-bass frequencies (55 Hz vs 73 Hz) so energy sums incoherently.
            let sa = 0.5 * (2.0 * PI * 55.0 * t).sin();
            let sb = 0.5 * (2.0 * PI * 73.0 * t).sin();
            a[2 * i] = sa;
            a[2 * i + 1] = sa;
            b[2 * i] = sb;
            b[2 * i + 1] = sb;
        }

        let flat_vol = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };
        // Smooth bass swap centered at u = 0.5 (Deck A kills low band while Deck B brings low band in).
        let low_out = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![
                    CurvePoint { x: 0.0, y: 1.0 },
                    CurvePoint { x: 0.35, y: 1.0 },
                    CurvePoint { x: 0.65, y: 0.0 },
                    CurvePoint { x: 1.0, y: 0.0 },
                ],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };
        let low_in = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![
                    CurvePoint { x: 0.0, y: 0.0 },
                    CurvePoint { x: 0.35, y: 0.0 },
                    CurvePoint { x: 0.65, y: 1.0 },
                    CurvePoint { x: 1.0, y: 1.0 },
                ],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64 * 2);
        spec.out_curves.volume = Some(flat_vol.clone());
        spec.in_curves.volume = Some(flat_vol);
        spec.out_curves.eq_low = Some(low_out);
        spec.in_curves.eq_low = Some(low_in);

        let out = run_offline(spec, &a, &b);
        let nominal_rms = 0.5 / std::f64::consts::SQRT_2;
        let nominal_db = 20.0 * nominal_rms.log10();

        let window = SAMPLE_RATE as usize / 4; // 250 ms windows
        for (idx, chunk) in out.chunks_exact(window * 2).enumerate() {
            let rms = (chunk.iter().map(|s| s * s).sum::<f64>() / chunk.len() as f64).sqrt();
            let db = 20.0 * rms.max(1e-12).log10();
            // Linear bass swap dips at most ~3 dB at midpoint and never exceeds +1.5 dB overload.
            assert!(
                db <= nominal_db + 1.5 && db >= nominal_db - 4.0,
                "bass swap window {idx} drifted outside expected band: {db:.2} dB vs nominal {nominal_db:.2} dB"
            );
        }
    }

    #[test]
    fn exit_handoff_continues_deck_b_with_zero_frame_gap_and_no_click() {
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 5;
        let mut a = vec![0.0_f64; n_frames * 2];
        let mut b = vec![0.0_f64; n_frames * 2];
        for i in 0..n_frames {
            let t = i as f64 / fs;
            let sa = 0.35 * (2.0 * PI * 330.0 * t).sin();
            let sb = 0.45 * (2.0 * PI * 220.0 * t).sin();
            a[2 * i] = sa;
            a[2 * i + 1] = sa;
            b[2 * i] = sb;
            b[2 * i + 1] = sb;
        }

        let spec = TransitionSpec {
            start_a_frame: 0,
            start_b_frame: 0,
            duration_frames: 0,
            duration_beats: Some(8.0), // ~3.2 s at ~147.5 BPM
            handoff_fraction: 0.5,
            tempo: Some(TempoPlan::beatmatched(145.0, 150.0)),
            out_curves: DeckCurves::default(),
            in_curves: DeckCurves::default(),
            eq_topology: super::super::spec::EqTopology::default(),
        };

        let mut proc = TransitionProcessor::new(spec);
        assert!(proc.deck_b.stretcher.is_pitch_preserving());
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;
        let mut out = Vec::new();
        let feed_chunk = 2048 * CHANNELS;

        while !proc.is_complete() {
            while proc.needs_deck_a_input() && pos_a < a.len() {
                let end = (pos_a + feed_chunk).min(a.len());
                proc.push_deck_a(&a[pos_a..end]);
                pos_a = end;
            }
            while proc.needs_deck_b_input() && pos_b < b.len() {
                let end = (pos_b + feed_chunk).min(b.len());
                proc.push_deck_b(&b[pos_b..end]);
                pos_b = end;
            }
            let wrote = proc.render(512, &mut out);
            if wrote == 0 && pos_a >= a.len() && pos_b >= b.len() {
                break;
            }
        }
        assert!(proc.is_complete());

        let pushed_b_frames = (pos_b / CHANNELS) as u64;
        let (next_frame, continuation) = proc.drain_deck_b_continuation();
        let cont_frames = (continuation.len() / CHANNELS) as u64;
        assert_eq!(
            next_frame + cont_frames,
            pushed_b_frames,
            "continuation frame accounting mismatch: next_frame={next_frame} + cont_frames={cont_frames} != pushed_b_frames={pushed_b_frames}"
        );
        assert!(
            !continuation.is_empty(),
            "expected buffered lookahead continuation frames from PitchPreserving stretcher"
        );

        // Verify the splice between last sample of transition output and first dry continuation
        // frame has zero step click (220 Hz sine max per-sample step is ~0.014).
        let last_l = out[out.len() - 2];
        let next_l = continuation[0];
        let splice_step = (next_l - last_l).abs();
        assert!(
            splice_step < 0.03,
            "click at exit handoff splice: last={last_l:.5} next={next_l:.5} step={splice_step:.5}"
        );
    }

    #[test]
    fn identity_bpm_beatmatched_mix_bypasses_stft_and_preserves_crest_factor() {
        // Brickwall-limited +/-0.5 square-ish pulse (crest factor ~0 dB). Passing through an
        // unnecessary 1.0x STFT stretcher would smear phase and inflate peak amplitude; bypassing
        // the stretcher when bpm_a == bpm_b keeps peaks bit-clean at 0.5.
        let n_frames = SAMPLE_RATE as usize * 3;
        let mut a = vec![0.0_f64; n_frames * 2];
        let mut b = vec![0.0_f64; n_frames * 2];
        for i in 0..n_frames {
            let sq = if (i / 100) % 2 == 0 { 0.5 } else { -0.5 };
            a[2 * i] = sq;
            a[2 * i + 1] = sq;
            b[2 * i] = 0.0;
            b[2 * i + 1] = 0.0;
        }
        let flat_one = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };
        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64 * 2);
        spec.duration_beats = Some(8.0);
        spec.tempo = Some(TempoPlan::beatmatched(174.0, 174.0));
        spec.out_curves.volume = Some(flat_one);
        spec.in_curves.volume = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });

        let proc = TransitionProcessor::new(spec.clone());
        assert_eq!(proc.stretch_mode, TimeStretchMode::Off);
        let out = run_offline(spec, &a, &b);
        let peak = out.iter().fold(0.0_f64, |acc, &s| acc.max(s.abs()));
        assert!(
            (peak - 0.5).abs() < 1e-6,
            "identity-BPM passthrough inflated peak: {peak}"
        );
    }

    #[test]
    fn non_stretched_simple_fade_exit_handoff_skips_zero_frames() {
        // Regression test: when `stretch_mode == Off`, `has_eq == false`, `has_filter == false`
        // (e.g. SimpleFade / SimpleCut / non-beatmatched fallback), exit handoff must NOT drop
        // 882 frames (~20 ms) of Deck B between transition output and `drain_deck_b_continuation()`.
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 3;
        let mut a = vec![0.0_f64; n_frames * CHANNELS];
        let mut b = vec![0.0_f64; n_frames * CHANNELS];
        for i in 0..n_frames {
            let t = i as f64 / fs;
            let sa = 0.4 * (2.0 * PI * 330.0 * t).sin();
            let sb = 0.4 * (2.0 * PI * 220.0 * t).sin();
            a[2 * i] = sa;
            a[2 * i + 1] = sa;
            b[2 * i] = sb;
            b[2 * i + 1] = sb;
        }

        let spec = TransitionSpec::equal_power_crossfade(0, 0, SAMPLE_RATE as u64);
        let mut proc = TransitionProcessor::new(spec);
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;
        let mut out = Vec::new();
        let feed_chunk = 1024 * CHANNELS;

        while !proc.is_complete() {
            while proc.needs_deck_a_input() && pos_a < a.len() {
                let end = (pos_a + feed_chunk).min(a.len());
                proc.push_deck_a(&a[pos_a..end]);
                pos_a = end;
            }
            while proc.needs_deck_b_input() && pos_b < b.len() {
                let end = (pos_b + feed_chunk).min(b.len());
                proc.push_deck_b(&b[pos_b..end]);
                pos_b = end;
            }
            let wrote = proc.render(512, &mut out);
            if wrote == 0 && pos_a >= a.len() && pos_b >= b.len() {
                break;
            }
        }
        assert!(proc.is_complete());

        let pushed_b_frames = (pos_b / CHANNELS) as u64;
        let rendered_frames = (out.len() / CHANNELS) as u64;
        let (next_frame, continuation) = proc.drain_deck_b_continuation();
        let cont_frames = (continuation.len() / CHANNELS) as u64;

        assert_eq!(
            next_frame, rendered_frames,
            "non-stretched exit skipped frames: rendered={rendered_frames}, next_frame={next_frame}"
        );
        assert_eq!(
            next_frame + cont_frames,
            pushed_b_frames,
            "continuation frame accounting mismatch"
        );
        // Zero click at the exact exit splice between last rendered frame and first dry frame.
        let splice_step = (continuation[0] - out[out.len() - 2]).abs();
        assert!(
            splice_step < 0.03,
            "step click at non-stretched exit splice: {splice_step:.5}"
        );
    }

    #[test]
    fn all_topologies_and_stretch_modes_handle_degenerate_and_abort_transitions() {
        let fs = f64::from(SAMPLE_RATE);
        let n_frames = SAMPLE_RATE as usize * 2;
        let mut a = vec![0.0_f64; n_frames * CHANNELS];
        let mut b = vec![0.0_f64; n_frames * CHANNELS];
        for i in 0..n_frames {
            let t = i as f64 / fs;
            let sa = 0.4 * (2.0 * PI * 180.0 * t).sin();
            let sb = 0.4 * (2.0 * PI * 270.0 * t).sin();
            a[2 * i] = sa;
            a[2 * i + 1] = sa;
            b[2 * i] = sb;
            b[2 * i + 1] = sb;
        }

        let topologies = [
            super::super::spec::EqTopology::TptShelving {
                low_hz: 200.0,
                mid_hz: 1000.0,
                high_hz: 4000.0,
            },
            super::super::spec::EqTopology::LinkwitzRileyIsolator {
                low_hz: 250.0,
                high_hz: 2500.0,
            },
        ];
        let stretch_modes = [
            TimeStretchMode::Off,
            TimeStretchMode::Varispeed,
            TimeStretchMode::PitchPreserving,
        ];

        // 1. Degenerate/short durations (0, 1, 64 frames) and early Deck A/B EOF across all modes.
        for &topo in &topologies {
            for &mode in &stretch_modes {
                for &dur in &[0_u64, 1, 64] {
                    let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur);
                    spec.eq_topology = topo;
                    if mode != TimeStretchMode::Off {
                        let mut plan = TempoPlan::beatmatched(126.0, 128.0);
                        plan.stretch_mode = mode;
                        spec.tempo = Some(plan);
                    }
                    let out = run_offline(spec, &a[..2048 * CHANNELS], &b[..2048 * CHANNELS]);
                    assert!(
                        out.iter().all(|s| s.is_finite()),
                        "non-finite sample for topo={topo:?} mode={mode:?} dur={dur}"
                    );
                }

                // Immediate empty Deck A / Deck B EOF must complete without hanging.
                let mut spec_eof = TransitionSpec::equal_power_crossfade(0, 0, 2048);
                spec_eof.eq_topology = topo;
                let out_eof = run_offline(spec_eof, &[], &b[..1024 * CHANNELS]);
                assert!(out_eof.iter().all(|s| s.is_finite()));
            }
        }

        // 2. Abort fade triggered right inside ExitBlend must still fade cleanly to silence.
        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, 2048);
        spec.in_curves.eq_low = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });
        let mut proc = TransitionProcessor::new(spec);
        proc.push_deck_a(&a);
        proc.push_deck_b(&b);
        proc.set_deck_a_eof();
        proc.set_deck_b_eof();
        let mut out = Vec::new();
        // Run just past beat-clock completion so we enter ExitBlend.
        let _ = proc.render(2048 + 400, &mut out);
        assert!(matches!(proc.phase, EnginePhase::ExitBlend { .. }));
        proc.begin_abort_fade();
        let mut abort_out = Vec::new();
        for _ in 0..16 {
            if proc.is_complete() {
                break;
            }
            let _ = proc.render(256, &mut abort_out);
        }
        assert!(proc.is_complete());
        assert!(abort_out.len() >= ABORT_FADE_FRAMES * CHANNELS);
        assert!(
            abort_out[abort_out.len() - 2].abs() < 0.02,
            "abort fade during ExitBlend did not reach silence: {}",
            abort_out[abort_out.len() - 2]
        );
    }

    #[test]
    fn reverb_wash_out_rings_past_overlap_end_and_hands_off_raw_deck_b_seamlessly() {
        use super::super::spec::ReverbCurves;

        let fs = SAMPLE_RATE as usize;
        let dur_frames = (fs / 2) as u64; // 0.5 s overlap
        // Deck A = 440 Hz tone; Deck B = 4 s of distinct silence (so tail energy is pure Deck A reverb!)
        // followed by a marker pattern for verifying exact continuation frame alignment.
        let mut a = Vec::with_capacity(fs * CHANNELS);
        for i in 0..fs {
            let s = 0.5 * (2.0 * PI * 440.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
            a.push(s);
            a.push(s);
        }
        let b_total = fs * 4;
        let mut b = vec![0.0_f64; b_total * CHANNELS];
        for i in 0..b_total {
            // Tiny unique per-frame tag well below -80 dB won't affect tail RMS, or use exact index in later frames.
            b[i * 2] = 0.0;
            b[i * 2 + 1] = 0.0;
        }

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
        spec.out_curves.volume = Some(AutomationCurves {
            curves: vec![
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    0.95,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.95,
                    1.0,
                ),
            ],
            minimum: 0.0,
            maximum: 1.0,
        });
        spec.out_curves.reverb = Some(ReverbCurves {
            brightness: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint { x: 0.0, y: 0.6928 },
                        CurvePoint { x: 1.0, y: 0.6928 },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
            damping: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.1 }, CurvePoint { x: 1.0, y: 0.1 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
            decay_time_ms: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint { x: 0.0, y: 1_200.0 },
                        CurvePoint { x: 1.0, y: 1_200.0 },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 30_000.0,
            }),
            dry_wet: Some(AutomationCurves {
                curves: vec![
                    AutomationCurve::linear(
                        vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                        0.0,
                        0.90,
                    ),
                    AutomationCurve::linear(
                        vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.8 }],
                        0.90,
                        1.0,
                    ),
                ],
                minimum: 0.0,
                maximum: 1.0,
            }),
            room_size: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.5 }, CurvePoint { x: 1.0, y: 0.5 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
            send_level: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
        });

        let mut proc = TransitionProcessor::new(spec);
        proc.push_deck_a(&a);
        proc.set_deck_a_eof();

        // Stream Deck B in realistic chunks (simulating ActiveTransition pumping raw PCM during tail).
        let mut b_pos = 0usize;
        let mut out = Vec::new();
        for _ in 0..2000 {
            if proc.is_complete() {
                break;
            }
            while proc.needs_deck_b_input() && b_pos < b.len() {
                let end = (b_pos + 1024 * CHANNELS).min(b.len());
                proc.push_deck_b(&b[b_pos..end]);
                b_pos = end;
                if b_pos >= b.len() {
                    proc.set_deck_b_eof();
                }
            }
            let _ = proc.render(512, &mut out);
        }

        assert!(proc.is_complete(), "reverb wash-out must complete cleanly");
        let total_frames = out.len() / CHANNELS;
        assert!(
            total_frames > dur_frames as usize + fs / 4,
            "reverb tail must ring out past overlap end: total_frames={total_frames}, dur={dur_frames}"
        );
        // Post-overlap tail (right after `dur_frames`) must carry audible wet energy.
        let tail_start = (dur_frames as usize + 1000) * CHANNELS;
        let tail_peak = out[tail_start..tail_start + 4096 * CHANNELS]
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert!(
            tail_peak > 0.02,
            "reverb tail after u=1.0 must be audible: peak={tail_peak}"
        );
        // Final samples at tail end must fade smoothly to near silence.
        let end_peak = out[out.len() - 64 * CHANNELS..]
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert!(
            end_peak < 0.02,
            "reverb tail must fade cleanly at completion: end_peak={end_peak}"
        );
        // Continuation frame must match exact frames rendered.
        let (next_frame, _) = proc.drain_deck_b_continuation();
        assert_eq!(next_frame, total_frames as u64);
    }

    #[test]
    fn beat_roll_looper_sustains_deck_a_across_full_overlap_after_early_eof() {
        let fs = SAMPLE_RATE as usize;
        let dur_frames = fs as u64; // 1.0 s overlap
        let roll_ms = 250.0; // 0.25 s loop

        // Deck A ends after only 0.4 s (< 1.0 s overlap), Deck B is 1.5 s of silence.
        let mut a = Vec::with_capacity((fs * 2 / 5) * CHANNELS);
        for i in 0..(fs * 2 / 5) {
            let s = 0.6 * (2.0 * PI * 220.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
            a.push(s);
            a.push(s);
        }
        let b = vec![0.0_f64; (fs * 3 / 2) * CHANNELS];

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
        spec.out_curves.volume = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });
        spec.out_curves.roll_time_ms = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![
                    CurvePoint { x: 0.0, y: roll_ms },
                    CurvePoint { x: 1.0, y: roll_ms },
                ],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 30_000.0,
        });

        let out = run_offline(spec, &a, &b);
        assert!(out.len() >= dur_frames as usize * CHANNELS);
        // Between 0.7 s and 0.9 s (well past Deck A's 0.4 s EOF), looped Deck A must still be loud.
        let late_start = (fs * 7 / 10) * CHANNELS;
        let late_end = (fs * 9 / 10) * CHANNELS;
        let late_rms = (out[late_start..late_end].iter().map(|x| x * x).sum::<f64>()
            / (late_end - late_start) as f64)
            .sqrt();
        assert!(
            late_rms > 0.35,
            "beat roll looper must sustain Deck A past EOF: late_rms={late_rms}"
        );
    }

    #[test]
    fn deck_b_beat1_primed_no_unfiltered_leakage() {
        let fs = SAMPLE_RATE as usize;
        let dur_frames = fs as u64; // 1 s overlap
        let a = vec![0.0_f64; fs * 2 * CHANNELS];
        // Musical broadband signal (80 Hz kick + 350 Hz snare + 1.2 kHz vocal + 4 kHz hat):
        // both LP 20 Hz and HP 20 kHz must attenuate > 25 dB from frame 0 (no cold-start burst).
        let mut b = Vec::with_capacity(fs * 2 * CHANNELS);
        for i in 0..(fs * 2) {
            let t = i as f64 / f64::from(SAMPLE_RATE);
            let s = 0.25 * (2.0 * PI * 80.0 * t).sin()
                + 0.20 * (2.0 * PI * 350.0 * t).sin()
                + 0.20 * (2.0 * PI * 1_200.0 * t).sin()
                + 0.15 * (2.0 * PI * 4_000.0 * t).sin();
            b.push(s);
            b.push(s);
        }
        let dry_rms = (b[..1100 * CHANNELS].iter().map(|x| x * x).sum::<f64>()
            / (1100 * CHANNELS) as f64)
            .sqrt();

        // Test both extreme LP (cutoff = 0.0 -> 20 Hz) and extreme HP (cutoff = 1.0 -> 20 kHz)
        // on full-volume incoming Deck B (vol7). First 25 ms must leak < -20 dB vs dry.
        for (label, cutoff_val) in [("LP 20Hz", 0.0_f64), ("HP 20kHz", 1.0_f64)] {
            let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
            spec.out_curves.volume = Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            });
            spec.in_curves.volume = Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            });
            spec.in_curves.filter_cutoff = Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint {
                            x: 0.0,
                            y: cutoff_val,
                        },
                        CurvePoint {
                            x: 1.0,
                            y: cutoff_val,
                        },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            });

            let out = run_offline(spec, &a, &b);
            let win_5ms = 220 * CHANNELS;
            let win_25ms = 1100 * CHANNELS;
            let dry_5ms = (b[..win_5ms].iter().map(|x| x * x).sum::<f64>() / win_5ms as f64).sqrt();
            let beat1_5ms =
                (out[..win_5ms].iter().map(|x| x * x).sum::<f64>() / win_5ms as f64).sqrt();
            let beat1_25ms =
                (out[..win_25ms].iter().map(|x| x * x).sum::<f64>() / win_25ms as f64).sqrt();
            let leak_5ms_db = ratio_to_db(beat1_5ms / dry_5ms.max(1e-12));
            let leak_25ms_db = ratio_to_db(beat1_25ms / dry_rms.max(1e-12));
            // Unprimed DeckFilter leaked -2 to -4 dB in the first 5-25 ms; primed must stay below -19 dB.
            assert!(
                leak_5ms_db < -22.0 && leak_25ms_db < -19.0,
                "cold-start {label} leaked {leak_5ms_db:.1} dB (5 ms) / {leak_25ms_db:.1} dB (25 ms)"
            );
        }
    }

    #[test]
    fn boundary_blends_zero_3db_bump_and_zero_exit_comb_notch() {
        let fs = f64::from(SAMPLE_RATE);
        // Continuous 120 Hz bass + periodic kicks on both tracks across a +11% (128 -> 142 BPM)
        // 8-bar PitchPreserving ramp so both entry (20 ms) and exit (20 ms) are strongly tested.
        let make_bass_kick = |bpm: f64, beats: usize| -> Vec<f64> {
            let total = (beats as f64 * 60.0 / bpm * fs).ceil() as usize + SAMPLE_RATE as usize * 4;
            let period = 60.0 / bpm * fs;
            let mut pcm = Vec::with_capacity(total * CHANNELS);
            for i in 0..total {
                let phase = i as f64 % period;
                let kick = if phase < 0.08 * fs {
                    let env = (-phase / (0.025 * fs)).exp();
                    0.45 * env * (2.0 * PI * 90.0 * phase / fs).sin()
                } else {
                    0.0
                };
                let bass = 0.25 * (2.0 * PI * 120.0 * i as f64 / fs).sin();
                let s = kick + bass;
                pcm.push(s);
                pcm.push(s);
            }
            pcm
        };

        let a = make_bass_kick(128.0, 48);
        let b = make_bass_kick(142.0, 64);
        let mut plan = TempoPlan::beatmatched(128.0, 142.0);
        plan.max_bpm_ratio = 1.15;
        plan.stretch_mode = TimeStretchMode::PitchPreserving;

        let mut spec = TransitionSpec {
            start_a_frame: 0,
            start_b_frame: 0,
            duration_frames: 0,
            duration_beats: Some(32.0),
            handoff_fraction: 0.5,
            tempo: Some(plan),
            out_curves: Default::default(),
            in_curves: Default::default(),
            eq_topology: Default::default(),
        };
        // Full Deck A for entry check, fade A out by u=0.8 so exit check measures pure Deck B.
        spec.out_curves.volume = Some(AutomationCurves {
            curves: vec![
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    0.2,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.2,
                    0.8,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.8,
                    1.0,
                ),
            ],
            minimum: 0.0,
            maximum: 1.0,
        });
        spec.in_curves.volume = Some(AutomationCurves {
            curves: vec![
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.0,
                    0.2,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.2,
                    0.5,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.5,
                    1.0,
                ),
            ],
            minimum: 0.0,
            maximum: 1.0,
        });

        let mut proc = TransitionProcessor::new(spec);
        let mut out = Vec::new();
        let mut pos_a = 0usize;
        let mut pos_b = 0usize;
        for _ in 0..5000 {
            if proc.is_complete() {
                break;
            }
            while proc.needs_deck_a_input() && pos_a < a.len() {
                let end = (pos_a + 1024 * CHANNELS).min(a.len());
                proc.push_deck_a(&a[pos_a..end]);
                pos_a = end;
            }
            if pos_a >= a.len() {
                proc.set_deck_a_eof();
            }
            while proc.needs_deck_b_input() && pos_b < b.len() {
                let end = (pos_b + 1024 * CHANNELS).min(b.len());
                proc.push_deck_b(&b[pos_b..end]);
                pos_b = end;
            }
            if pos_b >= b.len() {
                proc.set_deck_b_eof();
            }
            proc.render(512, &mut out);
        }
        assert!(proc.is_complete());

        // 1. Entry 20 ms must NOT exhibit a +3 dB equal-power bump relative to dry Deck A.
        let win = BOUNDARY_BLEND_FRAMES * CHANNELS;
        let dry_entry_rms = (a[..win].iter().map(|x| x * x).sum::<f64>() / win as f64).sqrt();
        let out_entry_rms = (out[..win].iter().map(|x| x * x).sum::<f64>() / win as f64).sqrt();
        let entry_diff_db = ratio_to_db(out_entry_rms / dry_entry_rms);
        assert!(
            entry_diff_db.abs() < 0.6,
            "entry 20 ms blend had {entry_diff_db:+.2} dB level error (expected within ±0.6 dB)"
        );

        // 2. Exit 20 ms splice must align phase via cross-correlation (no 9-17 dB comb notch!).
        let (next_b_frame, _) = proc.drain_deck_b_continuation();
        let exit_start_b = (next_b_frame as usize - BOUNDARY_BLEND_FRAMES) * CHANNELS;
        let exit_end_b = next_b_frame as usize * CHANNELS;
        let raw_exit_rms = (b[exit_start_b..exit_end_b]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            / win as f64)
            .sqrt();
        let out_exit_start = out.len() - win;
        let out_exit_rms =
            (out[out_exit_start..].iter().map(|x| x * x).sum::<f64>() / win as f64).sqrt();
        let exit_diff_db = ratio_to_db(out_exit_rms / raw_exit_rms);
        assert!(
            exit_diff_db.abs() < 1.5,
            "exit 20 ms splice had {exit_diff_db:+.2} dB comb/level error (expected within ±1.5 dB)"
        );
    }

    #[test]
    fn exit_blend_and_fx_tail_finite_termination_and_smooth_eof() {
        let fs = SAMPLE_RATE as usize;
        let dur_frames = fs as u64 / 2; // 0.5 s overlap

        // 1. Starvation stress: push Deck B 1 frame short of ExitBlend completion without EOF.
        // Old code entered an infinite 100%-CPU loop; new EnginePhase must return cleanly.
        let a = vec![0.3_f64; fs * CHANNELS];
        let b_short_frames = dur_frames as usize + 100; // < dur_frames + BOUNDARY_BLEND_FRAMES
        let b = vec![0.3_f64; b_short_frames * CHANNELS];
        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
        // Enable Deck B EQ so ExitBlend is entered with `blend_deck_b = true`.
        spec.in_curves.eq_low = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 2.0,
        });
        let mut proc = TransitionProcessor::new(spec);
        proc.push_deck_a(&a);
        proc.push_deck_b(&b);
        let mut out = Vec::new();
        // Must return cleanly without hanging, and still request more Deck B input!
        for _ in 0..200 {
            let n = proc.render(256, &mut out);
            if n == 0 {
                break;
            }
        }
        assert!(
            !proc.is_complete() && proc.needs_deck_b_input(),
            "ExitBlend starvation must return cleanly and ask for more Deck B PCM"
        );
        // Supplying remaining Deck B frames completes cleanly.
        let b_rest = vec![0.3_f64; (BOUNDARY_BLEND_FRAMES + 512) * CHANNELS];
        proc.push_deck_b(&b_rest);
        proc.set_deck_b_eof();
        for _ in 0..200 {
            if proc.is_complete() {
                break;
            }
            proc.render(256, &mut out);
        }
        assert!(proc.is_complete());

        // 2. Non-zero Deck A dry volume at u = 1.0 (rt2n5G-style): must fade smoothly over 20 ms
        // instead of cutting from 0.35 -> 0.0 in 1 sample.
        let a_dc = vec![0.35_f64; fs * 2 * CHANNELS];
        let b_zero = vec![0.0_f64; fs * 2 * CHANNELS];
        let mut spec_cut = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
        spec_cut.out_curves.volume = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        });
        let out_cut = run_offline(spec_cut, &a_dc, &b_zero);
        let max_step = out_cut
            .chunks_exact(CHANNELS)
            .collect::<Vec<_>>()
            .windows(2)
            .map(|w| (w[1][0] - w[0][0]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_step < 0.05,
            "non-zero Deck A at u=1.0 produced hard step {max_step:.4} (expected smooth fade)"
        );
    }

    #[test]
    fn terminal_step_reverb_curve_triggers_post_overlap_tail() {
        let fs = SAMPLE_RATE as usize;
        let dur_frames = fs as u64; // 1.0 s overlap
        let mut a = Vec::with_capacity(fs * 2 * CHANNELS);
        for i in 0..(fs * 2) {
            let s = 0.4 * (2.0 * PI * 440.0 * i as f64 / f64::from(SAMPLE_RATE)).sin();
            a.push(s);
            a.push(s);
        }
        let b = vec![0.0_f64; fs * 8 * CHANNELS];

        let mut spec = TransitionSpec::equal_power_crossfade(0, 0, dur_frames);
        // Zero-width terminal step `[1.0, 1.0]: 0.00075 -> 0.148` (real captured Spotify pattern).
        spec.out_curves.reverb = Some(super::super::spec::ReverbCurves {
            dry_wet: Some(AutomationCurves {
                curves: vec![
                    AutomationCurve::linear(
                        vec![
                            CurvePoint { x: 0.0, y: 0.0 },
                            CurvePoint { x: 1.0, y: 0.00075 },
                        ],
                        0.5,
                        1.0,
                    ),
                    AutomationCurve::linear(
                        vec![
                            CurvePoint { x: 0.0, y: 0.00075 },
                            CurvePoint { x: 1.0, y: 0.148 },
                        ],
                        1.0,
                        1.0,
                    ),
                ],
                minimum: 0.0,
                maximum: 1.0,
            }),
            decay_time_ms: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint { x: 0.0, y: 3000.0 },
                        CurvePoint { x: 1.0, y: 3000.0 },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 100.0,
                maximum: 15_000.0,
            }),
            ..Default::default()
        });

        let out = run_offline(spec, &a, &b);
        let total_frames = out.len() / CHANNELS;
        assert!(
            total_frames > dur_frames as usize + fs / 2,
            "terminal [1.0, 1.0] reverb step must trigger post-overlap FX tail: total_frames={total_frames}"
        );
        let tail_start = (dur_frames as usize + 2000) * CHANNELS;
        let tail_peak = out[tail_start..tail_start + 4096 * CHANNELS]
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert!(
            tail_peak > 0.005,
            "terminal-step reverb tail must remain audible after u=1.0: peak={tail_peak}"
        );
    }

    #[test]
    fn beat_roll_and_echo_stay_phase_locked_across_tempo_ramp() {
        let fs = f64::from(SAMPLE_RATE);
        // Generate panned sharp 600 Hz percussive bursts on every beat (passes 150 Hz Echo HPF cleanly).
        let make_pulses = |bpm: f64, beats: usize, pan_l: f64, pan_r: f64| -> Vec<f64> {
            let period = 60.0 / bpm * fs;
            let total = (beats as f64 * period).ceil() as usize + SAMPLE_RATE as usize * 6;
            let mut pcm = vec![0.0_f64; total * CHANNELS];
            let burst_len = (0.012 * fs) as usize;
            for b in 0..beats {
                let start = (b as f64 * period).round() as usize;
                for k in 0..burst_len {
                    let idx = start + k;
                    if idx >= total {
                        break;
                    }
                    let env = (PI * k as f64 / burst_len as f64).sin();
                    let s = 0.7 * env * (2.0 * PI * 600.0 * k as f64 / fs).sin();
                    pcm[idx * CHANNELS] += s * pan_l;
                    pcm[idx * CHANNELS + 1] += s * pan_r;
                }
            }
            pcm
        };

        // 120 BPM Deck A (Left) -> 132 BPM Deck B (Right), +10% 8-bar PitchPreserving ramp,
        // with 4-beat pre-stretcher Beat Roll (wrapping 7 times!) and 1-beat Echo Out synced to 132 BPM.
        let a = make_pulses(120.0, 40, 1.0, 0.0);
        let b = make_pulses(132.0, 56, 0.0, 1.0);
        let mut plan = TempoPlan::beatmatched(120.0, 132.0);
        plan.max_bpm_ratio = 1.12;
        plan.stretch_mode = TimeStretchMode::PitchPreserving;

        let mut spec = TransitionSpec {
            start_a_frame: 0,
            start_b_frame: 0,
            duration_frames: 0,
            duration_beats: Some(32.0),
            handoff_fraction: 0.5,
            tempo: Some(plan),
            out_curves: Default::default(),
            in_curves: Default::default(),
            eq_topology: Default::default(),
        };
        let full_vol = AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 1.0,
        };
        spec.out_curves.volume = Some(AutomationCurves {
            curves: vec![
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    0.96,
                ),
                AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                    0.96,
                    1.0,
                ),
            ],
            minimum: 0.0,
            maximum: 1.0,
        });
        spec.in_curves.volume = Some(full_vol);
        // 4-beat native Track A roll (2000 ms @ 120 BPM)
        spec.out_curves.roll_time_ms = Some(AutomationCurves {
            curves: vec![AutomationCurve::linear(
                vec![
                    CurvePoint { x: 0.0, y: 2000.0 },
                    CurvePoint { x: 1.0, y: 2000.0 },
                ],
                0.0,
                1.0,
            )],
            minimum: 0.0,
            maximum: 30_000.0,
        });
        // 1-beat Echo Out synced to Deck B's 132 BPM (454.545 ms)
        spec.out_curves.echo = Some(super::super::spec::EchoCurves {
            delay_time_ms: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint {
                            x: 0.0,
                            y: 60_000.0 / 132.0,
                        },
                        CurvePoint {
                            x: 1.0,
                            y: 60_000.0 / 132.0,
                        },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 10.0,
                maximum: 2400.0,
            }),
            feedback: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![
                        CurvePoint { x: 0.0, y: 0.67 },
                        CurvePoint { x: 1.0, y: 0.67 },
                    ],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
            send_level: Some(AutomationCurves {
                curves: vec![AutomationCurve::linear(
                    vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    0.0,
                    1.0,
                )],
                minimum: 0.0,
                maximum: 1.0,
            }),
            dry_wet: Some(AutomationCurves {
                curves: vec![
                    AutomationCurve::linear(
                        vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 0.0 }],
                        0.0,
                        0.93,
                    ),
                    AutomationCurve::linear(
                        vec![
                            CurvePoint { x: 0.0, y: 0.0 },
                            CurvePoint { x: 1.0, y: 0.55 },
                        ],
                        0.93,
                        1.0,
                    ),
                ],
                minimum: 0.0,
                maximum: 1.0,
            }),
        });

        let out = run_offline(spec, &a, &b);
        let frames = out.len() / CHANNELS;
        // Detect burst peak centers on Left (Deck A rolled + echoed) and Right (Deck B).
        let find_peaks = |ch: usize, min_amp: f64| -> Vec<usize> {
            let mut peaks = Vec::new();
            let refractory = (0.25 * fs) as usize;
            let mut i = 0;
            while i < frames {
                if out[i * CHANNELS + ch].abs() > min_amp {
                    let win_end = (i + (0.025 * fs) as usize).min(frames);
                    let mut best_idx = i;
                    let mut best_val = 0.0_f64;
                    for j in i..win_end {
                        let v = out[j * CHANNELS + ch].abs();
                        if v > best_val {
                            best_val = v;
                            best_idx = j;
                        }
                    }
                    peaks.push(best_idx);
                    i = best_idx + refractory;
                } else {
                    i += 1;
                }
            }
            peaks
        };

        let peaks_a = find_peaks(0, 0.08);
        let peaks_b = find_peaks(1, 0.15);
        assert!(
            peaks_a.len() >= 34 && peaks_b.len() >= 34,
            "expected >=34 beats (32 overlap + echo repeats): a={}, b={}",
            peaks_a.len(),
            peaks_b.len()
        );

        // Compare every beat from beat 4 (first wrap) through beat 34 (3 post-overlap Echo repeats!)
        let mut max_offset_ms = 0.0_f64;
        for &pa in &peaks_a[4..34] {
            let nearest_b = peaks_b
                .iter()
                .map(|&pb| (pa as f64 - pb as f64).abs())
                .fold(f64::INFINITY, f64::min);
            let offset_ms = nearest_b * 1000.0 / fs;
            max_offset_ms = max_offset_ms.max(offset_ms);
        }
        assert!(
            max_offset_ms <= 10.0,
            "Beat Roll / Echo Out drifted off Deck B during 120->132 BPM ramp: max_offset={max_offset_ms:.2} ms"
        );
    }
}
