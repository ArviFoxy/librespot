//! Beat-coordinate timing, octave-folded BPM matching, and beat-grid mapping.

use super::spec::{BeatGrid, TempoPlan};
use crate::SAMPLE_RATE;

/// Fold `bpm_b` by powers of 2 (`0.5x`, `1x`, `2x`) to minimize relative tempo
/// difference against `bpm_a` (handles half-time / double-time BPM estimates).
pub fn fold_bpm_octave(bpm_a: f64, bpm_b: f64) -> f64 {
    if bpm_a <= 0.0 || bpm_b <= 0.0 {
        return bpm_b;
    }
    let candidates = [bpm_b * 0.5, bpm_b, bpm_b * 2.0];
    candidates
        .into_iter()
        .min_by(|&x, &y| {
            let rx = (x / bpm_a).ln().abs();
            let ry = (y / bpm_a).ln().abs();
            rx.total_cmp(&ry)
        })
        .unwrap_or(bpm_b)
}

/// Shared beat-coordinate clock spanning `b in [0, total_beats]`.
///
/// Advances both decks along a DJ-style 3-segment analytical tempo trajectory `bpm(b)`:
/// 1. Holds `bpm_a` (`r_a = 1.0`) while outgoing Deck A owns the groove.
/// 2. Glides smoothly from `bpm_a` to `bpm_b_effective` across the midpoint swap.
/// 3. Settles at `bpm_b_effective` (`r_b = 1.0`) before the exit splice so Deck B's
///    natural groove is rock-solid prior to handoff.
#[derive(Debug, Clone)]
pub struct BeatClock {
    pub bpm_a: f64,
    pub bpm_b_effective: f64,
    pub total_beats: f64,
    pub beat_pos: f64,
    pub beatmatched: bool,
    pub start_a_sec: f64,
    pub start_b_sec: f64,
    pub beats_a: Option<BeatGrid>,
    pub beats_b: Option<BeatGrid>,
    start_a_beat_idx: f64,
    start_b_beat_idx: f64,
    /// Octave factor mapping `beat_pos` (Track A's nominal octave) into each grid's native beat spacing (`0.5`, `1.0`, or `2.0`).
    grid_scale_a: f64,
    grid_scale_b: f64,
    /// Normalized progress `[ramp_start_u, ramp_end_u]` over which the tempo glides from
    /// `bpm_a` to `bpm_b_effective`.
    ramp_start_u: f64,
    ramp_end_u: f64,
    /// Upper clamp bound on per-deck playback ratio derived from `TempoPlan::max_bpm_ratio`.
    ratio_clamp_max: f64,
}

impl BeatClock {
    fn compute_grid_scale(
        reference_bpm: f64,
        grid: &BeatGrid,
        start_idx: f64,
        span_beats: f64,
    ) -> f64 {
        let Some(raw_bpm) = grid_median_bpm_span(grid, start_idx, span_beats.max(8.0)) else {
            return 1.0;
        };
        let ratio = raw_bpm / reference_bpm;
        if (ratio - 0.5).abs() < 0.15 {
            0.5
        } else if (ratio - 2.0).abs() < 0.35 {
            2.0
        } else {
            1.0
        }
    }

    fn ramp_bounds(can_beatmatch: bool, bpm_a: f64, bpm_b: f64, total_beats: f64) -> (f64, f64) {
        if !can_beatmatch || (bpm_b - bpm_a).abs() < 1e-6 {
            (0.0, 1.0)
        } else if total_beats >= 14.0 {
            // 4/8/16-bar DJ blend: hold Deck A at bit-exact 1.0x while it leads, glide
            // smoothly across the swap, and settle Deck B at native 1.0x for the final 10%.
            (0.35, 0.90)
        } else {
            // Short 2-bar blend: keep ramp rate gentle while still entering and exiting at 1.0x.
            (0.05, 0.95)
        }
    }

    fn sec_per_beat(bpm_a: f64, bpm_b: f64, ramp_start_u: f64, ramp_end_u: f64) -> f64 {
        let s1 = ramp_start_u * (60.0 / bpm_a);
        let ramp_u = (ramp_end_u - ramp_start_u).max(0.0);
        let s2 = if (bpm_b - bpm_a).abs() < 1e-6 {
            ramp_u * (60.0 / bpm_a)
        } else {
            ramp_u * 60.0 * (bpm_b / bpm_a).ln() / (bpm_b - bpm_a)
        };
        let s3 = (1.0 - ramp_end_u) * (60.0 / bpm_b);
        s1 + s2 + s3
    }

    pub fn new(
        start_a_frame: u64,
        start_b_frame: u64,
        duration_frames: u64,
        duration_beats: Option<f64>,
        tempo: Option<&TempoPlan>,
    ) -> Self {
        let fs = f64::from(SAMPLE_RATE);
        let start_a_sec = start_a_frame as f64 / fs;
        let start_b_sec = start_b_frame as f64 / fs;

        let Some(plan) = tempo else {
            let dur_sec = (duration_frames as f64 / fs).max(1e-6);
            return Self {
                bpm_a: 60.0,
                bpm_b_effective: 60.0,
                total_beats: dur_sec,
                beat_pos: 0.0,
                beatmatched: false,
                start_a_sec,
                start_b_sec,
                beats_a: None,
                beats_b: None,
                start_a_beat_idx: start_a_sec,
                start_b_beat_idx: start_b_sec,
                grid_scale_a: 1.0,
                grid_scale_b: 1.0,
                ramp_start_u: 0.0,
                ramp_end_u: 1.0,
                ratio_clamp_max: 1.25,
            };
        };

        let bpm_a = if plan.bpm_a > 20.0 { plan.bpm_a } else { 120.0 };
        let folded_b = fold_bpm_octave(bpm_a, if plan.bpm_b > 20.0 { plan.bpm_b } else { bpm_a });
        let max_bpm_ratio = plan.max_bpm_ratio.max(1.0);
        let ratio = (folded_b / bpm_a).max(bpm_a / folded_b);
        let can_beatmatch = plan.beatmatched && ratio <= max_bpm_ratio;

        let effective_b = if can_beatmatch { folded_b } else { bpm_a };

        let (total_beats, ramp_start_u, ramp_end_u) =
            if let Some(b) = duration_beats.filter(|&b| b > 0.0) {
                let (u0, u1) = Self::ramp_bounds(can_beatmatch, bpm_a, effective_b, b);
                (b, u0, u1)
            } else {
                let dur_sec = (duration_frames as f64 / fs).max(1e-6);
                let approx_beats = dur_sec * (0.5 * (bpm_a + effective_b)) / 60.0;
                let (u0, u1) = Self::ramp_bounds(can_beatmatch, bpm_a, effective_b, approx_beats);
                let spb = Self::sec_per_beat(bpm_a, effective_b, u0, u1);
                (dur_sec / spb, u0, u1)
            };
        let total_beats = total_beats.max(1e-6);

        let start_a_beat_idx = plan
            .beats_a
            .as_ref()
            .and_then(|g| grid_time_to_beat_index(g, start_a_sec))
            .unwrap_or(0.0);
        let start_b_beat_idx = plan
            .beats_b
            .as_ref()
            .and_then(|g| grid_time_to_beat_index(g, start_b_sec))
            .unwrap_or(0.0);
        let grid_scale_a = plan
            .beats_a
            .as_ref()
            .map(|g| Self::compute_grid_scale(bpm_a, g, start_a_beat_idx, total_beats))
            .unwrap_or(1.0);
        let grid_scale_b = plan
            .beats_b
            .as_ref()
            .map(|g| Self::compute_grid_scale(bpm_a, g, start_b_beat_idx, total_beats))
            .unwrap_or(1.0);
        // Allow ~5% headroom above `max_bpm_ratio` for subtle live-drummer deviations while
        // preventing corrupt grids from ever producing extreme pitch excursions.
        let ratio_clamp_max = (max_bpm_ratio * 1.05).clamp(1.15, 1.5);

        Self {
            bpm_a,
            bpm_b_effective: effective_b,
            total_beats,
            beat_pos: 0.0,
            beatmatched: can_beatmatch,
            start_a_sec,
            start_b_sec,
            beats_a: plan.beats_a.clone(),
            beats_b: plan.beats_b.clone(),
            start_a_beat_idx,
            start_b_beat_idx,
            grid_scale_a,
            grid_scale_b,
            ramp_start_u,
            ramp_end_u,
            ratio_clamp_max,
        }
    }

    /// Normalized transition progress `u in [0.0, 1.0]`.
    #[inline]
    pub fn progress(&self) -> f64 {
        (self.beat_pos / self.total_beats).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        self.beat_pos >= self.total_beats
    }

    /// Instantaneous target tempo (BPM) at normalized progress `u`.
    #[inline]
    pub fn target_bpm(&self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        if u <= self.ramp_start_u {
            self.bpm_a
        } else if u >= self.ramp_end_u {
            self.bpm_b_effective
        } else {
            let span = (self.ramp_end_u - self.ramp_start_u).max(1e-9);
            let s = (u - self.ramp_start_u) / span;
            self.bpm_a + s * (self.bpm_b_effective - self.bpm_a)
        }
    }

    /// Instantaneous local tempo (BPM) of track A at current beat offset `beat_pos`,
    /// folded to Track A's nominal octave.
    pub fn local_bpm_a(&self) -> f64 {
        if let Some(ref grid) = self.beats_a {
            let idx = self.start_a_beat_idx + self.beat_pos * self.grid_scale_a;
            if let Some(bpm) = grid_windowed_bpm(grid, idx, 6) {
                return fold_bpm_octave(self.bpm_a, bpm);
            }
        }
        self.bpm_a
    }

    /// Instantaneous local tempo (BPM) of track B at current beat offset `beat_pos`,
    /// folded to match track A's octave.
    pub fn local_bpm_b(&self) -> f64 {
        if let Some(ref grid) = self.beats_b {
            let idx = self.start_b_beat_idx + self.beat_pos * self.grid_scale_b;
            if let Some(bpm) = grid_windowed_bpm(grid, idx, 6) {
                return fold_bpm_octave(self.bpm_a, bpm);
            }
        }
        self.bpm_b_effective
    }

    /// Instantaneous playback tempo ratio `source_speed / output_speed` for Deck A and Deck B.
    ///
    /// A ratio `> 1.0` means the source is played faster than nominal; `< 1.0` means slower.
    #[inline]
    pub fn deck_ratios(&self) -> (f64, f64) {
        if !self.beatmatched {
            return (1.0, 1.0);
        }
        let target = self.target_bpm(self.progress());
        let lo = 1.0 / self.ratio_clamp_max;
        let hi = self.ratio_clamp_max;
        let r_a = (target / self.local_bpm_a()).clamp(lo, hi);
        let r_b = (target / self.local_bpm_b()).clamp(lo, hi);
        (r_a, r_b)
    }

    /// Expected exact source frame index in Track A and Track B at the current beat position.
    pub fn expected_source_frames(&self) -> (f64, f64) {
        let fs = f64::from(SAMPLE_RATE);
        let t_a = self
            .beats_a
            .as_ref()
            .and_then(|g| {
                grid_beat_index_to_time_smoothed(
                    g,
                    self.start_a_beat_idx + self.beat_pos * self.grid_scale_a,
                )
            })
            .unwrap_or_else(|| self.start_a_sec + self.beat_pos * 60.0 / self.bpm_a);
        let t_b = self
            .beats_b
            .as_ref()
            .and_then(|g| {
                grid_beat_index_to_time_smoothed(
                    g,
                    self.start_b_beat_idx + self.beat_pos * self.grid_scale_b,
                )
            })
            .unwrap_or_else(|| self.start_b_sec + self.beat_pos * 60.0 / self.bpm_b_effective);
        (t_a * fs, t_b * fs)
    }

    /// Advance the shared beat clock by `frames` output samples using exact analytical
    /// piecewise integration across the 3-segment tempo trajectory.
    #[inline]
    pub fn advance_frames(&mut self, frames: usize) {
        let mut rem_sec = frames as f64 / f64::from(SAMPLE_RATE);
        let b0 = self.ramp_start_u * self.total_beats;
        let b1 = self.ramp_end_u * self.total_beats;
        let b_ramp = (b1 - b0).max(0.0);
        let dbpm = self.bpm_b_effective - self.bpm_a;

        // Segment 1: constant `bpm_a` on `[0, b0)`.
        if rem_sec > 0.0 && self.beat_pos < b0 {
            let dt_to_b0 = (b0 - self.beat_pos) * 60.0 / self.bpm_a;
            if rem_sec <= dt_to_b0 {
                self.beat_pos += rem_sec * self.bpm_a / 60.0;
                return;
            }
            self.beat_pos = b0;
            rem_sec -= dt_to_b0;
        }

        // Segment 2: linear BPM ramp `bpm_a -> bpm_b_effective` on `[b0, b1)`.
        if rem_sec > 0.0 && self.beat_pos < b1 && b_ramp > 1e-9 {
            if dbpm.abs() < 1e-6 {
                let dt_to_b1 = (b1 - self.beat_pos) * 60.0 / self.bpm_a;
                if rem_sec <= dt_to_b1 {
                    self.beat_pos += rem_sec * self.bpm_a / 60.0;
                    return;
                }
                self.beat_pos = b1;
                rem_sec -= dt_to_b1;
            } else {
                let k = dbpm / b_ramp;
                let cur_bpm = self.bpm_a + k * (self.beat_pos - b0);
                let dt_to_b1 = 60.0 * (self.bpm_b_effective / cur_bpm).ln() / k;
                if rem_sec <= dt_to_b1 {
                    let next_bpm = cur_bpm * (k * rem_sec / 60.0).exp();
                    self.beat_pos = b0 + (next_bpm - self.bpm_a) / k;
                    return;
                }
                self.beat_pos = b1;
                rem_sec -= dt_to_b1;
            }
        }

        // Segment 3: constant `bpm_b_effective` on `[b1, total_beats]`.
        if rem_sec > 0.0 {
            self.beat_pos += rem_sec * self.bpm_b_effective / 60.0;
        }
    }

    /// Return `true` if either deck requires non-unity time-stretching across the
    /// overlap to keep beat phase error within `4 ms`.
    ///
    /// Same-BPM quantized transitions (e.g., `174.0 -> 174.0 BPM` DnB or `128.0 -> 128.0 BPM`
    /// house) return `false` so [`crate::mix::TransitionProcessor`] can bypass the spectral
    /// stretcher for bit-clean transients and lower CPU usage while keeping exact beat timing.
    pub fn needs_time_stretch(&self) -> bool {
        if !self.beatmatched {
            return false;
        }
        const MAX_PHASE_DRIFT_SEC: f64 = 0.004;
        let dur_sec = self.total_beats * 60.0 / self.bpm_a;
        let nominal_drift = ((self.bpm_b_effective / self.bpm_a) - 1.0).abs() * dur_sec;
        if nominal_drift > MAX_PHASE_DRIFT_SEC {
            return true;
        }

        for step in 1..=4 {
            let beat_offset = (step as f64 / 4.0) * self.total_beats;
            let expected_dt = beat_offset * 60.0 / self.bpm_a;
            let dt_a = self
                .beats_a
                .as_ref()
                .and_then(|g| {
                    grid_beat_index_to_time_smoothed(
                        g,
                        self.start_a_beat_idx + beat_offset * self.grid_scale_a,
                    )
                })
                .map(|t| t - self.start_a_sec)
                .unwrap_or(expected_dt);
            let dt_b = self
                .beats_b
                .as_ref()
                .and_then(|g| {
                    grid_beat_index_to_time_smoothed(
                        g,
                        self.start_b_beat_idx + beat_offset * self.grid_scale_b,
                    )
                })
                .map(|t| t - self.start_b_sec)
                .unwrap_or(beat_offset * 60.0 / self.bpm_b_effective);

            if (dt_a - expected_dt).abs() > MAX_PHASE_DRIFT_SEC
                || (dt_b - expected_dt).abs() > MAX_PHASE_DRIFT_SEC
                || (dt_a - dt_b).abs() > MAX_PHASE_DRIFT_SEC
            {
                return true;
            }
        }
        false
    }

    /// Analytical wall-clock duration in output frames for the 3-segment BPM trajectory.
    pub fn expected_output_frames(&self) -> u64 {
        let fs = f64::from(SAMPLE_RATE);
        let dur_sec = self.total_beats
            * Self::sec_per_beat(
                self.bpm_a,
                self.bpm_b_effective,
                self.ramp_start_u,
                self.ramp_end_u,
            );
        (dur_sec * fs).round().max(1.0) as u64
    }
}

/// Compute a robust inter-beat interval (seconds) at the start or end of a [`BeatGrid`]
/// purely from consecutive beat timestamps. Never reads `BeatMarker::duration_sec`, which
/// Spotify's `BEATS` extension leaves as `0.0`.
fn grid_edge_interval_sec(grid: &BeatGrid, at_start: bool) -> Option<f64> {
    let n = grid.beats.len();
    if n < 2 {
        return None;
    }
    let range = if at_start {
        0..(n - 1).min(4)
    } else {
        (n - 1).saturating_sub(4)..(n - 1)
    };
    let mut intervals: Vec<f64> = range
        .map(|i| grid.beats[i + 1].time_sec - grid.beats[i].time_sec)
        .filter(|&dt| dt > 0.1 && dt < 3.0)
        .collect();
    if !intervals.is_empty() {
        intervals.sort_by(f64::total_cmp);
        return Some(intervals[intervals.len() / 2]);
    }
    let fallback = if at_start {
        grid.beats[1].time_sec - grid.beats[0].time_sec
    } else {
        grid.beats[n - 1].time_sec - grid.beats[n - 2].time_sec
    };
    (fallback > 1e-4).then_some(fallback)
}

/// Evaluate a locally smoothed grid node timestamp at integer beat index `k` using a `±4`-beat
/// ordinary least-squares fit when residuals are small (`<= 15 ms`, eliminating 10 ms grid
/// quantization jitter while preserving genuine live-drummer swing).
fn smoothed_grid_node_time(grid: &BeatGrid, k: usize) -> f64 {
    let n = grid.beats.len();
    let raw_t = grid.beats[k].time_sec;
    if n < 5 {
        return raw_t;
    }
    let lo = k.saturating_sub(4);
    let hi = (k + 4).min(n - 1);
    let count = hi - lo + 1;
    if count < 5 {
        return raw_t;
    }

    // Check interval uniformity before smoothing so beat breaks or dropped beats aren't smeared.
    let mut dts: Vec<f64> = (lo..hi)
        .map(|i| grid.beats[i + 1].time_sec - grid.beats[i].time_sec)
        .filter(|&dt| dt > 0.1 && dt < 3.0)
        .collect();
    if dts.len() != hi - lo {
        return raw_t;
    }
    dts.sort_by(f64::total_cmp);
    let med = dts[dts.len() / 2];
    if dts.iter().any(|&dt| dt < 0.75 * med || dt > 1.35 * med) {
        return raw_t;
    }

    // Ordinary least squares for `t(i) = intercept + slope * (i - mean_i)`.
    let mean_i = 0.5 * (lo + hi) as f64;
    let mut sum_t = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_xt = 0.0;
    for (offset, beat) in grid.beats[lo..=hi].iter().enumerate() {
        let i = lo + offset;
        let x = i as f64 - mean_i;
        let t = beat.time_sec;
        sum_t += t;
        sum_xx += x * x;
        sum_xt += x * t;
    }
    if sum_xx <= 1e-12 {
        return raw_t;
    }
    let mean_t = sum_t / count as f64;
    let slope = sum_xt / sum_xx;

    // Only accept the fitted node if every beat in the window sits within 15 ms of the line.
    const MAX_LATTICE_RESIDUAL_SEC: f64 = 0.015;
    for (offset, beat) in grid.beats[lo..=hi].iter().enumerate() {
        let i = lo + offset;
        let pred = mean_t + slope * (i as f64 - mean_i);
        if (beat.time_sec - pred).abs() > MAX_LATTICE_RESIDUAL_SEC {
            return raw_t;
        }
    }
    mean_t + slope * (k as f64 - mean_i)
}

/// Convert a track timestamp (seconds) into a fractional beat index on `grid`, extrapolating
/// cleanly before `beats[0]` or past `beats[last]` using adjacent inter-beat intervals.
pub fn grid_time_to_beat_index(grid: &BeatGrid, time_sec: f64) -> Option<f64> {
    if grid.beats.len() < 2 {
        return None;
    }
    let last = grid.beats.len() - 1;
    let t0 = smoothed_grid_node_time(grid, 0);
    if time_sec <= t0 {
        let dt = grid_edge_interval_sec(grid, true)?;
        return Some((time_sec - t0) / dt);
    }
    let t_last = smoothed_grid_node_time(grid, last);
    if time_sec >= t_last {
        let dt = grid_edge_interval_sec(grid, false)?;
        return Some(last as f64 + (time_sec - t_last) / dt);
    }
    let idx = grid
        .beats
        .partition_point(|b| b.time_sec < time_sec)
        .clamp(1, last);
    // Refine index against smoothed node times if quantization shifted a boundary by <= 5 ms.
    let mut i0 = idx - 1;
    while i0 + 1 < last && smoothed_grid_node_time(grid, i0 + 1) <= time_sec {
        i0 += 1;
    }
    while i0 > 0 && smoothed_grid_node_time(grid, i0) > time_sec {
        i0 -= 1;
    }
    let s0 = smoothed_grid_node_time(grid, i0);
    let s1 = smoothed_grid_node_time(grid, i0 + 1);
    let span = (s1 - s0).max(1e-6);
    Some(i0 as f64 + ((time_sec - s0) / span).clamp(0.0, 1.0))
}

/// Convert a fractional beat index into a track timestamp (seconds) on `grid` using locally
/// smoothed grid nodes (eliminating 10 ms quantization jitter) and interval-based edge extrapolation.
pub fn grid_beat_index_to_time_smoothed(grid: &BeatGrid, beat_idx: f64) -> Option<f64> {
    if grid.beats.len() < 2 {
        return None;
    }
    if beat_idx <= 0.0 {
        let dt = grid_edge_interval_sec(grid, true)?;
        return Some(smoothed_grid_node_time(grid, 0) + beat_idx * dt);
    }
    let last = grid.beats.len() - 1;
    if beat_idx >= last as f64 {
        let dt = grid_edge_interval_sec(grid, false)?;
        return Some(smoothed_grid_node_time(grid, last) + (beat_idx - last as f64) * dt);
    }
    let i0 = beat_idx.floor() as usize;
    let frac = beat_idx - i0 as f64;
    let t0 = smoothed_grid_node_time(grid, i0);
    let t1 = smoothed_grid_node_time(grid, i0 + 1);
    Some(t0 + frac * (t1 - t0))
}

/// Estimate local BPM around `center_beat_idx` using a `±half_window`-beat OLS slope with
/// median fallback when the window contains dropped beats or tempo discontinuities.
pub fn grid_windowed_bpm(grid: &BeatGrid, center_beat_idx: f64, half_window: usize) -> Option<f64> {
    let n = grid.beats.len();
    if n < 2 {
        return None;
    }
    let center = (center_beat_idx.round() as isize).clamp(0, (n - 1) as isize) as usize;
    let hw = half_window.max(1);
    let mut lo = center.saturating_sub(hw);
    let mut hi = (center + hw).min(n - 1);
    // Keep a full window near grid edges when enough beats exist.
    let target_span = (2 * hw).min(n - 1);
    if hi - lo < target_span {
        if lo == 0 {
            hi = target_span;
        } else if hi == n - 1 {
            lo = (n - 1).saturating_sub(target_span);
        }
    }
    grid_bpm_for_index_range(grid, lo, hi)
}

/// Estimate robust median-checked BPM across `[start_idx, start_idx + span_beats]` on `grid`.
pub fn grid_median_bpm_span(grid: &BeatGrid, start_idx: f64, span_beats: f64) -> Option<f64> {
    let n = grid.beats.len();
    if n < 2 {
        return None;
    }
    let lo = (start_idx.floor() as isize).clamp(0, (n - 2) as isize) as usize;
    let hi = ((start_idx + span_beats.max(1.0)).ceil() as isize)
        .clamp((lo + 1) as isize, (n - 1) as isize) as usize;
    grid_bpm_for_index_range(grid, lo, hi)
}

/// Estimate robust local BPM over `[start_sec, end_sec]` on `grid` (shared by `TempoPlan` seeding).
pub fn grid_windowed_bpm_sec(grid: &BeatGrid, start_sec: f64, end_sec: f64) -> Option<f64> {
    if grid.beats.len() < 2 {
        return None;
    }
    let i_start = grid_time_to_beat_index(grid, start_sec)?;
    let i_end = grid_time_to_beat_index(grid, end_sec.max(start_sec))?;
    let span = (i_end - i_start).max(8.0);
    grid_median_bpm_span(grid, i_start, span)
}

fn grid_bpm_for_index_range(grid: &BeatGrid, lo: usize, hi: usize) -> Option<f64> {
    if hi <= lo || hi >= grid.beats.len() {
        return None;
    }
    let mut dts: Vec<f64> = (lo..hi)
        .map(|i| grid.beats[i + 1].time_sec - grid.beats[i].time_sec)
        .filter(|&dt| dt > 0.1 && dt < 3.0)
        .collect();
    if dts.is_empty() {
        return None;
    }
    dts.sort_by(f64::total_cmp);
    let med_dt = dts[dts.len() / 2];

    // If all consecutive intervals in `[lo, hi]` are uniform (no dropped beats or cuts),
    // compute the OLS slope to average out 10 ms quantization noise.
    let all_uniform = dts.len() == hi - lo
        && dts
            .iter()
            .all(|&dt| dt >= 0.75 * med_dt && dt <= 1.35 * med_dt);
    if all_uniform && hi - lo >= 2 {
        let mean_i = 0.5 * (lo + hi) as f64;
        let mut sum_xx = 0.0;
        let mut sum_xt = 0.0;
        for (offset, beat) in grid.beats[lo..=hi].iter().enumerate() {
            let x = (lo + offset) as f64 - mean_i;
            sum_xx += x * x;
            sum_xt += x * beat.time_sec;
        }
        let slope = sum_xt / sum_xx;
        if slope > 0.1 && slope < 3.0 {
            return Some(60.0 / slope);
        }
    }

    Some(60.0 / med_dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octave_folding_handles_half_and_double_time() {
        assert!((fold_bpm_octave(145.0, 74.0) - 148.0).abs() < 1e-9);
        assert!((fold_bpm_octave(75.0, 152.0) - 76.0).abs() < 1e-9);
        assert!((fold_bpm_octave(145.0, 150.0) - 150.0).abs() < 1e-9);
    }

    #[test]
    fn beat_clock_boundary_ratios_and_analytical_duration() {
        let plan = TempoPlan::beatmatched(145.0, 150.0);
        let mut clock = BeatClock::new(0, 0, 0, Some(32.0), Some(&plan));

        let (ra0, rb0) = clock.deck_ratios();
        assert!((ra0 - 1.0).abs() < 1e-9);
        assert!((rb0 - 145.0 / 150.0).abs() < 1e-9);

        let expected_frames = clock.expected_output_frames();
        let mut total_frames = 0u64;
        while !clock.is_complete() {
            clock.advance_frames(64);
            total_frames += 64;
        }
        // Within one block of analytical integral duration
        assert!(total_frames.abs_diff(expected_frames) <= 128);

        let (ra1, rb1) = clock.deck_ratios();
        assert!((ra1 - 150.0 / 145.0).abs() < 1e-6);
        assert!((rb1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn needs_time_stretch_bypasses_identity_bpm_and_catches_subtle_drift() {
        // Exact same BPM (174 -> 174 over 16 bars / 64 beats) needs zero stretching.
        let same = TempoPlan::beatmatched(174.0, 174.0);
        let clock_same = BeatClock::new(0, 0, 0, Some(64.0), Some(&same));
        assert!(!clock_same.needs_time_stretch());

        // Exact half-time octave match (174 -> 87) also needs zero stretching.
        let halftime = TempoPlan::beatmatched(174.0, 87.0);
        let clock_ht = BeatClock::new(0, 0, 0, Some(64.0), Some(&halftime));
        assert!(!clock_ht.needs_time_stretch());

        // Subtle 0.4 BPM mismatch over 22 s accumulates ~50 ms phase drift (> 4 ms) -> must stretch.
        let drift = TempoPlan::beatmatched(174.0, 174.4);
        let clock_drift = BeatClock::new(0, 0, 0, Some(64.0), Some(&drift));
        assert!(clock_drift.needs_time_stretch());

        // Tempo ramp (145 -> 150 BPM) -> must stretch.
        let ramp = TempoPlan::beatmatched(145.0, 150.0);
        let clock_ramp = BeatClock::new(0, 0, 0, Some(32.0), Some(&ramp));
        assert!(clock_ramp.needs_time_stretch());

        // Same nominal BPM with mid-transition live-drummer swing (20 ms offset) -> must stretch.
        let dt = 60.0 / 128.0;
        let beats_steady: Vec<super::super::spec::BeatMarker> = (0..40)
            .map(|i| super::super::spec::BeatMarker {
                time_sec: i as f64 * dt,
                duration_sec: dt,
                beat_in_bar: (i as u32 % 4) + 1,
                beat_confidence: 0.9,
                downbeat_confidence: 0.9,
            })
            .collect();
        let mut beats_swing = beats_steady.clone();
        for b in &mut beats_swing[8..24] {
            b.time_sec += 0.020; // 20 ms swing at midpoint
        }
        let mut live_plan = TempoPlan::beatmatched(128.0, 128.0);
        live_plan.beats_a = Some(BeatGrid {
            beats_per_bar: 4,
            beats: beats_steady,
        });
        live_plan.beats_b = Some(BeatGrid {
            beats_per_bar: 4,
            beats: beats_swing,
        });
        let clock_live = BeatClock::new(0, 0, 0, Some(32.0), Some(&live_plan));
        assert!(clock_live.needs_time_stretch());
    }

    #[test]
    fn octave_folded_beat_grids_keep_ratios_and_expected_frames_at_1x() {
        let make_grid = |bpm: f64, count: usize| BeatGrid {
            beats_per_bar: 4,
            beats: (0..count)
                .map(|i| super::super::spec::BeatMarker {
                    time_sec: i as f64 * 60.0 / bpm,
                    duration_sec: 60.0 / bpm,
                    beat_in_bar: (i as u32 % 4) + 1,
                    beat_confidence: 0.9,
                    downbeat_confidence: 0.9,
                })
                .collect(),
        };

        // 1. Track A at 174 BPM (174 BPM grid) -> Track B at 88 BPM half-time (88 BPM grid, folded 176 BPM).
        let mut plan = TempoPlan::beatmatched(174.0, 88.0);
        plan.beats_a = Some(make_grid(174.0, 80));
        plan.beats_b = Some(make_grid(88.0, 80));
        let mut clock = BeatClock::new(0, 0, 0, Some(32.0), Some(&plan));
        assert!(clock.needs_time_stretch());

        // Advance 16 beats (~5.5 s): ratios must stay near 1.0x (never 2.0x!), and expected
        // Track B frame must advance by ~5.45 s (~240k frames), never 2x (~10.9 s).
        clock.beat_pos = 16.0;
        let target_mid = clock.target_bpm(clock.progress());
        let (ra, rb) = clock.deck_ratios();
        assert!((ra - target_mid / 174.0).abs() < 1e-6, "ra={ra}");
        assert!((rb - target_mid / 176.0).abs() < 1e-6, "rb={rb}");
        let (fa, fb) = clock.expected_source_frames();
        let sec_a = fa / f64::from(SAMPLE_RATE);
        let sec_b = fb / f64::from(SAMPLE_RATE);
        assert!((sec_a - 16.0 * 60.0 / 174.0).abs() < 0.02, "sec_a={sec_a}");
        assert!((sec_b - 16.0 * 60.0 / 176.0).abs() < 0.02, "sec_b={sec_b}");

        // 2. Half-time Track A grid (87 BPM grid) with nominal 174 BPM must stay near 1.0x, never 2.0x.
        let mut plan_ht_a = TempoPlan::beatmatched(174.0, 174.0);
        plan_ht_a.beats_a = Some(make_grid(87.0, 80));
        plan_ht_a.beats_b = Some(make_grid(174.0, 80));
        let mut clock_ht_a = BeatClock::new(0, 0, 0, Some(32.0), Some(&plan_ht_a));
        clock_ht_a.beat_pos = 16.0;
        let (ra2, rb2) = clock_ht_a.deck_ratios();
        assert!((ra2 - 1.0).abs() < 1e-6, "half-time beats_a gave ra={ra2}");
        assert!((rb2 - 1.0).abs() < 1e-6, "rb={rb2}");
        let (fa2, _) = clock_ht_a.expected_source_frames();
        let sec_a2 = fa2 / f64::from(SAMPLE_RATE);
        assert!(
            (sec_a2 - 16.0 * 60.0 / 174.0).abs() < 0.02,
            "half-time beats_a drifted: sec_a2={sec_a2}"
        );
    }

    #[test]
    fn beat_clock_zero_duration_extrapolation_lattice_and_3seg_glide() {
        let fs = f64::from(SAMPLE_RATE);
        let dt_b = 60.0 / 128.0;

        // 1. Spotify BEATS grids omit `duration_sec` (all 0.0) and often start after t = 0.
        // Starting Track B at 0.0 s (96 ms before beats[0]) and running Track A 4 beats past
        // its last marker must extrapolate cleanly with < 5 ms error over 16 bars.
        let grid_a = BeatGrid {
            beats_per_bar: 4,
            beats: (0..28)
                .map(|i| super::super::spec::BeatMarker {
                    time_sec: i as f64 * dt_b,
                    duration_sec: 0.0,
                    beat_in_bar: (i as u32 % 4) + 1,
                    beat_confidence: 1.0,
                    downbeat_confidence: 1.0,
                })
                .collect(),
        };
        let grid_b = BeatGrid {
            beats_per_bar: 4,
            beats: (0..48)
                .map(|i| super::super::spec::BeatMarker {
                    time_sec: 0.096 + i as f64 * dt_b,
                    duration_sec: 0.0,
                    beat_in_bar: (i as u32 % 4) + 1,
                    beat_confidence: 1.0,
                    downbeat_confidence: 1.0,
                })
                .collect(),
        };
        let mut plan = TempoPlan::beatmatched(128.0, 128.0);
        plan.beats_a = Some(grid_a);
        plan.beats_b = Some(grid_b);
        let mut clock = BeatClock::new(0, 0, 0, Some(32.0), Some(&plan));
        for beat in [0.0, 1.0, 16.0, 31.0, 32.0] {
            clock.beat_pos = beat;
            let (fa, fb) = clock.expected_source_frames();
            let expected_sec = beat * dt_b;
            assert!(
                (fa / fs - expected_sec).abs() < 0.005,
                "Deck A tail extrapolation drifted at beat {beat}: got {:.4}s vs {:.4}s",
                fa / fs,
                expected_sec
            );
            assert!(
                (fb / fs - expected_sec).abs() < 0.005,
                "Deck B lead-in extrapolation drifted at beat {beat}: got {:.4}s vs {:.4}s",
                fb / fs,
                expected_sec
            );
        }

        // 2. 10 ms-quantized lattice grid must produce < 0.5% beat-to-beat ratio step (no warble).
        let dt_125 = 60.0 / 125.0; // 0.480 s -> alternates 0.48 / 0.47 / 0.49 on 10 ms lattice at 127 BPM
        let dt_127 = 60.0 / 127.0;
        let quantized_grid = BeatGrid {
            beats_per_bar: 4,
            beats: (0..64)
                .map(|i| super::super::spec::BeatMarker {
                    time_sec: (i as f64 * dt_127 * 100.0).round() / 100.0,
                    duration_sec: 0.0,
                    beat_in_bar: (i as u32 % 4) + 1,
                    beat_confidence: 1.0,
                    downbeat_confidence: 1.0,
                })
                .collect(),
        };
        let mut q_plan = TempoPlan::beatmatched(127.0, 127.0);
        q_plan.beats_a = Some(quantized_grid);
        let mut q_clock = BeatClock::new(0, 0, 0, Some(32.0), Some(&q_plan));
        let mut prev_r = q_clock.deck_ratios().0;
        for step in 1..=32 {
            q_clock.beat_pos = step as f64;
            let r = q_clock.deck_ratios().0;
            assert!(
                (r - prev_r).abs() < 0.005,
                "10 ms quantized grid caused ratio warble step {:.4} at beat {step}",
                (r - prev_r).abs()
            );
            prev_r = r;
        }

        // 3. Dropped beat at start index must NOT flip octave scale to 0.5x.
        let mut dropped_beats: Vec<super::super::spec::BeatMarker> = (0..40)
            .filter(|&i| i != 1) // Drop beat 1 -> first interval is 2x!
            .map(|i| super::super::spec::BeatMarker {
                time_sec: i as f64 * dt_125,
                duration_sec: 0.0,
                beat_in_bar: (i as u32 % 4) + 1,
                beat_confidence: 1.0,
                downbeat_confidence: 1.0,
            })
            .collect();
        dropped_beats[0].time_sec = 0.0;
        let mut drop_plan = TempoPlan::beatmatched(125.0, 125.0);
        drop_plan.beats_b = Some(BeatGrid {
            beats_per_bar: 4,
            beats: dropped_beats,
        });
        let drop_clock = BeatClock::new(0, 0, 0, Some(16.0), Some(&drop_plan));
        assert_eq!(drop_clock.grid_scale_b, 1.0);

        // 4. 3-segment DJ tempo glide: holds Deck A at exact 1.0x for u <= 0.35, glides smoothly
        // across [0.35, 0.90], and settles Deck B at exact 1.0x for u >= 0.90; exact analytical match.
        let glide_plan = TempoPlan::beatmatched(120.0, 132.0);
        let mut glide = BeatClock::new(0, 0, 0, Some(32.0), Some(&glide_plan));
        for &u in &[0.0, 0.15, 0.34] {
            glide.beat_pos = u * 32.0;
            assert!((glide.deck_ratios().0 - 1.0).abs() < 1e-9, "u={u}");
        }
        glide.beat_pos = 0.625 * 32.0; // midpoint of [0.35, 0.90]
        assert!((glide.target_bpm(0.625) - 126.0).abs() < 1e-9);
        for &u in &[0.90, 0.95, 1.0] {
            glide.beat_pos = u * 32.0;
            assert!((glide.deck_ratios().1 - 1.0).abs() < 1e-9, "u={u}");
        }
        glide.beat_pos = 0.0;
        let expected = glide.expected_output_frames();
        glide.advance_frames(expected as usize);
        assert!(
            (glide.beat_pos - 32.0).abs() < 1e-4,
            "3-seg analytical advance error: beat_pos={}",
            glide.beat_pos
        );
    }
}
