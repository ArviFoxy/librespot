//! Clean-room MIT automation curve presets and Spotify `Transition.preset` translation.
//!
//! Maps Spotify Mix numeric preset IDs, bar-scaled volume/EQ/filter style overrides, and
//! user-edited piecewise automation curve overrides onto [`crate::playback::mix::DeckCurves`].
//!
//! All built-in presets and styles emit Spotify's unified normalized `[0.0, 1.0]` curve domain:
//! - Volume: `[0.0, 1.0]` linear amplitude.
//! - EQ bands: `[0.0, 1.0]` bipolar (`0.0` = kill, `0.5` = 0 dB unity, `1.0` = +6 dB) with
//!   [`bipolar_eq_semantics`].
//! - Filter cutoff: `[0.0, 1.0]` bipolar (`[0.0, 0.49]` LP 20 Hz..20 kHz, `0.5` = bypass,
//!   `[0.51, 1.0]` HP 20 Hz..20 kHz), evaluated natively by `TransitionProcessor`.
//! - Filter resonance: `[0.0, 1.0]` bipolar (`0.5` = neutral Butterworth `Q = 1/sqrt(2)`) with
//!   [`bipolar_resonance_semantics`].

use crate::{
    playback::mix::{
        AutomationCurve, AutomationCurves, CurveInterpolation, CurvePoint, DeckCurves, EchoCurves,
        FilterMode, InterpolationSegment, ReverbCurves, SegmentEasing, SegmentInterpolation,
        SpecialCase, SpecialResult, SpecialRole, ValueMapping, ValueSemantics, ValueUnit,
    },
    protocol::transition::{
        AutomationCurves as ProtoCurves, EqCurveOverrides, FilterCurveOverrides, FxCurveOverrides,
        Preset, PresetType,
    },
};

/// Default musical bar count used when `duration_bars` is absent or `0` (non-beatmatched).
const DEFAULT_NON_BEATMATCHED_BARS: f64 = 2.0;

/// Default bar count used by bar-agnostic built-in preset helpers (e.g. Auto DJ / CLI).
const DEFAULT_BUILTIN_BARS: u32 = 8;

/// Fallback BPM used for beat-synced Echo/Roll timing when neither `Overlap` nor track analysis
/// provides a valid tempo.
const DEFAULT_FX_BPM: f64 = 120.0;

/// Upper bound in milliseconds for physical time-parameter curves (`echo_delay_time`, `reverb_decay_time`, `roll_time`).
const MAX_TIME_PARAM_MS: f64 = 30_000.0;

/// Well-known built-in clean-room Mix presets (used by Auto DJ and offline CLI tooling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinPreset {
    /// Preset 1 (`preset-simple-fade`): asymmetric S-curve fade + midpoint bass swap.
    SimpleFade,
    /// Preset 2 (`preset-eq-swap`): full overlap + progressive 3-band EQ swap.
    EqSwap,
    /// Midpoint sub-bass swap with full overlap (`vol=7, eq=4, flt=0`).
    BassSwap,
    /// Preset 3 (`preset-bass-swap`): full overlap + end-of-overlap sub-bass swap.
    BassSwapEnd,
    /// Preset 4 (`preset-bass-swap-filter-in`): slow-in/slow-out + bass swap + dual HP filter.
    BassSwapHpFilterIn,
    /// Preset 11 (`preset-simple-cut`): crisp phrase-aligned cut at midpoint.
    SimpleCut,
    /// Preset 17/19 (`preset-bass-swap-low-pass-filter-in`): full overlap + bass swap + dual LP filter.
    BassSwapLpFilterIn,
}

impl BuiltinPreset {
    /// Map a numeric `spotify.automix.proto.Preset.id` to a representative [`BuiltinPreset`].
    pub fn from_id(id: i32) -> Option<Self> {
        match id {
            1 => Some(Self::SimpleFade),
            2 => Some(Self::EqSwap),
            3 => Some(Self::BassSwapEnd),
            4 | 5 | 8..=10 => Some(Self::BassSwapHpFilterIn),
            7 => Some(Self::BassSwap),
            11 => Some(Self::SimpleCut),
            17..=19 => Some(Self::BassSwapLpFilterIn),
            _ => None,
        }
    }

    /// Parse a human-readable preset name (for CLI/offline tooling).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fade" | "simple-fade" | "preset-simple-fade" => Some(Self::SimpleFade),
            "eq-swap" | "rise" | "preset-eq-swap" => Some(Self::EqSwap),
            "bass-swap" | "blend" | "preset-bass-swap" => Some(Self::BassSwap),
            "bass-swap-end" => Some(Self::BassSwapEnd),
            "hp-filter" | "filter" | "bass-swap-filter-in" | "preset-bass-swap-filter-in" => {
                Some(Self::BassSwapHpFilterIn)
            }
            "cut" | "simple-cut" | "preset-simple-cut" => Some(Self::SimpleCut),
            "lp-filter"
            | "bass-swap-low-pass-filter-in"
            | "preset-bass-swap-low-pass-filter-in" => Some(Self::BassSwapLpFilterIn),
            _ => None,
        }
    }

    /// Default `(vol_style_id, eq_style_id, filter_style_id)` tuple for this built-in preset.
    fn style_tuple(self) -> (i32, i32, i32) {
        match self {
            Self::SimpleFade => (6, 4, 0),
            Self::EqSwap => (7, 1, 0),
            Self::BassSwap => (7, 4, 0),
            Self::BassSwapEnd => (7, 10, 0),
            Self::BassSwapHpFilterIn => (5, 4, 7),
            Self::SimpleCut => (1, 0, 0),
            Self::BassSwapLpFilterIn => (7, 4, 11),
        }
    }

    /// Recommended Spotify Connect track handoff fraction in `[0.0, 1.0]` for this preset.
    pub fn handoff_fraction(self) -> f64 {
        match self {
            Self::SimpleCut => 0.5,
            Self::SimpleFade
            | Self::EqSwap
            | Self::BassSwap
            | Self::BassSwapEnd
            | Self::BassSwapHpFilterIn
            | Self::BassSwapLpFilterIn => 0.5,
        }
    }
}

/// Map a numeric Spotify `Transition.preset.id` to its verified default
/// `(vol_style_id, eq_style_id, filter_style_id)` decomposition.
pub(crate) fn preset_default_styles(id: i32) -> Option<(i32, i32, i32)> {
    match id {
        1 => Some((6, 4, 0)),
        2 => Some((7, 1, 0)),
        3 => Some((7, 10, 0)),
        4 => Some((5, 4, 7)),
        5 => Some((9, 4, 6)),
        7 => Some((7, 4, 0)),
        8 => Some((9, 4, 6)),
        9 => Some((10, 4, 5)),
        10 => Some((7, 4, 7)),
        11 => Some((1, 0, 0)),
        17 => Some((7, 4, 11)),
        18 => Some((9, 4, 10)),
        19 => Some((7, 4, 11)),
        _ => None,
    }
}

#[inline]
fn effective_bars(duration_bars: Option<u32>) -> f64 {
    match duration_bars {
        Some(b) if b > 0 => f64::from(b),
        _ => DEFAULT_NON_BEATMATCHED_BARS,
    }
}

fn curves_for_styles(
    vol_style: i32,
    eq_style: i32,
    filter_style: i32,
    bars: f64,
) -> (DeckCurves, DeckCurves) {
    let (vol_out, vol_in) = volume_curves_for_style(vol_style, bars);
    let mut out = DeckCurves {
        volume: Some(vol_out),
        ..Default::default()
    };
    let mut inc = DeckCurves {
        volume: Some(vol_in),
        ..Default::default()
    };
    apply_eq_style(eq_style, bars, &mut out, &mut inc);
    apply_filter_style(filter_style, &mut out, &mut inc);
    (out, inc)
}

/// Build `(outgoing_curves, incoming_curves)` for a clean-room built-in preset at an explicit bar
/// length (`None` or `Some(0)` uses the non-beatmatched 2-bar ramp basis).
pub fn curves_for_builtin_preset_bars(
    preset: BuiltinPreset,
    duration_bars: Option<u32>,
) -> (DeckCurves, DeckCurves) {
    let (vol, eq, flt) = preset.style_tuple();
    curves_for_styles(vol, eq, flt, effective_bars(duration_bars))
}

/// Build `(outgoing_curves, incoming_curves)` for a clean-room built-in preset (defaulting to 8 bars).
pub fn curves_for_builtin_preset(preset: BuiltinPreset) -> (DeckCurves, DeckCurves) {
    curves_for_builtin_preset_bars(preset, Some(DEFAULT_BUILTIN_BARS))
}

/// Resolve a Spotify [`Preset`] (base preset ID + optional style overrides + optional custom
/// user-drawn curves) into `(outgoing_curves, incoming_curves, handoff_fraction)`.
pub fn curves_from_proto_preset(preset: &Preset) -> (DeckCurves, DeckCurves, f64) {
    curves_from_proto_preset_with_bars(preset, false, None)
}

/// Like [`curves_from_proto_preset`], with an optional `is_beatmatched` hint from `Overlap`.
pub fn curves_from_proto_preset_with_hint(
    preset: &Preset,
    is_beatmatched: bool,
) -> (DeckCurves, DeckCurves, f64) {
    let bars = if is_beatmatched {
        Some(DEFAULT_BUILTIN_BARS)
    } else {
        None
    };
    curves_from_proto_preset_with_bars(preset, is_beatmatched, bars)
}

/// Like [`curves_from_proto_preset_with_hint`], scaling musical ramp widths by `duration_bars`
/// (`None` or `Some(0)` uses the non-beatmatched 2-bar basis).
pub fn curves_from_proto_preset_with_bars(
    preset: &Preset,
    is_beatmatched: bool,
    duration_bars: Option<u32>,
) -> (DeckCurves, DeckCurves, f64) {
    curves_from_proto_preset_with_context(preset, is_beatmatched, duration_bars, None, None)
}

/// Full recipe preset expansion including `duration_bars` ramp scaling, native `bpm_a` for
/// pre-stretcher Beat Roll (`looping_style = 2, 4`), and target `echo_bpm` (typically
/// `bpm_b_effective`) for post-overlap beat-synced Echo Out (`fx_style = 7, 11`).
pub fn curves_from_proto_preset_with_context(
    preset: &Preset,
    is_beatmatched: bool,
    duration_bars: Option<u32>,
    bpm_a: Option<f64>,
    echo_bpm: Option<f64>,
) -> (DeckCurves, DeckCurves, f64) {
    let bars = effective_bars(duration_bars);
    let (base_vol, base_eq, base_flt) = preset_default_styles(preset.id).unwrap_or_else(|| {
        if preset.id > 0 {
            warn!(
                "Unmapped Spotify Mix preset.id={}, falling back via PresetType={:?}",
                preset.id,
                preset.type_.enum_value_or_default()
            );
        }
        let fallback = match preset.type_.enum_value_or_default() {
            PresetType::PRESET_TYPE_CUT | PresetType::PRESET_TYPE_BEATMATCHED_CUT => {
                BuiltinPreset::SimpleCut
            }
            PresetType::PRESET_TYPE_BEATMATCHED_FADE => BuiltinPreset::BassSwap,
            PresetType::PRESET_TYPE_FADE => BuiltinPreset::SimpleFade,
            PresetType::PRESET_TYPE_UNSPECIFIED => {
                if is_beatmatched
                    || preset.eq_style_override.is_some()
                    || preset.filter_fx_style_override.is_some()
                {
                    BuiltinPreset::BassSwap
                } else {
                    BuiltinPreset::SimpleFade
                }
            }
        };
        fallback.style_tuple()
    });

    let vol_style = preset
        .volume_style_override
        .as_ref()
        .map_or(base_vol, |s| s.id);
    let eq_style = preset.eq_style_override.as_ref().map_or(base_eq, |s| s.id);
    let flt_style = preset
        .filter_fx_style_override
        .as_ref()
        .map_or(base_flt, |s| s.id);

    let (mut out, mut inc) = curves_for_styles(vol_style, eq_style, flt_style, bars);

    let eff_bpm_a = bpm_a
        .filter(|&b| b.is_finite() && (20.0..=300.0).contains(&b))
        .unwrap_or(DEFAULT_FX_BPM);
    let eff_echo_bpm = echo_bpm
        .filter(|&b| b.is_finite() && (20.0..=300.0).contains(&b))
        .unwrap_or(eff_bpm_a);

    apply_fx_and_overrides(
        preset.fx_style_override.as_ref().map(|s| s.id),
        preset.fx_out_curve_overrides.as_ref(),
        preset.fx_in_curve_overrides.as_ref(),
        eff_echo_bpm,
        &mut out,
        &mut inc,
    );

    if let Some(loop_style) = preset.looping_style_override.as_ref() {
        apply_looping_style(loop_style.id, eff_bpm_a, &mut out);
    }

    if let Some(jog_style) = preset.jogwheel_style_override.as_ref() {
        if jog_style.id != 0 {
            warn!(
                "Mix recipe carries unimplemented jogwheel_style_override={} (preset={})",
                jog_style.id, preset.id
            );
        }
    }
    if let Some(blocks) = preset.looping_out_blocks_override.as_ref() {
        if !blocks.blocks.is_empty() {
            warn!(
                "Mix recipe carries {} unimplemented looping_out_blocks_override blocks (preset={})",
                blocks.blocks.len(),
                preset.id
            );
        }
    }

    // Apply user-edited curve overrides last so hand-drawn points always win.
    if let Some(v_out) = preset.volume_out_curve_override.as_ref() {
        let converted = convert_proto_curves(v_out);
        if !converted.curves.is_empty() {
            out.volume = Some(converted);
            out.volume_semantics = Some(infer_gain_semantics(v_out));
        }
    }
    if let Some(v_in) = preset.volume_in_curve_override.as_ref() {
        let converted = convert_proto_curves(v_in);
        if !converted.curves.is_empty() {
            inc.volume = Some(converted);
            inc.volume_semantics = Some(infer_gain_semantics(v_in));
        }
    }

    if let Some(eq_out) = preset.eq_out_curve_overrides.as_ref() {
        apply_eq_override(eq_out, &mut out);
    }
    if let Some(eq_in) = preset.eq_in_curve_overrides.as_ref() {
        apply_eq_override(eq_in, &mut inc);
    }

    if let Some(filt_out) = preset.filter_out_curve_overrides.as_ref() {
        apply_filter_override(filt_out, &mut out);
    }
    if let Some(filt_in) = preset.filter_in_curve_overrides.as_ref() {
        apply_filter_override(filt_in, &mut inc);
    }

    let handoff = BuiltinPreset::from_id(preset.id).map_or(0.5, BuiltinPreset::handoff_fraction);
    (out, inc, handoff)
}

fn clear_eq(deck: &mut DeckCurves) {
    deck.eq_low = None;
    deck.eq_mid = None;
    deck.eq_high = None;
    deck.eq_semantics = None;
}

fn clear_filter(deck: &mut DeckCurves) {
    deck.filter_cutoff = None;
    deck.filter_cutoff_semantics = None;
    deck.filter_resonance = None;
    deck.filter_resonance_semantics = None;
}

fn unit_curves(curves: Vec<AutomationCurve>) -> AutomationCurves {
    AutomationCurves {
        curves,
        minimum: 0.0,
        maximum: 1.0,
    }
}

fn bounded_curves(curves: Vec<AutomationCurve>, minimum: f64, maximum: f64) -> AutomationCurves {
    AutomationCurves {
        curves,
        minimum,
        maximum,
    }
}

fn default_reverb_curves(dry_wet: AutomationCurves) -> ReverbCurves {
    ReverbCurves {
        brightness: Some(unit_curves(vec![const_seg(0.0, 1.0, 0.6928)])),
        damping: Some(unit_curves(vec![const_seg(0.0, 1.0, 0.1)])),
        decay_time_ms: Some(bounded_curves(
            vec![const_seg(0.0, 1.0, 7_260.0)],
            0.0,
            MAX_TIME_PARAM_MS,
        )),
        dry_wet: Some(dry_wet),
        room_size: Some(unit_curves(vec![const_seg(0.0, 1.0, 0.5)])),
        send_level: Some(unit_curves(vec![const_seg(0.0, 1.0, 1.0)])),
    }
}

fn default_echo_curves(delay_ms: f64, dry_wet: AutomationCurves) -> EchoCurves {
    EchoCurves {
        delay_time_ms: Some(bounded_curves(
            vec![const_seg(0.0, 1.0, delay_ms)],
            0.0,
            MAX_TIME_PARAM_MS,
        )),
        dry_wet: Some(dry_wet),
        feedback: Some(unit_curves(vec![const_seg(0.0, 1.0, 0.67)])),
        send_level: Some(unit_curves(vec![const_seg(0.0, 1.0, 1.0)])),
    }
}

fn non_empty_proto_curves(proto: Option<&ProtoCurves>) -> Option<AutomationCurves> {
    let p = proto?;
    let c = convert_proto_curves(p);
    (!c.curves.is_empty()).then_some(c)
}

fn apply_fx_and_overrides(
    fx_style: Option<i32>,
    fx_out: Option<&FxCurveOverrides>,
    fx_in: Option<&FxCurveOverrides>,
    bpm_a: f64,
    out: &mut DeckCurves,
    inc: &mut DeckCurves,
) {
    let beat_ms = 60_000.0 / bpm_a;
    let out_echo_dw = fx_out.and_then(|o| non_empty_proto_curves(o.echo_dry_wet.as_ref()));
    let out_reverb_dw = fx_out.and_then(|o| non_empty_proto_curves(o.reverb_dry_wet.as_ref()));
    let in_echo_dw = fx_in.and_then(|o| non_empty_proto_curves(o.echo_dry_wet.as_ref()));
    let in_reverb_dw = fx_in.and_then(|o| non_empty_proto_curves(o.reverb_dry_wet.as_ref()));

    match fx_style {
        Some(0) => {
            out.echo = None;
            out.reverb = None;
        }
        // 3: Reverb Out
        Some(3) => {
            let dw = out_reverb_dw.clone().unwrap_or_else(|| {
                unit_curves(vec![
                    const_seg(0.0, 0.75, 0.0),
                    linear_seg(0.75, 1.0, 0.0, 0.35),
                ])
            });
            out.reverb = Some(default_reverb_curves(dw));
        }
        // 7: 3/4-beat (dotted eighth) Echo Out
        Some(7) => {
            let dw = out_echo_dw.clone().unwrap_or_else(|| {
                unit_curves(vec![
                    const_seg(0.0, 0.875, 0.0),
                    linear_seg(0.875, 1.0, 0.0, 0.35),
                ])
            });
            out.echo = Some(default_echo_curves(0.75 * beat_ms, dw));
        }
        // 11: 1-beat (quarter note) Echo Out
        Some(11) => {
            let dw = out_echo_dw.clone().unwrap_or_else(|| {
                unit_curves(vec![
                    const_seg(0.0, 0.875, 0.0),
                    linear_seg(0.875, 1.0, 0.0, 0.35),
                ])
            });
            out.echo = Some(default_echo_curves(beat_ms, dw));
        }
        Some(other) => {
            warn!("Unmapped Spotify Mix fx_style_override={other}");
        }
        None => {}
    }

    // Apply explicit curve overrides even if `fx_style_override` was omitted or unmapped.
    if let Some(dw) = out_reverb_dw {
        if let Some(rev) = out.reverb.as_mut() {
            rev.dry_wet = Some(dw);
        } else {
            out.reverb = Some(default_reverb_curves(dw));
        }
    }
    if let Some(dw) = out_echo_dw {
        if let Some(echo) = out.echo.as_mut() {
            echo.dry_wet = Some(dw);
        } else {
            out.echo = Some(default_echo_curves(beat_ms, dw));
        }
    }
    if let Some(dw) = in_reverb_dw {
        inc.reverb = Some(default_reverb_curves(dw));
    }
    if let Some(dw) = in_echo_dw {
        inc.echo = Some(default_echo_curves(beat_ms, dw));
    }
}

fn apply_looping_style(style_id: i32, bpm_a: f64, out: &mut DeckCurves) {
    let beat_ms = 60_000.0 / bpm_a;
    let roll_beats = match style_id {
        0 => {
            out.roll_time_ms = None;
            return;
        }
        2 => 4.0,  // 1-bar loop/roll
        4 => 16.0, // 4-bar loop/roll
        other => {
            warn!("Unmapped Spotify Mix looping_style_override={other}");
            return;
        }
    };
    out.roll_time_ms = Some(bounded_curves(
        vec![const_seg(0.0, 1.0, roll_beats * beat_ms)],
        0.0,
        MAX_TIME_PARAM_MS,
    ));
}

fn const_seg(start: f64, end: f64, y: f64) -> AutomationCurve {
    AutomationCurve::linear(
        vec![CurvePoint { x: 0.0, y }, CurvePoint { x: 1.0, y }],
        start,
        end,
    )
}

fn linear_seg(start: f64, end: f64, y0: f64, y1: f64) -> AutomationCurve {
    AutomationCurve::linear(
        vec![CurvePoint { x: 0.0, y: y0 }, CurvePoint { x: 1.0, y: y1 }],
        start,
        end,
    )
}

fn bezier_seg(
    start: f64,
    end: f64,
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
) -> AutomationCurve {
    AutomationCurve::cubic_bezier(
        vec![
            CurvePoint { x: p0.0, y: p0.1 },
            CurvePoint { x: p1.0, y: p1.1 },
            CurvePoint { x: p2.0, y: p2.1 },
            CurvePoint { x: p3.0, y: p3.1 },
        ],
        start,
        end,
    )
}

fn ease_seg(start: f64, end: f64, y0: f64, y1: f64) -> AutomationCurve {
    bezier_seg(start, end, (0.0, y0), (0.5, y0), (0.5, y1), (1.0, y1))
}

fn instant_out_vol(w_micro: f64) -> AutomationCurves {
    let split = (1.0 - w_micro).clamp(0.0, 1.0);
    unit_curves(vec![
        const_seg(0.0, split, 1.0),
        ease_seg(split, 1.0, 1.0, 0.0),
    ])
}

fn instant_in_vol(w_micro: f64) -> AutomationCurves {
    let split = w_micro.clamp(0.0, 1.0);
    unit_curves(vec![
        ease_seg(0.0, split, 0.0, 1.0),
        const_seg(split, 1.0, 1.0),
    ])
}

fn slow_out_vol() -> AutomationCurves {
    unit_curves(vec![
        const_seg(0.0, 0.5, 1.0),
        linear_seg(0.5, 1.0, 1.0, 0.0),
    ])
}

fn slow_in_vol() -> AutomationCurves {
    unit_curves(vec![
        linear_seg(0.0, 0.5, 0.0, 1.0),
        const_seg(0.5, 1.0, 1.0),
    ])
}

/// Clean-room bar-scaled volume curve pairs for Spotify's combined volume style IDs.
fn volume_curves_for_style(style_id: i32, bars: f64) -> (AutomationCurves, AutomationCurves) {
    let w16 = (1.0 / (16.0 * bars)).min(0.5);
    let w_micro = (1.0 / (256.0 * bars)).min(0.5);

    match style_id {
        // 1: phrase-aligned cut at midpoint (`1/16` bar crossfade on each side of `0.5`)
        1 => (
            unit_curves(vec![
                const_seg(0.0, 0.5, 1.0),
                linear_seg(0.5, 0.5 + w16, 1.0, 0.0),
                const_seg(0.5 + w16, 1.0, 0.0),
            ]),
            unit_curves(vec![
                const_seg(0.0, 0.5 - w16, 0.0),
                linear_seg(0.5 - w16, 0.5, 0.0, 1.0),
                const_seg(0.5, 1.0, 1.0),
            ]),
        ),
        // 2: linear crossfade across the full overlap
        2 => (
            unit_curves(vec![linear_seg(0.0, 1.0, 1.0, 0.0)]),
            unit_curves(vec![linear_seg(0.0, 1.0, 0.0, 1.0)]),
        ),
        // 5: slow-in / slow-out (incoming reaches unity at midpoint, outgoing holds unity to midpoint)
        5 => (slow_out_vol(), slow_in_vol()),
        // 6: asymmetric cubic Bézier S-curve crossfade
        6 => (
            unit_curves(vec![bezier_seg(
                0.0,
                1.0,
                (0.0, 1.0),
                (0.6, 1.0),
                (0.6, 0.0),
                (1.0, 0.0),
            )]),
            unit_curves(vec![bezier_seg(
                0.0,
                1.0,
                (0.0, 0.0),
                (0.4, 0.0),
                (0.4, 1.0),
                (1.0, 1.0),
            )]),
        ),
        // 7: full overlap (both decks hold unity with `1/(256*bars)` boundary micro-fades)
        7 => (instant_out_vol(w_micro), instant_in_vol(w_micro)),
        // 9: slow-in + instant-out
        9 => (instant_out_vol(w_micro), slow_in_vol()),
        // 10: instant-in + slow-out
        10 => (slow_out_vol(), instant_in_vol(w_micro)),
        // 11: slow-in + final-1-bar linear fade-out
        11 => {
            let split = (1.0 - 1.0 / bars).clamp(0.0, 1.0);
            (
                unit_curves(vec![
                    const_seg(0.0, split, 1.0),
                    linear_seg(split, 1.0, 1.0, 0.0),
                ]),
                slow_in_vol(),
            )
        }
        other => {
            warn!(
                "Unmapped Spotify Mix volume_style_override={other}, falling back to linear crossfade"
            );
            (
                unit_curves(vec![linear_seg(0.0, 1.0, 1.0, 0.0)]),
                unit_curves(vec![linear_seg(0.0, 1.0, 0.0, 1.0)]),
            )
        }
    }
}

fn mid_bass_swap_curves(w16: f64) -> (AutomationCurves, AutomationCurves) {
    let start = (0.5 - w16).max(0.0);
    (
        unit_curves(vec![
            const_seg(0.0, start, 0.5),
            ease_seg(start, 0.5, 0.5, 0.0),
            const_seg(0.5, 1.0, 0.0),
        ]),
        unit_curves(vec![
            const_seg(0.0, start, 0.0),
            ease_seg(start, 0.5, 0.0, 0.5),
            const_seg(0.5, 1.0, 0.5),
        ]),
    )
}

fn end_bass_swap_curves(w16: f64) -> (AutomationCurves, AutomationCurves) {
    let start = (1.0 - w16).clamp(0.0, 1.0);
    (
        unit_curves(vec![
            const_seg(0.0, start, 0.5),
            ease_seg(start, 1.0, 0.5, 0.0),
        ]),
        unit_curves(vec![
            const_seg(0.0, start, 0.0),
            ease_seg(start, 1.0, 0.0, 0.5),
        ]),
    )
}

fn start_bass_swap_curves(w_micro: f64) -> (AutomationCurves, AutomationCurves) {
    let end = w_micro.clamp(0.0, 1.0);
    (
        unit_curves(vec![ease_seg(0.0, end, 0.5, 0.0), const_seg(end, 1.0, 0.0)]),
        unit_curves(vec![ease_seg(0.0, end, 0.0, 0.5), const_seg(end, 1.0, 0.5)]),
    )
}

/// Clean-room bar-scaled 3-band EQ curve pairs in Spotify's normalized `[0.0, 1.0]` bipolar
/// format (`0.0` = kill, `0.5` = 0 dB unity, `1.0` = +6 dB).
fn apply_eq_style(style_id: i32, bars: f64, out: &mut DeckCurves, inc: &mut DeckCurves) {
    clear_eq(out);
    clear_eq(inc);

    let w16 = (1.0 / (16.0 * bars)).min(0.5);
    let w_micro = (1.0 / (256.0 * bars)).min(0.5);

    match style_id {
        // 0: explicit EQ off
        0 => return,
        // 1: 3-band EQ swap (midpoint bass swap + half-window highs + full-window mids)
        1 => {
            let (low_out, low_in) = mid_bass_swap_curves(w16);
            out.eq_low = Some(low_out);
            inc.eq_low = Some(low_in);
            out.eq_mid = Some(unit_curves(vec![ease_seg(0.0, 1.0, 0.5, 0.2)]));
            inc.eq_mid = Some(unit_curves(vec![ease_seg(0.0, 1.0, 0.2, 0.5)]));
            out.eq_high = Some(unit_curves(vec![
                ease_seg(0.0, 0.5, 0.5, 0.2),
                const_seg(0.5, 1.0, 0.2),
            ]));
            inc.eq_high = Some(unit_curves(vec![
                ease_seg(0.0, 0.5, 0.2, 0.5),
                const_seg(0.5, 1.0, 0.5),
            ]));
        }
        // 4: midpoint bass swap
        4 => {
            let (low_out, low_in) = mid_bass_swap_curves(w16);
            out.eq_low = Some(low_out);
            inc.eq_low = Some(low_in);
        }
        // 10: end-of-overlap bass swap
        10 => {
            let (low_out, low_in) = end_bass_swap_curves(w16);
            out.eq_low = Some(low_out);
            inc.eq_low = Some(low_in);
        }
        // 11: start-of-overlap bass swap
        11 => {
            let (low_out, low_in) = start_bass_swap_curves(w_micro);
            out.eq_low = Some(low_out);
            inc.eq_low = Some(low_in);
        }
        // 12: 1-bar-early bass drop out, incoming bass enters at overlap end
        12 => {
            let drop = (1.0 - 1.0 / bars).clamp(0.0, (1.0 - w16).max(0.0));
            let drop_end = (drop + w16).min(1.0);
            let (_, low_in) = end_bass_swap_curves(w16);
            out.eq_low = Some(unit_curves(vec![
                const_seg(0.0, drop, 0.5),
                ease_seg(drop, drop_end, 0.5, 0.0),
                const_seg(drop_end, 1.0, 0.0),
            ]));
            inc.eq_low = Some(low_in);
        }
        // 13: bassless blend (outgoing cuts low at start, incoming brings low in at end)
        13 => {
            let (low_out, _) = start_bass_swap_curves(w_micro);
            let (_, low_in) = end_bass_swap_curves(w16);
            out.eq_low = Some(low_out);
            inc.eq_low = Some(low_in);
        }
        // 14 & 15: smooth ease-out bass drop on Track A over `[0..0.5]`, Track B flat unity
        14 | 15 => {
            out.eq_low = Some(unit_curves(vec![
                bezier_seg(0.0, 0.5, (0.0, 0.5), (0.75, 0.5), (0.75, 0.0), (1.0, 0.0)),
                const_seg(0.5, 1.0, 0.0),
            ]));
            inc.eq_low = Some(unit_curves(vec![const_seg(0.0, 1.0, 0.5)]));
            inc.eq_mid = Some(unit_curves(vec![const_seg(0.0, 1.0, 0.5)]));
            inc.eq_high = Some(unit_curves(vec![const_seg(0.0, 1.0, 0.5)]));
        }
        other => {
            warn!("Unmapped Spotify Mix eq_style_override={other}, leaving EQ flat");
            return;
        }
    }

    out.eq_semantics = Some(bipolar_eq_semantics());
    inc.eq_semantics = Some(bipolar_eq_semantics());
}

fn flat_filter_curve() -> AutomationCurves {
    unit_curves(vec![const_seg(0.0, 1.0, 0.5)])
}

fn hp_out_cutoff() -> AutomationCurves {
    unit_curves(vec![
        const_seg(0.0, 0.5, 0.5),
        bezier_seg(0.5, 1.0, (0.0, 0.5), (0.0, 0.5), (1.0, 1.0), (1.0, 1.0)),
    ])
}

fn hp_in_cutoff() -> AutomationCurves {
    unit_curves(vec![
        bezier_seg(0.0, 0.5, (0.0, 1.0), (0.0, 1.0), (1.0, 0.5), (1.0, 0.5)),
        const_seg(0.5, 1.0, 0.5),
    ])
}

fn lp_out_cutoff() -> AutomationCurves {
    unit_curves(vec![
        const_seg(0.0, 0.5, 0.5),
        bezier_seg(0.5, 1.0, (0.0, 0.5), (0.0, 0.5), (1.0, 0.0), (1.0, 0.0)),
    ])
}

fn lp_in_cutoff() -> AutomationCurves {
    unit_curves(vec![
        bezier_seg(0.0, 0.5, (0.0, 0.0), (0.0, 0.0), (1.0, 0.5), (1.0, 0.5)),
        const_seg(0.5, 1.0, 0.5),
    ])
}

fn set_normalized_filter(deck: &mut DeckCurves, cutoff: AutomationCurves) {
    deck.filter_cutoff = Some(cutoff);
    // `None` uses `TransitionProcessor`'s native normalized `[0.0, 1.0]` bipolar LP/bypass/HP mapping.
    deck.filter_cutoff_semantics = None;
    deck.filter_resonance = Some(flat_filter_curve());
    deck.filter_resonance_semantics = Some(bipolar_resonance_semantics());
}

/// Clean-room modulated filter sweeps in Spotify's normalized `[0.0, 1.0]` bipolar cutoff format
/// covering the full 3x3 `{Flat, HP, LP} x {Flat, HP, LP}` matrix.
fn apply_filter_style(style_id: i32, out: &mut DeckCurves, inc: &mut DeckCurves) {
    clear_filter(out);
    clear_filter(inc);

    let (out_cut, in_cut) = match style_id {
        0 => return,
        5 => (flat_filter_curve(), hp_in_cutoff()),
        6 => (hp_out_cutoff(), flat_filter_curve()),
        7 => (hp_out_cutoff(), hp_in_cutoff()),
        9 => (flat_filter_curve(), lp_in_cutoff()),
        10 => (lp_out_cutoff(), flat_filter_curve()),
        11 => (lp_out_cutoff(), lp_in_cutoff()),
        12 => (lp_out_cutoff(), hp_in_cutoff()),
        13 => (hp_out_cutoff(), lp_in_cutoff()),
        other => {
            warn!("Unmapped Spotify Mix filter_fx_style_override={other}, leaving filter bypassed");
            return;
        }
    };

    set_normalized_filter(out, out_cut);
    set_normalized_filter(inc, in_cut);
}

fn direct_hz_filter_semantics(mode: FilterMode) -> ValueSemantics {
    let special_cases = match mode {
        FilterMode::LowPass => vec![SpecialCase {
            raw_min: 19_500.0,
            raw_max: 25_000.0,
            result: SpecialResult::Role(SpecialRole::Bypass),
        }],
        FilterMode::HighPass => vec![SpecialCase {
            raw_min: -1.0,
            raw_max: 25.0,
            result: SpecialResult::Role(SpecialRole::Bypass),
        }],
        FilterMode::Bypass => vec![],
    };
    ValueSemantics {
        output_unit: ValueUnit::Hertz,
        special_cases,
        mapping: ValueMapping::Piecewise(vec![InterpolationSegment {
            raw_start: 15.0,
            raw_end: 22_050.0,
            output_start: 15.0,
            output_end: 22_050.0,
            output_mode: Some(mode),
            interpolation: SegmentInterpolation::Linear,
            easing: SegmentEasing::None,
        }]),
    }
}

/// Value semantics for Spotify's normalized `[0.0, 1.0]` bipolar EQ gain curves
/// (`0.0` = full kill, `0.5` = 0 dB unity, `1.0` = +6 dB boost).
pub fn bipolar_eq_semantics() -> ValueSemantics {
    ValueSemantics {
        output_unit: ValueUnit::Linear,
        special_cases: vec![SpecialCase {
            raw_min: -0.01,
            raw_max: 0.001,
            result: SpecialResult::Role(SpecialRole::Kill),
        }],
        mapping: ValueMapping::Piecewise(vec![
            InterpolationSegment {
                raw_start: 0.0,
                raw_end: 0.5,
                output_start: 0.0,
                output_end: 1.0,
                output_mode: None,
                interpolation: SegmentInterpolation::Linear,
                easing: SegmentEasing::None,
            },
            InterpolationSegment {
                raw_start: 0.5,
                raw_end: 1.0,
                output_start: 1.0,
                output_end: 2.0,
                output_mode: None,
                interpolation: SegmentInterpolation::Linear,
                easing: SegmentEasing::None,
            },
        ]),
    }
}

/// Value semantics for Spotify's normalized `[0.0, 1.0]` filter resonance curves
/// (`0.5` = warm DJ-mixer neutral `Q = DJ_NEUTRAL_FILTER_Q`, `1.0` = resonant `Q = 4.0`,
/// log-mapped so resonance peaks progress smoothly in dB).
pub fn bipolar_resonance_semantics() -> ValueSemantics {
    let neutral_q = librespot_playback::mix::filters::DJ_NEUTRAL_FILTER_Q;
    ValueSemantics {
        output_unit: ValueUnit::Linear,
        special_cases: Vec::new(),
        mapping: ValueMapping::Piecewise(vec![
            InterpolationSegment {
                raw_start: 0.0,
                raw_end: 0.5,
                output_start: 0.5,
                output_end: neutral_q,
                output_mode: None,
                interpolation: SegmentInterpolation::SignedGeometric,
                easing: SegmentEasing::None,
            },
            InterpolationSegment {
                raw_start: 0.5,
                raw_end: 1.0,
                output_start: neutral_q,
                output_end: 4.0,
                output_mode: None,
                interpolation: SegmentInterpolation::SignedGeometric,
                easing: SegmentEasing::None,
            },
        ]),
    }
}

/// Convert a protobuf [`ProtoCurves`] message into protocol-agnostic [`AutomationCurves`].
pub fn convert_proto_curves(proto: &ProtoCurves) -> AutomationCurves {
    AutomationCurves {
        curves: proto
            .curves
            .iter()
            .filter_map(|c| {
                let points: Vec<CurvePoint> = c
                    .points
                    .iter()
                    .filter(|p| p.x.is_finite() && p.y.is_finite())
                    .map(|p| CurvePoint { x: p.x, y: p.y })
                    .collect();
                if points.is_empty() {
                    return None;
                }
                let start = if c.start.is_finite() { c.start } else { 0.0 };
                let end = if c.end.is_finite() { c.end } else { 1.0 };
                let interpolation = if points.len() >= 4 && (points.len() - 1) % 3 == 0 {
                    CurveInterpolation::CubicBezier
                } else {
                    CurveInterpolation::Linear
                };
                Some(AutomationCurve {
                    points,
                    start,
                    end,
                    interpolation,
                })
            })
            .collect(),
        minimum: if proto.minimum.is_finite() {
            proto.minimum
        } else {
            0.0
        },
        maximum: if proto.maximum.is_finite() {
            proto.maximum
        } else {
            1.0
        },
    }
}

fn infer_gain_semantics(proto: &ProtoCurves) -> ValueSemantics {
    let has_negative = (proto.minimum.is_finite() && proto.minimum < 0.0)
        || proto
            .curves
            .iter()
            .flat_map(|c| c.points.iter())
            .any(|p| p.y.is_finite() && p.y < 0.0);
    if has_negative {
        ValueSemantics {
            output_unit: ValueUnit::Decibels,
            mapping: ValueMapping::Identity,
            special_cases: vec![SpecialCase {
                raw_min: -200.0,
                raw_max: -36.0,
                result: SpecialResult::Role(SpecialRole::Kill),
            }],
        }
    } else {
        ValueSemantics::default()
    }
}

fn infer_eq_override_semantics(bands: &[&ProtoCurves]) -> ValueSemantics {
    let has_negative = bands.iter().any(|proto| {
        (proto.minimum.is_finite() && proto.minimum < 0.0)
            || proto
                .curves
                .iter()
                .flat_map(|c| c.points.iter())
                .any(|p| p.y.is_finite() && p.y < 0.0)
    });
    if has_negative {
        return ValueSemantics {
            output_unit: ValueUnit::Decibels,
            mapping: ValueMapping::Identity,
            special_cases: vec![SpecialCase {
                raw_min: -200.0,
                raw_max: -36.0,
                result: SpecialResult::Role(SpecialRole::Kill),
            }],
        };
    }

    // Detect Spotify's normalized `[0.0, 1.0]` bipolar EQ format (`0.5 = 0 dB unity`) when all
    // points stay inside `[0, 1]`. Note that user-drawn overrides may boost above `0.5` (up to `1.0`).
    let mut all_unit_range = true;
    for proto in bands {
        if (proto.minimum.is_finite() && proto.minimum < -1e-6)
            || (proto.maximum.is_finite() && proto.maximum > 1.0 + 1e-6)
        {
            all_unit_range = false;
        }
        for p in proto.curves.iter().flat_map(|c| c.points.iter()) {
            if p.y.is_finite() && (p.y < -1e-6 || p.y > 1.0 + 1e-6) {
                all_unit_range = false;
            }
        }
    }
    if all_unit_range {
        return bipolar_eq_semantics();
    }

    ValueSemantics::default()
}

fn apply_eq_override(ov: &EqCurveOverrides, deck: &mut DeckCurves) {
    let mut non_empty_bands: Vec<&ProtoCurves> = Vec::with_capacity(3);
    if let Some(low) = ov.low.as_ref() {
        if !low.curves.is_empty() {
            non_empty_bands.push(low);
        }
    }
    if let Some(mid) = ov.mid.as_ref() {
        if !mid.curves.is_empty() {
            non_empty_bands.push(mid);
        }
    }
    if let Some(high) = ov.high.as_ref() {
        if !high.curves.is_empty() {
            non_empty_bands.push(high);
        }
    }

    if !non_empty_bands.is_empty() {
        let new_sem = infer_eq_override_semantics(&non_empty_bands);
        let prev_unit = deck
            .eq_semantics
            .as_ref()
            .map(|s| s.output_unit)
            .unwrap_or(ValueUnit::Linear);
        let semantics_changed = deck.eq_semantics.as_ref() != Some(&new_sem)
            && (prev_unit != new_sem.output_unit
                || matches!(new_sem.mapping, ValueMapping::Piecewise(_)));
        if semantics_changed {
            deck.eq_low = None;
            deck.eq_mid = None;
            deck.eq_high = None;
        }
        deck.eq_semantics = Some(new_sem);
    }

    if let Some(low) = ov.low.as_ref() {
        let converted = convert_proto_curves(low);
        deck.eq_low = (!converted.curves.is_empty()).then_some(converted);
    }
    if let Some(mid) = ov.mid.as_ref() {
        let converted = convert_proto_curves(mid);
        deck.eq_mid = (!converted.curves.is_empty()).then_some(converted);
    }
    if let Some(high) = ov.high.as_ref() {
        let converted = convert_proto_curves(high);
        deck.eq_high = (!converted.curves.is_empty()).then_some(converted);
    }

    if deck.eq_low.is_none() && deck.eq_mid.is_none() && deck.eq_high.is_none() {
        deck.eq_semantics = None;
    }
}

fn apply_filter_override(ov: &FilterCurveOverrides, deck: &mut DeckCurves) {
    if let Some(cutoff) = ov.cutoff.as_ref() {
        // Clear any inherited base-preset resonance when cutoff is explicitly overridden
        // without an accompanying resonance curve (engine defaults to neutral Butterworth Q).
        if ov.resonance.is_none() {
            deck.filter_resonance = None;
            deck.filter_resonance_semantics = None;
        }
        let converted = convert_proto_curves(cutoff);
        if converted.curves.is_empty() {
            deck.filter_cutoff = None;
            deck.filter_cutoff_semantics = None;
        } else {
            let max_abs_y = converted
                .curves
                .iter()
                .flat_map(|c| c.points.iter())
                .fold(0.0_f64, |acc, p| acc.max(p.y.abs()));
            let has_neg_y = converted
                .curves
                .iter()
                .flat_map(|c| c.points.iter())
                .any(|p| p.y < 0.0);

            // Distinguish direct Hz (> 10), bipolar [-1, 1], or normalized [0, 1] knob convention.
            if max_abs_y > 10.0 {
                if has_neg_y {
                    // Signed Hz convention: negative = LP (`|y|` Hz), near 0 = bypass, positive = HP (`y` Hz).
                    deck.filter_cutoff_semantics = Some(ValueSemantics {
                        output_unit: ValueUnit::Hertz,
                        special_cases: vec![SpecialCase {
                            raw_min: -15.0,
                            raw_max: 15.0,
                            result: SpecialResult::Role(SpecialRole::Bypass),
                        }],
                        mapping: ValueMapping::Piecewise(vec![
                            InterpolationSegment {
                                raw_start: -22_050.0,
                                raw_end: -15.0,
                                output_start: 22_050.0,
                                output_end: 15.0,
                                output_mode: Some(FilterMode::LowPass),
                                interpolation: SegmentInterpolation::Linear,
                                easing: SegmentEasing::None,
                            },
                            InterpolationSegment {
                                raw_start: 15.0,
                                raw_end: 22_050.0,
                                output_start: 15.0,
                                output_end: 22_050.0,
                                output_mode: Some(FilterMode::HighPass),
                                interpolation: SegmentInterpolation::Linear,
                                easing: SegmentEasing::None,
                            },
                        ]),
                    });
                } else {
                    deck.filter_cutoff_semantics =
                        Some(direct_hz_filter_semantics(FilterMode::LowPass));
                }
            } else if has_neg_y {
                // Bipolar [-1, 1]: [-1, -0.02] = LP 20..20kHz, ~0 = bypass, [0.02, 1] = HP 20..20kHz.
                deck.filter_cutoff_semantics = Some(ValueSemantics {
                    output_unit: ValueUnit::Hertz,
                    special_cases: vec![SpecialCase {
                        raw_min: -0.02,
                        raw_max: 0.02,
                        result: SpecialResult::Role(SpecialRole::Bypass),
                    }],
                    mapping: ValueMapping::Piecewise(vec![
                        InterpolationSegment {
                            raw_start: -1.0,
                            raw_end: -0.02,
                            output_start: 20.0,
                            output_end: 20_000.0,
                            output_mode: Some(FilterMode::LowPass),
                            interpolation: SegmentInterpolation::SignedGeometric,
                            easing: SegmentEasing::None,
                        },
                        InterpolationSegment {
                            raw_start: 0.02,
                            raw_end: 1.0,
                            output_start: 20.0,
                            output_end: 20_000.0,
                            output_mode: Some(FilterMode::HighPass),
                            interpolation: SegmentInterpolation::SignedGeometric,
                            easing: SegmentEasing::None,
                        },
                    ]),
                });
            } else {
                // Normalized [0, 1] defaults to TransitionProcessor's built-in bipolar mapping.
                deck.filter_cutoff_semantics = None;
            }
            deck.filter_cutoff = Some(converted);
        }
    }
    if let Some(res) = ov.resonance.as_ref() {
        let converted = convert_proto_curves(res);
        if converted.curves.is_empty() {
            deck.filter_resonance = None;
            deck.filter_resonance_semantics = None;
        } else {
            let max_y = converted
                .curves
                .iter()
                .flat_map(|c| c.points.iter())
                .fold(0.0_f64, |acc, p| acc.max(p.y));
            let is_normalized =
                converted.minimum >= 0.0 && converted.maximum <= 1.0 + 1e-6 && max_y <= 1.0 + 1e-6;
            deck.filter_resonance_semantics = if is_normalized {
                Some(bipolar_resonance_semantics())
            } else {
                None
            };
            deck.filter_resonance = Some(converted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        playback::mix::curve::{apply_semantics, eval_curves},
        protocol::transition::{
            AutomationCurve as ProtoCurve, EqStyle, FilterFxStyle, Point as ProtoPoint, VolumeStyle,
        },
    };
    use protobuf::MessageField;

    #[test]
    fn all_builtin_presets_start_and_end_at_clean_volume_boundaries() {
        for preset in [
            BuiltinPreset::SimpleFade,
            BuiltinPreset::EqSwap,
            BuiltinPreset::BassSwap,
            BuiltinPreset::BassSwapEnd,
            BuiltinPreset::BassSwapHpFilterIn,
            BuiltinPreset::SimpleCut,
            BuiltinPreset::BassSwapLpFilterIn,
        ] {
            for bars in [None, Some(0), Some(2), Some(4), Some(8), Some(16)] {
                let (out, inc) = curves_for_builtin_preset_bars(preset, bars);
                let vo = out.volume.as_ref().unwrap();
                let vi = inc.volume.as_ref().unwrap();
                assert!(
                    (eval_curves(vo, 0.0).unwrap() - 1.0).abs() < 1e-6,
                    "{preset:?} bars={bars:?}"
                );
                assert!(
                    eval_curves(vo, 1.0).unwrap().abs() < 1e-6,
                    "{preset:?} bars={bars:?}"
                );
                assert!(
                    eval_curves(vi, 0.0).unwrap().abs() < 1e-6,
                    "{preset:?} bars={bars:?}"
                );
                assert!(
                    (eval_curves(vi, 1.0).unwrap() - 1.0).abs() < 1e-6,
                    "{preset:?} bars={bars:?}"
                );
            }
        }
    }

    #[test]
    fn filter_presets_sweep_and_bypass_cleanly_at_exit() {
        let (out_hp, inc_hp) = curves_for_builtin_preset(BuiltinPreset::BassSwapHpFilterIn);
        // Normalized [0, 1] bipolar convention: 1.0 = HP 20 kHz, 0.5 = bypass, 0.0 = LP 20 Hz.
        assert!(inc_hp.filter_cutoff_semantics.is_none());
        assert!(
            (eval_curves(inc_hp.filter_cutoff.as_ref().unwrap(), 0.0).unwrap() - 1.0).abs() < 1e-6
        );
        assert!(
            (eval_curves(inc_hp.filter_cutoff.as_ref().unwrap(), 0.5).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            (eval_curves(inc_hp.filter_cutoff.as_ref().unwrap(), 1.0).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            (eval_curves(out_hp.filter_cutoff.as_ref().unwrap(), 0.0).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            (eval_curves(out_hp.filter_cutoff.as_ref().unwrap(), 1.0).unwrap() - 1.0).abs() < 1e-6
        );

        let (out_lp, inc_lp) = curves_for_builtin_preset(BuiltinPreset::BassSwapLpFilterIn);
        assert!(inc_lp.filter_cutoff_semantics.is_none());
        assert!(
            eval_curves(inc_lp.filter_cutoff.as_ref().unwrap(), 0.0)
                .unwrap()
                .abs()
                < 1e-6
        );
        assert!(
            (eval_curves(inc_lp.filter_cutoff.as_ref().unwrap(), 0.5).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            (eval_curves(inc_lp.filter_cutoff.as_ref().unwrap(), 1.0).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            (eval_curves(out_lp.filter_cutoff.as_ref().unwrap(), 0.0).unwrap() - 0.5).abs() < 1e-6
        );
        assert!(
            eval_curves(out_lp.filter_cutoff.as_ref().unwrap(), 1.0)
                .unwrap()
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn calibrated_bar_scaled_volume_and_eq_ramps_match_exact_musical_ratios() {
        for bars in [2_u32, 4, 8, 16] {
            let b = f64::from(bars);
            let w16 = 1.0 / (16.0 * b);
            let w_micro = 1.0 / (256.0 * b);

            // vol=7 (full overlap) + eq=4 (midpoint bass swap)
            let preset = Preset {
                id: 19,
                filter_fx_style_override: MessageField::some(FilterFxStyle {
                    id: 0,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (out, inc, _) = curves_from_proto_preset_with_bars(&preset, true, Some(bars));
            assert!(
                out.filter_cutoff.is_none(),
                "flt=0 must disable base filter"
            );
            assert!(
                inc.filter_cutoff.is_none(),
                "flt=0 must disable base filter"
            );

            // Volume holds 1.0 past micro-fade and drops inside [1 - w_micro, 1].
            let vo = out.volume.as_ref().unwrap();
            let vi = inc.volume.as_ref().unwrap();
            assert!((eval_curves(vo, 1.0 - w_micro).unwrap() - 1.0).abs() < 1e-6);
            assert!((eval_curves(vo, 1.0 - 0.5 * w_micro).unwrap() - 0.5).abs() < 1e-6);
            assert!((eval_curves(vi, w_micro).unwrap() - 1.0).abs() < 1e-6);
            assert!((eval_curves(vi, 0.5 * w_micro).unwrap() - 0.5).abs() < 1e-6);

            // Midpoint bass swap ramps cleanly over [0.5 - w16, 0.5].
            let eo = out.eq_low.as_ref().unwrap();
            let ei = inc.eq_low.as_ref().unwrap();
            assert!((eval_curves(eo, 0.5 - w16).unwrap() - 0.5).abs() < 1e-6);
            assert!((eval_curves(eo, 0.5 - 0.5 * w16).unwrap() - 0.25).abs() < 1e-6);
            assert!(eval_curves(eo, 0.5).unwrap().abs() < 1e-6);
            assert!(eval_curves(ei, 0.5 - w16).unwrap().abs() < 1e-6);
            assert!((eval_curves(ei, 0.5 - 0.5 * w16).unwrap() - 0.25).abs() < 1e-6);
            assert!((eval_curves(ei, 0.5).unwrap() - 0.5).abs() < 1e-6);

            // vol=11 fades out over final 1 bar [1 - 1/bars, 1].
            let p11 = Preset {
                id: 1,
                volume_style_override: MessageField::some(VolumeStyle {
                    id: 11,
                    ..Default::default()
                }),
                eq_style_override: MessageField::some(EqStyle {
                    id: 12,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (o11, i11, _) = curves_from_proto_preset_with_bars(&p11, true, Some(bars));
            let split = 1.0 - 1.0 / b;
            assert!((eval_curves(o11.volume.as_ref().unwrap(), split).unwrap() - 1.0).abs() < 1e-6);
            assert!(
                (eval_curves(o11.volume.as_ref().unwrap(), 0.5 * (split + 1.0)).unwrap() - 0.5)
                    .abs()
                    < 1e-6
            );
            // eq=12 drops outgoing low at `1 - 1/bars` and brings incoming low in at `1 - w16`.
            assert!((eval_curves(o11.eq_low.as_ref().unwrap(), split).unwrap() - 0.5).abs() < 1e-6);
            assert!(
                eval_curves(o11.eq_low.as_ref().unwrap(), split + w16)
                    .unwrap()
                    .abs()
                    < 1e-6
            );
            assert!(
                eval_curves(i11.eq_low.as_ref().unwrap(), 1.0 - w16)
                    .unwrap()
                    .abs()
                    < 1e-6
            );
            assert!((eval_curves(i11.eq_low.as_ref().unwrap(), 1.0).unwrap() - 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn all_nine_filter_styles_cover_full_3x3_cartesian_matrix() {
        let cases: &[(i32, Option<f64>, Option<f64>)] = &[
            (0, None, None),
            (5, Some(0.5), Some(1.0)),  // Flat / HP
            (6, Some(1.0), Some(0.5)),  // HP / Flat
            (7, Some(1.0), Some(1.0)),  // HP / HP
            (9, Some(0.5), Some(0.0)),  // Flat / LP
            (10, Some(0.0), Some(0.5)), // LP / Flat
            (11, Some(0.0), Some(0.0)), // LP / LP
            (12, Some(0.0), Some(1.0)), // LP / HP
            (13, Some(1.0), Some(0.0)), // HP / LP
        ];
        for &(id, out_end, in_start) in cases {
            let preset = Preset {
                id: 1,
                filter_fx_style_override: MessageField::some(FilterFxStyle {
                    id,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (out, inc, _) = curves_from_proto_preset_with_bars(&preset, true, Some(8));
            match (out_end, in_start) {
                (None, None) => {
                    assert!(out.filter_cutoff.is_none());
                    assert!(inc.filter_cutoff.is_none());
                }
                (Some(oe), Some(is)) => {
                    assert!(
                        (eval_curves(out.filter_cutoff.as_ref().unwrap(), 1.0).unwrap() - oe).abs()
                            < 1e-6,
                        "flt={id} out(1.0)"
                    );
                    assert!(
                        (eval_curves(inc.filter_cutoff.as_ref().unwrap(), 0.0).unwrap() - is).abs()
                            < 1e-6,
                        "flt={id} in(0.0)"
                    );
                    assert!(
                        (eval_curves(out.filter_resonance.as_ref().unwrap(), 0.5).unwrap() - 0.5)
                            .abs()
                            < 1e-6
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn empty_filter_override_clears_inherited_filter_and_resonance() {
        let preset = Preset {
            id: 4, // Dual HP base
            filter_in_curve_overrides: MessageField::some(FilterCurveOverrides {
                cutoff: MessageField::some(ProtoCurves::default()), // empty curves = explicit clear
                ..Default::default()
            }),
            filter_out_curve_overrides: MessageField::some(FilterCurveOverrides {
                cutoff: MessageField::some(ProtoCurves {
                    curves: vec![ProtoCurve {
                        points: vec![
                            ProtoPoint {
                                x: 0.0,
                                y: 0.5,
                                ..Default::default()
                            },
                            ProtoPoint {
                                x: 1.0,
                                y: 0.1,
                                ..Default::default()
                            },
                        ],
                        start: 0.0,
                        end: 1.0,
                        ..Default::default()
                    }],
                    minimum: 0.0,
                    maximum: 1.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out, inc, _) = curves_from_proto_preset_with_bars(&preset, true, Some(8));
        assert!(inc.filter_cutoff.is_none());
        assert!(inc.filter_resonance.is_none());
        assert!(out.filter_cutoff.is_some());
        assert!(
            out.filter_resonance.is_none(),
            "cutoff-only override must clear stale base resonance"
        );
    }

    #[test]
    fn user_db_eq_override_and_style_override_win_over_base_preset() {
        let mut preset = Preset {
            id: 1,
            volume_style_override: MessageField::some(VolumeStyle {
                id: 1, // Cut
                ..Default::default()
            }),
            eq_out_curve_overrides: MessageField::some(EqCurveOverrides {
                low: MessageField::some(ProtoCurves {
                    curves: vec![ProtoCurve {
                        points: vec![
                            ProtoPoint {
                                x: 0.0,
                                y: 0.0,
                                ..Default::default()
                            },
                            ProtoPoint {
                                x: 1.0,
                                y: -20.0,
                                ..Default::default()
                            },
                        ],
                        start: 0.0,
                        end: 1.0,
                        ..Default::default()
                    }],
                    minimum: -20.0,
                    maximum: 0.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        preset.type_ = protobuf::EnumOrUnknown::new(PresetType::PRESET_TYPE_BEATMATCHED_FADE);

        let (out, _inc, _handoff) = curves_from_proto_preset(&preset);
        assert!((eval_curves(out.volume.as_ref().unwrap(), 0.4).unwrap() - 1.0).abs() < 1e-6);
        assert!(
            eval_curves(out.volume.as_ref().unwrap(), 0.6)
                .unwrap()
                .abs()
                < 1e-6
        );

        let sem = out.eq_semantics.as_ref().unwrap();
        assert_eq!(sem.output_unit, ValueUnit::Decibels);
        let raw_end = eval_curves(out.eq_low.as_ref().unwrap(), 1.0).unwrap();
        let gain_end = apply_semantics(raw_end, sem).as_linear_gain().unwrap();
        assert!((gain_end - 0.1).abs() < 1e-4);
    }

    #[test]
    fn unknown_beatmatched_preset_with_eq_filter_overrides_uses_full_overlap_volume() {
        let preset = Preset {
            id: 19,
            eq_style_override: MessageField::some(EqStyle {
                id: 4,
                ..Default::default()
            }),
            filter_fx_style_override: MessageField::some(FilterFxStyle {
                id: 6,
                ..Default::default()
            }),
            ..Default::default()
        };

        let (out, inc, _handoff) = curves_from_proto_preset_with_hint(&preset, true);
        assert!(
            (eval_curves(out.volume.as_ref().unwrap(), 0.5).unwrap() - 1.0).abs() < 1e-6,
            "outgoing volume must hold unity at midpoint"
        );
        assert!(
            (eval_curves(inc.volume.as_ref().unwrap(), 0.5).unwrap() - 1.0).abs() < 1e-6,
            "incoming volume must hold unity at midpoint"
        );
        assert!(out.eq_low.is_some());
        assert!(inc.eq_low.is_some());
        assert!(out.filter_cutoff.is_some());
    }

    #[test]
    fn exhaustive_preset_and_override_matrix_holds_dsp_invariants() {
        let check_deck = |label: &str, deck: &DeckCurves, is_incoming: bool| {
            let vol = deck.volume.as_ref().expect("deck must have volume curve");
            let v0 = eval_curves(vol, 0.0).unwrap();
            let v1 = eval_curves(vol, 1.0).unwrap();
            if is_incoming {
                assert!(v0.abs() < 1e-6, "{label}: in vol(0)={v0}");
                assert!((v1 - 1.0).abs() < 1e-6, "{label}: in vol(1)={v1}");
            } else {
                assert!((v0 - 1.0).abs() < 1e-6, "{label}: out vol(0)={v0}");
                assert!(v1.abs() < 1e-6, "{label}: out vol(1)={v1}");
            }

            for i in 0..=20 {
                let u = i as f64 / 20.0;
                let v = eval_curves(vol, u).unwrap();
                assert!(
                    v.is_finite() && (0.0..=1.5).contains(&v),
                    "{label}: vol({u})={v}"
                );

                for band in [&deck.eq_low, &deck.eq_mid, &deck.eq_high]
                    .into_iter()
                    .flatten()
                {
                    let raw = eval_curves(band, u).unwrap();
                    assert!(raw.is_finite(), "{label}: non-finite eq raw at {u}");
                    let gain = if let Some(ref sem) = deck.eq_semantics {
                        let ev = apply_semantics(raw, sem);
                        match ev.role {
                            Some(SpecialRole::Kill | SpecialRole::Mute) => 0.0,
                            Some(SpecialRole::Bypass | SpecialRole::Off) => 1.0,
                            None => ev.as_linear_gain().unwrap_or(1.0),
                        }
                    } else {
                        raw
                    };
                    assert!(
                        gain.is_finite() && (0.0..=4.0).contains(&gain),
                        "{label}: eq gain({u})={gain}"
                    );
                }

                if let Some(ref fc) = deck.filter_cutoff {
                    let raw = eval_curves(fc, u).unwrap();
                    assert!(raw.is_finite(), "{label}: non-finite cutoff at {u}");
                    if let Some(ref sem) = deck.filter_cutoff_semantics {
                        let ev = apply_semantics(raw, sem);
                        if ev.role.is_none() {
                            let hz = ev.numeric.unwrap();
                            assert!(
                                hz.is_finite() && (10.0..=22_050.0).contains(&hz),
                                "{label}: cutoff hz({u})={hz}"
                            );
                        }
                    }
                }
            }
        };

        // 1. Every Preset ID 0..=20 for both beatmatched=false and beatmatched=true.
        for id in 0..=20 {
            for is_bm in [false, true] {
                let preset = Preset {
                    id,
                    ..Default::default()
                };
                let (out, inc, handoff) =
                    curves_from_proto_preset_with_bars(&preset, is_bm, is_bm.then_some(8));
                assert!((0.1..=0.9).contains(&handoff));
                check_deck(&format!("preset {id} bm={is_bm} out"), &out, false);
                check_deck(&format!("preset {id} bm={is_bm} in"), &inc, true);
            }
        }

        // 2. Every style override ID 0..=15 across volume, EQ, and filter FX.
        for style_id in 0..=15 {
            let preset = Preset {
                id: 4,
                volume_style_override: MessageField::some(VolumeStyle {
                    id: style_id,
                    ..Default::default()
                }),
                eq_style_override: MessageField::some(EqStyle {
                    id: style_id,
                    ..Default::default()
                }),
                filter_fx_style_override: MessageField::some(FilterFxStyle {
                    id: style_id,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (out, inc, _) = curves_from_proto_preset_with_bars(&preset, true, Some(8));
            check_deck(&format!("style {style_id} out"), &out, false);
            check_deck(&format!("style {style_id} in"), &inc, true);
        }

        // 3. Partial dB EQ override on a bipolar BassSwap base clears incompatible bipolar bands
        //    so bipolar 0.0 (kill) is never misread as 0 dB (unity).
        let preset_partial_db = Preset {
            id: 4,
            eq_out_curve_overrides: MessageField::some(EqCurveOverrides {
                mid: MessageField::some(ProtoCurves {
                    curves: vec![ProtoCurve {
                        points: vec![
                            ProtoPoint {
                                x: 0.0,
                                y: 0.0,
                                ..Default::default()
                            },
                            ProtoPoint {
                                x: 1.0,
                                y: -12.0,
                                ..Default::default()
                            },
                        ],
                        start: 0.0,
                        end: 1.0,
                        ..Default::default()
                    }],
                    minimum: -24.0,
                    maximum: 0.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out_db, _, _) = curves_from_proto_preset_with_hint(&preset_partial_db, true);
        assert_eq!(
            out_db.eq_semantics.as_ref().unwrap().output_unit,
            ValueUnit::Decibels
        );
        assert!(out_db.eq_mid.is_some());
        assert!(
            out_db.eq_low.is_none(),
            "bipolar base eq_low must be cleared when switching to Decibels override"
        );
    }

    #[test]
    fn fx_reverb_echo_and_looping_styles_expand_to_exact_bpm_locked_curves() {
        use crate::protocol::transition::{FxStyle, LoopingStyle};

        // Reverb out (fx=3) + 4-bar roll (loop=4) at 125 BPM -> 7680 ms roll, 7260 ms decay.
        let p_rev = Preset {
            id: 3,
            fx_style_override: MessageField::some(FxStyle {
                id: 3,
                ..Default::default()
            }),
            looping_style_override: MessageField::some(LoopingStyle {
                id: 4,
                ..Default::default()
            }),
            fx_out_curve_overrides: MessageField::some(FxCurveOverrides {
                reverb_dry_wet: MessageField::some(ProtoCurves {
                    curves: vec![ProtoCurve {
                        points: vec![
                            ProtoPoint {
                                x: 0.0,
                                y: 0.0,
                                ..Default::default()
                            },
                            ProtoPoint {
                                x: 1.0,
                                y: 0.51,
                                ..Default::default()
                            },
                        ],
                        start: 0.9,
                        end: 1.0,
                        ..Default::default()
                    }],
                    minimum: 0.0,
                    maximum: 1.0,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out, inc, _) =
            curves_from_proto_preset_with_context(&p_rev, true, Some(16), Some(125.0), Some(125.0));
        let rev = out.reverb.as_ref().expect("reverb curves expected");
        assert!(
            (eval_curves(rev.brightness.as_ref().unwrap(), 0.5).unwrap() - 0.6928).abs() < 1e-6
        );
        assert!((eval_curves(rev.damping.as_ref().unwrap(), 0.5).unwrap() - 0.1).abs() < 1e-6);
        assert!(
            (eval_curves(rev.decay_time_ms.as_ref().unwrap(), 0.5).unwrap() - 7260.0).abs() < 1e-6
        );
        assert!((eval_curves(rev.room_size.as_ref().unwrap(), 0.5).unwrap() - 0.5).abs() < 1e-6);
        assert!((eval_curves(rev.send_level.as_ref().unwrap(), 0.5).unwrap() - 1.0).abs() < 1e-6);
        assert!((eval_curves(rev.dry_wet.as_ref().unwrap(), 1.0).unwrap() - 0.51).abs() < 1e-6);
        assert!(
            (eval_curves(out.roll_time_ms.as_ref().unwrap(), 0.5).unwrap() - 7680.0).abs() < 1e-6
        );
        assert!(inc.reverb.is_none());
        assert!(inc.roll_time_ms.is_none());

        // Echo out: fx=7 (3/4 beat @ 130 BPM = 346.1538 ms) and fx=11 (1 beat @ 128 BPM = 468.75 ms).
        let p_echo7 = Preset {
            id: 18,
            fx_style_override: MessageField::some(FxStyle {
                id: 7,
                ..Default::default()
            }),
            looping_style_override: MessageField::some(LoopingStyle {
                id: 2, // 1 bar = 4 beats
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out7, _, _) = curves_from_proto_preset_with_context(
            &p_echo7,
            true,
            Some(16),
            Some(130.0),
            Some(130.0),
        );
        let e7 = out7.echo.as_ref().unwrap();
        assert!(
            (eval_curves(e7.delay_time_ms.as_ref().unwrap(), 0.5).unwrap()
                - (0.75 * 60_000.0 / 130.0))
                .abs()
                < 1e-6
        );
        assert!((eval_curves(e7.feedback.as_ref().unwrap(), 0.5).unwrap() - 0.67).abs() < 1e-6);
        assert!(
            (eval_curves(out7.roll_time_ms.as_ref().unwrap(), 0.5).unwrap()
                - (4.0 * 60_000.0 / 130.0))
                .abs()
                < 1e-6
        );

        // On a tempo ramp (120 -> 132 BPM), Beat Roll locks to native bpm_a (120) pre-stretcher
        // while Echo Out locks to bpm_b_effective (132) so post-overlap repeats match Deck B!
        let (out_ramp, _, _) = curves_from_proto_preset_with_context(
            &p_echo7,
            true,
            Some(8),
            Some(120.0),
            Some(132.0),
        );
        assert!(
            (eval_curves(out_ramp.roll_time_ms.as_ref().unwrap(), 0.5).unwrap()
                - (4.0 * 60_000.0 / 120.0))
                .abs()
                < 1e-6
        );
        assert!(
            (eval_curves(
                out_ramp
                    .echo
                    .as_ref()
                    .unwrap()
                    .delay_time_ms
                    .as_ref()
                    .unwrap(),
                0.5
            )
            .unwrap()
                - (0.75 * 60_000.0 / 132.0))
                .abs()
                < 1e-6
        );

        let p_echo11 = Preset {
            id: 5,
            fx_style_override: MessageField::some(FxStyle {
                id: 11,
                ..Default::default()
            }),
            ..Default::default()
        };
        let (out11, _, _) = curves_from_proto_preset_with_context(
            &p_echo11,
            true,
            Some(16),
            Some(128.0),
            Some(128.0),
        );
        let e11 = out11.echo.as_ref().unwrap();
        assert!(
            (eval_curves(e11.delay_time_ms.as_ref().unwrap(), 0.5).unwrap() - 468.75).abs() < 1e-6
        );
    }
}
