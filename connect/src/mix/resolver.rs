//! Transition metadata resolution, Spotify `transition_recipe` decoding,
//! and client-side Auto DJ transition synthesis.

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

use data_encoding::{BASE64, BASE64_NOPAD, BASE64URL, BASE64URL_NOPAD};
use protobuf::Message;

use crate::{
    core::{Session, SpotifyId, SpotifyUri, spclient::ExtendedMetadataEntry},
    mix::{
        MixConfig, MixMode,
        presets::{
            BuiltinPreset, bipolar_eq_semantics, bipolar_resonance_semantics,
            curves_for_builtin_preset_bars, curves_from_proto_preset_with_context,
        },
    },
    playback::{
        SAMPLE_RATE,
        mix::{
            AutomationCurve, AutomationCurves, BeatGrid, BeatMarker, CurveInterpolation,
            CurvePoint, DeckCurves, EchoCurves, ReverbCurves, TempoPlan, TimeStretchMode,
            TransitionSpec, beat_clock::fold_bpm_octave,
        },
    },
    protocol::{
        audio_attributes_v2::AudioAttributes,
        automix_mode::{AutomixMode, AutomixStyle},
        cuepoints::{Cuepoint, Cuepoints, Origin},
        extension_kind::ExtensionKind,
        mix_beats::Beats,
        mix_state::MixState,
        mix_vocal_activity::VocalActivity,
        mixability::Mixability,
        player::ProvidedTrack,
        playlist4_external::SelectedListContent,
        transition::{BeatmatchPreference, Transition},
    },
};

const MAX_CACHED_TRACKS: usize = 128;
const MAX_CACHED_CONTEXTS: usize = 32;
const DEFAULT_FALLBACK_FADE_MS: u64 = 5_000;
const MAX_OVERLAP_SEC: f64 = 32.0;

/// Metadata keys checked on [`ProvidedTrack::metadata`] for user-made or backend transition recipes.
const RECIPE_METADATA_KEYS: &[&str] = &[
    "transition_recipe",
    "automix.transition_recipe",
    "automix.auto_transition_recipe",
    "mix.transition_recipe",
];

/// Cached Spotify Mix analysis metadata for one track.
#[derive(Debug, Clone, Default)]
pub struct TrackMixMetadata {
    /// Track duration in milliseconds (from `ConnectState` or audio analysis fallback).
    pub duration_ms: u32,
    /// Estimated tempo in beats per minute.
    pub bpm: Option<f64>,
    /// Camelot musical key notation (e.g. `"2B"`, `"11A"`).
    pub camelot_key: Option<String>,
    /// Per-beat timing grid from `ExtensionKind::BEATS`.
    pub beats: Option<BeatGrid>,
    /// Beat-grid hash used to validate cached transitions.
    pub beats_hash: Option<String>,
    /// Fade-in / fade-out cuepoint candidates from `ExtensionKind::CUEPOINTS`.
    pub cuepoints: Option<Cuepoints>,
    /// Windowed vocal presence probabilities from `ExtensionKind::VOCAL_ACTIVITY`.
    pub vocal_activity: Option<VocalActivity>,
    /// Whether Spotify considers this track suitable for mixing.
    pub mixable: Option<bool>,
    /// Genre-derived beatmatchability score in `[0.0, 1.0]`.
    pub beatmatchability: Option<f64>,
    /// Legacy/hint automix style from `ExtensionKind::AUTOMIX_MODE`.
    pub automix_style: Option<AutomixStyle>,
}

/// Tri-state Mix mode signal extracted from Connect `modes`, context metadata, and track metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextMixSignal {
    /// Context/session explicitly enables Mix transitions.
    Enabled,
    /// User/session explicitly toggled Mix OFF (must override playlist `MIX_STATE.is_mixed` in Auto mode).
    Disabled,
    /// No explicit signal in Connect state; consult playlist `MIX_STATE`.
    Unspecified,
}

/// Request snapshot captured from `ConnectState` to resolve the upcoming `(current -> next)` transition.
#[derive(Debug, Clone)]
pub struct TransitionResolveRequest {
    /// Monotonic generation ID used to drop stale async resolutions.
    pub generation: u64,
    /// Active context URI (e.g. `spotify:playlist:...`).
    pub context_uri: String,
    /// Whether `ConnectState` modes or context metadata signal Mix ON, OFF, or unspecified.
    pub context_mix_signal: ContextMixSignal,
    /// Outgoing track URI.
    pub current_track_id: SpotifyUri,
    /// Outgoing track playlist row UID (when available).
    pub current_row_uid: String,
    /// Outgoing track duration in milliseconds (0 if unknown yet).
    pub current_duration_ms: u32,
    /// Outgoing track metadata map from `ProvidedTrack`.
    pub current_metadata: HashMap<String, String>,
    /// Incoming track URI.
    pub next_track_id: SpotifyUri,
    /// Incoming track playlist row UID (when available).
    pub next_row_uid: String,
    /// Incoming track duration in milliseconds (0 if unknown yet).
    pub next_duration_ms: u32,
    /// Incoming track metadata map from `ProvidedTrack`.
    pub next_metadata: HashMap<String, String>,
}

/// Resolved result sent back from the background resolver to `SpircTask`.
#[derive(Debug, Clone)]
pub struct TransitionResolveResult {
    /// Generation ID echoed from [`TransitionResolveRequest::generation`].
    pub generation: u64,
    /// Outgoing track URI this transition was resolved for.
    pub current_track_id: SpotifyUri,
    /// Incoming track URI this transition was resolved for.
    pub next_track_id: SpotifyUri,
    /// Resolved transition specification, or `None` for normal gapless playback.
    pub spec: Option<TransitionSpec>,
}

/// Classify whether Connect state `modes`, context metadata, or track metadata explicitly enable
/// or disable Mix mode. Session `modes` takes highest precedence so turning Mix OFF overrides
/// static playlist `MIX_STATE.is_mixed` or previously transferred `audio.fade_*` metadata.
pub fn classify_context_mix_signal(
    modes: Option<&HashMap<String, String>>,
    context_metadata: Option<&HashMap<String, String>>,
    current_track: Option<&ProvidedTrack>,
    next_track: Option<&ProvidedTrack>,
) -> ContextMixSignal {
    let classify_map = |m: &HashMap<String, String>| -> ContextMixSignal {
        if let Some(v) = m.get("automix.mode") {
            let l = v.trim().to_ascii_lowercase();
            if matches!(l.as_str(), "mixed" | "on" | "true" | "auto") {
                return ContextMixSignal::Enabled;
            }
            if matches!(l.as_str(), "off" | "none" | "disabled" | "false") {
                return ContextMixSignal::Disabled;
            }
        }
        if let Some(v) = m.get("mix") {
            let l = v.trim().to_ascii_lowercase();
            if matches!(l.as_str(), "on" | "true" | "mixed") {
                return ContextMixSignal::Enabled;
            }
            if matches!(l.as_str(), "off" | "false" | "disabled" | "none") {
                return ContextMixSignal::Disabled;
            }
        }
        for key in ["is_mixed", "mixer_enabled"] {
            if let Some(v) = m.get(key) {
                let l = v.trim().to_ascii_lowercase();
                if l == "true" || l == "1" {
                    return ContextMixSignal::Enabled;
                }
                if l == "false" || l == "0" {
                    return ContextMixSignal::Disabled;
                }
            }
        }
        ContextMixSignal::Unspecified
    };

    if let Some(m) = modes {
        let sig = classify_map(m);
        if sig != ContextMixSignal::Unspecified {
            return sig;
        }
    }
    if let Some(m) = context_metadata {
        let sig = classify_map(m);
        if sig != ContextMixSignal::Unspecified {
            return sig;
        }
    }

    let has_track_mix_data = |t: &ProvidedTrack| {
        RECIPE_METADATA_KEYS
            .iter()
            .any(|k| t.metadata.get(*k).is_some_and(|v| !v.is_empty()))
            || t.metadata
                .get("audio.fade_out_start_time")
                .is_some_and(|v| !v.is_empty())
            || t.metadata
                .get("audio.fade_in_start_time")
                .is_some_and(|v| !v.is_empty())
    };
    if current_track.is_some_and(has_track_mix_data) || next_track.is_some_and(has_track_mix_data) {
        ContextMixSignal::Enabled
    } else {
        ContextMixSignal::Unspecified
    }
}

/// Decode a base64-encoded `spotify.automix.proto.Transition` (`transition_recipe`).
pub fn decode_transition_recipe(encoded: &str) -> Option<Transition> {
    let trimmed = encoded.trim();
    if trimmed.is_empty() {
        return None;
    }
    for enc in [BASE64, BASE64_NOPAD, BASE64URL, BASE64URL_NOPAD] {
        if let Ok(bytes) = enc.decode(trimmed.as_bytes()) {
            if let Ok(transition) = Transition::parse_from_bytes(&bytes) {
                if transition.overlap.is_some() {
                    return Some(transition);
                }
            }
        }
    }
    None
}

/// Parse a Camelot key string such as `"2B"` or `"11A"` into `(hour 1..=12, is_major)`.
pub fn parse_camelot_key(key: &str) -> Option<(u8, bool)> {
    let s = key.trim().to_ascii_uppercase();
    if s.len() < 2 || s.len() > 3 {
        return None;
    }
    let mode_char = s.chars().last()?;
    let is_major = match mode_char {
        'A' => false,
        'B' => true,
        _ => return None,
    };
    let num: u8 = s[..s.len() - 1].parse().ok()?;
    if (1..=12).contains(&num) {
        Some((num, is_major))
    } else {
        None
    }
}

/// Harmonic compatibility tier on the Camelot wheel (`0` = identical, `1` = +/- 1 or relative A/B,
/// `2` = energy boost +/- 2, `3` = distant/clashing).
pub fn camelot_compatibility_tier(key_a: Option<&str>, key_b: Option<&str>) -> u8 {
    let (Some((na, ma)), Some((nb, mb))) = (
        key_a.and_then(parse_camelot_key),
        key_b.and_then(parse_camelot_key),
    ) else {
        return 1; // Neutral when key metadata is absent.
    };
    let diff = na.abs_diff(nb);
    let wheel_dist = diff.min(12 - diff);
    match (wheel_dist, ma == mb) {
        (0, true) => 0,
        (0, false) | (1, true) => 1,
        (2, true) | (1, false) => 2,
        _ => 3,
    }
}

#[inline]
fn ms_to_frames(ms: u64) -> u64 {
    (ms.saturating_mul(u64::from(SAMPLE_RATE))) / 1000
}

#[inline]
fn sec_to_frames(sec: f64) -> u64 {
    (sec.max(0.0) * f64::from(SAMPLE_RATE)).round() as u64
}

/// Track identity and cached analysis metadata passed to [`transition_proto_to_spec`].
#[derive(Debug, Clone, Copy)]
pub struct TrackTransitionContext<'a> {
    /// Canonical Spotify track URI (empty to skip URI validation).
    pub track_uri: &'a str,
    /// Playlist row UID (empty to skip row validation).
    pub row_uid: &'a str,
    /// Cached track analysis metadata.
    pub meta: &'a TrackMixMetadata,
}

/// Track's intrinsic unstretched tempo (BPM).
#[derive(Debug, Clone, Copy, PartialEq)]
struct NativeBpm(f64);

/// Matched tempo carried on Spotify's wire `Overlap` (`bpm_a == bpm_b` on beatmatched recipes).
#[derive(Debug, Clone, Copy, PartialEq)]
struct MatchedBpm(f64);

/// Playback speed multiplier (`matched_bpm / native_bpm`) carried on Spotify's wire `Overlap`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PlaybackSpeed(f64);

impl PlaybackSpeed {
    fn from_wire(speed_opt: Option<f32>, item_speed: f64) -> Self {
        let mut s = 1.0;
        if let Some(sp) = speed_opt {
            let sp = f64::from(sp);
            if sp.is_finite() && (0.5..=2.0).contains(&sp) {
                s *= sp;
            }
        }
        if item_speed.is_finite() && (0.5..=2.0).contains(&item_speed) {
            s *= item_speed;
        }
        Self(s)
    }
}

impl MatchedBpm {
    /// Recover the track's native BPM by dividing out the wire playback speed multiplier.
    #[inline]
    fn to_native(self, speed: PlaybackSpeed) -> NativeBpm {
        NativeBpm(self.0 / speed.0)
    }
}

/// Translate an explicit Spotify [`Transition`] protobuf message (from a user-made
/// `transition_recipe` or backend payload) into a [`TransitionSpec`].
///
/// Validates track URIs and playlist row UIDs when present so reordered playlists never apply
/// a stale transition recipe to the wrong adjacent track pair.
pub fn transition_proto_to_spec(
    proto: &Transition,
    track_a: TrackTransitionContext<'_>,
    track_b: TrackTransitionContext<'_>,
    config: &MixConfig,
) -> Option<TransitionSpec> {
    let overlap = proto.overlap.as_ref()?;
    let track_a_uri = track_a.track_uri;
    let row_a_uid = track_a.row_uid;
    let meta_a = track_a.meta;
    let track_b_uri = track_b.track_uri;
    let row_b_uid = track_b.row_uid;
    let meta_b = track_b.meta;

    if !overlap.track_a_uri.is_empty() && overlap.track_a_uri != track_a_uri {
        debug!(
            "Skipping transition recipe: track_a_uri mismatch ({} != {track_a_uri})",
            overlap.track_a_uri
        );
        return None;
    }
    if !overlap.track_b_uri.is_empty() && overlap.track_b_uri != track_b_uri {
        debug!(
            "Skipping transition recipe: track_b_uri mismatch ({} != {track_b_uri})",
            overlap.track_b_uri
        );
        return None;
    }
    if !overlap.track_a_row_id.is_empty()
        && !row_a_uid.is_empty()
        && overlap.track_a_row_id != row_a_uid
    {
        debug!(
            "Skipping transition recipe: track_a_row_id mismatch ({} != {row_a_uid})",
            overlap.track_a_row_id
        );
        return None;
    }
    if !overlap.track_b_row_id.is_empty()
        && !row_b_uid.is_empty()
        && overlap.track_b_row_id != row_b_uid
    {
        debug!(
            "Skipping transition recipe: track_b_row_id mismatch ({} != {row_b_uid})",
            overlap.track_b_row_id
        );
        return None;
    }

    let start_a_ms = overlap.start_a_ms.max(0) as u64;
    let start_b_ms = overlap.start_b_ms.max(0) as u64;
    let duration_ms = overlap.duration_ms.max(0) as u64;
    if duration_ms < 250 {
        return None;
    }

    let want_beatmatch = match proto.beatmatch_preference.enum_value_or_default() {
        BeatmatchPreference::BEATMATCH_PREFERENCE_OFF => false,
        BeatmatchPreference::BEATMATCH_PREFERENCE_ON => true,
        BeatmatchPreference::BEATMATCH_PREFERENCE_AUTO => overlap.is_beatmatched,
    };

    let duration_bars = overlap
        .duration_bars
        .filter(|&bars| bars > 0)
        .map(|bars| bars as u32);

    let bpm_a: Option<NativeBpm> = if overlap.bpm_a > 20.0 {
        let speed_a = PlaybackSpeed::from_wire(overlap.speed_a, overlap.item_speed_a);
        Some(MatchedBpm(f64::from(overlap.bpm_a)).to_native(speed_a))
    } else {
        meta_a.bpm.map(NativeBpm)
    };
    let bpm_b: Option<NativeBpm> = if overlap.bpm_b > 20.0 {
        let speed_b = PlaybackSpeed::from_wire(overlap.speed_b, overlap.item_speed_b);
        Some(MatchedBpm(f64::from(overlap.bpm_b)).to_native(speed_b))
    } else {
        meta_b.bpm.map(NativeBpm)
    };

    let echo_bpm = match (want_beatmatch, bpm_a, bpm_b) {
        (true, Some(NativeBpm(ba)), Some(NativeBpm(bb))) => {
            Some(librespot_playback::mix::beat_clock::fold_bpm_octave(ba, bb))
        }
        (_, Some(NativeBpm(ba)), _) => Some(ba),
        _ => None,
    };

    let (out_curves, in_curves, handoff_fraction) = proto
        .preset
        .as_ref()
        .map(|p| {
            curves_from_proto_preset_with_context(
                p,
                want_beatmatch,
                duration_bars,
                bpm_a.map(|b| b.0),
                echo_bpm,
            )
        })
        .unwrap_or_else(|| {
            let (o, i) = curves_for_builtin_preset_bars(BuiltinPreset::BassSwap, duration_bars);
            (o, i, BuiltinPreset::BassSwap.handoff_fraction())
        });

    let beats_per_bar = meta_a
        .beats
        .as_ref()
        .map(|g| g.beats_per_bar)
        .filter(|&b| b > 0)
        .unwrap_or(4);
    let duration_beats = overlap
        .duration_bars
        .filter(|&bars| bars > 0)
        .map(|bars| f64::from(bars) * f64::from(beats_per_bar));

    let tempo = if want_beatmatch && config.stretch_mode != TimeStretchMode::Off {
        if let (Some(NativeBpm(ba)), Some(NativeBpm(bb))) = (bpm_a, bpm_b) {
            Some(TempoPlan {
                bpm_a: ba,
                bpm_b: bb,
                beatmatched: true,
                max_bpm_ratio: config.max_bpm_ratio,
                beats_a: meta_a.beats.clone(),
                beats_b: meta_b.beats.clone(),
                stretch_mode: config.stretch_mode,
            })
        } else {
            None
        }
    } else {
        None
    };

    Some(TransitionSpec {
        start_a_frame: ms_to_frames(start_a_ms),
        start_b_frame: ms_to_frames(start_b_ms),
        duration_frames: ms_to_frames(duration_ms),
        duration_beats,
        handoff_fraction,
        tempo,
        out_curves,
        in_curves,
        eq_topology: config.eq_topology,
    })
}

/// Parse Spotify's `audio.fade_*` JSON curve array into protocol-agnostic [`AutomationCurves`]
/// bounded to `[0.0, 1.0]`.
///
/// Expected schema (as transferred on `ProvidedTrack.metadata`):
/// `[{"start_point": 0.0, "end_point": 0.5, "fade_curve": [{"x": 0.0, "y": 1.0}, ...]}, ...]`.
/// Two-point segments are piecewise linear; 4-point (and `3k + 1`-point) segments are cubic Bézier.
pub fn parse_fade_json_curves(raw_json: &str) -> Option<AutomationCurves> {
    parse_fade_json_curves_bounded(raw_json, 0.0, 1.0)
}

/// Like [`parse_fade_json_curves`], with explicit `[minimum, maximum]` evaluation bounds
/// (used for millisecond curves such as echo delay, reverb decay, and loop/roll time).
pub fn parse_fade_json_curves_bounded(
    raw_json: &str,
    minimum: f64,
    maximum: f64,
) -> Option<AutomationCurves> {
    let val: serde_json::Value = serde_json::from_str(raw_json).ok()?;
    let arr = val.as_array()?;
    if arr.is_empty() {
        return None;
    }

    let mut curves = Vec::with_capacity(arr.len());
    for seg in arr {
        let start = seg.get("start_point")?.as_f64()?;
        let end = seg.get("end_point")?.as_f64()?;
        if !start.is_finite() || !end.is_finite() || end < start {
            return None;
        }
        let pts_arr = seg.get("fade_curve")?.as_array()?;
        if pts_arr.is_empty() {
            continue;
        }
        let mut points = Vec::with_capacity(pts_arr.len());
        for pt in pts_arr {
            let x = pt.get("x")?.as_f64()?;
            let y = pt.get("y")?.as_f64()?;
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            points.push(CurvePoint { x, y });
        }
        let interpolation = if points.len() >= 4 && (points.len() - 1) % 3 == 0 {
            CurveInterpolation::CubicBezier
        } else {
            CurveInterpolation::Linear
        };
        curves.push(AutomationCurve {
            points,
            start,
            end,
            interpolation,
        });
    }

    if curves.is_empty() {
        return None;
    }

    Some(AutomationCurves {
        curves,
        minimum,
        maximum,
    })
}

fn parse_ms_meta(map: &HashMap<String, String>, key: &str) -> Option<u64> {
    let raw = map.get(key)?.trim();
    if raw.is_empty() {
        return None;
    }
    raw.parse::<u64>().ok().or_else(|| {
        raw.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v.round() as u64)
    })
}

fn parse_deck_fade_curves(map: &HashMap<String, String>, dir: &str) -> DeckCurves {
    const MAX_MS_BOUND: f64 = 30_000.0;
    let key = |suffix: &str| format!("audio.fade_{dir}_{suffix}");

    let echo_delay = map
        .get(&key("echo_delay_time_curves"))
        .and_then(|s| parse_fade_json_curves_bounded(s, 0.0, MAX_MS_BOUND));
    let echo_dw = map
        .get(&key("echo_dry_wet_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let echo_fb = map
        .get(&key("echo_feedback_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let echo_send = map
        .get(&key("echo_send_level_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let echo =
        if echo_delay.is_some() || echo_dw.is_some() || echo_fb.is_some() || echo_send.is_some() {
            Some(EchoCurves {
                delay_time_ms: echo_delay,
                dry_wet: echo_dw,
                feedback: echo_fb,
                send_level: echo_send,
            })
        } else {
            None
        };

    let rev_bright = map
        .get(&key("reverb_brightness_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let rev_damp = map
        .get(&key("reverb_damping_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let rev_decay = map
        .get(&key("reverb_decay_time_curves"))
        .and_then(|s| parse_fade_json_curves_bounded(s, 0.0, MAX_MS_BOUND));
    let rev_dw = map
        .get(&key("reverb_dry_wet_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let rev_room = map
        .get(&key("reverb_room_size_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let rev_send = map
        .get(&key("reverb_send_level_curves"))
        .and_then(|s| parse_fade_json_curves(s));
    let reverb = if rev_bright.is_some()
        || rev_damp.is_some()
        || rev_decay.is_some()
        || rev_dw.is_some()
        || rev_room.is_some()
        || rev_send.is_some()
    {
        Some(ReverbCurves {
            brightness: rev_bright,
            damping: rev_damp,
            decay_time_ms: rev_decay,
            dry_wet: rev_dw,
            room_size: rev_room,
            send_level: rev_send,
        })
    } else {
        None
    };

    let roll_time_ms = map
        .get(&key("roll_time_curves"))
        .and_then(|s| parse_fade_json_curves_bounded(s, 0.0, MAX_MS_BOUND));

    let mut deck = DeckCurves {
        volume: map
            .get(&key("curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        eq_low: map
            .get(&key("eq_low_gain_curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        eq_mid: map
            .get(&key("eq_mid_gain_curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        eq_high: map
            .get(&key("eq_high_gain_curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        filter_cutoff: map
            .get(&key("filter_cutoff_curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        filter_resonance: map
            .get(&key("filter_resonance_curves"))
            .and_then(|s| parse_fade_json_curves(s)),
        echo,
        reverb,
        roll_time_ms,
        ..Default::default()
    };

    if deck.eq_low.is_some() || deck.eq_mid.is_some() || deck.eq_high.is_some() {
        deck.eq_semantics = Some(bipolar_eq_semantics());
    }
    if deck.filter_resonance.is_some() {
        deck.filter_resonance_semantics = Some(bipolar_resonance_semantics());
    }
    deck
}

/// Build a [`TransitionSpec`] from Spotify's pre-computed `audio.fade_*` track metadata
/// (sent on `ProvidedTrack.metadata` during Connect playback transfer).
///
/// Enforces pair consistency via `audio.fade_out_uri` (when present) and `audio.fade_overlap`
/// matching `audio.fade_out_duration` within 500 ms so manual queue insertions or reorders
/// cleanly fall back to Auto DJ synthesis instead of applying stale curves to the wrong track.
pub fn transition_from_fade_metadata(
    track_a: TrackTransitionContext<'_>,
    meta_a_map: &HashMap<String, String>,
    track_b: TrackTransitionContext<'_>,
    meta_b_map: &HashMap<String, String>,
    config: &MixConfig,
) -> Option<TransitionSpec> {
    let start_a_ms = parse_ms_meta(meta_a_map, "audio.fade_out_start_time")?;
    let fade_out_dur_ms = parse_ms_meta(meta_a_map, "audio.fade_out_duration")?;
    if !(250..=45_000).contains(&fade_out_dur_ms) {
        return None;
    }

    if let Some(target_uri) = meta_a_map.get("audio.fade_out_uri") {
        if !target_uri.is_empty()
            && !track_b.track_uri.is_empty()
            && target_uri != track_b.track_uri
        {
            debug!(
                "Skipping transferred fade metadata: audio.fade_out_uri mismatch ({target_uri} != {})",
                track_b.track_uri
            );
            return None;
        }
    }

    let fade_overlap_ms = parse_ms_meta(meta_b_map, "audio.fade_overlap");
    let fade_in_dur_ms = parse_ms_meta(meta_b_map, "audio.fade_in_duration");
    if fade_overlap_ms.is_none() && fade_in_dur_ms.is_none() {
        return None;
    }

    if let Some(overlap_ms) = fade_overlap_ms {
        if overlap_ms.abs_diff(fade_out_dur_ms) > 500 {
            debug!(
                "Skipping transferred fade metadata: fade_overlap ({overlap_ms} ms) != fade_out_duration ({fade_out_dur_ms} ms)"
            );
            return None;
        }
    }

    let start_b_ms = parse_ms_meta(meta_b_map, "audio.fade_in_start_time").unwrap_or(0);
    let fade_in_dur_ms =
        fade_in_dur_ms.unwrap_or_else(|| fade_overlap_ms.unwrap_or(fade_out_dur_ms));
    if !(250..=45_000).contains(&fade_in_dur_ms) {
        return None;
    }

    let out_curves = parse_deck_fade_curves(meta_a_map, "out");
    let in_curves = parse_deck_fade_curves(meta_b_map, "in");

    let bpm_a = effective_bpm(track_a.meta);
    let bpm_b = effective_bpm(track_b.meta);
    let beatmatchable_genre = track_a.meta.beatmatchability.unwrap_or(1.0) >= 0.25
        && track_b.meta.beatmatchability.unwrap_or(1.0) >= 0.25;

    let (tempo, duration_beats, duration_ms) = match (bpm_a, bpm_b) {
        (Some(ba), Some(bb)) if config.stretch_mode != TimeStretchMode::Off => {
            let folded_b = fold_bpm_octave(ba, bb);
            let bpm_ratio = (folded_b / ba).max(ba / folded_b);
            let dur_ratio = fade_out_dur_ms as f64 / fade_in_dur_ms as f64;
            let expected_dur_ratio = folded_b / ba;
            let durations_match_bpm = fade_out_dur_ms != fade_in_dur_ms
                && (dur_ratio / expected_dur_ratio - 1.0).abs() <= 0.06;
            let same_bpm_beatmatched =
                (ba - folded_b).abs() <= 0.75 && beatmatchable_genre && fade_out_dur_ms >= 4_000;

            if bpm_ratio <= config.max_bpm_ratio.max(1.0)
                && (durations_match_bpm || same_bpm_beatmatched)
            {
                let beats_per_bar = track_a
                    .meta
                    .beats
                    .as_ref()
                    .map(|g| g.beats_per_bar)
                    .filter(|&b| b == 3 || b == 4)
                    .unwrap_or(4);
                let raw_beats = (fade_out_dur_ms as f64 / 1000.0) * ba / 60.0;
                let nearest_bar_beats =
                    (raw_beats / f64::from(beats_per_bar)).round() * f64::from(beats_per_bar);
                let snapped_beats = if nearest_bar_beats >= f64::from(beats_per_bar)
                    && (raw_beats - nearest_bar_beats).abs() <= 0.75
                {
                    Some(nearest_bar_beats)
                } else if raw_beats >= 4.0 {
                    Some(raw_beats.round())
                } else {
                    None
                };

                let avg_dur_ms = (fade_out_dur_ms + fade_in_dur_ms) / 2;
                (
                    Some(TempoPlan {
                        bpm_a: ba,
                        bpm_b: bb,
                        beatmatched: true,
                        max_bpm_ratio: config.max_bpm_ratio,
                        beats_a: track_a.meta.beats.clone(),
                        beats_b: track_b.meta.beats.clone(),
                        stretch_mode: config.stretch_mode,
                    }),
                    snapped_beats,
                    avg_dur_ms,
                )
            } else {
                (None, None, fade_overlap_ms.unwrap_or(fade_out_dur_ms))
            }
        }
        _ => (None, None, fade_overlap_ms.unwrap_or(fade_out_dur_ms)),
    };

    Some(TransitionSpec {
        start_a_frame: ms_to_frames(start_a_ms),
        start_b_frame: ms_to_frames(start_b_ms),
        duration_frames: ms_to_frames(duration_ms),
        duration_beats,
        handoff_fraction: 0.5,
        tempo,
        out_curves,
        in_curves,
        eq_topology: config.eq_topology,
    })
}

/// If Connect transfer metadata carries pair-consistent `audio.fade_*_curves` whose timing
/// matches `proto.overlap` within 50 ms, prefer those transferred curves on `spec` while keeping
/// the recipe's exact timing, beat count, and `TempoPlan`.
///
/// This guarantees exact curve parity with the controlling Spotify client even if a future
/// mobile release introduces an unmapped preset or style ID, while ignoring stale or
/// relink-fallback wire metadata whose timing disagrees with the recipe.
fn apply_matching_transferred_wire_curves(
    spec: &mut TransitionSpec,
    proto: &Transition,
    track_b_uri: &str,
    meta_a_map: &HashMap<String, String>,
    meta_b_map: &HashMap<String, String>,
) -> bool {
    let Some(overlap) = proto.overlap.as_ref() else {
        return false;
    };
    let Some(wire_start_a_ms) = parse_ms_meta(meta_a_map, "audio.fade_out_start_time") else {
        return false;
    };
    let Some(wire_dur_a_ms) = parse_ms_meta(meta_a_map, "audio.fade_out_duration") else {
        return false;
    };

    let recipe_start_a_ms = overlap.start_a_ms.max(0) as u64;
    let recipe_dur_ms = overlap.duration_ms.max(0) as u64;
    if wire_start_a_ms.abs_diff(recipe_start_a_ms) > 50
        || wire_dur_a_ms.abs_diff(recipe_dur_ms) > 50
    {
        return false;
    }

    if let Some(target_uri) = meta_a_map.get("audio.fade_out_uri") {
        if !target_uri.is_empty() && !track_b_uri.is_empty() && target_uri != track_b_uri {
            return false;
        }
    }

    if let Some(overlap_ms) = parse_ms_meta(meta_b_map, "audio.fade_overlap") {
        if overlap_ms.abs_diff(wire_dur_a_ms) > 500 {
            return false;
        }
    }

    if let Some(wire_start_b_ms) = parse_ms_meta(meta_b_map, "audio.fade_in_start_time") {
        let recipe_start_b_ms = overlap.start_b_ms.max(0) as u64;
        if wire_start_b_ms.abs_diff(recipe_start_b_ms) > 50 {
            return false;
        }
    }

    let wire_out = parse_deck_fade_curves(meta_a_map, "out");
    let wire_in = parse_deck_fade_curves(meta_b_map, "in");
    if wire_out.volume.is_none() || wire_in.volume.is_none() {
        return false;
    }

    spec.out_curves = wire_out;
    spec.in_curves = wire_in;
    true
}

/// Estimate effective BPM from `AudioAttributes`, `Cuepoints`, or median `BeatGrid` spacing.
fn effective_bpm(meta: &TrackMixMetadata) -> Option<f64> {
    if let Some(bpm) = meta.bpm.filter(|&b| (30.0..=260.0).contains(&b)) {
        return Some(bpm);
    }
    if let Some(ref cues) = meta.cuepoints {
        for c in cues
            .best_fade_out_cuepoint
            .as_ref()
            .into_iter()
            .chain(cues.best_fade_in_cuepoint.as_ref())
        {
            let b = f64::from(c.tempo_bpm);
            if (30.0..=260.0).contains(&b) {
                return Some(b);
            }
        }
    }
    if let Some(ref grid) = meta.beats {
        if grid.beats.len() >= 4 {
            let mut durs: Vec<f64> = grid
                .beats
                .windows(2)
                .map(|w| w[1].time_sec - w[0].time_sec)
                .filter(|&d| (0.2..=2.0).contains(&d))
                .collect();
            if !durs.is_empty() {
                durs.sort_by(f64::total_cmp);
                let med = durs[durs.len() / 2];
                return Some(60.0 / med);
            }
        }
    }
    None
}

/// Snap a cue timestamp (seconds) to the nearest high-confidence downbeat (`beat_in_bar == 1`)
/// within `max_snap_sec`, falling back to nearest beat if no downbeat is nearby.
fn snap_to_downbeat(grid: &BeatGrid, target_sec: f64, max_snap_sec: f64) -> f64 {
    if grid.beats.is_empty() {
        return target_sec;
    }
    let best_downbeat = grid
        .beats
        .iter()
        .filter(|b| b.beat_in_bar == 1 && (b.time_sec - target_sec).abs() <= max_snap_sec)
        .min_by(|a, b| {
            let sa = (a.time_sec - target_sec).abs() - f64::from(a.downbeat_confidence) * 0.25;
            let sb = (b.time_sec - target_sec).abs() - f64::from(b.downbeat_confidence) * 0.25;
            sa.total_cmp(&sb)
        });
    if let Some(db) = best_downbeat {
        return db.time_sec;
    }
    grid.beats
        .iter()
        .filter(|b| (b.time_sec - target_sec).abs() <= max_snap_sec)
        .min_by(|a, b| {
            (a.time_sec - target_sec)
                .abs()
                .total_cmp(&(b.time_sec - target_sec).abs())
        })
        .map(|b| b.time_sec)
        .unwrap_or(target_sec)
}

/// Evaluate vocal probability in `[0.0, 1.0]` at timestamp `sec`.
fn vocal_prob_at(va: &VocalActivity, sec: f64) -> f64 {
    if va.vocal_activity_probabilities.is_empty()
        || va.source_sample_rate_hz <= 0.0
        || va.samples_between_windows <= 0
    {
        return 0.0;
    }
    let sample = sec * f64::from(va.source_sample_rate_hz);
    let idx = ((sample - f64::from(va.first_window_sample_start))
        / f64::from(va.samples_between_windows))
    .round() as isize;
    if idx < 0 || idx as usize >= va.vocal_activity_probabilities.len() {
        return 0.0;
    }
    // Spotify encodes `vocal_activity_probabilities` as integer percentages in `[0, 100]`.
    (f64::from(va.vocal_activity_probabilities[idx as usize]) / 100.0).clamp(0.0, 1.0)
}

/// Estimate dense vocal clash energy `mean_u(v_a(sa + u * dur_a) * v_b(sb + u * dur_b))`
/// over an overlap window (~50 ms integration step, eliminating 16-point aliasing score noise).
pub fn vocal_clash_score_pair(
    va_a: Option<&VocalActivity>,
    va_b: Option<&VocalActivity>,
    start_a_sec: f64,
    start_b_sec: f64,
    dur_a_sec: f64,
    dur_b_sec: f64,
) -> f64 {
    let (Some(a), Some(b)) = (va_a, va_b) else {
        return 0.0;
    };
    let span = dur_a_sec.max(dur_b_sec).max(0.0);
    if span <= 0.0 {
        return 0.0;
    }
    let steps = ((span / 0.05).ceil() as usize).clamp(32, 800);
    let mut sum = 0.0;
    for i in 0..steps {
        let u = (i as f64 + 0.5) / steps as f64;
        sum += vocal_prob_at(a, start_a_sec + u * dur_a_sec)
            * vocal_prob_at(b, start_b_sec + u * dur_b_sec);
    }
    sum / steps as f64
}

/// Estimate vocal clash energy `mean_t(v_a(t) * v_b(t))` over a shared-duration overlap window.
pub fn vocal_clash_score(
    va_a: Option<&VocalActivity>,
    va_b: Option<&VocalActivity>,
    start_a_sec: f64,
    start_b_sec: f64,
    dur_sec: f64,
) -> f64 {
    vocal_clash_score_pair(va_a, va_b, start_a_sec, start_b_sec, dur_sec, dur_sec)
}

/// Measure the actual beat-grid span of `total_beats` beats starting near `start_sec`,
/// falling back to `total_beats * 60.0 / fallback_bpm` if the grid is absent or anomalous.
fn beat_grid_span_sec(
    grid: Option<&BeatGrid>,
    start_sec: f64,
    total_beats: u32,
    fallback_bpm: f64,
) -> f64 {
    let nominal = f64::from(total_beats) * 60.0 / fallback_bpm;
    let Some(g) = grid else {
        return nominal;
    };
    if g.beats.len() <= total_beats as usize {
        return nominal;
    }
    let idx = g.beats.partition_point(|b| b.time_sec < start_sec);
    let best_idx = if idx == 0 {
        0
    } else if idx >= g.beats.len() {
        g.beats.len() - 1
    } else if (g.beats[idx].time_sec - start_sec).abs()
        < (g.beats[idx - 1].time_sec - start_sec).abs()
    {
        idx
    } else {
        idx - 1
    };
    if (g.beats[best_idx].time_sec - start_sec).abs() > 0.75 {
        return nominal;
    }
    let end_idx = best_idx + total_beats as usize;
    if end_idx >= g.beats.len() {
        return nominal;
    }
    let span = g.beats[end_idx].time_sec - g.beats[best_idx].time_sec;
    if span > nominal * 0.85 && span < nominal * 1.15 {
        span
    } else {
        nominal
    }
}

/// Estimate track duration in seconds from explicit `duration_ms`, falling back to the `BEATS` grid tail.
fn effective_duration_sec(meta: &TrackMixMetadata) -> f64 {
    if meta.duration_ms > 0 {
        return f64::from(meta.duration_ms) / 1000.0;
    }
    if let Some(ref grid) = meta.beats {
        if let Some(last) = grid.beats.last() {
            let end = last.time_sec + last.duration_sec.max(0.0);
            if end > 1.0 {
                return end;
            }
        }
    }
    0.0
}

fn collect_out_cues(meta: &TrackMixMetadata, dur_a_sec: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    if let Some(ref cues) = meta.cuepoints {
        let best_out_sec = cues
            .best_fade_out_cuepoint
            .as_ref()
            .map(|c| c.position_ms.max(0) as f64 / 1000.0);

        if let Some(best) = cues.best_fade_out_cuepoint.as_ref() {
            let sec = best.position_ms.max(0) as f64 / 1000.0;
            if dur_a_sec <= 45.0 || sec >= 12.0 {
                out.push((sec, cue_bonus(best, true)));
            }
        }

        // Spotify's `fade_out_cuepoints` lists phrase boundaries spanning the entire track
        // (for the manual mix editor), not only the outro. Restrict secondary Auto DJ
        // candidates to the outro region so vocal-clash scoring cannot cut off most of a song.
        let best_in_a_sec = cues
            .best_fade_in_cuepoint
            .as_ref()
            .map(|c| c.position_ms.max(0) as f64 / 1000.0);
        let min_out_end_sec = if dur_a_sec > 0.0 {
            let mut floor = (dur_a_sec * 0.65).max(dur_a_sec - 90.0);
            if let Some(best_sec) = best_out_sec {
                if best_sec >= dur_a_sec * 0.45 && best_sec < floor {
                    floor = (best_sec - 16.0).max(dur_a_sec * 0.45);
                }
            }
            if let Some(in_sec) = best_in_a_sec {
                if dur_a_sec >= 45.0 {
                    floor = floor.max((in_sec + 24.0).min(dur_a_sec * 0.65));
                }
            }
            floor
        } else if let Some(best_sec) = best_out_sec {
            (best_sec * 0.75).max(best_sec - 60.0)
        } else {
            let max_sec = cues
                .fade_out_cuepoints
                .iter()
                .map(|c| c.position_ms.max(0) as f64 / 1000.0)
                .fold(0.0_f64, f64::max);
            (max_sec * 0.75).max(max_sec - 60.0)
        };

        for c in &cues.fade_out_cuepoints {
            let sec = c.position_ms.max(0) as f64 / 1000.0;
            if sec < min_out_end_sec {
                continue;
            }
            if out.iter().all(|&(t, _)| (t - sec).abs() > 0.5) {
                out.push((sec, cue_bonus(c, false)));
            }
        }

        // Safety fallback if every cuepoint was filtered out: keep the latest phrase cuepoint.
        if out.is_empty() {
            if let Some(latest) = cues.fade_out_cuepoints.iter().max_by_key(|c| c.position_ms) {
                let sec = latest.position_ms.max(0) as f64 / 1000.0;
                out.push((sec, cue_bonus(latest, false)));
            }
        }
    }
    if out.is_empty() && dur_a_sec > 20.0 {
        // Fallback fade-out END cue near track tail (`start_a = end_a - dur_sec`).
        out.push(((dur_a_sec - 4.0).max(12.0), 0.3));
    }
    out
}

fn collect_in_cues(meta: &TrackMixMetadata, dur_b_sec: f64) -> Vec<(f64, f64)> {
    let mut inc = Vec::new();
    if let Some(ref cues) = meta.cuepoints {
        let best_in_sec = cues
            .best_fade_in_cuepoint
            .as_ref()
            .map(|c| c.position_ms.max(0) as f64 / 1000.0);

        if let Some(best) = cues.best_fade_in_cuepoint.as_ref() {
            let sec = best.position_ms.max(0) as f64 / 1000.0;
            if dur_b_sec <= 0.0 || sec <= dur_b_sec * 0.50 {
                inc.push((sec, cue_bonus(best, true)));
            }
        }

        // Restrict secondary `fade_in_cuepoints` to the intro region so Auto DJ does not
        // skip deep into Track B's first verse just to dodge intro vocals.
        let max_in_sec = if dur_b_sec > 0.0 {
            let mut ceil = if dur_b_sec < 240.0 {
                (dur_b_sec * 0.25).min(30.0)
            } else {
                (dur_b_sec * 0.30).min(45.0)
            };
            if let Some(best_sec) = best_in_sec {
                if best_sec > ceil {
                    ceil = (best_sec + 16.0).min(dur_b_sec * 0.45);
                }
            }
            ceil
        } else if let Some(best_sec) = best_in_sec {
            (best_sec + 16.0).clamp(30.0, 45.0)
        } else {
            30.0
        };

        for c in &cues.fade_in_cuepoints {
            let sec = c.position_ms.max(0) as f64 / 1000.0;
            if sec > max_in_sec {
                continue;
            }
            if inc.iter().all(|&(t, _)| (t - sec).abs() > 0.5) {
                inc.push((sec, cue_bonus(c, false)));
            }
        }
    }
    if inc.is_empty() {
        inc.push((0.0, 0.3));
    }
    inc
}

fn cue_bonus(c: &Cuepoint, is_best: bool) -> f64 {
    let mut s = c.confidence.clamp(0.0, 1.0) * 0.35;
    if is_best {
        s += 0.15;
    }
    if c.origin.enum_value_or_default() == Origin::HUMAN {
        s += 0.10;
    }
    s
}

/// Synthesize an Auto DJ transition from track analysis metadata (`BEATS`, `CUEPOINTS`,
/// `VOCAL_ACTIVITY`, `AUDIO_ATTRIBUTES_V2`, `MIXABILITY`).
pub fn synthesize_auto_transition(
    meta_a: &TrackMixMetadata,
    meta_b: &TrackMixMetadata,
    config: &MixConfig,
) -> Option<TransitionSpec> {
    if meta_a.mixable == Some(false) || meta_b.mixable == Some(false) {
        return None;
    }

    let dur_a_sec = effective_duration_sec(meta_a);
    let dur_b_sec = effective_duration_sec(meta_b);
    if (dur_a_sec > 0.0 && dur_a_sec < 12.0) || (dur_b_sec > 0.0 && dur_b_sec < 12.0) {
        return None;
    }

    let bpm_a = effective_bpm(meta_a);
    let bpm_b = effective_bpm(meta_b);
    let max_ratio = config.max_bpm_ratio.max(1.0);

    // Require valid beat grids on both tracks with matching time signature (`beats_per_bar`)
    // before attempting beatmatching, so gridless/unparsed tracks fall back safely to crossfade.
    let grids_compatible = match (meta_a.beats.as_ref(), meta_b.beats.as_ref()) {
        (Some(ga), Some(gb)) if ga.beats.len() >= 2 && gb.beats.len() >= 2 => {
            let bpb_a = if ga.beats_per_bar == 3 || ga.beats_per_bar == 4 {
                ga.beats_per_bar
            } else {
                4
            };
            let bpb_b = if gb.beats_per_bar == 3 || gb.beats_per_bar == 4 {
                gb.beats_per_bar
            } else {
                4
            };
            bpb_a == bpb_b
        }
        _ => false,
    };

    // Check both global BPM compatibility and local cuepoint tempo compatibility so tracks with
    // section tempo shifts (e.g. half-time 87/174 BPM DnB with an averaged global BPM) do not
    // falsely beatmatch outside the stretch budget.
    let beatmatch_bpm = match (grids_compatible, bpm_a, bpm_b) {
        (true, Some(ba), Some(bb)) => {
            let folded_b = fold_bpm_octave(ba, bb);
            let global_ratio = (folded_b / ba).max(ba / folded_b);
            let local_a = meta_a
                .cuepoints
                .as_ref()
                .and_then(|c| c.best_fade_out_cuepoint.as_ref())
                .map(|c| f64::from(c.tempo_bpm))
                .filter(|&t| t > 20.0)
                .unwrap_or(ba);
            let local_b = meta_b
                .cuepoints
                .as_ref()
                .and_then(|c| c.best_fade_in_cuepoint.as_ref())
                .map(|c| f64::from(c.tempo_bpm))
                .filter(|&t| t > 20.0)
                .unwrap_or(bb);
            let folded_local_b = fold_bpm_octave(local_a, local_b);
            let local_ratio = (folded_local_b / local_a).max(local_a / folded_local_b);
            let stretch_allowed =
                config.stretch_mode != TimeStretchMode::Off || (ba - folded_b).abs() <= 0.05;
            if stretch_allowed && global_ratio.max(local_ratio) <= max_ratio {
                Some((ba, bb, folded_b))
            } else {
                None
            }
        }
        _ => None,
    };

    let key_tier =
        camelot_compatibility_tier(meta_a.camelot_key.as_deref(), meta_b.camelot_key.as_deref());

    let out_cues = collect_out_cues(meta_a, dur_a_sec);
    let in_cues = collect_in_cues(meta_b, dur_b_sec);
    if out_cues.is_empty() || in_cues.is_empty() {
        return None;
    }

    let min_start_a_sec = if dur_a_sec >= 45.0 {
        let best_in_a = meta_a
            .cuepoints
            .as_ref()
            .and_then(|c| c.best_fade_in_cuepoint.as_ref())
            .map(|c| c.position_ms.max(0) as f64 / 1000.0)
            .unwrap_or(0.0);
        (best_in_a + 16.0).min(dur_a_sec * 0.50).max(4.0)
    } else {
        4.0
    };

    if let Some((ba, bb, folded_b)) = beatmatch_bpm {
        let beats_per_bar = meta_a
            .beats
            .as_ref()
            .map(|g| g.beats_per_bar)
            .filter(|&b| b == 3 || b == 4)
            .unwrap_or(4);

        // Allow 2-bar tight blends for vocal-heavy radio edits up to 16-bar extended blends
        // when tracks have long instrumental outros/intros and compatible harmony.
        let bar_candidates: &[u32] = if key_tier >= 3 {
            &[2, 4, 8]
        } else {
            &[2, 4, 8, 16]
        };

        struct BestCandidate {
            score: f64,
            start_a: f64,
            start_b: f64,
            dur_sec: f64,
            bars: u32,
            dur_a_native: f64,
            dur_b_native: f64,
        }
        let mut best: Option<BestCandidate> = None;
        for &(raw_mid_a, score_a) in &out_cues {
            let mid_a = if dur_a_sec > 0.0 {
                raw_mid_a.min(dur_a_sec)
            } else {
                raw_mid_a
            };
            for &(raw_mid_b, score_b) in &in_cues {
                for &bars in bar_candidates {
                    let total_beats = bars * beats_per_bar;
                    let nominal_a = f64::from(total_beats) * 60.0 / ba;
                    let nominal_b = f64::from(total_beats) * 60.0 / folded_b;
                    if 0.5 * (nominal_a + nominal_b) > MAX_OVERLAP_SEC {
                        continue;
                    }

                    // Anchor `fade_out_cuepoint` at the transition midpoint (`u = 0.5`), clamping
                    // backward if the cue sits close to EOF and penalizing severe edge clamping
                    // so shorter bar counts win cleanly near track boundaries.
                    let mut raw_start_a = mid_a - 0.5 * nominal_a;
                    let mut clamp_a = 0.0;
                    if dur_a_sec > 0.0 && raw_start_a + nominal_a > dur_a_sec + 0.5 {
                        clamp_a = ((raw_start_a + nominal_a) - dur_a_sec) / nominal_a;
                        raw_start_a = dur_a_sec - nominal_a;
                    }
                    if raw_start_a < min_start_a_sec {
                        continue;
                    }
                    let start_a = meta_a
                        .beats
                        .as_ref()
                        .map(|g| snap_to_downbeat(g, raw_start_a, 1.5))
                        .unwrap_or(raw_start_a);
                    if start_a < min_start_a_sec {
                        continue;
                    }
                    let dur_a_native =
                        beat_grid_span_sec(meta_a.beats.as_ref(), start_a, total_beats, ba);
                    if dur_a_sec > 0.0 && start_a + dur_a_native > dur_a_sec + 0.75 {
                        continue;
                    }

                    // Anchor `fade_in_cuepoint` at the transition midpoint (`u = 0.5`), clamping
                    // to track start when the cue sits inside the first half-overlap.
                    let mut raw_start_b = raw_mid_b - 0.5 * nominal_b;
                    let mut clamp_b = 0.0;
                    if raw_start_b < 0.0 {
                        clamp_b = (-raw_start_b) / nominal_b;
                        raw_start_b = 0.0;
                    }
                    let start_b = meta_b
                        .beats
                        .as_ref()
                        .map(|g| snap_to_downbeat(g, raw_start_b, 1.5))
                        .unwrap_or(raw_start_b);
                    let dur_b_native =
                        beat_grid_span_sec(meta_b.beats.as_ref(), start_b, total_beats, folded_b);
                    let dur_sec = 0.5 * (dur_a_native + dur_b_native);
                    if dur_sec > MAX_OVERLAP_SEC {
                        continue;
                    }
                    if dur_b_sec > 0.0 && start_b + dur_b_native > dur_b_sec * 0.6 {
                        continue;
                    }

                    let clash = vocal_clash_score_pair(
                        meta_a.vocal_activity.as_ref(),
                        meta_b.vocal_activity.as_ref(),
                        start_a,
                        start_b,
                        dur_a_native,
                        dur_b_native,
                    );

                    // Prefer musical 4/8/16-bar blends when vocal clash is low (vocal-over-instrumental
                    // is a classic DJ blend, so solo vocal carries no penalty). Penalize skipping past
                    // 16 s of Track B's intro so radio edits never jump mid-verse.
                    let extended_tracks = dur_a_sec >= 240.0 && dur_b_sec >= 240.0;
                    let bar_pref = match bars {
                        2 => 0.0,
                        4 => 0.18,
                        8 => 0.32,
                        16 if extended_tracks => 0.40,
                        16 => 0.24,
                        _ => 0.0,
                    };
                    let harm_bonus = if key_tier <= 1 {
                        if bars >= 8 { 0.10 } else { 0.0 }
                    } else if key_tier >= 3 {
                        if bars <= 4 { 0.15 } else { 0.0 }
                    } else if bars <= 4 {
                        0.06
                    } else {
                        0.0
                    };
                    let out_pos_bonus = if dur_a_sec > 0.0 {
                        ((start_a + 0.5 * dur_a_native) / dur_a_sec).clamp(0.0, 1.0) * 0.20
                    } else {
                        0.0
                    };
                    let in_pos_penalty = if dur_b_sec > 0.0 {
                        ((start_b + 0.5 * dur_b_native) / dur_b_sec).clamp(0.0, 1.0) * 0.15
                    } else {
                        0.0
                    };
                    let intro_skip_penalty = 0.02 * (start_b - 16.0).max(0.0);
                    // Penalize extending genuine dual-vocal overlap past 2 bars without discounting
                    // 2-bar clash, while leaving vocal-over-instrumental (`clash == 0`) unpenalized.
                    let clash_dur_penalty = 0.40 * clash * (f64::from(bars).log2() - 1.0);
                    let total_score = score_a + score_b + bar_pref + harm_bonus + out_pos_bonus
                        - in_pos_penalty
                        - intro_skip_penalty
                        - 2.8 * clash
                        - clash_dur_penalty
                        - 1.8 * (clamp_a + clamp_b);
                    if best.as_ref().is_none_or(|b| total_score > b.score) {
                        best = Some(BestCandidate {
                            score: total_score,
                            start_a,
                            start_b,
                            dur_sec,
                            bars,
                            dur_a_native,
                            dur_b_native,
                        });
                    }
                }
            }
        }

        if let Some(BestCandidate {
            start_a,
            start_b,
            dur_sec,
            bars,
            dur_a_native,
            dur_b_native,
            ..
        }) = best
        {
            // Keep compatible keys punchy (`BassSwap` / `EqSwap`) and route harmonically distant
            // keys through `BassSwapLpFilterIn` (low-pass hides Track B's clashing mids until the
            // swap instead of holding both clashing keys at 0 dB with `vol5`).
            let preset = match (bars, key_tier) {
                (8..=16, 0..=1) => BuiltinPreset::EqSwap,
                (_, 0..=1) => BuiltinPreset::BassSwap,
                (_, _) => BuiltinPreset::BassSwapLpFilterIn,
            };
            // Seed `TempoPlan` from the local beat-grid tempo over the actual overlap window so
            // tracks whose global BPM disagrees with their outro/intro grid don't jump speed.
            let window_bpm =
                |grid: Option<&BeatGrid>, start: f64, span: f64, fallback: f64| -> f64 {
                    let Some(g) = grid else {
                        return fallback;
                    };
                    let Some(raw) = librespot_playback::mix::beat_clock::grid_windowed_bpm_sec(
                        g,
                        start,
                        start + span,
                    ) else {
                        return fallback;
                    };
                    let folded = fold_bpm_octave(fallback, raw);
                    let ratio = (folded / fallback).max(fallback / folded);
                    if ratio <= 1.15 { folded } else { fallback }
                };
            let local_bpm_a = window_bpm(meta_a.beats.as_ref(), start_a, dur_a_native, ba);
            let local_bpm_b = window_bpm(meta_b.beats.as_ref(), start_b, dur_b_native, bb);

            let (out_curves, in_curves) = curves_for_builtin_preset_bars(preset, Some(bars));
            return Some(TransitionSpec {
                start_a_frame: sec_to_frames(start_a),
                start_b_frame: sec_to_frames(start_b),
                duration_frames: sec_to_frames(dur_sec),
                duration_beats: Some(f64::from(bars) * f64::from(beats_per_bar)),
                handoff_fraction: preset.handoff_fraction(),
                tempo: Some(TempoPlan {
                    bpm_a: local_bpm_a,
                    bpm_b: local_bpm_b,
                    beatmatched: true,
                    max_bpm_ratio: config.max_bpm_ratio,
                    beats_a: meta_a.beats.clone(),
                    beats_b: meta_b.beats.clone(),
                    stretch_mode: config.stretch_mode,
                }),
                out_curves,
                in_curves,
                eq_topology: config.eq_topology,
            });
        }
    }

    // Non-beatmatched fallback (e.g. BPM ratio > max_bpm_ratio):
    // Center a +/-2.5 s (5 s max) S-curve + midpoint bass-swap crossfade on Track A's latest
    // outro cuepoint (clamped at EOF) and Track B's earliest intro cuepoint (clamped at 0 s).
    let half_fade_sec = (DEFAULT_FALLBACK_FADE_MS.clamp(2_000, 6_000) as f64 / 1000.0) * 0.5;
    let cue_a = meta_a
        .cuepoints
        .as_ref()
        .and_then(|c| {
            c.fade_out_cuepoints
                .iter()
                .map(|q| q.position_ms)
                .max()
                .or_else(|| c.best_fade_out_cuepoint.as_ref().map(|q| q.position_ms))
        })
        .map(|ms| ms.max(0) as f64 / 1000.0)
        .unwrap_or_else(|| out_cues[0].0);
    let end_a = if dur_a_sec > 0.0 {
        (cue_a + half_fade_sec).min(dur_a_sec)
    } else {
        cue_a + half_fade_sec
    };
    let raw_start_a = (cue_a - half_fade_sec).max(0.0);
    let fade_sec = (end_a - raw_start_a).clamp(2.0, half_fade_sec * 2.0);
    if end_a <= fade_sec + 1.0 {
        return None;
    }
    let start_a = end_a - fade_sec;

    let cue_b = meta_b
        .cuepoints
        .as_ref()
        .and_then(|c| {
            c.fade_in_cuepoints
                .iter()
                .map(|q| q.position_ms)
                .min()
                .or_else(|| c.best_fade_in_cuepoint.as_ref().map(|q| q.position_ms))
        })
        .map(|ms| ms.max(0) as f64 / 1000.0)
        .unwrap_or_else(|| in_cues[0].0);
    let mut start_b = (cue_b - half_fade_sec).max(0.0);
    if dur_b_sec > 0.0 && start_b + fade_sec > dur_b_sec {
        start_b = 0.0;
        if fade_sec >= dur_b_sec {
            return None;
        }
    }

    let preset = BuiltinPreset::SimpleFade;
    let (out_curves, in_curves) = curves_for_builtin_preset_bars(preset, None);
    Some(TransitionSpec {
        start_a_frame: sec_to_frames(start_a),
        start_b_frame: sec_to_frames(start_b),
        duration_frames: sec_to_frames(fade_sec),
        duration_beats: None,
        handoff_fraction: preset.handoff_fraction(),
        tempo: None,
        out_curves,
        in_curves,
        eq_topology: config.eq_topology,
    })
}

#[derive(Default)]
struct ResolverCache {
    tracks: HashMap<String, TrackMixMetadata>,
    track_order: VecDeque<String>,
    /// Cached definitive `MIX_STATE.is_mixed` per playlist URI.
    playlist_mixed: HashMap<String, bool>,
    playlist_order: VecDeque<String>,
    /// Cached per-playlist user-made recipes (present only once `playlist4` succeeded cleanly).
    playlist_recipes: HashMap<String, Vec<Transition>>,
}

impl ResolverCache {
    fn insert_track(&mut self, uri: String, meta: TrackMixMetadata) {
        if !self.tracks.contains_key(&uri) {
            if self.track_order.len() >= MAX_CACHED_TRACKS {
                if let Some(evict) = self.track_order.pop_front() {
                    self.tracks.remove(&evict);
                }
            }
            self.track_order.push_back(uri.clone());
        }
        self.tracks.insert(uri, meta);
    }

    fn ensure_playlist_slot(&mut self, uri: &str) {
        if !self.playlist_mixed.contains_key(uri) && !self.playlist_recipes.contains_key(uri) {
            if self.playlist_order.len() >= MAX_CACHED_CONTEXTS {
                if let Some(evict) = self.playlist_order.pop_front() {
                    self.playlist_mixed.remove(&evict);
                    self.playlist_recipes.remove(&evict);
                }
            }
            self.playlist_order.push_back(uri.to_string());
        }
    }

    fn insert_playlist_mixed(&mut self, uri: String, is_mixed: bool) {
        self.ensure_playlist_slot(&uri);
        self.playlist_mixed.insert(uri, is_mixed);
    }

    fn insert_playlist_recipes(&mut self, uri: String, recipes: Vec<Transition>) {
        self.ensure_playlist_slot(&uri);
        self.playlist_recipes.insert(uri, recipes);
    }

    fn invalidate_playlist(&mut self, uri: &str) {
        self.playlist_mixed.remove(uri);
        self.playlist_recipes.remove(uri);
        self.playlist_order.retain(|u| u != uri);
    }
}

/// Returns `true` when an extended-metadata entry is a definitive server answer
/// (HTTP 200/204/404 or unset/0 with no provider error) rather than a transient 429/5xx failure.
fn is_definitive_extension_entry(entry: &ExtendedMetadataEntry) -> bool {
    entry.provider_error_status.is_none()
        && matches!(
            entry.status_code,
            None | Some(0) | Some(200) | Some(204) | Some(404)
        )
}

/// Core extensions that must receive a definitive response (200/204/404) before caching a track's
/// analysis metadata, preventing a dropped extension array (e.g. backend 503 with empty items)
/// from poisoning [`ResolverCache`].
const REQUIRED_CACHE_TRACK_KINDS: &[ExtensionKind] = &[
    ExtensionKind::AUDIO_ATTRIBUTES_V2,
    ExtensionKind::BEATS,
    ExtensionKind::CUEPOINTS,
];

/// Classify `MIX_STATE` extended-metadata entries for one playlist URI.
/// Returns `(is_mixed, definitive)` — callers must only cache `playlist_mixed` when `definitive`
/// is `true` so transient HTTP/provider errors never poison a mixed playlist as `false`.
fn classify_playlist_mix_state_entries(
    playlist_uri: &str,
    entries: &[ExtendedMetadataEntry],
) -> (bool, bool) {
    let mut is_mixed = false;
    let mut saw_definitive = false;
    let mut saw_transient_error = false;
    for entry in entries {
        if entry.kind != ExtensionKind::MIX_STATE
            || (!entry.entity_uri.is_empty() && entry.entity_uri != playlist_uri)
        {
            continue;
        }
        if !is_definitive_extension_entry(entry) {
            saw_transient_error = true;
            continue;
        }
        saw_definitive = true;
        if matches!(entry.status_code, None | Some(0) | Some(200)) {
            if let Some(data) = entry.data.as_deref() {
                if let Ok(ms) = MixState::parse_from_bytes(data) {
                    is_mixed |= ms.is_mixed;
                }
            }
        }
    }
    (is_mixed, saw_definitive && !saw_transient_error)
}

/// Parse extended-metadata entries for a batch of requested track URIs and commit only complete,
/// error-free tracks into `cache`. Returns best-effort parsed metadata for all requested URIs so
/// the current transition still benefits from any extensions that succeeded.
fn ingest_track_metadata_entries(
    cache: &mut ResolverCache,
    requested_uris: &[&str],
    entries: &[ExtendedMetadataEntry],
) -> HashMap<String, TrackMixMetadata> {
    let mut parsed: HashMap<String, TrackMixMetadata> = HashMap::new();
    let mut definitive_kinds: HashMap<String, Vec<ExtensionKind>> = HashMap::new();
    let mut transient_error: HashMap<String, bool> = HashMap::new();
    for &u in requested_uris {
        parsed.insert(u.to_string(), TrackMixMetadata::default());
        definitive_kinds.insert(u.to_string(), Vec::new());
        transient_error.insert(u.to_string(), false);
    }
    for entry in entries {
        if !parsed.contains_key(&entry.entity_uri) {
            continue;
        }
        if is_definitive_extension_entry(entry) {
            if let Some(kinds) = definitive_kinds.get_mut(&entry.entity_uri) {
                if !kinds.contains(&entry.kind) {
                    kinds.push(entry.kind);
                }
            }
            if matches!(entry.status_code, None | Some(0) | Some(200)) {
                if let Some(data) = entry.data.as_deref() {
                    if let Some(meta) = parsed.get_mut(&entry.entity_uri) {
                        apply_extension_to_track_meta(meta, entry.kind, data);
                    }
                }
            }
        } else {
            transient_error.insert(entry.entity_uri.clone(), true);
        }
    }
    for (u, m) in &parsed {
        let had_error = transient_error.get(u).copied().unwrap_or(false);
        let has_core_kinds = definitive_kinds.get(u).is_some_and(|kinds| {
            REQUIRED_CACHE_TRACK_KINDS
                .iter()
                .all(|req| kinds.contains(req))
        });
        if !had_error && has_core_kinds {
            cache.insert_track(u.clone(), m.clone());
        }
    }
    parsed
}

/// Async transition resolver owned by `SpircTask` with bounded metadata caching.
#[derive(Clone)]
pub struct TransitionResolver {
    config: MixConfig,
    cache: Arc<Mutex<ResolverCache>>,
}

impl TransitionResolver {
    /// Construct a new resolver with the given [`MixConfig`].
    pub fn new(config: MixConfig) -> Self {
        Self {
            config,
            cache: Arc::new(Mutex::new(ResolverCache::default())),
        }
    }

    /// Return the active [`MixConfig`].
    pub fn config(&self) -> &MixConfig {
        &self.config
    }

    fn lock_cache(&self) -> std::sync::MutexGuard<'_, ResolverCache> {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Drop cached playlist mix state and user-made recipes after a live playlist modification.
    pub fn invalidate_playlist(&self, playlist_uri: &str) {
        self.lock_cache().invalidate_playlist(playlist_uri);
    }

    /// Resolve a [`TransitionSpec`] for `(current -> next)` in the background.
    pub async fn resolve(
        &self,
        session: &Session,
        req: TransitionResolveRequest,
    ) -> TransitionResolveResult {
        let mut result = TransitionResolveResult {
            generation: req.generation,
            current_track_id: req.current_track_id.clone(),
            next_track_id: req.next_track_id.clone(),
            spec: None,
        };

        if self.config.mode == MixMode::Off {
            return result;
        }

        let uri_a = req.current_track_id.to_uri();
        let uri_b = req.next_track_id.to_uri();

        // 1. Determine whether Mix is active for this context (and fetch playlist recipes if playlist).
        let (is_mixed, playlist_recipes) = self.check_context_mixed(session, &req).await;
        if !is_mixed {
            return result;
        }

        // 2. Fetch / read cached per-track mix analysis metadata for Track A and Track B.
        let (mut meta_a, mut meta_b) = self
            .fetch_track_pair_metadata(session, &uri_a, &uri_b)
            .await;
        if req.current_duration_ms > 0 {
            meta_a.duration_ms = req.current_duration_ms;
        }
        if req.next_duration_ms > 0 {
            meta_b.duration_ms = req.next_duration_ms;
        }

        // 3. Priority 1: explicit user-made `transition_recipe` from track metadata or playlist4.
        // Try all decoded candidates so a stale/mismatched recipe on Track A cannot shadow a valid
        // recipe on Track B or in `playlist4`.
        let track_candidates =
            collect_track_metadata_recipes(&req.current_metadata, &req.next_metadata);
        let ctx_a = TrackTransitionContext {
            track_uri: &uri_a,
            row_uid: &req.current_row_uid,
            meta: &meta_a,
        };
        let ctx_b = TrackTransitionContext {
            track_uri: &uri_b,
            row_uid: &req.next_row_uid,
            meta: &meta_b,
        };
        for proto in track_candidates
            .iter()
            .chain(playlist_recipes.iter().filter(|tr| {
                tr.overlap
                    .as_ref()
                    .is_some_and(|ov| !ov.track_a_uri.is_empty() || !ov.track_a_row_id.is_empty())
            }))
        {
            if let Some(mut spec) = transition_proto_to_spec(proto, ctx_a, ctx_b, &self.config) {
                let merged_wire = apply_matching_transferred_wire_curves(
                    &mut spec,
                    proto,
                    &uri_b,
                    &req.current_metadata,
                    &req.next_metadata,
                );
                debug!(
                    "Resolved user-made transition recipe for <{uri_a}> -> <{uri_b}> (wire_curves_merged={merged_wire})"
                );
                result.spec = Some(spec);
                return result;
            }
        }

        // 4. Priority 2: pre-computed `audio.fade_*` JSON curves & timing transferred from Connect.
        if let Some(spec) = transition_from_fade_metadata(
            TrackTransitionContext {
                track_uri: &uri_a,
                row_uid: &req.current_row_uid,
                meta: &meta_a,
            },
            &req.current_metadata,
            TrackTransitionContext {
                track_uri: &uri_b,
                row_uid: &req.next_row_uid,
                meta: &meta_b,
            },
            &req.next_metadata,
            &self.config,
        ) {
            debug!(
                "Resolved transferred audio.fade_* transition for <{uri_a}> -> <{uri_b}> (beatmatched={}, start_a_frame={}, start_b_frame={}, dur_frames={})",
                spec.tempo.as_ref().is_some_and(|t| t.beatmatched),
                spec.start_a_frame,
                spec.start_b_frame,
                spec.duration_frames
            );
            result.spec = Some(spec);
            return result;
        }

        // 5. Priority 3: client-side Auto DJ synthesizer from Spotify track analysis extensions.
        if let Some(spec) = synthesize_auto_transition(&meta_a, &meta_b, &self.config) {
            debug!(
                "Synthesized Auto transition for <{uri_a}> -> <{uri_b}> (beatmatched={}, start_a_frame={}, start_b_frame={}, dur_frames={})",
                spec.tempo.as_ref().is_some_and(|t| t.beatmatched),
                spec.start_a_frame,
                spec.start_b_frame,
                spec.duration_frames
            );
            result.spec = Some(spec);
        }

        result
    }

    async fn check_context_mixed(
        &self,
        session: &Session,
        req: &TransitionResolveRequest,
    ) -> (bool, Vec<Transition>) {
        if self.config.mode != MixMode::ForceAuto
            && req.context_mix_signal == ContextMixSignal::Disabled
        {
            return (false, Vec::new());
        }

        let explicit_enabled = req.context_mix_signal == ContextMixSignal::Enabled;
        let is_playlist = req.context_uri.starts_with("spotify:playlist:");
        if !is_playlist {
            let active = self.config.mode == MixMode::ForceAuto || explicit_enabled;
            return (active, Vec::new());
        }

        let cached_mixed = {
            let guard = self.lock_cache();
            let cached_mixed = guard.playlist_mixed.get(&req.context_uri).copied();
            let cached_recipes = guard.playlist_recipes.get(&req.context_uri);
            if let Some(mixed) = cached_mixed {
                let active = self.config.mode == MixMode::ForceAuto || explicit_enabled || mixed;
                if !active {
                    return (false, Vec::new());
                }
                if let Some(recipes) = cached_recipes {
                    return (true, recipes.clone());
                }
            } else if (self.config.mode == MixMode::ForceAuto || explicit_enabled)
                && cached_recipes.is_some()
            {
                return (true, cached_recipes.cloned().unwrap_or_default());
            }
            cached_mixed
        };

        // Query MIX_STATE on the playlist URI via extended-metadata unless already known definitively.
        let mut is_mixed = explicit_enabled || cached_mixed.unwrap_or(false);
        let mut mix_state_definitive = explicit_enabled || cached_mixed.is_some();
        if !mix_state_definitive {
            match session
                .spclient()
                .get_extended_metadata_entries([(
                    req.context_uri.as_str(),
                    [ExtensionKind::MIX_STATE],
                )])
                .await
            {
                Ok(entries) => {
                    let (remote_mixed, definitive) =
                        classify_playlist_mix_state_entries(&req.context_uri, &entries);
                    is_mixed |= remote_mixed;
                    mix_state_definitive |= definitive;
                }
                Err(e) => {
                    debug!(
                        "Failed to fetch playlist MIX_STATE for <{}>: {e}",
                        req.context_uri
                    );
                }
            }
        }

        // If mixed (or ForceAuto), inspect playlist4 attributes for any user-made transition recipes.
        let fetched_recipes = if is_mixed || self.config.mode == MixMode::ForceAuto {
            let mut recipes = Vec::new();
            let mut recipes_ok = false;
            if let Ok(pl_uri) = SpotifyUri::from_uri(&req.context_uri) {
                if let Ok(pl_id) = SpotifyId::try_from(&pl_uri) {
                    match session.spclient().get_playlist(&pl_id).await {
                        Ok(raw) => match SelectedListContent::parse_from_bytes(&raw) {
                            Ok(pl) => {
                                extract_playlist_recipes(&pl, &mut is_mixed, &mut recipes);
                                recipes_ok = true;
                                if is_mixed {
                                    mix_state_definitive = true;
                                }
                            }
                            Err(e) => {
                                debug!("Failed to parse playlist4 for <{}>: {e}", req.context_uri);
                            }
                        },
                        Err(e) => {
                            debug!("Failed to fetch playlist4 for <{}>: {e}", req.context_uri);
                        }
                    }
                }
            }
            recipes_ok.then_some(recipes)
        } else {
            None
        };

        // Cache playlist state only when definitive so transient 429/5xx/network errors never
        // poison `playlist_mixed = false` or `playlist_recipes = []`.
        if mix_state_definitive || fetched_recipes.is_some() {
            let mut guard = self.lock_cache();
            if mix_state_definitive {
                guard.insert_playlist_mixed(req.context_uri.clone(), is_mixed);
            }
            if let Some(ref recipes) = fetched_recipes {
                guard.insert_playlist_recipes(req.context_uri.clone(), recipes.clone());
            }
        }

        let active = self.config.mode == MixMode::ForceAuto || is_mixed;
        (active, fetched_recipes.unwrap_or_default())
    }

    async fn fetch_track_pair_metadata(
        &self,
        session: &Session,
        uri_a: &str,
        uri_b: &str,
    ) -> (TrackMixMetadata, TrackMixMetadata) {
        let (cached_a, cached_b) = {
            let guard = self.lock_cache();
            (
                guard.tracks.get(uri_a).cloned(),
                guard.tracks.get(uri_b).cloned(),
            )
        };

        const TRACK_KINDS: &[ExtensionKind] = &[
            ExtensionKind::AUDIO_ATTRIBUTES_V2,
            ExtensionKind::BEATS,
            ExtensionKind::CUEPOINTS,
            ExtensionKind::VOCAL_ACTIVITY,
            ExtensionKind::MIXABILITY,
            ExtensionKind::AUTOMIX_MODE,
        ];

        let mut to_fetch: Vec<(&str, &[ExtensionKind])> = Vec::new();
        let mut requested_uris: Vec<&str> = Vec::new();
        if cached_a.is_none() {
            to_fetch.push((uri_a, TRACK_KINDS));
            requested_uris.push(uri_a);
        }
        if cached_b.is_none() && uri_b != uri_a {
            to_fetch.push((uri_b, TRACK_KINDS));
            requested_uris.push(uri_b);
        }

        let mut fetched_map: HashMap<String, TrackMixMetadata> = HashMap::new();
        if !to_fetch.is_empty() {
            match session
                .spclient()
                .get_extended_metadata_entries(to_fetch)
                .await
            {
                Ok(entries) => {
                    let mut guard = self.lock_cache();
                    fetched_map =
                        ingest_track_metadata_entries(&mut guard, &requested_uris, &entries);
                }
                Err(e) => {
                    debug!("Failed to fetch extended metadata for mix transition: {e}");
                }
            }
        }

        let meta_a = cached_a
            .or_else(|| fetched_map.get(uri_a).cloned())
            .unwrap_or_default();
        let meta_b = cached_b
            .or_else(|| fetched_map.get(uri_b).cloned())
            .unwrap_or_default();
        (meta_a, meta_b)
    }
}

/// Decode and merge a single Spotify extended-metadata payload into [`TrackMixMetadata`].
pub fn apply_extension_to_track_meta(
    meta: &mut TrackMixMetadata,
    kind: ExtensionKind,
    bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }
    match kind {
        ExtensionKind::AUDIO_ATTRIBUTES_V2 => {
            if let Ok(aa) = AudioAttributes::parse_from_bytes(bytes) {
                if aa.bpm > 20.0 {
                    meta.bpm = Some(aa.bpm);
                }
                if let Some(k) = aa.key.as_ref() {
                    if let Some(c) = k.camelot_key.as_ref() {
                        if !c.value.is_empty() {
                            meta.camelot_key = Some(c.value.clone());
                        }
                    }
                }
            }
        }
        ExtensionKind::BEATS => {
            if let Ok(b) = Beats::parse_from_bytes(bytes) {
                let beats: Vec<BeatMarker> = b
                    .beats
                    .iter()
                    .map(|m| BeatMarker {
                        time_sec: f64::from(m.time),
                        duration_sec: f64::from(m.duration),
                        beat_in_bar: m.value,
                        beat_confidence: m.beat_confidence,
                        downbeat_confidence: m.downbeat_confidence,
                    })
                    .collect();
                if !beats.is_empty() {
                    meta.beats = Some(BeatGrid {
                        beats_per_bar: b.beats_per_bar.max(1),
                        beats,
                    });
                }
                if !b.beats_hash.is_empty() {
                    meta.beats_hash = Some(b.beats_hash);
                }
            }
        }
        ExtensionKind::CUEPOINTS => {
            if let Ok(c) = Cuepoints::parse_from_bytes(bytes) {
                meta.cuepoints = Some(c);
            }
        }
        ExtensionKind::VOCAL_ACTIVITY => {
            if let Ok(v) = VocalActivity::parse_from_bytes(bytes) {
                meta.vocal_activity = Some(v);
            }
        }
        ExtensionKind::MIXABILITY => {
            if let Ok(m) = Mixability::parse_from_bytes(bytes) {
                meta.mixable = Some(m.mixable);
                meta.beatmatchability = Some(m.genre_based_beatmatchability);
            }
        }
        ExtensionKind::AUTOMIX_MODE => {
            if let Ok(m) = AutomixMode::parse_from_bytes(bytes) {
                meta.automix_style = Some(m.style.enum_value_or_default());
            }
        }
        _ => {}
    }
}

fn collect_track_metadata_recipes(
    meta_a: &HashMap<String, String>,
    meta_b: &HashMap<String, String>,
) -> Vec<Transition> {
    let mut out = Vec::new();
    for map in [meta_a, meta_b] {
        for &key in RECIPE_METADATA_KEYS {
            if let Some(val) = map.get(key) {
                if let Some(tr) = decode_transition_recipe(val) {
                    out.push(tr);
                }
            }
        }
    }
    out
}

fn extract_playlist_recipes(
    pl: &SelectedListContent,
    is_mixed: &mut bool,
    recipes: &mut Vec<Transition>,
) {
    if let Some(attrs) = pl.attributes.as_ref() {
        for fa in &attrs.format_attributes {
            let key = fa.key.as_deref().unwrap_or_default();
            let val = fa.value.as_deref().unwrap_or_default();
            if (key.contains("mix") || key.contains("automix"))
                && (val.eq_ignore_ascii_case("true")
                    || val.eq_ignore_ascii_case("mixed")
                    || val == "1")
            {
                *is_mixed = true;
            }
            if key.contains("transition") {
                if let Some(tr) = decode_transition_recipe(val) {
                    *is_mixed = true;
                    recipes.push(tr);
                }
            }
        }
    }

    if let Some(contents) = pl.contents.as_ref() {
        for item in &contents.items {
            if let Some(attrs) = item.attributes.as_ref() {
                for fa in &attrs.format_attributes {
                    let key = fa.key.as_deref().unwrap_or_default();
                    let val = fa.value.as_deref().unwrap_or_default();
                    if key.contains("transition") {
                        if let Some(tr) = decode_transition_recipe(val) {
                            *is_mixed = true;
                            recipes.push(tr);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::transition::{Overlap, Preset};
    use protobuf::MessageField;

    fn regular_beat_grid(bpm: f64, duration_sec: f64) -> BeatGrid {
        let dt = 60.0 / bpm;
        let count = (duration_sec / dt) as usize;
        let beats = (0..count)
            .map(|i| BeatMarker {
                time_sec: i as f64 * dt,
                duration_sec: dt,
                beat_in_bar: (i as u32 % 4) + 1,
                beat_confidence: 0.95,
                downbeat_confidence: if i % 4 == 0 { 0.95 } else { 0.1 },
            })
            .collect();
        BeatGrid {
            beats_per_bar: 4,
            beats,
        }
    }

    #[test]
    fn camelot_wheel_handles_exact_adjacent_relative_and_wraparound() {
        assert_eq!(camelot_compatibility_tier(Some("2B"), Some("2B")), 0);
        assert_eq!(camelot_compatibility_tier(Some("2B"), Some("3B")), 1);
        assert_eq!(camelot_compatibility_tier(Some("2B"), Some("2A")), 1);
        assert_eq!(camelot_compatibility_tier(Some("12A"), Some("1A")), 1);
        assert_eq!(camelot_compatibility_tier(Some("3A"), Some("9B")), 3);
    }

    #[test]
    fn user_transition_recipe_decodes_and_rejects_mismatched_playlist_rows() {
        let proto = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:aaa".to_string(),
                track_b_uri: "spotify:track:bbb".to_string(),
                track_a_row_id: "row-1".to_string(),
                track_b_row_id: "row-2".to_string(),
                start_a_ms: 170_000,
                start_b_ms: 8_000,
                duration_ms: 13_000,
                duration_bars: Some(8),
                is_beatmatched: true,
                bpm_a: 145.0,
                bpm_b: 150.0,
                ..Default::default()
            }),
            preset: MessageField::some(Preset {
                id: 3,
                ..Default::default()
            }),
            ..Default::default()
        };
        let encoded = BASE64.encode(&proto.write_to_bytes().unwrap());
        let decoded = decode_transition_recipe(&encoded).expect("valid recipe must decode");

        let cfg = MixConfig::default();
        let meta = TrackMixMetadata::default();

        // Matching pair & rows succeeds.
        let spec = transition_proto_to_spec(
            &decoded,
            TrackTransitionContext {
                track_uri: "spotify:track:aaa",
                row_uid: "row-1",
                meta: &meta,
            },
            TrackTransitionContext {
                track_uri: "spotify:track:bbb",
                row_uid: "row-2",
                meta: &meta,
            },
            &cfg,
        )
        .expect("matching pair must produce spec");
        assert_eq!(spec.start_a_frame, ms_to_frames(170_000));
        assert_eq!(spec.start_b_frame, ms_to_frames(8_000));
        assert_eq!(spec.duration_beats, Some(32.0));
        assert!(spec.tempo.as_ref().unwrap().beatmatched);

        // Reordered playlist (row-2 moved elsewhere) must reject stale recipe.
        assert!(
            transition_proto_to_spec(
                &decoded,
                TrackTransitionContext {
                    track_uri: "spotify:track:aaa",
                    row_uid: "row-1",
                    meta: &meta,
                },
                TrackTransitionContext {
                    track_uri: "spotify:track:bbb",
                    row_uid: "row-99",
                    meta: &meta,
                },
                &cfg,
            )
            .is_none()
        );
    }

    #[test]
    fn auto_synthesizer_handles_electronic_rising_archetypes() {
        let cfg = MixConfig::default();

        // 1. 145 bpm 2B -> 150 bpm 2B (same key, within +/-8%): 8-bar beatmatched BassSwap snapped to downbeat.
        let meta_145 = TrackMixMetadata {
            duration_ms: 201_000,
            bpm: Some(145.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(145.0, 201.0)),
            cuepoints: Some(Cuepoints {
                best_fade_out_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 175_000,
                    tempo_bpm: 145.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let meta_150 = TrackMixMetadata {
            duration_ms: 256_000,
            bpm: Some(150.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(150.0, 256.0)),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 16_000,
                    tempo_bpm: 150.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let spec_match = synthesize_auto_transition(&meta_145, &meta_150, &cfg).unwrap();
        assert!(spec_match.tempo.as_ref().unwrap().beatmatched);
        assert_eq!(spec_match.duration_beats, Some(32.0));
        assert!(spec_match.out_curves.eq_low.is_some());
        assert!(spec_match.in_curves.filter_cutoff.is_none());

        // 2. 155 bpm 3A -> 153 bpm 9B (clashing tritone key): tighter 4-bar beatmatched filter transition.
        let mut meta_155 = meta_145.clone();
        meta_155.bpm = Some(155.0);
        meta_155.camelot_key = Some("3A".to_string());
        meta_155.beats = Some(regular_beat_grid(155.0, 201.0));
        let mut meta_153 = meta_150.clone();
        meta_153.bpm = Some(153.0);
        meta_153.camelot_key = Some("9B".to_string());
        meta_153.beats = Some(regular_beat_grid(153.0, 256.0));
        let spec_clash = synthesize_auto_transition(&meta_155, &meta_153, &cfg).unwrap();
        assert!(spec_clash.tempo.as_ref().unwrap().beatmatched);
        assert_eq!(spec_clash.duration_beats, Some(16.0));
        assert!(spec_clash.in_curves.filter_cutoff.is_some());

        // 3. 153 bpm 9B -> 125 bpm 1A (BPM ratio 1.22 > 1.08): non-beatmatched equal-power fade.
        let mut meta_125 = meta_150.clone();
        meta_125.bpm = Some(125.0);
        meta_125.camelot_key = Some("1A".to_string());
        meta_125.beats = Some(regular_beat_grid(125.0, 256.0));
        let spec_non_bm = synthesize_auto_transition(&meta_153, &meta_125, &cfg).unwrap();
        assert!(spec_non_bm.tempo.is_none());
        assert!(spec_non_bm.duration_beats.is_none());
    }

    #[test]
    fn fade_out_cuepoint_near_track_end_centers_midpoint_without_overflowing_eof() {
        let cfg = MixConfig::default();
        // Matches real Spotify `CUEPOINTS` where `best_fade_out_cuepoint` sits ~1.6 s before EOF.
        let meta_a = TrackMixMetadata {
            duration_ms: 201_000,
            bpm: Some(145.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(145.0, 201.0)),
            cuepoints: Some(Cuepoints {
                best_fade_out_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 199_421,
                    tempo_bpm: 145.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let meta_b = TrackMixMetadata {
            duration_ms: 256_000,
            bpm: Some(150.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(150.0, 256.0)),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 12_800,
                    tempo_bpm: 150.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        let spec = synthesize_auto_transition(&meta_a, &meta_b, &cfg)
            .expect("fade_out_cuepoint near EOF must synthesize without overflow");
        let start_a_sec = spec.start_a_frame as f64 / f64::from(SAMPLE_RATE);
        let dur_sec = spec.duration_frames as f64 / f64::from(SAMPLE_RATE);
        let mid_a_sec = start_a_sec + 0.5 * dur_sec;
        // With `best_out` only 1.6 s before EOF, a 2-bar blend (~3.3 s) centers right around
        // 199.4 s without clamping away from the cuepoint or overflowing track A EOF.
        assert!(
            (mid_a_sec - 199.421).abs() <= 1.5,
            "expected midpoint near 199.4 s, got start={start_a_sec}, dur={dur_sec}, mid={mid_a_sec}"
        );
        assert!(
            start_a_sec + dur_sec <= 201.5,
            "transition overflows track A EOF: end={}",
            start_a_sec + dur_sec
        );

        // Non-beatmatched fallback centers +/-2.5 s around `cue_a` clamped to EOF (`end_a = 201.0 s`,
        // `start_a = 199.421 - 2.5 = 196.921 s`, `dur = 4.079 s`).
        let mut meta_slow = meta_b;
        meta_slow.bpm = Some(110.0);
        meta_slow.beats = Some(regular_beat_grid(110.0, 256.0));
        let spec_fb = synthesize_auto_transition(&meta_a, &meta_slow, &cfg)
            .expect("non-beatmatched fallback must center around cue_a clamped to EOF");
        let fb_start_sec = spec_fb.start_a_frame as f64 / f64::from(SAMPLE_RATE);
        let fb_dur_sec = spec_fb.duration_frames as f64 / f64::from(SAMPLE_RATE);
        assert!((fb_start_sec - 196.921).abs() < 0.05);
        assert!((fb_start_sec + fb_dur_sec - 201.0).abs() < 0.05);
    }

    #[test]
    fn auto_synthesizer_checks_local_cue_tempo_and_allows_ten_percent_stretch() {
        let cfg = MixConfig::default();

        // 1. 126 -> 139 BPM (ratio 1.103 <= 1.112) beatmatches even when genre beatmatchability is 0.0.
        let meta_a = TrackMixMetadata {
            duration_ms: 220_000,
            bpm: Some(126.0),
            camelot_key: Some("8A".to_string()),
            beats: Some(regular_beat_grid(126.0, 220.0)),
            cuepoints: Some(Cuepoints {
                best_fade_out_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 200_000,
                    tempo_bpm: 126.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.0),
            ..Default::default()
        };
        let meta_b = TrackMixMetadata {
            duration_ms: 210_000,
            bpm: Some(139.0),
            camelot_key: Some("8A".to_string()),
            beats: Some(regular_beat_grid(139.0, 210.0)),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 16_000,
                    tempo_bpm: 139.0,
                    confidence: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(1.0),
            ..Default::default()
        };
        let spec_bm = synthesize_auto_transition(&meta_a, &meta_b, &cfg)
            .expect("10% tempo delta with beatmatchability=0.0 must still beatmatch");
        assert!(spec_bm.tempo.as_ref().is_some_and(|t| t.beatmatched));

        // 2. Global BPM looks close (138 vs 147.9, ratio 1.072), but local cuepoint tempo is
        //    174 BPM DnB (ratio 1.261 > 1.112): must fall back to non-beatmatched crossfade.
        let mut meta_dnb_a = meta_a;
        meta_dnb_a.bpm = Some(138.0);
        meta_dnb_a.beats = Some(regular_beat_grid(138.0, 220.0));
        meta_dnb_a
            .cuepoints
            .as_mut()
            .unwrap()
            .best_fade_out_cuepoint
            .as_mut()
            .unwrap()
            .tempo_bpm = 138.0;
        let mut meta_dnb_b = meta_b;
        meta_dnb_b.bpm = Some(147.87);
        meta_dnb_b
            .cuepoints
            .as_mut()
            .unwrap()
            .best_fade_in_cuepoint
            .as_mut()
            .unwrap()
            .tempo_bpm = 174.0;
        let spec_dnb = synthesize_auto_transition(&meta_dnb_a, &meta_dnb_b, &cfg)
            .expect("mismatched local cue tempo must synthesize non-beatmatched fallback");
        assert!(spec_dnb.tempo.is_none());
    }

    #[test]
    fn transferred_audio_fade_json_parses_cubic_bezier_and_validates_pair() {
        use crate::playback::mix::SpecialRole;
        use crate::playback::mix::curve::{apply_semantics, eval_curves};

        let cfg = MixConfig::default();
        let meta_a = TrackMixMetadata {
            duration_ms: 201_000,
            bpm: Some(145.0),
            beats: Some(regular_beat_grid(145.0, 201.0)),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let meta_b = TrackMixMetadata {
            duration_ms: 256_000,
            bpm: Some(150.0),
            beats: Some(regular_beat_grid(150.0, 256.0)),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        let mut map_a = HashMap::new();
        map_a.insert(
            "audio.fade_out_start_time".to_string(),
            "170444".to_string(),
        );
        map_a.insert("audio.fade_out_duration".to_string(), "26483".to_string());
        map_a.insert(
            "audio.fade_out_curves".to_string(),
            r#"[{"start_point":0,"end_point":0.5,"fade_curve":[{"x":0,"y":1},{"x":1,"y":1}]},{"start_point":0.5,"end_point":1,"fade_curve":[{"x":0,"y":1},{"x":1,"y":0}]}]"#.to_string(),
        );
        map_a.insert(
            "audio.fade_out_eq_low_gain_curves".to_string(),
            r#"[{"start_point":0,"end_point":0.49609375,"fade_curve":[{"x":0,"y":0.5},{"x":1,"y":0.5}]},{"start_point":0.49609375,"end_point":0.5,"fade_curve":[{"x":0,"y":0.5},{"x":0.5,"y":0.5},{"x":0.5,"y":0},{"x":1,"y":0}]},{"start_point":0.5,"end_point":1,"fade_curve":[{"x":0,"y":0},{"x":1,"y":0}]}]"#.to_string(),
        );
        map_a.insert(
            "audio.fade_out_filter_cutoff_curves".to_string(),
            r#"[{"start_point":0,"end_point":0.5,"fade_curve":[{"x":0,"y":0.5},{"x":1,"y":0.5}]},{"start_point":0.5,"end_point":1,"fade_curve":[{"x":0,"y":0.5},{"x":0,"y":0.5},{"x":1,"y":1},{"x":1,"y":1}]}]"#.to_string(),
        );
        map_a.insert(
            "audio.fade_out_filter_resonance_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0.5},{"x":1,"y":0.5}]}]"#
                .to_string(),
        );

        let mut map_b = HashMap::new();
        map_b.insert("audio.fade_in_start_time".to_string(), "12800".to_string());
        map_b.insert("audio.fade_in_duration".to_string(), "25600".to_string());
        map_b.insert("audio.fade_overlap".to_string(), "26483".to_string());
        map_b.insert(
            "audio.fade_in_curves".to_string(),
            r#"[{"start_point":0,"end_point":0.5,"fade_curve":[{"x":0,"y":0},{"x":1,"y":1}]},{"start_point":0.5,"end_point":1,"fade_curve":[{"x":0,"y":1},{"x":1,"y":1}]}]"#.to_string(),
        );
        map_b.insert(
            "audio.fade_in_eq_low_gain_curves".to_string(),
            r#"[{"start_point":0,"end_point":0.49609375,"fade_curve":[{"x":0,"y":0},{"x":1,"y":0}]},{"start_point":0.49609375,"end_point":0.5,"fade_curve":[{"x":0,"y":0},{"x":0.5,"y":0},{"x":0.5,"y":0.5},{"x":1,"y":0.5}]},{"start_point":0.5,"end_point":1,"fade_curve":[{"x":0,"y":0.5},{"x":1,"y":0.5}]}]"#.to_string(),
        );

        let spec = transition_from_fade_metadata(
            TrackTransitionContext {
                track_uri: "spotify:track:fixture_a",
                row_uid: "row_a",
                meta: &meta_a,
            },
            &map_a,
            TrackTransitionContext {
                track_uri: "spotify:track:fixture_b",
                row_uid: "row_b",
                meta: &meta_b,
            },
            &map_b,
            &cfg,
        )
        .expect("valid transferred fade metadata must build TransitionSpec");

        assert_eq!(spec.start_a_frame, ms_to_frames(170_444));
        assert_eq!(spec.start_b_frame, ms_to_frames(12_800));
        assert_eq!(spec.duration_beats, Some(64.0));
        assert!(spec.tempo.as_ref().unwrap().beatmatched);

        // Bipolar EQ semantics: 0.5 -> 1.0 linear unity, 0.0 -> Kill.
        let eq_sem = spec.out_curves.eq_semantics.as_ref().unwrap();
        let eq_start = apply_semantics(
            eval_curves(spec.out_curves.eq_low.as_ref().unwrap(), 0.2).unwrap(),
            eq_sem,
        );
        assert!((eq_start.as_linear_gain().unwrap() - 1.0).abs() < 1e-6);
        let eq_end = apply_semantics(
            eval_curves(spec.out_curves.eq_low.as_ref().unwrap(), 0.8).unwrap(),
            eq_sem,
        );
        assert_eq!(eq_end.role, Some(SpecialRole::Kill));

        // Resonance semantics: 0.5 -> DJ neutral Q (~1.35).
        let res_sem = spec.out_curves.filter_resonance_semantics.as_ref().unwrap();
        let res_val = apply_semantics(
            eval_curves(spec.out_curves.filter_resonance.as_ref().unwrap(), 0.5).unwrap(),
            res_sem,
        );
        assert!(
            (res_val.numeric.unwrap() - librespot_playback::mix::filters::DJ_NEUTRAL_FILTER_Q)
                .abs()
                < 1e-6
        );

        // Pair consistency guard: mismatched `audio.fade_overlap` (e.g. queued track) must reject.
        map_b.insert("audio.fade_overlap".to_string(), "14656".to_string());
        assert!(
            transition_from_fade_metadata(
                TrackTransitionContext {
                    track_uri: "spotify:track:fixture_a",
                    row_uid: "row_a",
                    meta: &meta_a,
                },
                &map_a,
                TrackTransitionContext {
                    track_uri: "spotify:track:fixture_b",
                    row_uid: "row_b",
                    meta: &meta_b,
                },
                &map_b,
                &cfg,
            )
            .is_none()
        );
    }

    #[test]
    fn custom_recipe_handles_halftime_dnb_cut_and_preset_type_fallback() {
        use crate::protocol::transition::{FilterFxStyle, PresetType, VolumeStyle};

        let cfg = MixConfig::default();
        let meta = TrackMixMetadata::default();

        // 1. Half-time non-beatmatched custom cut (174 BPM -> 86.87 BPM, 5000 ms, volume cut + filter 6).
        let mut preset_cut = Preset {
            id: 1,
            volume_style_override: MessageField::some(VolumeStyle {
                id: 1,
                ..Default::default()
            }),
            filter_fx_style_override: MessageField::some(FilterFxStyle {
                id: 6,
                ..Default::default()
            }),
            ..Default::default()
        };
        preset_cut.type_ = protobuf::EnumOrUnknown::new(PresetType::PRESET_TYPE_FADE);
        let proto_cut = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:dnb_a".to_string(),
                track_b_uri: "spotify:track:dnb_b".to_string(),
                track_a_row_id: "r1".to_string(),
                track_b_row_id: "r2".to_string(),
                start_a_ms: 157_043,
                start_b_ms: 62_814,
                duration_ms: 5_000,
                speed_a: Some(1.0),
                speed_b: Some(1.0),
                is_beatmatched: false,
                bpm_a: 174.0,
                bpm_b: 86.87,
                item_speed_a: 1.0,
                item_speed_b: 1.0,
                ..Default::default()
            }),
            preset: MessageField::some(preset_cut),
            is_overlap_override: true,
            ..Default::default()
        };
        let spec_cut = transition_proto_to_spec(
            &proto_cut,
            TrackTransitionContext {
                track_uri: "spotify:track:dnb_a",
                row_uid: "r1",
                meta: &meta,
            },
            TrackTransitionContext {
                track_uri: "spotify:track:dnb_b",
                row_uid: "r2",
                meta: &meta,
            },
            &cfg,
        )
        .expect("custom cut recipe must produce spec");
        assert!(spec_cut.tempo.is_none());
        assert!(spec_cut.out_curves.filter_cutoff.is_some());

        // 2. Newer preset ID (8) with `PRESET_TYPE_BEATMATCHED_FADE` falls back cleanly to BassSwap.
        let mut preset_8 = Preset {
            id: 8,
            ..Default::default()
        };
        preset_8.type_ = protobuf::EnumOrUnknown::new(PresetType::PRESET_TYPE_BEATMATCHED_FADE);
        let proto_bm = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:dnb_b".to_string(),
                track_b_uri: "spotify:track:dnb_c".to_string(),
                start_a_ms: 215_169,
                start_b_ms: 74_481,
                duration_ms: 11_035,
                duration_bars: Some(8),
                is_beatmatched: true,
                bpm_a: 174.0,
                bpm_b: 174.0,
                ..Default::default()
            }),
            preset: MessageField::some(preset_8),
            is_overlap_override: true,
            ..Default::default()
        };
        let spec_bm = transition_proto_to_spec(
            &proto_bm,
            TrackTransitionContext {
                track_uri: "spotify:track:dnb_b",
                row_uid: "",
                meta: &meta,
            },
            TrackTransitionContext {
                track_uri: "spotify:track:dnb_c",
                row_uid: "",
                meta: &meta,
            },
            &cfg,
        )
        .expect("beatmatched preset 8 recipe must produce spec");
        assert!(spec_bm.tempo.as_ref().unwrap().beatmatched);
        assert_eq!(spec_bm.duration_beats, Some(32.0));
        assert!(spec_bm.out_curves.eq_low.is_some());
    }

    #[test]
    fn auto_synthesizer_restricts_secondary_cuepoints_to_outro_and_intro_windows() {
        let cfg = MixConfig::default();

        // Build vocal activity tracks at 10 Hz (`source_sample_rate_hz = 10`, `samples_between_windows = 1`)
        // where Track A has heavy vocals around its outro (210..240 s) and zero vocals at an early phrase (35..65 s),
        // and Track B has heavy vocals in its intro (0..35 s) and zero vocals deep in the middle (120..160 s).
        let mut probs_a = vec![0i32; 2600];
        for p in &mut probs_a[2100..2400] {
            *p = 100;
        }
        let mut probs_b = vec![0i32; 2600];
        for p in &mut probs_b[0..350] {
            *p = 100;
        }
        let va_a = VocalActivity {
            source_sample_rate_hz: 10.0,
            samples_between_windows: 1,
            first_window_sample_start: 0,
            vocal_activity_probabilities: probs_a,
            ..Default::default()
        };
        let va_b = VocalActivity {
            source_sample_rate_hz: 10.0,
            samples_between_windows: 1,
            first_window_sample_start: 0,
            vocal_activity_probabilities: probs_b,
            ..Default::default()
        };

        let meta_a = TrackMixMetadata {
            duration_ms: 256_000,
            bpm: Some(150.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(150.0, 256.0)),
            vocal_activity: Some(va_a),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 25_600,
                    tempo_bpm: 150.0,
                    confidence: 0.7,
                    ..Default::default()
                }),
                best_fade_out_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 230_000,
                    tempo_bpm: 150.0,
                    confidence: 0.5,
                    ..Default::default()
                }),
                fade_out_cuepoints: vec![
                    Cuepoint {
                        position_ms: 51_200, // Early vocal-free phrase (must be rejected)
                        tempo_bpm: 150.0,
                        confidence: 0.95,
                        ..Default::default()
                    },
                    Cuepoint {
                        position_ms: 110_000, // Mid-track phrase (must be rejected)
                        tempo_bpm: 150.0,
                        confidence: 0.95,
                        ..Default::default()
                    },
                    Cuepoint {
                        position_ms: 205_000, // Valid vocal-free outro phrase (80% of 256 s)
                        tempo_bpm: 150.0,
                        confidence: 0.85,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        // Leave `duration_ms = 0` on Track B (matching live Spirc where Track B isn't loaded yet)
        // so duration must be inferred from Track B's `BEATS` grid tail.
        let meta_b = TrackMixMetadata {
            duration_ms: 0,
            bpm: Some(150.0),
            camelot_key: Some("2B".to_string()),
            beats: Some(regular_beat_grid(150.0, 256.0)),
            vocal_activity: Some(va_b),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 16_000,
                    tempo_bpm: 150.0,
                    confidence: 0.5,
                    ..Default::default()
                }),
                fade_in_cuepoints: vec![
                    Cuepoint {
                        position_ms: 48_000, // Valid vocal-free intro phrase (within <= 60 s)
                        tempo_bpm: 150.0,
                        confidence: 0.8,
                        ..Default::default()
                    },
                    Cuepoint {
                        position_ms: 140_000, // Mid-track phrase (must be rejected)
                        tempo_bpm: 150.0,
                        confidence: 0.99,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        let spec = synthesize_auto_transition(&meta_a, &meta_b, &cfg)
            .expect("auto synthesizer must find valid outro/intro pair");
        let start_a_sec = spec.start_a_frame as f64 / f64::from(SAMPLE_RATE);
        let start_b_sec = spec.start_b_frame as f64 / f64::from(SAMPLE_RATE);

        // Track A must fade out in its outro region (>= 180 s), never at 38.4 s or 97 s.
        assert!(
            start_a_sec >= 180.0,
            "Auto DJ cut off Track A too early: start_a_sec={start_a_sec}"
        );
        // Track B must enter in its intro region (<= 60 s), never at 140 s.
        assert!(
            start_b_sec <= 60.0,
            "Auto DJ skipped too far into Track B: start_b_sec={start_b_sec}"
        );

        // Even when the ONLY secondary fade_out_cuepoints are early (51 s, 110 s) and the
        // outro `best_fade_out_cuepoint` (230 s) has heavy vocal overlap, Auto DJ must still
        // stay at the outro rather than cutting off the first half of Track A.
        let mut meta_a_only_early = meta_a;
        meta_a_only_early
            .cuepoints
            .as_mut()
            .unwrap()
            .fade_out_cuepoints
            .retain(|c| c.position_ms < 150_000);
        let mut meta_b_only_late = meta_b;
        meta_b_only_late
            .cuepoints
            .as_mut()
            .unwrap()
            .fade_in_cuepoints
            .retain(|c| c.position_ms > 100_000);

        let spec_best = synthesize_auto_transition(&meta_a_only_early, &meta_b_only_late, &cfg)
            .expect("auto synthesizer must fall back to best outro/intro cuepoints");
        let best_start_a_sec = spec_best.start_a_frame as f64 / f64::from(SAMPLE_RATE);
        let best_dur_sec = spec_best.duration_frames as f64 / f64::from(SAMPLE_RATE);
        let best_end_a_sec = best_start_a_sec + best_dur_sec;
        let best_start_b_sec = spec_best.start_b_frame as f64 / f64::from(SAMPLE_RATE);
        assert!(
            best_start_a_sec >= 200.0 && (best_end_a_sec - 230.0).abs() <= 2.0,
            "expected outro aligned to best_fade_out_cuepoint (~230 s), got start={best_start_a_sec}, end={best_end_a_sec}"
        );
        assert!(
            best_start_b_sec <= 20.0,
            "expected intro best_fade_in_cuepoint (~16 s), got start_b_sec={best_start_b_sec}"
        );
    }

    #[test]
    fn classify_context_mix_signal_respects_explicit_modes_off_over_track_metadata() {
        let mut track_with_fade = ProvidedTrack::default();
        track_with_fade.metadata.insert(
            "audio.fade_out_start_time".to_string(),
            "170444".to_string(),
        );

        // Track fade metadata enables mix when session modes are unspecified.
        assert_eq!(
            classify_context_mix_signal(None, None, Some(&track_with_fade), None),
            ContextMixSignal::Enabled
        );

        // Explicit session mode OFF overrides track fade metadata and context metadata.
        let mut modes_off = HashMap::new();
        modes_off.insert("automix.mode".to_string(), "off".to_string());
        let mut ctx_on = HashMap::new();
        ctx_on.insert("is_mixed".to_string(), "true".to_string());
        assert_eq!(
            classify_context_mix_signal(
                Some(&modes_off),
                Some(&ctx_on),
                Some(&track_with_fade),
                None
            ),
            ContextMixSignal::Disabled
        );

        // Explicit session mode ON enables mix even without track metadata.
        let mut modes_on = HashMap::new();
        modes_on.insert("automix.mode".to_string(), "mixed".to_string());
        assert_eq!(
            classify_context_mix_signal(Some(&modes_on), None, None, None),
            ContextMixSignal::Enabled
        );

        // No hints anywhere stays Unspecified so playlist MIX_STATE is consulted.
        assert_eq!(
            classify_context_mix_signal(None, None, None, None),
            ContextMixSignal::Unspecified
        );
    }

    #[test]
    fn mismatched_meta_a_recipe_does_not_shadow_valid_meta_b_recipe_and_fade_respects_non_bm() {
        let cfg = MixConfig::default();
        let meta_a = TrackMixMetadata {
            duration_ms: 200_000,
            bpm: Some(140.0),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let meta_b = TrackMixMetadata {
            duration_ms: 210_000,
            bpm: Some(145.0),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        // 1. Track A carries a stale recipe for (prev -> A) while Track B carries valid (A -> B).
        let stale_tr = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:prev".to_string(),
                track_b_uri: "spotify:track:aaa".to_string(),
                start_a_ms: 100_000,
                start_b_ms: 0,
                duration_ms: 8_000,
                ..Default::default()
            }),
            ..Default::default()
        };
        let valid_tr = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:aaa".to_string(),
                track_b_uri: "spotify:track:bbb".to_string(),
                start_a_ms: 170_000,
                start_b_ms: 4_000,
                duration_ms: 10_000,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut map_a = HashMap::new();
        map_a.insert(
            "transition_recipe".to_string(),
            BASE64.encode(&stale_tr.write_to_bytes().unwrap()),
        );
        let mut map_b = HashMap::new();
        map_b.insert(
            "transition_recipe".to_string(),
            BASE64.encode(&valid_tr.write_to_bytes().unwrap()),
        );
        let candidates = collect_track_metadata_recipes(&map_a, &map_b);
        assert_eq!(candidates.len(), 2);
        let ctx_a = TrackTransitionContext {
            track_uri: "spotify:track:aaa",
            row_uid: "r1",
            meta: &meta_a,
        };
        let ctx_b = TrackTransitionContext {
            track_uri: "spotify:track:bbb",
            row_uid: "r2",
            meta: &meta_b,
        };
        let matched = candidates
            .iter()
            .find_map(|p| transition_proto_to_spec(p, ctx_a, ctx_b, &cfg))
            .expect("valid recipe on meta_b must be matched after stale meta_a fails");
        assert_eq!(matched.start_a_frame, ms_to_frames(170_000));
        assert_eq!(matched.start_b_frame, ms_to_frames(4_000));

        // 2. Priority 2 transferred fade with different BPMs (140 vs 145) and EQUAL fade durations
        //    (5000 ms == 5000 ms) is a non-beatmatched fade/cut and must NOT force beatmatching.
        let mut fade_a = HashMap::new();
        fade_a.insert(
            "audio.fade_out_start_time".to_string(),
            "180000".to_string(),
        );
        fade_a.insert("audio.fade_out_duration".to_string(), "5000".to_string());
        let mut fade_b = HashMap::new();
        fade_b.insert("audio.fade_in_start_time".to_string(), "0".to_string());
        fade_b.insert("audio.fade_in_duration".to_string(), "5000".to_string());
        fade_b.insert("audio.fade_overlap".to_string(), "5000".to_string());
        let fade_spec = transition_from_fade_metadata(ctx_a, &fade_a, ctx_b, &fade_b, &cfg)
            .expect("valid non-beatmatched transferred fade must resolve");
        assert!(
            fade_spec.tempo.is_none(),
            "equal-duration fade between different BPMs must not force beatmatching"
        );
    }

    #[test]
    fn matching_transferred_wire_curves_merge_onto_recipe_and_reject_mismatched_timing() {
        use crate::playback::mix::curve::eval_curves;
        use crate::protocol::transition::Preset;

        let cfg = MixConfig::default();
        let meta = TrackMixMetadata::default();
        let proto = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:a1".to_string(),
                track_b_uri: "spotify:track:b1".to_string(),
                start_a_ms: 170_000,
                start_b_ms: 4_000,
                duration_ms: 15_000,
                duration_bars: Some(8),
                is_beatmatched: true,
                bpm_a: 128.0,
                bpm_b: 128.0,
                ..Default::default()
            }),
            preset: MessageField::some(Preset {
                id: 999, // hypothetical future unmapped preset
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut spec = transition_proto_to_spec(
            &proto,
            TrackTransitionContext {
                track_uri: "spotify:track:a1",
                row_uid: "",
                meta: &meta,
            },
            TrackTransitionContext {
                track_uri: "spotify:track:b1",
                row_uid: "",
                meta: &meta,
            },
            &cfg,
        )
        .unwrap();

        let mut map_a = HashMap::new();
        map_a.insert(
            "audio.fade_out_start_time".to_string(),
            "170000".to_string(),
        );
        map_a.insert("audio.fade_out_duration".to_string(), "15000".to_string());
        map_a.insert(
            "audio.fade_out_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":1},{"x":1,"y":0}]}]"#
                .to_string(),
        );
        let mut map_b = HashMap::new();
        map_b.insert("audio.fade_in_start_time".to_string(), "4000".to_string());
        map_b.insert("audio.fade_overlap".to_string(), "15000".to_string());
        map_b.insert(
            "audio.fade_in_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0},{"x":1,"y":1}]}]"#
                .to_string(),
        );

        assert!(apply_matching_transferred_wire_curves(
            &mut spec,
            &proto,
            "spotify:track:b1",
            &map_a,
            &map_b
        ));
        // Merged linear curve evaluates to 0.5 at midpoint while keeping recipe TempoPlan.
        assert!(
            (eval_curves(spec.out_curves.volume.as_ref().unwrap(), 0.5).unwrap() - 0.5).abs()
                < 1e-6
        );
        assert!(spec.tempo.as_ref().unwrap().beatmatched);
        assert_eq!(spec.duration_beats, Some(32.0));

        // Mismatched duration (e.g. relink fallback) must NOT merge.
        map_a.insert("audio.fade_out_duration".to_string(), "7500".to_string());
        assert!(!apply_matching_transferred_wire_curves(
            &mut spec,
            &proto,
            "spotify:track:b1",
            &map_a,
            &map_b
        ));
    }

    #[test]
    fn wire_fade_metadata_parses_echo_reverb_and_roll_curves_without_clamping_ms() {
        use crate::playback::mix::curve::eval_curves;

        let mut map_a = HashMap::new();
        map_a.insert(
            "audio.fade_out_echo_delay_time_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":469.25},{"x":1,"y":469.25}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_echo_dry_wet_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0},{"x":1,"y":0.52}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_echo_feedback_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0.67},{"x":1,"y":0.67}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_echo_send_level_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":1},{"x":1,"y":1}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_decay_time_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":7260},{"x":1,"y":7260}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_brightness_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0.6928},{"x":1,"y":0.6928}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_damping_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0.1},{"x":1,"y":0.1}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_dry_wet_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0},{"x":1,"y":0.85}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_room_size_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":0.5},{"x":1,"y":0.5}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_reverb_send_level_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":1},{"x":1,"y":1}]}]"#
                .to_string(),
        );
        map_a.insert(
            "audio.fade_out_roll_time_curves".to_string(),
            r#"[{"start_point":0,"end_point":1,"fade_curve":[{"x":0,"y":7748},{"x":1,"y":7748}]}]"#
                .to_string(),
        );

        let deck = parse_deck_fade_curves(&map_a, "out");
        let echo = deck.echo.as_ref().expect("echo curves must parse");
        assert!(
            (eval_curves(echo.delay_time_ms.as_ref().unwrap(), 0.5).unwrap() - 469.25).abs() < 1e-6
        );
        assert!((eval_curves(echo.feedback.as_ref().unwrap(), 0.5).unwrap() - 0.67).abs() < 1e-6);
        assert!((eval_curves(echo.dry_wet.as_ref().unwrap(), 1.0).unwrap() - 0.52).abs() < 1e-6);

        let rev = deck.reverb.as_ref().expect("reverb curves must parse");
        assert!(
            (eval_curves(rev.decay_time_ms.as_ref().unwrap(), 0.5).unwrap() - 7260.0).abs() < 1e-6
        );
        assert!(
            (eval_curves(rev.brightness.as_ref().unwrap(), 0.5).unwrap() - 0.6928).abs() < 1e-6
        );
        assert!((eval_curves(rev.dry_wet.as_ref().unwrap(), 1.0).unwrap() - 0.85).abs() < 1e-6);

        assert!(
            (eval_curves(deck.roll_time_ms.as_ref().unwrap(), 0.5).unwrap() - 7748.0).abs() < 1e-6
        );
    }

    #[test]
    fn scale_bpm_recovers_native_b_direction_from_matched_wire_bpm() {
        let cfg = MixConfig::default();
        let meta = TrackMixMetadata::default();
        // Real captured wire convention: `bpm_a == bpm_b == matched_bpm`, `speed_b == matched / native_b`.
        // Here Track B native BPM is ~127.56, played at speed_b = 0.9871 to match 125.918 BPM.
        let proto = Transition {
            overlap: MessageField::some(Overlap {
                track_a_uri: "spotify:track:a".to_string(),
                track_b_uri: "spotify:track:b".to_string(),
                start_a_ms: 150_000,
                start_b_ms: 8_000,
                duration_ms: 15_248,
                duration_bars: Some(8),
                is_beatmatched: true,
                bpm_a: 125.918,
                bpm_b: 125.918,
                speed_a: Some(1.0),
                speed_b: Some(0.9871),
                item_speed_a: 1.0,
                item_speed_b: 1.0,
                ..Default::default()
            }),
            preset: MessageField::some(Preset {
                id: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let spec = transition_proto_to_spec(
            &proto,
            TrackTransitionContext {
                track_uri: "spotify:track:a",
                row_uid: "",
                meta: &meta,
            },
            TrackTransitionContext {
                track_uri: "spotify:track:b",
                row_uid: "",
                meta: &meta,
            },
            &cfg,
        )
        .expect("beatmatched recipe must resolve");
        let tempo = spec.tempo.expect("must include tempo plan");
        assert!((tempo.bpm_a - 125.918).abs() < 1e-3);
        let expected_native_b = 125.918 / 0.9871;
        assert!(
            (tempo.bpm_b - expected_native_b).abs() < 0.01,
            "expected native_b={expected_native_b:.3}, got {:.3}",
            tempo.bpm_b
        );
    }

    #[test]
    fn automix_dense_vocal_integral_eliminates_16pt_aliasing() {
        // 10 Hz vocal activity windows (100 ms per frame) over a 16 s overlap.
        // Place narrow 200 ms vocal spikes centered at 0.25 s, 1.25 s, ..., 15.25 s
        // — strictly between the old 16-point sample centers (0.5, 1.5, ..., 15.5 s).
        let mut probs = vec![0i32; 200];
        for sec in 0..16 {
            probs[sec * 10 + 2] = 100; // [sec + 0.2, sec + 0.3)
            probs[sec * 10 + 3] = 100; // [sec + 0.3, sec + 0.4)
        }
        let va = VocalActivity {
            source_sample_rate_hz: 10.0,
            samples_between_windows: 1,
            first_window_sample_start: 0,
            vocal_activity_probabilities: probs,
            ..Default::default()
        };
        // Exact overlap integral over [0, 16 s] is 2/10 = 0.20 (old 16-point sampling saw 0.0!).
        let clash = vocal_clash_score_pair(Some(&va), Some(&va), 0.0, 0.0, 16.0, 16.0);
        assert!(
            (clash - 0.20).abs() < 1e-6,
            "expected exact dense vocal integral 0.20, got {clash:.6}"
        );
    }

    #[test]
    fn automix_guardrails_intro_skip_local_bpm_presets_and_missing_beats() {
        use crate::playback::mix::curve::eval_curves;
        use crate::protocol::cuepoints::Cuepoint;

        let cfg = MixConfig::default();

        // 1. Intro-skip guard: Track B (< 240 s) has a vocal intro around best_fade_in (8 s) and a
        //    totally clean secondary cue at 45 s (high confidence). Auto-Mix must NOT skip > 30 s.
        let mut probs_a = vec![0i32; 2200];
        for p in &mut probs_a[1600..2100] {
            *p = 60;
        }
        let mut probs_b = vec![0i32; 2200];
        for p in &mut probs_b[0..300] {
            *p = 70;
        }
        let make_va = |probs: Vec<i32>| VocalActivity {
            source_sample_rate_hz: 10.0,
            samples_between_windows: 1,
            first_window_sample_start: 0,
            vocal_activity_probabilities: probs,
            ..Default::default()
        };

        let meta_a = TrackMixMetadata {
            duration_ms: 210_000,
            bpm: Some(128.0),
            camelot_key: Some("1A".to_string()),
            beats: Some(regular_beat_grid(128.0, 210.0)),
            vocal_activity: Some(make_va(probs_a)),
            cuepoints: Some(Cuepoints {
                best_fade_out_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 196_000,
                    tempo_bpm: 128.0,
                    confidence: 0.7,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };
        let meta_b = TrackMixMetadata {
            duration_ms: 200_000,
            bpm: Some(128.0),
            camelot_key: Some("6B".to_string()), // Camelot tier 3 clash with 1A!
            beats: Some(regular_beat_grid(128.0, 200.0)),
            vocal_activity: Some(make_va(probs_b)),
            cuepoints: Some(Cuepoints {
                best_fade_in_cuepoint: MessageField::some(Cuepoint {
                    position_ms: 8_000,
                    tempo_bpm: 128.0,
                    confidence: 0.4,
                    ..Default::default()
                }),
                fade_in_cuepoints: vec![Cuepoint {
                    position_ms: 45_000, // Deep first-verse cue must be rejected on < 240 s track
                    tempo_bpm: 128.0,
                    confidence: 0.99,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            mixable: Some(true),
            beatmatchability: Some(0.95),
            ..Default::default()
        };

        let spec = synthesize_auto_transition(&meta_a, &meta_b, &cfg)
            .expect("beatmatched transition must synthesize");
        let start_b_sec = spec.start_b_frame as f64 / f64::from(SAMPLE_RATE);
        assert!(
            start_b_sec <= 30.0,
            "Track B (< 240 s) skipped too deep into verse: start_b_sec={start_b_sec:.2}"
        );
        // 2. Camelot tier-3 clash must use BassSwapLpFilterIn (LP filter < 0.5 at u = 0), never HP.
        let fc_in = spec
            .in_curves
            .filter_cutoff
            .as_ref()
            .expect("tier-3 clash must apply incoming LP filter sweep");
        let fc_start = eval_curves(fc_in, 0.0).unwrap();
        assert!(
            fc_start < 0.5,
            "tier-3 clash must low-pass filter Deck B in (< 0.5), got {fc_start:.3}"
        );

        // 3. Harmonic (tier 0) 2-bar transition must use BassSwap (EQ curves), NOT SimpleFade.
        let mut meta_b_harm = meta_b.clone();
        meta_b_harm.camelot_key = Some("1A".to_string());
        // Heavy vocal overlap on both tracks forces a tight 2-bar blend.
        meta_b_harm.vocal_activity = Some(make_va(vec![100; 2200]));
        let mut meta_a_voc = meta_a.clone();
        meta_a_voc.vocal_activity = Some(make_va(vec![100; 2200]));
        let spec_2bar = synthesize_auto_transition(&meta_a_voc, &meta_b_harm, &cfg)
            .expect("harmonic 2-bar transition must synthesize");
        assert_eq!(spec_2bar.duration_beats, Some(8.0));
        assert!(
            spec_2bar.out_curves.eq_low.is_some() && spec_2bar.in_curves.eq_low.is_some(),
            "harmonic 2-bar blend must use BassSwap EQ curves, not SimpleFade"
        );

        // 4. Local window BPM seeding overrides discrepant global AudioAttributes.bpm.
        let mut meta_a_drift = meta_a.clone();
        meta_a_drift.bpm = Some(124.9); // Global tag disagrees with real 129 BPM beat grid
        meta_a_drift.beats = Some(regular_beat_grid(129.0, 210.0));
        let mut meta_b_129 = meta_b_harm.clone();
        meta_b_129.bpm = Some(129.0);
        meta_b_129.beats = Some(regular_beat_grid(129.0, 200.0));
        let spec_local = synthesize_auto_transition(&meta_a_drift, &meta_b_129, &cfg)
            .expect("local window BPM transition must synthesize");
        let tempo_local = spec_local.tempo.expect("must be beatmatched");
        assert!(
            (tempo_local.bpm_a - 129.0).abs() < 0.25,
            "TempoPlan.bpm_a must seed from local 129 BPM beat grid, not global 124.9 (got {:.3})",
            tempo_local.bpm_a
        );

        // 5. Missing BEATS on either track (or mismatched beats_per_bar) falls back to non-BM fade.
        let mut meta_b_no_beats = meta_b.clone();
        meta_b_no_beats.beats = None;
        let spec_no_beats = synthesize_auto_transition(&meta_a, &meta_b_no_beats, &cfg)
            .expect("missing BEATS must still synthesize non-BM crossfade");
        assert!(
            spec_no_beats.tempo.is_none(),
            "missing BEATS grid must fall back to non-beatmatched crossfade"
        );

        let mut meta_b_waltz = meta_b.clone();
        meta_b_waltz.beats.as_mut().unwrap().beats_per_bar = 3;
        let spec_waltz = synthesize_auto_transition(&meta_a, &meta_b_waltz, &cfg)
            .expect("mismatched time signature must fall back to non-BM crossfade");
        assert!(
            spec_waltz.tempo.is_none(),
            "3/4 vs 4/4 time signature must not beatmatch"
        );
    }

    #[test]
    fn resolver_cache_rejects_partial_and_transient_error_responses() {
        let make_entry = |uri: &str,
                          kind: ExtensionKind,
                          status_code: Option<i32>,
                          provider_error_status: Option<i32>,
                          data: Option<Vec<u8>>| {
            ExtendedMetadataEntry {
                kind,
                entity_uri: uri.to_string(),
                status_code,
                provider_error_status,
                etag: None,
                cache_ttl_in_seconds: None,
                type_url: None,
                data: data.map(Into::into),
            }
        };

        let aa_bytes = AudioAttributes {
            bpm: 128.0,
            ..Default::default()
        }
        .write_to_bytes()
        .unwrap();

        // 1. Partial transient error (429 on VOCAL_ACTIVITY) must return best-effort metadata
        //    for the current call WITHOUT poisoning ResolverCache.
        let uri_partial = "spotify:track:partial429";
        let mut cache = ResolverCache::default();
        let partial_entries = vec![
            make_entry(
                uri_partial,
                ExtensionKind::AUDIO_ATTRIBUTES_V2,
                Some(200),
                None,
                Some(aa_bytes.clone()),
            ),
            make_entry(uri_partial, ExtensionKind::BEATS, Some(200), None, None),
            make_entry(uri_partial, ExtensionKind::CUEPOINTS, Some(200), None, None),
            make_entry(
                uri_partial,
                ExtensionKind::VOCAL_ACTIVITY,
                Some(429),
                Some(429),
                None,
            ),
        ];
        let parsed = ingest_track_metadata_entries(&mut cache, &[uri_partial], &partial_entries);
        assert_eq!(parsed[uri_partial].bpm, Some(128.0));
        assert!(
            !cache.tracks.contains_key(uri_partial),
            "partial 429 response must not poison ResolverCache"
        );

        // 2. Dropped core extension array (BEATS omitted entirely due to upstream 503) must not cache.
        let uri_missing = "spotify:track:droppedbeats";
        let dropped_entries = vec![
            make_entry(
                uri_missing,
                ExtensionKind::AUDIO_ATTRIBUTES_V2,
                Some(200),
                None,
                Some(aa_bytes.clone()),
            ),
            make_entry(uri_missing, ExtensionKind::CUEPOINTS, Some(200), None, None),
        ];
        let parsed_drop =
            ingest_track_metadata_entries(&mut cache, &[uri_missing], &dropped_entries);
        assert_eq!(parsed_drop[uri_missing].bpm, Some(128.0));
        assert!(
            !cache.tracks.contains_key(uri_missing),
            "response missing core BEATS extension must not poison ResolverCache"
        );

        // 3. Complete definitive response (200/404 across all core kinds, zero transient errors) caches cleanly.
        let uri_ok = "spotify:track:completeok";
        let ok_entries = vec![
            make_entry(
                uri_ok,
                ExtensionKind::AUDIO_ATTRIBUTES_V2,
                Some(200),
                None,
                Some(aa_bytes),
            ),
            make_entry(uri_ok, ExtensionKind::BEATS, Some(404), None, None),
            make_entry(uri_ok, ExtensionKind::CUEPOINTS, Some(204), None, None),
        ];
        let _ = ingest_track_metadata_entries(&mut cache, &[uri_ok], &ok_entries);
        assert_eq!(
            cache.tracks.get(uri_ok).and_then(|m| m.bpm),
            Some(128.0),
            "complete definitive response must be cached"
        );

        // 4. Playlist MIX_STATE classification: never definitive on empty or transient errors.
        let pl = "spotify:playlist:testmix";
        assert_eq!(classify_playlist_mix_state_entries(pl, &[]), (false, false));
        let err_pl = vec![make_entry(
            pl,
            ExtensionKind::MIX_STATE,
            Some(503),
            Some(503),
            None,
        )];
        assert_eq!(
            classify_playlist_mix_state_entries(pl, &err_pl),
            (false, false)
        );
        let not_mixed_pl = vec![make_entry(
            pl,
            ExtensionKind::MIX_STATE,
            Some(200),
            None,
            Some(
                MixState {
                    is_mixed: false,
                    ..Default::default()
                }
                .write_to_bytes()
                .unwrap(),
            ),
        )];
        assert_eq!(
            classify_playlist_mix_state_entries(pl, &not_mixed_pl),
            (false, true)
        );
        let mixed_pl = vec![make_entry(
            pl,
            ExtensionKind::MIX_STATE,
            Some(200),
            None,
            Some(
                MixState {
                    is_mixed: true,
                    ..Default::default()
                }
                .write_to_bytes()
                .unwrap(),
            ),
        )];
        assert_eq!(
            classify_playlist_mix_state_entries(pl, &mixed_pl),
            (true, true)
        );
    }
}
