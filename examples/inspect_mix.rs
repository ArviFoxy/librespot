use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    env,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::exit,
    time::{SystemTime, UNIX_EPOCH},
};

use data_encoding::{BASE64, BASE64_NOPAD, BASE64URL, BASE64URL_NOPAD, HEXLOWER};
use futures_util::StreamExt;
use librespot::{
    core::{
        SpotifyId, SpotifyUri, authentication::Credentials, cache::Cache, config::SessionConfig,
        dealer::protocol::Message as DealerMessage, session::Session,
    },
    oauth::DeviceAuthClientBuilder,
    protocol::{
        audio_attributes_v2::AudioAttributes,
        automix_mode::AutomixMode,
        connect::{
            Capabilities, Cluster, ClusterUpdate, Device, DeviceInfo, MemberType, PutStateReason,
            PutStateRequest,
        },
        context::Context,
        context_page::ContextPage,
        cuepoints::Cuepoints,
        extension_kind::ExtensionKind,
        mix_beats::Beats,
        mix_state::MixState,
        mix_vocal_activity::VocalActivity,
        mixability::Mixability,
        playlist4_external::SelectedListContent,
        transfer_state::TransferState,
        transition::{Preset, Transition},
    },
};
use protobuf::{EnumOrUnknown, Message, MessageField, UnknownFields, UnknownValueRef};

const KNOWN_FADE_KEYS: &[&str] = &[
    "audio.fade_out_start_time",
    "audio.fade_out_duration",
    "audio.fade_out_uri",
    "audio.fade_out_curves",
    "audio.fade_out_eq_low_gain_curves",
    "audio.fade_out_eq_mid_gain_curves",
    "audio.fade_out_eq_high_gain_curves",
    "audio.fade_out_filter_cutoff_curves",
    "audio.fade_out_filter_resonance_curves",
    "audio.fade_out_echo_delay_time_curves",
    "audio.fade_out_echo_dry_wet_curves",
    "audio.fade_out_echo_feedback_curves",
    "audio.fade_out_echo_send_level_curves",
    "audio.fade_out_reverb_brightness_curves",
    "audio.fade_out_reverb_damping_curves",
    "audio.fade_out_reverb_decay_time_curves",
    "audio.fade_out_reverb_dry_wet_curves",
    "audio.fade_out_reverb_room_size_curves",
    "audio.fade_out_reverb_send_level_curves",
    "audio.fade_out_roll_time_curves",
    "audio.fade_in_start_time",
    "audio.fade_in_duration",
    "audio.fade_in_curves",
    "audio.fade_in_eq_low_gain_curves",
    "audio.fade_in_eq_mid_gain_curves",
    "audio.fade_in_eq_high_gain_curves",
    "audio.fade_in_filter_cutoff_curves",
    "audio.fade_in_filter_resonance_curves",
    "audio.fade_overlap",
];

const RECIPE_METADATA_KEYS: &[&str] = &[
    "transition_recipe",
    "automix.transition_recipe",
    "automix.auto_transition_recipe",
    "mix.transition_recipe",
];

fn usage(bin: &str) -> ! {
    eprintln!(
        "Usage: {bin} [OPTIONS] [PLAYLIST_URI_OR_ID ...]\n\
         \n\
         Options:\n\
           --cache DIR          Credentials cache directory (reuses existing credentials.json or pairs via spotify.com/pair)\n\
           --token TOKEN        Spotify access token\n\
           --limit N            Max tracks printed in single-playlist dump mode (default: 6)\n\
           --save-fixtures DIR  Save raw protobuf fixtures for single-playlist dump mode\n\
           --cluster            Print one-shot live Connect cluster state\n\
           --watch              Passively watch live Connect ClusterUpdates & playlist4 recipes as an invisible tracker (Ctrl-C to stop)\n\
           --scan               Batch-scan all tracks of one or more playlists for playlist4 Transition recipes\n\
           --catalog-dir DIR    Persist deduplicated JSONL observations and reload coverage across runs (DIR/observations.jsonl)"
    );
    exit(2);
}

fn try_decode_base64(value: &str) -> Option<Vec<u8>> {
    let trimmed = value.trim();
    for enc in [BASE64, BASE64_NOPAD, BASE64URL, BASE64URL_NOPAD] {
        if let Ok(bytes) = enc.decode(trimmed.as_bytes()) {
            return Some(bytes);
        }
    }
    None
}

fn parse_playlist_arg(arg: &str) -> Result<(SpotifyId, String), String> {
    let playlist_uri = if arg.starts_with("spotify:") {
        SpotifyUri::from_uri(arg).map_err(|e| format!("Invalid playlist URI {arg:?}: {e}"))?
    } else {
        let id_str = arg
            .split("/playlist/")
            .nth(1)
            .unwrap_or(arg)
            .split('?')
            .next()
            .unwrap_or(arg);
        SpotifyUri::from_uri(&format!("spotify:playlist:{id_str}"))
            .map_err(|e| format!("Invalid playlist ID/URL {arg:?}: {e}"))?
    };

    let SpotifyUri::Playlist {
        id: playlist_id, ..
    } = playlist_uri
    else {
        return Err(format!("Expected a playlist URI, got {playlist_uri:?}"));
    };
    let canonical = format!("spotify:playlist:{}", playlist_id.to_base62());
    Ok((playlist_id, canonical))
}

fn summarize_unknown_fields(unknown: &UnknownFields) -> Vec<String> {
    let mut out = Vec::new();
    for (field_num, val) in unknown.iter() {
        let desc = match val {
            UnknownValueRef::Fixed32(v) => format!("field {field_num} (fixed32={v})"),
            UnknownValueRef::Fixed64(v) => format!("field {field_num} (fixed64={v})"),
            UnknownValueRef::Varint(v) => format!("field {field_num} (varint={v})"),
            UnknownValueRef::LengthDelimited(b) => {
                let preview = match std::str::from_utf8(b) {
                    Ok(s) if s.chars().all(|c| !c.is_control()) => {
                        format!("\"{}\"", &s[..s.len().min(80)])
                    }
                    _ => format!("hex:{}", HEXLOWER.encode(&b[..b.len().min(32)])),
                };
                format!("field {field_num} (bytes[{}]: {preview})", b.len())
            }
        };
        out.push(desc);
    }
    out
}

fn transition_unknown_fields(t: &Transition) -> Vec<String> {
    let mut out = Vec::new();
    for u in summarize_unknown_fields(t.special_fields().unknown_fields()) {
        out.push(format!("Transition.{u}"));
    }
    if let Some(ov) = t.overlap.as_ref() {
        for u in summarize_unknown_fields(ov.special_fields().unknown_fields()) {
            out.push(format!("Overlap.{u}"));
        }
    }
    if let Some(p) = t.preset.as_ref() {
        for u in summarize_unknown_fields(p.special_fields().unknown_fields()) {
            out.push(format!("Preset.{u}"));
        }
    }
    out
}

fn decode_wire_summary(bytes: &[u8]) -> String {
    let mut dummy = MixState::new();
    if dummy.merge_from_bytes(bytes).is_ok() {
        let mut fields = Vec::new();
        if dummy.is_mixed {
            fields.push("field 1 (varint=1)".to_string());
        }
        fields.extend(summarize_unknown_fields(
            dummy.special_fields().unknown_fields(),
        ));
        if !fields.is_empty() {
            return fields.join(", ");
        }
    }
    format!(
        "raw[{}]: {}",
        bytes.len(),
        HEXLOWER.encode(&bytes[..bytes.len().min(48)])
    )
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_map(map: &BTreeMap<String, String>) -> String {
    let mut out = String::from("{");
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(k));
        out.push(':');
        out.push_str(&json_escape(v));
    }
    out.push('}');
    out
}

fn json_str_list(items: &[String]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(item));
    }
    out.push(']');
    out
}

fn json_opt_i32(v: Option<i32>) -> String {
    v.map_or_else(|| "null".to_string(), |n| n.to_string())
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(n) if n.is_finite() => format!("{n}"),
        _ => "null".to_string(),
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn is_interesting_track_key(key: &str) -> bool {
    key.starts_with("audio.fade_")
        || key.starts_with("automix.")
        || key.starts_with("mix.")
        || key.contains("transition")
        || key.contains("recipe")
        || key.contains("curve")
}

fn extract_interesting_meta(meta: &HashMap<String, String>) -> BTreeMap<String, String> {
    meta.iter()
        .filter(|(k, v)| !v.is_empty() && is_interesting_track_key(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn filter_outgoing_meta(meta: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    meta.iter()
        .filter(|(k, _)| !k.starts_with("audio.fade_in_") && k.as_str() != "audio.fade_overlap")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn filter_incoming_meta(meta: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    meta.iter()
        .filter(|(k, _)| !k.starts_with("audio.fade_out_"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn has_fade_curves(meta: &BTreeMap<String, String>) -> bool {
    meta.keys()
        .any(|k| k.starts_with("audio.fade_") && k.ends_with("_curves"))
}

fn find_new_fade_keys(
    meta_a: &BTreeMap<String, String>,
    meta_b: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut out = BTreeSet::new();
    for map in [meta_a, meta_b] {
        for key in map.keys() {
            if key.starts_with("audio.fade_") && !KNOWN_FADE_KEYS.contains(&key.as_str()) {
                out.insert(key.clone());
            }
        }
    }
    out.into_iter().collect()
}

fn preset_has_curve_overrides(p: &Preset) -> Vec<String> {
    let mut names = Vec::new();
    if p.volume_out_curve_override.is_some() {
        names.push("volume_out".to_string());
    }
    if p.volume_in_curve_override.is_some() {
        names.push("volume_in".to_string());
    }
    if let Some(eq) = p.eq_out_curve_overrides.as_ref() {
        if eq.low.is_some() {
            names.push("eq_out.low".to_string());
        }
        if eq.mid.is_some() {
            names.push("eq_out.mid".to_string());
        }
        if eq.high.is_some() {
            names.push("eq_out.high".to_string());
        }
    }
    if let Some(eq) = p.eq_in_curve_overrides.as_ref() {
        if eq.low.is_some() {
            names.push("eq_in.low".to_string());
        }
        if eq.mid.is_some() {
            names.push("eq_in.mid".to_string());
        }
        if eq.high.is_some() {
            names.push("eq_in.high".to_string());
        }
    }
    if let Some(flt) = p.filter_out_curve_overrides.as_ref() {
        if flt.cutoff.is_some() {
            names.push("filter_out.cutoff".to_string());
        }
        if flt.resonance.is_some() {
            names.push("filter_out.resonance".to_string());
        }
        if flt.noise_color.is_some() {
            names.push("filter_out.noise_color".to_string());
        }
    }
    if let Some(flt) = p.filter_in_curve_overrides.as_ref() {
        if flt.cutoff.is_some() {
            names.push("filter_in.cutoff".to_string());
        }
        if flt.resonance.is_some() {
            names.push("filter_in.resonance".to_string());
        }
        if flt.noise_color.is_some() {
            names.push("filter_in.noise_color".to_string());
        }
    }
    if let Some(fx) = p.fx_out_curve_overrides.as_ref() {
        if fx.echo_dry_wet.is_some() {
            names.push("fx_out.echo".to_string());
        }
        if fx.reverb_dry_wet.is_some() {
            names.push("fx_out.reverb".to_string());
        }
        if fx.delay_dry_wet.is_some() {
            names.push("fx_out.delay".to_string());
        }
    }
    if let Some(fx) = p.fx_in_curve_overrides.as_ref() {
        if fx.echo_dry_wet.is_some() {
            names.push("fx_in.echo".to_string());
        }
        if fx.reverb_dry_wet.is_some() {
            names.push("fx_in.reverb".to_string());
        }
        if fx.delay_dry_wet.is_some() {
            names.push("fx_in.delay".to_string());
        }
    }
    names
}

#[derive(Debug, Clone)]
struct RecipeSummary {
    sig: String,
    preset_id: i32,
    preset_type: String,
    vol_style: Option<i32>,
    eq_style: Option<i32>,
    filter_fx_style: Option<i32>,
    fx_style: Option<i32>,
    jogwheel_style: Option<i32>,
    looping_style: Option<i32>,
    duration_bars: Option<i32>,
    duration_ms: i32,
    start_a_ms: i32,
    start_b_ms: i32,
    bpm_a: f32,
    bpm_b: f32,
    speed_a: Option<f32>,
    speed_b: Option<f32>,
    is_beatmatched: bool,
    beatmatch_pref: String,
    is_overlap_override: bool,
    is_preset_id_override: bool,
    curve_overrides: Vec<String>,
    block_types: Vec<String>,
    unknown_fields: Vec<String>,
}

impl RecipeSummary {
    fn from_transition(t: &Transition) -> Self {
        let ov = t.overlap.as_ref();
        let p = t.preset.as_ref();
        let preset_id = p.map_or(0, |x| x.id);
        let preset_type = p.map_or_else(
            || "NONE".to_string(),
            |x| format!("{:?}", x.type_.enum_value_or_default()),
        );
        let vol_style = p.and_then(|x| x.volume_style_override.as_ref().map(|s| s.id));
        let eq_style = p.and_then(|x| x.eq_style_override.as_ref().map(|s| s.id));
        let filter_fx_style = p.and_then(|x| x.filter_fx_style_override.as_ref().map(|s| s.id));
        let fx_style = p.and_then(|x| x.fx_style_override.as_ref().map(|s| s.id));
        let jogwheel_style = p.and_then(|x| x.jogwheel_style_override.as_ref().map(|s| s.id));
        let looping_style = p.and_then(|x| x.looping_style_override.as_ref().map(|s| s.id));
        let curve_overrides = p.map(preset_has_curve_overrides).unwrap_or_default();
        let block_types: Vec<String> = p
            .and_then(|x| x.looping_out_blocks_override.as_ref())
            .map(|seq| {
                seq.blocks
                    .iter()
                    .map(|b| {
                        format!(
                            "{:?}({:.2}b@{:.3}..{:.3})",
                            b.type_.enum_value_or_default(),
                            b.beats,
                            b.start,
                            b.end
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();

        let duration_bars = ov.and_then(|x| x.duration_bars);
        let is_beatmatched = ov.is_some_and(|x| x.is_beatmatched);
        let sig = format!(
            "preset={preset_id}({preset_type}) vol={vol_style:?} eq={eq_style:?} flt={filter_fx_style:?} fx={fx_style:?} jog={jogwheel_style:?} loop={looping_style:?} bars={duration_bars:?} bm={is_beatmatched} ovr={} blk={}",
            curve_overrides.len(),
            block_types.len()
        );

        Self {
            sig,
            preset_id,
            preset_type,
            vol_style,
            eq_style,
            filter_fx_style,
            fx_style,
            jogwheel_style,
            looping_style,
            duration_bars,
            duration_ms: ov.map_or(0, |x| x.duration_ms),
            start_a_ms: ov.map_or(0, |x| x.start_a_ms),
            start_b_ms: ov.map_or(0, |x| x.start_b_ms),
            bpm_a: ov.map_or(0.0, |x| x.bpm_a),
            bpm_b: ov.map_or(0.0, |x| x.bpm_b),
            speed_a: ov.and_then(|x| x.speed_a),
            speed_b: ov.and_then(|x| x.speed_b),
            is_beatmatched,
            beatmatch_pref: format!("{:?}", t.beatmatch_preference.enum_value_or_default()),
            is_overlap_override: t.is_overlap_override,
            is_preset_id_override: t.is_preset_id_override,
            curve_overrides,
            block_types,
            unknown_fields: transition_unknown_fields(t),
        }
    }

    fn to_json(&self) -> String {
        format!(
            "{{\"sig\":{},\"preset_id\":{},\"preset_type\":{},\"vol_style\":{},\"eq_style\":{},\"filter_fx_style\":{},\"fx_style\":{},\"jogwheel_style\":{},\"looping_style\":{},\"duration_bars\":{},\"duration_ms\":{},\"start_a_ms\":{},\"start_b_ms\":{},\"bpm_a\":{},\"bpm_b\":{},\"speed_a\":{},\"speed_b\":{},\"is_beatmatched\":{},\"beatmatch_pref\":{},\"is_overlap_override\":{},\"is_preset_id_override\":{},\"curve_overrides\":{},\"block_types\":{},\"unknown_fields\":{}}}",
            json_escape(&self.sig),
            self.preset_id,
            json_escape(&self.preset_type),
            json_opt_i32(self.vol_style),
            json_opt_i32(self.eq_style),
            json_opt_i32(self.filter_fx_style),
            json_opt_i32(self.fx_style),
            json_opt_i32(self.jogwheel_style),
            json_opt_i32(self.looping_style),
            json_opt_i32(self.duration_bars),
            self.duration_ms,
            self.start_a_ms,
            self.start_b_ms,
            json_opt_f64(Some(f64::from(self.bpm_a))),
            json_opt_f64(Some(f64::from(self.bpm_b))),
            json_opt_f64(self.speed_a.map(f64::from)),
            json_opt_f64(self.speed_b.map(f64::from)),
            self.is_beatmatched,
            json_escape(&self.beatmatch_pref),
            self.is_overlap_override,
            self.is_preset_id_override,
            json_str_list(&self.curve_overrides),
            json_str_list(&self.block_types),
            json_str_list(&self.unknown_fields),
        )
    }
}

#[derive(Clone)]
struct StoredRecipe {
    raw_b64: String,
    source_key: String,
    transition: Transition,
}

#[derive(Default)]
struct CachedPlaylistRecipes {
    revision: String,
    by_uri_pair: HashMap<(String, String), StoredRecipe>,
    by_row_pair: HashMap<(String, String), StoredRecipe>,
    all_recipes: Vec<(String, String, StoredRecipe)>,
}

impl CachedPlaylistRecipes {
    fn push_recipe(
        &mut self,
        fallback_a: &str,
        fallback_b: &str,
        key: &str,
        val: &str,
        tr: Transition,
    ) {
        let stored = StoredRecipe {
            raw_b64: val.to_string(),
            source_key: key.to_string(),
            transition: tr,
        };
        if let Some(ov) = stored.transition.overlap.as_ref() {
            let a_uri = if !ov.track_a_uri.is_empty() {
                ov.track_a_uri.clone()
            } else {
                fallback_a.to_string()
            };
            let b_uri = if !ov.track_b_uri.is_empty() {
                ov.track_b_uri.clone()
            } else {
                fallback_b.to_string()
            };
            if !a_uri.is_empty() && !b_uri.is_empty() {
                self.by_uri_pair
                    .insert((a_uri.clone(), b_uri.clone()), stored.clone());
            }
            if !ov.track_a_row_id.is_empty() && !ov.track_b_row_id.is_empty() {
                self.by_row_pair.insert(
                    (ov.track_a_row_id.clone(), ov.track_b_row_id.clone()),
                    stored.clone(),
                );
            }
            self.all_recipes.push((a_uri, b_uri, stored));
        } else {
            self.all_recipes
                .push((fallback_a.to_string(), fallback_b.to_string(), stored));
        }
    }

    fn merge_selected_list(&mut self, pl: &SelectedListContent) {
        self.revision = HEXLOWER.encode(pl.revision());

        if let Some(attrs) = pl.attributes.as_ref() {
            for fa in &attrs.format_attributes {
                let k = fa.key();
                let v = fa.value();
                if k.contains("transition") || k.contains("recipe") {
                    if let Some(bytes) = try_decode_base64(v) {
                        if let Ok(tr) = Transition::parse_from_bytes(&bytes) {
                            self.push_recipe("", "", k, v, tr);
                        }
                    }
                }
            }
        }

        if let Some(contents) = pl.contents.as_ref() {
            let items = &contents.items;
            for (idx, item) in items.iter().enumerate() {
                let Some(attrs) = item.attributes.as_ref() else {
                    continue;
                };
                let next_uri = items.get(idx + 1).map_or("", |n| n.uri());
                for fa in &attrs.format_attributes {
                    let k = fa.key();
                    let v = fa.value();
                    if k.contains("transition") || k.contains("recipe") {
                        if let Some(bytes) = try_decode_base64(v) {
                            if let Ok(tr) = Transition::parse_from_bytes(&bytes) {
                                self.push_recipe(item.uri(), next_uri, k, v, tr);
                            }
                        }
                    }
                }
            }
        }
    }

    fn merge_context_page(&mut self, page: &ContextPage) {
        let tracks = &page.tracks;
        for (idx, tr) in tracks.iter().enumerate() {
            let cur_uri = tr.uri.as_deref().unwrap_or_default();
            let next_uri = tracks
                .get(idx + 1)
                .and_then(|n| n.uri.as_deref())
                .unwrap_or_default();
            for &key in RECIPE_METADATA_KEYS {
                if let Some(val) = tr.metadata.get(key) {
                    if let Some(bytes) = try_decode_base64(val) {
                        if let Ok(parsed) = Transition::parse_from_bytes(&bytes) {
                            self.push_recipe(cur_uri, next_uri, key, val, parsed);
                        }
                    }
                }
            }
        }
    }

    fn merge_context(&mut self, ctx: &Context) {
        for page in &ctx.pages {
            self.merge_context_page(page);
        }
    }

    fn lookup(
        &self,
        track_a_uri: &str,
        track_b_uri: &str,
        row_a: &str,
        row_b: &str,
    ) -> Option<&StoredRecipe> {
        if !row_a.is_empty() && !row_b.is_empty() {
            if let Some(r) = self
                .by_row_pair
                .get(&(row_a.to_string(), row_b.to_string()))
            {
                return Some(r);
            }
        }
        if !track_a_uri.is_empty() && !track_b_uri.is_empty() {
            return self
                .by_uri_pair
                .get(&(track_a_uri.to_string(), track_b_uri.to_string()));
        }
        None
    }
}

#[cfg(feature = "mix-transitions")]
fn compare_preset_to_wire(
    transition: &Transition,
    fade_a: &BTreeMap<String, String>,
    fade_b: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    use librespot::{
        connect::mix::{
            presets::curves_from_proto_preset_with_context,
            resolver::{parse_fade_json_curves, parse_fade_json_curves_bounded},
        },
        playback::mix::{AutomationCurves, curve::eval_curves},
    };

    let mut diffs = BTreeMap::new();
    let Some(preset) = transition.preset.as_ref() else {
        return diffs;
    };
    let is_bm = transition
        .overlap
        .as_ref()
        .is_some_and(|o| o.is_beatmatched);
    let duration_bars = transition
        .overlap
        .as_ref()
        .and_then(|o| o.duration_bars)
        .filter(|&b| b > 0)
        .map(|b| b as u32);
    let bpm_a = transition.overlap.as_ref().and_then(|ov| {
        if ov.bpm_a > 20.0 {
            let mut s = 1.0_f64;
            if let Some(sp) = ov.speed_a {
                let sp = f64::from(sp);
                if sp.is_finite() && (0.5..=2.0).contains(&sp) {
                    s *= sp;
                }
            }
            if ov.item_speed_a.is_finite() && (0.5..=2.0).contains(&ov.item_speed_a) {
                s *= ov.item_speed_a;
            }
            Some(f64::from(ov.bpm_a) * s)
        } else {
            None
        }
    });
    let (local_out, local_in, _) =
        curves_from_proto_preset_with_context(preset, is_bm, duration_bars, bpm_a, None);

    let compare_lane_bounded = |name: &str,
                                local: Option<&AutomationCurves>,
                                wire_raw: Option<&String>,
                                max_bound: f64,
                                out: &mut BTreeMap<String, String>| {
        let wire = wire_raw.and_then(|s| {
            if max_bound > 1.0 {
                parse_fade_json_curves_bounded(s, 0.0, max_bound)
            } else {
                parse_fade_json_curves(s)
            }
        });
        match (local, wire.as_ref()) {
            (Some(l), Some(w)) => {
                let mut max_diff = 0.0_f64;
                // Sample densely across [0, 1] including micro-fade & 1/16-bar swap boundaries.
                for i in 0..=4096 {
                    let u = i as f64 / 4096.0;
                    if let (Some(lv), Some(wv)) = (eval_curves(l, u), eval_curves(w, u)) {
                        let d = if max_bound > 1.0 {
                            (lv - wv).abs() / wv.abs().max(1.0)
                        } else {
                            (lv - wv).abs()
                        };
                        max_diff = max_diff.max(d);
                    }
                }
                out.insert(name.to_string(), format!("{max_diff:.6}"));
            }
            (None, Some(_)) => {
                out.insert(name.to_string(), "wire_only".to_string());
            }
            (Some(_), None) => {
                out.insert(name.to_string(), "local_only".to_string());
            }
            (None, None) => {}
        }
    };
    let compare_lane = |name: &str,
                        local: Option<&AutomationCurves>,
                        wire_raw: Option<&String>,
                        out: &mut BTreeMap<String, String>| {
        compare_lane_bounded(name, local, wire_raw, 1.0, out);
    };

    compare_lane(
        "vol_out",
        local_out.volume.as_ref(),
        fade_a.get("audio.fade_out_curves"),
        &mut diffs,
    );
    compare_lane(
        "vol_in",
        local_in.volume.as_ref(),
        fade_b.get("audio.fade_in_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_low_out",
        local_out.eq_low.as_ref(),
        fade_a.get("audio.fade_out_eq_low_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_low_in",
        local_in.eq_low.as_ref(),
        fade_b.get("audio.fade_in_eq_low_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_mid_out",
        local_out.eq_mid.as_ref(),
        fade_a.get("audio.fade_out_eq_mid_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_mid_in",
        local_in.eq_mid.as_ref(),
        fade_b.get("audio.fade_in_eq_mid_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_high_out",
        local_out.eq_high.as_ref(),
        fade_a.get("audio.fade_out_eq_high_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "eq_high_in",
        local_in.eq_high.as_ref(),
        fade_b.get("audio.fade_in_eq_high_gain_curves"),
        &mut diffs,
    );
    compare_lane(
        "flt_cut_out",
        local_out.filter_cutoff.as_ref(),
        fade_a.get("audio.fade_out_filter_cutoff_curves"),
        &mut diffs,
    );
    compare_lane(
        "flt_cut_in",
        local_in.filter_cutoff.as_ref(),
        fade_b.get("audio.fade_in_filter_cutoff_curves"),
        &mut diffs,
    );
    compare_lane(
        "flt_res_out",
        local_out.filter_resonance.as_ref(),
        fade_a.get("audio.fade_out_filter_resonance_curves"),
        &mut diffs,
    );
    compare_lane(
        "flt_res_in",
        local_in.filter_resonance.as_ref(),
        fade_b.get("audio.fade_in_filter_resonance_curves"),
        &mut diffs,
    );
    compare_lane_bounded(
        "echo_delay_out",
        local_out
            .echo
            .as_ref()
            .and_then(|e| e.delay_time_ms.as_ref()),
        fade_a.get("audio.fade_out_echo_delay_time_curves"),
        30_000.0,
        &mut diffs,
    );
    compare_lane(
        "echo_dw_out",
        local_out.echo.as_ref().and_then(|e| e.dry_wet.as_ref()),
        fade_a.get("audio.fade_out_echo_dry_wet_curves"),
        &mut diffs,
    );
    compare_lane(
        "echo_fb_out",
        local_out.echo.as_ref().and_then(|e| e.feedback.as_ref()),
        fade_a.get("audio.fade_out_echo_feedback_curves"),
        &mut diffs,
    );
    compare_lane(
        "echo_send_out",
        local_out.echo.as_ref().and_then(|e| e.send_level.as_ref()),
        fade_a.get("audio.fade_out_echo_send_level_curves"),
        &mut diffs,
    );
    compare_lane(
        "rev_bright_out",
        local_out
            .reverb
            .as_ref()
            .and_then(|r| r.brightness.as_ref()),
        fade_a.get("audio.fade_out_reverb_brightness_curves"),
        &mut diffs,
    );
    compare_lane(
        "rev_damp_out",
        local_out.reverb.as_ref().and_then(|r| r.damping.as_ref()),
        fade_a.get("audio.fade_out_reverb_damping_curves"),
        &mut diffs,
    );
    compare_lane_bounded(
        "rev_decay_out",
        local_out
            .reverb
            .as_ref()
            .and_then(|r| r.decay_time_ms.as_ref()),
        fade_a.get("audio.fade_out_reverb_decay_time_curves"),
        30_000.0,
        &mut diffs,
    );
    compare_lane(
        "rev_dw_out",
        local_out.reverb.as_ref().and_then(|r| r.dry_wet.as_ref()),
        fade_a.get("audio.fade_out_reverb_dry_wet_curves"),
        &mut diffs,
    );
    compare_lane(
        "rev_room_out",
        local_out.reverb.as_ref().and_then(|r| r.room_size.as_ref()),
        fade_a.get("audio.fade_out_reverb_room_size_curves"),
        &mut diffs,
    );
    compare_lane(
        "rev_send_out",
        local_out
            .reverb
            .as_ref()
            .and_then(|r| r.send_level.as_ref()),
        fade_a.get("audio.fade_out_reverb_send_level_curves"),
        &mut diffs,
    );
    compare_lane_bounded(
        "roll_time_out",
        local_out.roll_time_ms.as_ref(),
        fade_a.get("audio.fade_out_roll_time_curves"),
        30_000.0,
        &mut diffs,
    );
    diffs
}

#[cfg(not(feature = "mix-transitions"))]
fn compare_preset_to_wire(
    _transition: &Transition,
    _fade_a: &BTreeMap<String, String>,
    _fade_b: &BTreeMap<String, String>,
) -> BTreeMap<String, String> {
    BTreeMap::new()
}

fn run_verify_catalog(path: &Path) {
    let file = fs::File::open(path).unwrap_or_else(|e| {
        eprintln!("Failed to open {}: {e}", path.display());
        exit(1);
    });
    let mut total = 0usize;
    let mut exact = 0usize;
    let mut fallback = 0usize;
    let mut exact_zero = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    let mut worst_by_lane: BTreeMap<String, f64> = BTreeMap::new();

    for line in BufReader::new(file).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        total += 1;
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if !v
            .get("has_wire_curves")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let Some(b64) = v.get("recipe_b64").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Ok(bytes) = BASE64.decode(b64.as_bytes()) else {
            continue;
        };
        let Ok(transition) = Transition::parse_from_bytes(&bytes) else {
            continue;
        };
        let Some(ov) = transition.overlap.as_ref() else {
            continue;
        };
        let to_map = |field: &str| -> BTreeMap<String, String> {
            v.get(field)
                .and_then(serde_json::Value::as_object)
                .map(|obj| {
                    obj.iter()
                        .filter_map(|(k, val)| val.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect()
                })
                .unwrap_or_default()
        };
        let fade_a = to_map("fade_a");
        let fade_b = to_map("fade_b");
        let w_sa = fade_a
            .get("audio.fade_out_start_time")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(-1);
        let w_dur = fade_a
            .get("audio.fade_out_duration")
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(-1);
        if (w_sa - i64::from(ov.start_a_ms)).abs() > 50
            || (w_dur - i64::from(ov.duration_ms)).abs() > 50
        {
            fallback += 1;
            continue;
        }
        exact += 1;
        let diffs = compare_preset_to_wire(&transition, &fade_a, &fade_b);
        let mut bad = Vec::new();
        for (lane, val) in &diffs {
            match val.parse::<f64>() {
                Ok(d) => {
                    let entry = worst_by_lane.entry(lane.clone()).or_insert(0.0);
                    *entry = entry.max(d);
                    if d > 1e-4 {
                        bad.push(format!("{lane}={val}"));
                    }
                }
                Err(_) => {
                    bad.push(format!("{lane}={val}"));
                }
            }
        }
        if bad.is_empty() {
            exact_zero += 1;
        } else {
            let ta = v
                .get("track_a")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let tb = v
                .get("track_b")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let sig = v
                .get("recipe")
                .and_then(|r| r.get("sig"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            mismatches.push(format!("{ta} -> {tb} | {sig} | {}", bad.join(", ")));
        }
    }

    println!("Catalog verification: {}", path.display());
    println!(
        "  total_rows={total} exact_timing_pairs={exact} client_fallbacks={fallback} zero_diff={exact_zero}/{exact}"
    );
    println!("  worst_max_diff_by_lane:");
    for (lane, d) in &worst_by_lane {
        println!("    {lane:14}: {d:.6}");
    }
    if !mismatches.is_empty() {
        println!("  mismatches ({}):", mismatches.len());
        for m in &mismatches {
            println!("    {m}");
        }
    }
}

#[cfg(not(feature = "mix-transitions"))]
async fn run_eval_automix(
    _catalog_path: &Path,
    _meta_cache: Option<&Path>,
    _eval_out: Option<&Path>,
    _cache_dir: Option<&Path>,
    _token: Option<&str>,
) {
    eprintln!("--eval-automix requires `--features mix-transitions`");
    exit(1);
}

#[cfg(feature = "mix-transitions")]
async fn run_eval_automix(
    catalog_path: &Path,
    meta_cache_path: Option<&Path>,
    eval_out_path: Option<&Path>,
    cache_dir: Option<&Path>,
    token: Option<&str>,
) {
    use librespot::{
        connect::mix::{
            MixConfig,
            resolver::{
                TrackMixMetadata, apply_extension_to_track_meta, camelot_compatibility_tier,
                synthesize_auto_transition, vocal_clash_score,
            },
        },
        playback::{SAMPLE_RATE, mix::beat_clock::fold_bpm_octave},
        protocol::metadata::Track as ProtoTrack,
    };

    const AUTO_EXT_KINDS: &[ExtensionKind] = &[
        ExtensionKind::TRACK_V4,
        ExtensionKind::AUDIO_ATTRIBUTES_V2,
        ExtensionKind::BEATS,
        ExtensionKind::CUEPOINTS,
        ExtensionKind::VOCAL_ACTIVITY,
        ExtensionKind::MIXABILITY,
        ExtensionKind::AUTOMIX_MODE,
    ];

    // 1. Collect all unique Auto-Mix pairs (wire-only + client-fallback) from observations.jsonl.
    struct AutoPairRow {
        kind: &'static str,
        context_uri: String,
        track_a: String,
        track_b: String,
        fade_a: BTreeMap<String, String>,
        fade_b: BTreeMap<String, String>,
    }

    let file = fs::File::open(catalog_path).unwrap_or_else(|e| {
        eprintln!("Failed to open {}: {e}", catalog_path.display());
        exit(1);
    });
    let mut pairs_map: BTreeMap<(String, String), AutoPairRow> = BTreeMap::new();
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if !v
            .get("has_wire_curves")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let to_map = |field: &str| -> BTreeMap<String, String> {
            v.get(field)
                .and_then(serde_json::Value::as_object)
                .map(|obj| {
                    obj.iter()
                        .filter_map(|(k, val)| val.as_str().map(|s| (k.clone(), s.to_string())))
                        .collect()
                })
                .unwrap_or_default()
        };
        let fade_a = to_map("fade_a");
        let fade_b = to_map("fade_b");
        let kind = if let Some(b64) = v
            .get("recipe_b64")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let Some(ov) = BASE64
                .decode(b64.as_bytes())
                .ok()
                .and_then(|b| Transition::parse_from_bytes(&b).ok())
                .and_then(|t| t.overlap.into_option())
            else {
                continue;
            };
            let w_sa = fade_a
                .get("audio.fade_out_start_time")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(-1);
            let w_dur = fade_a
                .get("audio.fade_out_duration")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(-1);
            if (w_sa - i64::from(ov.start_a_ms)).abs() <= 50
                && (w_dur - i64::from(ov.duration_ms)).abs() <= 50
            {
                continue; // Exact user-defined recipe, not auto-mix
            }
            "client_fallback"
        } else {
            "wire_only"
        };

        let ta = v
            .get("track_a")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        let tb = v
            .get("track_b")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        if ta.is_empty() || tb.is_empty() {
            continue;
        }
        let ctx = v
            .get("context_uri")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        pairs_map
            .entry((ta.clone(), tb.clone()))
            .or_insert(AutoPairRow {
                kind,
                context_uri: ctx,
                track_a: ta,
                track_b: tb,
                fade_a,
                fade_b,
            });
    }

    let mut unique_tracks: BTreeSet<String> = BTreeSet::new();
    for p in pairs_map.values() {
        unique_tracks.insert(p.track_a.clone());
        unique_tracks.insert(p.track_b.clone());
    }
    println!(
        "Loaded {} unique Auto-Mix pairs across {} unique tracks",
        pairs_map.len(),
        unique_tracks.len()
    );

    // 2. Load or fetch+persist raw extension bytes per track in `--meta-cache`.
    // Format: { "<track_uri>": { "<ExtensionKindDebug>": "<base64>" } }
    let mut raw_cache: BTreeMap<String, BTreeMap<String, String>> = meta_cache_path
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let missing: Vec<String> = unique_tracks
        .iter()
        .filter(|u| !raw_cache.contains_key(*u))
        .cloned()
        .collect();

    if !missing.is_empty() {
        println!(
            "Fetching extended metadata for {} uncached tracks (batching 30 per RPC)...",
            missing.len()
        );
        let session_config = SessionConfig::default();
        let cache =
            cache_dir.map(|dir| Cache::new(Some(dir), None, None, None).expect("init cache"));
        let credentials = if let Some(tok) = token {
            Credentials::with_access_token(tok)
        } else if let Some(creds) = cache.as_ref().and_then(Cache::credentials) {
            creds
        } else {
            eprintln!("Need --cache or --token to fetch missing track metadata");
            exit(1);
        };
        let session = Session::new(session_config, cache);
        session
            .connect(credentials, false)
            .await
            .expect("connect Spotify session");

        for chunk in missing.chunks(30) {
            for u in chunk {
                raw_cache.entry(u.clone()).or_default();
            }
            let reqs: Vec<(&str, &[ExtensionKind])> =
                chunk.iter().map(|u| (u.as_str(), AUTO_EXT_KINDS)).collect();
            match session.spclient().get_extended_metadata_entries(reqs).await {
                Ok(entries) => {
                    for e in entries {
                        if matches!(e.provider_error_status, None | Some(0) | Some(200..=299))
                            && matches!(e.status_code, None | Some(0) | Some(200))
                        {
                            if let Some(data) = e.data.as_deref() {
                                if !data.is_empty() {
                                    raw_cache
                                        .entry(e.entity_uri)
                                        .or_default()
                                        .insert(format!("{:?}", e.kind), BASE64.encode(data));
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Batch fetch failed: {e}");
                    exit(1);
                }
            }
        }
        session.shutdown();

        if let Some(p) = meta_cache_path {
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let json = serde_json::to_string_pretty(&raw_cache).expect("serialize meta cache");
            fs::write(p, json).expect("write meta cache");
            println!("Persisted metadata cache to {}", p.display());
        }
    } else {
        println!(
            "All {} tracks found in local metadata cache (100% offline).",
            unique_tracks.len()
        );
    }

    // 3. Reconstruct TrackMixMetadata + track name for every track.
    let mut parsed_meta: BTreeMap<String, (TrackMixMetadata, String)> = BTreeMap::new();
    for (uri, exts) in &raw_cache {
        let mut meta = TrackMixMetadata::default();
        let mut name = String::new();
        for &kind in AUTO_EXT_KINDS {
            let key = format!("{kind:?}");
            if let Some(b64) = exts.get(&key) {
                if let Ok(bytes) = BASE64.decode(b64.as_bytes()) {
                    if kind == ExtensionKind::TRACK_V4 {
                        if let Ok(tr) = ProtoTrack::parse_from_bytes(&bytes) {
                            if tr.duration() > 0 {
                                meta.duration_ms = tr.duration() as u32;
                            }
                            name = tr.name().to_string();
                        }
                    } else {
                        apply_extension_to_track_meta(&mut meta, kind, &bytes);
                    }
                }
            }
        }
        parsed_meta.insert(uri.clone(), (meta, name));
    }

    // 4. Evaluate our Auto-Mix synthesizer on every pair and write structured comparison JSON.
    let cfg = MixConfig::default();
    let mut rows_out: Vec<serde_json::Value> = Vec::with_capacity(pairs_map.len());
    let frames_to_ms = |f: u64| -> f64 { (f as f64 * 1000.0) / f64::from(SAMPLE_RATE) };

    for p in pairs_map.values() {
        let (meta_a, name_a) = parsed_meta.get(&p.track_a).cloned().unwrap_or_default();
        let (meta_b, name_b) = parsed_meta.get(&p.track_b).cloned().unwrap_or_default();

        let sp_sa = p
            .fade_a
            .get("audio.fade_out_start_time")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let sp_da = p
            .fade_a
            .get("audio.fade_out_duration")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let sp_sb = p
            .fade_b
            .get("audio.fade_in_start_time")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let sp_db = p
            .fade_b
            .get("audio.fade_in_duration")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        let sp_ovl = p
            .fade_b
            .get("audio.fade_overlap")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(sp_da);

        let sp_clash = vocal_clash_score(
            meta_a.vocal_activity.as_ref(),
            meta_b.vocal_activity.as_ref(),
            sp_sa / 1000.0,
            sp_sb / 1000.0,
            sp_da / 1000.0,
        );

        let our_spec = synthesize_auto_transition(&meta_a, &meta_b, &cfg);
        let our_json = our_spec.as_ref().map(|s| {
            let sa = frames_to_ms(s.start_a_frame);
            let sb = frames_to_ms(s.start_b_frame);
            let dur = frames_to_ms(s.duration_frames);
            let clash = vocal_clash_score(
                meta_a.vocal_activity.as_ref(),
                meta_b.vocal_activity.as_ref(),
                sa / 1000.0,
                sb / 1000.0,
                dur / 1000.0,
            );
            let preset_label = if s.tempo.is_none() {
                "SimpleFade"
            } else if let Some(fc) = s.in_curves.filter_cutoff.as_ref() {
                let start_fc = librespot::playback::mix::curve::eval_curves(fc, 0.0).unwrap_or(0.5);
                if start_fc < 0.5 {
                    "BassSwapLpFilterIn"
                } else {
                    "BassSwapHpFilterIn"
                }
            } else if s.out_curves.eq_mid.is_some() || s.in_curves.eq_mid.is_some() {
                "EqSwap"
            } else {
                "BassSwap"
            };
            serde_json::json!({
                "start_a_ms": sa.round(),
                "end_a_ms": (sa + dur).round(),
                "start_b_ms": sb.round(),
                "dur_ms": dur.round(),
                "beatmatched": s.tempo.as_ref().is_some_and(|t| t.beatmatched),
                "duration_beats": s.duration_beats,
                "bars": s.duration_beats.map(|b| (b / 4.0).round() as u32),
                "preset": preset_label,
                "vocal_clash": clash,
            })
        });

        let key_tier = camelot_compatibility_tier(
            meta_a.camelot_key.as_deref(),
            meta_b.camelot_key.as_deref(),
        );
        let folded_bpm_ratio = match (meta_a.bpm, meta_b.bpm) {
            (Some(ba), Some(bb)) if ba > 20.0 && bb > 20.0 => {
                let fb = fold_bpm_octave(ba, bb);
                Some((fb / ba).max(ba / fb))
            }
            _ => None,
        };

        let best_out_a = meta_a
            .cuepoints
            .as_ref()
            .and_then(|c| c.best_fade_out_cuepoint.as_ref())
            .map(|c| c.position_ms);
        let best_in_b = meta_b
            .cuepoints
            .as_ref()
            .and_then(|c| c.best_fade_in_cuepoint.as_ref())
            .map(|c| c.position_ms);
        let all_out_a: Vec<i64> = meta_a
            .cuepoints
            .as_ref()
            .map(|c| c.fade_out_cuepoints.iter().map(|q| q.position_ms).collect())
            .unwrap_or_default();
        let all_in_b: Vec<i64> = meta_b
            .cuepoints
            .as_ref()
            .map(|c| c.fade_in_cuepoints.iter().map(|q| q.position_ms).collect())
            .unwrap_or_default();

        rows_out.push(serde_json::json!({
            "kind": p.kind,
            "context_uri": p.context_uri,
            "track_a": p.track_a,
            "track_b": p.track_b,
            "name_a": name_a,
            "name_b": name_b,
            "meta": {
                "dur_a_ms": meta_a.duration_ms,
                "dur_b_ms": meta_b.duration_ms,
                "bpm_a": meta_a.bpm,
                "bpm_b": meta_b.bpm,
                "folded_bpm_ratio": folded_bpm_ratio,
                "key_a": meta_a.camelot_key,
                "key_b": meta_b.camelot_key,
                "key_tier": key_tier,
                "mixable_a": meta_a.mixable,
                "mixable_b": meta_b.mixable,
                "bm_score_a": meta_a.beatmatchability,
                "bm_score_b": meta_b.beatmatchability,
                "best_out_a_ms": best_out_a,
                "best_in_b_ms": best_in_b,
                "all_out_a_ms": all_out_a,
                "all_in_b_ms": all_in_b,
                "automix_style_a": meta_a.automix_style.map(|s| format!("{s:?}")),
                "automix_style_b": meta_b.automix_style.map(|s| format!("{s:?}")),
            },
            "spotify": {
                "start_a_ms": sp_sa,
                "dur_a_ms": sp_da,
                "end_a_ms": sp_sa + sp_da,
                "start_b_ms": sp_sb,
                "dur_b_ms": sp_db,
                "overlap_ms": sp_ovl,
                "vocal_clash": sp_clash,
                "fade_a": p.fade_a,
                "fade_b": p.fade_b,
            },
            "ours": our_json,
        }));
    }

    if let Some(out_p) = eval_out_path {
        if let Some(parent) = out_p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(
            out_p,
            serde_json::to_string_pretty(&rows_out).expect("serialize eval report"),
        )
        .expect("write eval report");
        println!(
            "Wrote {} evaluated Auto-Mix pair records to {}",
            rows_out.len(),
            out_p.display()
        );
    }
}

struct ObservationRecord<'a> {
    source: &'a str,
    device_desc: &'a str,
    context_uri: &'a str,
    modes: &'a BTreeMap<String, String>,
    track_a_uri: &'a str,
    track_b_uri: &'a str,
    recipe: Option<&'a StoredRecipe>,
    fade_a: &'a BTreeMap<String, String>,
    fade_b: &'a BTreeMap<String, String>,
}

struct CatalogState {
    catalog_path: Option<PathBuf>,
    seen_dedup: HashSet<String>,
    playlists: HashMap<String, CachedPlaylistRecipes>,
    playlists_seen: BTreeSet<String>,
    /// `sig -> (recipe_only_count, paired_with_wire_curves_count)`
    sig_counts: BTreeMap<String, (usize, usize)>,
    seen_preset_ids: BTreeSet<i32>,
    seen_vol_styles: BTreeSet<i32>,
    seen_eq_styles: BTreeSet<i32>,
    seen_filter_styles: BTreeSet<i32>,
    seen_fx_styles: BTreeSet<i32>,
    seen_jog_styles: BTreeSet<i32>,
    seen_loop_styles: BTreeSet<i32>,
    seen_bars: BTreeSet<i32>,
    seen_block_types: BTreeSet<String>,
    seen_fade_keys: BTreeSet<String>,
    new_fade_keys: BTreeSet<String>,
    paired_observations: usize,
    wire_only_observations: usize,
    recipe_only_observations: usize,
    last_cluster_line: String,
}

impl CatalogState {
    fn new(catalog_dir: Option<&Path>) -> Self {
        let catalog_path = catalog_dir.map(|d| {
            fs::create_dir_all(d).expect("create catalog dir");
            d.join("observations.jsonl")
        });
        let mut state = Self {
            catalog_path,
            seen_dedup: HashSet::new(),
            playlists: HashMap::new(),
            playlists_seen: BTreeSet::new(),
            sig_counts: BTreeMap::new(),
            seen_preset_ids: BTreeSet::new(),
            seen_vol_styles: BTreeSet::new(),
            seen_eq_styles: BTreeSet::new(),
            seen_filter_styles: BTreeSet::new(),
            seen_fx_styles: BTreeSet::new(),
            seen_jog_styles: BTreeSet::new(),
            seen_loop_styles: BTreeSet::new(),
            seen_bars: BTreeSet::new(),
            seen_block_types: BTreeSet::new(),
            seen_fade_keys: BTreeSet::new(),
            new_fade_keys: BTreeSet::new(),
            paired_observations: 0,
            wire_only_observations: 0,
            recipe_only_observations: 0,
            last_cluster_line: String::new(),
        };
        state.load_existing();
        state
    }

    fn load_existing(&mut self) {
        let Some(ref path) = self.catalog_path else {
            return;
        };
        let Ok(file) = fs::File::open(path) else {
            return;
        };
        let mut loaded = 0usize;
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if let Some(dedup) = extract_json_string_field(&line, "\"dedup\":\"") {
                self.seen_dedup.insert(dedup);
                loaded += 1;
            }
            if let Some(ctx) = extract_json_string_field(&line, "\"context_uri\":\"") {
                if !ctx.is_empty() {
                    self.playlists_seen.insert(ctx);
                }
            }
            if let Some(sig) = extract_json_string_field(&line, "\"sig\":\"") {
                let paired = line.contains("\"has_wire_curves\":true");
                let entry = self.sig_counts.entry(sig).or_insert((0, 0));
                if paired {
                    entry.1 += 1;
                    self.paired_observations += 1;
                } else {
                    entry.0 += 1;
                    self.recipe_only_observations += 1;
                }
            } else if line.contains("\"has_wire_curves\":true") {
                self.wire_only_observations += 1;
            }
        }
        if loaded > 0 {
            println!(
                "[catalog] Reloaded {loaded} prior observations from {} ({} distinct signatures)",
                path.display(),
                self.sig_counts.len()
            );
        }
    }

    fn record(&mut self, obs: ObservationRecord<'_>) {
        let has_wire = has_fade_curves(obs.fade_a) || has_fade_curves(obs.fade_b);
        if obs.recipe.is_none() && !has_wire && obs.fade_a.is_empty() && obs.fade_b.is_empty() {
            return;
        }

        let recipe_b64 = obs.recipe.map(|r| r.raw_b64.as_str()).unwrap_or("");
        let dedup = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            obs.source,
            obs.device_desc,
            obs.track_a_uri,
            obs.track_b_uri,
            recipe_b64,
            json_str_map(obs.fade_a),
            json_str_map(obs.fade_b)
        );
        if !self.seen_dedup.insert(dedup.clone()) {
            return;
        }

        if !obs.context_uri.is_empty() {
            self.playlists_seen.insert(obs.context_uri.to_string());
        }

        for map in [obs.fade_a, obs.fade_b] {
            for k in map.keys() {
                if k.starts_with("audio.fade_") {
                    self.seen_fade_keys.insert(k.clone());
                }
            }
        }
        let new_keys = find_new_fade_keys(obs.fade_a, obs.fade_b);
        let mut discovered_something_new = false;
        for k in &new_keys {
            if self.new_fade_keys.insert(k.clone()) {
                discovered_something_new = true;
            }
        }

        let recipe_summary = obs
            .recipe
            .map(|r| RecipeSummary::from_transition(&r.transition));
        let lane_diffs = match (obs.recipe, has_wire) {
            (Some(r), true) => compare_preset_to_wire(&r.transition, obs.fade_a, obs.fade_b),
            _ => BTreeMap::new(),
        };

        if let Some(ref rs) = recipe_summary {
            self.seen_preset_ids.insert(rs.preset_id);
            if let Some(v) = rs.vol_style {
                self.seen_vol_styles.insert(v);
            }
            if let Some(v) = rs.eq_style {
                self.seen_eq_styles.insert(v);
            }
            if let Some(v) = rs.filter_fx_style {
                self.seen_filter_styles.insert(v);
            }
            if let Some(v) = rs.fx_style {
                self.seen_fx_styles.insert(v);
            }
            if let Some(v) = rs.jogwheel_style {
                self.seen_jog_styles.insert(v);
            }
            if let Some(v) = rs.looping_style {
                self.seen_loop_styles.insert(v);
            }
            if let Some(b) = rs.duration_bars {
                self.seen_bars.insert(b);
            }
            for b in &rs.block_types {
                self.seen_block_types.insert(b.clone());
            }

            let entry = self.sig_counts.entry(rs.sig.clone()).or_insert((0, 0));
            if has_wire {
                if entry.1 == 0 {
                    discovered_something_new = true;
                }
                entry.1 += 1;
                self.paired_observations += 1;
            } else {
                if entry.0 == 0 && entry.1 == 0 {
                    discovered_something_new = true;
                }
                entry.0 += 1;
                self.recipe_only_observations += 1;
            }
        } else if has_wire {
            self.wire_only_observations += 1;
        }

        // Persist JSONL line.
        if let Some(ref path) = self.catalog_path {
            let recipe_json = recipe_summary
                .as_ref()
                .map(RecipeSummary::to_json)
                .unwrap_or_else(|| "null".to_string());
            let recipe_key = obs.recipe.map(|r| r.source_key.as_str()).unwrap_or("");
            let line = format!(
                "{{\"ts\":{},\"source\":{},\"device\":{},\"context_uri\":{},\"modes\":{},\"track_a\":{},\"track_b\":{},\"has_wire_curves\":{},\"recipe_key\":{},\"recipe_b64\":{},\"recipe\":{},\"fade_a\":{},\"fade_b\":{},\"new_fade_keys\":{},\"lane_diffs\":{},\"dedup\":{}}}\n",
                now_unix_secs(),
                json_escape(obs.source),
                json_escape(obs.device_desc),
                json_escape(obs.context_uri),
                json_str_map(obs.modes),
                json_escape(obs.track_a_uri),
                json_escape(obs.track_b_uri),
                has_wire,
                json_escape(recipe_key),
                json_escape(recipe_b64),
                recipe_json,
                json_str_map(obs.fade_a),
                json_str_map(obs.fade_b),
                json_str_list(&new_keys),
                json_str_map(&lane_diffs),
                json_escape(&dedup),
            );
            match OpenOptions::new().create(true).append(true).open(path) {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(line.as_bytes()) {
                        eprintln!("[catalog] write error: {e}");
                    }
                }
                Err(e) => eprintln!("[catalog] open error: {e}"),
            }
        }

        // Print concise live log line.
        let short_a = obs
            .track_a_uri
            .rsplit(':')
            .next()
            .unwrap_or(obs.track_a_uri);
        let short_b = obs
            .track_b_uri
            .rsplit(':')
            .next()
            .unwrap_or(obs.track_b_uri);
        let kind_tag = match (&recipe_summary, has_wire) {
            (Some(_), true) => "PAIRED",
            (Some(_), false) => "RECIPE",
            (None, true) => "WIRE_ONLY",
            (None, false) => "META",
        };
        println!(
            "[{kind_tag}] ({}) {short_a} -> {short_b} | dev={} | ctx={}",
            obs.source, obs.device_desc, obs.context_uri
        );
        if let Some(ref rs) = recipe_summary {
            println!(
                "  recipe: {} (dur={}ms start_a={}ms start_b={}ms bpm={:.1}->{:.1})",
                rs.sig, rs.duration_ms, rs.start_a_ms, rs.start_b_ms, rs.bpm_a, rs.bpm_b
            );
            if !rs.curve_overrides.is_empty() {
                println!("  curve_overrides: {:?}", rs.curve_overrides);
            }
            if !rs.block_types.is_empty() {
                println!("  blocks: {:?}", rs.block_types);
            }
            if !rs.unknown_fields.is_empty() {
                println!("  UNKNOWN_PROTO_FIELDS: {:?}", rs.unknown_fields);
            }
        }
        if has_wire {
            let fade_keys: Vec<&str> = obs
                .fade_a
                .keys()
                .chain(obs.fade_b.keys())
                .filter(|k| k.starts_with("audio.fade_"))
                .map(String::as_str)
                .collect();
            println!("  wire_fade_keys ({}): {:?}", fade_keys.len(), fade_keys);
        }
        if !new_keys.is_empty() {
            println!("  *** NEW UNHANDLED audio.fade_* KEYS: {new_keys:?} ***");
        }
        if !lane_diffs.is_empty() {
            println!("  presets.rs diff vs wire: {lane_diffs:?}");
        }

        if discovered_something_new {
            self.print_scoreboard();
        }
    }

    fn print_scoreboard(&self) {
        println!("\n================ Mix Fidelity Coverage Scoreboard ================");
        println!(
            "Playlists: {} | Paired (recipe+wire): {} | Recipe-only: {} | Wire-only: {}",
            self.playlists_seen.len(),
            self.paired_observations,
            self.recipe_only_observations,
            self.wire_only_observations
        );
        println!(
            "IDs seen: presets={:?} vol={:?} eq={:?} flt={:?} fx={:?} jog={:?} loop={:?} bars={:?}",
            self.seen_preset_ids,
            self.seen_vol_styles,
            self.seen_eq_styles,
            self.seen_filter_styles,
            self.seen_fx_styles,
            self.seen_jog_styles,
            self.seen_loop_styles,
            self.seen_bars
        );
        if !self.seen_block_types.is_empty() {
            println!("StyleBlocks seen: {:?}", self.seen_block_types);
        }
        if !self.new_fade_keys.is_empty() {
            println!("NEW audio.fade_* keys seen: {:?}", self.new_fade_keys);
        }
        println!("Distinct signatures (recipe_only / paired_with_wire):");
        for (sig, (r_only, paired)) in &self.sig_counts {
            println!("  [{r_only:>3} / {paired:>3}] {sig}");
        }
        println!("==================================================================\n");
    }
}

fn extract_json_string_field(line: &str, marker: &str) -> Option<String> {
    let start = line.find(marker)? + marker.len();
    let rest = &line[start..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

fn find_recipe_in_meta(
    meta_a: &BTreeMap<String, String>,
    meta_b: &BTreeMap<String, String>,
) -> Option<StoredRecipe> {
    for map in [meta_a, meta_b] {
        for &key in RECIPE_METADATA_KEYS {
            if let Some(val) = map.get(key) {
                if let Some(bytes) = try_decode_base64(val) {
                    if let Ok(tr) = Transition::parse_from_bytes(&bytes) {
                        return Some(StoredRecipe {
                            raw_b64: val.clone(),
                            source_key: key.to_string(),
                            transition: tr,
                        });
                    }
                }
            }
        }
    }
    None
}

async fn ensure_playlist_loaded(
    session: &Session,
    catalog: &mut CatalogState,
    context_uri: &str,
    force_refresh: bool,
) {
    if !context_uri.starts_with("spotify:playlist:") {
        return;
    }
    if !force_refresh && catalog.playlists.contains_key(context_uri) {
        return;
    }
    let Ok((playlist_id, canonical)) = parse_playlist_arg(context_uri) else {
        return;
    };

    let mut cached = CachedPlaylistRecipes::default();
    let mut item_count = 0i32;

    match session.spclient().get_playlist(&playlist_id).await {
        Ok(raw) => match SelectedListContent::parse_from_bytes(&raw) {
            Ok(pl) => {
                item_count = pl.length();
                cached.merge_selected_list(&pl);
            }
            Err(e) => eprintln!("[playlist4] parse failed for {canonical}: {e}"),
        },
        Err(e) => eprintln!("[playlist4] fetch failed for {canonical}: {e}"),
    }

    let pl4_count = cached.all_recipes.len();

    // User-created & auto transition recipes are attached by Spotify in `/context-resolve/v1/`.
    match session.spclient().get_context(&canonical).await {
        Ok(ctx) => {
            cached.merge_context(&ctx);
            // Follow any unhydrated page URLs (for long playlists).
            let mut extra_urls: Vec<String> = ctx
                .pages
                .iter()
                .filter(|p| p.tracks.is_empty())
                .filter_map(|p| p.page_url.clone().filter(|u| !u.is_empty()))
                .collect();
            if let Some(last) = ctx.pages.last() {
                if let Some(next_url) = last.next_page_url.as_ref().filter(|u| !u.is_empty()) {
                    extra_urls.push(next_url.clone());
                }
            }
            for page_url in extra_urls.into_iter().take(10) {
                let path = page_url.strip_prefix("hm://").unwrap_or(&page_url);
                if let Ok(raw) = session.spclient().get_next_page(path).await {
                    if let Ok(page) = ContextPage::parse_from_bytes(&raw) {
                        cached.merge_context_page(&page);
                    }
                }
            }
        }
        Err(e) => eprintln!("[context-resolve] fetch failed for {canonical}: {e}"),
    }

    let total_count = cached.all_recipes.len();
    let ctx_count = total_count.saturating_sub(pl4_count);
    let rev = cached.revision.clone();
    println!(
        "[playlist] Loaded {canonical} (items={item_count}, rev={}, playlist4_recipes={pl4_count}, context_recipes={ctx_count})",
        &rev[..rev.len().min(12)]
    );

    let empty_modes = BTreeMap::new();
    let empty_fade = BTreeMap::new();
    for (a_uri, b_uri, stored) in &cached.all_recipes {
        catalog.record(ObservationRecord {
            source: "context_resolve",
            device_desc: "context_resolve",
            context_uri: &canonical,
            modes: &empty_modes,
            track_a_uri: a_uri,
            track_b_uri: b_uri,
            recipe: Some(stored),
            fade_a: &empty_fade,
            fade_b: &empty_fade,
        });
    }
    catalog.playlists.insert(canonical, cached);
}

fn active_device_description(cluster: &Cluster) -> String {
    if let Some(info) = cluster.device.get(&cluster.active_device_id) {
        format!(
            "{} ({:?} sw={})",
            info.name,
            info.device_type.enum_value_or_default(),
            info.device_software_version
        )
    } else if !cluster.active_device_id.is_empty() {
        cluster.active_device_id.clone()
    } else {
        "none".to_string()
    }
}

async fn process_cluster_snapshot(
    session: &Session,
    catalog: &mut CatalogState,
    cluster: &Cluster,
) {
    let device_desc = active_device_description(cluster);
    let Some(ps) = cluster.player_state.as_ref() else {
        println!(
            "[cluster] active={device_desc} player_state=None transfer_data={}B",
            cluster.transfer_data.len()
        );
        return;
    };

    let cur_uri = ps.track.as_ref().map_or("", |t| t.uri.as_str());
    let next0_uri = ps.next_tracks.first().map_or("", |t| t.uri.as_str());
    let cur_meta_cnt = ps.track.as_ref().map_or(0, |t| t.metadata.len());
    let next0_meta_cnt = ps.next_tracks.first().map_or(0, |t| t.metadata.len());
    let modes_summary: BTreeMap<&str, &str> = ps
        .options
        .as_ref()
        .map(|o| {
            o.modes
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let cluster_line = format!(
        "[cluster] active={device_desc} ctx={} playing={} track={} (meta={cur_meta_cnt}) next[0]={} (meta={next0_meta_cnt}, total_next={}) transfer_data={}B modes={modes_summary:?}",
        ps.context_uri,
        ps.is_playing && !ps.is_paused,
        cur_uri.rsplit(':').next().unwrap_or(cur_uri),
        next0_uri.rsplit(':').next().unwrap_or(next0_uri),
        ps.next_tracks.len(),
        cluster.transfer_data.len(),
    );
    if catalog.last_cluster_line != cluster_line {
        println!("{cluster_line}");
        catalog.last_cluster_line = cluster_line;
    }

    let context_uri = ps.context_uri.clone();
    if context_uri.starts_with("spotify:playlist:") {
        ensure_playlist_loaded(session, catalog, &context_uri, false).await;
    }

    let modes: BTreeMap<String, String> = ps
        .options
        .as_ref()
        .map(|o| {
            o.modes
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })
        .unwrap_or_default();

    // 1. Inspect consecutive pairs in PlayerState ([track] + next_tracks).
    let mut seq: Vec<(String, String, BTreeMap<String, String>)> = Vec::new();
    if let Some(cur) = ps.track.as_ref() {
        if !cur.uri.is_empty() {
            seq.push((
                cur.uri.clone(),
                cur.uid.clone(),
                extract_interesting_meta(&cur.metadata),
            ));
        }
    }
    for next in &ps.next_tracks {
        if !next.uri.is_empty() {
            seq.push((
                next.uri.clone(),
                next.uid.clone(),
                extract_interesting_meta(&next.metadata),
            ));
        }
    }

    for pair in seq.windows(2) {
        let (a_uri, a_uid, raw_a) = &pair[0];
        let (b_uri, b_uid, raw_b) = &pair[1];
        let fade_a = filter_outgoing_meta(raw_a);
        let fade_b = filter_incoming_meta(raw_b);
        let recipe = find_recipe_in_meta(&fade_a, &fade_b).or_else(|| {
            catalog
                .playlists
                .get(&context_uri)
                .and_then(|pl| pl.lookup(a_uri, b_uri, a_uid, b_uid).cloned())
        });
        catalog.record(ObservationRecord {
            source: "cluster_player_state",
            device_desc: &device_desc,
            context_uri: &context_uri,
            modes: &modes,
            track_a_uri: a_uri,
            track_b_uri: b_uri,
            recipe: recipe.as_ref(),
            fade_a: &fade_a,
            fade_b: &fade_b,
        });
    }

    // 2. Also inspect embedded TransferState (if present on Cluster) for full context page metadata.
    if !cluster.transfer_data.is_empty() {
        if let Ok(ts) = TransferState::parse_from_bytes(&cluster.transfer_data) {
            if let Some(ctx) = ts.current_session.as_ref().and_then(|s| s.context.as_ref()) {
                let ts_ctx_uri = ctx.uri.as_deref().unwrap_or(&context_uri).to_string();
                if ts_ctx_uri.starts_with("spotify:playlist:") {
                    ensure_playlist_loaded(session, catalog, &ts_ctx_uri, false).await;
                }
                for page in &ctx.pages {
                    let tracks: Vec<(String, String, BTreeMap<String, String>)> = page
                        .tracks
                        .iter()
                        .filter_map(|t| {
                            let uri = t
                                .uri
                                .as_deref()
                                .filter(|u| !u.is_empty())
                                .map(str::to_string)
                                .or_else(|| {
                                    t.gid.as_deref().filter(|g| !g.is_empty()).and_then(|g| {
                                        SpotifyId::from_raw(g)
                                            .ok()
                                            .map(|id| SpotifyUri::Track { id }.to_uri())
                                    })
                                })?;
                            let uid = t.uid.as_deref().unwrap_or_default().to_string();
                            Some((uri, uid, extract_interesting_meta(&t.metadata)))
                        })
                        .collect();

                    for pair in tracks.windows(2) {
                        let (a_uri, a_uid, raw_a) = &pair[0];
                        let (b_uri, b_uid, raw_b) = &pair[1];
                        let fade_a = filter_outgoing_meta(raw_a);
                        let fade_b = filter_incoming_meta(raw_b);
                        let recipe = find_recipe_in_meta(&fade_a, &fade_b).or_else(|| {
                            catalog
                                .playlists
                                .get(&ts_ctx_uri)
                                .and_then(|pl| pl.lookup(a_uri, b_uri, a_uid, b_uid).cloned())
                        });
                        catalog.record(ObservationRecord {
                            source: "cluster_transfer_data",
                            device_desc: &device_desc,
                            context_uri: &ts_ctx_uri,
                            modes: &modes,
                            track_a_uri: a_uri,
                            track_b_uri: b_uri,
                            recipe: recipe.as_ref(),
                            fade_a: &fade_a,
                            fade_b: &fade_b,
                        });
                    }
                }
            }
        }
    }
}

fn hidden_tracker_put_state_req(session: &Session) -> PutStateRequest {
    PutStateRequest {
        member_type: EnumOrUnknown::new(MemberType::CONNECT_STATE),
        put_state_reason: EnumOrUnknown::new(PutStateReason::NEW_CONNECTION),
        is_active: false,
        device: MessageField::some(Device {
            device_info: MessageField::some(DeviceInfo {
                device_id: session.device_id().to_string(),
                name: "inspect_mix".to_string(),
                can_play: false,
                client_id: session.client_id(),
                device_software_version: librespot::core::version::SEMVER.to_string(),
                spirc_version: librespot::core::version::SPOTIFY_SPIRC_VERSION.to_string(),
                capabilities: MessageField::some(Capabilities {
                    gaia_eq_connect_id: true,
                    needs_full_player_state: true,
                    supports_gzip_pushes: true,
                    hidden: true,
                    can_be_player: false,
                    is_controllable: false,
                    is_observable: false,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn print_cluster_devices(cluster: &Cluster) {
    println!("active_device_id = {:?}", cluster.active_device_id);
    for (id, info) in &cluster.device {
        let cap = info.capabilities.as_ref();
        println!("\nDevice {id:?} (name={:?}):", info.name);
        println!(
            "  type={:?} software={:?} spirc={:?} client_id={:?} brand={:?} model={:?} license={:?} is_group={}",
            info.device_type,
            info.device_software_version,
            info.spirc_version,
            info.client_id,
            info.brand,
            info.model,
            info.license,
            info.is_group,
        );
        if !info.metadata_map.is_empty() {
            println!("  metadata_map = {:?}", info.metadata_map);
        }
        if let Some(c) = cap {
            println!("  capabilities = {c:#?}");
            let unk = summarize_unknown_fields(c.special_fields().unknown_fields());
            if !unk.is_empty() {
                println!("  capabilities unknown_fields = {unk:?}");
            }
        }
        let unk_d = summarize_unknown_fields(info.special_fields().unknown_fields());
        if !unk_d.is_empty() {
            println!("  device_info unknown_fields = {unk_d:?}");
        }
    }
}

fn print_extension(kind: ExtensionKind, entity: &str, status: i32, type_url: &str, data: &[u8]) {
    if data.is_empty() && type_url.is_empty() {
        println!("  [{kind:?}] {entity} status={status} (empty)");
        return;
    }

    println!(
        "  [{kind:?}] {entity} status={status} bytes={} type_url={type_url}",
        data.len()
    );

    match kind {
        ExtensionKind::MIX_STATE => match MixState::parse_from_bytes(data) {
            Ok(v) => println!("    MixState {{ is_mixed: {} }}", v.is_mixed),
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::AUTOMIX_MODE => match AutomixMode::parse_from_bytes(data) {
            Ok(v) => println!("    AutomixMode {{ style: {:?} }}", v.style),
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::AUDIO_ATTRIBUTES_V2 => match AudioAttributes::parse_from_bytes(data) {
            Ok(v) => {
                let key = v.key.as_ref().map(|k| {
                    let camelot = k
                        .camelot_key
                        .as_ref()
                        .map(|c| c.value.as_str())
                        .unwrap_or("?");
                    format!("{} {:?} (camelot={camelot})", k.key, k.mode)
                });
                println!("    AudioAttributes {{ bpm: {:.2}, key: {key:?} }}", v.bpm);
            }
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::MIXABILITY => match Mixability::parse_from_bytes(data) {
            Ok(v) => println!(
                "    Mixability {{ mixable: {}, genre_based_beatmatchability: {:.3} }}",
                v.mixable, v.genre_based_beatmatchability
            ),
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::BEATS => match Beats::parse_from_bytes(data) {
            Ok(v) => {
                let first = v
                    .beats
                    .first()
                    .map(|b| (b.time, b.duration, b.value, b.downbeat_confidence));
                let last = v.beats.last().map(|b| (b.time, b.duration, b.value));
                println!(
                    "    Beats {{ beats_per_bar: {}, count: {}, hash: {:?}, first: {first:?}, last: {last:?} }}",
                    v.beats_per_bar,
                    v.beats.len(),
                    v.beats_hash
                );
            }
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::VOCAL_ACTIVITY => match VocalActivity::parse_from_bytes(data) {
            Ok(v) => {
                let min = v.vocal_activity_probabilities.iter().copied().min();
                let max = v.vocal_activity_probabilities.iter().copied().max();
                println!(
                    "    VocalActivity {{ sr: {}, win: {}, start: {}, step: {}, count: {}, min: {min:?}, max: {max:?} }}",
                    v.source_sample_rate_hz,
                    v.smoothing_window_size,
                    v.first_window_sample_start,
                    v.samples_between_windows,
                    v.vocal_activity_probabilities.len()
                );
            }
            Err(e) => println!("    parse error: {e}"),
        },
        ExtensionKind::CUEPOINTS => match Cuepoints::parse_from_bytes(data) {
            Ok(v) => {
                println!(
                    "    Cuepoints {{ best_in: {:?}, best_out: {:?}, in_count: {}, out_count: {} }}",
                    v.best_fade_in_cuepoint.as_ref().map(|c| (
                        c.position_ms,
                        c.tempo_bpm,
                        c.origin,
                        c.confidence
                    )),
                    v.best_fade_out_cuepoint.as_ref().map(|c| (
                        c.position_ms,
                        c.tempo_bpm,
                        c.origin,
                        c.confidence
                    )),
                    v.fade_in_cuepoints.len(),
                    v.fade_out_cuepoints.len(),
                );
            }
            Err(e) => println!("    parse error: {e}"),
        },
        _ => {
            println!("    wire: {}", decode_wire_summary(data));
        }
    }
}

#[tokio::main]
async fn main() {
    env_logger::init();

    let args: Vec<String> = env::args().collect();
    let bin = &args[0];

    let mut cache_dir: Option<PathBuf> = None;
    let mut token: Option<String> = None;
    let mut save_fixtures: Option<PathBuf> = None;
    let mut catalog_dir: Option<PathBuf> = None;
    let mut verify_catalog: Option<PathBuf> = None;
    let mut eval_automix: Option<PathBuf> = None;
    let mut meta_cache: Option<PathBuf> = None;
    let mut eval_out: Option<PathBuf> = None;
    let mut inspect_cluster = false;
    let mut watch_mode = false;
    let mut scan_mode = false;
    let mut limit: usize = 6;
    let mut playlist_args: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cache" => {
                i += 1;
                cache_dir = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--token" => {
                i += 1;
                token = Some(args.get(i).unwrap_or_else(|| usage(bin)).clone());
            }
            "--limit" => {
                i += 1;
                limit = args
                    .get(i)
                    .unwrap_or_else(|| usage(bin))
                    .parse()
                    .unwrap_or_else(|_| usage(bin));
            }
            "--save-fixtures" => {
                i += 1;
                save_fixtures = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--catalog-dir" => {
                i += 1;
                catalog_dir = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--verify-catalog" => {
                i += 1;
                verify_catalog = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--eval-automix" => {
                i += 1;
                eval_automix = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--meta-cache" => {
                i += 1;
                meta_cache = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--eval-out" => {
                i += 1;
                eval_out = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage(bin))));
            }
            "--cluster" => {
                inspect_cluster = true;
            }
            "--watch" => {
                watch_mode = true;
            }
            "--scan" => {
                scan_mode = true;
            }
            "-h" | "--help" => usage(bin),
            arg if !arg.starts_with('-') => {
                playlist_args.push(arg.to_string());
            }
            _ => usage(bin),
        }
        i += 1;
    }

    if let Some(ref catalog_path) = verify_catalog {
        run_verify_catalog(catalog_path);
        return;
    }

    if let Some(ref catalog_path) = eval_automix {
        run_eval_automix(
            catalog_path,
            meta_cache.as_deref(),
            eval_out.as_deref(),
            cache_dir.as_deref(),
            token.as_deref(),
        )
        .await;
        return;
    }

    if !inspect_cluster && !watch_mode && playlist_args.is_empty() {
        usage(bin);
    }

    let parsed_playlists: Vec<(SpotifyId, String)> = playlist_args
        .iter()
        .map(|arg| {
            parse_playlist_arg(arg).unwrap_or_else(|e| {
                eprintln!("{e}");
                exit(1);
            })
        })
        .collect();

    let session_config = SessionConfig::default();
    let cache = cache_dir
        .as_ref()
        .map(|dir| Cache::new(Some(dir), None, None, None).expect("init cache"));

    let credentials = if let Some(tok) = token {
        Credentials::with_access_token(tok)
    } else if let Some(creds) = cache.as_ref().and_then(Cache::credentials) {
        creds
    } else {
        eprintln!("No cached credentials; starting Spotify device authorization flow...");
        let client = DeviceAuthClientBuilder::new(
            &session_config.client_id,
            vec![
                "streaming",
                "playlist-read-private",
                "playlist-read-collaborative",
            ],
        )
        .build()
        .expect("build device auth client");
        let auth = client.request_device_code().expect("request device code");
        eprintln!(
            "Authorize on any device at {} (code: {})",
            auth.url(),
            auth.user_code()
        );
        let tok = client.poll_for_token(&auth).expect("poll device token");
        Credentials::with_access_token(tok.access_token)
    };

    let session = Session::new(session_config, cache);
    let need_dealer = inspect_cluster || watch_mode;
    let mut conn_id_rx = if need_dealer {
        Some(
            session
                .dealer()
                .listen_for("hm://pusher/v1/connections/", |msg| {
                    Ok(msg
                        .headers
                        .get("Spotify-Connection-Id")
                        .cloned()
                        .unwrap_or_default())
                })
                .expect("listen connection id"),
        )
    } else {
        None
    };

    let mut cluster_rx = if watch_mode {
        Some(
            session
                .dealer()
                .listen_for(
                    "hm://connect-state/v1/cluster",
                    DealerMessage::from_raw::<ClusterUpdate>,
                )
                .expect("listen cluster updates"),
        )
    } else {
        None
    };

    let mut playlist_rx = if watch_mode {
        Some(
            session
                .dealer()
                .listen_for("hm://playlist/v2/playlist/", |msg| Ok(msg.uri))
                .expect("listen playlist updates"),
        )
    } else {
        None
    };

    if let Err(e) = session.connect(credentials, cache_dir.is_some()).await {
        eprintln!("Session connect failed: {e}");
        exit(1);
    }

    if scan_mode || watch_mode {
        let mut catalog = CatalogState::new(catalog_dir.as_deref());

        // Pre-scan any playlists passed on the command line.
        for (_id, canonical) in &parsed_playlists {
            ensure_playlist_loaded(&session, &mut catalog, canonical, true).await;
        }
        if !parsed_playlists.is_empty() {
            catalog.print_scoreboard();
        }

        if !watch_mode {
            return;
        }

        println!("[watch] Starting hidden ACTIVE_DEVICE_TRACKER (press Ctrl-C to stop)...");
        session.dealer().start().await.expect("start dealer");
        let mut conn_id_rx = conn_id_rx.take().unwrap();
        let mut cluster_rx = cluster_rx.take().unwrap();
        let mut playlist_rx = playlist_rx.take().unwrap();

        loop {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    println!("\n[watch] Shutting down...");
                    break;
                }
                maybe_conn = conn_id_rx.next() => {
                    match maybe_conn {
                        Some(Ok(conn_id)) if !conn_id.is_empty() => {
                            session.set_connection_id(&conn_id);
                            let req = hidden_tracker_put_state_req(&session);
                            match session.spclient().put_connect_state_request(&req).await {
                                Ok(raw) => match Cluster::parse_from_bytes(&raw) {
                                    Ok(cluster) => {
                                        println!(
                                            "[watch] Registered tracker; active device: {}",
                                            active_device_description(&cluster)
                                        );
                                        if inspect_cluster {
                                            print_cluster_devices(&cluster);
                                        }
                                        process_cluster_snapshot(&session, &mut catalog, &cluster).await;
                                    }
                                    Err(e) => eprintln!("[watch] initial Cluster parse failed: {e}"),
                                },
                                Err(e) => eprintln!("[watch] put_connect_state_request failed: {e}"),
                            }
                        }
                        Some(Err(e)) => eprintln!("[watch] connection_id stream err: {e}"),
                        None => {
                            eprintln!("[watch] dealer connection stream ended");
                            break;
                        }
                        _ => {}
                    }
                }
                maybe_update = cluster_rx.next() => {
                    match maybe_update {
                        Some(Ok(update)) => {
                            if let Some(cluster) = update.cluster.as_ref() {
                                process_cluster_snapshot(&session, &mut catalog, cluster).await;
                            }
                        }
                        Some(Err(e)) => eprintln!("[watch] ClusterUpdate decode err: {e}"),
                        None => break,
                    }
                }
                maybe_pl = playlist_rx.next() => {
                    if let Some(Ok(uri)) = maybe_pl {
                        if let Some(id) = uri.strip_prefix("hm://playlist/v2/playlist/") {
                            let pl_uri = format!("spotify:playlist:{id}");
                            if catalog.playlists.contains_key(&pl_uri) {
                                println!("[watch] Playlist updated on server, refreshing {pl_uri}");
                                ensure_playlist_loaded(&session, &mut catalog, &pl_uri, true).await;
                            }
                        }
                    }
                }
            }
        }

        let _ = session.spclient().delete_connect_state_request().await;
        catalog.print_scoreboard();
        return;
    }

    if let Some(mut rx) = conn_id_rx.take() {
        println!("=== 0. Connect Cluster State ===");
        session.dealer().start().await.expect("start dealer");
        if let Some(Ok(conn_id)) = rx.next().await {
            session.set_connection_id(&conn_id);
            let req = hidden_tracker_put_state_req(&session);
            match session.spclient().put_connect_state_request(&req).await {
                Ok(raw) => match Cluster::parse_from_bytes(&raw) {
                    Ok(cluster) => print_cluster_devices(&cluster),
                    Err(e) => eprintln!("Cluster parse failed: {e}"),
                },
                Err(e) => eprintln!("put_connect_state_request failed: {e}"),
            }
            let _ = session.spclient().delete_connect_state_request().await;
        }
    }

    let Some((playlist_id, canonical_playlist_uri)) = parsed_playlists.first().cloned() else {
        return;
    };

    if let Some(ref dir) = save_fixtures {
        fs::create_dir_all(dir).expect("create fixture dir");
    }

    println!(
        "=== 1. playlist4 (/playlist/v2/playlist/{}) ===",
        playlist_id.to_base62()
    );
    let mut track_uris: Vec<String> = Vec::new();
    match session.spclient().get_playlist(&playlist_id).await {
        Ok(raw) => {
            if let Some(ref dir) = save_fixtures {
                fs::write(dir.join("playlist4.bin"), &raw).expect("write playlist4 fixture");
            }
            match SelectedListContent::parse_from_bytes(&raw) {
                Ok(pl) => {
                    println!(
                        "length={} revision={} applied_lenses={:?}",
                        pl.length(),
                        HEXLOWER.encode(pl.revision()),
                        pl.applied_lenses.as_ref().map(|l| l
                            .states
                            .iter()
                            .map(|s| s.identifier.as_str())
                            .collect::<Vec<_>>())
                    );
                    let unknown_top =
                        summarize_unknown_fields(pl.special_fields().unknown_fields());
                    if !unknown_top.is_empty() {
                        println!("SelectedListContent unknown fields: {unknown_top:?}");
                    }
                    if let Some(attrs) = pl.attributes.as_ref() {
                        println!(
                            "attributes: format={:?} seq_ctx_template_bytes={}",
                            attrs.format,
                            attrs.sequence_context_template().len()
                        );
                        for fa in &attrs.format_attributes {
                            println!("  list format_attr: {:?} = {:?}", fa.key(), fa.value());
                        }
                        let unknown_la =
                            summarize_unknown_fields(attrs.special_fields().unknown_fields());
                        if !unknown_la.is_empty() {
                            println!("  ListAttributes unknown fields: {unknown_la:?}");
                        }
                    }
                    if let Some(contents) = pl.contents.as_ref() {
                        for (idx, item) in contents.items.iter().take(limit).enumerate() {
                            track_uris.push(item.uri().to_string());
                            let attrs = item.attributes.as_ref();
                            let item_id_hex = attrs
                                .map(|a| HEXLOWER.encode(a.item_id()))
                                .unwrap_or_default();
                            println!("  item[{idx}] uri={} item_id={item_id_hex}", item.uri());
                            if let Some(a) = attrs {
                                for fa in &a.format_attributes {
                                    let k = fa.key();
                                    let v = fa.value();
                                    println!("    format_attr: {k:?} = {v:?}");
                                    if k.contains("transition")
                                        || k.contains("recipe")
                                        || k.contains("mix")
                                    {
                                        if let Some(bytes) = try_decode_base64(v) {
                                            match Transition::parse_from_bytes(&bytes) {
                                                Ok(t) => {
                                                    println!("      decoded Transition: {t:#?}")
                                                }
                                                Err(e) => {
                                                    println!("      Transition decode err: {e}")
                                                }
                                            }
                                        }
                                    }
                                }
                                if !a.available_signals.is_empty() {
                                    println!(
                                        "    signals: {:?}",
                                        a.available_signals
                                            .iter()
                                            .map(|s| (&s.identifier, s.data.len()))
                                            .collect::<Vec<_>>()
                                    );
                                }
                                if !a.sequence_child_template().is_empty() {
                                    println!(
                                        "    sequence_child_template_bytes={}",
                                        a.sequence_child_template().len()
                                    );
                                }
                                let unknown_ia =
                                    summarize_unknown_fields(a.special_fields().unknown_fields());
                                if !unknown_ia.is_empty() {
                                    println!("    ItemAttributes unknown fields: {unknown_ia:?}");
                                }
                            }
                        }
                    }
                }
                Err(e) => eprintln!("SelectedListContent parse failed: {e}"),
            }
        }
        Err(e) => eprintln!("get_playlist failed: {e}"),
    }

    println!("\n=== 2. context-resolve (/context-resolve/v1/{canonical_playlist_uri}) ===");
    match session
        .spclient()
        .get_context(&canonical_playlist_uri)
        .await
    {
        Ok(ctx) => {
            let sorted_meta: BTreeMap<_, _> = ctx.metadata.iter().collect();
            println!("context.metadata = {sorted_meta:#?}");
            if let Some(page) = ctx.pages.first() {
                for (idx, tr) in page.tracks.iter().take(limit).enumerate() {
                    let meta: BTreeMap<_, _> = tr.metadata.iter().collect();
                    println!(
                        "  track[{idx}] uri={:?} uid={:?} metadata={meta:?}",
                        tr.uri, tr.uid
                    );
                }
            }
        }
        Err(e) => eprintln!("get_context failed: {e}"),
    }

    println!("\n=== 3. extended-metadata (playlist extensions) ===");
    let playlist_kinds = vec![
        ExtensionKind::MIX_STATE,
        ExtensionKind::AUTOMIX_MODE,
        ExtensionKind::PLAYLIST_ATTRIBUTES_V2,
        ExtensionKind::LIST_ATTRIBUTES_V2,
        ExtensionKind::LIST_METADATA,
        ExtensionKind::LIST_METADATA_V2,
        ExtensionKind::TRANSITION_DATA,
        ExtensionKind::TRANSITION_MAPS,
        ExtensionKind::PLAYLIST_TUNER,
        ExtensionKind::AUTO_LENS,
    ];
    match session
        .spclient()
        .get_extended_metadata_entries([(canonical_playlist_uri.as_str(), playlist_kinds)])
        .await
    {
        Ok(entries) => {
            for e in entries {
                let data = e.data.as_deref().unwrap_or(&[]);
                if let Some(ref dir) = save_fixtures {
                    if !data.is_empty() {
                        let fname = format!("playlist_{:?}.bin", e.kind);
                        fs::write(dir.join(fname), data).expect("write fixture");
                    }
                }
                print_extension(
                    e.kind,
                    &e.entity_uri,
                    e.status_code.unwrap_or(0),
                    e.type_url.as_deref().unwrap_or(""),
                    data,
                );
            }
        }
        Err(e) => eprintln!("playlist extended-metadata failed: {e}"),
    }

    println!(
        "\n=== 4. extended-metadata (track extensions, first {} tracks) ===",
        track_uris.len()
    );
    if !track_uris.is_empty() {
        let track_kinds = vec![
            ExtensionKind::BEATS,
            ExtensionKind::AUDIO_ATTRIBUTES_V2,
            ExtensionKind::MIXABILITY,
            ExtensionKind::VOCAL_ACTIVITY,
            ExtensionKind::CUEPOINTS,
            ExtensionKind::LIST_TUNER_AUDIO_ANALYSIS,
            ExtensionKind::LIST_TUNER_CUEPOINTS,
            ExtensionKind::TRANSITION_DATA,
            ExtensionKind::COMMON_TRANSITION_POINT,
            ExtensionKind::TRACK_PAIR_TRANSITION,
            ExtensionKind::TRANSITION_MAPS,
            ExtensionKind::SPEEDABILITY,
            ExtensionKind::TRACK_SECTIONS,
        ];
        let reqs: Vec<_> = track_uris
            .iter()
            .map(|u| (u.as_str(), track_kinds.as_slice()))
            .collect();
        match session.spclient().get_extended_metadata_entries(reqs).await {
            Ok(entries) => {
                for e in entries {
                    let data = e.data.as_deref().unwrap_or(&[]);
                    if let Some(ref dir) = save_fixtures {
                        if !data.is_empty() {
                            let safe_id = e.entity_uri.rsplit(':').next().unwrap_or("entity");
                            let fname = format!("track_{safe_id}_{:?}.bin", e.kind);
                            fs::write(dir.join(fname), data).expect("write fixture");
                        }
                    }
                    print_extension(
                        e.kind,
                        &e.entity_uri,
                        e.status_code.unwrap_or(0),
                        e.type_url.as_deref().unwrap_or(""),
                        data,
                    );
                }
            }
            Err(e) => eprintln!("track extended-metadata failed: {e}"),
        }
    }
}
