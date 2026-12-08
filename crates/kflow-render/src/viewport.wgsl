// Scientific 3D Studio Viewport Shader for KFlow
// - Proper sRGB -> Linear color pipeline (for Rgba8UnormSrgb MSAA 4x render targets)
// - Subtle studio radial vignette + vertical studio backdrop
// - 3-point + hemisphere studio lighting with specular sheen, Fresnel rim & Filmic tone curve
// - Anti-aliased major & minor iso-contour lines on scalar slice planes
// - Screen-space dithered backdrop (no 8-bit gradient banding) + subtle atmospheric depth fog
// - Soft radial studio ground contact shadow

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,       // xyz: key light direction, w: continuous anim_phase
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    viewport_params: vec4<f32>, // x: width, y: height, z: contours_enabled (0/1), w: dark_bg (0/1)
    fog_params: vec4<f32>,      // x: fog start, y: fog end, z: fog strength, w: reserved
    flow_params: vec4<f32>,     // x: anim clock [visual s], y: streak rate [tiles/s at u_max], z: tile [m], w: enabled
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;

struct MeshVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    // 0: lit studio CAD, 1: unlit line, 2: scalar slice plane,
    // 3: emissive comet/beacon, 4: silky animated fluid filament, 5: glassy VOF water surface,
    // 6: soft radial ground contact shadow,
    // 7: scalar slice plane + animated flow streaks (normal.xy = in-plane velocity / u_max, normal.z = axis)
    @location(4) mode: u32,
}

struct MeshVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) mode: u32,
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    return pow(clamped, vec3<f32>(2.2));
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Cheap per-pixel hash in [0, 1) used for ordered-noise dithering
fn hash12(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

// Adds +-0.5 sRGB LSB of noise expressed in linear space so smooth gradients never band
fn dither_linear(lin: vec3<f32>, frag: vec2<f32>) -> vec3<f32> {
    let n = hash12(frag) + hash12(frag + vec2<f32>(17.0, 59.0)) - 1.0;
    let s = pow(max(lin, vec3<f32>(1e-5)), vec3<f32>(1.0 / 2.2));
    let lsb_lin = 2.2 * pow(s, vec3<f32>(1.2)) / 255.0;
    return max(lin + lsb_lin * n * 0.75, vec3<f32>(0.0));
}

// Backdrop color (linear) at a normalized screen height, used as the fog target
fn backdrop_linear() -> vec3<f32> {
    return srgb_to_linear(mix(cam.bg_top.rgb, cam.bg_bottom.rgb, 0.55));
}

fn apply_fog(col: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let strength = cam.fog_params.z;
    if strength <= 0.0 {
        return col;
    }
    let d = distance(cam.eye_pos.xyz, world_pos);
    let f = smoothstep(cam.fog_params.x, cam.fog_params.y, d) * strength;
    return mix(col, backdrop_linear(), f);
}

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    return vec4<f32>(pos[vid], 0.9999, 1.0);
}

@fragment
fn fs_bg(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let w = max(cam.viewport_params.x, 1.0);
    let h = max(cam.viewport_params.y, 1.0);
    let uv = vec2<f32>(frag.x / w, frag.y / h);
    let grad_t = clamp(uv.y, 0.0, 1.0);
    let base_srgb = mix(cam.bg_top.rgb, cam.bg_bottom.rgb, grad_t);
    let base_lin = srgb_to_linear(base_srgb);

    // Subtle radial studio key-spot glow near center + soft corner vignette
    let centered = (uv - vec2<f32>(0.5, 0.46)) * vec2<f32>(1.35, 1.15);
    let r2 = dot(centered, centered);
    let vignette = clamp(1.0 - r2 * 0.32, 0.68, 1.08);
    let spot = exp(-r2 * 2.8) * select(0.025, 0.014, cam.viewport_params.w > 0.5);

    let col = base_lin * vignette + vec3<f32>(spot);
    return vec4<f32>(dither_linear(col, frag.xy), 1.0);
}

// Colormap slice shading with refined anti-aliased major & minor iso-contour lines (sRGB in/out).
fn slice_contour_srgb(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    var rgb_srgb = color;
    if cam.viewport_params.z > 0.5 && uv.y < 0.5 {
        let s = clamp(uv.x, 0.0, 1.0);
        let grad = fwidth(s);
        let grad_ok = smoothstep(0.00035, 0.0025, grad)
            * smoothstep(0.012, 0.04, s)
            * smoothstep(0.988, 0.96, s);

        // 20 delicate minor contours + 5 crisp major contours
        let bands_minor = s * 20.0;
        let dist_minor = abs(fract(bands_minor + 0.5) - 0.5);
        let fw_minor = max(fwidth(bands_minor), 0.0035);
        let minor_mask = (1.0 - smoothstep(0.0, fw_minor * 1.08, dist_minor)) * grad_ok;

        let bands_major = s * 5.0;
        let dist_major = abs(fract(bands_major + 0.5) - 0.5);
        let fw_major = max(fwidth(bands_major), 0.0035);
        let major_mask = (1.0 - smoothstep(0.0, fw_major * 1.42, dist_major)) * grad_ok;

        let luma = dot(rgb_srgb, vec3<f32>(0.299, 0.587, 0.114));
        let line_col = select(vec3<f32>(0.96, 0.98, 1.0), vec3<f32>(0.03, 0.05, 0.09), luma > 0.48);
        rgb_srgb = mix(rgb_srgb, line_col, minor_mask * 0.20);
        rgb_srgb = mix(rgb_srgb, line_col, major_mask * 0.50);
    }
    return rgb_srgb;
}

// One layer of flow-aligned dashes inside tile-local coordinates. Directions are evaluated per
// tile so curved flow cannot shear the pattern across the whole plane; the tent weight `w`
// makes four half-offset layers sum to a seamless texture.
fn flow_dash_layer(q: vec2<f32>, d: vec2<f32>, travel: f32, offset: vec2<f32>) -> f32 {
    let g = q + offset;
    let cell = floor(g);
    let f = fract(g) - vec2<f32>(0.5, 0.5);
    let w = (1.0 - 2.0 * abs(f.x)) * (1.0 - 2.0 * abs(f.y));
    let pp = vec2<f32>(-d.y, d.x);
    let s = dot(f, d);
    let t = dot(f, pp);
    let r = hash12(cell * 1.37 + offset * 17.0);
    let lane_t = t * 2.6 + r;
    let lane = floor(lane_t);
    let lateral = 1.0 - smoothstep(0.10, 0.32, abs(fract(lane_t) - 0.5));
    let r2 = hash12(cell * 0.71 + vec2<f32>(lane, lane * 1.9) + offset * 5.0);
    let ph = fract((s - travel) * 1.15 + r2);
    // Tapered dash: soft tail, crisp downstream head
    let dash = smoothstep(0.0, 0.62, ph) * (1.0 - smoothstep(0.82, 0.97, ph));
    return dash * lateral * w;
}

// Animated LIC-style streaks on a slice plane, advected at the local physical speed.
fn slice_flow_streaks(world: vec3<f32>, enc: vec3<f32>) -> f32 {
    let vel = enc.xy;
    let spd = length(vel);
    if spd < 0.015 {
        return 0.0;
    }
    let axis = enc.z;
    var p2 = world.xy;
    if axis < 0.5 {
        p2 = world.yz;
    } else if axis < 1.5 {
        p2 = world.xz;
    }
    let q = p2 / max(cam.flow_params.z, 1e-6);
    let d = vel / spd;
    let travel = cam.flow_params.x * cam.flow_params.y * spd;
    var sum = 0.0;
    sum += flow_dash_layer(q, d, travel, vec2<f32>(0.0, 0.0));
    sum += flow_dash_layer(q, d, travel, vec2<f32>(0.5, 0.0));
    sum += flow_dash_layer(q, d, travel, vec2<f32>(0.0, 0.5));
    sum += flow_dash_layer(q, d, travel, vec2<f32>(0.5, 0.5));
    // Fade out where tiles shrink below a few pixels (no shimmering moiré in the distance)
    let fw = fwidth(q.x) + fwidth(q.y);
    let lod = 1.0 - smoothstep(0.10, 0.30, fw);
    return clamp(sum * 1.35, 0.0, 1.0) * lod * smoothstep(0.015, 0.12, spd);
}

@vertex
fn vs_main(in: MeshVertexIn) -> MeshVertexOut {
    var out: MeshVertexOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    out.uv = in.uv;
    out.mode = in.mode;
    return out;
}

@fragment
fn fs_main(in: MeshVertexOut) -> @location(0) vec4<f32> {
    let base_lin = srgb_to_linear(in.color.rgb);

    if in.mode == 1u {
        return vec4<f32>(apply_fog(base_lin, in.world_pos), in.color.a);
    }

    if in.mode == 6u {
        // Soft radial studio contact shadow grounding the domain on the floor
        let r2 = dot(in.uv, in.uv);
        let shade = exp(-r2 * 1.6);
        return vec4<f32>(base_lin, in.color.a * shade);
    }

    if in.mode == 3u {
        // Glowing emissive flow comet droplet / wake trail / hotspot beacon
        let n = normalize(in.normal);
        let v = normalize(cam.eye_pos.xyz - in.world_pos);
        let ndv = abs(dot(n, v));
        let core = mix(0.92, 1.62, pow(ndv, 0.65));
        let col = aces_tonemap(base_lin * core);
        return vec4<f32>(col, in.color.a);
    }

    if in.mode == 2u {
        return vec4<f32>(srgb_to_linear(slice_contour_srgb(in.color.rgb, in.uv)), in.color.a);
    }

    if in.mode == 7u {
        var rgb_srgb = slice_contour_srgb(in.color.rgb, in.uv);
        if cam.flow_params.w > 0.5 && in.uv.y < 0.5 {
            // LIC-style luminance modulation keeps the colour-map hue readable
            let streak = slice_flow_streaks(in.world_pos, in.normal);
            let gain = mix(0.86, 1.22, streak);
            rgb_srgb = min(rgb_srgb * gain + vec3<f32>(0.07 * streak), vec3<f32>(1.0));
        }
        return vec4<f32>(srgb_to_linear(rgb_srgb), in.color.a);
    }

    let n = normalize(in.normal);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let n2 = select(-n, n, dot(n, v) >= -0.05);
    let ndv = max(dot(n2, v), 0.0);

    let key_dir = normalize(vec3<f32>(0.52, -0.60, 0.80));
    let fill_dir = normalize(vec3<f32>(-0.72, 0.48, 0.36));
    let rim_dir = normalize(vec3<f32>(-0.28, 0.82, 0.42));
    let hemi = 0.5 + 0.5 * n2.z;

    if in.mode == 4u {
        // Silky animated 3D fluid streamline filament with traveling energy pulses & soft tip fade
        let u = clamp(in.uv.x, 0.0, 1.0);
        let spd = clamp(in.uv.y, 0.0, 1.0);
        let anim = cam.light_dir.w;

        // Asymmetric downstream wave packets (sharp leading head, smooth fading trail)
        let p1 = fract(u * 3.2 - anim * (0.48 + 0.92 * spd));
        let wave1 = pow(p1, 4.5) * smoothstep(1.0, 0.88, p1);
        let p2 = fract(u * 7.5 - anim * (0.82 + 1.38 * spd));
        let wave2 = pow(p2, 6.5) * smoothstep(1.0, 0.86, p2);
        let pulse = clamp(wave1 * 1.15 + wave2 * 0.48, 0.0, 1.45);

        let diff_key = max(dot(n2, key_dir), 0.0);
        let diff_fill = max(dot(n2, fill_dir), 0.0);
        let h_key = normalize(key_dir + v);
        let spec_silk = pow(max(dot(n2, h_key), 0.0), 56.0) * (0.38 + 0.28 * pulse);
        let fresnel = pow(1.0 - ndv, 2.2);

        let ambient = mix(vec3<f32>(0.18, 0.21, 0.26), vec3<f32>(0.34, 0.38, 0.44), hemi);
        let light_sum = ambient
            + vec3<f32>(1.04, 1.01, 0.98) * (0.88 * diff_key)
            + vec3<f32>(0.76, 0.88, 1.04) * (0.36 * diff_fill);

        // Luminous fluid pulse core lifts filament gently toward crisp cyan-white along wave crests
        let pulse_tint = mix(base_lin, vec3<f32>(0.90, 0.97, 1.0), 0.56);
        let hdr = base_lin * light_sum
            + pulse_tint * (pulse * (0.58 + 0.42 * spd))
            + vec3<f32>(0.84, 0.94, 1.0) * (spec_silk + fresnel * (0.24 + 0.18 * pulse));

        let tip_fade = smoothstep(0.0, 0.065, u) * smoothstep(0.0, 0.11, 1.0 - u);
        let alpha = clamp((0.62 + 0.22 * spd + 0.28 * pulse + 0.14 * fresnel) * tip_fade * in.color.a, 0.0, 0.98);
        return vec4<f32>(apply_fog(aces_tonemap(hdr * 1.12), in.world_pos), alpha);
    }

    if in.mode == 5u {
        // Physical glassy VOF water / liquid free-surface with Schlick Fresnel & dual-lobe specular
        let fresnel = 0.035 + 0.965 * pow(1.0 - ndv, 4.0);
        let refl_dir = reflect(-v, n2);
        let env_t = smoothstep(-0.25, 0.85, refl_dir.z);
        let env_col = mix(vec3<f32>(0.24, 0.48, 0.68), vec3<f32>(0.90, 0.96, 1.0), env_t);

        let diff_key = max(dot(n2, key_dir), 0.0);
        let diff_fill = max(dot(n2, fill_dir), 0.0);

        // Deep-to-shallow Beer-Lambert turquoise tint
        let deep_col = base_lin * vec3<f32>(0.36, 0.68, 1.04);
        let shallow_col = mix(base_lin, vec3<f32>(0.18, 0.86, 0.96), 0.48);
        let body = mix(deep_col, shallow_col, pow(1.0 - ndv, 1.35) * 0.65 + hemi * 0.35);
        let lit_body = body * (vec3<f32>(0.26, 0.32, 0.38)
            + vec3<f32>(1.04, 1.02, 0.98) * (0.85 * diff_key)
            + vec3<f32>(0.72, 0.88, 1.02) * (0.38 * diff_fill));

        // Dual-lobe crisp water glints + gentle crest micro-foam
        let h_key = normalize(key_dir + v);
        let spec_sharp = pow(max(dot(n2, h_key), 0.0), 128.0) * 1.15;
        let spec_broad = pow(max(dot(n2, h_key), 0.0), 22.0) * 0.24;
        let h_fill = normalize(fill_dir + v);
        let spec_fill = pow(max(dot(n2, h_fill), 0.0), 48.0) * 0.18;

        let steepness = 1.0 - abs(n2.z);
        let foam = smoothstep(0.32, 0.76, steepness) * smoothstep(0.05, 0.55, n2.z) * 0.32;

        let surface_col = mix(lit_body, env_col, fresnel * 0.72)
            + vec3<f32>(1.0, 0.99, 0.97) * (spec_sharp + spec_broad)
            + vec3<f32>(0.78, 0.92, 1.0) * spec_fill
            + vec3<f32>(0.92, 0.97, 1.0) * foam;

        let alpha = clamp(in.color.a * 0.72 + fresnel * 0.44 + foam * 0.20, 0.46, 0.96);
        return vec4<f32>(apply_fog(aces_tonemap(surface_col * 1.08), in.world_pos), alpha);
    }

    // 3-point + hemisphere studio PBR-inspired lighting for CAD parts & solid iso-surfaces
    let diff_key = max(dot(n2, key_dir), 0.0);
    let diff_fill = max(dot(n2, fill_dir), 0.0);
    let diff_rim = max(dot(n2, rim_dir), 0.0);

    // Hemisphere ambient: cool zenith sky + subtle warm ground bounce
    let sky_amb = vec3<f32>(0.24, 0.27, 0.32);
    let gnd_amb = vec3<f32>(0.10, 0.11, 0.13);
    let ambient = mix(gnd_amb, sky_amb, hemi);

    // Key light (warm-white studio) + Fill light (cool softbox)
    let key_col = vec3<f32>(1.04, 1.01, 0.97) * (0.95 * diff_key);
    let fill_col = vec3<f32>(0.76, 0.86, 1.02) * (0.34 * diff_fill);

    // Specular highlight (Blinn-Phong tuned for anodized metal / ceramic / tubes)
    let h_key = normalize(key_dir + v);
    let spec_key = pow(max(dot(n2, h_key), 0.0), 48.0) * 0.30;
    let h_rim = normalize(rim_dir + v);
    let spec_rim = pow(max(dot(n2, h_rim), 0.0), 24.0) * 0.12 * diff_rim;

    // Subtle Fresnel grazing rim so silhouettes separate cleanly from the studio backdrop
    let fresnel = pow(1.0 - ndv, 3.2) * 0.14;

    let hdr = base_lin * (ambient + key_col + fill_col)
        + vec3<f32>(1.0, 0.99, 0.96) * spec_key
        + vec3<f32>(0.68, 0.84, 1.0) * (spec_rim + fresnel);

    let mapped = aces_tonemap(hdr * 1.12);
    return vec4<f32>(apply_fog(mapped, in.world_pos), in.color.a);
}
