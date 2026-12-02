// Scientific 3D Studio Viewport Shader for KFlow
// - Proper sRGB -> Linear color pipeline (for Rgba8UnormSrgb MSAA 4x render targets)
// - Subtle studio radial vignette + vertical studio backdrop
// - 3-point + hemisphere studio lighting with specular sheen, Fresnel rim & Filmic tone curve
// - Anti-aliased major & minor iso-contour lines on scalar slice planes

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
    viewport_params: vec4<f32>, // x: width, y: height, z: contours_enabled (0/1), w: dark_bg (0/1)
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;

struct MeshVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) mode: u32, // 0: lit studio surface, 1: unlit line, 2: scalar slice plane, 3: glowing emissive beacon/particle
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

    return vec4<f32>(base_lin * vignette + vec3<f32>(spot), 1.0);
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
        return vec4<f32>(base_lin, in.color.a);
    }

    if in.mode == 3u {
        // Glowing emissive flow dart / hotspot beacon with subtle Fresnel core boost
        let n = normalize(in.normal);
        let v = normalize(cam.eye_pos.xyz - in.world_pos);
        let ndv = abs(dot(n, v));
        let core = mix(0.85, 1.38, pow(ndv, 0.7));
        let col = aces_tonemap(base_lin * core);
        return vec4<f32>(col, in.color.a);
    }

    if in.mode == 2u {
        // Scientific colormap slice plane with anti-aliased major & minor iso-contour lines
        var rgb_srgb = in.color.rgb;
        if cam.viewport_params.z > 0.5 && in.uv.y < 0.5 {
            let s = clamp(in.uv.x, 0.0, 1.0);
            let grad = fwidth(s);
            let grad_ok = smoothstep(0.0005, 0.0032, grad)
                * smoothstep(0.015, 0.045, s)
                * smoothstep(0.985, 0.955, s);

            // 16 minor contours + 4 bold major contours (only where field varies)
            let bands_minor = s * 16.0;
            let dist_minor = abs(fract(bands_minor + 0.5) - 0.5);
            let fw_minor = max(fwidth(bands_minor), 0.004);
            let minor_mask = (1.0 - smoothstep(0.0, fw_minor * 1.15, dist_minor)) * grad_ok;

            let bands_major = s * 4.0;
            let dist_major = abs(fract(bands_major + 0.5) - 0.5);
            let fw_major = max(fwidth(bands_major), 0.004);
            let major_mask = (1.0 - smoothstep(0.0, fw_major * 1.50, dist_major)) * grad_ok;

            let luma = dot(rgb_srgb, vec3<f32>(0.299, 0.587, 0.114));
            let line_col = select(vec3<f32>(0.95, 0.97, 1.0), vec3<f32>(0.04, 0.06, 0.10), luma > 0.48);
            rgb_srgb = mix(rgb_srgb, line_col, minor_mask * 0.24);
            rgb_srgb = mix(rgb_srgb, line_col, major_mask * 0.56);
        }
        return vec4<f32>(srgb_to_linear(rgb_srgb), in.color.a);
    }

    // 3-point + hemisphere studio PBR-inspired lighting for CAD, CHT parts & 3D streamlines
    let n = normalize(in.normal);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let n2 = select(-n, n, dot(n, v) >= -0.05);

    let key_dir = normalize(vec3<f32>(0.52, -0.60, 0.80));
    let fill_dir = normalize(vec3<f32>(-0.72, 0.48, 0.36));
    let rim_dir = normalize(vec3<f32>(-0.28, 0.82, 0.42));
    let hemi = 0.5 + 0.5 * n2.z;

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
    let fresnel = pow(1.0 - max(dot(n2, v), 0.0), 3.2) * 0.14;

    let hdr = base_lin * (ambient + key_col + fill_col)
        + vec3<f32>(1.0, 0.99, 0.96) * spec_key
        + vec3<f32>(0.68, 0.84, 1.0) * (spec_rim + fresnel);

    let mapped = aces_tonemap(hdr * 1.12);
    return vec4<f32>(mapped, in.color.a);
}
