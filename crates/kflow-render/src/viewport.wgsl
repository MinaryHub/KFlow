// Scientific 3D Studio Viewport Shader for KFlow (Lit CAD/CHT meshes, Colormap Slices, Streamlines & Wireframes)

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    light_dir: vec4<f32>,
    bg_top: vec4<f32>,
    bg_bottom: vec4<f32>,
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;

struct MeshVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) mode: u32, // 0: lit studio surface, 1: unlit/emissive line/particle, 2: slice plane with contour
}

struct MeshVertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) mode: u32,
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
    // Subtle vertical studio gradient
    let t = clamp(frag.y / 900.0, 0.0, 1.0);
    return mix(cam.bg_top, cam.bg_bottom, t);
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
    if in.mode == 1u {
        return in.color;
    }

    if in.mode == 2u {
        // Slice plane: add subtle crisp iso-contour lines over `uv.x` normalized scalar `[0..1]`
        let s = clamp(in.uv.x, 0.0, 1.0);
        let bands = s * 12.0;
        let dist_to_line = abs(fract(bands + 0.5) - 0.5);
        let fw = max(fwidth(bands), 0.015);
        let line_mask = 1.0 - smoothstep(0.0, fw * 1.35, dist_to_line);
        let rgb = mix(in.color.rgb, in.color.rgb * 0.62 + vec3<f32>(0.08), line_mask * 0.45);
        return vec4<f32>(rgb, in.color.a);
    }

    // 3-point + hemisphere studio lighting
    let n = normalize(in.normal);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let n2 = select(-n, n, dot(n, v) >= -0.05);

    let key_dir = normalize(vec3<f32>(0.52, -0.64, 0.78));
    let fill_dir = normalize(vec3<f32>(-0.70, 0.45, 0.35));
    let hemi = 0.5 + 0.5 * n2.z;

    let diff_key = max(dot(n2, key_dir), 0.0);
    let diff_fill = max(dot(n2, fill_dir), 0.0);
    let ambient = mix(0.24, 0.42, hemi);

    let h = normalize(key_dir + v);
    let spec = pow(max(dot(n2, h), 0.0), 36.0) * 0.22;
    let fresnel = pow(1.0 - max(dot(n2, v), 0.0), 3.0) * 0.10;

    let lit = in.color.rgb * (ambient + 0.62 * diff_key + 0.24 * diff_fill) + vec3<f32>(spec + fresnel);
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), in.color.a);
}
