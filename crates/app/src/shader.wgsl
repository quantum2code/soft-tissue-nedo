struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    // x = alpha multiplier, y = specular strength, z = shininess, w = rim strength
    params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.world_pos = in.position;
    out.world_normal = in.normal;
    out.color = in.color;
    out.clip_position = camera.view_proj * vec4<f32>(in.position, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }

    let v = normalize(camera.eye_pos.xyz - in.world_pos);
    let base_color = in.color.rgb;
    let alpha = clamp(in.color.a * camera.params.x, 0.0, 1.0);
    let spec_strength = camera.params.y;
    let shininess = camera.params.z;
    let rim_strength = camera.params.w;

    // Hemisphere ambient (cool studio sky + warm subtle floor bounce)
    let sky_color = vec3<f32>(0.34, 0.38, 0.46);
    let ground_color = vec3<f32>(0.18, 0.16, 0.15);
    let hemi = mix(ground_color, sky_color, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    var color = base_color * hemi * 0.65;

    // 1. Studio Key Light (warm white, upper front-right)
    let key_dir = normalize(vec3<f32>(0.55, 0.78, 0.62));
    let key_col = vec3<f32>(1.05, 0.99, 0.94);
    let key_ndotl = max(dot(n, key_dir), 0.0);
    // Soft wrap lighting for organic skin appearance
    let key_wrap = max((dot(n, key_dir) + 0.18) / 1.18, 0.0);
    let key_half = normalize(key_dir + v);
    let key_spec = pow(max(dot(n, key_half), 0.0), shininess) * spec_strength * step(0.0, key_ndotl);
    color += base_color * key_col * key_wrap * 0.88 + key_col * key_spec;

    // 2. Studio Fill Light (cool soft, left)
    let fill_dir = normalize(vec3<f32>(-0.78, 0.32, 0.42));
    let fill_col = vec3<f32>(0.52, 0.62, 0.78);
    let fill_wrap = max((dot(n, fill_dir) + 0.25) / 1.25, 0.0);
    color += base_color * fill_col * fill_wrap * 0.36;

    // 3. Studio Rim / Back Light (crisp silhouette separation)
    let rim_dir = normalize(vec3<f32>(-0.22, 0.60, -0.88));
    let rim_col = vec3<f32>(0.85, 0.90, 1.00);
    let rim_ndotl = max(dot(n, rim_dir), 0.0);
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    color += base_color * rim_col * rim_ndotl * 0.28 + rim_col * fresnel * rim_strength;

    // Subtle ground contact occlusion near y = 0
    let ground_ao = mix(0.76, 1.0, smoothstep(0.0, 0.25, in.world_pos.y));
    color *= ground_ao;

    // Soft Filmic/Reinhard tone-map clamp to keep highlights clean
    color = color / (color + vec3<f32>(0.22)) * 1.18;

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

// ---------------------------------------------------------------------------
// Flat-faceted CAD / clay mesh shading (per-triangle screen-space derivative normal)
// ---------------------------------------------------------------------------

@fragment
fn fs_flat(in: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    var n = normalize(cross(dpdx(in.world_pos), dpdy(in.world_pos)));
    if (!front_facing) {
        n = -n;
    }

    let v = normalize(camera.eye_pos.xyz - in.world_pos);
    let base_color = in.color.rgb;
    let alpha = clamp(in.color.a * camera.params.x, 0.0, 1.0);
    let spec_strength = camera.params.y;
    let shininess = camera.params.z;
    let rim_strength = camera.params.w;

    let sky_color = vec3<f32>(0.36, 0.40, 0.48);
    let ground_color = vec3<f32>(0.16, 0.17, 0.20);
    let hemi = mix(ground_color, sky_color, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    var color = base_color * hemi * 0.62;

    let key_dir = normalize(vec3<f32>(0.55, 0.78, 0.62));
    let key_col = vec3<f32>(1.05, 1.02, 0.98);
    let key_ndotl = max(dot(n, key_dir), 0.0);
    let key_half = normalize(key_dir + v);
    let key_spec = pow(max(dot(n, key_half), 0.0), shininess) * spec_strength * step(0.0, key_ndotl);
    color += base_color * key_col * key_ndotl * 0.92 + key_col * key_spec;

    let fill_dir = normalize(vec3<f32>(-0.78, 0.32, 0.42));
    let fill_col = vec3<f32>(0.54, 0.66, 0.84);
    let fill_ndotl = max(dot(n, fill_dir), 0.0);
    let fill_half = normalize(fill_dir + v);
    let fill_spec = pow(max(dot(n, fill_half), 0.0), shininess * 0.75) * spec_strength * 0.42 * step(0.0, fill_ndotl);
    color += base_color * fill_col * fill_ndotl * 0.44 + fill_col * fill_spec;

    let rim_dir = normalize(vec3<f32>(-0.22, 0.60, -0.88));
    let rim_col = vec3<f32>(0.86, 0.92, 1.00);
    let rim_ndotl = max(dot(n, rim_dir), 0.0);
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.2);
    color += base_color * rim_col * rim_ndotl * 0.30 + rim_col * fresnel * rim_strength;

    let ground_ao = mix(0.76, 1.0, smoothstep(0.0, 0.25, in.world_pos.y));
    color *= ground_ao;
    color = color / (color + vec3<f32>(0.22)) * 1.18;

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

// ---------------------------------------------------------------------------
// Wireframe LineList pass (slight clip-space Z bias to prevent z-fighting)
// ---------------------------------------------------------------------------

@vertex
fn vs_wire(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.world_pos = in.position;
    out.world_normal = in.normal;
    out.color = in.color;
    var clip = camera.view_proj * vec4<f32>(in.position, 1.0);
    // Pull slightly toward camera in NDC depth to avoid z-fighting with shaded triangles
    clip.z -= 0.00018 * clip.w;
    out.clip_position = clip;
    return out;
}

@fragment
fn fs_wire(_in: VertexOutput) -> @location(0) vec4<f32> {
    // camera.params holds RGBA wireframe color directly
    return camera.params;
}

// ---------------------------------------------------------------------------
// Procedural anti-aliased ground grid at y = 0
// ---------------------------------------------------------------------------

struct GridVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_grid(in: VertexInput) -> GridVertexOutput {
    var out: GridVertexOutput;
    out.world_pos = in.position;
    out.clip_position = camera.view_proj * vec4<f32>(in.position, 1.0);
    return out;
}

fn grid_line(coord: vec2<f32>, scale: f32) -> f32 {
    let p = coord * scale;
    let deriv = fwidth(p);
    let grid = abs(fract(p - 0.5) - 0.5) / max(deriv, vec2<f32>(1e-4));
    let line = min(grid.x, grid.y);
    return 1.0 - clamp(line, 0.0, 1.0);
}

@fragment
fn fs_grid(in: GridVertexOutput) -> @location(0) vec4<f32> {
    let xz = in.world_pos.xz;
    let dist = length(xz);
    let fade = 1.0 - smoothstep(2.2, 6.2, dist);
    if (fade <= 0.001) {
        discard;
    }

    let minor = grid_line(xz, 4.0) * 0.24; // 0.25 m
    let major = grid_line(xz, 1.0) * 0.55; // 1.0 m

    // Highlight X (red) and Z (blue) axes
    let fw = max(fwidth(xz), vec2<f32>(1e-4));
    let axis_x = (1.0 - clamp(abs(xz.y) / (fw.y * 1.5), 0.0, 1.0)) * 0.65;
    let axis_z = (1.0 - clamp(abs(xz.x) / (fw.x * 1.5), 0.0, 1.0)) * 0.65;

    let base_floor = vec3<f32>(0.11, 0.12, 0.15);
    let line_col = vec3<f32>(0.42, 0.46, 0.54);
    var col = mix(base_floor, line_col, clamp(minor + major, 0.0, 1.0));
    col = mix(col, vec3<f32>(0.78, 0.26, 0.28), axis_x);
    col = mix(col, vec3<f32>(0.26, 0.48, 0.84), axis_z);

    let alpha = clamp((0.32 + minor + major + max(axis_x, axis_z)) * fade, 0.0, 0.88);
    return vec4<f32>(col, alpha);
}
