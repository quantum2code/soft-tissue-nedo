use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use egui_wgpu::ScreenDescriptor;
use glam::Vec3;
use soft_core::{AnatomicalRegion, BakedSoftBody};
use soft_sim::SoftTissueSim;
use wgpu::util::DeviceExt;
use winit::window::Window;

use crate::camera::OrbitCamera;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisMode {
    Skin,
    MeshShaded,
    Wireframe,
    Displacement,
    FasciaSlide,
    Strain,
    Thickness,
    Region,
}

impl VisMode {
    pub const ALL: [Self; 8] = [
        Self::Skin,
        Self::MeshShaded,
        Self::Wireframe,
        Self::Displacement,
        Self::FasciaSlide,
        Self::Strain,
        Self::Thickness,
        Self::Region,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Skin => "Skin",
            Self::MeshShaded => "Mesh Shading (Dark Gloss)",
            Self::Wireframe => "Wireframe Only",
            Self::Displacement => "Displacement (cm)",
            Self::FasciaSlide => "Fascia Slide (cm)",
            Self::Strain => "Strain (Von Mises)",
            Self::Thickness => "Tissue Thickness",
            Self::Region => "Anatomical Region",
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

impl MeshVertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 6]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    eye_pos: [f32; 4],
    /// x = alpha, y = specular_strength, z = shininess, w = rim_strength
    params: [f32; 4],
}

pub struct Renderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    sample_count: u32,
    msaa_view: Option<wgpu::TextureView>,
    depth_view: wgpu::TextureView,

    opaque_pipeline: wgpu::RenderPipeline,
    flat_pipeline: wgpu::RenderPipeline,
    depth_prepass_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    wireframe_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,

    outer_uniform_buf: wgpu::Buffer,
    outer_bind_group: wgpu::BindGroup,
    inner_uniform_buf: wgpu::Buffer,
    inner_bind_group: wgpu::BindGroup,
    wire_outer_uniform_buf: wgpu::Buffer,
    wire_outer_bind_group: wgpu::BindGroup,
    wire_inner_uniform_buf: wgpu::Buffer,
    wire_inner_bind_group: wgpu::BindGroup,
    grid_uniform_buf: wgpu::Buffer,
    grid_bind_group: wgpu::BindGroup,

    outer_vb: wgpu::Buffer,
    outer_ib: wgpu::Buffer,
    outer_index_count: u32,
    outer_wire_ib: wgpu::Buffer,
    outer_wire_index_count: u32,

    inner_vb: wgpu::Buffer,
    inner_ib: wgpu::Buffer,
    inner_index_count: u32,
    inner_wire_ib: wgpu::Buffer,
    inner_wire_index_count: u32,

    grid_vb: wgpu::Buffer,
    grid_ib: wgpu::Buffer,

    // Scratch CPU buffers reused every frame to avoid allocations
    outer_verts_cpu: Vec<MeshVertex>,
    inner_verts_cpu: Vec<MeshVertex>,
    outer_normals_cpu: Vec<Vec3>,
    inner_normals_cpu: Vec<Vec3>,

    pub egui_renderer: egui_wgpu::Renderer,
}

impl Renderer {
    pub fn new(window: Arc<Window>, model: &BakedSoftBody) -> Result<Self> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let surface = instance
            .create_surface(window)
            .context("Failed to create wgpu surface")?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .context("No suitable GPU adapter found")?;

        log::info!("GPU Adapter: {:?}", adapter.get_info());

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("soft_app_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
            },
            None,
        ))
        .context("Failed to request wgpu device")?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let present_mode = if surface_caps
            .present_modes
            .contains(&wgpu::PresentMode::AutoVsync)
        {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        // Pick 4x MSAA if supported by the adapter for both color and depth formats
        let color_flags = adapter.get_texture_format_features(surface_format).flags;
        let depth_flags = adapter
            .get_texture_format_features(wgpu::TextureFormat::Depth32Float)
            .flags;
        let sample_count = if color_flags
            .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && depth_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && color_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
        {
            4
        } else {
            1
        };
        log::info!(
            "Surface format: {:?}, MSAA: {}x",
            surface_format,
            sample_count
        );

        let msaa_view = create_msaa_view(&device, &config, sample_count);
        let depth_view = create_depth_view(&device, width, height, sample_count);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soft_tissue_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_bind_group_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("opaque_mesh_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[MeshVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let flat_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flat_mesh_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[MeshVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_flat"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let depth_prepass_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("depth_prepass_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[MeshVertex::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_wire"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            });

        let wireframe_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wireframe_line_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_wire"),
                buffers: &[MeshVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_wire"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let transparent_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("transparent_mesh_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[MeshVertex::desc()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: Some(wgpu::Face::Back),
                    polygon_mode: wgpu::PolygonMode::Fill,
                    unclipped_depth: false,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview: None,
                cache: None,
            });

        let grid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ground_grid_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_grid"),
                buffers: &[MeshVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_grid"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        let init_uniform = CameraUniform {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            eye_pos: [0.0, 1.0, 3.0, 1.0],
            params: [1.0, 0.25, 36.0, 0.22],
        };

        let make_uniform = |label: &str| {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&init_uniform),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            (buf, bg)
        };

        let (outer_uniform_buf, outer_bind_group) = make_uniform("outer_uniform");
        let (inner_uniform_buf, inner_bind_group) = make_uniform("inner_uniform");
        let (wire_outer_uniform_buf, wire_outer_bind_group) = make_uniform("wire_outer_uniform");
        let (wire_inner_uniform_buf, wire_inner_bind_group) = make_uniform("wire_inner_uniform");
        let (grid_uniform_buf, grid_bind_group) = make_uniform("grid_uniform");

        let n_surf = model.num_surface_verts.max(1);
        let init_verts = vec![
            MeshVertex {
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                color: [0.85, 0.68, 0.56, 1.0],
            };
            n_surf
        ];

        let outer_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("outer_skin_vb"),
            contents: bytemuck::cast_slice(&init_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let inner_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inner_core_vb"),
            contents: bytemuck::cast_slice(&init_verts),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        // Outer triangles index into [num_surface_verts .. 2 * num_surface_verts);
        // rebase them to [0 .. num_surface_verts) to match outer_vb.
        let offset = model.num_surface_verts as u32;
        let outer_indices: Vec<u32> = model
            .outer_triangles
            .iter()
            .flat_map(|tri| {
                [
                    tri[0].saturating_sub(offset),
                    tri[1].saturating_sub(offset),
                    tri[2].saturating_sub(offset),
                ]
            })
            .collect();
        let inner_indices: Vec<u32> = model
            .inner_triangles
            .iter()
            .flat_map(|tri| *tri)
            .collect();

        let outer_wire_indices = build_unique_edge_indices(&outer_indices);
        let inner_wire_indices = build_unique_edge_indices(&inner_indices);

        let outer_wire_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("outer_wire_ib"),
            contents: bytemuck::cast_slice(if outer_wire_indices.is_empty() {
                &[0u32, 0][..]
            } else {
                &outer_wire_indices
            }),
            usage: wgpu::BufferUsages::INDEX,
        });
        let inner_wire_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inner_wire_ib"),
            contents: bytemuck::cast_slice(if inner_wire_indices.is_empty() {
                &[0u32, 0][..]
            } else {
                &inner_wire_indices
            }),
            usage: wgpu::BufferUsages::INDEX,
        });

        let outer_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("outer_skin_ib"),
            contents: bytemuck::cast_slice(if outer_indices.is_empty() {
                &[0u32, 0, 0][..]
            } else {
                &outer_indices
            }),
            usage: wgpu::BufferUsages::INDEX,
        });
        let inner_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inner_core_ib"),
            contents: bytemuck::cast_slice(if inner_indices.is_empty() {
                &[0u32, 0, 0][..]
            } else {
                &inner_indices
            }),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Ground grid quad at y = 0 spanning [-6.5, 6.5]
        let g = 6.5f32;
        let grid_verts = [
            MeshVertex {
                position: [-g, 0.0, -g],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
            },
            MeshVertex {
                position: [g, 0.0, -g],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
            },
            MeshVertex {
                position: [g, 0.0, g],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
            },
            MeshVertex {
                position: [-g, 0.0, g],
                normal: [0.0, 1.0, 0.0],
                color: [1.0; 4],
            },
        ];
        let grid_indices: [u32; 6] = [0, 2, 1, 0, 3, 2];
        let grid_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid_vb"),
            contents: bytemuck::cast_slice(&grid_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let grid_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid_ib"),
            contents: bytemuck::cast_slice(&grid_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

        Ok(Self {
            device,
            queue,
            surface,
            config,
            sample_count,
            msaa_view,
            depth_view,
            opaque_pipeline,
            flat_pipeline,
            depth_prepass_pipeline,
            transparent_pipeline,
            wireframe_pipeline,
            grid_pipeline,
            outer_uniform_buf,
            outer_bind_group,
            inner_uniform_buf,
            inner_bind_group,
            wire_outer_uniform_buf,
            wire_outer_bind_group,
            wire_inner_uniform_buf,
            wire_inner_bind_group,
            grid_uniform_buf,
            grid_bind_group,
            outer_vb,
            outer_ib,
            outer_index_count: outer_indices.len() as u32,
            outer_wire_ib,
            outer_wire_index_count: outer_wire_indices.len() as u32,
            inner_vb,
            inner_ib,
            inner_index_count: inner_indices.len() as u32,
            inner_wire_ib,
            inner_wire_index_count: inner_wire_indices.len() as u32,
            grid_vb,
            grid_ib,
            outer_verts_cpu: init_verts.clone(),
            inner_verts_cpu: init_verts,
            outer_normals_cpu: vec![Vec3::Y; n_surf],
            inner_normals_cpu: vec![Vec3::Y; n_surf],
            egui_renderer,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.msaa_view = create_msaa_view(&self.device, &self.config, self.sample_count);
        self.depth_view = create_depth_view(&self.device, width, height, self.sample_count);
    }

    /// Recompute smooth per-vertex normals and visualization colors for both
    /// the outer skin and inner kinematic core, then upload to GPU buffers.
    pub fn update_meshes(&mut self, sim: &SoftTissueSim, vis_mode: VisMode, xray: bool) {
        self.update_meshes_from_slices(
            sim.model(),
            sim.positions(),
            sim.displacements(),
            sim.slide_distances(),
            sim.vertex_strains(),
            vis_mode,
            xray,
        );
    }

    /// Upload arbitrary position/displacement/slide/strain buffers (e.g. from a cached sim frame).
    #[allow(clippy::too_many_arguments)]
    pub fn update_meshes_from_slices(
        &mut self,
        model: &BakedSoftBody,
        positions: &[[f32; 3]],
        displacements: &[f32],
        slides: &[f32],
        strains: &[f32],
        vis_mode: VisMode,
        xray: bool,
    ) {
        let n = model.num_surface_verts;
        if n == 0 {
            return;
        }

        // 1. Recompute smooth normals for outer skin
        self.outer_normals_cpu.fill(Vec3::ZERO);
        for tri in &model.outer_triangles {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                let p0 = Vec3::from_array(positions[i0]);
                let p1 = Vec3::from_array(positions[i1]);
                let p2 = Vec3::from_array(positions[i2]);
                let fn_vec = (p1 - p0).cross(p2 - p0);
                let l0 = i0 - n;
                let l1 = i1 - n;
                let l2 = i2 - n;
                if l0 < n && l1 < n && l2 < n {
                    self.outer_normals_cpu[l0] += fn_vec;
                    self.outer_normals_cpu[l1] += fn_vec;
                    self.outer_normals_cpu[l2] += fn_vec;
                }
            }
        }

        // Fill outer skin vertices
        for i in 0..n {
            let v = n + i;
            let pos = positions[v];
            let norm = self.outer_normals_cpu[i].normalize_or(Vec3::Y);
            let rgb = match vis_mode {
                VisMode::Skin => {
                    // Realistic warm skin tone with subtle thickness-driven warmth
                    let thick_t = (model.surface_thickness[i] / 0.06).clamp(0.0, 1.0);
                    [
                        0.84 + 0.05 * thick_t,
                        0.66 - 0.02 * thick_t,
                        0.55 - 0.03 * thick_t,
                    ]
                }
                VisMode::MeshShaded => {
                    // Dark glossy obsidian-charcoal studio sculpt (cooler graphite on pinned)
                    if model.is_pinned[v] {
                        [0.13, 0.15, 0.19]
                    } else {
                        [0.19, 0.21, 0.24]
                    }
                }
                VisMode::Wireframe => [0.76, 0.84, 0.92],
                VisMode::Displacement => {
                    // Displacement in cm, mapped [0, 3.5 cm] -> blue..cyan..yellow..red
                    let disp_cm = displacements.get(v).copied().unwrap_or(0.0) * 100.0;
                    heatmap_color((disp_cm / 3.5).clamp(0.0, 1.0))
                }
                VisMode::FasciaSlide => {
                    // Inner superficial-fascia tangential glide in cm, mapped [0, 2.5 cm]
                    let slide_cm = slides.get(v).copied().unwrap_or(0.0) * 100.0;
                    heatmap_color((slide_cm / 2.5).clamp(0.0, 1.0))
                }
                VisMode::Strain => {
                    // Von Mises strain mapped [0, 0.35]
                    let s = strains.get(v).copied().unwrap_or(0.0);
                    heatmap_color((s / 0.35).clamp(0.0, 1.0))
                }
                VisMode::Thickness => {
                    // Tissue thickness in cm, mapped [0, 7.0 cm]
                    let thick_cm = model.surface_thickness[i] * 100.0;
                    thickness_color((thick_cm / 7.0).clamp(0.0, 1.0))
                }
                VisMode::Region => region_color(model.surface_regions[i]),
            };

            self.outer_verts_cpu[i] = MeshVertex {
                position: pos,
                normal: norm.to_array(),
                color: [rgb[0], rgb[1], rgb[2], 1.0],
            };
        }
        self.queue
            .write_buffer(&self.outer_vb, 0, bytemuck::cast_slice(&self.outer_verts_cpu));

        // 2. Recompute smooth normals for inner core (needed in X-ray mode)
        if xray {
            self.inner_normals_cpu.fill(Vec3::ZERO);
            for tri in &model.inner_triangles {
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                if i0 < n && i1 < n && i2 < n {
                    let p0 = Vec3::from_array(positions[i0]);
                    let p1 = Vec3::from_array(positions[i1]);
                    let p2 = Vec3::from_array(positions[i2]);
                    let fn_vec = (p1 - p0).cross(p2 - p0);
                    self.inner_normals_cpu[i0] += fn_vec;
                    self.inner_normals_cpu[i1] += fn_vec;
                    self.inner_normals_cpu[i2] += fn_vec;
                }
            }

            for i in 0..n {
                let norm = self.inner_normals_cpu[i].normalize_or(Vec3::Y);
                self.inner_verts_cpu[i] = MeshVertex {
                    position: positions[i],
                    normal: norm.to_array(),
                    // Cool anatomical steel-blue so the kinematic core pops clearly inside the outer skin
                    color: [0.30, 0.52, 0.78, 1.0],
                };
            }
            self.queue.write_buffer(
                &self.inner_vb,
                0,
                bytemuck::cast_slice(&self.inner_verts_cpu),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        camera: &OrbitCamera,
        vis_mode: VisMode,
        wireframe_overlay: bool,
        xray: bool,
        xray_alpha: f32,
        paint_jobs: &[egui::ClippedPrimitive],
        textures_delta: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) -> Result<()> {
        let output = match self.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.resize(self.config.width, self.config.height);
                return Ok(());
            }
            Err(wgpu::SurfaceError::Timeout) => {
                log::warn!("Surface acquire timeout");
                return Ok(());
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                anyhow::bail!("GPU out of memory");
            }
        };

        let swapchain_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let vp = camera.view_proj(aspect).to_cols_array_2d();
        let eye = camera.eye();
        let eye_pos = [eye.x, eye.y, eye.z, 1.0];

        // Update uniform buffers
        let grid_u = CameraUniform {
            view_proj: vp,
            eye_pos,
            params: [1.0, 0.0, 1.0, 0.0],
        };
        self.queue
            .write_buffer(&self.grid_uniform_buf, 0, bytemuck::bytes_of(&grid_u));

        let inner_u = CameraUniform {
            view_proj: vp,
            eye_pos,
            params: [1.0, 0.35, 48.0, 0.25],
        };
        self.queue
            .write_buffer(&self.inner_uniform_buf, 0, bytemuck::bytes_of(&inner_u));

        let outer_u = CameraUniform {
            view_proj: vp,
            eye_pos,
            params: if xray {
                [xray_alpha.clamp(0.08, 0.95), 0.22, 32.0, 0.45]
            } else if vis_mode == VisMode::MeshShaded {
                [1.0, 0.68, 72.0, 0.42]
            } else {
                [1.0, 0.20, 34.0, 0.18]
            },
        };
        self.queue
            .write_buffer(&self.outer_uniform_buf, 0, bytemuck::bytes_of(&outer_u));

        let wire_outer_u = CameraUniform {
            view_proj: vp,
            eye_pos,
            params: if vis_mode == VisMode::Wireframe {
                [0.74, 0.88, 0.98, 1.0]
            } else if vis_mode == VisMode::MeshShaded {
                [0.52, 0.62, 0.74, 1.0]
            } else {
                [0.10, 0.12, 0.16, 1.0]
            },
        };
        self.queue.write_buffer(
            &self.wire_outer_uniform_buf,
            0,
            bytemuck::bytes_of(&wire_outer_u),
        );

        let wire_inner_u = CameraUniform {
            view_proj: vp,
            eye_pos,
            params: [0.35, 0.62, 0.95, 0.55],
        };
        self.queue.write_buffer(
            &self.wire_inner_uniform_buf,
            0,
            bytemuck::bytes_of(&wire_inner_u),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_encoder"),
            });

        // 1. 3D Scene Pass (MSAA if available, resolving to swapchain_view)
        {
            let (color_view, resolve_target) = match &self.msaa_view {
                Some(msaa) => (msaa, Some(&swapchain_view)),
                None => (&swapchain_view, None),
            };

            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene_3d_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.075,
                            g: 0.085,
                            b: 0.105,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // Ground grid plane at y = 0
            rpass.set_pipeline(&self.grid_pipeline);
            rpass.set_bind_group(0, &self.grid_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.grid_vb.slice(..));
            rpass.set_index_buffer(self.grid_ib.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..6, 0, 0..1);

            let shaded_pipeline = if vis_mode == VisMode::MeshShaded {
                &self.flat_pipeline
            } else {
                &self.opaque_pipeline
            };

            if vis_mode == VisMode::Wireframe {
                if xray && self.inner_wire_index_count > 0 {
                    // Depth pre-pass on inner core so inner wireframe has zero back-face overdraw
                    if self.inner_index_count > 0 {
                        rpass.set_pipeline(&self.depth_prepass_pipeline);
                        rpass.set_bind_group(0, &self.inner_bind_group, &[]);
                        rpass.set_vertex_buffer(0, self.inner_vb.slice(..));
                        rpass.set_index_buffer(self.inner_ib.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..self.inner_index_count, 0, 0..1);
                    }
                    rpass.set_pipeline(&self.wireframe_pipeline);
                    rpass.set_bind_group(0, &self.wire_inner_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.inner_vb.slice(..));
                    rpass.set_index_buffer(self.inner_wire_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.inner_wire_index_count, 0, 0..1);
                } else if self.outer_index_count > 0 {
                    // Depth pre-pass on outer mesh for clean hidden-line wireframe (zero overdraw)
                    rpass.set_pipeline(&self.depth_prepass_pipeline);
                    rpass.set_bind_group(0, &self.outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_index_count, 0, 0..1);
                }
                if self.outer_wire_index_count > 0 {
                    rpass.set_pipeline(&self.wireframe_pipeline);
                    rpass.set_bind_group(0, &self.wire_outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_wire_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_wire_index_count, 0, 0..1);
                }
            } else if xray {
                // Draw opaque inner kinematic core first
                if self.inner_index_count > 0 {
                    rpass.set_pipeline(shaded_pipeline);
                    rpass.set_bind_group(0, &self.inner_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.inner_vb.slice(..));
                    rpass.set_index_buffer(self.inner_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.inner_index_count, 0, 0..1);
                }
                // Then draw semi-transparent outer skin on top
                if self.outer_index_count > 0 {
                    rpass.set_pipeline(&self.transparent_pipeline);
                    rpass.set_bind_group(0, &self.outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_index_count, 0, 0..1);
                }
                if wireframe_overlay && self.outer_wire_index_count > 0 {
                    if self.outer_index_count > 0 {
                        rpass.set_pipeline(&self.depth_prepass_pipeline);
                        rpass.set_bind_group(0, &self.outer_bind_group, &[]);
                        rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                        rpass.set_index_buffer(self.outer_ib.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..self.outer_index_count, 0, 0..1);
                    }
                    rpass.set_pipeline(&self.wireframe_pipeline);
                    rpass.set_bind_group(0, &self.wire_outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_wire_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_wire_index_count, 0, 0..1);
                }
            } else {
                // Opaque outer skin (smooth or flat mesh shading)
                if self.outer_index_count > 0 {
                    rpass.set_pipeline(shaded_pipeline);
                    rpass.set_bind_group(0, &self.outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_index_count, 0, 0..1);
                }
                if wireframe_overlay && self.outer_wire_index_count > 0 {
                    rpass.set_pipeline(&self.wireframe_pipeline);
                    rpass.set_bind_group(0, &self.wire_outer_bind_group, &[]);
                    rpass.set_vertex_buffer(0, self.outer_vb.slice(..));
                    rpass.set_index_buffer(self.outer_wire_ib.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..self.outer_wire_index_count, 0, 0..1);
                }
            }
        }

        // 2. egui UI Overlay Pass (sample_count = 1 directly onto swapchain_view)
        let screen_descriptor = ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point,
        };

        for (id, image_delta) in &textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }

        let user_cmd_buffers = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            paint_jobs,
            &screen_descriptor,
        );

        {
            let mut rpass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui_overlay_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &swapchain_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                })
                .forget_lifetime();

            self.egui_renderer
                .render(&mut rpass, paint_jobs, &screen_descriptor);
        }

        let mut all_cmds = Vec::with_capacity(user_cmd_buffers.len() + 1);
        all_cmds.extend(user_cmd_buffers);
        all_cmds.push(encoder.finish());
        self.queue.submit(all_cmds);

        output.present();

        for id in &textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        Ok(())
    }
}

fn create_msaa_view(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
    sample_count: u32,
) -> Option<wgpu::TextureView> {
    if sample_count <= 1 {
        return None;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("msaa_color_target"),
        size: wgpu::Extent3d {
            width: config.width.max(1),
            height: config.height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    Some(tex.create_view(&wgpu::TextureViewDescriptor::default()))
}

fn create_depth_view(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth_texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

/// Blue -> Cyan -> Green/Yellow -> Red heatmap for displacement and strain.
pub fn heatmap_color(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t / 0.25;
        [0.10 * (1.0 - u), 0.25 + 0.65 * u, 0.78 + 0.17 * u]
    } else if t < 0.55 {
        let u = (t - 0.25) / 0.30;
        [0.15 + 0.78 * u, 0.90 + 0.04 * u, 0.95 * (1.0 - u) + 0.15 * u]
    } else if t < 0.80 {
        let u = (t - 0.55) / 0.25;
        [0.93 + 0.06 * u, 0.94 - 0.52 * u, 0.15 * (1.0 - u)]
    } else {
        let u = (t - 0.80) / 0.20;
        [0.99 - 0.15 * u, 0.42 - 0.34 * u, 0.05 * u]
    }
}

/// Deep navy -> teal -> warm gold -> coral for anatomical tissue thickness.
pub fn thickness_color(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.33 {
        let u = t / 0.33;
        [0.14 + 0.04 * u, 0.18 + 0.44 * u, 0.36 + 0.28 * u]
    } else if t < 0.67 {
        let u = (t - 0.33) / 0.34;
        [0.18 + 0.76 * u, 0.62 + 0.24 * u, 0.64 - 0.42 * u]
    } else {
        let u = (t - 0.67) / 0.33;
        [0.94 + 0.02 * u, 0.86 - 0.50 * u, 0.22 + 0.05 * u]
    }
}

/// Color-coded Kim et al. anatomical regions.
pub fn region_color(region: AnatomicalRegion) -> [f32; 3] {
    match region {
        AnatomicalRegion::Abdomen => [0.95, 0.38, 0.34],  // coral red (softest)
        AnatomicalRegion::Chest => [0.96, 0.62, 0.26],    // warm orange
        AnatomicalRegion::HipGlute => [0.92, 0.82, 0.28], // golden yellow
        AnatomicalRegion::Thigh => [0.44, 0.82, 0.42],    // soft green
        AnatomicalRegion::UpperArm => [0.28, 0.78, 0.76], // teal
        AnatomicalRegion::Forearm => [0.34, 0.58, 0.90],  // sky blue
        AnatomicalRegion::Shin => [0.48, 0.44, 0.88],     // indigo
        AnatomicalRegion::HeadNeck => [0.76, 0.52, 0.84], // lavender
        AnatomicalRegion::HandFoot => [0.64, 0.68, 0.74], // cool gray
        AnatomicalRegion::Other => [0.50, 0.52, 0.56],    // slate
    }
}

fn build_unique_edge_indices(tri_indices: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::with_capacity(tri_indices.len());
    let mut edges = Vec::with_capacity(tri_indices.len());
    for tri in tri_indices.chunks_exact(3) {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            if seen.insert(key) {
                edges.push(a);
                edges.push(b);
            }
        }
    }
    edges
}
