#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import math

import torch
from torch.nn import functional as F
from diff_gaussian_rasterization_df import GaussianRasterizationSettings, GaussianRasterizer
from utils.sh_utils import eval_sh
from utils.sh_utils import RGB2SH, SH2RGB, RGB2YUV, YUV2RGB


def render(viewpoint_camera, pc, pipe, bg_color : torch.Tensor, timestamp=None, scaling_modifier=1.0, override_color=None, subpixel_offset=None, mode=0, training=False, near=0.2, far=100.0):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    timestamp = timestamp if timestamp is not None else viewpoint_camera.timestamp
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz_at_t(timestamp, mode=mode), dtype=pc._xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass
        
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if subpixel_offset is None:
        subpixel_offset = torch.zeros((int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2), dtype=torch.float32, device="cuda")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=pc.kernel_size,
        subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        min_depth=near,
        max_depth=far,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz_at_t(timestamp, mode=mode, training=training)
    means2D = screenspace_points

    if pc.net_enabled:
        cont_feature = pc.mlp_cont(pc.contract_to_unisphere(pc.get_xyz.detach(), pc._aabb))
        if pc.vq_enabled:
            local_feat = pc.get_svq_local_feat
            features_dc_base = pc.get_svq_features_dc_base
            scaling_base = pc.get_svq_scaling_base
        else:
            local_feat = pc._local_feat
            features_dc_base = pc.get_features_dc_base
            scaling_base = pc.get_scaling_base
        hybrid_feature = torch.cat([cont_feature, local_feat], dim=-1)
        static_opacity = pc.opacity_activation(pc.mlp_opacity(hybrid_feature).float() + pc._opacity_init)
        
        scale_residual = pc.mlp_scale(hybrid_feature).float()
        scale_residual = torch.tanh(scale_residual) * 3
        scale_residual = scale_residual - scale_residual.mean(dim=1, keepdim=True)
        static_scale = pc.scaling_activation(scale_residual + scaling_base)
        
        static_rotation = pc.rotation_activation(pc.mlp_rotation(hybrid_feature).float() + pc._rotation_init)

        dc_residual = pc.mlp_dc(hybrid_feature).float()
        yuv = torch.cat([features_dc_base, dc_residual], dim=-1)
        static_dc = RGB2SH(YUV2RGB(yuv)).reshape(-1, 1, 3)
        static_rest = pc.mlp_rest(hybrid_feature).reshape(-1, pc.max_sh_rest, 3).float()
        static_sh = torch.cat([static_dc, static_rest], dim=1)

        has_dynamic = mode == 0 and pc._xyz_motion.shape[0] > 0

        if has_dynamic:
            opacity = torch.cat([static_opacity, pc.get_motion_opacity_at_t(timestamp, training=training)], dim=0)
            scales = torch.cat([static_scale, pc.get_motion_scaling], dim=0)
            rotations = torch.cat([static_rotation, pc.rotation_activation(pc.get_dynamic_rotation_at_t(timestamp))], dim=0)
            shs = torch.cat([static_sh, pc.get_features(mode=2)], dim=0)
        else:
            opacity = static_opacity
            scales = static_scale
            rotations = static_rotation
            shs = static_sh
    else:
        opacity = pc.get_opacity_at_t(timestamp, mode=mode, training=training)
        scales = pc.get_scaling(mode=mode)
        rotations = pc.rotation_activation(pc.get_rotation_at_t(timestamp, mode=mode))
        shs = pc.get_features(mode=mode)
    
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.covariance_activation(scales, scaling_modifier, rotations).contiguous()
        scales = None
        rotations = None
    colors_precomp = None
    if override_color is not None:
        colors_precomp = override_color
        shs = None
    elif pipe.convert_SHs_python:
        shs_view = shs.transpose(1, 2).reshape(-1, 3, (pc.max_sh_degree + 1) ** 2)
        direction = means3D - viewpoint_camera.camera_center
        direction = direction / direction.norm(dim=1, keepdim=True).clamp_min(1e-8)
        colors_precomp = torch.clamp_min(eval_sh(pc.active_sh_degree, shs_view, direction) + 0.5, 0.0)
        shs = None
    
    flow = torch.zeros_like(means3D, requires_grad=True) + 0
    try:
        flow.retain_grad()
    except:
        pass

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii, rendered_depth, out_flow, acc, idxs = rasterizer(
        means3D = means3D,
        means2D = means2D,
        dir3D = flow,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    torch.cuda.synchronize()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {
            "render": rendered_image,
            "depth": rendered_depth,
            "opticalflow": out_flow,
            "acc": acc,
            "viewspace_points": screenspace_points,
            "viewspace_l1points": flow,
            "dominent_idxs": idxs,
            "visibility_filter" : radii > 0,
            "radii": radii
            }
