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
import os
from os import makedirs
import json
import time

import torch
import torchvision
from tqdm import tqdm
from skimage.metrics import structural_similarity as sk_ssim
from lpipsPyTorch import LPIPS

from scene import Scene
from gaussian_renderer import render
# from gaussian_renderer.faster import render
from utils.general_utils import safe_state
from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from scene.c_gaussian_model import CGaussianModel as GaussianModel
from utils.loss_utils import ssim
import numpy as np


def render_set(model_path, iteration, scene, gaussians, pipeline, background, alex_lpips, vgg_lpips, near=0.2, far=100.0, save_img=False):
    render_path = os.path.join(model_path, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, "ours_{}".format(iteration), "gt")

    if save_img:
        makedirs(gts_path, exist_ok=True)
        makedirs(render_path, exist_ok=True)

    viewpoint_stack, images = scene.getTestCameras(return_as='generator', shuffle=False)
    viewpoint_stack = viewpoint_stack.copy()
    if not viewpoint_stack:
        raise RuntimeError("No test cameras are available for rendering")

    count = 0
    psnr_sum = 0

    psnrs = []
    ssims = []
    skssims = []
    skssims2 = []
    lpipss = []
    lpipssvggs = []
    image_names = []
    t_list = []

    for idx, cam in enumerate(tqdm(viewpoint_stack, desc="Rendering test progress")):
        gt = next(images).cuda()

        torch.cuda.synchronize(); t0 = time.time()
        rendering = render(cam, gaussians, pipeline, background, near=near, far=far)["render"]
        torch.cuda.synchronize(); t1 = time.time()

        img_name = cam.image_name
        t_list.append(t1-t0)

        if save_img:
            torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
            torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        psnrs.append(psnr(rendering.unsqueeze(0), gt.unsqueeze(0)))
        ssims.append(ssim(rendering.unsqueeze(0), gt.unsqueeze(0)))
        skssims.append(sk_ssim(rendering.detach().cpu().numpy(), gt.detach().cpu().numpy(), data_range=1, multichannel=True, channel_axis=0))
        skssims2.append(sk_ssim(rendering.detach().cpu().numpy(), gt.detach().cpu().numpy(), data_range=2, multichannel=True, channel_axis=0))
        lpipss.append(alex_lpips(rendering.unsqueeze(0), gt.unsqueeze(0)))
        lpipssvggs.append(vgg_lpips(rendering.unsqueeze(0), gt.unsqueeze(0)))

        image_names.append(img_name)
        psnr_sum += psnrs[-1].mean().detach().item()
        count += 1

    t = np.array(t_list[5:])
    fps = 1.0 / t.mean()
    print(f'Test FPS: \033[1;35m{fps:.5f}\033[0m')
    fps_txt = os.path.join(model_path, "ours_{}".format(iteration), "fps.txt")
    makedirs(os.path.dirname(fps_txt), exist_ok=True)
    with open(fps_txt, 'w') as f:
        f.write(str(fps))

    mean_results = {
        "SSIM": torch.tensor(ssims).mean().item(),
        "SKSSIM": torch.tensor(skssims).mean().item(),
        "SKSSIM2": torch.tensor(skssims2).mean().item(),
        "PSNR": torch.tensor(psnrs).mean().item(),
        "LPIPS": torch.tensor(lpipss).mean().item(),
        "LPIPSVGG": torch.tensor(lpipssvggs).mean().item(),
        "FPS": fps,
        }

    with open(model_path + "/" + "mean_metrics.json", 'w') as fp:
        json.dump(mean_results, fp, indent=True)

    per_view_results = {
        "SSIM": {name: ssim for ssim, name in zip(torch.tensor(ssims).tolist(), image_names)},
        "SKSSIM": {name: ssim for ssim, name in zip(torch.tensor(skssims).tolist(), image_names)},
        "SKSSIM2": {name: ssim for ssim, name in zip(torch.tensor(skssims2).tolist(), image_names)},
        "PSNR": {name: psnr for psnr, name in zip(torch.tensor(psnrs).tolist(), image_names)},
        "LPIPS": {name: lp for lp, name in zip(torch.tensor(lpipss).tolist(), image_names)},
        "LPIPSVGG": {name: lpipssvgg for lpipssvgg, name in zip(torch.tensor(lpipssvggs).tolist(), image_names)},
        }

    with open(model_path + "/" + "all_metrics.json", 'w') as fp:
        json.dump(per_view_results, fp, indent=True)

    print("Set test, PSNR: ", psnr_sum / count, ", Count: ", count)


def render_sets(dataset : ModelParams, iteration : int, opt : OptimizationParams, pipeline : PipelineParams, skip_test : bool, save_img : bool, use_ply):
    with torch.no_grad():
        gaussians = GaussianModel(
            dataset.sh_degree,
            dataset.duration,
            dataset.time_interval,
            dataset.time_pad,
            interp_type=dataset.interp_type,
            rot_interp_type=dataset.rot_interp_type,
            time_pad_type=dataset.time_pad_type,
            var_pad=dataset.var_pad,
            kernel_size=dataset.kernel_size,
            local_feat_dim=dataset.local_feat_dim,
        )
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, opt=opt, decode=not use_ply)

        bg_color = [1,1,1]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        alex_lpips = LPIPS(net_type="alex").cuda().eval()
        vgg_lpips = LPIPS(net_type="vgg").cuda().eval()

        if not skip_test:
            render_set(
                dataset.model_path, scene.loaded_iter, scene, gaussians, pipeline,
                background, alex_lpips, vgg_lpips, near=dataset.near,
                far=dataset.far, save_img=save_img,
            )


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    opt = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--save_img", action="store_true")
    parser.add_argument("--use_ply", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    # args.start_timestamp = 0
    # args.end_timestamp = 300

    render_sets(model.extract(args), args.iteration, opt.extract(args), pipeline.extract(args), args.skip_test, args.save_img, args.use_ply)