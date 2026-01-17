# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# gradio demo
# --------------------------------------------------------
import argparse
import math
import builtins
import datetime
import gradio
import os
import torch
import numpy as np
import functools
import trimesh
import copy
from scipy.spatial.transform import Rotation
import tempfile
from dust3r.model import AsymmetricCroCo3DStereo

from dust3r.inference import inference
from dust3r.image_pairs import make_pairs
from dust3r.utils.image import load_images, rgb
from dust3r.utils.device import to_numpy
from dust3r.viz import add_scene_cam, CAM_COLORS, OPENGL, pts3d_to_trimesh, cat_meshes
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

import matplotlib.pyplot as pl
pl.ion()

torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12


TRANSLATIONS = {
    "en": {
        "title": "DUSt3R Demo",
        "language": "Language",
        "run_button": "Run",
        "gallery_label": "rgb,depth,confidence",

        "settings_title": "Settings",
        "global_alignment_title": "Global Alignment Settings",
        "scenegraph_title": "Scene Graph Settings",
        "postprocessing_title": "Post-processing & Export Settings",

        "schedule": "Schedule",
        "schedule_info": "Learning rate schedule for global alignment optimization.",
        "num_iterations": "Num Iterations",
        "num_iterations_info": "Number of optimization iterations for global alignment.",
        "batch_size": "Batch Size",
        "batch_size_info": "Number of image pairs to process at once. Decrease if you run out of memory.",
        "learning_rate": "Learning Rate",
        "learning_rate_info": "Learning rate for the global alignment optimization.",

        "scenegraph": "Scene Graph",
        "scenegraph_info": "Defines which pairs of images to match.",
        "scenegraph_complete": "Complete: match all possible image pairs.",
        "scenegraph_swin": "Sliding Window: match images within a window.",
        "scenegraph_oneref": "One Reference: match one image against all others.",
        "winsize": "Window Size",
        "winsize_info": "Size of the sliding window for the 'swin' scene graph.",
        "refid": "Reference ID",
        "refid_info": "ID of the reference image for the 'oneref' scene graph.",

        "min_conf_thr": "Min Confidence Threshold",
        "min_conf_thr_info": "Threshold for confidence. Points with lower confidence will be filtered out from the 3D model.",
        "cam_size": "Camera Size",
        "cam_size_info": "Controls the size of the camera visualization in the 3D output.",
        "as_pointcloud": "As Pointcloud",
        "as_pointcloud_info": "Export the model as a point cloud (.glb) instead of a mesh.",
        "mask_sky": "Mask Sky",
        "mask_sky_info": "Attempt to identify and remove the sky from the point cloud.",
        "clean_depth": "Clean-up Depth Maps",
        "clean_depth_info": "Apply a cleanup filter to the depth maps to remove noise before creating the 3D model.",
        "transparent_cams": "Transparent Cameras",
        "transparent_cams_info": "Make the camera visualizations transparent in the 3D output.",
    },
    "zh": {
        "title": "DUSt3R 演示",
        "language": "语言",
        "run_button": "运行",
        "gallery_label": "RGB、深度、置信度",

        "settings_title": "设置",
        "global_alignment_title": "全局对齐设置",
        "scenegraph_title": "场景图设置",
        "postprocessing_title": "后处理与导出设置",

        "schedule": "学习率调度",
        "schedule_info": "全局对齐优化过程中的学习率调度策略。",
        "num_iterations": "迭代次数",
        "num_iterations_info": "全局对齐的优化迭代次数。",
        "batch_size": "批处理大小",
        "batch_size_info": "一次处理的图像对数量。如果内存不足，请减小此值。",
        "learning_rate": "学习率",
        "learning_rate_info": "全局对齐优化的学习率。",

        "scenegraph": "场景图",
        "scenegraph_info": "定义要匹配哪些图像对。",
        "scenegraph_complete": "完整图：匹配所有可能的图像对。",
        "scenegraph_swin": "滑动窗口：匹配窗口内的图像。",
        "scenegraph_oneref": "单一参考：将一个图像与所有其他图像进行匹配。",
        "winsize": "窗口大小",
        "winsize_info": "用于“滑动窗口”场景图的窗口大小。",
        "refid": "参考ID",
        "refid_info": "用于“单一参考”场景图的参考图像ID。",

        "min_conf_thr": "最小置信度阈值",
        "min_conf_thr_info": "置信度阈值。低于此值的点将从3D模型中被过滤掉。",
        "cam_size": "相机大小",
        "cam_size_info": "控制3D输出中相机可视化的大小。",
        "as_pointcloud": "作为点云",
        "as_pointcloud_info": "将模型导出为点云（.glb）而不是网格。",
        "mask_sky": "遮蔽天空",
        "mask_sky_info": "尝试识别并从点云中移除天空。",
        "clean_depth": "清理深度图",
        "clean_depth_info": "在创建3D模型之前，对深度图应用清理滤波器以去除噪声。",
        "transparent_cams": "透明相机",
        "transparent_cams_info": "使3D输出中的相机可视化效果变为透明。",
    }
}


def get_args_parser():
    parser = argparse.ArgumentParser()
    parser_url = parser.add_mutually_exclusive_group()
    parser_url.add_argument("--local_network", action='store_true', default=False,
                            help="make app accessible on local network: address will be set to 0.0.0.0")
    parser_url.add_argument("--server_name", type=str, default=None, help="server url, default is 127.0.0.1")
    parser.add_argument("--image_size", type=int, default=512, choices=[512, 224], help="image size")
    parser.add_argument("--server_port", type=int, help=("will start gradio app on this port (if available). "
                                                         "If None, will search for an available port starting at 7860."),
                        default=None)
    parser_weights = parser.add_mutually_exclusive_group(required=True)
    parser_weights.add_argument("--weights", type=str, help="path to the model weights", default=None)
    parser_weights.add_argument("--model_name", type=str, help="name of the model weights",
                                choices=["DUSt3R_ViTLarge_BaseDecoder_512_dpt",
                                         "DUSt3R_ViTLarge_BaseDecoder_512_linear",
                                         "DUSt3R_ViTLarge_BaseDecoder_224_linear"])
    parser.add_argument("--device", type=str, default='cuda', help="pytorch device")
    parser.add_argument("--tmp_dir", type=str, default=None, help="value for tempfile.tempdir")
    parser.add_argument("--silent", action='store_true', default=False,
                        help="silence logs")
    return parser


def set_print_with_timestamp(time_format="%Y-%m-%d %H:%M:%S"):
    builtin_print = builtins.print

    def print_with_timestamp(*args, **kwargs):
        now = datetime.datetime.now()
        formatted_date_time = now.strftime(time_format)

        builtin_print(f'[{formatted_date_time}] ', end='')  # print with time stamp
        builtin_print(*args, **kwargs)

    builtins.print = print_with_timestamp


def _convert_scene_output_to_glb(outdir, imgs, pts3d, mask, focals, cams2world, cam_size=0.05,
                                 cam_color=None, as_pointcloud=False,
                                 transparent_cams=False, silent=False):
    assert len(pts3d) == len(mask) <= len(imgs) <= len(cams2world) == len(focals)
    pts3d = to_numpy(pts3d)
    imgs = to_numpy(imgs)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)

    scene = trimesh.Scene()

    # full pointcloud
    if as_pointcloud:
        pts = np.concatenate([p[m] for p, m in zip(pts3d, mask)])
        col = np.concatenate([p[m] for p, m in zip(imgs, mask)])
        pct = trimesh.PointCloud(pts.reshape(-1, 3), colors=col.reshape(-1, 3))
        scene.add_geometry(pct)
    else:
        meshes = []
        for i in range(len(imgs)):
            meshes.append(pts3d_to_trimesh(imgs[i], pts3d[i], mask[i]))
        mesh = trimesh.Trimesh(**cat_meshes(meshes))
        scene.add_geometry(mesh)

    # add each camera
    for i, pose_c2w in enumerate(cams2world):
        if isinstance(cam_color, list):
            camera_edge_color = cam_color[i]
        else:
            camera_edge_color = cam_color or CAM_COLORS[i % len(CAM_COLORS)]
        add_scene_cam(scene, pose_c2w, camera_edge_color,
                      None if transparent_cams else imgs[i], focals[i],
                      imsize=imgs[i].shape[1::-1], screen_width=cam_size)

    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_euler('y', np.deg2rad(180)).as_matrix()
    scene.apply_transform(np.linalg.inv(cams2world[0] @ OPENGL @ rot))
    outfile = os.path.join(outdir, 'scene.glb')
    if not silent:
        print('(exporting 3D scene to', outfile, ')')
    scene.export(file_obj=outfile)
    return outfile


def get_3D_model_from_scene(outdir, silent, scene, min_conf_thr=3, as_pointcloud=False, mask_sky=False,
                            clean_depth=False, transparent_cams=False, cam_size=0.05):
    """
    extract 3D_model (glb file) from a reconstructed scene
    """
    if scene is None:
        return None
    # post processes
    if clean_depth:
        scene = scene.clean_pointcloud()
    if mask_sky:
        scene = scene.mask_sky()

    # get optimized values from scene
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()
    # 3D pointcloud from depthmap, poses and intrinsics
    pts3d = to_numpy(scene.get_pts3d())
    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(min_conf_thr)))
    msk = to_numpy(scene.get_masks())
    return _convert_scene_output_to_glb(outdir, rgbimg, pts3d, msk, focals, cams2world, as_pointcloud=as_pointcloud,
                                        transparent_cams=transparent_cams, cam_size=cam_size, silent=silent)


def get_reconstructed_scene(outdir, model, device, silent, image_size, filelist, schedule, niter, batch_size, lr, min_conf_thr,
                            as_pointcloud, mask_sky, clean_depth, transparent_cams, cam_size,
                            scenegraph_type, winsize, refid):
    """
    from a list of images, run dust3r inference, global aligner.
    then run get_3D_model_from_scene
    """
    try:
        square_ok = model.square_ok
    except Exception as e:
        square_ok = False
    imgs = load_images(filelist, size=image_size, verbose=not silent, patch_size=model.patch_size, square_ok=square_ok)
    if len(imgs) == 1:
        imgs = [imgs[0], copy.deepcopy(imgs[0])]
        imgs[1]['idx'] = 1
    if scenegraph_type == "swin":
        scenegraph_type = scenegraph_type + "-" + str(winsize)
    elif scenegraph_type == "oneref":
        scenegraph_type = scenegraph_type + "-" + str(refid)

    pairs = make_pairs(imgs, scene_graph=scenegraph_type, prefilter=None, symmetrize=True)
    output = inference(pairs, model, device, batch_size=batch_size, verbose=not silent)

    mode = GlobalAlignerMode.PointCloudOptimizer if len(imgs) > 2 else GlobalAlignerMode.PairViewer
    scene = global_aligner(output, device=device, mode=mode, verbose=not silent)

    if mode == GlobalAlignerMode.PointCloudOptimizer:
        loss = scene.compute_global_alignment(init='mst', niter=niter, schedule=schedule, lr=lr)

    outfile = get_3D_model_from_scene(outdir, silent, scene, min_conf_thr, as_pointcloud, mask_sky,
                                      clean_depth, transparent_cams, cam_size)

    # also return rgb, depth and confidence imgs
    # depth is normalized with the max value for all images
    # we apply the jet colormap on the confidence maps
    rgbimg = scene.imgs
    depths = to_numpy(scene.get_depthmaps())
    confs = to_numpy([c for c in scene.im_conf])
    cmap = pl.get_cmap('jet')
    depths_max = max([d.max() for d in depths])
    depths = [d / depths_max for d in depths]
    confs_max = max([d.max() for d in confs])
    confs = [cmap(d / confs_max) for d in confs]

    imgs = []
    for i in range(len(rgbimg)):
        imgs.append(rgbimg[i])
        imgs.append(rgb(depths[i]))
        imgs.append(rgb(confs[i]))

    return scene, outfile, imgs


def set_scenegraph_options(inputfiles, winsize, refid, scenegraph_type):
    num_files = len(inputfiles) if inputfiles is not None else 1
    max_winsize = max(1, math.ceil((num_files - 1) / 2))
    if scenegraph_type == "swin":
        winsize = gradio.Slider(label="Scene Graph: Window Size", value=max_winsize,
                                minimum=1, maximum=max_winsize, step=1, visible=True)
        refid = gradio.Slider(label="Scene Graph: Id", value=0, minimum=0,
                              maximum=num_files - 1, step=1, visible=False)
    elif scenegraph_type == "oneref":
        winsize = gradio.Slider(label="Scene Graph: Window Size", value=max_winsize,
                                minimum=1, maximum=max_winsize, step=1, visible=False)
        refid = gradio.Slider(label="Scene Graph: Id", value=0, minimum=0,
                              maximum=num_files - 1, step=1, visible=True)
    else:
        winsize = gradio.Slider(label="Scene Graph: Window Size", value=max_winsize,
                                minimum=1, maximum=max_winsize, step=1, visible=False)
        refid = gradio.Slider(label="Scene Graph: Id", value=0, minimum=0,
                              maximum=num_files - 1, step=1, visible=False)
    return winsize, refid


def main_demo(tmpdirname, model, device, image_size, server_name, server_port, silent=False):
    recon_fun = functools.partial(get_reconstructed_scene, tmpdirname, model, device, silent, image_size)
    model_from_scene_fun = functools.partial(get_3D_model_from_scene, tmpdirname, silent)
    with gradio.Blocks(css=""".gradio-container {margin: 0 !important; min-width: 100%};""", title="DUSt3R Demo") as demo:
        # scene state is save so that you can change conf_thr, cam_size... without rerunning the inference
        scene = gradio.State(None)

        components = {}

        components['title'] = gradio.HTML('<h2 style="text-align: center;">DUSt3R Demo</h2>')

        with gradio.Row():
            with gradio.Column(scale=1):
                inputfiles = gradio.File(file_count="multiple")

                with gradio.Accordion("Settings", open=True) as settings_accordion:
                    lang = gradio.Radio(choices=[("English", "en"), ("中文", "zh")], value="en", label="Language / 语言")
                    components['run_btn'] = gradio.Button("Run")
                    components['min_conf_thr'] = gradio.Slider(label="min_conf_thr", value=3.0, minimum=1.0, maximum=20, step=0.1)
                    components['cam_size'] = gradio.Slider(label="cam_size", value=0.05, minimum=0.001, maximum=0.1, step=0.001)

                    with gradio.Accordion("Global Alignment Settings", open=False) as global_alignment_accordion:
                        components['schedule'] = gradio.Dropdown(["linear", "cosine"], value='linear', label="schedule")
                        components['niter'] = gradio.Number(value=300, precision=0, minimum=0, maximum=5000, label="num_iterations")
                        components['batch_size'] = gradio.Slider(label="Batch Size", minimum=1, maximum=16, value=8, step=1)
                        components['lr'] = gradio.Number(label="Learning Rate", value=0.01)

                    with gradio.Accordion("Scene Graph Settings", open=False) as scenegraph_accordion:
                        components['scenegraph_type'] = gradio.Dropdown(
                            [("complete: all possible image pairs", "complete"),
                             ("swin: sliding window", "swin"),
                             ("oneref: match one image with all", "oneref")],
                            value='complete', label="Scenegraph", interactive=True)
                        components['winsize'] = gradio.Slider(label="Scene Graph: Window Size", value=1, minimum=1, maximum=1, step=1, visible=False)
                        components['refid'] = gradio.Slider(label="Scene Graph: Id", value=0, minimum=0, maximum=0, step=1, visible=False)

                    with gradio.Accordion("Post-processing & Export Settings", open=False) as postprocessing_accordion:
                        components['as_pointcloud'] = gradio.Checkbox(value=False, label="As pointcloud")
                        components['mask_sky'] = gradio.Checkbox(value=False, label="Mask sky")
                        components['clean_depth'] = gradio.Checkbox(value=True, label="Clean-up depthmaps")
                        components['transparent_cams'] = gradio.Checkbox(value=False, label="Transparent cameras")

            with gradio.Column(scale=2):
                outmodel = gradio.Model3D()
                components['outgallery'] = gradio.Gallery(label='rgb,depth,confidence', columns=3, height="100%")

        # Add accordion titles to components for translation
        components['settings_accordion'] = settings_accordion
        components['global_alignment_accordion'] = global_alignment_accordion
        components['scenegraph_accordion'] = scenegraph_accordion
        components['postprocessing_accordion'] = postprocessing_accordion

        all_components = [v for v in components.values()]

        def update_ui_texts(language):
            t = TRANSLATIONS[language]

            return {
                components["title"]: gradio.update(value=f'<h2 style="text-align: center;">{t["title"]}</h2>'),
                components["run_btn"]: gradio.update(value=t["run_button"]),
                components["outgallery"]: gradio.update(label=t["gallery_label"]),

                components["settings_accordion"]: gradio.update(label=t["settings_title"]),
                components["global_alignment_accordion"]: gradio.update(label=t["global_alignment_title"]),
                components["scenegraph_accordion"]: gradio.update(label=t["scenegraph_title"]),
                components["postprocessing_accordion"]: gradio.update(label=t["postprocessing_title"]),

                components["schedule"]: gradio.update(label=t["schedule"], info=t["schedule_info"]),
                components["niter"]: gradio.update(label=t["num_iterations"], info=t["num_iterations_info"]),
                components["batch_size"]: gradio.update(label=t["batch_size"], info=t["batch_size_info"]),
                components["lr"]: gradio.update(label=t["learning_rate"], info=t["learning_rate_info"]),

                components["scenegraph_type"]: gradio.update(label=t["scenegraph"], info=t["scenegraph_info"],
                                                             choices=[(t['scenegraph_complete'], "complete"),
                                                                      (t['scenegraph_swin'], "swin"),
                                                                      (t['scenegraph_oneref'], "oneref")]),
                components["winsize"]: gradio.update(label=t["winsize"], info=t["winsize_info"]),
                components["refid"]: gradio.update(label=t["refid"], info=t["refid_info"]),

                components["min_conf_thr"]: gradio.update(label=t["min_conf_thr"], info=t["min_conf_thr_info"]),
                components["cam_size"]: gradio.update(label=t["cam_size"], info=t["cam_size_info"]),
                components["as_pointcloud"]: gradio.update(label=t["as_pointcloud"], info=t["as_pointcloud_info"]),
                components["mask_sky"]: gradio.update(label=t["mask_sky"], info=t["mask_sky_info"]),
                components["clean_depth"]: gradio.update(label=t["clean_depth"], info=t["clean_depth_info"]),
                components["transparent_cams"]: gradio.update(label=t["transparent_cams"], info=t["transparent_cams_info"]),
            }

        lang.change(fn=update_ui_texts, inputs=lang, outputs=all_components)

        # events
        components['scenegraph_type'].change(set_scenegraph_options,
                                inputs=[inputfiles, components['winsize'], components['refid'], components['scenegraph_type']],
                                outputs=[components['winsize'], components['refid']])
        inputfiles.change(set_scenegraph_options,
                            inputs=[inputfiles, components['winsize'], components['refid'], components['scenegraph_type']],
                            outputs=[components['winsize'], components['refid']])
        components['run_btn'].click(fn=recon_fun,
                        inputs=[inputfiles, components['schedule'], components['niter'], components['batch_size'], components['lr'], components['min_conf_thr'], components['as_pointcloud'],
                                components['mask_sky'], components['clean_depth'], components['transparent_cams'], components['cam_size'],
                                components['scenegraph_type'], components['winsize'], components['refid']],
                        outputs=[scene, outmodel, components['outgallery']])
        components['min_conf_thr'].release(fn=model_from_scene_fun,
                                inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                        components['clean_depth'], components['transparent_cams'], components['cam_size']],
                                outputs=outmodel)
        components['cam_size'].change(fn=model_from_scene_fun,
                            inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                    components['clean_depth'], components['transparent_cams'], components['cam_size']],
                            outputs=outmodel)
        components['as_pointcloud'].change(fn=model_from_scene_fun,
                                inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                        components['clean_depth'], components['transparent_cams'], components['cam_size']],
                                outputs=outmodel)
        components['mask_sky'].change(fn=model_from_scene_fun,
                            inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                    components['clean_depth'], components['transparent_cams'], components['cam_size']],
                            outputs=outmodel)
        components['clean_depth'].change(fn=model_from_scene_fun,
                            inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                    components['clean_depth'], components['transparent_cams'], components['cam_size']],
                            outputs=outmodel)
        components['transparent_cams'].change(model_from_scene_fun,
                                    inputs=[scene, components['min_conf_thr'], components['as_pointcloud'], components['mask_sky'],
                                            components['clean_depth'], components['transparent_cams'], components['cam_size']],
                                    outputs=outmodel)
    demo.launch(share=False, server_name=server_name, server_port=server_port)

if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    set_print_with_timestamp()

    if args.tmp_dir is not None:
        tmp_path = args.tmp_dir
        os.makedirs(tmp_path, exist_ok=True)
        tempfile.tempdir = tmp_path

    if args.server_name is not None:
        server_name = args.server_name
    else:
        server_name = '0.0.0.0' if args.local_network else '127.0.0.1'

    if args.weights is not None:
        weights_path = args.weights
    else:
        weights_path = "naver/" + args.model_name

    print(f"Loading model on device: {args.device}")
    model = AsymmetricCroCo3DStereo.from_pretrained(weights_path).to(args.device)

    # dust3r will write the 3D model inside tmpdirname
    with tempfile.TemporaryDirectory(suffix='dust3r_gradio_demo') as tmpdirname:
        if not args.silent:
            print('Outputing stuff in', tmpdirname)
        main_demo(tmpdirname, model, args.device, args.image_size, server_name, args.server_port, silent=args.silent)
