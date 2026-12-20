# The camera conversion and overlay follow the WiLoR demo by Potamias et al.
# The JIGAR authors added hand selection and export of camera and MANO data.
# See THIRD_PARTY.md for WiLoR, Ultralytics and MANO terms.

from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from . import hand_common

LIGHT_PURPLE = (0.25098039, 0.274117647, 0.65882353)


def import_wilor_modules(wilor_root: Path):
    if str(wilor_root) not in sys.path:
        sys.path.insert(0, str(wilor_root))
    import cv2
    import torch
    from torch.utils.data import DataLoader
    from ultralytics import YOLO
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.models import load_wilor
    from wilor.utils import recursive_to
    from wilor.utils.renderer import Renderer, cam_crop_to_full

    return {
        "cv2": cv2,
        "torch": torch,
        "DataLoader": DataLoader,
        "YOLO": YOLO,
        "ViTDetDataset": ViTDetDataset,
        "load_wilor": load_wilor,
        "recursive_to": recursive_to,
        "Renderer": Renderer,
        "cam_crop_to_full": cam_crop_to_full,
    }


def pose_crop_boxes(xyxy):
    # The Ultralytics 8.1 pose predictor rounded rescaled corners before WiLoR cropped the hand.
    return np.rint(np.asarray(xyxy, dtype=np.float32))


def tensor_scalar(value) -> float:
    try:
        return float(value.item())
    except AttributeError:
        return float(value)


def write_detection_debug(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_wilor_on_image(
    *,
    args: argparse.Namespace,
    modules: dict[str, object],
    model,
    model_cfg,
    detector,
    renderer,
    image_path: Path,
    output_dir: Path,
) -> None:
    cv2 = modules["cv2"]
    torch = modules["torch"]
    DataLoader = modules["DataLoader"]
    ViTDetDataset = modules["ViTDetDataset"]
    recursive_to = modules["recursive_to"]
    cam_crop_to_full = modules["cam_crop_to_full"]

    output_dir.mkdir(parents=True, exist_ok=True)
    hand_mask_dir = output_dir / args.hand_mask_subdir
    hand_mask_dir.mkdir(parents=True, exist_ok=True)

    image_name = image_path.stem
    img_cv2 = cv2.imread(str(image_path))
    if img_cv2 is None:
        raise FileNotFoundError(f"OpenCV failed to read image: {image_path}")
    height, width = img_cv2.shape[:2]
    debug_info: dict[str, object] = {
        "backend": "wilor",
        "status": "started",
        "image": str(image_path),
        "detector_confidence": float(args.det_conf),
        "hands": [],
    }

    detections = detector(img_cv2, conf=float(args.det_conf), verbose=False)[0]
    boxes_obj = detections.boxes
    if boxes_obj is None or len(boxes_obj) == 0:
        debug_info["status"] = "no_hand_bbox_detected"
        debug_info["num_kept_hands"] = 0
        debug_info["hand_boxes"] = []
        write_detection_debug(output_dir / f"{image_name}_detection_debug.json", debug_info)
        print(f"[wilor] {image_name}: no hand detected")
        return

    boxes = pose_crop_boxes(boxes_obj.xyxy.detach().cpu().numpy())
    right = boxes_obj.cls.detach().cpu().numpy().astype(np.float32)
    scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
    right = np.clip(np.rint(right), 0, 1).astype(np.float32)
    debug_info["status"] = "hand_detected"
    debug_info["num_kept_hands"] = int(len(boxes))
    debug_info["hand_boxes"] = boxes.tolist()
    debug_info["hands"] = [
        {
            "index": int(index),
            "kept": True,
            "selected_as_best": False,
            "bbox_xyxy": boxes[index].tolist(),
            "is_right": float(right[index]),
            "detector_confidence": float(scores[index]),
            "valid_keypoints": 0,
            "max_conf": float(scores[index]),
            "mean_conf": float(scores[index]),
        }
        for index in range(len(boxes))
    ]

    dataset = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=float(args.rescale_factor))
    dataloader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
    device = next(model.parameters()).device

    all_verts: list[np.ndarray] = []
    all_cam_t: list[np.ndarray] = []
    all_right: list[float] = []
    all_cam_transl: list[np.ndarray] = []
    all_is_right: list[float] = []
    all_boxes: list[np.ndarray] = []
    all_mano_params: dict[str, list[np.ndarray]] = {}
    scaled_focal_length = None

    for batch in dataloader:
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)

        multiplier = 2 * batch["right"] - 1
        pred_cam = out["pred_cam"]
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]
        box_center = batch["box_center"].float()
        box_size = batch["box_size"].float()
        img_size = batch["img_size"].float()
        scaled_focal_length = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        pred_cam_t_full = (
            cam_crop_to_full(
                pred_cam,
                box_center,
                box_size,
                img_size,
                scaled_focal_length,
            )
            .detach()
            .cpu()
            .numpy()
        )

        current_batch_size = batch["img"].shape[0]
        for n in range(current_batch_size):
            person_id = int(batch["personid"][n])
            verts = out["pred_vertices"][n].detach().cpu().numpy()
            hand_side = float(batch["right"][n].detach().cpu().numpy())
            verts[:, 0] = (2 * hand_side - 1) * verts[:, 0]
            cam_t = pred_cam_t_full[n]
            all_verts.append(verts)
            all_cam_t.append(cam_t)
            all_right.append(hand_side)
            all_cam_transl.append(cam_t)
            all_is_right.append(hand_side)
            all_boxes.append(boxes[person_id])

            if args.save_mesh:
                tmesh = renderer.vertices_to_trimesh(
                    verts,
                    cam_t.copy(),
                    LIGHT_PURPLE,
                    is_right=hand_side,
                )
                tmesh.export(output_dir / f"{image_name}_{person_id}.obj")

        mano_param_dict = out.get("pred_mano_params", out.get("mano_params"))
        if mano_param_dict is not None:
            for key, value in mano_param_dict.items():
                all_mano_params.setdefault(key, []).append(value.detach().cpu().numpy())

    if not all_verts or scaled_focal_length is None:
        debug_info["status"] = "no_wilor_prediction"
        write_detection_debug(output_dir / f"{image_name}_detection_debug.json", debug_info)
        return

    focal_length = tensor_scalar(scaled_focal_length)
    extrinsics = np.eye(3, 4)
    cam_info = {
        "extrinsics": extrinsics.tolist(),
        "fx": focal_length / float(width),
        "fy": focal_length / float(height),
        "cx": 0.5,
        "cy": 0.5,
        "backend": "wilor",
    }
    (output_dir / f"{image_name}_cam.json").write_text(
        json.dumps(cam_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    misc_args = {
        "mesh_base_color": LIGHT_PURPLE,
        "scene_bg_color": (1, 1, 1),
        "focal_length": focal_length,
    }
    cam_view = renderer.render_rgba_multiple(
        all_verts,
        cam_t=all_cam_t,
        render_res=np.array([width, height], dtype=np.float32),
        is_right=all_right,
        **misc_args,
    )
    hand_mask = np.ones((cam_view.shape[0], cam_view.shape[1], 3), dtype=np.uint8) * 255
    hand_mask[cam_view[:, :, 3] > 0] = 0
    Image = hand_common.require_pillow()
    Image.fromarray(hand_mask).save(hand_mask_dir / f"{image_name}.png")

    if args.save_overlay:
        input_img = img_cv2.astype(np.float32)[:, :, ::-1] / 255.0
        input_img = np.concatenate([input_img, np.ones_like(input_img[:, :, :1])], axis=2)
        input_img_overlay = (
            input_img[:, :, :3] * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]
        )
        cv2.imwrite(str(output_dir / f"{image_name}_all.jpg"), 255 * input_img_overlay[:, :, ::-1])

    pt_payload = {
        "backend": "wilor",
        "mano_params": {key: np.concatenate(values, axis=0) for key, values in all_mano_params.items()},
        "cam_transl": np.asarray(all_cam_transl),
        "is_right": np.asarray(all_is_right),
        "boxes": np.asarray(all_boxes),
        "batch_size": int(args.batch_size),
    }
    torch.save(pt_payload, output_dir / f"{image_name}.pt")
    debug_info["status"] = "hand_detected"
    write_detection_debug(output_dir / f"{image_name}_detection_debug.json", debug_info)
    print(f"[wilor] {image_name}: candidates={len(all_verts)} output={output_dir}")
