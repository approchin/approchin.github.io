"""Verify two physical NVIDIA Vulkan RT RGB frames without loading a policy."""

import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pci", required=True)
    args = parser.parse_args()

    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import sapien

    args.output.mkdir(parents=True, exist_ok=False)
    device = sapien.Device("pci:" + args.pci[-12:])
    if device.is_cpu() or not device.can_render() or "NVIDIA" not in device.name:
        raise RuntimeError(f"Expected a physical NVIDIA render device, found {device.name}")

    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, -1], [2, 2, 2], shadow=True)
    scene.add_ground(0, render_half_size=[3, 3])
    builder = scene.create_actor_builder()
    builder.add_box_visual(half_size=[0.2, 0.2, 0.2], material=[0.9, 0.1, 0.05])
    cube = builder.build_kinematic(name="render_probe_cube")
    camera = scene.add_camera("smoke_rgb", 320, 240, 1.0, 0.1, 100)
    position = np.array([2.0, -2.0, 1.6])
    forward = np.array([0., 0., 0.35]) - position
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    quaternion = Rotation.from_matrix(np.column_stack([forward, left, np.cross(forward, left)])).as_quat()
    camera.set_pose(sapien.Pose(position, quaternion[[3, 0, 1, 2]]))
    images = []
    for index, y in enumerate((-0.25, 0.25)):
        cube.set_pose(sapien.Pose([0, y, 0.4]))
        scene.step()
        scene.update_render()
        camera.take_picture()
        rgba = camera.get_picture("Color")
        if rgba.shape != (240, 320, 4) or not np.isfinite(rgba).all():
            raise RuntimeError("Invalid camera image.")
        image = np.rint(np.clip(rgba[:, :, :3], 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image).save(args.output / f"frame{index}.png")
        images.append(image)
    changes = int(np.any(np.abs(images[1].astype(np.int16) - images[0]) > 8, axis=-1).sum())
    if changes < 100 or min(image.std() for image in images) < 2:
        raise RuntimeError(f"Render is constant or does not reflect the moved object: {changes} changed pixels.")
    report = {
        "verification": "physical Vulkan RT RGB", "gpu": device.name, "pci": str(device.pci_string),
        "shader": "rt", "samples_per_pixel": 32, "path_depth": 8, "denoiser": "oidn",
        "frames": 2, "frame_size": [320, 240], "changed_pixels": changes,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
