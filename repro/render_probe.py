"""Render a tiny actual frame on the single selected GPU."""
import json
import time

import numpy as np
import sapien
import torch

assert torch.cuda.device_count() == 1, 'Expose only the selected GPU'
print('CUDA:', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
started = time.perf_counter()
engine = sapien.Engine()
renderer = sapien.SapienRenderer()
engine.set_renderer(renderer)
sapien.render.set_camera_shader_dir('rt')
sapien.render.set_ray_tracing_samples_per_pixel(1)
scene = engine.create_scene(sapien.SceneConfig())
scene.add_ground(0)
scene.set_ambient_light([0.5, 0.5, 0.5])
camera = scene.add_camera('probe', 64, 64, 1.0, 0.1, 10.0)
camera.set_pose(sapien.Pose(p=[-1, 0, 1]))
scene.update_render()
camera.take_picture()
frame = camera.get_picture('Color')
assert frame.shape[:2] == (64, 64) and np.isfinite(frame).all()
print(json.dumps({'render_ok': True, 'shape': list(frame.shape),
                  'render_device': {'name': scene.render_system.device.name,
                                    'cuda_id': scene.render_system.device.cuda_id,
                                    'pci_string': scene.render_system.device.pci_string},
                  'wall_s': time.perf_counter() - started}), flush=True)
