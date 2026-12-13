
import torch

def surface_clearance(positions, ground, radii):
    valid = torch.isfinite(positions).all(-1) & torch.isfinite(ground)
    return positions[..., 2] - ground - radii, valid


def measure(env, b, get):
    




    import newton
    import warp as wp
    scanner = env.scene['height_scanner']
    if not scanner.cfg.global_world_only:
        raise RuntimeError('WTW clearance requires terrain-only global BVH')
    model = scanner.backend.model
    positions = get(env, 'body_pos_w')[:, b.foot_ids]
    if not hasattr(b, 'wtw_radii'):
        types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
        transforms, bodies = model.shape_transform.numpy(), model.shape_body.numpy()
        labels = list(model.shape_label); body_labels = list(model.body_label)
        radius = b.config['rewards']['rear_swing']['foot_radius_m']
        radii = []
        for name in b.sensor_foot_names:
            ids = [j for j, label in enumerate(labels) if bodies[j] >= 0
                   and body_labels[bodies[j]].rsplit('/', 1)[-1] == name
                   and 'collision' in label.lower()]
            if not ids or any(types[j] != int(newton.GeoType.SPHERE)
                              or abs(transforms[j][:3]).max() > 1e-6
                              or abs(float(scales[j][0]) - radius) > 1e-6 for j in ids):
                raise RuntimeError('Unverified origin-centred 4 cm foot collision sphere: ' + name)
            radii.append(radius)
        b.wtw_radii = torch.tensor(radii, device=positions.device)
    origins = positions.reshape(-1, 3).clone().contiguous(); origins[:, 2] += 2.
    directions = torch.zeros_like(origins); directions[:, 2] = -1.
    worlds = wp.full(len(origins), -1, dtype=wp.int32, device=model.device)
    distances = wp.empty(len(origins), dtype=wp.float32, device=model.device)
    normals = wp.empty(len(origins), dtype=wp.vec3f, device=model.device)
    newton.intersect_ray(model, ray_origins=wp.from_torch(origins, dtype=wp.vec3f),
                         ray_directions=wp.from_torch(directions, dtype=wp.vec3f),
                         ray_worlds=worlds, enable_global_world=False,
                         out_dist=distances, out_normal=normals)
    distance = wp.to_torch(distances).reshape(positions.shape[:2])
    ground = positions[..., 2] + 2. - distance
    ground = torch.where((distance >= 0) & (distance <= 100), ground, float('nan'))
    return surface_clearance(positions, ground, b.wtw_radii)

