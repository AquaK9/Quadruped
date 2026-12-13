
import warp as wp


@wp.kernel
def raise_world_ray_origins(
    ray_starts_w: wp.array(dtype=wp.vec3f, ndim=2),
    env_mask: wp.array(dtype=wp.bool),
    height_m: float,
):
    env_id, ray_id = wp.tid()
    if env_mask[env_id]:
        origin = ray_starts_w[env_id, ray_id]
        ray_starts_w[env_id, ray_id] = wp.vec3f(origin[0], origin[1], origin[2] + height_m)
