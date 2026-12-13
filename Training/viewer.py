
import numpy as np

SAND_RGB = (194 / 255, 166 / 255, 121 / 255)


def color_ground(model, viewer=None):
    






    import warp as wp
    ids = [i for i, name in enumerate(model.shape_label)
           if str(name) == '/World/ground' or str(name).startswith('/World/ground/')]
    if not ids:
        raise RuntimeError('No named /World/ground terrain shapes; refusing broad recoloring')
    colors = model.shape_color.numpy().copy()
    colors[ids] = SAND_RGB
    model.shape_color.assign(colors)
    if viewer is not None:
        for batch in viewer._shape_instances.values():
            shapes = batch.model_shapes.numpy() if isinstance(batch.model_shapes, wp.array) else np.asarray(batch.model_shapes)
            mask = np.isin(shapes, ids)
            if not mask.any():
                continue
            materials = batch.materials.numpy().copy()
            materials[mask] = (1., 0., 0., 0.)
            batch.materials.assign(materials)
            
            viewer.log_instances(batch.name, batch.mesh, batch.world_xforms,
                                 batch.scales, None, batch.materials,
                                 opacities=batch.opacities)
    return ids


def apply_sand(adapter):
    visualizers = adapter.env.unwrapped.sim.visualizers
    if not visualizers:
        raise RuntimeError('Newton GL viewer is required for visible sand')
    for visualizer in visualizers:
        viewer = visualizer._viewer
        ids = color_ground(visualizer.backend.model, viewer)
        print(f'SAND_OK shapes={len(ids)} rgb={SAND_RGB} matte=1 checker=0 texture=0')


class KeyboardCommand:
    
    reserved = frozenset('wasdq euj'.replace(' ', ''))
    def __init__(self):
        self.speed = .5
        self.held = set()

    def press(self, key):
        if key not in self.held:
            if key == 'u': self.speed = min(1., round(self.speed + .1, 10))
            if key == 'j': self.speed = max(0., round(self.speed - .1, 10))
        self.held.add(key)

    def release(self, key):
        self.held.discard(key)

    def deactivate(self):
        self.held.clear()

    def command(self):
        x = float('w' in self.held) - float('s' in self.held)
        y = float('a' in self.held) - float('d' in self.held)
        norm = max(1., (x*x+y*y)**.5)
        yaw = float('q' in self.held) - float('e' in self.held)
        return [self.speed*x/norm, self.speed*y/norm, self.speed*yaw]


def install_keyboard(adapter):
    




    import pyglet
    from pyglet.window import key
    controls = KeyboardCommand()
    for visualizer in adapter.env.unwrapped.sim.visualizers:
        viewer = visualizer._viewer
        window = viewer.renderer.window
        symbols = {getattr(key, letter.upper()): letter for letter in controls.reserved}
        
        camera_state = getattr(viewer.renderer, '_key_handler', None)
        if camera_state is not None:
            for symbol in symbols:
                camera_state.on_key_release(symbol, 0)
        def on_key_press(symbol, modifiers, symbols=symbols):
            if symbol in symbols:
                controls.press(symbols[symbol])
                return pyglet.event.EVENT_HANDLED
        def on_key_release(symbol, modifiers, symbols=symbols):
            if symbol in symbols:
                controls.release(symbols[symbol])
                return pyglet.event.EVENT_HANDLED
        def on_deactivate():
            controls.deactivate()
        window.push_handlers(on_key_press=on_key_press, on_key_release=on_key_release,
                             on_deactivate=on_deactivate)
        if not hasattr(viewer, 'register_ui_callback'):
            raise RuntimeError('Newton viewer cannot display command status')
        def status(imgui):
            imgui.text(f'Speed {controls.speed:.1f} m/s  command {controls.command()}')
            velocity = adapter.robot.data.root_lin_vel_b[0].tolist()
            imgui.text('Velocity [m/s] ' + ', '.join(f'{v:.2f}' for v in velocity))
        viewer.register_ui_callback(status, position='panel')
    if not adapter.env.unwrapped.sim.visualizers:
        raise RuntimeError('No active Newton GL window for keyboard controls')
    return controls
