"""Provide a fixed camera feed and an interactive MuJoCo scene."""

import threading
from time import sleep

import mujoco
from PIL import Image


class LiveViewClosed(Exception):
    """The viewer was closed during a simulation."""


# GLFW key codes received by the passive viewer key_callback.
_KEY_MINUS = 45
_KEY_EQUAL = 61
_KEY_KP_SUBTRACT = 333
_KEY_KP_ADD = 334
_KEY_DOWN = 264
_KEY_UP = 265
_KEY_DIGIT_0 = 48
_KEY_DIGIT_9 = 57
_KEY_H = 72
_KEY_WORLD_2 = 161  # Turkish Q layout '+' next to backspace

# Visualization-only group used to hide the pen while physics keeps running.
_PEN_HIDE_GROUP = 5
_SPEED_MIN = 0.25
_SPEED_MAX = 10.0


class LivePenView:
    def __init__(self) -> None:
        self.root = None
        self.frame_label = None
        self.photo = None

    def show(self, frame, title: str) -> None:
        if self.root is None:
            import tkinter as tk
            from PIL import ImageTk

            self.root = tk.Tk()
            self.root.protocol("WM_DELETE_WINDOW", self.close)
            self.root.bind("<Escape>", lambda _event: self.close())
            self.frame_label = tk.Label(self.root, borderwidth=0)
            self.frame_label.pack()
            self.photo = ImageTk.PhotoImage(Image.fromarray(frame), master=self.root)
            self.frame_label.configure(image=self.photo)
        else:
            self.photo.paste(Image.fromarray(frame))

        self.root.title(title)
        self.poll()

    def poll(self) -> None:
        if self.root is not None:
            self.root.update()
        if self.root is None:
            raise LiveViewClosed

    def wait_until_closed(self) -> None:
        if self.root is not None:
            self.root.title("MuJoCo · Sayfa tamamlandı")
            self.root.mainloop()

    def close(self) -> None:
        if self.root is not None:
            self.photo = None
            self.root.destroy()
            self.root = None
            self.frame_label = None


class _ControlPanel:
    """Small always-on-top button panel mirroring the viewer keyboard controls."""

    def __init__(self, scene: "LivePenScene") -> None:
        self.scene = scene
        self.root = None
        self._closing = False

    def start(self) -> None:
        if self.root is not None or self._closing:
            return
        threading.Thread(target=self._run, daemon=True).start()

    def reset(self) -> None:
        """Allow the panel to be opened again for a new page."""
        self._closing = False

    def _run(self) -> None:
        import tkinter as tk

        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.root = None
            return
        root = self.root
        root.title("Kalem Kontrol")
        root.attributes("-topmost", True)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", lambda: None)  # keep panel until simulation ends

        tk.Label(root, text="Canlı Ders Kontrolü", font=("Segoe UI", 10, "bold")).pack(pady=(6, 2))
        self._speed_label = tk.Label(root, text="", font=("Segoe UI", 11))
        self._speed_label.pack()
        row = tk.Frame(root)
        row.pack(pady=4)
        tk.Button(row, text="− Yavaş", width=8, command=lambda: self.scene.step_speed(1 / 1.25)).pack(side="left", padx=2)
        tk.Button(row, text="1×", width=4, command=lambda: self.scene.set_speed(1.0)).pack(side="left", padx=2)
        tk.Button(row, text="+ Hızlı", width=8, command=lambda: self.scene.step_speed(1.25)).pack(side="left", padx=2)
        self._hide_button = tk.Button(root, text="Kalemi Gizle", width=24, command=self.scene.toggle_pen)
        self._hide_button.pack(pady=4)
        tk.Label(
            root,
            text="Tuşlar (MuJoCo penceresinde):\n+ / − hız · 1-9 direkt hız · H kalemi gizle/göster",
            font=("Segoe UI", 8), fg="#555555", justify="center",
        ).pack(padx=8, pady=(0, 6))
        self._refresh()
        root.mainloop()

    def _refresh(self) -> None:
        if self._closing or self.root is None:
            root, self.root = self.root, None
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass
            return
        try:
            self._speed_label.configure(text=f"Hız: {round(self.scene.speed, 2):g}×")
            self._hide_button.configure(
                text="Kalemi Göster" if self.scene.pen_hidden else "Kalemi Gizle"
            )
        except Exception:
            pass
        self.root.after(100, self._refresh)

    def close(self) -> None:
        # Let the tkinter thread itself destroy the window on its next refresh.
        self._closing = True


class LivePenScene:
    """Show the live model with MuJoCo's mouse-controlled free camera.

    Playback speed and pen visibility can be changed live from the viewer
    window (keys) or from the floating control panel (buttons).
    """

    def __init__(self, initial_speed: float = 1.0) -> None:
        self.handle = None
        self.speed = max(_SPEED_MIN, min(_SPEED_MAX, float(initial_speed)))
        self.pen_hidden = False
        self._panel = _ControlPanel(self)
        self._model = None
        self._pen_geom_ids: list[int] = []
        self._pen_geom_groups: dict[int, int] = {}

    def begin_page(self, model, data, paper_pos) -> None:
        from mujoco import viewer

        if self.handle is not None and not self.handle.is_running():
            raise LiveViewClosed
        self.close()
        self._model = model
        self._register_pen_geoms(model)
        self.handle = viewer.launch_passive(
            model, data, key_callback=self._on_key, show_left_ui=False, show_right_ui=False
        )
        with self.handle.lock():
            camera = self.handle.cam
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = paper_pos
            camera.distance = 0.50
            camera.azimuth = 90
            camera.elevation = -55
        self._apply_pen_visibility()
        self.handle.sync()
        self._panel.reset()
        self._panel.start()

    def _register_pen_geoms(self, model) -> None:
        """Collect pen-body geom ids and their original visualization groups."""
        self._pen_geom_ids = []
        self._pen_geom_groups = {}
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pen")
        if body_id < 0:
            return
        for geom_id in range(model.ngeom):
            if int(model.geom_bodyid[geom_id]) == body_id:
                self._pen_geom_ids.append(geom_id)
                self._pen_geom_groups[geom_id] = int(model.geom_group[geom_id])

    def _apply_pen_visibility(self) -> None:
        model = self._model
        if model is None or not self._pen_geom_ids:
            return
        for geom_id in self._pen_geom_ids:
            if self.pen_hidden:
                model.geom_group[geom_id] = _PEN_HIDE_GROUP
            else:
                model.geom_group[geom_id] = self._pen_geom_groups[geom_id]
        if self.handle is not None:
            with self.handle.lock():
                self.handle.opt.geomgroup[_PEN_HIDE_GROUP] = 0 if self.pen_hidden else 1

    def _on_key(self, keycode: int) -> None:
        if keycode in (_KEY_EQUAL, _KEY_KP_ADD, _KEY_UP, _KEY_WORLD_2):
            self.step_speed(1.25)
        elif keycode in (_KEY_MINUS, _KEY_KP_SUBTRACT, _KEY_DOWN):
            self.step_speed(1 / 1.25)
        elif _KEY_DIGIT_0 <= keycode <= _KEY_DIGIT_9:
            self.set_speed(float(keycode - _KEY_DIGIT_0) or 1.0)
        elif keycode == _KEY_H:
            self.toggle_pen()

    def set_speed(self, value: float) -> None:
        self.speed = max(_SPEED_MIN, min(_SPEED_MAX, float(value)))

    def step_speed(self, factor: float) -> None:
        self.set_speed(self.speed * float(factor))

    def toggle_pen(self) -> None:
        self.pen_hidden = not self.pen_hidden
        self._apply_pen_visibility()
        if self.handle is not None:
            self.handle.sync()

    def show(self, texture_id: int | None) -> None:
        self.poll()
        if texture_id is not None:
            self.handle.update_texture(texture_id)
        self.handle.sync()

    def poll(self) -> None:
        if not self.handle.is_running():
            raise LiveViewClosed

    def wait_until_closed(self) -> None:
        while self.handle is not None and self.handle.is_running():
            sleep(0.05)
        self._panel.close()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        self._panel.close()
