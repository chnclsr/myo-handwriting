"""Provide a fixed camera feed and an interactive MuJoCo scene."""

from time import sleep

import mujoco
from PIL import Image


class LiveViewClosed(Exception):
    """The viewer was closed during a simulation."""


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


class LivePenScene:
    """Show the live model with MuJoCo's mouse-controlled free camera."""

    def __init__(self) -> None:
        self.handle = None

    def begin_page(self, model, data, paper_pos) -> None:
        from mujoco import viewer

        if self.handle is not None and not self.handle.is_running():
            raise LiveViewClosed
        self.close()
        self.handle = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        with self.handle.lock():
            camera = self.handle.cam
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = paper_pos
            camera.distance = 0.50
            camera.azimuth = 90
            camera.elevation = -55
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

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
