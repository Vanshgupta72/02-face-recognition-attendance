from __future__ import annotations

import tkinter as tk
from pathlib import Path

import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

from .camera import CameraWorker
from .config import Settings
from .registry import load_known_faces
from .vision import FaceEngine
from .attendance import AttendanceStore
from .service import FaceAttendanceService


class FaceAttendanceApp:
    def __init__(self, settings: Settings | None = None):
        self.settings = (settings or Settings()).validate()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.app = ctk.CTk()
        self.app.title("Face Recognition Attendance")
        self.app.geometry("1120x720")
        self.app.minsize(900, 600)
        self.app.protocol("WM_DELETE_WINDOW", self.close)

        self.worker = None
        self.service = None
        self.photo = None
        self._build_ui()
        self.app.after(100, self._poll_worker)

    def _build_ui(self):
        self.app.grid_columnconfigure(0, weight=1)
        self.app.grid_rowconfigure(0, weight=1)

        container = ctk.CTkFrame(self.app, corner_radius=12)
        container.grid(row=0, column=0, padx=18, pady=18, sticky="nsew")
        container.grid_columnconfigure(0, weight=1)
        container.grid_rowconfigure(0, weight=1)

        self.preview = ctk.CTkLabel(container, text="Camera is stopped", width=800, height=500)
        self.preview.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")

        side = ctk.CTkFrame(container, width=230)
        side.grid(row=0, column=1, padx=12, pady=12, sticky="ns")
        side.grid_propagate(False)

        ctk.CTkLabel(side, text="Attendance", font=("Arial", 24, "bold")).pack(pady=(28, 12))
        self.identity = ctk.StringVar(value="Waiting...")
        ctk.CTkLabel(side, textvariable=self.identity, font=("Arial", 20)).pack(pady=12)
        self.status = ctk.StringVar(value="Stopped")
        ctk.CTkLabel(side, textvariable=self.status, wraplength=190).pack(pady=8)

        self.start_button = ctk.CTkButton(side, text="START CAMERA", command=self.start)
        self.start_button.pack(padx=18, pady=(35, 12), fill="x")
        self.stop_button = ctk.CTkButton(
            side, text="STOP CAMERA", command=self.stop, state="disabled"
        )
        self.stop_button.pack(padx=18, pady=12, fill="x")

        ctk.CTkLabel(
            side,
            text="Use only with informed consent.\nReference images stay local.",
            wraplength=190,
            justify="center",
        ).pack(side="bottom", pady=20, padx=10)

    def _initialize_service(self):
        if self.service is not None:
            return self.service
        self.status.set("Loading models and reference images...")
        self.app.update_idletasks()

        engine = FaceEngine(self.settings)
        known, warnings = load_known_faces(self.settings.known_images_dir, engine)
        if not known:
            raise RuntimeError(
                "No usable reference faces were loaded. Add consented JPG/PNG images "
                "to known_images/ (one identity per image)."
            )
        for warning in warnings:
            print(f"[Reference image warning] {warning}")

        store = AttendanceStore(self.settings.attendance_file)
        self.service = FaceAttendanceService(
            engine, known, store, self.settings.recognition_distance_threshold
        )
        return self.service

    def start(self):
        if self.worker and self.worker.running:
            return
        try:
            service = self._initialize_service()
            self.worker = CameraWorker(
                service,
                self.settings.camera_index,
                self.settings.camera_width,
                self.settings.camera_height,
            )
            self.worker.start()
            self.status.set("Starting camera...")
            self.start_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
        except Exception as exc:
            self.status.set(str(exc))
            self.start_button.configure(state="normal")

    def stop(self):
        if self.worker:
            self.worker.stop()
        self.identity.set("Waiting...")
        self.status.set("Stopped")
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")

    def _poll_worker(self):
        if self.worker:
            error = None
            try:
                error = self.worker.errors.get_nowait()
            except Exception:
                pass
            if error:
                self.status.set(error)
                self.stop()
            item = self.worker.get_latest_frame()
            if item is not None:
                frame, name, distance = item
                self.identity.set(name)
                self.status.set(
                    f"Match distance: {distance:.3f}" if name != "Unknown" else "No recognized identity"
                )
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                image.thumbnail((800, 540))
                self.photo = ImageTk.PhotoImage(image)
                self.preview.configure(image=self.photo, text="")
        self.app.after(40, self._poll_worker)

    def close(self):
        if self.worker:
            self.worker.stop()
        self.app.destroy()

    def run(self):
        self.app.mainloop()
