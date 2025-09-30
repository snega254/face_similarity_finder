import tkinter as tk
from tkinter import filedialog, messagebox, Frame, Label, Canvas, Scrollbar, ttk, simpledialog
from PIL import Image, ImageTk
import os
import face_recognition
import numpy as np
import threading
import tempfile
import shutil

# Google Drive
from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive


class FaceSimilarityApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🔎 Face Search System")
        self.root.geometry("1280x820")
        self.root.configure(bg="#f0f2f5")  # Soft background for professional look

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("TButton", font=("Arial", 12, "bold"),
                             padding=10, background="#2196F3", foreground="white")
        self.style.map("TButton", background=[("active", "#1976D2")])
        self.style.configure("TLabel", font=("Arial", 13), background="#f0f2f5")
        self.style.configure("Header.TLabel", font=("Arial", 22, "bold"),
                             foreground="white", background="#34495E")

        self.folder_encodings = []  # [(path, [encodings])]
        self.folder_images = []
        self.tolerance = tk.DoubleVar(value=0.5)
        self.temp_drive_folder = None
        self.selected_files = []

        # ------------------ UI ------------------
        header_frame = Frame(root, bg="#34495E", height=60)
        header_frame.pack(fill="x")
        header_label = ttk.Label(
            header_frame, text="Face Similarity Finder", style="Header.TLabel")
        header_label.pack(pady=15)

        controls = Frame(root, bg="#f0f2f5")
        controls.pack(pady=15)

        self.btn_select_folder = tk.Button(
            controls, text="+ Select Local Folder", font=("Arial", 12, "bold"),
            bg="#27AE60", fg="white", padx=20, pady=10, relief="flat",
            command=self.select_folder
        )
        self.btn_select_folder.grid(row=0, column=0, padx=10)

        self.btn_drive = tk.Button(
            controls, text="📁 Load from Google Drive", font=("Arial", 12, "bold"),
            bg="#2980B9", fg="white", padx=20, pady=10, relief="flat",
            command=self.select_drive_folder
        )
        self.btn_drive.grid(row=0, column=1, padx=10)

        self.btn_select_query = tk.Button(
            controls, text="+ Upload Reference Image", font=("Arial", 12, "bold"),
            bg="#F39C12", fg="white", padx=20, pady=10, relief="flat",
            command=self.select_query_image, state="disabled"
        )
        self.btn_select_query.grid(row=0, column=2, padx=10)

        ttk.Label(controls, text="Tolerance (0.4-0.6):",
                  style="TLabel").grid(row=0, column=3, padx=10)
        tolerance_slider = ttk.Scale(
            controls, from_=0.4, to=0.6, variable=self.tolerance,
            orient="horizontal", length=200)
        tolerance_slider.grid(row=0, column=4, padx=10)

        self.progress = ttk.Progressbar(
            root, orient="horizontal", length=400, mode="indeterminate")
        self.progress.pack(pady=10)

        self.matches_frame = Frame(
            root, bg="#f0f2f5", relief="flat", borderwidth=2)
        self.matches_frame.pack(fill="both", expand=True, padx=20, pady=20)

        self.match_photos = []

    # ------------------ Google Drive ------------------
    def select_drive_folder(self):
        folder_id = simpledialog.askstring(
            "Google Drive Folder ID", "Paste the Google Drive Folder ID:")
        if folder_id:
            self.progress.start()
            threading.Thread(target=self.download_from_drive,
                             args=(folder_id,)).start()

    def download_from_drive(self, folder_id):
        try:
            gauth = GoogleAuth()
            gauth.LocalWebserverAuth()
            drive = GoogleDrive(gauth)

            file_list = drive.ListFile(
                {'q': f"'{folder_id}' in parents and trashed=false"}).GetList()
            self.temp_drive_folder = tempfile.mkdtemp()

            for file in file_list:
                name = file['title']
                if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    file.GetContentFile(os.path.join(self.temp_drive_folder, name))

            self.folder_path = self.temp_drive_folder
            self.load_folder_encodings(append=True)

        except Exception as e:
            self.root.after(
                0, lambda e=e: messagebox.showerror("❌ Error", str(e)))
        finally:
            self.root.after(0, self.progress.stop)

    # ------------------ Local Folder ------------------
    def select_folder(self):
        folder = filedialog.askdirectory(title="Select folder containing photos")
        if folder:
            self.folder_path = folder
            self.progress.start()
            threading.Thread(target=self.load_folder_encodings,
                             kwargs={'append': True}).start()

    def load_folder_encodings(self, append=True):
        if not append:
            self.folder_encodings.clear()
            self.folder_images.clear()

        valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
        files = [f for f in os.listdir(self.folder_path)
                 if f.lower().endswith(valid_ext)]

        for file in files:
            path = os.path.join(self.folder_path, file)
            try:
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    self.folder_encodings.append((path, encs))
                    self.folder_images.append(path)
            except Exception as e:
                print(f"Error processing {file}: {e}")

        self.root.after(0, self.finish_loading)

    def finish_loading(self):
        self.progress.stop()
        messagebox.showinfo(
            "✅ Folder Loaded", f"Processed {len(self.folder_images)} images.")
        self.btn_select_query.config(state="normal")

    # ------------------ Query Image ------------------
    def select_query_image(self):
        path = filedialog.askopenfilename(
            title="Select reference image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        img = face_recognition.load_image_file(path)
        face_locations = face_recognition.face_locations(img)
        if not face_locations:
            messagebox.showwarning(
                "⚠️ No face detected", "No faces detected in reference image.")
            return

        face_encodings = face_recognition.face_encodings(img, face_locations)

        if len(face_encodings) == 1:
            self.progress.start()
            threading.Thread(target=self.process_matches,
                             args=(face_encodings,)).start()
        else:
            self.show_face_choices(img, face_encodings, face_locations)

    def show_face_choices(self, img, face_encodings, face_locations):
        self.progress.stop()
        for widget in self.matches_frame.winfo_children():
            widget.destroy()
        self.match_photos.clear()

        header = ttk.Label(
            self.matches_frame,
            text="Multiple faces detected. Click one to search:",
            font=("Arial", 14, "bold"), background="#f0f2f5"
        )
        header.pack(pady=10)

        canvas = Canvas(self.matches_frame, bg="#f0f2f5")
        scrollbar = ttk.Scrollbar(
            self.matches_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = Frame(canvas, bg="#f0f2f5")
        scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        cols = 5
        for idx, (top, right, bottom, left) in enumerate(face_locations):
            face_img = img[top:bottom, left:right]
            pil_img = Image.fromarray(face_img)
            pil_img.thumbnail((150, 150))
            photo = ImageTk.PhotoImage(pil_img)
            self.match_photos.append(photo)

            btn = tk.Button(
                scrollable_frame, image=photo, relief="flat", borderwidth=2,
                command=lambda enc=face_encodings[idx]: self.search_face(enc)
            )
            # Centering logic
            row = idx // cols
            col = idx % cols
            btn.grid(row=row, column=col, padx=15, pady=15, sticky="nsew")

        for i in range(cols):
            scrollable_frame.grid_columnconfigure(i, weight=1)

    def search_face(self, query_encodings):
        self.progress.start()
        threading.Thread(target=self.process_matches,
                         args=([query_encodings],)).start()

    def process_matches(self, query_encodings):
        matches = self.find_similar_faces(
            query_encodings, self.tolerance.get())
        self.root.after(0, lambda: self.show_matches(matches))

    def find_similar_faces(self, query_encodings, tolerance):
        matched_paths = []
        for (path, enc_list) in self.folder_encodings:
            best_similarity = 0
            for enc in enc_list:
                for q_enc in query_encodings:
                    distance = np.linalg.norm(enc - q_enc)
                    similarity = max(
                        0, min(100, (1.0 - distance / tolerance) * 100))
                    best_similarity = max(best_similarity, similarity)
            if best_similarity > 0:
                matched_paths.append((path, best_similarity))

        matched_paths.sort(key=lambda x: x[1], reverse=True)
        return matched_paths

    # ------------------ Show Matches with File Management ------------------
    def show_matches(self, matched_paths):
        self.progress.stop()
        for widget in self.matches_frame.winfo_children():
            widget.destroy()
        self.match_photos.clear()
        self.selected_files = []

        if not matched_paths:
            ttk.Label(
                self.matches_frame, text="😢 No matching faces found.",
                font=("Arial", 14), background="#f0f2f5"
            ).pack(pady=20)
            return

        header = ttk.Label(
            self.matches_frame,
            text=f"Found {len(matched_paths)} matching images:",
            font=("Arial", 14, "bold"), background="#f0f2f5"
        )
        header.pack(pady=10)

        # Action buttons
        btn_frame = Frame(self.matches_frame, bg="#f0f2f5")
        btn_frame.pack(pady=5)

        tk.Button(btn_frame, text="📋 Copy Selected", bg="#27AE60", fg="white",
                  font=("Arial", 11, "bold"), command=self.copy_selected).pack(side="left", padx=10)
        tk.Button(btn_frame, text="✂️ Move Selected", bg="#F39C12", fg="white",
                  font=("Arial", 11, "bold"), command=self.move_selected).pack(side="left", padx=10)
        tk.Button(btn_frame, text="🗑️ Delete Selected", bg="#E74C3C", fg="white",
                  font=("Arial", 11, "bold"), command=self.delete_selected).pack(side="left", padx=10)

        canvas = Canvas(self.matches_frame, bg="#f0f2f5")
        scrollbar = ttk.Scrollbar(
            self.matches_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = Frame(canvas, bg="#f0f2f5")
        scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        cols = 5  # 5 images per row
        for idx, (path, similarity) in enumerate(matched_paths):
            img_frame = Frame(scrollable_frame, bg="white",
                              relief="groove", borderwidth=2, padx=5, pady=5)
            row = idx // cols
            col = idx % cols
            img_frame.grid(row=row, column=col, padx=15, pady=15, sticky="nsew")

            img = Image.open(path)
            img.thumbnail((200, 200))
            photo = ImageTk.PhotoImage(img)
            self.match_photos.append(photo)

            var = tk.BooleanVar()
            chk = tk.Checkbutton(img_frame, variable=var, bg="white")
            chk.pack(anchor="w")

            img_label = Label(img_frame, image=photo, bg="white")
            img_label.pack()

            source = "Drive" if self.temp_drive_folder and path.startswith(
                self.temp_drive_folder) else "Local"
            file_label = ttk.Label(
                img_frame,
                text=f"{os.path.basename(path)}\nSimilarity: {similarity:.1f}%\nSource: {source}",
                font=("Arial", 11), background="white", wraplength=200
            )
            file_label.pack(pady=5)

            self.selected_files.append((path, var))

        for i in range(cols):
            scrollable_frame.grid_columnconfigure(i, weight=1)

    # ------------------ File Management ------------------
    def copy_selected(self):
        dest = filedialog.askdirectory(
            title="Select destination folder for Copy")
        if not dest:
            return
        for path, var in self.selected_files:
            if var.get():
                shutil.copy(path, os.path.join(dest, os.path.basename(path)))
        messagebox.showinfo("✅ Copy Complete",
                            "Selected files copied successfully!")

    def move_selected(self):
        dest = filedialog.askdirectory(
            title="Select destination folder for Move")
        if not dest:
            return
        for path, var in self.selected_files:
            if var.get():
                shutil.move(path, os.path.join(dest, os.path.basename(path)))
        messagebox.showinfo("✅ Move Complete",
                            "Selected files moved successfully!")

    def delete_selected(self):
        confirm = messagebox.askyesno("Confirm Delete", "Are you sure you want to delete the selected files?")
        if not confirm:
            return
        remaining = []
        for path, var in self.selected_files:
            if var.get():
                try:
                    os.remove(path)
                except Exception as e:
                    messagebox.showerror("Error", f"Could not delete {os.path.basename(path)}: {e}")
            else:
                remaining.append((path, var))
        self.selected_files = remaining
        messagebox.showinfo("✅ Delete Complete", "Selected files deleted successfully!")
        # Refresh UI
        self.show_matches([(path, 0) for path, _ in remaining])


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceSimilarityApp(root)
    root.mainloop()