import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
import os
import threading
import cv2

# Path
os.chdir("C:/Users/hp/OneDrive/Desktop/Skin diagnosis")

# Load Model
model = load_model("models/checkpoints/best_model.h5")
class_names = sorted(os.listdir("data/raw/train"))

# Disease Info
disease_info = {
    "Acne and Rosacea Photos": {
        "symptoms": "Pimples, facial redness, skin bumps, blackheads, oily skin",
        "medicines": "Benzoyl Peroxide, Clindamycin gel, Adapalene, Salicylic acid",
        "advice": "Wash face twice daily with gentle cleanser, avoid oily food",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions": {
        "symptoms": "Rough scaly patches, unusual skin growths, color changes in moles",
        "medicines": "Fluorouracil cream, Imiquimod — doctor prescribed only",
        "advice": "See a dermatologist immediately. Use SPF 50+ sunscreen daily",
        "doctor": "Dermatologist / Oncologist",
        "urgency": "urgent"
    },
    "Atopic Dermatitis Photos": {
        "symptoms": "Itchy inflamed skin, dry patches, rashes on arms and legs",
        "medicines": "Hydrocortisone cream, Tacrolimus ointment, Cetirizine",
        "advice": "Moisturize 2x daily, use fragrance-free products, avoid scratching",
        "doctor": "Dermatologist / Allergist",
        "urgency": "normal"
    },
    "Bullous Disease Photos": {
        "symptoms": "Large fluid-filled blisters on skin, painful sores",
        "medicines": "Prednisone, Dapsone, Azathioprine — doctor prescribed",
        "advice": "Do not pop blisters. See a doctor immediately",
        "doctor": "Dermatologist",
        "urgency": "urgent"
    },
    "Cellulitis Impetigo and other Bacterial Infections": {
        "symptoms": "Red swollen warm skin, pain, spreading redness, fever",
        "medicines": "Amoxicillin, Cephalexin, Dicloxacillin, Mupirocin cream",
        "advice": "Complete full antibiotic course. Keep area clean and dry",
        "doctor": "General Physician / Dermatologist",
        "urgency": "urgent"
    },
    "Eczema Photos": {
        "symptoms": "Dry itchy skin, red rashes, skin thickening, oozing patches",
        "medicines": "Hydrocortisone cream, Cetirizine, Emollient moisturizers",
        "advice": "Avoid scratching, use mild soap, wear soft cotton clothes",
        "doctor": "Dermatologist / Allergist",
        "urgency": "normal"
    },
    "Exanthems and Drug Eruptions": {
        "symptoms": "Widespread rash, red spots, itching after medication",
        "medicines": "Antihistamines, Oral corticosteroids",
        "advice": "Stop suspected medication immediately and consult doctor",
        "doctor": "General Physician / Dermatologist",
        "urgency": "urgent"
    },
    "Hair Loss Photos Alopecia and other Hair Diseases": {
        "symptoms": "Hair thinning, bald patches, receding hairline, scalp issues",
        "medicines": "Minoxidil 5%, Finasteride, Biotin supplements",
        "advice": "Consult a dermatologist. Reduce stress, improve diet",
        "doctor": "Dermatologist / Trichologist",
        "urgency": "normal"
    },
    "Herpes HPV and other STDs Photos": {
        "symptoms": "Blisters, painful sores, warts in genital or oral area",
        "medicines": "Acyclovir, Valacyclovir, Famciclovir — doctor prescribed",
        "advice": "See a doctor immediately. Confidential treatment available",
        "doctor": "Dermatologist / General Physician",
        "urgency": "urgent"
    },
    "Light Diseases and Disorders of Pigmentation": {
        "symptoms": "Uneven skin tone, dark spots, light patches, melasma",
        "medicines": "Hydroquinone cream, Tretinoin, Vitamin C serum, SPF 50+",
        "advice": "Apply sunscreen daily. Avoid sun between 10am-4pm",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Lupus and other Connective Tissue diseases": {
        "symptoms": "Butterfly-shaped rash on face, joint pain, fatigue, hair loss",
        "medicines": "Hydroxychloroquine, Prednisone, NSAIDs",
        "advice": "See a rheumatologist. Avoid sun exposure, manage stress",
        "doctor": "Rheumatologist / Dermatologist",
        "urgency": "urgent"
    },
    "Melanoma Skin Cancer Nevi and Moles": {
        "symptoms": "Irregular moles, changing color or size, bleeding spots",
        "medicines": "Requires oncologist evaluation — do not self-medicate",
        "advice": "URGENT: See a doctor immediately. Early detection is critical",
        "doctor": "Oncologist / Dermatologist",
        "urgency": "urgent"
    },
    "Nail Fungus and other Nail Disease": {
        "symptoms": "Thick discolored brittle nails, nail separation, white spots",
        "medicines": "Terbinafine, Itraconazole oral, Clotrimazole nail solution",
        "advice": "Keep nails short and dry. Wear breathable footwear",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Poison Ivy Photos and other Contact Dermatitis": {
        "symptoms": "Itchy rash, blisters, redness after contact with irritant",
        "medicines": "Calamine lotion, Hydrocortisone 1%, Oral antihistamines",
        "advice": "Wash area with soap and water immediately. Avoid allergen",
        "doctor": "Dermatologist / Allergist",
        "urgency": "normal"
    },
    "Psoriasis pictures Lichen Planus and related diseases": {
        "symptoms": "Thick scaly silver patches, red skin, itching, joint pain",
        "medicines": "Methotrexate, Cyclosporine, Topical corticosteroids",
        "advice": "Moisturize daily, avoid stress, get moderate sun exposure",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Scabies Lyme Disease and other Infestations and Bites": {
        "symptoms": "Intense nighttime itching, burrow marks, rash between fingers",
        "medicines": "Permethrin 5% cream, Ivermectin oral, Antihistamines",
        "advice": "Treat all household members. Wash all clothes in hot water",
        "doctor": "Dermatologist / General Physician",
        "urgency": "urgent"
    },
    "Seborrheic Keratoses and other Benign Tumors": {
        "symptoms": "Brown waxy raised growths, rough texture on skin",
        "medicines": "Usually no treatment needed. Cryotherapy if bothersome",
        "advice": "Monitor for changes in size or color. Generally harmless",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Systemic Disease": {
        "symptoms": "Various skin manifestations indicating internal disease",
        "medicines": "Depends entirely on the underlying systemic condition",
        "advice": "Consult a doctor for comprehensive evaluation and diagnosis",
        "doctor": "General Physician / Specialist",
        "urgency": "urgent"
    },
    "Tinea Ringworm Candidiasis and other Fungal Infections": {
        "symptoms": "Ring-shaped rash, itching, scaling, red borders, flaking",
        "medicines": "Clotrimazole cream, Fluconazole oral, Miconazole",
        "advice": "Keep skin dry. Avoid sharing towels or personal items",
        "doctor": "Dermatologist",
        "urgency": "normal"
    },
    "Urticaria Hives": {
        "symptoms": "Raised itchy welts, swelling, redness, comes and goes",
        "medicines": "Cetirizine, Loratadine, Fexofenadine, Hydroxyzine",
        "advice": "Identify and avoid triggers. Emergency care if throat swells",
        "doctor": "Dermatologist / Allergist",
        "urgency": "normal"
    },
    "Vascular Tumors": {
        "symptoms": "Red or purple growths on skin, strawberry-like marks",
        "medicines": "Propranolol, Timolol gel, Laser treatment by specialist",
        "advice": "See a dermatologist for proper evaluation and treatment plan",
        "doctor": "Dermatologist / Vascular Specialist",
        "urgency": "normal"
    },
    "Vasculitis Photos": {
        "symptoms": "Purple red spots, inflamed blood vessels, ulcers, swelling",
        "medicines": "Prednisone, Methotrexate, Azathioprine — doctor prescribed",
        "advice": "See a doctor immediately. Requires proper medical evaluation",
        "doctor": "Rheumatologist / Dermatologist",
        "urgency": "urgent"
    },
    "Warts Molluscum and other Viral Infections": {
        "symptoms": "Small hard growths, cauliflower-like bumps, painless lumps",
        "medicines": "Salicylic acid, Cryotherapy, Imiquimod cream",
        "advice": "Avoid touching or picking warts. See a dermatologist",
        "doctor": "Dermatologist",
        "urgency": "normal"
    }
}

# Theme
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("dark-blue")

PINK       = "#e91e8c"
DARK_PINK  = "#c2185b"
LIGHT_PINK = "#fce4ec"
PALE_PINK  = "#fff0f5"
TEXT_DARK  = "#4a0030"
TEXT_MED   = "#880e4f"
WHITE      = "#ffffff"
URGENT_RED = "#ff5252"
SAFE_GREEN = "#66bb6a"


class CameraWindow(ctk.CTkToplevel):

    def __init__(self, parent):
        super().__init__(parent)
        self.title("📷 Camera — Capture Skin Photo")
        self.geometry("700x550")
        self.configure(fg_color=PALE_PINK)
        self.resizable(False, False)
        self.parent   = parent
        self.cap      = None
        self.running  = False
        self.frame_img = None

        self.build_ui()
        self.start_camera()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_ui(self):

        ctk.CTkLabel(
            self,
            text="📷  Live Camera",
            font=ctk.CTkFont(family="Georgia", size=18, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(15, 5))

        ctk.CTkLabel(
            self,
            text="Position the affected skin area in the frame and click Capture",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MED
        ).pack(pady=(0, 10))

        # Camera feed
        self.cam_label = ctk.CTkLabel(
            self,
            text="Starting camera...",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_MED,
            fg_color=LIGHT_PINK,
            corner_radius=15,
            width=580,
            height=380
        )
        self.cam_label.pack(pady=5)

        # Buttons
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(pady=15)

        ctk.CTkButton(
            btn_row,
            text="📸  Capture Photo",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=PINK,
            hover_color=DARK_PINK,
            text_color=WHITE,
            corner_radius=50,
            width=200,
            height=44,
            command=self.capture
        ).pack(side="left", padx=10)

        ctk.CTkButton(
            btn_row,
            text="✕  Cancel",
            font=ctk.CTkFont(size=13),
            fg_color="#bdbdbd",
            hover_color="#9e9e9e",
            text_color=WHITE,
            corner_radius=50,
            width=120,
            height=44,
            command=self.on_close
        ).pack(side="left", padx=10)

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cam_label.configure(
                text="❌  Camera not found!\nPlease connect a camera and try again.",
                text_color="red"
            )
            return
        self.running = True
        self.update_feed()

    def update_feed(self):
        if self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (580, 380))
                self.frame_img = frame.copy()
                img = Image.fromarray(frame)
                photo = ImageTk.PhotoImage(img)
                self.cam_label.configure(image=photo, text="")
                self.cam_label.image = photo
            self.after(30, self.update_feed)

    def capture(self):
        if self.frame_img is not None:
            save_path = "captured_skin.jpg"
            img = Image.fromarray(self.frame_img)
            img.save(save_path)
            self.on_close()
            self.parent.load_captured_image(save_path)

    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.destroy()


class DermAIApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("🌸 Skin Based Diagnosis System")
        self.geometry("880x800")
        self.resizable(True, True)
        self.configure(fg_color=PALE_PINK)
        self.img_path  = None
        self.photo_img = None
        self.build_ui()

    def build_ui(self):

        # Header
        header = ctk.CTkFrame(self, fg_color=WHITE, corner_radius=0, height=110)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(
            header,
            text="🌸  Skin Based Diagnosis System",
            font=ctk.CTkFont(family="Georgia", size=26, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(18, 2))

        ctk.CTkLabel(
            header,
            text="AI Powered  •  23 Skin Diseases  •  Symptoms  •  Medicine  •  Doctor Recommendation",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MED
        ).pack()

        ctk.CTkLabel(
            header,
            text="✦  Upload or Capture a skin image to get instant diagnosis  ✦",
            font=ctk.CTkFont(size=11),
            text_color=PINK
        ).pack(pady=(4, 0))

        # Scrollable area
        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=PALE_PINK,
            scrollbar_button_color=PINK,
            scrollbar_button_hover_color=DARK_PINK
        )
        self.scroll.pack(fill="both", expand=True, padx=20, pady=15)

        self.show_home()

    def show_home(self):

        for w in self.scroll.winfo_children():
            w.destroy()

        # Upload Card
        upload_card = ctk.CTkFrame(
            self.scroll,
            fg_color=WHITE,
            corner_radius=20,
            border_width=2,
            border_color="#f48fb1"
        )
        upload_card.pack(fill="x", pady=(0, 15))

        ctk.CTkLabel(
            upload_card,
            text="🌷  Upload or Capture Skin Photo",
            font=ctk.CTkFont(family="Georgia", size=16, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(20, 4))

        ctk.CTkLabel(
            upload_card,
            text="Upload from gallery or take a live photo using your camera",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MED
        ).pack(pady=(0, 10))

        # Image preview
        self.img_frame = ctk.CTkFrame(
            upload_card,
            fg_color=LIGHT_PINK,
            corner_radius=15,
            width=270,
            height=230
        )
        self.img_frame.pack(pady=10)
        self.img_frame.pack_propagate(False)

        self.img_label = ctk.CTkLabel(
            self.img_frame,
            text="🌸\n\nNo image selected\nUpload or capture below",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_MED
        )
        self.img_label.pack(expand=True)

        # 3 Buttons row
        btn_row = ctk.CTkFrame(upload_card, fg_color="transparent")
        btn_row.pack(pady=(10, 5))

        ctk.CTkButton(
            btn_row,
            text="📁  Upload Image",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=PINK,
            hover_color=DARK_PINK,
            text_color=WHITE,
            corner_radius=50,
            width=170,
            height=44,
            command=self.upload_image
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            btn_row,
            text="📷  Open Camera",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#9c27b0",
            hover_color="#7b1fa2",
            text_color=WHITE,
            corner_radius=50,
            width=170,
            height=44,
            command=self.open_camera
        ).pack(side="left", padx=6)

        self.diagnose_btn = ctk.CTkButton(
            btn_row,
            text="🔍  Diagnose Now",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=DARK_PINK,
            hover_color="#880e4f",
            text_color=WHITE,
            corner_radius=50,
            width=170,
            height=44,
            command=self.diagnose,
            state="disabled"
        )
        self.diagnose_btn.pack(side="left", padx=6)

        self.status_label = ctk.CTkLabel(
            upload_card,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=PINK
        )
        self.status_label.pack(pady=(4, 15))

        # Info banner
        info_banner = ctk.CTkFrame(
            self.scroll,
            fg_color=LIGHT_PINK,
            corner_radius=16,
            border_width=1,
            border_color="#f48fb1"
        )
        info_banner.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(
            info_banner,
            text="ℹ️  How It Works",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(12, 4), anchor="w", padx=20)

        ctk.CTkLabel(
            info_banner,
            text="1. Upload a photo from gallery OR open camera to capture live\n"
                 "2. Click Diagnose Now\n"
                 "3. Get results with symptoms, medicines and doctor recommendation",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_DARK,
            justify="left"
        ).pack(pady=(0, 12), padx=30, anchor="w")

        self.result_frame = ctk.CTkFrame(self.scroll, fg_color="transparent")
        self.result_frame.pack(fill="x")

    def upload_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
        )
        if path:
            self.load_image(path)

    def open_camera(self):
        CameraWindow(self)

    def load_captured_image(self, path):
        self.load_image(path)

    def load_image(self, path):
        self.img_path = path
        img = Image.open(path).convert("RGB")
        img.thumbnail((250, 210))
        self.photo_img = ImageTk.PhotoImage(img)
        self.img_label.configure(image=self.photo_img, text="")
        self.diagnose_btn.configure(state="normal")
        self.status_label.configure(
            text="✓ Image loaded! Click Diagnose Now",
            text_color=PINK
        )

    def diagnose(self):
        self.status_label.configure(
            text="🌸 Analyzing your skin image...",
            text_color=PINK
        )
        self.diagnose_btn.configure(state="disabled")
        threading.Thread(target=self.run_prediction, daemon=True).start()

    def run_prediction(self):
        img = Image.open(self.img_path).convert("RGB")
        img = img.resize((224, 224))
        arr = np.array(img).astype("float32") / 255.0
        arr = np.expand_dims(arr, axis=0)
        preds   = model.predict(arr, verbose=0)
        idx     = np.argmax(preds)
        conf    = preds[0][idx] * 100
        disease = class_names[idx]
        top3    = np.argsort(preds[0])[::-1][:3]
        self.after(0, lambda: self.show_results(disease, conf, preds[0], top3))

    def show_results(self, disease, confidence, preds, top3):

        for w in self.result_frame.winfo_children():
            w.destroy()

        display_name = disease.replace(" Photos", "").replace(" pictures", "")
        info         = disease_info.get(disease, {})
        urgency      = info.get("urgency", "normal")
        doctor       = info.get("doctor", "Dermatologist")
        badge_color  = URGENT_RED if urgency == "urgent" else SAFE_GREEN

        # Result card
        res_card = ctk.CTkFrame(
            self.result_frame,
            fg_color=WHITE,
            corner_radius=20,
            border_width=2,
            border_color=PINK
        )
        res_card.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            res_card,
            text="DIAGNOSIS RESULT",
            font=ctk.CTkFont(size=10),
            text_color=TEXT_MED
        ).pack(pady=(18, 2))

        ctk.CTkLabel(
            res_card,
            text=display_name,
            font=ctk.CTkFont(family="Georgia", size=20, weight="bold"),
            text_color=DARK_PINK,
            wraplength=650
        ).pack(pady=(2, 6))

        badges = ctk.CTkFrame(res_card, fg_color="transparent")
        badges.pack(pady=(0, 15))

        ctk.CTkLabel(
            badges,
            text=f"✦ {confidence:.1f}% Confidence",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=WHITE,
            fg_color=PINK,
            corner_radius=50,
            padx=15,
            pady=6
        ).pack(side="left", padx=5)

        ctk.CTkLabel(
            badges,
            text=f"{'🔴 Urgent' if urgency == 'urgent' else '🟢 Routine'}",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=WHITE,
            fg_color=badge_color,
            corner_radius=50,
            padx=15,
            pady=6
        ).pack(side="left", padx=5)

        # Info cards
        self.info_card(self.result_frame, "🌿  SYMPTOMS",           info.get("symptoms", ""), LIGHT_PINK, PINK)
        self.info_card(self.result_frame, "💊  SUGGESTED MEDICINES", info.get("medicines", ""), "#fce4ec", "#f06292")
        self.info_card(self.result_frame, "💡  CARE ADVICE",         info.get("advice", ""),   "#fff0f5",  "#f48fb1")

        # Doctor card
        doc_card = ctk.CTkFrame(
            self.result_frame,
            fg_color="#fff3e0",
            corner_radius=16,
            border_width=2,
            border_color="#ffb74d"
        )
        doc_card.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            doc_card,
            text="👩‍⚕️  RECOMMENDED DOCTOR",
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color="#e65100"
        ).pack(pady=(12, 4), padx=15, anchor="w")

        ctk.CTkLabel(
            doc_card,
            text=f"Please consult a  {doctor}  for proper diagnosis and treatment.",
            font=ctk.CTkFont(size=13),
            text_color="#bf360c",
            wraplength=650,
            justify="left"
        ).pack(pady=(0, 4), padx=15, anchor="w")

        urgency_text = (
            "⚠️  This condition may require URGENT medical attention. Please see a doctor as soon as possible."
            if urgency == "urgent"
            else "✓  This condition can be managed with routine care. Schedule an appointment at your convenience."
        )

        ctk.CTkLabel(
            doc_card,
            text=urgency_text,
            font=ctk.CTkFont(size=11),
            text_color="#e65100" if urgency == "urgent" else "#2e7d32",
            wraplength=650,
            justify="left"
        ).pack(pady=(0, 12), padx=15, anchor="w")

        # Top 3
        top3_card = ctk.CTkFrame(
            self.result_frame,
            fg_color=WHITE,
            corner_radius=20,
            border_width=1,
            border_color="#f48fb1"
        )
        top3_card.pack(fill="x", pady=(0, 12))

        ctk.CTkLabel(
            top3_card,
            text="✦  Top 3 Predictions",
            font=ctk.CTkFont(family="Georgia", size=14, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(15, 10), padx=20, anchor="w")

        medals = ["🥇", "🥈", "🥉"]
        for i, idx in enumerate(top3):
            pct  = preds[idx] * 100
            name = class_names[idx].replace(" Photos", "").replace(" pictures", "")

            row = ctk.CTkFrame(top3_card, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=3)

            ctk.CTkLabel(
                row,
                text=f"{medals[i]}  {name}",
                font=ctk.CTkFont(size=12),
                text_color=TEXT_DARK,
                wraplength=550,
                anchor="w"
            ).pack(side="left", fill="x", expand=True)

            ctk.CTkLabel(
                row,
                text=f"{pct:.1f}%",
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=PINK
            ).pack(side="right")

            bar_bg = ctk.CTkFrame(
                top3_card,
                fg_color=LIGHT_PINK,
                corner_radius=10,
                height=6
            )
            bar_bg.pack(fill="x", padx=20, pady=(0, 4))

            ctk.CTkFrame(
                bar_bg,
                fg_color=PINK,
                corner_radius=10,
                height=6,
                width=int(pct * 5)
            ).pack(side="left")

        ctk.CTkLabel(top3_card, text="", height=8).pack()

        # Back button
        ctk.CTkButton(
            self.result_frame,
            text="🏠  New Diagnosis — Go Back",
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=PINK,
            hover_color=DARK_PINK,
            text_color=WHITE,
            corner_radius=50,
            width=280,
            height=46,
            command=self.go_home
        ).pack(pady=(5, 10))

        # Disclaimer
        disc = ctk.CTkFrame(
            self.result_frame,
            fg_color=WHITE,
            corner_radius=16,
            border_width=1,
            border_color="#f48fb1"
        )
        disc.pack(fill="x", pady=(0, 20))

        ctk.CTkLabel(
            disc,
            text="⚠️  Medical Disclaimer: This app is for educational purposes only.\n"
                 "Always consult a qualified doctor for proper medical diagnosis and treatment. 🌸",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_MED,
            wraplength=650,
            justify="center"
        ).pack(pady=15)

        self.status_label.configure(text="✓ Diagnosis complete!", text_color=DARK_PINK)
        self.diagnose_btn.configure(state="normal")

    def go_home(self):
        self.img_path  = None
        self.photo_img = None
        self.show_home()

    def info_card(self, parent, title, text, bg, border):
        card = ctk.CTkFrame(
            parent,
            fg_color=bg,
            corner_radius=16,
            border_width=2,
            border_color=border
        )
        card.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=10, weight="bold"),
            text_color=DARK_PINK
        ).pack(pady=(12, 4), padx=15, anchor="w")

        ctk.CTkLabel(
            card,
            text=text,
            font=ctk.CTkFont(size=12),
            text_color=TEXT_DARK,
            wraplength=650,
            justify="left",
            anchor="w"
        ).pack(pady=(0, 12), padx=15, anchor="w")


if __name__ == "__main__":
    app = DermAIApp()
    app.mainloop()