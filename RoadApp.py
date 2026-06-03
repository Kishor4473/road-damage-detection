import os
import json
import threading
import time
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageFont
import pyttsx3
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------
# Configuration / Globals
# -----------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.normpath(os.path.join(MODEL_DIR, "road_damage_model.h5"))
CLASS_IDX_PATH = os.path.normpath(os.path.join(MODEL_DIR, "class_indices.json"))

data_dir = ""
train_generator = None
val_generator = None
model = None
fallback_used = False

# -----------------------
# UI Setup with Modern Theme
# -----------------------
root = ttk.Window(themename="darkly")
root.title("Road Damage Detection System")
root.geometry("1400x900")
root.minsize(1200, 800)

# Configure custom styles
style = ttk.Style()
style.configure('Header.TLabel', font=('Segoe UI', 24, 'bold'))
style.configure('Subtitle.TLabel', font=('Segoe UI', 11))
style.configure('SectionTitle.TLabel', font=('Segoe UI', 14, 'bold'))
style.configure('Result.TLabel', font=('Segoe UI', 28, 'bold'))
style.configure('Info.TLabel', font=('Segoe UI', 10))
style.configure('Card.TFrame', relief='flat')

# -----------------------
# Animation & Visual Effects
# -----------------------
class AnimationHelper:
    """Helper class for smooth animations"""

    @staticmethod
    def pulse_widget(widget, original_color, pulse_color, duration=800):
        """Pulse animation for status indicators"""
        def animate(step=0, direction=1):
            if step >= 20 and direction == 1:
                direction = -1
            elif step <= 0 and direction == -1:
                return

            try:
                widget.configure(bootstyle=pulse_color if step > 10 else original_color)
                root.after(duration // 20, lambda: animate(step + direction, direction))
            except:
                pass
        threading.Thread(target=animate, daemon=True).start()

animation = AnimationHelper()

# -----------------------
# Placeholder Image Generator
# -----------------------
def create_placeholder_image(width=800, height=500, text="No Image Selected"):
    """Create a beautiful placeholder image"""
    img = Image.new('RGB', (width, height), color='#2b3e50')
    draw = ImageDraw.Draw(img)

    # Create gradient effect
    for y in range(height):
        r = int(43 + (52 - 43) * y / height)
        g = int(62 + (73 - 62) * y / height)
        b = int(80 + (94 - 80) * y / height)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Draw grid pattern
    grid_spacing = 40
    for x in range(0, width, grid_spacing):
        draw.line([(x, 0), (x, height)], fill='#374a5e', width=1)
    for y in range(0, height, grid_spacing):
        draw.line([(0, y), (width, y)], fill='#374a5e', width=1)

    # Draw icon (camera/image icon)
    center_x, center_y = width // 2, height // 2
    icon_size = 80

    # Camera body
    draw.rounded_rectangle(
        [center_x - icon_size, center_y - icon_size//2,
         center_x + icon_size, center_y + icon_size//2],
        radius=10,
        outline='#6c757d',
        width=4
    )

    # Camera lens
    draw.ellipse(
        [center_x - 35, center_y - 35, center_x + 35, center_y + 35],
        outline='#6c757d',
        width=4
    )
    draw.ellipse(
        [center_x - 25, center_y - 25, center_x + 25, center_y + 25],
        outline='#6c757d',
        width=2
    )

    # Draw text
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = ImageFont.load_default()
        small_font = font

    # Text shadow
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_x = (width - text_width) // 2
    text_y = center_y + icon_size + 30

    draw.text((text_x + 2, text_y + 2), text, fill='#000000', font=font)
    draw.text((text_x, text_y), text, fill='#adb5bd', font=font)

    subtext = "Click 'Test Image' to analyze a road image"
    sub_bbox = draw.textbbox((0, 0), subtext, font=small_font)
    sub_width = sub_bbox[2] - sub_bbox[0]
    sub_x = (width - sub_width) // 2

    draw.text((sub_x, text_y + 35), subtext, fill='#6c757d', font=small_font)

    return img

# -----------------------
# TTS Engine with Thread Safety
# -----------------------
tts_enabled = tk.BooleanVar(master=root, value=True)
tts_lock = threading.Lock()

def speak(text: str):
    """Reliable TTS function"""
    if not tts_enabled.get():
        return

    def _speak():
        with tts_lock:
            try:
                eng = pyttsx3.init()
                eng.setProperty('rate', 150)
                eng.setProperty('volume', 1.0)
                eng.say(text)
                eng.runAndWait()
                eng.stop()
                del eng
            except Exception as e:
                log(f"TTS Error: {e}")

    threading.Thread(target=_speak, daemon=True).start()

# -----------------------
# Animated Status Indicator
# -----------------------
class AnimatedStatusIndicator:
    def __init__(self, parent):
        self.frame = ttk.Frame(parent)
        self.label = ttk.Label(
            self.frame,
            text="● READY",
            font=('Segoe UI', 10, 'bold'),
            bootstyle='success'
        )
        self.label.pack()
        self.current_status = 'success'

    def set_status(self, text, status_type='info'):
        """Update status with animation"""
        self.label.config(text=text, bootstyle=status_type)
        self.current_status = status_type
        animation.pulse_widget(self.label, status_type, status_type)

    def pack(self, **kwargs):
        self.frame.pack(**kwargs)

# -----------------------
# Header Section with Gradient
# -----------------------
header_frame = ttk.Frame(root, bootstyle='dark', padding=(30, 20))
header_frame.pack(fill='x')

header_left = ttk.Frame(header_frame)
header_left.pack(side='left', fill='x', expand=True)

title_lbl = ttk.Label(
    header_left,
    text="🛣️ Road Damage Detection System",
    style='Header.TLabel',
    bootstyle='light'
)
title_lbl.pack(anchor='w')

subtitle = ttk.Label(
    header_left,
    text="AI-Powered UAV Image Analysis • MobileNetV2 Deep Learning Architecture",
    style='Subtitle.TLabel',
    bootstyle='secondary'
)
subtitle.pack(anchor='w', pady=(5, 0))

# Header controls
header_right = ttk.Frame(header_frame)
header_right.pack(side='right')

# Animated status indicator
status_indicator_frame = ttk.Frame(header_right)
status_indicator_frame.pack(side='left', padx=(0, 20))

status_indicator = AnimatedStatusIndicator(status_indicator_frame)
status_indicator.pack()

tts_frame = ttk.Frame(header_right)
tts_frame.pack(side='left')

ttk.Label(tts_frame, text="🔊 Text-to-Speech", bootstyle='secondary').pack(side='left', padx=(0, 8))
tts_toggle = ttk.Checkbutton(
    tts_frame,
    variable=tts_enabled,
    bootstyle="success-round-toggle"
)
tts_toggle.pack(side='left')

# -----------------------
# Main Container
# -----------------------
main_container = ttk.Frame(root, padding=(20, 10, 20, 20))
main_container.pack(fill='both', expand=True)

# -----------------------
# Left Panel: Image Display
# -----------------------
left_panel = ttk.Frame(main_container, style='Card.TFrame')
left_panel.pack(side='left', fill='both', expand=True, padx=(0, 15))

# Image card with shadow effect
image_card = ttk.Labelframe(
    left_panel,
    text="  📸 IMAGE PREVIEW  ",
    bootstyle='primary',
    padding=(15, 15)
)
image_card.pack(fill='both', expand=True)

# Image display area with enhanced styling
image_container = ttk.Frame(image_card, relief='solid', borderwidth=2, bootstyle='dark')
image_container.pack(fill='both', expand=True, pady=(0, 10))

# Set initial placeholder
placeholder_img = create_placeholder_image()
placeholder_photo = ImageTk.PhotoImage(placeholder_img)

image_label = ttk.Label(
    image_container,
    image=placeholder_photo,
    anchor='center'
)
image_label.image = placeholder_photo
image_label.pack(expand=True, fill='both', padx=2, pady=2)

# Image info bar with icons
image_info_frame = ttk.Frame(image_card, bootstyle='secondary')
image_info_frame.pack(fill='x', pady=(5, 0))

image_info_label = ttk.Label(
    image_info_frame,
    text="📄 No file selected",
    font=('Segoe UI', 9),
    bootstyle='secondary'
)
image_info_label.pack(side='left', padx=5, pady=3)

# -----------------------
# Right Panel: Controls & Results
# -----------------------
right_panel = ttk.Frame(main_container, width=480, style='Card.TFrame')
right_panel.pack(side='right', fill='y')
right_panel.pack_propagate(False)

# -----------------------
# Detection Result Card with Animation
# -----------------------
result_card = ttk.Labelframe(
    right_panel,
    text="  🎯 DETECTION RESULT  ",
    bootstyle='info',
    padding=(20, 15)
)
result_card.pack(fill='x', pady=(0, 15))

# Result display with gradient background
result_display_frame = ttk.Frame(result_card, bootstyle='dark')
result_display_frame.pack(fill='x', pady=(5, 15))

result_text_var = tk.StringVar(value="—")
result_label = ttk.Label(
    result_display_frame,
    textvariable=result_text_var,
    style='Result.TLabel',
    anchor='center',
    bootstyle='light'
)
result_label.pack(fill='x', ipady=15)

# Confidence section with animated progress
confidence_frame = ttk.Frame(result_card)
confidence_frame.pack(fill='x', pady=(10, 5))

conf_header = ttk.Frame(confidence_frame)
conf_header.pack(fill='x', pady=(0, 8))

ttk.Label(
    conf_header,
    text="📊 Confidence Level",
    font=('Segoe UI', 11, 'bold')
).pack(side='left')

conf_percent_lbl = ttk.Label(
    conf_header,
    text="0.0%",
    font=('Segoe UI', 11, 'bold'),
    bootstyle='info'
)
conf_percent_lbl.pack(side='right')

# Animated progress bar
conf_value_var = tk.DoubleVar(value=0.0)
conf_progress = ttk.Progressbar(
    confidence_frame,
    maximum=100,
    variable=conf_value_var,
    bootstyle="info-striped",
    length=400
)
conf_progress.pack(fill='x')

# Fallback badge
fallback_badge_var = tk.StringVar(value="")
fallback_badge = ttk.Label(
    result_card,
    textvariable=fallback_badge_var,
    font=('Segoe UI', 9, 'italic'),
    bootstyle='warning'
)

# -----------------------
# Control Panel with Hover Effects
# -----------------------
control_card = ttk.Labelframe(
    right_panel,
    text="  ⚙️ CONTROL PANEL  ",
    bootstyle='secondary',
    padding=(20, 15)
)
control_card.pack(fill='x', pady=(0, 15))

# Button grid
btn_grid = ttk.Frame(control_card)
btn_grid.pack(fill='x')

btn_grid.columnconfigure(0, weight=1)
btn_grid.columnconfigure(1, weight=1)


def select_dataset():
    global data_dir
    d = filedialog.askdirectory(
        title="Select Dataset Folder (should contain Damage_Road and Normal_Road)"
    )
    if d:
        data_dir = d
        messagebox.showinfo("✅ Dataset Selected", f"Dataset folder selected:\n{data_dir}")
        log(f"📁 Dataset folder: {os.path.basename(data_dir)}")
        status_indicator.set_status("● DATASET LOADED", 'info')
        speak("Dataset selected successfully")
    else:
        messagebox.showwarning("⚠️ No Selection", "No folder selected.")


def load_dataset():
    global train_generator, val_generator, data_dir
    if not data_dir:
        messagebox.showerror("❌ Error", "Please select a dataset folder first!")
        return

    damage_path = os.path.join(data_dir, "Damage_Road")
    normal_path = os.path.join(data_dir, "Normal_Road")
    if not (os.path.isdir(damage_path) and os.path.isdir(normal_path)):
        messagebox.showerror(
            "❌ Error",
            "Dataset folder must contain 'Damage_Road' and 'Normal_Road' subfolders."
        )
        return

    # Animated loading window
    progress_win = ttk.Toplevel(root)
    progress_win.title("Loading Dataset")
    progress_win.geometry("450x180")
    progress_win.transient(root)
    progress_win.grab_set()

    # Center the window
    progress_win.update_idletasks()
    x = (progress_win.winfo_screenwidth() // 2) - (450 // 2)
    y = (progress_win.winfo_screenheight() // 2) - (180 // 2)
    progress_win.geometry(f"450x180+{x}+{y}")

    ttk.Label(
        progress_win,
        text="⏳ Loading and preprocessing dataset...",
        font=('Segoe UI', 12, 'bold')
    ).pack(pady=(25, 10))

    progress_status = ttk.Label(
        progress_win,
        text="Initializing data generators...",
        font=('Segoe UI', 9)
    )
    progress_status.pack(pady=5)

    progress = ttk.Progressbar(
        progress_win,
        mode="indeterminate",
        bootstyle="info-striped",
        length=400
    )
    progress.pack(pady=15)
    progress.start()

    def process():
        global train_generator, val_generator
        try:
            progress_status.config(text="Creating training data generator...")
            datagen_train = ImageDataGenerator(
                rescale=1./255,
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.05,
                zoom_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest',
                validation_split=0.2
            )

            progress_status.config(text="Creating validation data generator...")
            datagen_val = ImageDataGenerator(rescale=1./255, validation_split=0.2)

            class_order = ['Normal_Road', 'Damage_Road']

            progress_status.config(text="Loading training samples...")
            train_generator = datagen_train.flow_from_directory(
                data_dir,
                target_size=(224, 224),
                batch_size=16,
                class_mode='binary',
                subset='training',
                shuffle=True,
                classes=class_order
            )

            progress_status.config(text="Loading validation samples...")
            val_generator = datagen_val.flow_from_directory(
                data_dir,
                target_size=(224, 224),
                batch_size=16,
                class_mode='binary',
                subset='validation',
                shuffle=False,
                classes=class_order
            )

            class_indices = train_generator.class_indices
            with open(CLASS_IDX_PATH, 'w') as f:
                json.dump(class_indices, f, indent=4)

            log(f"✅ Dataset loaded: {train_generator.samples} training samples")
            log(f"📊 Class indices: {class_indices}")
            messagebox.showinfo("✅ Success", f"Dataset loaded successfully!\n\nTraining samples: {train_generator.samples}\nValidation samples: {val_generator.samples}")
            status_indicator.set_status("● TRAINING READY", 'success')
            speak("Dataset loaded successfully")
        except Exception as e:
            messagebox.showerror("❌ Error loading dataset", str(e))
            log(f"❌ Dataset error: {e}")
        finally:
            progress_win.destroy()

    threading.Thread(target=process, daemon=True).start()


def create_model(pretrained=True):
    global model, fallback_used
    try:
        status_indicator.set_status("● CREATING MODEL", 'warning')
        log("⚙️ Creating model architecture...")

        import tensorflow as tf
        from tensorflow.keras import layers, models
        from tensorflow.keras.applications import MobileNetV2

        log(f"📥 Loading MobileNetV2 (pretrained={pretrained})...")
        base_model = MobileNetV2(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_shape=(224, 224, 3)
        )

        if not hasattr(base_model, "layers"):
            raise TypeError(
                f"Expected base model to be a Keras Model, got {type(base_model).__name__}"
            )

        for layer in base_model.layers:
            layer.trainable = False

        x = layers.GlobalAveragePooling2D()(base_model.output)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        output = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(inputs=base_model.input, outputs=output)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        fallback_used = False
        log("✅ Model created successfully!")
        messagebox.showinfo("✅ Success", "Model architecture created successfully!")
        status_indicator.set_status("● MODEL READY", 'success')
        speak("Model created successfully")

        return model

    except Exception as e:
        messagebox.showerror("❌ Model Error", str(e))
        log(f"❌ Model creation failed: {e}")
        status_indicator.set_status("● ERROR", 'danger')
        return None


def load_model_from_file():
    global model, fallback_used
    if os.path.exists(MODEL_PATH):
        try:
            status_indicator.set_status("● LOADING MODEL", 'warning')
            log("📥 Loading model from disk...")
            model = keras.models.load_model(MODEL_PATH)
            fallback_used = False
            messagebox.showinfo("✅ Model Loaded", f"Model loaded successfully from:\n{MODEL_PATH}")
            log(f"✅ Model loaded from disk")
            status_indicator.set_status("● MODEL READY", 'success')
            speak("Model loaded successfully")
            return
        except Exception as e:
            messagebox.showerror("❌ Load Error", str(e))
            log(f"❌ Model load error: {e}")
            return
    else:
        log("⚠️ Model file not found, creating fallback...")
        messagebox.showwarning(
            "⚠️ Model not found",
            "No trained model found. Creating a pretrained MobileNetV2 fallback model."
        )
        model = create_model(pretrained=True)
        if model is not None:
            try:
                model.save(MODEL_PATH)
                fallback_used = True
                log(f"✅ Fallback model created")
                messagebox.showinfo(
                    "✅ Fallback Model Ready",
                    "A pretrained fallback model was created!\nYou can test images now."
                )
                speak("Fallback model created")
            except Exception as e:
                log(f"❌ Could not save fallback: {e}")


def train_model():
    global train_generator, val_generator, model, fallback_used

    import tensorflow as tf
    from tensorflow import keras

    if train_generator is None or val_generator is None:
        messagebox.showerror("❌ Error", "Please load the dataset first.")
        return

    if model is None or not isinstance(model, tf.keras.Model):
        log("⚠️ Model not initialized properly. Recreating MobileNetV2 model...")
        model = create_model(pretrained=True)
        if model is None:
            messagebox.showerror("❌ Error", "Model creation failed.")
            return

    try:
        epochs = simpledialog.askinteger(
            "Training Epochs",
            "Enter number of epochs:",
            initialvalue=10,
            minvalue=1,
            maxvalue=200
        )
        if epochs is None:
            return
    except Exception:
        epochs = 10

    # Animated training window
    training_win = ttk.Toplevel(root)
    training_win.title("🚀 Training Model")
    training_win.geometry("550x220")
    training_win.transient(root)
    training_win.grab_set()

    # Center window
    training_win.update_idletasks()
    x = (training_win.winfo_screenwidth() // 2) - (550 // 2)
    y = (training_win.winfo_screenheight() // 2) - (220 // 2)
    training_win.geometry(f"550x220+{x}+{y}")

    ttk.Label(
        training_win,
        text="🧠 Neural Network Training in Progress",
        font=('Segoe UI', 14, 'bold')
    ).pack(pady=(25, 5))

    train_status = ttk.Label(
        training_win,
        text="Initializing training process...",
        font=('Segoe UI', 10)
    )
    train_status.pack(pady=5)

    epoch_label = ttk.Label(
        training_win,
        text="Epoch 0 / " + str(epochs),
        font=('Segoe UI', 9),
        bootstyle='secondary'
    )
    epoch_label.pack(pady=3)

    progress = ttk.Progressbar(
        training_win,
        mode="indeterminate",
        bootstyle="success-striped",
        length=500
    )
    progress.pack(pady=15)
    progress.start()

    def process():
        global model, fallback_used
        try:
            status_indicator.set_status("● TRAINING", 'warning')
            log("🚀 Training started...")
            train_status.config(text="Phase 1: Training head layers...")

            history1 = model.fit(
                train_generator,
                validation_data=val_generator,
                epochs=max(2, int(epochs / 2))
            )
            log("✅ Head training complete")

            train_status.config(text="Phase 2: Fine-tuning MobileNetV2 base...")

            base_model = None
            for layer in model.layers:
                if isinstance(layer, tf.keras.Model) and 'mobilenet' in layer.name.lower():
                    base_model = layer
                    break

            if base_model:
                for layer in base_model.layers[-30:]:
                    layer.trainable = True
                model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                    loss='binary_crossentropy',
                    metrics=['accuracy']
                )
                history2 = model.fit(
                    train_generator,
                    validation_data=val_generator,
                    epochs=epochs - max(2, int(epochs / 2))
                )
                log("✅ Fine-tuning complete")
            else:
                log("⚠️ Warning: Could not find MobileNetV2 base, skipping fine-tuning.")
                history2 = history1

            model.save(MODEL_PATH)
            fallback_used = False
            log(f"💾 Model saved to disk: {MODEL_PATH}")

            train_status.config(text="📊 Evaluating model performance...")
            val_steps = int(np.ceil(val_generator.samples / val_generator.batch_size))
            preds = model.predict(val_generator, steps=val_steps, verbose=0)
            pred_labels = (preds.flatten() >= 0.5).astype(int)
            true_labels = val_generator.classes[:len(pred_labels)]

            with open(CLASS_IDX_PATH, 'r') as f:
                class_map = json.load(f)
            inv_map = {v: k for k, v in class_map.items()}
            target_names = [inv_map[i] for i in sorted(inv_map.keys())]

            report = classification_report(
                true_labels, pred_labels, target_names=target_names, digits=4
            )
            cm = confusion_matrix(true_labels, pred_labels)
            log("📊 Classification Report:\n" + report)
            print("Classification Report:\n", report)
            print("Confusion Matrix:\n", cm)

            # Enhanced plot styling
            acc = history1.history['accuracy'] + history2.history.get('accuracy', [])
            val_acc = history1.history['val_accuracy'] + history2.history.get('val_accuracy', [])
            loss = history1.history['loss'] + history2.history.get('loss', [])
            val_loss = history1.history['val_loss'] + history2.history.get('val_loss', [])

            plt.style.use('dark_background')
            fig = plt.figure(figsize=(14, 5))
            fig.patch.set_facecolor('#1a1d23')

            ax1 = plt.subplot(1, 2, 1)
            ax1.plot(acc, label='Train Accuracy', linewidth=3, color='#00ff88', marker='o', markersize=4)
            ax1.plot(val_acc, label='Val Accuracy', linewidth=3, color='#00ccff', marker='s', markersize=4)
            ax1.legend(fontsize=11, framealpha=0.9)
            ax1.set_title('Model Accuracy', fontsize=16, fontweight='bold', pad=15)
            ax1.set_xlabel('Epoch', fontsize=12)
            ax1.set_ylabel('Accuracy', fontsize=12)
            ax1.grid(True, alpha=0.2, linestyle='--')
            ax1.set_facecolor('#2b3e50')

            ax2 = plt.subplot(1, 2, 2)
            ax2.plot(loss, label='Train Loss', linewidth=3, color='#ff6b6b', marker='o', markersize=4)
            ax2.plot(val_loss, label='Val Loss', linewidth=3, color='#ffa500', marker='s', markersize=4)
            ax2.legend(fontsize=11, framealpha=0.9)
            ax2.set_title('Model Loss', fontsize=16, fontweight='bold', pad=15)
            ax2.set_xlabel('Epoch', fontsize=12)
            ax2.set_ylabel('Loss', fontsize=12)
            ax2.grid(True, alpha=0.2, linestyle='--')
            ax2.set_facecolor('#2b3e50')

            plt.tight_layout()
            plt.show()

            messagebox.showinfo(
                "✅ Training Complete",
                f"Training finished successfully!\n\nModel saved at:\n{MODEL_PATH}\n\nFinal accuracy: {val_acc[-1]:.4f}"
            )
            speak("Training completed successfully. Model saved.")
            status_indicator.set_status("● MODEL TRAINED", 'success')

        except Exception as e:
            messagebox.showerror("❌ Training Error", str(e))
            log(f"❌ Training error: {e}")
            status_indicator.set_status("● ERROR", 'danger')
        finally:
            training_win.destroy()

    threading.Thread(target=process, daemon=True).start()


def test_image():
    global model, fallback_used
    if model is None:
        load_model_from_file()
        if model is None:
            return

    file_path = filedialog.askopenfilename(
        title="Select image to test",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not file_path:
        return

    try:
        status_indicator.set_status("● ANALYZING", 'warning')

        # Load and enhance image display
        img = Image.open(file_path).convert("RGB")
        display_img = img.copy()

        # Create thumbnail with better quality
        display_img.thumbnail((900, 600), Image.Resampling.LANCZOS)

        # Add border and shadow effect
        border_size = 10
        bordered_img = Image.new('RGB',
                                 (display_img.width + border_size * 2,
                                  display_img.height + border_size * 2),
                                 color='#374a5e')
        bordered_img.paste(display_img, (border_size, border_size))

        img_tk = ImageTk.PhotoImage(bordered_img)
        image_label.config(image=img_tk, text="")
        image_label.image = img_tk

        # Update image info with animation
        file_size = os.path.getsize(file_path) / 1024
        image_info_label.config(
            text=f"📄 {os.path.basename(file_path)} • {img.width}×{img.height}px • {file_size:.1f} KB"
        )

        # Predict
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        pred = model.predict(img_array, verbose=0)[0][0]
        prob = float(pred)
        prob = max(0.0, min(1.0, prob))
        label_idx = 1 if prob >= 0.5 else 0

        if os.path.exists(CLASS_IDX_PATH):
            with open(CLASS_IDX_PATH, 'r') as f:
                class_map = json.load(f)
            inv_map = {v: k for k, v in class_map.items()}
            label_name = inv_map.get(label_idx, "Unknown")
        else:
            label_name = "DAMAGE DETECTED" if label_idx == 1 else "NORMAL ROAD"

        confidence = prob * 100 if label_idx == 1 else (1 - prob) * 100

        # Smooth animated confidence bar
        def animate_confidence(target):
            current = 0
            step = target / 30
            def update():
                nonlocal current
                if current < target:
                    current = min(current + step, target)
                    conf_value_var.set(current)
                    conf_percent_lbl.config(text=f"{current:.1f}%")
                    root.after(15, update)
                else:
                    conf_value_var.set(target)
                    conf_percent_lbl.config(text=f"{target:.1f}%")
            update()

        animate_confidence(confidence)

        # Update result display with animation
        if fallback_used:
            fallback_badge_var.set("⚠️ Using pretrained fallback model (rough estimate)")
            fallback_badge.pack(pady=(10, 0))
        else:
            fallback_badge_var.set("")
            fallback_badge.pack_forget()

        result_text_var.set(label_name.upper())

        if label_idx == 1:
            result_label.configure(bootstyle="danger")
            conf_progress.configure(bootstyle="danger-striped")
            status_indicator.set_status("● DAMAGE DETECTED", 'danger')
        else:
            result_label.configure(bootstyle="success")
            conf_progress.configure(bootstyle="success-striped")
            status_indicator.set_status("● NO DAMAGE", 'success')

        log(f"✅ Analysis complete: {label_name} ({confidence:.1f}%)")

        speak_text = f"Prediction: {label_name}. Confidence {confidence:.1f} percent."
        if fallback_used:
            speak_text = "Rough estimate. " + speak_text
        speak(speak_text)

    except Exception as e:
        messagebox.showerror("❌ Prediction Error", str(e))
        log(f"❌ Prediction error: {e}")
        status_indicator.set_status("● ERROR", 'danger')


# Create styled buttons with icons
btn_style = {'width': 20, 'padding': (10, 10)}

btn_select = ttk.Button(
    btn_grid,
    text="📁 Select Dataset",
    command=lambda: threading.Thread(target=select_dataset, daemon=True).start(),
    bootstyle='warning-outline',
    **btn_style
)
btn_select.grid(row=0, column=0, padx=5, pady=5, sticky='ew')

btn_load = ttk.Button(
    btn_grid,
    text="📂 Load Dataset",
    command=lambda: threading.Thread(target=load_dataset, daemon=True).start(),
    bootstyle='info-outline',
    **btn_style
)
btn_load.grid(row=0, column=1, padx=5, pady=5, sticky='ew')

btn_create = ttk.Button(
    btn_grid,
    text="⚙️ Create Model",
    command=lambda: create_model(pretrained=True),
    bootstyle='primary-outline',
    **btn_style
)
btn_create.grid(row=1, column=0, padx=5, pady=5, sticky='ew')

btn_load_model = ttk.Button(
    btn_grid,
    text="⬇️ Load Model",
    command=load_model_from_file,
    bootstyle='secondary-outline',
    **btn_style
)
btn_load_model.grid(row=1, column=1, padx=5, pady=5, sticky='ew')

btn_train = ttk.Button(
    btn_grid,
    text="🚀 Train Model",
    command=lambda: threading.Thread(target=train_model, daemon=True).start(),
    bootstyle='success-outline',
    **btn_style
)
btn_train.grid(row=2, column=0, padx=5, pady=5, sticky='ew')

btn_test = ttk.Button(
    btn_grid,
    text="🖼️ Test Image",
    command=test_image,
    bootstyle='danger',
    **btn_style
)
btn_test.grid(row=2, column=1, padx=5, pady=5, sticky='ew')

# Info note with better styling
info_note = ttk.Label(
    control_card,
    text="💡 Dataset structure: dataset/Damage_Road/*.jpg and dataset/Normal_Road/*.jpg",
    wraplength=420,
    bootstyle='secondary',
    font=('Segoe UI', 9)
)
info_note.pack(pady=(15, 5))

# -----------------------
# Activity Log with Syntax Highlighting
# -----------------------
log_card = ttk.Labelframe(
    right_panel,
    text="  📋 ACTIVITY LOG  ",
    bootstyle='dark',
    padding=(15, 10)
)
log_card.pack(fill='both', expand=True)

log_frame = ttk.Frame(log_card)
log_frame.pack(fill='both', expand=True)

log_text = tk.Text(
    log_frame,
    height=12,
    state='disabled',
    wrap='word',
    bg='#1a1d23',
    fg='#00ff88',
    font=('Consolas', 9),
    relief='flat',
    padx=10,
    pady=10
)
log_text.pack(side='left', fill='both', expand=True)

# Configure text tags for colored output
log_text.tag_config("success", foreground="#00ff88")
log_text.tag_config("error", foreground="#ff6b6b")
log_text.tag_config("warning", foreground="#ffa500")
log_text.tag_config("info", foreground="#00ccff")

log_scroll = ttk.Scrollbar(log_frame, orient='vertical', command=log_text.yview)
log_scroll.pack(side='right', fill='y')
log_text.configure(yscrollcommand=log_scroll.set)


def log(text):
    """Enhanced log function with color coding"""
    timestamp = time.strftime('%H:%M:%S')
    log_text.config(state='normal')

    # Determine color based on content
    tag = "info"
    if "✅" in text or "✓" in text:
        tag = "success"
    elif "❌" in text or "✗" in text or "Error" in text:
        tag = "error"
    elif "⚠️" in text or "Warning" in text:
        tag = "warning"

    log_text.insert("end", f"[{timestamp}] ", "info")
    log_text.insert("end", f"{text}\n", tag)
    log_text.see("end")
    log_text.config(state='disabled')


# -----------------------
# Footer with Version Info
# -----------------------
footer_frame = ttk.Frame(root, padding=(30, 10), bootstyle='dark')
footer_frame.pack(fill='x', side='bottom')

footer_text = ttk.Label(
    footer_frame,
    text="⚡ Powered by TensorFlow & MobileNetV2 • Real-time Road Infrastructure Analysis • v1.0.0",
    bootstyle='secondary',
    font=('Segoe UI', 9)
)
footer_text.pack()

# -----------------------
# Initialize with Welcome Animation
# -----------------------
log("🚀 Application initialized and ready")
log("💡 Select a dataset or load a saved model to begin")
log("📡 System status: All systems operational")

# Center window on screen
root.update_idletasks()
width = root.winfo_width()
height = root.winfo_height()
x = (root.winfo_screenwidth() // 2) - (width // 2)
y = (root.winfo_screenheight() // 2) - (height // 2)
root.geometry(f'{width}x{height}+{x}+{y}')

# Welcome message
speak("Welcome to Road Damage Detection System")

root.mainloop()
