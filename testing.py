import sys
from dataset_index import CLASSES
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
try:
    model = load_model(sys.argv[1] if len(sys.argv) > 1 else 'trained_model_DNN1.h5', compile=False)
except Exception as e:
    print(f"Failed to load model: {e}")
    raise SystemExit(1)

# Disease info
class_names = CLASSES
disease_info = {
    "Late Blight": {
        "problem": "Caused by Phytophthora infestans. Leads to leaf decay, black lesions, and crop loss.",
        "measures": "- Remove infected plants\n- Apply fungicides (e.g., chlorothalonil)\n- Rotate crops annually"
    },
    "Early Blight": {
        "problem": "Caused by Alternaria solani. Results in brown spots with concentric rings, leading to defoliation and yield loss.",
        "measures": "- Use resistant varieties\n- Avoid overhead irrigation\n- Apply protective fungicides"
    },
    "Healthy": {
        "problem": "The leaf is healthy with no signs of disease.",
        "measures": "- Maintain good field hygiene\n- Monitor crops regularly"
    }
}

# Global state
selected_image_path = ""
predicted_class = ""

# Helper functions
def path_to_tensor(img_path, width=224, height=224):
    img = image.load_img(img_path, target_size=(width, height))
    x = image.img_to_array(img)
    return np.expand_dims(x, axis=0)

def predict(img_path):
    global predicted_class
    try:
        tensor = path_to_tensor(img_path).astype('float32') / 255
        prediction = model.predict(tensor)
        class_index = np.argmax(prediction, axis=1)[0]
        predicted_class = class_names[class_index]
        return predicted_class
    except Exception as e:
        print(f"Prediction error: {e}")
        predicted_class = "Error"
        return "Error"

def set_background(window):
    try:
        bg_img = Image.open("photo.jpg").resize((1200, 900))
        bg = ImageTk.PhotoImage(bg_img)
        bg_label = tk.Label(window, image=bg)
        bg_label.image = bg
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    except:
        window.configure(bg="lightgreen")

# Custom Dialog (Modern look)
class CustomDialog(tk.Toplevel):
    def __init__(self, parent, message, title, button_text, bg_color="white", text_color="black"):
        super().__init__(parent)
        self.title(title)
        self.geometry("400x200")
        self.configure(bg=bg_color)

        self.message = message
        self.button_text = button_text
        self.bg_color = bg_color
        self.text_color = text_color

        self.create_widgets()
        self.grab_set()  # Make dialog modal

    def create_widgets(self):
        message_label = tk.Label(self, text=self.message, font=("Times New Roman", 16), bg=self.bg_color, fg=self.text_color)
        message_label.pack(pady=20)
        action_button = tk.Button(self, text=self.button_text, font=("Times New Roman", 16), bg="#4CAF50", fg="white", command=self.destroy)
        action_button.pack(pady=20)

def show_custom_dialog(parent, message, title, button_text, bg_color="white", text_color="black"):
    dialog = CustomDialog(parent, message, title, button_text, bg_color, text_color)

# ---------- Window 1 ----------
def open_window_1():
    root = tk.Tk()
    root.title("Welcome")
    root.geometry("1200x900")
    set_background(root)

    tk.Label(root, text="Potato Leaf Disease Classifier", font=("Times New Roman", 28, "bold"), bg="white").pack(pady=100)
    tk.Button(root, text="Start", font=("Times New Roman", 18), bg="#4CAF50", fg="white", width=20, command=lambda: [root.destroy(), open_window_2()]).pack()

    root.mainloop()

# ---------- Window 2 ----------
def open_window_2():
    window2 = tk.Tk()
    window2.title("Image Selection & Prediction")
    window2.geometry("1200x900")
    set_background(window2)

    def select_image():
        global selected_image_path
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.JPG *.png *.jpeg")])
        if file_path:
            selected_image_path = file_path
            img = Image.open(file_path).resize((500, 400))
            img_tk = ImageTk.PhotoImage(img)
            image_label.config(image=img_tk)
            image_label.image = img_tk
            class_name = predict(file_path)
            result_label.config(text=f"Predicted: {class_name}", bg="white")
        else:
            show_custom_dialog(window2, "No image selected. Please choose an image.", "Error", "OK", bg_color="#f8d7da", text_color="red")

    def next_window():
        if not selected_image_path:
            show_custom_dialog(window2, "Please select an image first.", "No Image Selected", "OK", bg_color="#f9f9f9", text_color="black")
            return
        window2.destroy()
        open_window_3()

    tk.Label(window2, text="Select an Image for Classification", font=("Times New Roman", 22, "bold"), bg="white").pack(pady=30)
    tk.Button(window2, text="Choose Image", font=("Times New Roman", 16), bg="#2196F3", fg="white", command=select_image).pack(pady=10)

    image_label = tk.Label(window2, bg="white")
    image_label.pack(pady=20)

    result_label = tk.Label(window2, text="", font=("Times New Roman", 16), bg="white", fg="blue")
    result_label.pack(pady=10)

    tk.Button(window2, text="Next", font=("Times New Roman", 16), bg="#4CAF50", fg="white", command=next_window).pack(pady=20)

    window2.mainloop()

# ---------- Window 3 ----------
def open_window_3():
    window3 = tk.Tk()
    window3.title("Disease Information")
    window3.geometry("1200x900")
    set_background(window3)

    tk.Label(window3, text="Disease Details", font=("Times New Roman", 26, "bold"), bg="white").pack(pady=40)
    info = disease_info.get(predicted_class, {"problem": "N/A", "measures": "N/A"})

    tk.Label(window3, text=f"Prediction: {predicted_class}", font=("Times New Roman", 20), bg="white", fg="blue").pack(pady=10)
    tk.Label(window3, text="🩺 Problem Description:", font=("Times New Roman", 18, "underline"), bg="white").pack(pady=10)
    tk.Message(window3, text=info["problem"], font=("Times New Roman", 16), bg="white", width=1000).pack(pady=5)
    tk.Label(window3, text="✅ Measures to Take:", font=("Times New Roman", 18, "underline"), bg="white").pack(pady=10)
    tk.Message(window3, text=info["measures"], font=("Times New Roman", 16), bg="white", width=1000).pack(pady=5)

    def restart():
        global selected_image_path, predicted_class
        selected_image_path = ""
        predicted_class = ""
        window3.destroy()
        open_window_1()

    tk.Button(window3, text="Select next image", font=("Times New Roman", 16), bg="#2196F3", fg="white", command=restart).pack(pady=30)

    window3.mainloop()

# ---------- Start App ----------
open_window_1()
