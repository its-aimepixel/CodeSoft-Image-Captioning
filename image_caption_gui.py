import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from transformers import BlipProcessor, BlipForConditionalGeneration

# Model load
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

current_caption = ""

# Caption generate function
def choose_image():
    global current_caption

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if not file_path:
        return

    # Image preview
    img = Image.open(file_path)
    img.thumbnail((300, 300))
    photo = ImageTk.PhotoImage(img)

    image_label.config(image=photo)
    image_label.image = photo

    # Generate caption
    image = Image.open(file_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    out = model.generate(**inputs)

    current_caption = processor.decode(
        out[0],
        skip_special_tokens=True
    )

    caption_label.config(
        text="Caption: " + current_caption
    )
    caption_entry.delete(0, tk.END)
    caption_entry.insert(0, current_caption)

# Save caption
def save_caption():
    if current_caption == "":
        messagebox.showwarning(
            "Warning",
            "Generate a caption first!"
        )
        return

    with open("captions.txt", "a") as f:
        f.write(caption_entry.get() + "\n")

    messagebox.showinfo(
        "Saved",
        "Caption saved successfully!"
    )


# GUI Window
root = tk.Tk()
root.title("AI Image Caption Generator")
root.geometry("800x650")
root.resizable(width=False, height=False)

heading = tk.Label(
    root,
    text="AI Image Caption Generator",
    font=("Arial", 20, "bold")
)
heading.pack(pady=20)

btn = tk.Button(
    root,
    text="Choose Image",
    font=("Arial", 12),
    command=choose_image
)
btn.pack()

image_label = tk.Label(root)
image_label.pack(pady=20)

caption_label = tk.Label(
    root,
    text="Caption will appear here",
    font=("Arial", 12),
    wraplength=600
)
caption_label.pack(pady=20)
caption_entry = tk.Entry(root, width=60, font=("Arial", 12))
caption_entry.pack(pady=10)

save_btn = tk.Button(
    root,
    text="Save Caption",
    font=("Arial", 12),
    command=save_caption
)
save_btn.pack()

footer = tk.Label(
    root,
    text="Developed by Aiman Abidi",
    font=("Arial", 10)
)
footer.pack(side="bottom", pady=10)

root.mainloop()