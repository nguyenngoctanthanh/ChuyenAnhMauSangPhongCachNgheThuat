import cv2
import numpy as np
import gradio as gr
import os

IMG_SIZE = 512

STYLES = {
    "Candy": ("model/candy.t7", "style_images/candy.jpg"),
    "composition":("model/composition.t7","style_images/composition.jpg"),
    "La Muse": ("model/la_muse.t7", "style_images/la_muse.jpg"),
    "The_wave": ("model/the_wave.t7", "style_images/the_wave.jpg"),
    "The_scream": ("model/the_scream.t7", "style_images/the_scream.jpg"),
    "Feathers": ("model/feathers.t7", "style_images/feathers.jpg"),
    "Mosaic": ("model/mosaic.t7", "style_images/mosaic.jpg"),
    "Starry Night": ("model/starry_night.t7", "style_images/starry_night.jpg"),
    "Udnie": ("model/udnie.t7", "style_images/udnie.jpg"),
}

def load_style_image(style_name, custom_style):
    if custom_style is not None:
        if custom_style.dtype != np.uint8:
            custom_style = (custom_style * 255).astype(np.uint8)
        return custom_style

    path = STYLES[style_name][1]
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def apply_style(content_img, style_name, strength):

    if content_img is None:
        return None, " Chưa có ảnh gốc"

    if content_img.dtype != np.uint8:
        content_img = (content_img * 255).astype(np.uint8)

    model_path = STYLES[style_name][0]
    if not os.path.exists(model_path):
        return None, "Không tìm thấy model"

    net = cv2.dnn.readNetFromTorch(model_path)

    h0, w0 = content_img.shape[:2]
    img_resized = cv2.resize(content_img, (IMG_SIZE, IMG_SIZE))
    img_bgr = cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)

    blob = cv2.dnn.blobFromImage(
        img_bgr,
        1.0,
        (IMG_SIZE, IMG_SIZE),
        (103.939, 116.779, 123.680),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)
    output = net.forward()[0]

    output[0] += 103.939
    output[1] += 116.779
    output[2] += 123.680
    output = output.transpose(1, 2, 0)
    output = np.clip(output, 0, 255).astype(np.uint8)

    output = cv2.resize(output, (w0, h0))
    result = cv2.addWeighted(content_img, 1 - strength, output, strength, 0)

    return result, "Hoàn tất"

with gr.Blocks() as demo:

    gr.HTML("""
    <style>
        body { background-color: #0f172a; color: #e5e7eb; }
        .gradio-container { background-color: #0f172a; }
        h1, h2, h3, label { color: #e5e7eb !important; }
        button { background: linear-gradient(90deg, #6366f1, #8b5cf6) !important; color: white !important; }
    </style>
    """)

    gr.Markdown("#  Fast Neural Style Transfer (.t7)")
    gr.Markdown("**Chụp ảnh webcam – Upload ảnh – So sánh phong cách nghệ thuật**")

    with gr.Row():
        with gr.Column():
            gr.Markdown("## 1️⃣ Ảnh gốc (Upload hoặc Webcam)")
            content_img = gr.Image(
                type="numpy",
                sources=["upload", "webcam"],
                label="Ảnh gốc"
            )

        with gr.Column():
            gr.Markdown("## 2️⃣ Ảnh phong cách (tham chiếu)")
            custom_style = gr.Image(
                type="numpy",
                label="Tải ảnh phong cách (tuỳ chọn)"
            )
            style_img = gr.Image(type="numpy", interactive=False)

        with gr.Column():
            gr.Markdown("## 3️⃣ Kết quả")
            output_img = gr.Image(type="numpy")

    style_choice = gr.Dropdown(
        choices=list(STYLES.keys()),
        value="Candy",
        label="🎨 Chọn phong cách (model .t7)"
    )

    strength = gr.Slider(0.1, 1.0, 0.8, step=0.1, label="🎚 Cường độ phong cách")

    run_btn = gr.Button("✨ Chuyển ảnh")
    status = gr.Markdown("")

    style_choice.change(
        fn=load_style_image,
        inputs=[style_choice, custom_style],
        outputs=style_img
    )

    custom_style.change(
        fn=load_style_image,
        inputs=[style_choice, custom_style],
        outputs=style_img
    )

    run_btn.click(
        fn=apply_style,
        inputs=[content_img, style_choice, strength],
        outputs=[output_img, status]
    )

    demo.load(
        fn=load_style_image,
        inputs=[style_choice, custom_style],
        outputs=style_img
    )

if __name__ == "__main__":
    demo.launch()
