import gradio as gr
import subprocess
import os

def process_swap(mode, source_imgs, target_file, face_mode, enhancer_blend):
    if not source_imgs or target_file is None:
        return None
    
    src_paths = [img.name if hasattr(img, 'name') else img for img in source_imgs]
    
    ext = ".png" if mode == "Image Swap" else ".mp4"
    output_path = f"/content/output_final{ext}"
    if os.path.exists(output_path):
        os.remove(output_path)

    cmd = [
        "python", "/content/facefusion/facefusion.py", "headless-run",
        "-t", target_file,
        "-o", output_path,
        "--face-swapper-model", "simswap_512",
        "--face-detector-model", "yoloface",
        "--face-enhancer-model", "codeformer",
        "--face-enhancer-blend", str(int(enhancer_blend)),
        "--face-selector-mode", "many" if face_mode == "All Faces (Auto-Detect Multiple)" else "one",
        "--execution-providers", "cuda"
    ]
    
    for s in src_paths:
        cmd.extend(["-s", s])
    
    subprocess.run(cmd)
    return output_path

with gr.Blocks(title="Jutt Bhai Realistic FaceSwap") as app:
    gr.Markdown("## 🎬 Realistic Image & Video Face Swap (Multiple Auto-Detect)")
    
    mode = gr.Radio(["Video Swap", "Image Swap"], value="Video Swap", label="1. Kya Swap Karna Hai?")
    face_mode = gr.Radio(
        ["All Faces (Auto-Detect Multiple)", "Single Main Face"],
        value="All Faces (Auto-Detect Multiple)",
        label="2. Face Detection Mode"
    )
    
    with gr.Row():
        src_input = gr.File(file_count="multiple", file_types=["image"], label="3. Source Photos (1 ya Multiple Chehre Upload Karein)")
        target_vid = gr.Video(label="4A. Target Video (Agar Video Swap select kiya hai)")
        target_img = gr.Image(type="filepath", label="4B. Target Photo (Agar Image Swap select kiya hai)")
    
    blend_slider = gr.Slider(
        minimum=0, maximum=100, value=75, step=5,
        label="Natural Skin Quality (75 par skin pores sabse real lagti hai)"
    )
    
    run_btn = gr.Button("🚀 Face Swap Shuru Karein", variant="primary")
    
    with gr.Row():
        out_vid = gr.Video(label="Final Realistic Video")
        out_img = gr.Image(label="Final Realistic Photo")

    def router(mode, source_imgs, target_vid, target_img, face_mode, enhancer_blend):
        target = target_vid if mode == "Video Swap" else target_img
        res = process_swap(mode, source_imgs, target, face_mode, enhancer_blend)
        if mode == "Video Swap":
            return res, None
        else:
            return None, res

    run_btn.click(
        fn=router,
        inputs=[mode, src_input, target_vid, target_img, face_mode, blend_slider],
        outputs=[out_vid, out_img]
    )

app.launch(share=True)
