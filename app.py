"""Local web interface for trained SDR-to-HDR conversion."""

import json
import os
import re
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

from hdr_color import pq_rec2020_to_linear_srgb, pq_to_nits, tone_map_for_sdr
from sdr_hdr_model import load_trained_model, predict_hdr_pq, predict_hdr_pq_sota


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "inference_results" / "website"
MODEL_PATH = ROOT / "checkpoints" / "hdrtv1k_pq_rgb" / "final_model" / "model.pt"
PIX2PIX_MODEL_PATH = ROOT / "checkpoints" / "hdrtv1k_pix2pix" / "final_model" / "model.pt"
DIFFUSION_MODEL_PATH = (
    ROOT / "checkpoints" / "hdrtv1k_diffusion" / "final_model" / "model.pt"
)
SOTA_MODEL_PATH = (
    ROOT / "checkpoints" / "hdrtv1k_sota" / "final_model" / "model.pt"
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
MODEL_MTIME_NS = None
PIX2PIX_MODEL = None
PIX2PIX_MODEL_MTIME_NS = None
DIFFUSION_MODEL = None
DIFFUSION_MODEL_MTIME_NS = None
SOTA_MODEL = None
SOTA_MODEL_MTIME_NS = None
MODEL_PATHS = {
    "supervised": MODEL_PATH,
    "pix2pix": PIX2PIX_MODEL_PATH,
    "diffusion": DIFFUSION_MODEL_PATH,
    "sota": SOTA_MODEL_PATH,
}
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RESULT_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def get_model(model_name: str = "supervised"):
    global MODEL, MODEL_MTIME_NS
    global PIX2PIX_MODEL, PIX2PIX_MODEL_MTIME_NS
    global DIFFUSION_MODEL, DIFFUSION_MODEL_MTIME_NS
    global SOTA_MODEL, SOTA_MODEL_MTIME_NS
    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown SDR-to-HDR model: {model_name}")
    model_path = {
        "supervised": MODEL_PATH,
        "pix2pix": PIX2PIX_MODEL_PATH,
        "diffusion": DIFFUSION_MODEL_PATH,
        "sota": SOTA_MODEL_PATH,
    }[model_name]
    cached_models = {
        "supervised": (MODEL, MODEL_MTIME_NS),
        "pix2pix": (PIX2PIX_MODEL, PIX2PIX_MODEL_MTIME_NS),
        "diffusion": (DIFFUSION_MODEL, DIFFUSION_MODEL_MTIME_NS),
        "sota": (SOTA_MODEL, SOTA_MODEL_MTIME_NS),
    }
    model, model_mtime_ns = cached_models[model_name]

    if model_path.is_file():
        checkpoint_mtime = model_path.stat().st_mtime_ns
        if model is None or checkpoint_mtime != model_mtime_ns:
            model = load_trained_model(model_path, DEVICE)
            model_mtime_ns = checkpoint_mtime
            print(
                f"[INFO] Loaded {model_name} SDR-to-HDR model on {DEVICE}.",
                flush=True,
            )
        if model_name == "supervised":
            MODEL, MODEL_MTIME_NS = model, model_mtime_ns
        elif model_name == "pix2pix":
            PIX2PIX_MODEL, PIX2PIX_MODEL_MTIME_NS = model, model_mtime_ns
        elif model_name == "sota":
            SOTA_MODEL, SOTA_MODEL_MTIME_NS = model, model_mtime_ns
        else:
            DIFFUSION_MODEL, DIFFUSION_MODEL_MTIME_NS = model, model_mtime_ns
    return model


def json_bytes(data: dict) -> bytes:
    return json.dumps(data).encode("utf-8")


def encode_image(extension: str, image: np.ndarray, *params: int) -> bytes:
    success, encoded = cv2.imencode(extension, image, list(params))
    if not success:
        raise OSError(f"OpenCV could not encode {extension} image.")
    return encoded.tobytes()


def parse_upload(body: bytes, content_type: str) -> tuple[str, bytes, str]:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii")
        + body
    )
    if not message.is_multipart():
        raise ValueError("Upload must use multipart form data.")

    uploaded_file = None
    model_name = "supervised"
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if name == "image" and filename:
            uploaded_file = (Path(filename.replace("\\", "/")).name, payload)
        elif name == "model":
            model_name = payload.decode("utf-8").strip()

    if uploaded_file is None or not uploaded_file[1]:
        raise ValueError("Choose an image before converting.")
    filename, image_bytes = uploaded_file
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Use a PNG, JPEG, WebP, or BMP image.")
    return filename, image_bytes, model_name


class ConversionHandler(BaseHTTPRequestHandler):
    server_version = "SDRtoHDR/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_file(ROOT / "website" / "index.html", "text/html; charset=utf-8")
        elif parsed.path == "/api/status":
            models = {}
            for name in ("supervised", "pix2pix", "diffusion", "sota"):
                try:
                    models[name] = {"ready": get_model(name) is not None}
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                    print(f"[ERROR] Could not load {name} model: {error}", flush=True)
                    models[name] = {"ready": False, "error": str(error)}
            model_ready = models["supervised"]["ready"]
            self.send_json(
                200,
                {
                    "model_ready": model_ready,
                    "models": models,
                    "device": str(DEVICE),
                    "error": None
                    if model_ready
                    else "Train the selected model before converting.",
                },
            )
        elif parsed.path == "/styles.css":
            self.send_file(ROOT / "website" / "styles.css", "text/css; charset=utf-8")
        elif parsed.path == "/app.js":
            self.send_file(ROOT / "website" / "app.js", "text/javascript; charset=utf-8")
        elif parsed.path.startswith("/preview/"):
            self.send_result(parsed.path.removeprefix("/preview/"), "preview.png", "image/png")
        elif parsed.path.startswith("/source/"):
            self.send_result(parsed.path.removeprefix("/source/"), "source.png", "image/png")
        elif parsed.path.startswith("/download/"):
            self.send_result(
                parsed.path.removeprefix("/download/"),
                "converted.hdr",
                "image/vnd.radiance",
                attachment=True,
            )
        else:
            self.send_error(404, "Not found.")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/convert":
            self.send_error(404, "Not found.")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid upload size."})
            return
        if content_length <= 0:
            self.send_json(400, {"error": "Choose an image before converting."})
            return
        content_type = self.headers.get("Content-Type", "")
        try:
            filename, image_bytes, model_name = parse_upload(
                self.rfile.read(content_length), content_type
            )
            if model_name not in MODEL_PATHS:
                raise ValueError(
                    "Choose the supervised model, Pix2Pix GAN, conditional diffusion, or SOTA diffusion model."
                )
            model = get_model(model_name)
            if model is None:
                training_script = (
                    "train_sota_diffusion.py"
                    if model_name == "sota"
                    else "train_diffusion_hdr.py"
                    if model_name == "diffusion"
                    else "train_pix2pix_hdr.py"
                    if model_name == "pix2pix"
                    else "train_gm_diffusion.py"
                )
                self.send_json(
                    503,
                    {
                        "error": (
                            f"The {model_name} model has not been trained yet. "
                            f"Run {training_script} before converting with this model."
                        )
                    },
                )
                return
            encoded_input = np.frombuffer(image_bytes, dtype=np.uint8)
            image_bgr = cv2.imdecode(encoded_input, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise ValueError("Could not read that image. Try a PNG or JPEG file.")
            if image_bgr.shape[0] * image_bgr.shape[1] > MAX_IMAGE_PIXELS:
                raise ValueError("Image resolution is too large. Maximum is 20 megapixels.")

            sdr_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            # Route to the appropriate inference function
            if model_name == "sota":
                predicted_hdr_pq = predict_hdr_pq_sota(model, sdr_rgb, DEVICE)
            else:
                predicted_hdr_pq = predict_hdr_pq(model, sdr_rgb, DEVICE)
            hdr_linear_srgb = pq_rec2020_to_linear_srgb(predicted_hdr_pq)
            hdr_bgr = cv2.cvtColor(hdr_linear_srgb, cv2.COLOR_RGB2BGR)

            preview_hdr = tone_map_for_sdr(hdr_linear_srgb)
            max_preview_width = 900
            scale = min(1.0, max_preview_width / sdr_rgb.shape[1])
            preview_size = (
                max(1, round(sdr_rgb.shape[1] * scale)),
                max(1, round(sdr_rgb.shape[0] * scale)),
            )
            sdr_preview = cv2.resize(sdr_rgb, preview_size, interpolation=cv2.INTER_AREA)
            hdr_preview = cv2.resize(preview_hdr, preview_size, interpolation=cv2.INTER_AREA)
            source_preview_bgr = cv2.cvtColor(
                (sdr_preview * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            )
            preview_bgr = cv2.cvtColor(
                (hdr_preview * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            )

            result_id = uuid.uuid4().hex
            result_dir = RESULTS_DIR / result_id
            result_dir.mkdir(parents=True, exist_ok=False)
            hdr_path = result_dir / "converted.hdr"
            preview_path = result_dir / "preview.png"
            source_path = result_dir / "source.png"
            hdr_path.write_bytes(encode_image(".hdr", hdr_bgr))
            preview_path.write_bytes(encode_image(".png", preview_bgr))
            source_path.write_bytes(encode_image(".png", source_preview_bgr))
            self.send_json(
                200,
                {
                    "id": result_id,
                    "filename": Path(filename).stem
                    + {
                        "supervised": "_hdr.hdr",
                        "pix2pix": "_pix2pix_hdr.hdr",
                        "diffusion": "_diffusion_hdr.hdr",
                        "sota": "_sota_hdr.hdr",
                    }[model_name],
                    "model": model_name,
                    "width": int(image_bgr.shape[1]),
                    "height": int(image_bgr.shape[0]),
                    "peak_nits": float(np.max(pq_to_nits(predicted_hdr_pq))),
                    "preview_url": f"/preview/{result_id}",
                    "source_url": f"/source/{result_id}",
                    "download_url": f"/download/{result_id}",
                },
            )
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
        except (OSError, cv2.error, RuntimeError) as error:
            print(f"[ERROR] Conversion failed: {error}", flush=True)
            self.send_json(500, {"error": f"AI conversion failed: {error}"})

    def send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self.send_error(404, "Website file not found.")
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def send_result(
        self,
        result_id: str,
        filename: str,
        content_type: str,
        attachment: bool = False,
    ) -> None:
        if not RESULT_ID_PATTERN.fullmatch(result_id):
            self.send_error(404, "Result not found.")
            return
        path = RESULTS_DIR / result_id / filename
        if not path.is_file():
            self.send_error(404, "Result not found.")
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment:
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{path.name}"',
            )
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status: int, data: dict) -> None:
        content = json_bytes(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {format_string % args}", flush=True)


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("PORT", "8001"))
    if get_model() is None:
        print(
            "[WARN] No trained AI model found. Train it with train_6gb.bat; "
            "conversion is disabled until training completes.",
            flush=True,
        )
    server = HTTPServer((host, port), ConversionHandler)
    print(f"SDR to HDR website running at http://{host}:{port}", flush=True)
    print("Press Ctrl+C to stop the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping website server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
