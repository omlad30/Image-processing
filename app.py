from flask import Flask, request, jsonify, send_file, render_template, send_from_directory
import os, io, base64, numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from scipy import ndimage
from scipy.fft import fft2, ifft2, fftshift, ifftshift
import cv2

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def pil_to_b64(img):
    buf = io.BytesIO()
    img = img.convert("RGB")
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def b64_to_pil(b64str):
    b64str = b64str.split(",")[1] if "," in b64str else b64str
    return Image.open(io.BytesIO(base64.b64decode(b64str)))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/studio')
def studio():
    return render_template('studio.html')

@app.route('/process', methods=['POST'])
def process():
    data = request.json
    op = data['operation']
    params = data.get('params', {})
    img_b64 = data['image']

    img = b64_to_pil(img_b64)
    arr = np.array(img.convert("RGB"))

    try:
        result = apply_operation(img, arr, op, params)
        return jsonify({'result': pil_to_b64(result), 'status': 'ok'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

def apply_operation(img, arr, op, p):
    if op == 'grayscale':
        return ImageOps.grayscale(img).convert("RGB")

    elif op == 'blur':
        radius = float(p.get('radius', 3))
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    elif op == 'sharpen':
        strength = float(p.get('strength', 2.0))
        kernel = ImageFilter.UnsharpMask(radius=2, percent=int(strength*100), threshold=3)
        return img.filter(kernel)

    elif op == 'edge_detection':
        method = p.get('method', 'canny')
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        if method == 'canny':
            t1, t2 = int(p.get('t1', 50)), int(p.get('t2', 150))
            edges = cv2.Canny(gray, t1, t2)
        elif method == 'sobel':
            sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            edges = np.uint8(np.clip(np.sqrt(sx**2 + sy**2), 0, 255))
        elif method == 'laplacian':
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            edges = np.uint8(np.clip(np.abs(lap), 0, 255))
        else:
            edges = cv2.Canny(gray, 50, 150)
        out = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(out)

    elif op == 'histogram_eq':
        mode = p.get('mode', 'global')
        if mode == 'clahe':
            lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=float(p.get('clip', 2.0)), tileGridSize=(8,8))
            lab[:,:,0] = clahe.apply(lab[:,:,0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            img_ycrcb = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)
            img_ycrcb[:,:,0] = cv2.equalizeHist(img_ycrcb[:,:,0])
            out = cv2.cvtColor(img_ycrcb, cv2.COLOR_YCrCb2RGB)
        return Image.fromarray(out)

    elif op == 'sampling':
        factor = float(p.get('factor', 0.25))
        w, h = img.size
        nw, nh = max(1, int(w * factor)), max(1, int(h * factor))
        method_map = {'nearest': Image.NEAREST, 'bilinear': Image.BILINEAR, 'bicubic': Image.BICUBIC}
        interp = method_map.get(p.get('interp', 'nearest'), Image.NEAREST)
        small = img.resize((nw, nh), interp)
        return small.resize((w, h), interp)

    elif op == 'quantization':
        levels = int(p.get('levels', 4))
        arr_g = np.array(img.convert("RGB"), dtype=np.float32)
        step = 256 / levels
        quantized = np.floor(arr_g / step) * step
        quantized = np.clip(quantized, 0, 255).astype(np.uint8)
        return Image.fromarray(quantized)

    elif op == 'fft_lowpass':
        cutoff = float(p.get('cutoff', 0.1))
        gray = np.array(img.convert("L"), dtype=np.float32)
        F = fftshift(fft2(gray))
        rows, cols = gray.shape
        crow, ccol = rows//2, cols//2
        r = int(cutoff * min(rows, cols) / 2)
        mask = np.zeros((rows, cols), dtype=np.float32)
        y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
        mask[x*x + y*y <= r*r] = 1
        Filt = F * mask
        result = np.abs(ifft2(ifftshift(Filt)))
        result = np.clip(result / result.max() * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(result).convert("RGB")

    elif op == 'restoration':
        method = p.get('method', 'denoise')
        if method == 'denoise':
            out = cv2.fastNlMeansDenoisingColored(arr, None,
                h=int(p.get('strength', 10)),
                hColor=int(p.get('strength', 10)),
                templateWindowSize=7, searchWindowSize=21)
        elif method == 'median':
            ks = int(p.get('ksize', 5))
            if ks % 2 == 0: ks += 1
            out = cv2.medianBlur(arr, ks)
        elif method == 'bilateral':
            out = cv2.bilateralFilter(arr, 9,
                float(p.get('sigma_color', 75)),
                float(p.get('sigma_space', 75)))
        else:
            out = cv2.fastNlMeansDenoisingColored(arr, None, 10, 10, 7, 21)
        return Image.fromarray(out)

    elif op == 'color_processing':
        mode = p.get('mode', 'enhance')
        if mode == 'enhance':
            sat = float(p.get('saturation', 1.5))
            bright = float(p.get('brightness', 1.0))
            contrast = float(p.get('contrast', 1.0))
            result = ImageEnhance.Color(img).enhance(sat)
            result = ImageEnhance.Brightness(result).enhance(bright)
            result = ImageEnhance.Contrast(result).enhance(contrast)
            return result
        elif mode == 'invert':
            return ImageOps.invert(img.convert("RGB"))
        elif mode == 'sepia':
            arr_f = arr.astype(np.float32)
            r = arr_f[:,:,0]*0.393 + arr_f[:,:,1]*0.769 + arr_f[:,:,2]*0.189
            g = arr_f[:,:,0]*0.349 + arr_f[:,:,1]*0.686 + arr_f[:,:,2]*0.168
            b = arr_f[:,:,0]*0.272 + arr_f[:,:,1]*0.534 + arr_f[:,:,2]*0.131
            sepia = np.stack([r, g, b], axis=2)
            sepia = np.clip(sepia, 0, 255).astype(np.uint8)
            return Image.fromarray(sepia)
        elif mode == 'channel_split':
            ch = p.get('channel', 'red')
            r, g, b = img.split()
            zero = Image.new("L", img.size, 0)
            if ch == 'red': return Image.merge("RGB", (r, zero, zero))
            elif ch == 'green': return Image.merge("RGB", (zero, g, zero))
            else: return Image.merge("RGB", (zero, zero, b))
        else:
            return img

    elif op == 'compression':
        quality = int(p.get('quality', 10))
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        result = Image.open(buf).copy()
        return result

    return img

if __name__ == '__main__':
    app.run(debug=True, port=5000)
