import argparse
import os
import re
import ssl

import certifi
import cv2
import easyocr

# On macOS python.org builds the system CA store is often empty, so easyOCR's
# model download fails with "CERTIFICATE_VERIFY_FAILED". Point Python's default
# HTTPS context at certifi's bundled CA list so the download works.
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# -----------------------------------------------------------------------------
# Car number-plate detection for a photo or a video.
#
# On a video it scans frame by frame and, the moment a detected plate is read
# as a VALID car number, it freezes the video and saves a screenshot.
#
#   python videoWork.py                      # default: video/car_video.mp4
#   python videoWork.py --video video/car_video.mp4
#   python videoWork.py --camera 0           # live webcam
#   python videoWork.py --photo images/lamba.jpeg
#   python videoWork.py --video ... --no-stop  # don't stop, just keep playing
#
# Press "q" to quit a video/camera window.
# -----------------------------------------------------------------------------

# Haar cascade for license plates, bundled with OpenCV.
PLATE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'

# Where frozen-frame screenshots are written: a folder inside the project,
# next to this script, regardless of where python is launched from.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_DIR = os.path.join(PROJECT_DIR, 'screenshots')

# Ukrainian standard plate: 2 letters + 4 digits + 2 letters, e.g. AA1234BB.
# Only the Latin look-alike letters that Ukrainian plates actually use.
UA_PLATE_RE = re.compile(r'^[ABCEHIKMOPTX]{2}\d{4}[ABCEHIKMOPTX]{2}$')

# Common US state plate layouts (they vary a lot, 5-8 chars, few digits):
#   ABC1234 / ABC123, 1ABC234, M44RZU, 123ABC, 7XYZ123, AB12345 ...
US_PLATE_RES = [
    re.compile(r'^[A-Z]{3}\d{3,4}$'),       # ABC123, ABC1234
    re.compile(r'^\d{3}[A-Z]{3}$'),         # 123ABC
    re.compile(r'^\d[A-Z]{3}\d{3}$'),       # 7ABC123 (California)
    re.compile(r'^[A-Z]\d{2}[A-Z]{3}$'),    # M44RZU
    re.compile(r'^[A-Z]{2}\d{4,5}$'),       # AB1234, AB12345
    re.compile(r'^\d[A-Z]{2}\d{4}$'),       # 1AB2345
]

# Lazily created so the heavy easyOCR / torch model loads only when needed.
_reader = None


def normalize_plate(text):
    """Strip separators and upper-case so OCR text can be validated.

    Plates are often printed/read with a space, dash or dot between the
    groups, e.g. "M44-RZU", "M44.RZU", "M44 RZU" or "M44'RZU". All of these
    normalise to the same bare "M44RZU".
    """
    return re.sub(r'[^A-Za-z0-9]', '', text).upper()


def is_car_number(text):
    """True only if the OCR text looks like a real car number plate.

    Accepts the strict Ukrainian format (AA1234BB), common US state layouts
    (e.g. M44RZU, ABC1234, 7XYZ123), or, as a general fallback, any 5-8
    character alphanumeric string that mixes letters and digits. This is what
    stops the video from freezing on random text while still catching the many
    US plates that have only one or two digits.
    """
    # Reject obvious OCR garbage: a real plate read only has letters, digits and
    # the usual separators. Stray symbols ($, %, etc.) mean a bad read, e.g.
    # "nnn pae $ 5" -> NNNPAE5, which must NOT be treated as a plate.
    if re.search(r"[^A-Za-z0-9\s\-\.']", text):
        return False

    plate = normalize_plate(text)
    if not 5 <= len(plate) <= 8:
        return False
    if UA_PLATE_RE.match(plate):
        return True
    if any(pattern.match(plate) for pattern in US_PLATE_RES):
        return True
    # General fallback for layouts not listed above: a plausible plate needs at
    # least 2 letters AND at least 2 digits (so near-word misreads such as
    # NNNPAE5 with a single digit are rejected).
    letters = sum(c.isalpha() for c in plate)
    digits = sum(c.isdigit() for c in plate)
    return letters >= 2 and digits >= 2


def get_reader():
    """Create the easyOCR reader once (loading the model is slow)."""
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(['en'])
    return _reader


def read_plate_text(plate_img):
    """Run OCR on a cropped plate image and return the recognised text."""
    if plate_img is None or plate_img.size == 0:
        return ''

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    # Upscale small crops – OCR is much more reliable on larger characters.
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    results = get_reader().readtext(gray)
    # Join every recognised token into one plate string.
    text = ' '.join(token for (_box, token, _conf) in results).strip()
    return text


def detect_plates(frame, cascade):
    """Return the plate bounding boxes found in a BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    plates = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 20),
    )
    return plates


def crop_with_padding(frame, box, pad=5):
    """Crop a box out of the frame with a little padding, clamped to bounds."""
    x, y, w, h = box
    h_img, w_img = frame.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    return frame[y1:y2, x1:x2]


def annotate(frame, box, text=''):
    """Draw the plate rectangle and, if present, its recognised text."""
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if text:
        cv2.putText(
            frame, text, (x, max(0, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2,
        )


def process_photo(path, use_ocr=True):
    """Detect (and optionally read) plates on a single image."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Could not open image: {path}')

    cascade = cv2.CascadeClassifier(PLATE_CASCADE_PATH)
    plates = detect_plates(img, cascade)
    print(f'Found {len(plates)} plate(s) in {path}')

    for box in plates:
        text = read_plate_text(crop_with_padding(img, box)) if use_ocr else ''
        if text:
            valid = ' (valid car number)' if is_car_number(text) else ' (not a plate format)'
            print(f'  -> {text}{valid}')
            text = normalize_plate(text) if is_car_number(text) else text
        annotate(img, box, text)

    cv2.imshow('Car number - photo', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def read_all_plates(frame, plates):
    """Run OCR on every detected plate (a car can show one on the front and one
    on the back) and return a list of (box, raw_text, number, is_valid),
    largest plate first. Invalid reads are kept too so the raw OCR output can
    be inspected on screen / in the console."""
    reads = []
    for box in sorted(plates, key=lambda b: b[2] * b[3], reverse=True):
        raw = read_plate_text(crop_with_padding(frame, box))
        number = normalize_plate(raw)
        reads.append((box, raw, number, is_car_number(raw)))
    return reads


def draw_number_panel(frame, numbers):
    """Draw the recognised car numbers in the top-left corner (like the banner
    in the previous version), newest at the top."""
    if not numbers:
        return
    cv2.putText(frame, 'Car numbers:', (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    for i, number in enumerate(numbers[-8:][::-1], start=1):
        y = 35 + i * 35
        cv2.putText(frame, number, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


def save_screenshot(frame, number, frame_index):
    """Write the frozen frame to the screenshots folder and return its path."""
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)
    path = os.path.join(SCREENSHOT_DIR, f'plate_{number}_frame{frame_index}.png')
    cv2.imwrite(path, frame)
    return path


def process_video(source, use_ocr=True, stop_on_detect=True):
    """Scan a video/camera and freeze + screenshot on a valid car number."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f'Could not open video source: {source}')

    cascade = cv2.CascadeClassifier(PLATE_CASCADE_PATH)
    frame_index = 0
    seen = []  # unique car numbers found so far, in order of first sighting.

    while True:
        success, frame = capture.read()
        if not success:
            # End of file or camera read failure – stop cleanly.
            break

        plates = detect_plates(frame, cascade)

        reads = read_all_plates(frame, plates) if (use_ocr and len(plates)) else []

        for box in plates:
            annotate(frame, box)

        # Show what OpenCV/OCR read on EVERY plate, so you can judge correctness:
        #   green text = accepted as a car number, red = read but not a plate format.
        for box, raw, number, valid in reads:
            label = number if valid else (raw or '?')
            colour = (0, 255, 0) if valid else (0, 0, 255)
            x, y, _w, _h = box
            cv2.putText(frame, label, (x, max(0, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
            status = 'VALID car number' if valid else 'read, not a plate format'
            print(f'OCR read: {raw!r:20} -> {number:10} [{status}] (frame {frame_index})')
            if valid and number not in seen:
                seen.append(number)

        # Left-corner banner listing the valid car numbers found (prev-version style).
        draw_number_panel(frame, seen)

        hits = [r for r in reads if r[3]]  # only valid car numbers
        if hits and stop_on_detect:
            # Freeze on the first car number found and save a screenshot.
            number = hits[0][2]
            path = save_screenshot(frame, number, frame_index)
            print(f'Stopped on car number: {number} (frame {frame_index}) -> {path}')

            cv2.imshow('Detected car number (press any key to close)', frame)
            cv2.waitKey(0)  # freeze on this frame
            break

        cv2.imshow('Car number - video (press q to quit)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_index += 1

    capture.release()
    cv2.destroyAllWindows()
    if seen:
        print(f'\nCar numbers found ({len(seen)}): {", ".join(seen)}')


def main():
    parser = argparse.ArgumentParser(description='Detect car number plates on a photo or video.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--photo', help='Path to an image file.')
    group.add_argument('--video', help='Path to a video file.')
    group.add_argument('--camera', type=int, help='Webcam index (e.g. 0).')
    parser.add_argument('--no-ocr', action='store_true', help='Only draw boxes, skip text reading.')
    parser.add_argument('--no-stop', action='store_true',
                        help='Do not freeze/screenshot on detection; keep playing.')
    args = parser.parse_args()

    use_ocr = not args.no_ocr
    stop_on_detect = not args.no_stop

    if args.photo:
        process_photo(args.photo, use_ocr=use_ocr)
    elif args.camera is not None:
        process_video(args.camera, use_ocr=use_ocr, stop_on_detect=stop_on_detect)
    else:
        # Default to the sample video shipped with the project.
        process_video(args.video or 'video/car_video.mp4',
                      use_ocr=use_ocr, stop_on_detect=stop_on_detect)


if __name__ == '__main__':
    main()
