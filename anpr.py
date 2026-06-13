import cv2
import easyocr
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import csv
import os

reader = easyocr.Reader(['en'])

def enhance_low_light(gray):
    avg_brightness = np.mean(gray)
    if avg_brightness < 100:
        print(f"Low light detected (brightness: {avg_brightness:.1f}) - enhancing...")
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        gamma = 2.0
        lookup_table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                        for i in np.arange(0, 256)]).astype("uint8")
        gray = cv2.LUT(gray, lookup_table)
        print("Enhancement applied.")
        return gray, "night"
    else:
        print(f"Good lighting (brightness: {avg_brightness:.1f})")
        return gray, "day"

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def perspective_transform(gray, contour):
    pts = contour.reshape(4, 2).astype("float32")
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(gray, M, (maxWidth, maxHeight))
    return warped

def log_result(image_path, plate_text, lighting, confidence):
    log_file = "detection_log.csv"
    file_exists = os.path.exists(log_file)
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Image", "Plate", 
                           "Lighting", "Confidence"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            image_path,
            plate_text,
            lighting,
            confidence
        ])
    print(f"Result logged to {log_file}")

def detect_number_plate(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load image. Check the file path.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray, lighting = enhance_low_light(gray)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 200)

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    plate_contour = None
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4:
            plate_contour = approx
            break

    if plate_contour is None:
        print("No number plate found in this image.")
        log_result(image_path, "NOT DETECTED", lighting, 0)
        return

    cv2.drawContours(img, [plate_contour], -1, (0, 255, 0), 3)

    x, y, w, h = cv2.boundingRect(plate_contour)

    # Apply perspective transform to fix angled plates
    plate_region = perspective_transform(gray, plate_contour)

    print("Reading number plate text...")
    results = reader.readtext(plate_region)

    plate_text = ""
    total_confidence = 0
    for (bbox, text, confidence) in results:
        print(f"Detected: {text} (Confidence: {confidence:.2f})")
        plate_text += text + " "
        total_confidence += confidence

    avg_confidence = total_confidence / len(results) if results else 0

    if plate_text.strip():
        print(f"\nNumber Plate: {plate_text.strip()}")
        print(f"Average Confidence: {avg_confidence:.2f}")
        cv2.putText(img, plate_text.strip(), (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        log_result(image_path, plate_text.strip(), 
                  lighting, round(avg_confidence, 2))
    else:
        print("Could not read text from plate.")
        log_result(image_path, "UNREADABLE", lighting, 0)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(edges, cmap='gray')
    plt.title("Edge Detection")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"Plate: {plate_text.strip()}")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('ANPR_result.png')
    plt.show()
    print("Result saved as ANPR_result.png")

def realtime_detection():
    print("\nStarting real-time detection...")
    print("Point your camera at a number plate image")
    print("Press 'q' to quit, 's' to save a screenshot")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_enhanced, lighting = enhance_low_light(gray)

        blur = cv2.GaussianBlur(gray_enhanced, (5, 5), 0)
        edges = cv2.Canny(blur, 30, 200)

        contours, _ = cv2.findContours(
            edges.copy(),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, 
                         reverse=True)[:10]

        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) == 4:
                cv2.drawContours(frame, [approx], -1, (0, 255, 0), 3)
                x, y, w, h = cv2.boundingRect(approx)

                # Read plate text every frame
                plate_region = perspective_transform(gray_enhanced, approx)
                results = reader.readtext(plate_region)

                for (bbox, text, confidence) in results:
                    if confidence > 0.3:
                        cv2.putText(frame, f"{text} ({confidence:.2f})",
                                   (x, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX,
                                   0.9, (0, 255, 0), 2)
                        print(f"Live: {text} | Confidence: {confidence:.2f} | {lighting}")
                break

        cv2.putText(frame, "Press Q to quit | S to save", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 0), 2)
        cv2.imshow("ANPR Live Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"live_capture_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved as {filename}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("ANPR - Number Plate Recognition System")
    print("=" * 40)
    print("1. Test on image")
    print("2. Real-time camera detection")
    choice = input("\nEnter choice (1 or 2): ")

    if choice == "1":
        while True:
            image_path = input("\nEnter image path (or 'quit' to stop): ")
            if image_path.lower() == 'quit':
                break
            detect_number_plate(image_path)
    elif choice == "2":
        realtime_detection()
    else:
        print("Invalid choice.")