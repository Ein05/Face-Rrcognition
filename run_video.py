import threading
import queue
import os
import cv2
import random
import torch
from load_model import load_model
from c.cConst import Const
from service.processing import build_targets
from service.frame_processor import frame_processor

# Khởi tạo các hằng số
var = Const()




# Tối ưu real-time: detect mỗi 10 frame, resize nhỏ, tách luồng đọc/nhận diện
def process_webcam(detector, recognizer, targets, colors, var):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam.")
        return

    frame_queue = queue.Queue(maxsize=5)
    result_queue = queue.Queue(maxsize=5)
    stop_event = threading.Event()

    def reader():
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                stop_event.set()
                break
            if not frame_queue.full():
                frame_queue.put(frame)

    def detector_thread():
        last_result = None
        frame_count = 0
        while not stop_event.is_set():
            if not frame_queue.empty():
                frame = frame_queue.get()
                frame_count += 1
                # Resize nhỏ lại để detect nhanh hơn
                small_frame = cv2.resize(frame, (320, 240))
                if frame_count % 10 == 0:
                    # Detect mỗi 10 frame
                    processed = frame_processor(
                        small_frame, detector, recognizer, targets, colors, var, None
                    )
                    # Resize kết quả về lại kích thước gốc để hiển thị
                    processed = cv2.resize(processed, (frame.shape[1], frame.shape[0]))
                    last_result = processed
                if last_result is not None and not result_queue.full():
                    result_queue.put(last_result)

    t1 = threading.Thread(target=reader, daemon=True)
    t2 = threading.Thread(target=detector_thread, daemon=True)
    t1.start()
    t2.start()

    while not stop_event.is_set():
        if not result_queue.empty():
            processed_frame = result_queue.get()
            cv2.imshow("Face Recognition - Real Time", processed_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

    cap.release()
    cv2.destroyAllWindows()
def main():
    #tải mô hình
    detector, recognizer = load_model()
    targets = build_targets(detector, recognizer, var.faces_dir)
    colors = {name: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) 
              for _, name in targets}
    process_webcam(detector, recognizer, targets, colors, var)
    print("Chương trình đã kết thúc thành công.")

if __name__ == "__main__":
    main()
