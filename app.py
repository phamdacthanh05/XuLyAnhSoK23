import cv2
import numpy as np
import torch
import sys
import os
import urllib.request
from ultralytics import YOLO

# CÀI ĐẶT: pip install ultralytics opencv-python torch torchvision
#           pip install git+https://github.com/facebookresearch/segment-anything.git


SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"

# 1. TỰ ĐỘNG TẢI MODEL SAM
def download_sam_model():
    if not os.path.exists(SAM_CHECKPOINT):
        print(f"[INFO] Đang tải SAM model... (~375MB, chờ chút)")
        urllib.request.urlretrieve(SAM_URL, SAM_CHECKPOINT,
            reporthook=lambda b, bs, ts: print(f"\r  {min(100, int(b*bs*100/ts))}%", end=""))
        print("\n[INFO] Tải xong!")
    else:
        print("[INFO] SAM model đã có sẵn.")

# 2. SAM DETECT CỬA → TRẢ VỀ POLYGON ZONE
def detect_door_zone_with_sam(frame):
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    except ImportError:
        print("[WARN] Chưa cài segment_anything.")
        return None

    download_sam_model()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] SAM chạy trên: {device.upper()}")
    if device == "cpu":
        print("[INFO] CPU mode: ~10-30 giây cho frame đầu.")

    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.90,
        stability_score_thresh=0.92,
        min_mask_region_area=5000,
    )

    print("[INFO] SAM đang phân tích frame để tìm cửa...")
    masks = mask_generator.generate(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if not masks:
        print("[WARN] SAM không tìm thấy vùng nào.")
        return None

    h, w = frame.shape[:2]
    best_mask  = None
    best_score = -1

    for mask in masks:
        seg  = mask["segmentation"].astype(np.uint8)
        area = mask["area"]

        area_ratio = area / (h * w)
        if not (0.03 < area_ratio < 0.35):
            continue

        contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))

        aspect_ratio = bh / max(bw, 1)
        if not (1.5 < aspect_ratio < 4.0):
            continue

        fill_ratio = area / max(bw * bh, 1)
        if fill_ratio < 0.55:
            continue

        if (x + bw / 2) < w * 0.2:
            continue

        score = fill_ratio * aspect_ratio * area_ratio
        if score > best_score:
            best_score = score
            best_mask  = (x, y, bw, bh)

    if best_mask is None:
        print("[WARN] Không tìm thấy cửa. Dùng zone mặc định.")
        return None

    x, y, bw, bh = best_mask
    pad_x = int(bw * 0.08)
    pad_y = int(bh * 0.15)

    zone = np.array([
        [x - pad_x,       y],
        [x + bw + pad_x,  y],
        [x + bw + pad_x,  min(h - 1, y + bh + pad_y)],
        [x - pad_x,       min(h - 1, y + bh + pad_y)],
    ], np.int32)

    print(f"[INFO] SAM tìm thấy cửa: x={x}, y={y}, w={bw}, h={bh}")
    return zone


# 3. ZONE MẶC ĐỊNH (FALLBACK)
def get_default_zone(fw, fh):
    return np.array([
        [int(fw * 0.55), int(fh * 0.15)],
        [int(fw * 0.73), int(fh * 0.15)],
        [int(fw * 0.72), int(fh * 0.88)],
        [int(fw * 0.45), int(fh * 0.88)],
    ], np.int32)


# 4. CHƯƠNG TRÌNH CHÍNH
def main():
    if len(sys.argv) > 1:
        source = sys.argv[1]
    else:
        source = input("Nhập đường dẫn video (Enter = camera 0): ").strip()
        source = 0 if source == "" else (int(source) if source.isdigit() else source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được: {source}")
        return

    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Không đọc được frame đầu.")
        return

    height, width = first_frame.shape[:2]

    # SAM detect zone cửa
    door_zone    = detect_door_zone_with_sam(first_frame)
    sam_detected = door_zone is not None
    if door_zone is None:
        door_zone = get_default_zone(width, height)

    model = YOLO("yolov8n.pt")


    position_buf  = {}  
    confirmed_pos = {}  
    people_inside = 0
    total_entered = 0
    total_exited  = 0

    BUF_SIZE    = 8   
    CONFIRM_N   = 6   

    print("\n[INFO] Đang chạy... 'q' thoát | 'r' SAM detect lại\n")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results    = model.track(frame, persist=True, classes=[0], verbose=False)
        active_ids = set()

        if results[0].boxes.id is not None:
            boxes     = results[0].boxes.xyxy.int().cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box
                active_ids.add(track_id)

                # Điểm chân
                cx = int((x1 + x2) / 2)
                cy = int(y2)

                # Kiểm tra chân có trong zone cửa không
                in_zone = cv2.pointPolygonTest(door_zone, (cx, cy), False) >= 0

                # Thêm vào buffer
                if track_id not in position_buf:
                    position_buf[track_id] = []
                position_buf[track_id].append(in_zone)
                if len(position_buf[track_id]) > BUF_SIZE:
                    position_buf[track_id].pop(0)

                buf = position_buf[track_id]

                # Xác nhận vị trí mới khi đủ frame đồng thuận
                if len(buf) >= CONFIRM_N:
                    recent      = buf[-CONFIRM_N:]
                    count_in    = sum(recent)
                    count_out   = CONFIRM_N - count_in
                    new_pos     = None

                    if count_in == CONFIRM_N:
                        new_pos = True   # Đã vào hẳn trong zone
                    elif count_out == CONFIRM_N:
                        new_pos = False  # Đã ra hẳn khỏi zone

                    if new_pos is not None:
                        old_pos = confirmed_pos.get(track_id, None)

                        if old_pos is None:
                            # Lần đầu xuất hiện - chỉ ghi nhận, không đếm
                            confirmed_pos[track_id] = new_pos

                        elif old_pos == False and new_pos == True:
                            # Từ ngoài → vào zone cửa = VÀO NHÀ
                            people_inside += 1
                            total_entered += 1
                            confirmed_pos[track_id] = new_pos
                            print(f"  [VÀO] ID {track_id} | Trong nhà: {people_inside} | Tổng vào: {total_entered}")

                        elif old_pos == True and new_pos == False:
                            # Từ trong zone → ra ngoài = RA KHỎI NHÀ
                            people_inside = max(0, people_inside - 1)
                            total_exited += 1
                            confirmed_pos[track_id] = new_pos
                            print(f"  [RA]  ID {track_id} | Trong nhà: {people_inside} | Tổng ra: {total_exited}")

                # Màu bounding box
                color = (0, 255, 100) if in_zone else (0, 200, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # ── Dọn ID mất track 
        for old_id in list(position_buf.keys()):
            if old_id not in active_ids:
                del position_buf[old_id]
                if old_id in confirmed_pos:
                    del confirmed_pos[old_id]

        # ── VẼ ZONE CỬA 
        zone_color = (0, 255, 0) if sam_detected else (0, 165, 255)
        cv2.polylines(frame, [door_zone], True, zone_color, 2)
        zone_label = "ZONE: SAM AUTO" if sam_detected else "ZONE: DEFAULT"
        cv2.putText(frame, zone_label,
                    (door_zone[0][0], door_zone[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, zone_color, 1)

        # ── UI BẢNG THỐNG KÊ 
        panel_x = width - 290
        cv2.rectangle(frame, (panel_x, 8), (width - 8, 150), (15, 15, 15), -1)
        cv2.rectangle(frame, (panel_x, 8), (width - 8, 150), (80, 80, 80), 1)
        cv2.putText(frame, "DOOR MANAGEMENT SYSTEM",
                    (panel_x + 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        cv2.putText(frame, f"INSIDE : {people_inside:03d}",
                    (panel_x + 8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 100), 2)
        cv2.putText(frame, f"ENTERED: {total_entered:03d}",
                    (panel_x + 8, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 220, 255), 1)
        cv2.putText(frame, f"EXITED : {total_exited:03d}",
                    (panel_x + 8, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 180, 255), 1)

        if people_inside > 0:
            cv2.putText(frame, "STATUS: DO NOT LOCK",
                        (panel_x + 8, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 60, 255), 2)
        else:
            cv2.putText(frame, "STATUS: SAFE TO LOCK",
                        (panel_x + 8, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1)

        cv2.imshow("He thong Giam sat Thong minh - SAM Auto Zone", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("[INFO] Chạy lại SAM...")
            new_zone = detect_door_zone_with_sam(frame)
            if new_zone is not None:
                door_zone    = new_zone
                sam_detected = True
                print("[INFO] SAM cập nhật zone mới!")
            else:
                print("[WARN] Không tìm thấy cửa, giữ zone cũ.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Kết thúc | Trong nhà: {people_inside} | Tổng vào: {total_entered} | Tổng ra: {total_exited}")


if __name__ == "__main__":
    main()