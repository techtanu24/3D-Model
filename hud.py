import cv2
import math
import time
import numpy as np
import mediapipe as mp

# 1. Setup MediaPipe HandLandmarker for 2 Hands
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

opts = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
tracker = HandLandmarker.create_from_options(opts)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12), (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20), (0,17)
]

# 2. Helper to build 3D wireframe cylinders/cones
def make_frustum(r_bottom, r_top, y_bottom, y_top, segs=18):
    verts = []
    edges = []
    for i in range(segs):
        theta = 2 * math.pi * i / segs
        verts.append([r_bottom * math.cos(theta), y_bottom, r_bottom * math.sin(theta)])
        verts.append([r_top * math.cos(theta), y_top, r_top * math.sin(theta)])
        b_idx = 2 * i
        t_idx = 2 * i + 1
        next_b = 2 * ((i + 1) % segs)
        next_t = 2 * ((i + 1) % segs) + 1
        edges.append((b_idx, t_idx))
        edges.append((b_idx, next_b))
        if r_top > 0:
            edges.append((t_idx, next_t))
    return np.array(verts, dtype=float), edges

# Segmented Rocket Stages with Technical Specs for Inspection Mode
ROCKET_STAGES = [
    {
        "name": "NOSE CONE",
        "mesh": make_frustum(0.45, 0.0, 1.35, 2.05, 18),
        "base_y": 1.70, "exp_dir": 1.45, "color": (255, 240, 80), "side": "R",
        "specs": ["COMPOSITE AEROSHELL", "MAX TEMP: 1,650 C", "DRAG COEFF: 0.18"]
    },
    {
        "name": "PAYLOAD BAY",
        "mesh": make_frustum(0.45, 0.45, 0.75, 1.30, 18),
        "base_y": 1.02, "exp_dir": 0.90, "color": (255, 240, 80), "side": "L",
        "specs": ["ORBITAL SATELLITE BUS", "MASS CAPACITY: 4,200 KG", "FAIRING SEP: STAGE 2"]
    },
    {
        "name": "OXIDIZER TANK",
        "mesh": make_frustum(0.48, 0.48, 0.05, 0.70, 18),
        "base_y": 0.37, "exp_dir": 0.38, "color": (255, 240, 80), "side": "L",
        "specs": ["LIQUID OXYGEN (LOX)", "TEMP: -183 C // CRYO", "PRESSURE: 3.4 BAR"]
    },
    {
        "name": "FUEL TANK",
        "mesh": make_frustum(0.48, 0.48, -0.75, 0.00, 18),
        "base_y": -0.37, "exp_dir": -0.25, "color": (255, 240, 80), "side": "R",
        "specs": ["RP-1 REFINED KEROSENE", "CAPACITY: 145,000 L", "AL-LI ALLOY SHELL"]
    },
    {
        "name": "TURBOPUMP",
        "mesh": make_frustum(0.28, 0.35, -1.05, -0.78, 14),
        "base_y": -0.90, "exp_dir": -0.80, "color": (70, 140, 255), "side": "L",
        "specs": ["DUAL-SHAFT IMPELLER", "RPM: 36,000 // HIGH FLOW", "CHAMBER FEED: 98 BAR"]
    },
    {
        "name": "NOZZLE",
        "mesh": make_frustum(0.42, 0.22, -1.45, -1.08, 18),
        "base_y": -1.26, "exp_dir": -1.30, "color": (70, 140, 255), "side": "L",
        "specs": ["REGENERATIVE BELL", "THRUST: 845 KN (SL)", "EXPANSION RATIO: 16:1"]
    },
]

# Add 4 Delta Fins
fin_verts, fin_edges = [], []
for i in range(4):
    ang = i * (math.pi / 2)
    c, s = math.cos(ang), math.sin(ang)
    base = len(fin_verts)
    fin_verts.extend([
        [0.48 * c, -0.20, 0.48 * s],
        [0.92 * c, -0.75, 0.92 * s],
        [0.48 * c, -0.75, 0.48 * s],
    ])
    fin_edges.extend([(base, base+1), (base+1, base+2), (base+2, base)])

ROCKET_STAGES.append({
    "name": "FINS",
    "mesh": (np.array(fin_verts, dtype=float), fin_edges),
    "base_y": -0.55, "exp_dir": -0.35, "color": (255, 240, 80), "side": "R",
    "specs": ["TITANIUM GRID/DELTA", "AERO STABILIZATION", "HYPERSONIC RATED"]
})

# Track dynamic zoom level per stage
stage_scales = [1.0 for _ in ROCKET_STAGES]

def project_3d(verts, yaw, pitch, scale, cx, cy):
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cyaw, 0, syaw], [0, 1, 0], [-syaw, 0, cyaw]])
    rx = np.array([[1, 0, 0], [0, cpit, -spit], [0, spit, cpit]])
    rot = verts @ ry.T @ rx.T
    z_cam = 5.5 - rot[:, 2]
    factor = (scale * 540.0) / np.maximum(z_cam, 0.5)
    px = (cx + rot[:, 0] * factor).astype(int)
    py = (cy - rot[:, 1] * factor).astype(int)
    return list(zip(px, py))

# 3. Setup Full-Screen OpenCV Window
WINDOW_NAME = "JARVIS 3D Hologram Interface"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

yaw = 0.0
pitch = 0.15
explode = 0.0
target_explode = 0.0
locked_stage_idx = None

while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (1280, 720))
    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2 + 20

    # Dark sci-fi teal background
    dark_bg = (frame * 0.22).astype(np.uint8)
    dark_bg[:, :, 0] = np.clip(dark_bg[:, :, 0] + 28, 0, 255)
    dark_bg[:, :, 1] = np.clip(dark_bg[:, :, 1] + 20, 0, 255)

    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    out = tracker.detect_for_video(mp_img, int(time.time() * 1000))

    holo_layer = np.zeros_like(frame)
    hand_centers = []
    mode_text = "IDLE // AUTO-ORBIT"

    # Precompute current 2D anchor positions of every stage for pinch hit-testing
    stage_anchors = []
    for st in ROCKET_STAGES:
        y_shifted = st["base_y"] + explode * st["exp_dir"] * 0.70
        pt = project_3d(np.array([[0.0, y_shifted, 0.0]]), yaw, pitch, 1.0, cx, cy)[0]
        stage_anchors.append(pt)

    if out.hand_landmarks:
        for h_idx, pts in enumerate(out.hand_landmarks):
            skel_color = (255, 220, 60) if h_idx == 0 else (60, 165, 255)
            px_pts = [(int(p.x * w), int(p.y * h)) for p in pts]
            hand_centers.append(px_pts[9])

            for a, b in HAND_CONNECTIONS:
                cv2.line(holo_layer, px_pts[a], px_pts[b], skel_color, 1, cv2.LINE_AA)
            for idx, (px, py) in enumerate(px_pts):
                r = 5 if idx in (4, 8, 12, 16, 20) else 2
                col = (255, 255, 255) if idx in (4, 8) else skel_color
                cv2.circle(holo_layer, (px, py), r, col, -1, cv2.LINE_AA)

        # GESTURE 1: Two Hands Spread -> Exploded View
        if len(out.hand_landmarks) == 2:
            locked_stage_idx = None
            dist_hands = math.hypot(
                hand_centers[0][0] - hand_centers[1][0],
                hand_centers[0][1] - hand_centers[1][1]
            )
            norm_spread = np.clip((dist_hands - w * 0.20) / (w * 0.42), 0.0, 1.0)
            target_explode = float(norm_spread)
            mode_text = f"DUAL-HAND EXPLODE // {int(target_explode * 100)}%"

        # GESTURE 2: One Hand Pinch -> Inspect/Zoom Stage OR Rotate Rocket
        elif len(out.hand_landmarks) == 1:
            pts = out.hand_landmarks[0]
            pinch_gap = math.hypot(pts[4].x - pts[8].x, pts[4].y - pts[8].y)
            pinch_px = (
                int(((pts[4].x + pts[8].x) * 0.5) * w),
                int(((pts[4].y + pts[8].y) * 0.5) * h)
            )

            if pinch_gap < 0.065:
                # Draw glowing pinch target ring
                cv2.circle(holo_layer, pinch_px, 18, (80, 180, 255), 2, cv2.LINE_AA)

                # If not locked yet, check if pinch is near a specific rocket part
                if locked_stage_idx is None:
                    best_dist = 95  # Pixel grab radius
                    for idx, (ax, ay) in enumerate(stage_anchors):
                        d = math.hypot(pinch_px[0] - ax, pinch_px[1] - ay)
                        if d < best_dist:
                            best_dist = d
                            locked_stage_idx = idx

                if locked_stage_idx is not None:
                    stage_name = ROCKET_STAGES[locked_stage_idx]["name"]
                    mode_text = f"LOCKED // {stage_name} (ZOOM)"
                    yaw += 0.02
                else:
                    yaw = (pts[8].x - 0.5) * 6.5
                    pitch = (0.5 - pts[8].y) * 2.2
                    mode_text = "MANUAL ORBIT // ROTATING"
            else:
                locked_stage_idx = None
                yaw += 0.02
    else:
        locked_stage_idx = None
        yaw += 0.02

    explode += (target_explode - explode) * 0.15

    # 4. Draw Hologram Base Emitter Rings
    for r_ring, col_ring in [(135, (255, 230, 70)), (95, (70, 140, 255)), (55, (70, 140, 255))]:
        cv2.ellipse(holo_layer, (cx, cy + 205), (r_ring, int(r_ring * 0.28)), 0, 0, 360, col_ring, 2, cv2.LINE_AA)

    # 5. Render All 3D Wireframe Rocket Stages
    for idx, st in enumerate(ROCKET_STAGES):
        is_locked = (idx == locked_stage_idx)
        target_s = 1.75 if is_locked else 1.0
        stage_scales[idx] += (target_s - stage_scales[idx]) * 0.18

        verts, edges = st["mesh"]
        y_offset = st["base_y"] + explode * st["exp_dir"] * 0.70

        # Scale stage locally around its own vertical center so zoom expands cleanly
        local_verts = verts.copy()
        local_verts[:, 1] = (local_verts[:, 1] - st["base_y"]) * stage_scales[idx] + y_offset
        local_verts[:, 0] *= stage_scales[idx]
        local_verts[:, 2] *= stage_scales[idx]

        pts_2d = project_3d(local_verts, yaw, pitch, 1.0, cx, cy)
        draw_color = (80, 190, 255) if is_locked else st["color"]
        thickness = 2 if is_locked else 1

        for i, j in edges:
            cv2.line(holo_layer, pts_2d[i], pts_2d[j], draw_color, thickness, cv2.LINE_AA)

        # Callout Leader Lines & Labels
        anchor = project_3d(np.array([[0.0, y_offset, 0.0]]), yaw, pitch, 1.0, cx, cy)[0]
        if st["side"] == "R":
            end_x = cx + 240
            cv2.line(holo_layer, anchor, (end_x, anchor[1]), draw_color, 1, cv2.LINE_AA)
            cv2.circle(holo_layer, anchor, 4, (255, 255, 255), -1)
            cv2.putText(holo_layer, st["name"], (end_x + 10, anchor[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, draw_color, 1, cv2.LINE_AA)
        else:
            end_x = cx - 240
            cv2.line(holo_layer, anchor, (end_x, anchor[1]), draw_color, 1, cv2.LINE_AA)
            cv2.circle(holo_layer, anchor, 4, (255, 255, 255), -1)
            cv2.putText(holo_layer, st["name"], (end_x - 145, anchor[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, draw_color, 1, cv2.LINE_AA)

    # 6. Apply Holographic Bloom Glow
    glow_soft = cv2.GaussianBlur(holo_layer, (0, 0), sigmaX=10, sigmaY=10)
    glow_wide = cv2.GaussianBlur(holo_layer, (0, 0), sigmaX=24, sigmaY=24)
    final_frame = cv2.add(dark_bg, holo_layer)
    final_frame = cv2.addWeighted(final_frame, 1.0, glow_soft, 0.85, 0)
    final_frame = cv2.addWeighted(final_frame, 1.0, glow_wide, 0.45, 0)

    # 7. Top-Left Telemetry & Stage Inspection Card
    panel_h = 165 if locked_stage_idx is not None else 82
    cv2.rectangle(final_frame, (25, 25), (360, 25 + panel_h), (255, 220, 60), 1)
    cv2.putText(final_frame, "SYSTEM: NOMINAL // ROCKET CAD", (38, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 240, 120), 1, cv2.LINE_AA)
    cv2.putText(final_frame, mode_text, (38, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 190, 255), 1, cv2.LINE_AA)

    if locked_stage_idx is not None:
        cv2.line(final_frame, (38, 92), (345, 92), (255, 220, 60), 1)
        for s_i, spec_line in enumerate(ROCKET_STAGES[locked_stage_idx]["specs"]):
            cv2.putText(final_frame, f"> {spec_line}", (38, 118 + s_i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # Bottom Controls Legend
    cv2.putText(final_frame, "[2 HANDS SPREAD: EXPLODE]   [PINCH ON PART: ZOOM & INSPECT]   [PINCH EMPTY SPACE: ROTATE]   [ESC: EXIT]",
                (cx - 430, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 240, 255), 1, cv2.LINE_AA)

    cv2.imshow(WINDOW_NAME, final_frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
