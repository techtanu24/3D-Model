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

def make_3d_poly(points_2d, depth=0.10):
    verts, edges = [], []
    n = len(points_2d)
    for x, y in points_2d:
        verts.append([x, y, depth / 2.0])
        verts.append([x, y, -depth / 2.0])
    for i in range(n):
        f1, b1 = 2 * i, 2 * i + 1
        f2, b2 = 2 * ((i + 1) % n), 2 * ((i + 1) % n) + 1
        edges.extend([(f1, f2), (b1, b2), (f1, b1)])
    return np.array(verts, dtype=float), edges

# 2. Outer India Hologram Frame
INDIA_OUTLINE = [
    (-0.35, 1.75), (-0.12, 1.95), (0.15, 1.82), (0.08, 1.50),
    (0.32, 1.25), (0.45, 0.85), (0.72, 0.82), (0.85, 0.98),
    (1.35, 1.15), (1.52, 0.95), (1.28, 0.55), (1.05, 0.52),
    (0.95, 0.75), (0.72, 0.72), (0.68, 0.28), (0.35, -0.15),
    (0.08, -0.65), (-0.05, -1.15), (-0.22, -1.52), (-0.36, -1.45),
    (-0.48, -0.95), (-0.58, -0.55), (-0.52, -0.25), (-0.68, -0.20),
    (-0.75, 0.15), (-1.15, 0.12), (-1.22, 0.35), (-0.95, 0.45),
    (-1.12, 0.68), (-0.82, 0.95), (-0.55, 1.15), (-0.32, 1.45)
]
OUTLINE_MESH = make_3d_poly(INDIA_OUTLINE, depth=0.14)

# 3. Detailed States Database (Polygons, Coordinates, Cities, Heritage Monuments)
STATES_DATA = [
    {
        "name": "UTTAR PRADESH",
        "poly": [(-0.32, 1.25), (0.05, 1.20), (0.28, 0.92), (0.18, 0.68), (-0.22, 0.72), (-0.36, 0.98)],
        "center": (-0.06, 0.96),
        "lat_lon": "26.8467 N, 80.9462 E",
        "capital": "LUCKNOW",
        "cities": [("KANPUR", -0.04, 0.92), ("LUCKNOW", 0.02, 0.98), ("AGRA", -0.22, 1.02), ("VARANASI", 0.16, 0.80)],
        "monuments": [("TAJ MAHAL", -0.24, 1.05), ("KASHI VISHWANATH", 0.18, 0.77), ("BARA IMAMBARA", 0.04, 1.01)]
    },
    {
        "name": "RAJASTHAN",
        "poly": [(-0.82, 0.95), (-0.45, 1.05), (-0.36, 0.72), (-0.52, 0.42), (-0.92, 0.48), (-1.08, 0.68)],
        "center": (-0.68, 0.72),
        "lat_lon": "27.0238 N, 74.2179 E",
        "capital": "JAIPUR",
        "cities": [("JAIPUR", -0.55, 0.82), ("JODHPUR", -0.82, 0.70), ("UDAIPUR", -0.75, 0.50)],
        "monuments": [("HAWA MAHAL", -0.52, 0.85), ("MEHRANGARH FORT", -0.85, 0.73), ("CHITTORGARH", -0.66, 0.54)]
    },
    {
        "name": "GUJARAT",
        "poly": [(-0.92, 0.48), (-0.52, 0.42), (-0.55, 0.08), (-0.75, 0.12), (-1.15, 0.12), (-1.20, 0.34)],
        "center": (-0.82, 0.28),
        "lat_lon": "22.2587 N, 71.1924 E",
        "capital": "GANDHINAGAR",
        "cities": [("AHMEDABAD", -0.78, 0.32), ("SURAT", -0.68, 0.14), ("RAJKOT", -0.98, 0.24)],
        "monuments": [("RANI KI VAV", -0.80, 0.38), ("STATUE OF UNITY", -0.65, 0.22), ("SOMNATH TEMPLE", -1.02, 0.14)]
    },
    {
        "name": "MADHYA PRADESH",
        "poly": [(-0.52, 0.68), (-0.18, 0.70), (0.16, 0.62), (0.12, 0.26), (-0.48, 0.26)],
        "center": (-0.18, 0.48),
        "lat_lon": "22.9734 N, 78.6569 E",
        "capital": "BHOPAL",
        "cities": [("BHOPAL", -0.28, 0.46), ("INDORE", -0.42, 0.38), ("JABALPUR", 0.02, 0.44)],
        "monuments": [("KHAJURAHO TEMPLES", -0.04, 0.62), ("SANCHI STUPA", -0.24, 0.50), ("BHIMBETKA CAVES", -0.28, 0.40)]
    },
    {
        "name": "MAHARASHTRA",
        "poly": [(-0.66, 0.12), (-0.12, 0.22), (-0.08, -0.22), (-0.54, -0.34), (-0.68, -0.15)],
        "center": (-0.42, -0.05),
        "lat_lon": "19.7515 N, 75.7139 E",
        "capital": "MUMBAI",
        "cities": [("MUMBAI", -0.64, -0.10), ("PUNE", -0.56, -0.18), ("NAGPUR", -0.14, 0.14)],
        "monuments": [("AJANTA & ELLORA", -0.44, 0.06), ("GATEWAY OF INDIA", -0.65, -0.13), ("SHANIWAR WADA", -0.54, -0.21)]
    },
    {
        "name": "WEST BENGAL & EAST",
        "poly": [(0.22, 0.78), (0.68, 0.78), (0.66, 0.26), (0.28, 0.22)],
        "center": (0.46, 0.50),
        "lat_lon": "22.9868 N, 87.8550 E",
        "capital": "KOLKATA",
        "cities": [("KOLKATA", 0.58, 0.34), ("PATNA", 0.34, 0.70), ("DARJEELING", 0.56, 0.74)],
        "monuments": [("VICTORIA MEMORIAL", 0.60, 0.31), ("BODH GAYA", 0.32, 0.62), ("SUNDARBANS", 0.62, 0.26)]
    },
    {
        "name": "ASSAM & NORTHEAST",
        "poly": [(0.74, 0.80), (1.35, 1.12), (1.48, 0.90), (1.22, 0.56), (0.76, 0.64)],
        "center": (1.08, 0.82),
        "lat_lon": "26.2006 N, 92.9376 E",
        "capital": "DISPUR (GUWAHATI)",
        "cities": [("GUWAHATI", 0.92, 0.76), ("SHILLONG", 0.94, 0.68), ("ITANAGAR", 1.24, 0.96)],
        "monuments": [("KAZIRANGA PARK", 1.10, 0.84), ("KAMAKHYA TEMPLE", 0.90, 0.79), ("TAWANG MONASTERY", 1.02, 0.98)]
    },
    {
        "name": "ODISHA & CHHATTISGARH",
        "poly": [(0.08, 0.24), (0.48, 0.22), (0.34, -0.22), (0.04, -0.18)],
        "center": (0.24, 0.02),
        "lat_lon": "20.9517 N, 85.0985 E",
        "capital": "BHUBANESWAR",
        "cities": [("BHUBANESWAR", 0.38, -0.02), ("RAIPUR", 0.12, 0.08), ("PURI", 0.36, -0.09)],
        "monuments": [("KONARK SUN TEMPLE", 0.40, -0.07), ("JAGANNATH TEMPLE", 0.35, -0.11), ("CHITRAKOTE FALLS", 0.10, -0.12)]
    },
    {
        "name": "KARNATAKA & TELANGANA",
        "poly": [(-0.54, -0.34), (-0.06, -0.22), (0.04, -0.68), (-0.38, -0.95), (-0.54, -0.65)],
        "center": (-0.28, -0.58),
        "lat_lon": "15.3173 N, 75.7139 E",
        "capital": "BENGALURU / HYDERABAD",
        "cities": [("BENGALURU", -0.28, -0.88), ("HYDERABAD", -0.16, -0.44), ("MYSURU", -0.34, -0.92)],
        "monuments": [("HAMPI RUINS", -0.34, -0.64), ("CHARMINAR", -0.14, -0.47), ("MYSORE PALACE", -0.36, -0.94)]
    },
    {
        "name": "TAMIL NADU & KERALA",
        "poly": [(-0.46, -0.88), (-0.04, -0.72), (-0.08, -1.15), (-0.24, -1.48), (-0.38, -1.38)],
        "center": (-0.24, -1.12),
        "lat_lon": "11.1271 N, 78.6569 E",
        "capital": "CHENNAI / THIRUVANANTHAPURAM",
        "cities": [("CHENNAI", -0.08, -0.86), ("KOCHI", -0.36, -1.18), ("MADURAI", -0.22, -1.28)],
        "monuments": [("MEENAKSHI TEMPLE", -0.20, -1.30), ("MAHABALIPURAM", -0.08, -0.92), ("BRIHADEESWARAR", -0.16, -1.12)]
    }
]

for st in STATES_DATA:
    st["mesh"] = make_3d_poly(st["poly"], depth=0.05)

def project_3d(verts, yaw, pitch, zoom, pan_x, pan_y, cx, cy):
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cyaw, 0, syaw], [0, 1, 0], [-syaw, 0, cyaw]])
    rx = np.array([[1, 0, 0], [0, cpit, -spit], [0, spit, cpit]])
    rot = verts @ ry.T @ rx.T
    z_cam = 5.4 - rot[:, 2]
    factor = (zoom * 540.0) / np.maximum(z_cam, 0.4)
    px = (cx + pan_x + rot[:, 0] * factor).astype(int)
    py = (cy + pan_y - rot[:, 1] * factor).astype(int)
    return list(zip(px, py))

# 4. Full-Screen Window Setup
WINDOW_NAME = "JARVIS 3D Bharat Geo-Intelligence"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

yaw = 0.0
pitch = 0.08
zoom = 1.0
target_zoom = 1.0
pan_x, pan_y = 0.0, 0.0
target_pan_x, target_pan_y = 0.0, 0.0
selected_state_idx = None
last_pinch_time = 0.0

while cam.isOpened():
    ok, frame = cam.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (1280, 720))
    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2 + 20

    # Sci-Fi Dark Teal Background
    dark_bg = (frame * 0.20).astype(np.uint8)
    dark_bg[:, :, 0] = np.clip(dark_bg[:, :, 0] + 28, 0, 255)
    dark_bg[:, :, 1] = np.clip(dark_bg[:, :, 1] + 20, 0, 255)

    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    out = tracker.detect_for_video(mp_img, int(time.time() * 1000))

    holo_layer = np.zeros_like(frame)
    hand_centers = []
    mode_text = "LEVEL 1: COUNTRY // AUTO-ORBIT"

    # Compute current 2D centers of all states for pinch selection
    state_screen_pts = []
    for st in STATES_DATA:
        sx, sy = st["center"]
        pt = project_3d(np.array([[sx, sy, 0.03]]), yaw, pitch, zoom, pan_x, pan_y, cx, cy)[0]
        state_screen_pts.append(pt)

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

        # GESTURE 1: Two Hands Spread/Pinch -> Progressive Zoom (Country -> States -> Cities & Monuments)
        if len(out.hand_landmarks) == 2:
            dist_hands = math.hypot(
                hand_centers[0][0] - hand_centers[1][0],
                hand_centers[0][1] - hand_centers[1][1]
            )
            # Map hand spread (180px to 850px) to Zoom (0.85x to 3.1x)
            target_zoom = float(np.clip(0.65 + (dist_hands / w) * 3.4, 0.85, 3.1))
            if target_zoom < 1.35:
                selected_state_idx = None
                target_pan_x, target_pan_y = 0.0, 0.0

        # GESTURE 2: One Hand Pinch -> Select State OR Rotate Globe
        elif len(out.hand_landmarks) == 1:
            pts = out.hand_landmarks[0]
            pinch_gap = math.hypot(pts[4].x - pts[8].x, pts[4].y - pts[8].y)
            pinch_px = (
                int(((pts[4].x + pts[8].x) * 0.5) * w),
                int(((pts[4].y + pts[8].y) * 0.5) * h)
            )

            if pinch_gap < 0.062:
                cv2.circle(holo_layer, pinch_px, 18, (80, 190, 255), 2, cv2.LINE_AA)

                # Check if pinching on a state (with small cooldown so it toggles cleanly)
                now = time.time()
                if now - last_pinch_time > 0.65:
                    best_d = 75
                    hit_idx = None
                    for idx, (ax, ay) in enumerate(state_screen_pts):
                        d = math.hypot(pinch_px[0] - ax, pinch_px[1] - ay)
                        if d < best_d:
                            best_d = d
                            hit_idx = idx

                    if hit_idx is not None:
                        selected_state_idx = hit_idx
                        last_pinch_time = now
                        # Auto-zoom in to Level 3 & center the selected state!
                        target_zoom = 2.45
                        yaw = 0.0
                        pitch = 0.0
                        sx, sy = STATES_DATA[hit_idx]["center"]
                        target_pan_x = -sx * 240.0
                        target_pan_y = sy * 240.0

                # If no state was clicked, rotate the 3D map smoothly
                if selected_state_idx is None:
                    yaw = (pts[8].x - 0.5) * 4.5
                    pitch = (0.5 - pts[8].y) * 1.8
                    mode_text = "MANUAL ORBIT // ROTATING"
            else:
                if selected_state_idx is None:
                    yaw += 0.012
    else:
        if selected_state_idx is None:
            yaw += 0.012

    # Smooth animations for Zoom and Pan
    zoom += (target_zoom - zoom) * 0.14
    pan_x += (target_pan_x - pan_x) * 0.14
    pan_y += (target_pan_y - pan_y) * 0.14

    # Determine Current Semantic Zoom Level
    if zoom < 1.35:
        zoom_level = 1
        mode_text = f"ZOOM {zoom:.1f}x // LEVEL 1: NATIONAL OVERVIEW"
    elif zoom < 2.15:
        zoom_level = 2
        mode_text = f"ZOOM {zoom:.1f}x // LEVEL 2: STATES & CAPITALS"
    else:
        zoom_level = 3
        mode_text = f"ZOOM {zoom:.1f}x // LEVEL 3: CITIES & MONUMENTS"

    # 5. Draw Hologram Base Emitter Rings (when not deeply zoomed)
    if zoom < 1.6:
        for r_ring, col_ring in [(145, (255, 230, 70)), (95, (70, 140, 255))]:
            cv2.ellipse(holo_layer, (int(cx + pan_x), int(cy + 215 + pan_y)),
                        (int(r_ring * zoom), int(r_ring * 0.26 * zoom)), 0, 0, 360, col_ring, 2, cv2.LINE_AA)

    # 6. Render Outer India Border
    o_verts, o_edges = OUTLINE_MESH
    o_2d = project_3d(o_verts, yaw, pitch, zoom, pan_x, pan_y, cx, cy)
    for i, j in o_edges:
        cv2.line(holo_layer, o_2d[i], o_2d[j], (255, 240, 80), 2 if zoom_level == 1 else 1, cv2.LINE_AA)

    # 7. Render States (Level 2+) & Cities/Monuments (Level 3+)
    for idx, st in enumerate(STATES_DATA):
        is_selected = (idx == selected_state_idx)

        # Draw State Borders when Zoom >= 1.35x or if State is Selected
        if zoom_level >= 2 or is_selected:
            s_verts, s_edges = st["mesh"]
            s_2d = project_3d(s_verts, yaw, pitch, zoom, pan_x, pan_y, cx, cy)
            st_color = (70, 180, 255) if is_selected else (220, 210, 60)
            st_thick = 2 if is_selected else 1
            for i, j in s_edges:
                cv2.line(holo_layer, s_2d[i], s_2d[j], st_color, st_thick, cv2.LINE_AA)

            # State Name Label
            ax, ay = state_screen_pts[idx]
            cv2.circle(holo_layer, (ax, ay), 4 if is_selected else 3, (255, 255, 255), -1)
            cv2.putText(holo_layer, st["name"], (ax + 8, ay - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46 if is_selected else 0.40, st_color, 1, cv2.LINE_AA)

        # Draw Cities & Heritage Monuments when Zoom >= 2.15x or State is Selected
        if zoom_level >= 3 or is_selected:
            # Major Cities (Cyan Dots)
            for city_name, cx_coord, cy_coord in st["cities"]:
                c_pt = project_3d(np.array([[cx_coord, cy_coord, 0.04]]), yaw, pitch, zoom, pan_x, pan_y, cx, cy)[0]
                cv2.circle(holo_layer, c_pt, 4, (255, 255, 100), -1, cv2.LINE_AA)
                cv2.putText(holo_layer, city_name, (c_pt[0] + 7, c_pt[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 180), 1, cv2.LINE_AA)

            # Heritage Monuments (Glowing Amber/Orange Diamonds)
            for mon_name, mx_coord, my_coord in st["monuments"]:
                m_pt = project_3d(np.array([[mx_coord, my_coord, 0.05]]), yaw, pitch, zoom, pan_x, pan_y, cx, cy)[0]
                # Draw diamond marker
                pts_dia = np.array([
                    [m_pt[0], m_pt[1] - 6], [m_pt[0] + 6, m_pt[1]],
                    [m_pt[0], m_pt[1] + 6], [m_pt[0] - 6, m_pt[1]]
                ])
                cv2.polylines(holo_layer, [pts_dia], True, (60, 165, 255), 2, cv2.LINE_AA)
                cv2.putText(holo_layer, f"* {mon_name}", (m_pt[0] + 9, m_pt[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 200, 255), 1, cv2.LINE_AA)

    # 8. Apply Holographic Bloom Glow
    glow_soft = cv2.GaussianBlur(holo_layer, (0, 0), sigmaX=9, sigmaY=9)
    glow_wide = cv2.GaussianBlur(holo_layer, (0, 0), sigmaX=22, sigmaY=22)
    final_frame = cv2.add(dark_bg, holo_layer)
    final_frame = cv2.addWeighted(final_frame, 1.0, glow_soft, 0.82, 0)
    final_frame = cv2.addWeighted(final_frame, 1.0, glow_wide, 0.42, 0)

    # 9. Top-Left Geo-Intelligence & Selected State Card
    if selected_state_idx is not None:
        st = STATES_DATA[selected_state_idx]
        cv2.rectangle(final_frame, (25, 25), (445, 265), (70, 180, 255), 2)
        cv2.putText(final_frame, f"STATE LOCKED // {st['name']}", (40, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (80, 195, 255), 2, cv2.LINE_AA)
        cv2.line(final_frame, (40, 68), (430, 68), (70, 180, 255), 1)
        cv2.putText(final_frame, f"COORDINATES : {st['lat_lon']}", (40, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(final_frame, f"CAPITAL     : {st['capital']}", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 240, 120), 1, cv2.LINE_AA)
        
        city_list = ", ".join([c[0] for c in st["cities"]])
        cv2.putText(final_frame, f"MAJOR CITIES: {city_list}", (40, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 255), 1, cv2.LINE_AA)
        
        cv2.putText(final_frame, "HERITAGE MONUMENTS:", (40, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 195, 255), 1, cv2.LINE_AA)
        for m_i, (m_name, _, _) in enumerate(st["monuments"]):
            cv2.putText(final_frame, f"  > {m_name}", (40, 200 + m_i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.rectangle(final_frame, (25, 25), (435, 110), (255, 220, 60), 1)
        cv2.putText(final_frame, "BHARAT GEO-HOLOGRAM // MULTI-SCALE", (40, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 240, 120), 1, cv2.LINE_AA)
        cv2.putText(final_frame, mode_text, (40, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 190, 255), 1, cv2.LINE_AA)

    # Bottom Legend
    cv2.putText(final_frame, "[2 HANDS SPREAD: ZOOM IN (COUNTRY -> STATES -> CITIES)]   [PINCH ON STATE: INSPECT]   [2 HANDS CLOSE: RESET]   [ESC: EXIT]",
                (cx - 525, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 240, 255), 1, cv2.LINE_AA)

    cv2.imshow(WINDOW_NAME, final_frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()
