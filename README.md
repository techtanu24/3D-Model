# Discover Bharat — Interactive 3D Heritage & Tourism Atlas

An interactive 3D map and geo-intelligence web application designed for exploring Indian states, major cities, and UNESCO heritage monuments. Includes both a zero-dependency **Web Application** (`index.html`) for smooth mouse/touch tourism exploration and **Python Computer Vision prototypes** (`india_zoom_hud.py`, `hud.py`) powered by MediaPipe hand-gesture tracking.

---

## Key Features

### 1. Web Tourism Explorer (`index.html`)
* **Complete 28-State & UT Atlas:** Interlocking 3D-extruded map covering all regions of India from Ladakh to Tamil Nadu & Kerala, the Northeast states, and the Andaman & Nicobar Islands.
* **Semantic Progressive Zoom (3 Levels):**
  * **Level 1 (`< 1.25x`):** Clean national silhouette with glowing antique-gold borders.
  * **Level 2 (`1.25x – 1.95x`):** State boundaries and names dynamically fade in.
  * **Level 3 (`> 1.95x`):** Major cities and heritage monument markers appear without clutter.
* **Interactive Destination Drawer:** Clicking any state (or choosing from the **Jump to State** dropdown) elevates the state in 3D and opens a frosted-glass info card displaying:
  * Exact **Latitude & Longitude** coordinates
  * **State Capital** and major urban hubs
  * Iconic **Heritage Monuments** with historical descriptions
* **Zero External Dependencies:** Built with pure HTML5 Canvas, CSS3, and vanilla JavaScript—runs offline and deploys easily on GitHub Pages, Vercel, or Netlify.

### 2. Python Hand-Gesture Prototypes (`india_zoom_hud.py` & `hud.py`)
* **Real-Time 2-Hand Tracking:** Uses Google MediaPipe `HandLandmarker` to track 21 keypoints per hand via webcam.
* **Touchless Gestures:**
  * **Two-Hand Spread:** Zooms smoothly from Country → States → Cities & Monuments.
  * **One-Hand Pinch:** Locks onto a state to inspect coordinates/monuments or rotates the 3D model in space.

---

## Project Structure

```text
jarvis-rocket/
├── index.html              # Main Discover Bharat 3D Tourism Website
├── india_zoom_hud.py       # Python webcam gesture-controlled 3D India map
├── india_hud.py            # Python regional split & city beacon prototype
├── hud.py                  # Python 3D wireframe rocket CAD prototype
├── hand_landmarker.task    # MediaPipe 21-point hand tracking model
└── README.md               # Project documentation
