#---------POSTIONER-------------
MODEL_PATH = "postionerbest.pt"
IMAGE_FOLDER = "inputs images"
OUTPUT_FOLDER = "outputs"
CONFIDENCE = 0.70
#------------camera---------------------
CAMERA_SOURCE = 0

# ---------- ROI (LOCK THIS TO LED ONLY) ----------
ROI_X = 10
ROI_Y = 40
ROI_W = 100
ROI_H = 100

# ---------- STATE CONFIRMATION ----------
CLOSED_CONFIRM_FRAMES = 4
OPEN_CONFIRM_FRAMES = 6

# ---------- LED STRICT PARAMETERS ----------
LED_MIN_AREA = 25
LED_MAX_AREA = 180

MIN_V = 180                   # VERY BRIGHT ONLY
RED_DOMINANCE = 70             # R >> G,B
MIN_CIRCULARITY = 0.45
MIN_SOLIDITY = 0.65            # Reject fingers/reflections;/
RED_MIN_AREA = 50