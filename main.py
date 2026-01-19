import cv2
import numpy as np
import mediapipe as mp
import time
import random
import math


# ----------------------------
# Utility functions
# ----------------------------

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def dist(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def draw_text_box(img, text, x, y, scale=0.7, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (x, y), (x + tw + 14, y + th + baseline + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 7, y + th + 7), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

def format_time(seconds):
    seconds = max(0.0, float(seconds))
    return f"{seconds:.2f}s"

def draw_center_text(frame, text, scale=3.5, thickness=7):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (frame.shape[1] - tw) // 2
    y = (frame.shape[0] + th) // 2
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


# ----------------------------
# Palm tracker (smooth + speed boost)
# ----------------------------

class PalmTracker:
    def __init__(self, alpha=0.55, boost=0.85):
        self.alpha = alpha
        self.boost = boost
        self.prev = None
        self.prev2 = None

    def update(self, point):
        if point is None:
            return None

        x, y = point
        if self.prev is None:
            self.prev = (x, y)
            self.prev2 = (x, y)
            return (x, y)

        px, py = self.prev
        sx = int(self.alpha * x + (1 - self.alpha) * px)
        sy = int(self.alpha * y + (1 - self.alpha) * py)

        p2x, p2y = self.prev2
        vx = sx - p2x
        vy = sy - p2y

        bx = int(sx + self.boost * vx)
        by = int(sy + self.boost * vy)

        self.prev2 = self.prev
        self.prev = (sx, sy)
        return (bx, by)


# ----------------------------
# Pose palm center estimation
# ----------------------------

def get_palm_points(pose_landmarks, w, h):
    """
    Returns dict: {"L": (x,y) or None, "R": (x,y) or None}
    Uses elbow->wrist direction to project forward (palm center feel).
    """
    if pose_landmarks is None:
        return {"L": None, "R": None}

    lm = pose_landmarks.landmark

    hands = {
        "L": (13, 15),  # elbow, wrist
        "R": (14, 16)   # elbow, wrist
    }

    PROJECT = 0.45
    out = {"L": None, "R": None}

    for side, (elbow_idx, wrist_idx) in hands.items():
        ex, ey = lm[elbow_idx].x, lm[elbow_idx].y
        wx, wy = lm[wrist_idx].x, lm[wrist_idx].y

        e_vis = lm[elbow_idx].visibility if hasattr(lm[elbow_idx], "visibility") else 1.0
        w_vis = lm[wrist_idx].visibility if hasattr(lm[wrist_idx], "visibility") else 1.0

        if e_vis < 0.15 and w_vis < 0.15:
            continue

        vx = wx - ex
        vy = wy - ey

        px = wx + PROJECT * vx
        py = wy + PROJECT * vy

        x = clamp(int(px * w), 0, w - 1)
        y = clamp(int(py * h), 0, h - 1)

        out[side] = (x, y)

    return out


# ----------------------------
# UI Button logic (hover + hold to click)
# ----------------------------

class PalmButton:
    def __init__(self, x, y, w, h, label, action):
        self.rect = (x, y, w, h)
        self.label = label
        self.action = action
        self.hover_start = None
        self.hold_time = 0.65  # seconds

    def contains(self, p):
        x, y, w, h = self.rect
        return (x <= p[0] <= x + w) and (y <= p[1] <= y + h)

    def update(self, palms):
        """
        returns True if clicked
        """
        now = time.time()
        hovering = any(self.contains(p) for p in palms)

        if hovering:
            if self.hover_start is None:
                self.hover_start = now
            elif (now - self.hover_start) >= self.hold_time:
                self.hover_start = None
                return True
        else:
            self.hover_start = None

        return False

    def draw(self, frame, palms):
        x, y, w, h = self.rect
        hovering = any(self.contains(p) for p in palms)

        # Draw box
        color = (255, 255, 255) if hovering else (180, 180, 180)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

        # progress fill when holding
        if hovering and self.hover_start is not None:
            p = min(1.0, (time.time() - self.hover_start) / self.hold_time)
            fill_w = int(w * p)
            cv2.rectangle(frame, (x, y), (x + fill_w, y + h), (255, 255, 255), -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 2)

        # Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.9
        thickness = 2
        (tw, th), _ = cv2.getTextSize(self.label, font, scale, thickness)
        tx = x + (w - tw) // 2
        ty = y + (h + th) // 2
        cv2.putText(frame, self.label, (tx, ty), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


# ----------------------------
# Game 1: Touch Targets
# ----------------------------

class TouchTargetsGame:
    def __init__(self, frame_w, frame_h, total_targets=15):
        self.w = frame_w
        self.h = frame_h
        self.total_targets = total_targets
        self.reset()

    def reset(self):
        self.targets_touched = 0
        self.start_time = time.time()
        self.completed = False
        self.completed_time = None
        self.target = self.spawn_target()
        self.hit_flash_until = 0

    def spawn_target(self):
        r = random.randint(25, 45)
        x = random.randint(r + 30, self.w - r - 30)
        y = random.randint(r + 120, self.h - r - 30)
        return (x, y, r)

    def update(self, palms):
        if self.completed:
            return True

        for p in palms:
            tx, ty, tr = self.target
            if dist(p, (tx, ty)) <= tr:
                self.targets_touched += 1
                self.hit_flash_until = time.time() + 0.18

                if self.targets_touched >= self.total_targets:
                    self.completed = True
                    self.completed_time = time.time() - self.start_time
                    return True

                self.target = self.spawn_target()
                return False
        return False

    def render(self, frame, palms):
        if not self.completed:
            tx, ty, tr = self.target
            cv2.circle(frame, (tx, ty), tr, (0, 255, 255), 3)
            if time.time() < self.hit_flash_until:
                cv2.circle(frame, (tx, ty), tr + 12, (255, 255, 255), 3)

        for p in palms:
            cv2.circle(frame, p, 14, (0, 0, 255), -1)
            cv2.circle(frame, p, 22, (0, 0, 255), 2)

        elapsed = (time.time() - self.start_time) if not self.completed else self.completed_time

        draw_text_box(frame, "MODE: TOUCH TARGETS", 15, 15)
        draw_text_box(frame, f"TARGETS: {self.targets_touched}/{self.total_targets}", 15, 60)
        draw_text_box(frame, f"TIME: {format_time(elapsed)}", 15, 105)


# ----------------------------
# Game 2: Cleaning Screen
# ----------------------------

class CleaningGame:
    def __init__(self, frame_w, frame_h, win_threshold=95):
        self.w = frame_w
        self.h = frame_h
        self.win_threshold = win_threshold
        self.reset()

    def reset(self):
        self.start_time = time.time()
        self.brush_radius = 55

        self.completed = False
        self.completed_time = None

        self.mask = np.ones((self.h, self.w), dtype=np.uint8) * 255
        noise = np.random.randint(0, 60, (self.h, self.w), dtype=np.uint8)
        self.mask = cv2.add(self.mask, noise)

        self.last_progress = 0.0

    def compute_cleaned_percentage(self):
        cleaned = np.count_nonzero(self.mask <= 20)
        total = self.mask.size
        return (cleaned / total) * 100.0

    def update(self, palms):
        if self.completed:
            return True

        for p in palms:
            cv2.circle(self.mask, p, self.brush_radius, 0, -1)

        self.last_progress = self.compute_cleaned_percentage()

        if self.last_progress >= self.win_threshold:
            self.completed = True
            self.completed_time = time.time() - self.start_time
            return True

        return False

    def render(self, frame, palms):
        dirt_rgb = np.zeros_like(frame)
        dirt_rgb[:] = (55, 55, 55)

        alpha = (self.mask.astype(np.float32) / 255.0)
        alpha_3 = cv2.merge([alpha, alpha, alpha])

        overlay = (dirt_rgb.astype(np.float32) * alpha_3 + frame.astype(np.float32) * (1 - alpha_3))
        frame[:] = overlay.astype(np.uint8)

        for p in palms:
            cv2.circle(frame, p, 14, (0, 255, 0), -1)
            cv2.circle(frame, p, 22, (0, 255, 0), 2)

        elapsed = (time.time() - self.start_time) if not self.completed else self.completed_time

        draw_text_box(frame, "MODE: CLEANING SCREEN", 15, 15)
        draw_text_box(frame, f"CLEANED: {self.last_progress:.1f}%", 15, 60)
        draw_text_box(frame, f"TIME: {format_time(elapsed)}", 15, 105)

        bar_x, bar_y = 15, 150
        bar_w, bar_h = 320, 24
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 2)
        filled = int((min(self.last_progress, 100.0) / 100.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), (255, 255, 255), -1)


# ----------------------------
# Main App
# ----------------------------

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    mode = "menu"
    touch_game = None
    clean_game = None

    best_targets_time = None
    best_clean_time = None

    best_popup_text = None
    best_popup_until = 0


    TOTAL_TARGETS = 15
    CLEAN_WIN_THRESHOLD = 95

    btn_w, btn_h = 380, 70
    menu_buttons = []   # will initialize after we know frame width

    end_buttons_targets = []
    end_buttons_cleaning = []


    countdown_active = False
    countdown_start_time = None
    countdown_seconds = 3
    pending_mode = None

    left_tracker = PalmTracker(alpha=0.60, boost=0.95)
    right_tracker = PalmTracker(alpha=0.60, boost=0.95)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Initialize menu buttons once (after we know screen size)
        if len(menu_buttons) == 0:
            x = (w - btn_w) // 2
            y1 = 230
            menu_buttons = [
                PalmButton(x, y1, btn_w, btn_h, "TOUCH TARGETS", "targets"),
                PalmButton(x, y1 + 100, btn_w, btn_h, "CLEAN SCREEN", "cleaning"),
                PalmButton(x, y1 + 200, btn_w, btn_h, "QUIT", "quit"),
            ]

        # Initialize end screen buttons once
        if len(end_buttons_targets) == 0:
            bw, bh = 260, 70
            x1 = (w // 2) - bw - 30
            x2 = (w // 2) + 30
            y = h - 120

            end_buttons_targets = [
                PalmButton(x1, y, bw, bh, "RESTART", "restart_targets"),
                PalmButton(x2, y, bw, bh, "MENU", "menu"),
            ]

        if len(end_buttons_cleaning) == 0:
            bw, bh = 260, 70
            x1 = (w // 2) - bw - 30
            x2 = (w // 2) + 30
            y = h - 120

            end_buttons_cleaning = [
                PalmButton(x1, y, bw, bh, "RESTART", "restart_cleaning"),
                PalmButton(x2, y, bw, bh, "MENU", "menu"),
            ]


        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_draw.DrawingSpec(thickness=2, circle_radius=2),
                mp_draw.DrawingSpec(thickness=2),
            )

        palm_dict = get_palm_points(results.pose_landmarks, w, h)

        L = left_tracker.update(palm_dict["L"])
        R = right_tracker.update(palm_dict["R"])

        palms = []
        if L is not None:
            palms.append(L)
        if R is not None:
            palms.append(R)

        # -------------------------
        # Countdown
        # -------------------------
        if countdown_active:
            elapsed_cd = time.time() - countdown_start_time
            remaining = countdown_seconds - int(elapsed_cd)

            draw_text_box(frame, "GET READY", 15, 15, scale=1.0, thickness=2)

            if remaining > 0:
                draw_center_text(frame, str(remaining), scale=4.0, thickness=8)
            else:
                draw_center_text(frame, "GO", scale=3.5, thickness=7)

            for p in palms:
                cv2.circle(frame, p, 10, (255, 0, 0), -1)

            if elapsed_cd >= countdown_seconds:
                countdown_active = False
                mode = pending_mode
                pending_mode = None
                if mode == "targets":
                    touch_game = None
                elif mode == "cleaning":
                    clean_game = None

            cv2.imshow("Pose Games", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                break
            continue

        # -------------------------
        # Interactive menu buttons
        # -------------------------
        if mode == "menu":
            draw_text_box(frame, "VISION POSE GAMES (PALM UI)", 15, 15, scale=1.0, thickness=2)

            bt = "N/A" if best_targets_time is None else format_time(best_targets_time)
            bc = "N/A" if best_clean_time is None else format_time(best_clean_time)

            draw_text_box(frame, f"BEST TIME (TARGETS): {bt}", 15, 70)
            draw_text_box(frame, f"BEST TIME (CLEANING): {bc}", 15, 115)

            draw_text_box(frame, "Hover palm on a button and HOLD to select", 15, 160)

            btn_w, btn_h = 380, 70
            x = (w - btn_w) // 2
            y1 = 230

            # draw + update buttons
            selected = None
            for b in menu_buttons:
                b.draw(frame, palms)
                if b.update(palms):
                    selected = b.action
                    break

            if selected == "quit":
                break

            if selected in ("targets", "cleaning"):
                countdown_active = True
                countdown_start_time = time.time()
                pending_mode = selected

        # -------------------------
        # Targets game
        # -------------------------
        elif mode == "targets":
            if touch_game is None:
                touch_game = TouchTargetsGame(w, h, total_targets=TOTAL_TARGETS)

            done = touch_game.update(palms)
            touch_game.render(frame, palms)

            if done:
                t = touch_game.completed_time
                draw_text_box(frame, "COMPLETED - TOUCH TARGETS", 15, 200, scale=1.0)
                draw_text_box(frame, f"TIME TAKEN: {format_time(t)}", 15, 250, scale=1.0)

                if best_targets_time is None or t < best_targets_time:
                    best_targets_time = t
                    best_popup_text = f"NEW BEST TIME (TARGETS): {format_time(t)}"
                    best_popup_until = time.time() + 2.5

                # Palm buttons for end screen
                selected_end = None
                for b in end_buttons_targets:
                    b.draw(frame, palms)
                    if b.update(palms):
                        selected_end = b.action
                        break

                if selected_end == "restart_targets":
                    touch_game.reset()

                elif selected_end == "menu":
                    mode = "menu"
                    touch_game = None


        # -------------------------
        # Cleaning game
        # -------------------------
        elif mode == "cleaning":
            if clean_game is None:
                clean_game = CleaningGame(w, h, win_threshold=CLEAN_WIN_THRESHOLD)

            done = clean_game.update(palms)
            clean_game.render(frame, palms)

            if done:
                t = clean_game.completed_time
                draw_text_box(frame, "COMPLETED - CLEAN SCREEN", 15, 210, scale=1.0)
                draw_text_box(frame, f"TIME TAKEN: {format_time(t)}", 15, 260, scale=1.0)

                if best_clean_time is None or t < best_clean_time:
                    best_clean_time = t
                    best_popup_text = f"NEW BEST TIME (CLEANING): {format_time(t)}"
                    best_popup_until = time.time() + 2.5

                # Palm buttons for end screen
                selected_end = None
                for b in end_buttons_cleaning:
                    b.draw(frame, palms)
                    if b.update(palms):
                        selected_end = b.action
                        break

                if selected_end == "restart_cleaning":
                    clean_game.reset()

                elif selected_end == "menu":
                    mode = "menu"
                    clean_game = None


        # palms overlay always
        for p in palms:
            cv2.circle(frame, p, 10, (255, 0, 0), -1)

        if best_popup_text is not None and time.time() < best_popup_until:
            draw_text_box(frame, best_popup_text, 15, h - 60, scale=0.9, thickness=2)
        elif best_popup_text is not None and time.time() >= best_popup_until:
            best_popup_text = None


        cv2.imshow("Pose Games", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            break
        if key in (ord('m'), ord('M')):
            mode = "menu"
            touch_game = None
            clean_game = None
        if key in (ord('r'), ord('R')):
            if mode == "targets" and touch_game is not None:
                touch_game.reset()
            if mode == "cleaning" and clean_game is not None:
                clean_game.reset()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
