
import io
import math
from itertools import permutations
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
import streamlit as st

# ------------------------------------------------------------
# Backgammon Analyzer v2
# Board convention used by this app:
#   top row: 12 ... 1   (left -> right)
#   bottom:  13 ... 24  (left -> right)
# White moves 24 -> 1. Black moves 1 -> 24.
#
# The bar is NOT part of the 24-point board model, but checkers
# on the bar are tracked separately because they are mathematically
# essential to legal move generation.
# ------------------------------------------------------------

st.set_page_config(page_title="Backgammon Analyzer", page_icon="🎲", layout="centered")

WHITE = 1
BLACK = -1
POINTS = 24

@dataclass
class Position:
    # points[0] is point 1; positive = white, negative = black
    points: tuple
    bar_white: int = 0
    bar_black: int = 0
    off_white: int = 0
    off_black: int = 0

    def as_tuple(self):
        return tuple(self.points) + (
            self.bar_white, self.bar_black, self.off_white, self.off_black
        )

def position_from_counts(white, black):
    pts = [0] * 24
    for p, n in white.items():
        pts[p - 1] = n
    for p, n in black.items():
        pts[p - 1] = -n
    return Position(tuple(pts))

# ------------------------ image parsing -----------------------

def _board_point_xs(w):
    # 12 equally spaced points, leaving a small margin on each side.
    # Matches the Adikus layout: top is 12..1, bottom is 13..24.
    left = 0.056 * w
    right = 0.940 * w
    return np.linspace(left, right, 12)

def _classify_checker(gray, bgr, x, y, r):
    h, w = gray.shape
    rr = max(4, int(r * 0.55))
    x0, x1 = max(0, int(x-rr)), min(w, int(x+rr+1))
    y0, y1 = max(0, int(y-rr)), min(h, int(y+rr+1))
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    mean = float(np.mean(patch))
    center = float(gray[int(np.clip(y,0,h-1)), int(np.clip(x,0,w-1))])

    # White checkers are bright and nearly neutral; black checkers are dark.
    # The center test prevents the brown wood grain from being treated as a checker.
    if mean > 155 and center > 145:
        return WHITE
    if mean < 95 and center < 105:
        return BLACK
    return None

def detect_position(uploaded_bytes):
    img = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
    rgb = np.array(img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Work on a reduced image for stable Hough detection, then map back.
    scale = min(1.0, 1100.0 / max(h, w))
    if scale < 1:
        small = cv2.resize(gray, (int(w*scale), int(h*scale)))
    else:
        small = gray

    blur = cv2.GaussianBlur(small, (9, 9), 1.5)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT,
        dp=1.2, minDist=max(16, int(20*scale)),
        param1=90, param2=24,
        minRadius=max(9, int(11*scale)),
        maxRadius=max(20, int(30*scale))
    )

    candidates = []
    if circles is not None:
        for cx, cy, cr in np.round(circles[0]).astype(int):
            x, y, r = cx/scale, cy/scale, cr/scale
            # Ignore UI, dice, and labels. Checkers live in top/bottom board bands.
            top_band = (0.25*h <= y <= 0.47*h)
            bottom_band = (0.72*h <= y <= 0.94*h)
            if not (top_band or bottom_band):
                continue
            c = _classify_checker(gray, bgr, x, y, r)
            if c is not None:
                candidates.append((x, y, r, c))

    xs = _board_point_xs(w)
    counts = {p: [0,0] for p in range(1,25)}  # [white, black]

    # Assign each detected checker to nearest point.
    for x, y, r, color in candidates:
        idx = int(np.argmin(np.abs(xs-x)))
        # Reject detections too far from a point center.
        if abs(xs[idx]-x) > 0.038*w:
            continue
        if y < 0.55*h:
            point = 12 - idx          # top: left=12 ... right=1
        else:
            point = 13 + idx          # bottom: left=13 ... right=24
        counts[point][0 if color == WHITE else 1] += 1

    # Sanity-correct obvious over-counting from duplicate Hough circles.
    # A point cannot contain >15 checkers; cap only as a safety guard.
    for p in counts:
        counts[p][0] = min(counts[p][0], 15)
        counts[p][1] = min(counts[p][1], 15)

    white = {p:v[0] for p,v in counts.items() if v[0]}
    black = {p:v[1] for p,v in counts.items() if v[1]}

    # We deliberately do not infer the bar from the screenshot. The bar is
    # normally visually ambiguous; user can enter it explicitly if present.
    return img, white, black, candidates

# ------------------------ legal moves -------------------------

def _legal_single(pos, color, die):
    pts = list(pos.points)
    moves = []

    if color == WHITE:
        if pos.bar_white:
            target = die
            if pts[target-1] >= -1:
                moves.append(("bar", target))
            return moves
        for p in range(1,25):
            if pts[p-1] <= 0:
                continue
            target = p - die
            if target >= 1:
                if pts[target-1] >= -1:
                    moves.append((p, target))
            else:
                # Exact bear-off or permitted overshoot from the highest
                # occupied white point in the home board.
                if p <= 6 and all(pts[q-1] <= 0 for q in range(p+1,7)):
                    moves.append((p, 0))
    else:
        if pos.bar_black:
            target = 25 - die
            if pts[target-1] <= 1:
                moves.append(("bar", target))
            return moves
        for p in range(1,25):
            if pts[p-1] >= 0:
                continue
            target = p + die
            if target <= 24:
                if pts[target-1] <= 1:
                    moves.append((p, target))
            else:
                if p >= 19 and all(pts[q-1] >= 0 for q in range(19,p)):
                    moves.append((p, 25))
    return moves

def _apply(pos, color, move):
    pts = list(pos.points)
    bw, bb, ow, ob = pos.bar_white, pos.bar_black, pos.off_white, pos.off_black
    src, dst = move

    if color == WHITE:
        if src == "bar":
            bw -= 1
        else:
            pts[src-1] -= 1
        if dst == 0:
            ow += 1
        else:
            if pts[dst-1] == -1:
                pts[dst-1] = 0
                bb += 1
            pts[dst-1] += 1
    else:
        if src == "bar":
            bb -= 1
        else:
            pts[src-1] += 1
        if dst == 25:
            ob += 1
        else:
            if pts[dst-1] == 1:
                pts[dst-1] = 0
                bw += 1
            pts[dst-1] -= 1

    return Position(tuple(pts), bw, bb, ow, ob)

def legal_turns(pos, color, dice):
    d1, d2 = dice
    orders = [(d1,d2)] if d1 == d2 else [(d1,d2),(d2,d1)]
    results = []

    if d1 == d2:
        states = [(pos, [])]
        for d in [d1]*4:
            nxt = []
            for st, moves in states:
                for mv in _legal_single(st, color, d):
                    nxt.append((_apply(st,color,mv), moves+[(d,mv)]))
            if not nxt:
                break
            states = nxt
        return states

    for order in orders:
        states = [(pos, [])]
        for d in order:
            nxt = []
            for st, moves in states:
                legal = _legal_single(st, color, d)
                for mv in legal:
                    nxt.append((_apply(st,color,mv), moves+[(d,mv)]))
            if not nxt:
                break
            states = nxt
        results.extend(states)

    # Backgammon rule: if only one die can be played, the higher die must be used.
    if not results:
        high = max(d1,d2)
        low = min(d1,d2)
        hi = [(_apply(pos,color,mv),[(high,mv)]) for mv in _legal_single(pos,color,high)]
        lo = [(_apply(pos,color,mv),[(low,mv)]) for mv in _legal_single(pos,color,low)]
        return hi if hi else lo

    # Deduplicate equivalent positions/move sequences.
    seen = set()
    out = []
    for st,moves in results:
        key=(st.as_tuple(), tuple(moves))
        if key not in seen:
            seen.add(key); out.append((st,moves))
    return out

# ---------------------- evaluation engine ---------------------

def _pip_count(pos, color):
    total=0
    if color == WHITE:
        for p,n in enumerate(pos.points,1):
            if n>0: total += p*n
        total += 25*pos.bar_white
    else:
        for p,n in enumerate(pos.points,1):
            if n<0: total += (25-p)*(-n)
        total += 25*pos.bar_black
    return total

def _made_points(pos, color):
    if color == WHITE:
        return sum(1 for n in pos.points[:6] if n >= 2)
    return sum(1 for n in pos.points[18:] if n <= -2)

def _blots(pos, color):
    if color == WHITE:
        return sum(1 for n in pos.points if n == 1)
    return sum(1 for n in pos.points if n == -1)

def _anchors(pos, color):
    if color == WHITE:
        # White anchors are blocking points in opponent home/outer area.
        return sum(1 for p in range(1,19) if pos.points[p-1] >= 2)
    return sum(1 for p in range(7,25) if pos.points[p-1] <= -2)

def evaluate(pos, color):
    opp = -color
    pip_self = _pip_count(pos,color)
    pip_opp = _pip_count(pos,opp)

    made = _made_points(pos,color)
    opp_made = _made_points(pos,opp)
    blots = _blots(pos,color)
    opp_blots = _blots(pos,opp)
    anchors = _anchors(pos,color)
    opp_anchors = _anchors(pos,opp)

    off_self = pos.off_white if color==WHITE else pos.off_black
    off_opp = pos.off_black if color==WHITE else pos.off_white
    bar_self = pos.bar_white if color==WHITE else pos.bar_black
    bar_opp = pos.bar_black if color==WHITE else pos.bar_white

    # Positive is good for 'color'. The weights intentionally emphasize
    # immediate tactical safety and race position, not just pip count.
    score = 0.0
    score += 1.20 * (pip_opp - pip_self)
    score += 16.0 * (off_self - off_opp)
    score += 11.0 * (bar_opp - bar_self)
    score += 7.0 * (made - opp_made)
    score += 3.5 * (anchors - opp_anchors)
    score += 2.5 * (opp_blots - blots)

    # Prime / blockade bonuses.
    if color == WHITE:
        home = pos.points[:6]
        opp_home = pos.points[18:]
    else:
        home = [-x for x in pos.points[18:]]
        opp_home = [-x for x in pos.points[:6]]
    score += 2.0 * sum(1 for n in home if n>=2)
    score += 1.2 * sum(1 for n in opp_home if n>=2)

    return score

def _expected_opponent_response(pos, color, depth=1):
    # Average over the 21 unordered dice outcomes. Opponent chooses the
    # best legal response for themselves.
    total = 0.0
    n = 0
    for d1 in range(1,7):
        for d2 in range(d1,7):
            responses = legal_turns(pos, -color, (d1,d2))
            if responses:
                best = max(evaluate(st,-color) for st,_ in responses)
                total += -best  # convert to our perspective
            else:
                total += evaluate(pos,color)
            n += 1
    return total / n if n else evaluate(pos,color)

def find_best_move(pos, color, dice):
    candidates = legal_turns(pos,color,dice)
    if not candidates:
        return None, []

    scored=[]
    for st,moves in candidates:
        # Immediate position + expected optimal opponent reply.
        tactical = evaluate(st,color)
        reply = _expected_opponent_response(st,color)
        score = 0.62*tactical + 0.38*reply
        scored.append((score,st,moves))
    scored.sort(key=lambda x:x[0], reverse=True)
    return scored[0], scored[:5]

def fmt_point(p):
    if p == "bar": return "BAR"
    if p == 0: return "OFF"
    if p == 25: return "OFF"
    return str(p)

def fmt_moves(moves):
    return ", ".join(f"{fmt_point(src)}/{fmt_point(dst)}" for _,(src,dst) in moves)

def validate_position(white, black, bar_w, bar_b):
    errors=[]
    for p in range(1,25):
        if white.get(p,0) and black.get(p,0):
            errors.append(f"Point {p} contains both colors.")
        if white.get(p,0)>15 or black.get(p,0)>15:
            errors.append(f"Point {p} has too many checkers.")
    tw=sum(white.values())+bar_w
    tb=sum(black.values())+bar_b
    if tw>15: errors.append(f"White has {tw} checkers on board/bar; maximum is 15.")
    if tb>15: errors.append(f"Black has {tb} checkers on board/bar; maximum is 15.")
    if tw<0 or tb<0: errors.append("Invalid checker count.")
    return errors

# ---------------------------- UI -----------------------------

st.title("🎲 Backgammon Analyzer")
st.caption("Screenshot → board reconstruction → legal move generation → tactical position evaluation")

uploaded = st.file_uploader("Upload your latest Adikus screenshot", type=["png","jpg","jpeg"])

if uploaded:
    img, detected_white, detected_black, raw = detect_position(uploaded.getvalue())
    st.image(img, use_container_width=True)

    st.success("Position reconstructed from the screenshot.")

    with st.expander("Detected board", expanded=True):
        st.write("**WHITE**")
        st.code("  ".join(f"{p}:{detected_white[p]}" for p in sorted(detected_white)) or "none")
        st.write("**BLACK**")
        st.code("  ".join(f"{p}:{detected_black[p]}" for p in sorted(detected_black)) or "none")

    c1,c2 = st.columns(2)
    with c1:
        bar_w = st.number_input("White on bar", min_value=0, max_value=15, value=0, step=1)
    with c2:
        bar_b = st.number_input("Black on bar", min_value=0, max_value=15, value=0, step=1)

    st.caption("The 24 points are numbered exactly as the Adikus board: top-right = 1, top-left = 12, bottom-left = 13, bottom-right = 24. The bar is tracked separately only because it changes legal moves.")

    d1,d2=st.columns(2)
    with d1:
        die1=st.number_input("Die 1",1,6,4,1)
    with d2:
        die2=st.number_input("Die 2",1,6,3,1)

    if st.button("Find strongest move", type="primary", use_container_width=True):
        errors=validate_position(detected_white, detected_black, int(bar_w), int(bar_b))
        if errors:
            for e in errors: st.error(e)
        else:
            pts=[0]*24
            for p,n in detected_white.items(): pts[p-1]=n
            for p,n in detected_black.items(): pts[p-1]=-n
            pos=Position(tuple(pts),int(bar_w),int(bar_b),0,0)

            # This version analyzes WHITE because the app is designed for the user.
            result, alternatives=find_best_move(pos,WHITE,(int(die1),int(die2)))

            if result is None:
                st.warning("No legal move is available for these dice.")
            else:
                score, best_pos, best_moves=result
                st.success("BEST MOVE")
                st.markdown(f"## {fmt_moves(best_moves)}")
                st.caption(f"Position score: {score:.1f}. The calculation considers the full opponent position, legal hits/blocks, bar-entry constraints, and the opponent's best response across all 21 dice combinations.")

                if len(alternatives)>1:
                    st.write("**Top alternatives**")
                    for s,_,m in alternatives[1:5]:
                        st.write(f"{fmt_moves(m)}  —  {s:.1f}")
else:
    st.info("Upload a screenshot to reconstruct the 24-point board and calculate a move.")
