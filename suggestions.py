"""
Rule-based suggestion generator. Honest, observation-grounded.

We don't infer diet from face. We do flag observable shifts and tie them to
common-sense actions (sleep, water, stretching, posture, outfit cohesion).
"""

def generate(current, previous, time_ctx):
    """
    current : dict of current metrics (from analyzer.analyze)
    previous: dict of previous comparable metrics, or None
    time_ctx: {"hour": int, "label": str, "delta_hours": float|None}
    Returns: {"observations": [...], "suggestions": [...], "comparisons": [...]}
    """
    observations = []
    suggestions  = []
    comparisons  = []

    # ---------- Observations on current scan ----------
    under_eye = current.get("under_eye_ratio", 100)
    if under_eye < 78:
        observations.append({"area": "Under-eye", "note": "pronounced shadow vs. cheek tone"})
    elif under_eye < 88:
        observations.append({"area": "Under-eye", "note": "mild shadow vs. cheek tone"})
    else:
        observations.append({"area": "Under-eye", "note": "well-lit, no major shadow"})

    ear = current.get("eye_aspect_ratio", 0.3)
    if ear < 0.20:
        observations.append({"area": "Eyes", "note": "narrow / heavy lids"})
    elif ear > 0.32:
        observations.append({"area": "Eyes", "note": "wide / alert"})
    else:
        observations.append({"area": "Eyes", "note": "normal opening"})

    tilt = current.get("facial_tilt_deg", 0)
    if abs(tilt) > 8:
        side = "right" if tilt > 0 else "left"
        observations.append({"area": "Posture", "note": f"head tilted ~{abs(tilt):.0f}° to the {side}"})

    smile = current.get("smile_ratio", 2.0)
    if smile < 1.8:
        observations.append({"area": "Expression", "note": "neutral / closed"})
    elif smile > 2.6:
        observations.append({"area": "Expression", "note": "smiling"})

    redness = current.get("skin_lab_a", 128)
    if redness > 145:
        observations.append({"area": "Skin", "note": "elevated redness in cheek/forehead patches"})

    outfit = current.get("outfit") or {}
    harmony = (outfit.get("harmony") or {}).get("label")
    if harmony:
        observations.append({"area": "Outfit", "note": f"{harmony} color combination"})
    bright = outfit.get("brightness")
    if isinstance(bright, (int, float)):
        if bright < 25:
            observations.append({"area": "Outfit", "note": "predominantly dark tones"})
        elif bright > 75:
            observations.append({"area": "Outfit", "note": "predominantly light tones"})

    # ---------- Comparisons against baseline ----------
    if previous:
        def delta(key):
            cur = current.get(key)
            prv = previous.get(key)
            if cur is None or prv is None:
                return None
            return cur - prv

        d_ue = delta("under_eye_ratio")
        if d_ue is not None and abs(d_ue) >= 4:
            if d_ue < 0:
                comparisons.append({
                    "metric": "Under-eye shadow",
                    "direction": "worse",
                    "detail": f"darker by {abs(d_ue):.1f} pts vs. your previous similar-time scan",
                })
                suggestions.append("Under-eye area looks darker than your baseline. If sleep was short, that's the likely cause — water and a few minutes of cold compress can help.")
            else:
                comparisons.append({
                    "metric": "Under-eye shadow",
                    "direction": "better",
                    "detail": f"brighter by {d_ue:.1f} pts vs. baseline — improvement",
                })

        d_ear = delta("eye_aspect_ratio")
        if d_ear is not None and abs(d_ear) >= 0.03:
            comparisons.append({
                "metric": "Eye openness",
                "direction": "better" if d_ear > 0 else "worse",
                "detail": f"{'wider' if d_ear > 0 else 'heavier'} by {abs(d_ear):.2f} EAR units",
            })

        d_red = delta("skin_lab_a")
        if d_red is not None and abs(d_red) >= 4:
            comparisons.append({
                "metric": "Skin redness",
                "direction": "changed",
                "detail": f"{'+' if d_red > 0 else ''}{d_red:.1f} on the LAB red axis vs. baseline",
            })
            if d_red > 4:
                suggestions.append("Skin reads notably redder than your baseline. Heat, sun, alcohol, or a new product can do this — worth noting if it persists.")

        d_sym = delta("facial_symmetry")
        if d_sym is not None and abs(d_sym) >= 0.04:
            comparisons.append({
                "metric": "Facial symmetry",
                "direction": "changed",
                "detail": f"shift of {d_sym:+.2f} (likely posture/angle difference, not anatomy)",
            })

        d_bright = delta("skin_brightness")
        if d_bright is not None and abs(d_bright) >= 8:
            comparisons.append({
                "metric": "Skin brightness",
                "direction": "changed",
                "detail": f"{d_bright:+.1f}% vs. baseline (heavily lighting-dependent — interpret with care)",
            })

    else:
        comparisons.append({
            "metric": "Baseline",
            "direction": "info",
            "detail": "No prior scan within a comparable time window. This becomes your first baseline.",
        })

    # ---------- Posture / tiredness / outfit suggestions ----------
    if abs(tilt) > 8:
        suggestions.append(f"Head is tilted {abs(tilt):.0f}°. A 30-second neck stretch (slow side-to-side, then chin tuck) usually fixes this.")

    if ear < 0.20:
        suggestions.append("Eyes are reading heavy. If you've been on a screen for a while, the 20-20-20 rule (look 20 ft away for 20 sec, every 20 min) is the cheapest help.")

    if under_eye < 78 and not any("Under-eye" in c.get("metric", "") for c in comparisons):
        suggestions.append("Under-eye shadow is pronounced today. Sleep, hydration, and reduced screen brightness in the evening are the practical levers.")

    harmony_label = (outfit.get("harmony") or {}).get("label") if outfit else None
    if harmony_label == "mixed":
        suggestions.append("Outfit colors don't form a typical harmony. Easy win: keep your top two dominant colors within 45° on the color wheel (analogous), or push to 180° (complementary).")

    if isinstance(bright, (int, float)) and bright < 22:
        suggestions.append("Outfit is very dark across the board — a brighter accessory or visible shirt collar can lift the read without changing the fit.")

    # ---------- Time-of-day suggestions ----------
    hour = time_ctx.get("hour", 12)
    if hour < 9:
        suggestions.append("Morning anchor: 300–500 ml of water before caffeine. Single highest-leverage habit for facial puffiness.")
    elif 13 <= hour <= 15:
        suggestions.append("Afternoon dip window — 10 minutes of walking usually beats a second coffee for energy and complexion.")
    elif 22 <= hour or hour < 5:
        suggestions.append("Late-hour scan: getting to bed within 90 minutes is the single thing that will move your morning metrics most.")

    # ---------- Honest framing if everything's quiet ----------
    if not suggestions:
        suggestions.append("Nothing stands out. Metrics are stable against your baseline — keep doing what you're doing.")

    return {
        "observations": observations,
        "suggestions":  suggestions,
        "comparisons":  comparisons,
    }