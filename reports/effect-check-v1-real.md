# effect-check-v1 on real photos

Date: 2026-12-03. Requirement: FR-08. The learned before/after check (`effect_check/learned.py`, siamese
MobileNetV3-small, trained on synthetic pairs only) scored on real before/after pairs, against the brightness
measure the Engine runs today.

**Pairs.** 12 pairs cut from the team's demo video (the dormitory room, a phone held by a team member):
7 where the ceiling light really went on or off (236 to 250 s of the video, both orders) and 5 where nothing
changed (236/238, 246/248, 248/250, 309/311, 310/312). Each frame is the phone footage of the video frame. The
lamp box comes from the ceiling-light detector (`light-yolo11n-hn2`) on the lit frame of the same view, and
both checks run through `Engine.check_effect` with that box. The frames stay local (C-05).

| Check | Light changed (7) | Nothing changed (5) | All (12) |
|---|---|---|---|
| Learned MobileNetV3 (`check.learned: true`) | 2 | 4 | 6 |
| Brightness measure (default) | 7 | 1 | 8 |

**Reading.** Trained on synthetic scenes only, the learned check misses most real switch-overs: it answers
"no change" on 4 of 7 and is unsure on 1. The brightness measure catches every real change but calls
camera movement a change on 2 of the 5 still pairs and is unsure on 2 more (the handheld video frames move between takes; on the hub the
camera stands still between the before and after photo). The brightness measure stays the running check, and
`check.learned` stays `false` until the learned check is retrained with real pairs.
