# Group 24 poster — replacement panels (draft)

Drop-in English text for the weak panels. Each block fits roughly the space of the panel it replaces.
Numbers come from `results/` (fixed arm) unless marked *[team cart study]*, which are copied from the
group_00 poster and should be checked by whoever ran the cart experiments.

---

## Title (optional)

**Real-Time Robotic Catching under Wind and Spin**
*Tianyue Jia, Qianya Gao, Xinyi Li*

---

## BACKGROUND (replaces the padding/rotation results, which move to RESULTS)

**What makes catching hard?**
A catch must reach the right place at the right time, then absorb an impact that can exceed a joint
acceleration limit within 2 ms. Prior catchers optimize where and when to catch under joint limits
[1], absorb impact by staying compliant along the impact direction [2, 3], and humans start closing the
hand a fixed time before contact [4]. We use only model-based estimation, MPC and QP control — no
learning.

**What counts as a qualified catch?** *(keep the existing text)*
A stable 2 s hold within seven-joint travel, torque, speed (1 rad/s) and acceleration (4 rad/s²) limits.

---

## RESULTS — replaces "How much acceleration margin helps?"

**Estimate the wind, tolerate the miss**
A likelihood-ratio test switches to a constant-wind flight model only when the camera data support it
(steady-wind forecast error 13.1 → 5.2 mm). If no intercept meets the 5 mm terminal bound, MPC
minimizes the miss within 8 cm instead of keeping a stale plan.

| Qualified / 96 | Calm | Steady | Gust |
| --- | ---: | ---: | ---: |
| Original pipeline | 0 | 0 | 0 |
| Rolling MPC | 81 | 22 | 11 |
| + wind estimate | 81 | 44 | 12 |
| + fallback | 81 | 45 | 20 |

*Fresh seeds 962–973. Figure option: `results/figures/fig3_wind_stages.png`.*

---

## RESULTS — replaces "A fast palm still needs room to brake"

**Close before contact**
Starting the 140 ms finger closure 115 ms before the predicted arrival — not at touch — doubled held
catches with a stiffer hand contact (115 → 236 of 384 held-out throws; qualified 72 → 135). At a
160 ms lead the fingers close before the object arrives and holds collapse: the gain comes from
timing, not force.

*Figure option: `results/figures/fig2_lead_sweep.png`.*

---

## RESULTS CONTINUED — add under the contact-preview scatter

**Predict contact, don't wait for it**
Real sensors report touch late. We place a model object at the camera estimate, let the model predict
the contact, and brake then — no simulator state and no fingertip forces after touch.

| Fresh seeds 4001–4012 | Throws | Held | Qualified |
| --- | ---: | ---: | ---: |
| Calm ball | 96 | 85 | 65 |
| Steady wind | 96 | 57 | 28 |
| Gust | 96 | 48 | 19 |
| Four shapes | 384 | 303 | 151 |

Waiting for touch (20 ms late) qualified 0/288 balls and 1/384 shapes. With true state after touch,
69, 34, 27 and 235 qualified.

---

## RESULTS CONTINUED — append to "Which tracking term helps on a cart?"

**Moving the base extends reach** *[team cart study]*
Unlocking the base raised qualified holds from 10 to 25 on 128 matched arcs; at 0.35–0.85 m offsets,
from 0/64 to 12/64.

---

## RESULTS CONTINUED — "When should the fingers close?" (shortened)

Pre-bending the fingers to 0.46 rad at estimated speeds ≥ 1.55 m/s, with a backup closure on touch plus
an inward track, raised qualified catches from 27 to 43 of 96. *(keep the 2×2 table)*

---

## CONCLUSION strip (new, bottom of poster)

**Takeaways**
1. **Predict, don't react.** Acting on model-predicted contact makes limit-respecting catches possible
   with realistic sensing: 0 → 112/288 balls, 1 → 151/384 shapes.
2. **Estimate the wind, tolerate the miss.** Wind gating plus a best-effort fallback doubled steady-wind
   qualified catches (22 → 45 of 96).
3. **Timing beats force.** Closing 115 ms before arrival doubled holds under stiffer contact.
4. **The base adds reach.** Large offsets the arm alone never caught became catchable (0 → 12/64).

**Assumptions.** Simulation only (MuJoCo); soft hand contact equivalent to ≈2 cm padding; known object
geometry and inertia; motion-capture-grade pose (1°); zero or compensated command latency.
**Not adopted** (no gain on held-out objects): size-adaptive finger aperture, catch-point shifts,
post-catch wrist tilt-back and push, softer post-catch braking.

**References**
[1] Bäuml, Wimböck, Hirzinger, *Kinematically optimal catching a flying ball with a hand-arm-system*,
IROS 2010. [2] *IMA-Catcher*, arXiv:2506.20801, 2025. [3] *AthenaZero*, arXiv:2609.19194, 2026.
[4] Cesqui, Russo, Lacquaniti, d'Avella, *Grasping in one-handed catching in relation to performance*,
PLOS ONE 2016. Tools: MuJoCo (2012), LEAP Hand (2023), OSQP (2020), Google Scanned Objects (2022).
