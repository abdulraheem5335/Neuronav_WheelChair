# NeuroNav MVP: guide for the evaluator demo

## 1. One-minute pitch

> Decoding left vs right hand imagery is a crowded research topic, and real users only get it right
> 65-80% of the time. We do not try to win that race. We make the **wheelchair** decide better
> with the imperfect signal people actually have.
> The **camera** finds which ways exist at the next junction. The **brain signal** only has to pick
> one of them. A **Bayesian change-point model** combines the two *while the chair is still
> moving*, and the chair's **speed follows how sure it is**: unsure means slow down, not stop.
> We test this on **real EEG from real people**, on a real vision model and real corridor video,
> against re-implemented methods from the literature.

## 2. What to show (about 8 minutes)

Start the dashboard with `.venv\Scripts\python -m streamlit run app.py`, then walk through:

| Step | Tab | What to say |
|---|---|---|
| 1 | **1 Idea** | The problem, the pipeline, and what is new (section 6). |
| 2 | **2 Demo video** | Play `neuronav_demo_A03.mp4` (and `neuronav_demo_A04.mp4` for a weak user). Point at: the camera overlay (green floor, opening boxes), the real EEG scrolling, the decoder bars reacting when imagery starts, the fused belief rising, and the speed dropping when unsure. Mention the table below the video: the result is not cherry-picked. |
| 3 | **3 EEG decoder** | Day-2 accuracy (tested on a different day than training). 3 of 9 users are weak at left vs right (at most 0.60). Calibration halves the error in the decoder's confidence. |
| 4 | **4 Vision** | Move the frame slider: branch confidences come from the model on real frames. |
| 5 | **5 Try a junction** | Let the evaluator pick a user, a junction and a target, then press **Drive**. All four methods use the same recorded brain signals. |
| 6 | **6 Benchmark** | The main result table, the speed vs accuracy plot, and the "worse decoder" plot. |
| 7 | **7 Real vs simulated** | Be upfront about it before being asked. |

## 3. Results

### 3.1 Decoder (BCI IV-2a, 9 people, trained on day 1, tested on day 2)

| | Mean |
|---|---|
| Left vs right accuracy (2-way, chance 0.5) | **0.75** (range 0.50-0.94; A02 at chance, A04 and A06 weak at about 0.6) |
| 3-class accuracy (left / right / rest) | 0.71 |
| Confidence error (ECE): raw, then day-1 temperature, then day-2 recalibration | 0.101, **0.054**, 0.074 |
| Conformal coverage (target 0.90) | 0.87 (shift between days breaks the guarantee a little) |
| Training time per person (CPU) | about 67 s |

### 3.2 Navigation benchmark (9 real users × 40 routes × 6 junctions = 2,160 junctions per method)

The fusion settings for each user are chosen on the **other 8 users only** (leave-one-user-out),
so no setting is ever tuned on the person it is tested on.

| Method | Correct junctions | Time per route | Full stops per route | Waiting at junctions | Collisions |
|---|---|---|---|---|---|
| Direct MI (no vision) | 0.26 | 109 s | 0 | 0 s | 3.2 |
| Vanacker 2007 (1 EEG window × vision) | 0.74 | 109 s | 0 | 0 s | 0 |
| Stop & decide (Perrin 2010 / Heskebeck 2024) | 0.82 | 164 s | 6.0 | 51 s | 0 |
| **Ours** | **0.84** | **139 s** | **1.8** | **11 s** | 0 |

How to read it:
* **Compared with stop & decide:** the same accuracy (+2 points, *not* statistically significant with 9 users, p = 0.31),
  **16% faster** (p = 0.004), **70% fewer full stops**, and a fifth of the waiting. Decisions are made on average **2.7 m before** the junction.
* **Compared with Vanacker:** **+10 points** accuracy (8 of 9 users better, p = 0.008), at the cost of being slower when unsure.
* Direct MI without vision fails: imagery timing alone cannot pick the right turn.

### 3.3 Findings worth saying out loud

1. **Poor performers can still drive, because the camera narrows the choice.** A02, A04 and A06 are weak
   at left vs right (0.50-0.60). Yet at junctions where vision shows *straight + one turn*,
   they get **85%** of decisions right, because there they only need "rest vs imagine", which they
   can still do. At left/right-only junctions they get 60%.
2. **A better decoder helps less than you think, and our fusion degrades gracefully** (figure 4).
   We made the best decoders worse on purpose. As window-level accuracy fell from 87% to 70%, our junction
   accuracy stayed at 93-97%, while Vanacker's fell from 85% to 58%. This *artificial* degradation
   (random noise) predicted that below about 65% accuracy, stopping and waiting would beat our method.
   The 105 real weak decoders in section 3.5 did **not** show that crossover: ours stayed ahead at every
   accuracy level. Real decoder errors are not uniform noise.
3. **Honest ablations.** Removing calibration, or the vision *confidence* weights, did not change accuracy here
   (0.84 either way). Without calibration the chair was even slightly quicker (133 s and 1.4 stops vs 139 s and 1.8),
   because overconfident outputs commit sooner. The tuned evidence scale absorbs a constant temperature, so in this
   benchmark calibration helps the *meaning* of the confidence (ECE), not the driving. Vision's main role is the
   *set of options*, not their weights. Removing speed pacing was faster (130 s) but caused
   **60% more full stops** (2.9 vs 1.8 per route). So the claimed benefit of pacing is a smoother ride, not speed.
   We report this rather than hide it.

### 3.4 Demo video outcomes (not cherry-picked)

The 3 demo scenes use real corridor clips, real vision output and raw EEG decoded live. They were run for
**all 9 users × 10 different sets of real trials (270 scenes)** with `scripts/demo_stats.py`.
**73% were correct**: A08 100%, A03 and A07 90%, A01 80%, A09 70%, A04 67%, A06 63%, A05 60%, A02 37%.
This is lower than the benchmark (84%) because in the real video scene 1 is a three-way junction
(the camera sees left, straight *and* right), the hardest case. Of the 73 wrong scenes, 17 were the
safe fallback (straight) after waiting the full 12 s at the junction.

* `neuronav_demo_A03.mp4` (main video): user A03, a typical good user, with seed 0 (the first trial set, not a chosen one). All 3 scenes are correct.
* `neuronav_demo_A04.mp4`: user A04, weak at left vs right (0.60). The chair hesitates, slows and waits at the junction.
  It gets straight and right correct, and takes the wrong turn in the left scene after waiting. Show this one if asked
  "what happens with a bad user?"


### 3.5 The same test on 105 people with zero calibration (PhysioNet EEGMMIDB)

Here the decoder **never sees the person before**. It is trained on the other ~84 people (5 folds),
aligned only with the person's own *unlabelled* first run, and tested on their two later runs. This is
the hardest, most realistic setting: true left-vs-right accuracy is **0.64 on average** (median 0.63),
with **69% of people below 0.70** and 39% below 0.60. So this is a population of mostly weak users.

| Method (105 people × 20 routes × 6 junctions) | Correct junctions | Time per route | Full stops | Waiting |
|---|---|---|---|---|
| Direct MI (no vision) | 0.24 | 106 s | 0 | 0 s |
| Vanacker 2007 | 0.57 | 105 s | 0 | 0 s |
| Stop & decide | 0.60 | 171 s | 6.0 | 62 s |
| **Ours** | **0.65** | **156 s** | **3.6** | **25 s** |

* Ours vs stop & decide: **+4.6 points**, better for 75% of people and worse for 19% (Wilcoxon p = 1.5e-9),
  and **15 s faster per route** (p = 5e-17).
* Ours vs Vanacker: **+7.5 points**, better for 76% of people (p = 1.1e-9).
* By decoder quality (figure 7): people below 0.60 get 0.54 (ours) vs 0.50 for both baselines, so nobody
  drives well with a decoder at chance. People at 0.60-0.70 get **0.68** vs 0.63 and 0.57. People at 0.70 or above get **0.75** vs 0.70 and 0.67.
* Honest notes: calibration barely matters here (ECE 0.121 raw, 0.118 zero-calibration; re-fitting the
  temperature on the person's first run gives 0.108 but *worse* navigation, 0.62). Vision confidence weights
  again made no difference (0.65). The chosen evidence scale (lambda = 0.4) is the largest value in the search grid,
  so the true optimum for weak decoders may lie beyond it.

## 4. What is real and what is simulated

| Part | Status |
|---|---|
| EEG | **Real** public recordings. Tested on a different day (2a) or on different people (PhysioNet) than training. |
| Decoder | **Real**: EEGNet trained here, running on every 2 s window. In the demo video it decodes the raw EEG live. |
| Corridor video | **Real** stock footage (Pexels). The "right turn" scene is the left-turn clip mirrored. |
| Vision | **Real** SegFormer-B0 output on every frame, with simple hand-written branch and obstacle rules. |
| Fusion and speed control | **Real** code. This is the contribution. |
| Chair motion and distance | **Simulated.** Video has no depth and cannot be driven. Distance comes from the scenario, and motion is shown by playing and zooming the clip at the chair's speed. |
| When the user starts imagining | **Simulated**: 0.75 s after the junction becomes visible, replaying a real recorded trial. |
| Benchmark routes | **Simulated** 2D routes with random vision confidence (0.3-0.97) and 10% false branches. |
| Headset | **None yet.** The code takes any stream of 2 s windows, so a headset can replace the replay. |

## 5. What was needed, and the permissions used

| Need | Used | Permission |
|---|---|---|
| EEG data | BCI IV-2a (~780 MB), PhysioNet EEGMMIDB (~850 MB) | approved download |
| Video | 3 Pexels hospital-corridor clips (~8 MB) | approved download |
| Vision model | SegFormer-B0 ADE20K (15 MB) | approved download |
| Software | a separate `.venv` (PyTorch CPU, MNE, OpenCV, transformers, Streamlit); global Python untouched | approved install |
| Compute | this laptop's CPU: about 10 min to train all 9 decoders, and a few minutes for the benchmark on 10 processes. The GPU was not needed. | none |
| Hardware | none for the MVP; no headset, no wheelchair | none |

To go further you would need: an EEG headset with motor-cortex channels (C3/Cz/C4 at minimum; for example OpenBCI
Cyton + Daisy, 16 channels), an RGB-D camera (for real distance to the junction), and a ROS 2
mobile base or a wheelchair with a controllable driver. Then an ethics approval for a small user study.

## 6. What is new (for the novelty question)

Closest work and the gap each leaves:
* **Vanacker et al. 2007**, **CVT-BCI (Li et al. 2023)**: fuse the environment with a *single* EEG decision. Timing errors cause wrong turns.
* **Perrin et al. 2010**, **Heskebeck & Tufvesson 2024**: Bayesian decisions, but the chair **stops** at the junction and then asks. Heskebeck uses P300 (needs a screen) in simulation only.
* **Xing & Nagarajan 2026**: conformal gating of motor imagery, with no navigation.

**Ours, all four together:** (1) **anticipatory** decisions *while moving* through a change-point model of
"when did the user start the command"; (2) **calibrated** motor-imagery probabilities; (3) **speed coupled to the
posterior** (slow instead of stop); (4) evaluation on **real EEG of all users, including poor performers**,
against re-implemented baselines, plus a decoder-quality vs navigation-success analysis.

## 7. Likely questions

* **"Is this just Vanacker 2007?"** No. Vanacker reads one EEG decision at the junction. We accumulate evidence over time with a model of command onset, decide before the junction, and pace the speed. Section 3.2 shows +10 points over our re-implementation of it.
* **"Why not a real wheelchair?"** The MVP proves the decision layer works with real brain data. Motion is the easy, solved part (ROS 2 navigation). The decision layer is where the research gap is.
* **"Your video has no depth."** Correct, it is disclosed on screen. With an RGB-D camera, distance becomes a measurement instead of a scenario value. Nothing else changes.
* **"Did you tune on the test data?"** No. Decoders are tested on a different day. Fusion settings are chosen leave-one-user-out. Demo outcomes are reported over all users and many trials.
* **"What about people who cannot do motor imagery?"** About a third can't, reliably. Section 3.3 (finding 1) shows vision lets them still drive at the most common junction type. Section 3.5 shows the gain holds across 105 people with zero calibration, and that people with a decoder at chance (below 0.60) still cannot drive well with any method.
