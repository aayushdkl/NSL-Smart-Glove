```

==============================================================================
1. DATASET HEALTH | files: 2049 | people: 10 | signs: 20
==============================================================================
Hard-QC failures: 2 | soft-flagged: 171 | unreadable/bad-shape: 0
Provenance: logged(v2)=2049
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
   Dipesh    213 S06          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
  Mashiha    200 S10          0.0      0.005      0.000
   Pratik    200 S03          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
logged(v2)   2049 0.001     0.081

Cells that differ from the typical 10 files: Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Dipesh/bakulla=13, Dipesh/ka=20, Nigah/jha=11, Niroj/baliyo=11, Niroj/ka=14, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Sudarshan/idle=11, aayush/aap=20, aayush/ja=11, aayush/khanchhu=20

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.989  (min 0.969 for Pratik)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.958         0.958            0.958           0.847           0.047
        RBF-SVM     0.950         0.951            0.950           0.881           0.045
     RandForest     0.952         0.953            0.952           0.891           0.032
Majority(dummy)     0.049         0.008            0.049           0.045           0.002

Pooled random 5-fold (LogReg, leaks the person): acc=0.989

Best model: LogReg
  mean per-person accuracy 0.958  (95% CI over people [0.926, 0.981])
  worst person: Biraj = 0.847 | best: Mashiha = 1.000
  pooled-CV minus LOPO gap: 3.1 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
    Biraj    202 0.847    0.832          0.0      0.302      0.000          57.418
   Pratik    200 0.915    0.908          0.0      0.000      0.000          52.159
    Nigah    201 0.935    0.932          0.0      0.169      0.000          65.764
 Swastika    200 0.965    0.965          0.0      0.000      0.000          69.982
    Niroj    205 0.971    0.971          0.0      0.000      0.000          64.124
Sudarshan    201 0.980    0.980          0.0      0.000      0.000          55.478
   Dipesh    213 0.981    0.983          0.0      0.000      0.000          69.646
    Pujan    206 0.990    0.990          0.0      0.340      0.005          60.351
   aayush    221 0.991    0.991          0.0      0.000      0.000          54.470
  Mashiha    200 1.000    1.000          0.0      0.000      0.005          75.060

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.27 (p=0.45)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = -0.26 (p=0.47)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.958
  person z-score (ORACLE, not deployable): 0.971
  idle-offset (deployable, 1 short enrolment): 0.946

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    100           0.887        0.860    0.873          0.960
          ka    114           0.906        0.930    0.918          0.990
        idle    101           0.921        0.921    0.921          0.931
       pahad    100           0.967        0.880    0.921          0.990
      baliyo    102           0.968        0.882    0.923          0.991
    khanchhu    110           0.962        0.909    0.935          0.980
         aap    111           0.894        0.991    0.940          1.000
        buwa    100           0.925        0.980    0.951          0.990
         cha    101           0.933        0.970    0.951          1.000
javelinthrow    100           0.950        0.960    0.955          0.970
     bakulla    105           0.980        0.943    0.961          0.990
     janchhu    100           0.952        1.000    0.976          1.000
      hariyo    100           0.990        0.980    0.985          1.000
        ball    103           0.972        1.000    0.986          1.000
          ja    101           0.990        0.990    0.990          1.000
       khusi    100           1.000        0.990    0.995          1.000
      sombar    100           0.990        1.000    0.995          1.000
         jha    101           1.000        0.990    0.995          1.000
       teeto    101           1.000        0.990    0.995          0.990
      karuwa     99           1.000        1.000    1.000          1.000

Top cross-person confusions (and WHO causes them):
    true         pred  n  pct_of_true                          main_people
  baliyo          aap  8         0.08                            Pratik(8)
      ma           ka  7         0.07                             Biraj(7)
khanchhu          cha  5         0.05                  Biraj(4), aayush(1)
   pahad      janchhu  5         0.05                             Biraj(5)
    idle           ma  4         0.04                Biraj(3), Swastika(1)
   pahad          aap  4         0.04                             Nigah(4)
      ka           ma  4         0.04 Swastika(2), Dipesh(1), Sudarshan(1)
      ma         idle  3         0.03                  Pratik(2), Nigah(1)
      ma     khanchhu  3         0.03                             Biraj(3)
      ka         buwa  3         0.03                            Pratik(3)
     cha         idle  3         0.03                  Pratik(2), Nigah(1)
 bakulla       baliyo  3         0.03                             Niroj(3)
 bakulla javelinthrow  2         0.02                            Dipesh(2)
khanchhu           ka  2         0.02                             Biraj(2)
  baliyo           ma  2         0.02                             Biraj(2)

Person x sign cells with recall < 0.7: 6
         Biraj / ma             recall 0.00
        Pratik / baliyo         recall 0.20
         Biraj / khanchhu       recall 0.30
         Nigah / pahad          recall 0.40
         Biraj / idle           recall 0.50
         Biraj / pahad          recall 0.50

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
   person  finger_agreement  wrist_agreement
    Nigah             0.674            0.935
    Biraj             0.745            0.964
    Pujan             0.755            0.964
   Pratik             0.799            0.946
    Niroj             0.818            0.961
   aayush             0.837            0.953
Sudarshan             0.845            0.970
 Swastika             0.871            0.963

Signs that people perform most differently from each other (finger waveform):
   sign  finger_agreement  wrist_agreement
janchhu             0.453            0.979
  pahad             0.489            0.963
 hariyo             0.612            0.961
  khusi             0.651            0.967
   ball             0.695            0.934
   idle             0.708            0.979
  teeto             0.759            0.927
 sombar             0.770            0.977

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance      z
 Mashiha     4.857  1.904
   Nigah     3.810  0.914
Swastika     3.650  0.763
   Biraj     3.170  0.309
   Pujan     2.882  0.037
  Pratik     2.834 -0.009

Person-ID accuracy from features: 0.83 (chance 0.10). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.746  2p:0.892  3p:0.909  4p:0.937  5p:0.939  6p:0.947  8p:0.955  9p:0.958
  gain over the last two steps (6 -> 9 people): +1.08 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 9p:0.959  40p:0.984  60p:0.988  100p:0.991

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.936  2rep:0.945  3rep:0.950  4rep:0.955  5rep:0.957  6rep:0.955  8rep:0.958  10rep:0.960
  -> within 0.5 pp of the best value from 4 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 95.8% mean per-person accuracy (95% CI 92.6% to 98.1%), worst person 84.7%, chance 5.0%.
   -> some people are clearly harder (Biraj, Pratik, Nigah). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 2 people have >30% of files with more than 3 glitch frames (Biraj, Pujan). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
3. WEAK SIGNS (LOPO F1 < 0.90): ma. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 2.8 pp, person std 4.7 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +1.08 pp. Still rising: keep adding people.
5. REPETITIONS: ~4 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.958 | oracle 0.971 | deployable idle-offset 0.946. Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
