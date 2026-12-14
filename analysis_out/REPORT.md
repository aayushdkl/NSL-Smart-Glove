```

==============================================================================
1. DATASET HEALTH | files: 2450 | people: 12 | signs: 21
==============================================================================
Hard-QC failures: 12 | soft-flagged: 236 | unreadable/bad-shape: 0
Provenance: logged(v2)=2450
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
   Yogesh    202 S12          0.0      0.050      0.371
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
  Mashiha    200 S10          0.0      0.005      0.000
   Dipesh    213 S06          0.0      0.000      0.000
     Alin    199 S11          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
   Pratik    200 S03          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
logged(v2)   2450 0.005     0.098

Cells that differ from the typical 10 files: Alin/ja=9, Alin/slowcurl=0, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/slowcurl=0, Biraj/teeto=11, Dipesh/bakulla=13, Dipesh/ka=20, Dipesh/slowcurl=0, Mashiha/slowcurl=0, Nigah/jha=11, Nigah/slowcurl=0, Niroj/baliyo=11, Niroj/ka=14, Niroj/slowcurl=0, Pratik/slowcurl=0, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Pujan/slowcurl=0, Sudarshan/idle=11, Sudarshan/slowcurl=0, Swastika/slowcurl=0, Yogesh/baliyo=11 ...
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'slowcurl': 1}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.988  (min 0.969 for Pratik)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.957         0.912            0.956           0.879           0.038
        RBF-SVM     0.942         0.898            0.942           0.839           0.043
     RandForest     0.929         0.884            0.928           0.774           0.066
Majority(dummy)     0.049         0.008            0.049           0.045           0.001

Pooled random 5-fold (LogReg, leaks the person): acc=nan

Best model: LogReg
  mean per-person accuracy 0.956  (95% CI over people [0.934, 0.976])
  worst person: Alin = 0.879 | best: Mashiha = 1.000
  pooled-CV minus LOPO gap: nan percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
     Alin    199 0.879    0.856          0.0      0.000      0.000          32.540
   Pratik    200 0.910    0.903          0.0      0.000      0.000          52.159
    Biraj    202 0.911    0.902          0.0      0.302      0.000          57.418
 Swastika    200 0.950    0.951          0.0      0.000      0.000          69.982
Sudarshan    201 0.955    0.953          0.0      0.000      0.000          55.478
    Nigah    201 0.960    0.960          0.0      0.169      0.000          65.764
   Yogesh    202 0.975    0.931          0.0      0.371      0.050          68.682
    Niroj    205 0.976    0.976          0.0      0.000      0.000          64.124
   Dipesh    213 0.977    0.978          0.0      0.000      0.000          69.646
   aayush    221 0.986    0.986          0.0      0.000      0.000          54.470
    Pujan    206 0.995    0.995          0.0      0.340      0.005          60.351
  Mashiha    200 1.000    1.000          0.0      0.000      0.005          75.060

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.52 (p=0.08)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.10 (p=0.77)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.912
  person z-score (ORACLE, not deployable): 0.921
  idle-offset (deployable, 1 short enrolment): 0.896

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
    slowcurl      1           0.000        0.000    0.000            NaN
          ma    120           0.861        0.875    0.868          0.964
          ka    134           0.903        0.903    0.903          0.982
     bakulla    125           0.964        0.856    0.907          0.982
         aap    131           0.931        0.931    0.931          1.000
        idle    121           0.920        0.950    0.935          0.937
      sombar    119           0.881        1.000    0.937          0.991
javelinthrow    120           0.958        0.950    0.954          0.973
      baliyo    123           0.983        0.927    0.954          0.992
    khanchhu    130           0.969        0.946    0.957          0.982
        buwa    120           0.937        0.983    0.959          0.991
          ja    120           0.974        0.950    0.962          0.990
       pahad    120           0.975        0.967    0.971          0.991
         cha    121           0.975        0.975    0.975          1.000
     janchhu    120           0.960        1.000    0.980          1.000
       khusi    120           1.000        0.975    0.987          1.000
      hariyo    120           0.983        0.992    0.988          1.000
       teeto    122           1.000        0.984    0.992          0.982
        ball    123           0.984        1.000    0.992          1.000
         jha    121           1.000        0.992    0.996          1.000
      karuwa    119           1.000        1.000    1.000          1.000

Top cross-person confusions (and WHO causes them):
        true         pred  n  pct_of_true                          main_people
          ka           ma 10         0.07 Sudarshan(5), Swastika(3), Dipesh(1)
          ma           ka  9         0.08       Biraj(6), Alin(2), Swastika(1)
      baliyo          aap  8         0.07                            Pratik(8)
         aap       sombar  8         0.06                              Alin(8)
     bakulla       sombar  7         0.06                              Alin(7)
          ja         idle  4         0.03                              Alin(4)
        idle           ma  4         0.03     Biraj(1), Pratik(1), Swastika(1)
         cha         idle  3         0.02                  Pratik(2), Nigah(1)
javelinthrow         buwa  3         0.02                         Sudarshan(3)
       khusi           ma  3         0.02                          Swastika(3)
          ma     khanchhu  3         0.02                             Biraj(3)
    khanchhu          cha  2         0.02                 Yogesh(1), aayush(1)
    khanchhu         ball  2         0.02               Niroj(1), Sudarshan(1)
     bakulla      janchhu  2         0.02                              Alin(2)
     bakulla javelinthrow  2         0.02                            Dipesh(2)

Person x sign cells with recall < 0.7: 8
          Alin / bakulla        recall 0.00
        Yogesh / slowcurl       recall 0.00
         Biraj / ma             recall 0.10
          Alin / aap            recall 0.20
        Pratik / baliyo         recall 0.20
     Sudarshan / ka             recall 0.50
          Alin / ja             recall 0.56
      Swastika / ka             recall 0.60

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
person  finger_agreement  wrist_agreement
Yogesh             0.593            0.958
 Nigah             0.674            0.936
 Biraj             0.742            0.962
  Alin             0.759            0.959
 Pujan             0.760            0.964
Pratik             0.797            0.944
 Niroj             0.816            0.963
aayush             0.836            0.955

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.422            0.979
   pahad             0.453            0.956
  hariyo             0.483            0.967
    ball             0.631            0.938
   khusi             0.689            0.969
   teeto             0.706            0.934
    idle             0.713            0.978
khanchhu             0.742            0.944

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance      z
 Mashiha     4.871  1.891
Swastika     3.994  1.014
   Nigah     3.942  0.961
    Alin     3.778  0.797
   Biraj     3.178  0.197
  Pratik     2.880 -0.102

Person-ID accuracy from features: 0.80 (chance 0.08). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.744  2p:0.819  3p:0.901  4p:0.915  5p:0.923  6p:0.926  8p:0.935  10p:0.939  11p:0.946
  gain over the last two steps (8 -> 11 people): +1.06 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 11p:0.948  40p:0.976  60p:0.981  100p:0.986

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.917  2rep:0.933  3rep:0.931  4rep:0.933  5rep:0.938  6rep:0.938  8rep:0.940  10rep:0.944
  -> within 0.5 pp of the best value from 8 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 95.6% mean per-person accuracy (95% CI 93.4% to 97.6%), worst person 87.9%, chance 4.8%.
   -> some people are clearly harder (Alin, Pratik, Biraj). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
3. WEAK SIGNS (LOPO F1 < 0.90): slowcurl, ma. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 2.1 pp, person std 3.8 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +1.06 pp. Still rising: keep adding people.
5. REPETITIONS: ~8 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.912 | oracle 0.921 | deployable idle-offset 0.896. Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
