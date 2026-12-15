```

==============================================================================
1. DATASET HEALTH | files: 3049 | people: 15 | signs: 20
==============================================================================
Hard-QC failures: 12 | soft-flagged: 245 | unreadable/bad-shape: 0
Provenance: logged(v2)=3049
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
   Yogesh    201 S12          0.0      0.050      0.373
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
  Krishna    200 S15          0.0      0.000      0.000
   Dipesh    213 S06          0.0      0.000      0.000
     Alin    199 S11          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
  Mashiha    200 S10          0.0      0.005      0.000
   Pratik    200 S03          0.0      0.000      0.000
  Nishant    200 S13          0.0      0.000      0.000
    Riman    200 S14          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
logged(v2)   3049 0.004     0.079

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Dipesh/bakulla=13, Dipesh/ka=20, Nigah/jha=11, Niroj/baliyo=11, Niroj/ka=14, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Sudarshan/idle=11, Yogesh/baliyo=11, Yogesh/sombar=9, Yogesh/teeto=11, aayush/aap=20, aayush/ja=11, aayush/khanchhu=20

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.989  (min 0.969 for Pratik)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.943         0.944            0.943           0.800           0.060
        RBF-SVM     0.928         0.929            0.927           0.720           0.078
     RandForest     0.908         0.909            0.908           0.715           0.089
Majority(dummy)     0.049         0.008            0.049           0.045           0.001

Pooled random 5-fold (LogReg, leaks the person): acc=0.986

Best model: LogReg
  mean per-person accuracy 0.943  (95% CI over people [0.911, 0.969])
  worst person: Riman = 0.800 | best: Mashiha = 0.995
  pooled-CV minus LOPO gap: 4.4 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
    Riman    200 0.800    0.766          0.0      0.000       0.00          26.472
  Krishna    200 0.825    0.792          0.0      0.000       0.00          19.510
    Biraj    202 0.896    0.890          0.0      0.302       0.00          57.418
     Alin    199 0.920    0.911          0.0      0.000       0.00          32.540
    Nigah    201 0.940    0.936          0.0      0.169       0.00          65.764
   Pratik    200 0.945    0.940          0.0      0.000       0.00          52.159
 Swastika    200 0.950    0.951          0.0      0.000       0.00          69.982
Sudarshan    201 0.970    0.970          0.0      0.000       0.00          55.478
  Nishant    200 0.975    0.973          0.0      0.000       0.00          52.934
   Dipesh    213 0.981    0.983          0.0      0.000       0.00          69.646
   aayush    221 0.982    0.983          0.0      0.000       0.00          54.470
   Yogesh    201 0.985    0.985          0.0      0.373       0.05          68.828

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.64 (p=0.01)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = 0.14 (p=0.61)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.944
  person z-score (ORACLE, not deployable): 0.956
  idle-offset (deployable, 1 short enrolment): 0.918

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    150           0.828        0.800    0.814          0.973
          ka    164           0.877        0.872    0.875          0.987
      sombar    149           0.796        0.993    0.884          0.993
    khanchhu    160           0.852        0.938    0.893          0.980
         aap    161           0.932        0.857    0.893          1.000
      baliyo    153           0.985        0.843    0.908          0.994
        buwa    150           0.938        0.900    0.918          0.993
     bakulla    155           0.959        0.897    0.927          0.987
       pahad    150           0.946        0.927    0.936          0.987
        idle    151           0.930        0.967    0.948          0.954
javelinthrow    150           0.967        0.973    0.970          0.973
       khusi    150           0.980        0.973    0.977          0.993
          ja    150           0.993        0.967    0.980          0.993
        ball    153           0.987        0.987    0.987          0.987
     janchhu    150           0.980        1.000    0.990          1.000
         cha    151           0.981        1.000    0.990          1.000
      hariyo    150           0.993        0.993    0.993          1.000
         jha    151           1.000        0.993    0.997          1.000
      karuwa    149           1.000        1.000    1.000          1.000
       teeto    152           1.000        1.000    1.000          0.987

Top cross-person confusions (and WHO causes them):
   true     pred  n  pct_of_true                            main_people
    aap   sombar 17         0.11                  Riman(10), Krishna(7)
     ka       ma 17         0.10 Krishna(10), Sudarshan(3), Swastika(2)
     ma       ka 15         0.10         Biraj(6), Nishant(5), Nigah(2)
     ma khanchhu 10         0.07                     Riman(8), Biraj(2)
 baliyo   sombar  9         0.06                Krishna(8), Swastika(1)
   buwa khanchhu  9         0.06                               Riman(9)
 baliyo      aap  7         0.05                              Pratik(7)
bakulla   sombar  6         0.04                                Alin(6)
   buwa   sombar  5         0.03                             Krishna(5)
 baliyo     buwa  4         0.03                               Riman(4)
  pahad     buwa  4         0.03                               Nigah(4)
  pahad     idle  4         0.03                               Biraj(4)
     ja     idle  4         0.03                                Alin(4)
     ka khanchhu  4         0.02                                Alin(4)
    aap    pahad  3         0.02                             Krishna(3)

Person x sign cells with recall < 0.7: 16
       Krishna / aap            recall 0.00
       Krishna / ka             recall 0.00
         Riman / aap            recall 0.00
         Riman / ma             recall 0.00
         Riman / buwa           recall 0.10
         Biraj / ma             recall 0.20
       Krishna / baliyo         recall 0.20
          Alin / bakulla        recall 0.30
        Pratik / baliyo         recall 0.30
         Riman / baliyo         recall 0.30
         Nigah / pahad          recall 0.40
         Biraj / pahad          recall 0.50
       Krishna / buwa           recall 0.50
       Nishant / ma             recall 0.50
          Alin / ja             recall 0.56

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
 person  finger_agreement  wrist_agreement
Krishna             0.379            0.959
  Riman             0.432            0.959
 Yogesh             0.613            0.959
  Nigah             0.674            0.941
  Biraj             0.740            0.964
Nishant             0.748            0.969
   Alin             0.753            0.957
  Pujan             0.762            0.965

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.300            0.981
  hariyo             0.320            0.970
   pahad             0.449            0.960
    ball             0.533            0.928
   khusi             0.624            0.972
   teeto             0.640            0.940
khanchhu             0.666            0.949
    idle             0.690            0.973

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance     z
 Krishna     6.057 2.244
 Mashiha     5.202 1.551
Swastika     4.276 0.800
   Nigah     4.179 0.721
    Alin     3.773 0.392
   Riman     3.591 0.244

Person-ID accuracy from features: 0.79 (chance 0.07). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.660  2p:0.801  3p:0.828  4p:0.856  5p:0.862  6p:0.907  8p:0.910  10p:0.915  12p:0.927  14p:0.934
  gain over the last two steps (10 -> 14 people): +1.89 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 14p:0.933  40p:0.964  60p:0.972  100p:0.979

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.903  2rep:0.913  3rep:0.920  4rep:0.921  5rep:0.925  6rep:0.928  8rep:0.932  10rep:0.934
  -> within 0.5 pp of the best value from 8 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 94.3% mean per-person accuracy (95% CI 91.1% to 96.9%), worst person 80.0%, chance 5.0%.
   -> some people are clearly harder (Riman, Krishna, Biraj). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
3. WEAK SIGNS (LOPO F1 < 0.90): ma, ka, sombar, khanchhu, aap. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 2.9 pp, person std 6.0 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +1.89 pp. Still rising: keep adding people.
5. REPETITIONS: ~8 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.944 | oracle 0.956 | deployable idle-offset 0.918. Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
