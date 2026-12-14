```

==============================================================================
1. DATASET HEALTH | files: 2639 | people: 13 | signs: 20
==============================================================================
Hard-QC failures: 12 | soft-flagged: 242 | unreadable/bad-shape: 0
Provenance: logged(v2)=2639
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
   Yogesh    201 S12          0.0      0.050      0.373
    Pujan    206 S07          0.0      0.005      0.340
    Biraj    202 S09          0.0      0.000      0.302
    Nigah    201 S05          0.0      0.000      0.169
     Alin    199 S11          0.0      0.000      0.000
  Mashiha    200 S10          0.0      0.005      0.000
   Dipesh    213 S06          0.0      0.000      0.000
  Nishant    190 S13          0.0      0.000      0.000
    Niroj    205 S04          0.0      0.000      0.000
   Pratik    200 S03          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
logged(v2)   2639 0.005     0.091

Cells that differ from the typical 10 files: Alin/ja=9, Biraj/bakulla=12, Biraj/karuwa=9, Biraj/teeto=11, Dipesh/bakulla=13, Dipesh/ka=20, Nigah/jha=11, Niroj/baliyo=11, Niroj/ka=14, Nishant/buwa=0, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Sudarshan/idle=11, Yogesh/baliyo=11, Yogesh/sombar=9, Yogesh/teeto=11, aayush/aap=20, aayush/ja=11, aayush/khanchhu=20
[NOTE] signs not recorded by every person (kept; LOPO handles it): {'buwa': 12}

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.988  (min 0.969 for Pratik)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.961         0.961            0.960           0.884           0.036
        RBF-SVM     0.946         0.947            0.946           0.834           0.042
     RandForest     0.929         0.929            0.928           0.784           0.060
Majority(dummy)     0.049         0.008            0.049           0.045           0.002

Pooled random 5-fold (LogReg, leaks the person): acc=0.989

Best model: LogReg
  mean per-person accuracy 0.960  (95% CI over people [0.941, 0.978])
  worst person: Alin = 0.884 | best: Mashiha = 1.000
  pooled-CV minus LOPO gap: 2.9 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
     Alin    199 0.884    0.864          0.0      0.000      0.000          32.540
    Biraj    202 0.911    0.900          0.0      0.302      0.000          57.418
   Pratik    200 0.915    0.908          0.0      0.000      0.000          52.159
Sudarshan    201 0.955    0.953          0.0      0.000      0.000          55.478
 Swastika    200 0.960    0.961          0.0      0.000      0.000          69.982
    Nigah    201 0.960    0.960          0.0      0.169      0.000          65.764
   Yogesh    201 0.965    0.965          0.0      0.373      0.050          68.828
   Dipesh    213 0.972    0.975          0.0      0.000      0.000          69.646
    Niroj    205 0.980    0.981          0.0      0.000      0.000          64.124
  Nishant    190 0.989    0.989          0.0      0.000      0.000          50.896
    Pujan    206 0.995    0.995          0.0      0.340      0.005          60.351
   aayush    221 0.995    0.996          0.0      0.000      0.000          54.470

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = 0.35 (p=0.25)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = -0.05 (p=0.88)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.961
  person z-score (ORACLE, not deployable): 0.972
  idle-offset (deployable, 1 short enrolment): 0.944

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
          ma    130           0.882        0.862    0.872          0.969
          ka    144           0.885        0.910    0.897          0.985
     bakulla    135           0.967        0.874    0.918          0.985
        idle    131           0.926        0.954    0.940          0.947
         aap    141           0.937        0.950    0.944          1.000
      sombar    129           0.908        1.000    0.952          0.992
javelinthrow    130           0.961        0.954    0.958          0.977
       pahad    130           0.961        0.954    0.958          0.992
        buwa    120           0.937        0.983    0.959          0.992
      baliyo    133           0.992        0.932    0.961          0.993
    khanchhu    140           0.978        0.950    0.964          0.977
          ja    130           0.984        0.962    0.973          0.984
         cha    131           0.977        0.977    0.977          1.000
     janchhu    130           0.963        1.000    0.981          1.000
      hariyo    130           0.985        0.992    0.989          1.000
       teeto    132           0.992        0.985    0.989          0.985
       khusi    130           1.000        0.985    0.992          1.000
        ball    133           0.993        1.000    0.996          0.992
      karuwa    129           1.000        1.000    1.000          1.000
         jha    131           1.000        1.000    1.000          1.000

Top cross-person confusions (and WHO causes them):
        true         pred  n  pct_of_true                          main_people
          ma           ka 12         0.09        Biraj(6), Alin(3), Nishant(2)
          ka           ma 10         0.07 Sudarshan(5), Dipesh(2), Swastika(2)
      baliyo          aap  8         0.06                            Pratik(8)
     bakulla       sombar  7         0.05                              Alin(7)
         aap       sombar  6         0.04                              Alin(6)
     bakulla        pahad  4         0.03                    Alin(3), Biraj(1)
          ja         idle  4         0.03                              Alin(4)
       pahad      janchhu  4         0.03                  Yogesh(3), Biraj(1)
          ma     khanchhu  3         0.02                             Biraj(3)
        idle           ma  3         0.02               Swastika(2), Pratik(1)
         cha         idle  3         0.02                  Pratik(2), Nigah(1)
javelinthrow         buwa  3         0.02                         Sudarshan(3)
     bakulla javelinthrow  2         0.01                            Dipesh(2)
       khusi           ma  2         0.02                          Swastika(2)
     bakulla           ka  2         0.01                             Biraj(2)

Person x sign cells with recall < 0.7: 6
          Alin / bakulla        recall 0.00
         Biraj / ma             recall 0.10
        Pratik / baliyo         recall 0.20
          Alin / aap            recall 0.40
     Sudarshan / ka             recall 0.50
          Alin / ja             recall 0.56

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
 person  finger_agreement  wrist_agreement
 Yogesh             0.594            0.959
  Nigah             0.676            0.937
  Biraj             0.741            0.962
Nishant             0.748            0.967
  Pujan             0.757            0.964
   Alin             0.759            0.960
 Pratik             0.800            0.946
  Niroj             0.820            0.964

Signs that people perform most differently from each other (finger waveform):
    sign  finger_agreement  wrist_agreement
 janchhu             0.363            0.979
  hariyo             0.447            0.969
   pahad             0.477            0.958
    ball             0.622            0.935
    idle             0.699            0.973
   khusi             0.707            0.971
   teeto             0.722            0.936
khanchhu             0.753            0.948

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance     z
 Mashiha     4.815 1.905
Swastika     3.909 0.962
   Nigah     3.888 0.940
    Alin     3.848 0.898
 Nishant     3.338 0.367
   Biraj     3.119 0.138

Person-ID accuracy from features: 0.80 (chance 0.08). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.703  2p:0.867  3p:0.879  4p:0.891  5p:0.933  6p:0.936  8p:0.944  10p:0.950  12p:0.956
  gain over the last two steps (8 -> 12 people): +1.24 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 12p:0.957  40p:0.981  60p:0.986  100p:0.990

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.938  2rep:0.936  3rep:0.944  4rep:0.948  5rep:0.947  6rep:0.952  8rep:0.950  10rep:0.955
  -> within 0.5 pp of the best value from 6 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 96.0% mean per-person accuracy (95% CI 94.1% to 97.8%), worst person 88.4%, chance 5.0%.
   -> some people are clearly harder (Alin, Biraj, Pratik). Look at person_qc_overview.png and person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.
2. DATA QUALITY: 3 people have >30% of files with more than 3 glitch frames (Biraj, Pujan, Yogesh). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
3. WEAK SIGNS (LOPO F1 < 0.90): ma, ka. See top_confusions.csv for the partner sign and who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand is not seen by the glove) rather than a data-quantity problem.
4. PEOPLE: the estimate is still uncertain (CI half-width 1.8 pp, person std 3.6 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +1.24 pp. Still rising: keep adding people.
5. REPETITIONS: ~6 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.961 | oracle 0.972 | deployable idle-offset 0.944. Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
