```

==============================================================================
1. DATASET HEALTH | files: 1647 | people: 8 | signs: 20
==============================================================================
Hard-QC failures: 1 | soft-flagged: 108 | unreadable/bad-shape: 0
Provenance: logged(v2)=1647
  [WARN] 200 files come from sessions where a calibration step was FORCED past its checks.

Per-person QC (sorted by jump_rate):
   person  files ids  legacy_frac  hard_rate  jump_rate
    Pujan    206 S07          0.0      0.005      0.340
    Nigah    201 S05          0.0      0.000      0.169
    Niroj    205 S04          0.0      0.000      0.000
   Dipesh    213 S06          0.0      0.000      0.000
   Pratik    200 S03          0.0      0.000      0.000
Sudarshan    201 S02          0.0      0.000      0.000
 Swastika    200 S08          0.0      0.000      0.000
   aayush    221 S01          0.0      0.000      0.000

QC by provenance (legacy files vs collector-v2 files):
provenance  files  hard  jump_gt3
logged(v2)   1647 0.001     0.063

Cells that differ from the typical 10 files: Dipesh/bakulla=13, Dipesh/ka=20, Nigah/jha=11, Niroj/baliyo=11, Niroj/ka=14, Pujan/aap=11, Pujan/baliyo=11, Pujan/ball=13, Pujan/cha=11, Sudarshan/idle=11, aayush/aap=20, aayush/ja=11, aayush/khanchhu=20

==============================================================================
2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)
==============================================================================
Mean within-person macro-F1 (LogReg, 5-fold): 0.989  (min 0.969 for Pratik)

==============================================================================
3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)
==============================================================================
          model  LOPO_acc  LOPO_macroF1  per_person_mean  per_person_min  per_person_std
         LogReg     0.965         0.966            0.965           0.910           0.029
        RBF-SVM     0.937         0.939            0.937           0.866           0.046
     RandForest     0.945         0.946            0.944           0.900           0.032
Majority(dummy)     0.049         0.008            0.049           0.045           0.002

Pooled random 5-fold (LogReg, leaks the person): acc=0.991

Best model: LogReg
  mean per-person accuracy 0.965  (95% CI over people [0.945, 0.982])
  worst person: Pratik = 0.910 | best: aayush = 0.995
  pooled-CV minus LOPO gap: 2.6 percentage points (person dependence)

People ranked from hardest to easiest:
   person  files   acc  macroF1  legacy_frac  jump_rate  hard_rate  mean_peak_bend
   Pratik    200 0.910    0.903          0.0      0.000      0.000          52.159
    Pujan    206 0.947    0.944          0.0      0.340      0.005          60.351
 Swastika    200 0.955    0.957          0.0      0.000      0.000          69.982
    Nigah    201 0.955    0.954          0.0      0.169      0.000          65.764
    Niroj    205 0.980    0.981          0.0      0.000      0.000          64.124
   Dipesh    213 0.981    0.983          0.0      0.000      0.000          69.646
Sudarshan    201 0.995    0.995          0.0      0.000      0.000          55.478
   aayush    221 0.995    0.995          0.0      0.000      0.000          54.470

Does calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = -0.02 (p=0.96)
Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = -0.41 (p=0.32)

Normalisation variants (LogReg LOPO macro-F1):
  raw features                           : 0.966
  person z-score (ORACLE, not deployable): 0.978
  idle-offset (deployable, 1 short enrolment): 0.965

==============================================================================
4. PER-SIGN HEALTH AND CONFUSIONS
==============================================================================
        sign  files  lopo_precision  lopo_recall  lopo_f1  within_recall
      baliyo     82           0.986        0.829    0.901          0.989
          ma     80           0.914        0.925    0.919          0.950
         aap     91           0.873        0.978    0.922          1.000
        idle     81           0.908        0.975    0.940          0.926
          ka     94           0.956        0.926    0.941          0.988
        buwa     80           0.928        0.962    0.945          0.988
       pahad     80           0.962        0.938    0.949          1.000
javelinthrow     80           0.940        0.975    0.957          0.975
     bakulla     83           0.987        0.940    0.963          0.988
          ja     81           0.964        0.988    0.976          1.000
         cha     81           1.000        0.963    0.981          1.000
      hariyo     80           0.987        0.975    0.981          1.000
       khusi     80           1.000        0.975    0.987          1.000
       teeto     80           0.988        0.988    0.988          0.988
      sombar     80           0.976        1.000    0.988          1.000
        ball     83           0.976        1.000    0.988          1.000
         jha     81           1.000        0.988    0.994          1.000
    khanchhu     90           1.000        0.989    0.994          0.988
      karuwa     80           1.000        1.000    1.000          1.000
     janchhu     80           1.000        1.000    1.000          1.000

Top cross-person confusions (and WHO causes them):
   true         pred  n  pct_of_true            main_people
 baliyo          aap  9         0.11    Pratik(8), Pujan(1)
     ka           ma  4         0.04 Swastika(3), Dipesh(1)
    cha         idle  3         0.04    Pratik(2), Nigah(1)
 baliyo           ja  3         0.04               Pujan(3)
     ma         idle  3         0.04    Pratik(2), Nigah(1)
  pahad          aap  3         0.04               Nigah(3)
     ka         buwa  3         0.03              Pratik(3)
bakulla javelinthrow  2         0.02              Dipesh(2)
   buwa javelinthrow  2         0.02    Dipesh(1), Niroj(1)
  khusi           ma  2         0.02            Swastika(2)
     ma           ka  2         0.02  Pujan(1), Swastika(1)
bakulla        pahad  1         0.01               Pujan(1)
 baliyo         buwa  1         0.01               Pujan(1)
bakulla       baliyo  1         0.01               Niroj(1)
    aap javelinthrow  1         0.01               Nigah(1)

Person x sign cells with recall < 0.7: 3
        Pratik / baliyo         recall 0.20
         Pujan / baliyo         recall 0.45
         Nigah / pahad          recall 0.60

==============================================================================
5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)
==============================================================================
Lowest-agreement people (mean over signs):
   person  finger_agreement  wrist_agreement
    Nigah             0.661            0.941
    Pujan             0.741            0.962
   Pratik             0.795            0.939
    Niroj             0.820            0.959
Sudarshan             0.844            0.969
   aayush             0.845            0.956
 Swastika             0.863            0.956
   Dipesh             0.906            0.958

Signs that people perform most differently from each other (finger waveform):
   sign  finger_agreement  wrist_agreement
  pahad             0.507            0.961
janchhu             0.520            0.979
  khusi             0.617            0.963
 hariyo             0.629            0.957
   ball             0.675            0.920
  teeto             0.717            0.931
   idle             0.726            0.980
 sombar             0.764            0.973

Feature-space outlier people (distance of the person's average sign profile from the group median):
  person  distance      z
Swastika     3.812  1.406
   Nigah     3.626  1.203
   Pujan     2.927  0.439
  Pratik     2.724  0.217
  Dipesh     2.640  0.125
  aayush     1.955 -0.624

Person-ID accuracy from features: 0.81 (chance 0.12). High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.

==============================================================================
6. DO MORE PEOPLE / MORE REPETITIONS HELP?
==============================================================================
People in training -> macro-F1 on an unseen person:
  1p:0.778  2p:0.896  3p:0.935  4p:0.942  5p:0.951  6p:0.956  7p:0.964
  gain over the last two steps (5 -> 7 people): +1.30 percentage points
  ROUGH projection (optimistic, assumes new people look like the old ones): 7p:0.963  40p:0.990  60p:0.993  100p:0.995

Repetitions per sign per training person -> macro-F1 on an unseen person:
  1rep:0.928  2rep:0.951  3rep:0.953  4rep:0.959  5rep:0.959  6rep:0.959  8rep:0.961  10rep:0.962
  -> within 0.5 pp of the best value from 4 repetition(s) per sign per person onward

==============================================================================
VERDICT AND WHAT TO DO NEXT
==============================================================================
1. Cross-person performance: 96.5% mean per-person accuracy (95% CI 94.5% to 98.2%), worst person 91.0%, chance 5.0%.
2. DATA QUALITY: 1 people have >30% of files with more than 3 glitch frames (Pujan). A 30% finger jump in 20 ms is not physical. Find out whether those were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without them (--drop-flagged) before deciding.
3. All signs are above 0.90 F1 across people.
4. PEOPLE: the estimate is still uncertain (CI half-width 1.8 pp, person std 2.9 pp). More people are worth it, mainly to measure and shrink the worst-case tail.
   Curve: last two steps gave +1.30 pp. Still rising: keep adding people.
5. REPETITIONS: ~4 per sign per person already gives nearly all the benefit for cross-person transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time for more people or more signs.
6. NORMALISATION: raw 0.966 | oracle 0.978 | deployable idle-offset 0.965. Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.
7. PROTOCOL for the next 20 people:
   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.
   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.
   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.
   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s
      pre-segmented closed-set test says nothing about false triggers at run time.
   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.
   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.
```
