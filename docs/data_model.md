# Data dictionary — patient categories

Each row in `observations` belongs to one of these categories. Metrics
inside the JSON payload are validated by the Pydantic models in
`backend/app/schemas/observations.py`.

| Category           | Source                | Key metrics                                                                                                |
| ------------------ | --------------------- | ---------------------------------------------------------------------------------------------------------- |
| `glycemic`         | CGM / fingerstick     | avg_glucose_mgdl, time_in_range_pct, glucose_cv_pct, fasting_glucose_mgdl, postprandial_peak_mgdl, hba1c_pct |
| `nutrition`        | food diary / app      | calories_kcal, carbs_g, protein_g, fat_g, fiber_g, alcohol_units, first_meal_time, last_meal_time, eating_window_hours |
| `activity`         | wearable              | steps_per_day, exercise_minutes_per_week, moderate_minutes_per_week, vigorous_minutes_per_week, sedentary_minutes_per_day, resting_heart_rate_bpm |
| `sleep`            | wearable              | total_sleep_hours, deep_sleep_hours, rem_sleep_hours, awakenings_per_night, bedtime, sleep_onset_minutes, sleep_efficiency_pct |
| `stress_mh`        | wearable / self       | perceived_stress_0_10, mood_0_10, hrv_ms, mindfulness_minutes, phq9, gad7                                  |
| `vitals`           | wearable / BP cuff    | heart_rate_bpm, systolic_mmhg, diastolic_mmhg, spo2_pct, body_temperature_c                                |
| `body_composition` | scale / tape          | weight_kg, bmi, body_fat_pct, waist_cm, visceral_fat_index, muscle_mass_kg                                 |
| `adherence`        | self-report           | medication_name, taken, dose, intended_dose_time, actual_dose_time, side_effects, refill_due_date          |
| `gut`              | self-report           | bowel_frequency_per_day, bristol_scale, bloating_0_10, nausea_0_10, abdominal_pain_0_10, other_symptoms    |
| `environmental`    | self-report           | shift_work, travel_timezones_crossed, screen_time_hours, sunlight_minutes, smoking_status, living_situation |
| `lipids`           | fasting lipid panel   | total_cholesterol_mgdl, ldl_mgdl, hdl_mgdl, triglycerides_mgdl, non_hdl_mgdl, apob_mgdl, lpa_nmol_l |
| `liver`            | hepatic panel         | alt_u_l, ast_u_l, ggt_u_l, alp_u_l, bilirubin_mgdl, albumin_g_dl, fib4_index, nfs_score, fatty_liver_index |
| `renal`            | kidney panel          | egfr_ml_min_173, creatinine_mgdl, urine_acr_mg_g, bun_mgdl, potassium_meq_l |
| `genomic`          | genotyping / WGS      | obesity_prs_z, t2d_prs_z, insulin_resistance_prs_z, beta_cell_dysfunction_prs_z, appetite_satiety_prs_z, lipid_prs_z, nafld_prs_z, waist_hip_ratio_prs_z, cv_risk_prs_z, glp1_response_class, metformin_response_class, ancestry, panel |
| `microbiome`       | 16S / shotgun         | shannon_alpha, simpson_alpha, observed_species, firmicutes_pct, bacteroidetes_pct, akkermansia_pct, f_prausnitzii_pct, firmicutes_bacteroidetes_ratio, dysbiosis_index, scfa_production_score, bile_acid_metabolism_score, carb_fermentation_score, predicted_postprandial_glucose_auc, glycemic_response_phenotype, probiotic_responsiveness, fiber_responsiveness, sequencing_platform |
| `pharmacogenomics` | VCF + PharmCAT        | gene, diplotype, genotype, phenotype, activity_score, risk_allele, risk_allele_count, trait, drug_implications[], affected_drugs[], rsid, chrom, position, source ("pharmcat" / "snp-lookup"), interpretation |

## Feature vector consumed by the predictor

`backend/app/ml/features.py` defines a 20-feature vector that the demo
classifier expects. The feature extractor takes the *latest* value per
metric across the patient's observation history, filling missing slots
with population priors and marking those slots as imputed. The frontend
surfaces feature coverage so clinicians know how much of the prediction
is grounded in real data.

## Module 2 feature blocks

The extended `PatientProfile` (`backend/app/ml/profile.py`) flattens
observations into five named blocks the sub-models can independently
introspect:

| Block          | Examples                                                          |
| -------------- | ----------------------------------------------------------------- |
| `demographics` | age, sex (one-hot), height, smoking (current/former one-hot)      |
| `clinical`     | HbA1c, FPG, TIR, BMI, waist, weight, BP, lipids, liver, renal     |
| `lifestyle`    | steps, exercise min, sedentary, sleep, stress, fiber, calories    |
| `genomic`      | 9 PRS z-scores + PGx flags (GLP-1, metformin)                     |
| `microbiome`   | α-diversity, F/B ratio, taxa %, dysbiosis/SCFA/BA/CF scores, AUC  |

Coverage is reported per block in the `/risk` and `/module2` responses
so the clinician sees how much of the prediction is grounded in real
data vs population priors.

## A-E archetypes (Module 2 stratifier)

| ID | Archetype                              | Primary driver                        | Best intervention class                       |
| -- | -------------------------------------- | ------------------------------------- | --------------------------------------------- |
| A  | Glycemic-Dominant                      | HbA1c / FPG / TIR                     | Metformin / GLP-1 / SGLT2i + diet             |
| B  | Adiposity-Dominant                     | BMI / waist / weight trajectory       | GLP-1 / caloric restriction / coaching        |
| C  | Lipid / CVD-Risk Dominant              | LDL / TG / BP                         | Mediterranean or DASH + lipid/BP management   |
| D  | Lifestyle-Sensitive                    | Activity / sleep / diet / adherence   | Behavioural coaching + structured lifestyle   |
| E  | Complex High-Risk / Organ-Sensitive    | CKD / liver / multi-organ risk        | Clinician-supervised combination              |

The legacy 4-class baseline classifier (KMeans-trained) remains in
`backend/app/ml/model.py` and powers `/api/patients/{id}/predict`.
The new A-E stratifier powers `/api/patients/{id}/stratification` and
the Module 2 bundle.

## Legacy archetypes (4-class predict endpoint)

| ID | Archetype             | Primary intervention             |
| -- | --------------------- | -------------------------------- |
| 0  | Lifestyle-Responsive  | `lifestyle`                       |
| 1  | GLP-1 Candidate       | `pharmacotherapy_glp1`            |
| 2  | Metformin Baseline    | `pharmacotherapy_metformin`       |
| 3  | Combination Therapy   | `combination`                     |

Archetypes are learned by KMeans over the feature vector and remapped
to the IDs above by majority vote against the synthetic labels. These
remain for backward compatibility with the legacy `/predict` endpoint;
new work should use the Module 2 stratifier (A-E).
