# ==================================================
# 1. Load Required Libraries
# ==================================================
library(nhanesA)
library(dplyr)
library(tidyverse)
library(purrr)
library(mice)

# ==================================================
# 2. Load and Process 2021–2023 (Cycle _L) Data
# ==================================================

# A) Dietary Data
diet_data <- nhanes("DR1TOT_L") %>%
  select(SEQN, Protein = DR1TPROT, Carbohydrates = DR1TCARB, Sugars = DR1TSUGR, 
         Fiber = DR1TFIBE, Saturated_Fat = DR1TSFAT, Monounsaturated_Fat = DR1TMFAT, 
         Polyunsaturated_Fat = DR1TPFAT, Cholesterol = DR1TCHOL, Beta_Carotene = DR1TBCAR, 
         Cryptoxanthin = DR1TCRYP, Lutein_Zeaxanthin = DR1TLZ, Thiamin = DR1TVB1, 
         Riboflavin = DR1TVB2, Niacin = DR1TNIAC, Vitamin_B6 = DR1TVB6, Folic_Acid = DR1TFA, 
         Food_Folate = DR1TFF, Iron = DR1TFDFE, Choline = DR1TCHL, Vitamin_B12 = DR1TVB12, 
         Vitamin_C = DR1TVC, Vitamin_D = DR1TVD, Vitamin_E = DR1TATOC, Vitamin_K = DR1TVK, 
         Calcium = DR1TCALC, Phosphorus = DR1TPHOS, Magnesium = DR1TMAGN, Zinc = DR1TZINC, 
         Copper = DR1TCOPP, Sodium = DR1TSODI, Potassium = DR1TPOTA, Selenium = DR1TSELE, 
         Moisture = DR1TMOIS)

# B) Demographics
demo_data <- nhanes("DEMO_L") %>%
  select(SEQN, Age = RIDAGEYR, RIAGENDR)

# C) BMI & Waist
bmi_data <- nhanes("BMX_L") %>%
  select(SEQN, BMI = BMXBMI, Waist_circ = BMXWAIST)

# D) Blood Pressure
bp_data <- nhanes("BPXO_L") %>%
  select(SEQN, Systolic_BP = BPXOSY1, Diastolic_BP = BPXODI1)

# E) Total Cholesterol
chol_data <- nhanes("TCHOL_L") %>%
  select(SEQN, Total_Cholesterol = LBXTC)

# F) C-Reactive Protein
crp_data <- nhanes("HSCRP_L") %>%
  select(SEQN, C_Reactive = LBXHSCRP)

# --- KEY CHANGE HERE ---
# G) Biochemistry Profile (BIOPRO_L)
# We pull BOTH Serum Creatinine (for CKD) AND Triglycerides (LBXSTR) here
biopro_data <- nhanes("BIOPRO_L") %>%
  select(SEQN, Serum_Creatinine = LBXSCR, Triglycerides = LBXSTR)

# H) Urine Albumin & Creatinine (for ACR)
urine_data <- nhanes("ALB_CR_L") %>%
  select(SEQN, Urine_Albumin = URXUMA, Urine_Creatinine = URXUCR)

# I) Fasting Glucose & HDL (Needed for Indices)
hdl_data <- nhanes("HDL_L") %>% select(SEQN, HDL = LBDHDD)
glu_data <- nhanes("GLU_L") %>% select(SEQN, Glucose = LBXGLU)


# ==================================================
# 3. Merge and Filter
# ==================================================

# Note: removed 'trigly_data' from this list since we got it from biopro
all_datasets <- list(
  diet_data, demo_data, bmi_data, bp_data, chol_data, crp_data, 
  biopro_data, urine_data, hdl_data, glu_data
)

merged_data <- reduce(all_datasets, full_join, by = "SEQN")

# Filter: Must have Target Data + Index Components (TG, HDL, Glucose, Waist, BMI)
data_core <- merged_data %>%
  filter(
    !is.na(Serum_Creatinine), !is.na(Urine_Albumin), !is.na(Urine_Creatinine),
    !is.na(Triglycerides), !is.na(HDL), !is.na(Glucose), !is.na(Waist_circ), !is.na(BMI)
  )

cat("Sample size after filtering for Target + Index components:", nrow(data_core), "\n")


# ==================================================
# 4. Calculate Variables
# ==================================================

data_calc <- data_core %>%
  mutate(
    # --- CKD Target ---
    ACR = (Urine_Albumin / Urine_Creatinine) * 100,
    
    is_female = (RIAGENDR == 2) | (RIAGENDR == "Female"), # Handle both 1/2 and Labels
    kappa      = if_else(is_female, 0.7, 0.9),
    alpha      = if_else(is_female, -0.241, -0.302),
    sex_factor = if_else(is_female, 1.012, 1),
    
    eGFR = 142 * (pmin(Serum_Creatinine / kappa, 1) ^ alpha) * (pmax(Serum_Creatinine / kappa, 1) ^ -1.200) * (0.9938 ^ Age) * sex_factor,
    
    CKD_Binary = if_else(eGFR <= 60 | ACR > 30, 1, 0),
    
    # --- NEW INDICES ---
    
    # 1. TyG Index: Ln[TG(mg/dL) * Glucose(mg/dL) / 2]
    TyG = log((Triglycerides * Glucose) / 2),
    
    # 2. Lipid Accumulation Product (LAP)
    # Male: (WC - 65)*TG  | Female: (WC - 58)*TG
    LAP = if_else(is_female, (Waist_circ - 58) * Triglycerides, (Waist_circ - 65) * Triglycerides),
    
    # 3. Visceral Adiposity Index (VAI)
    # Male: [WC/(39.68 + 1.88*BMI)] * (TG/1.03) * (1.31/HDL)
    # Female: [WC/(36.58 + 1.89*BMI)] * (TG/0.81) * (1.52/HDL)
    VAI = if_else(is_female,
                  (Waist_circ / (36.58 + 1.89 * BMI)) * (Triglycerides / 0.81) * (1.52 / HDL),
                  (Waist_circ / (39.68 + 1.88 * BMI)) * (Triglycerides / 1.03) * (1.31 / HDL)
    )
  )

# ==================================================
# 5. Hybrid Missing Value Handling
# ==================================================

nutrient_cols <- c("Protein", "Carbohydrates", "Sugars", "Fiber", "Saturated_Fat", 
                   "Monounsaturated_Fat", "Polyunsaturated_Fat", "Cholesterol", 
                   "Beta_Carotene", "Cryptoxanthin", "Lutein_Zeaxanthin", "Thiamin", 
                   "Riboflavin", "Niacin", "Vitamin_B6", "Folic_Acid", "Food_Folate", 
                   "Iron", "Choline", "Vitamin_B12", "Vitamin_C", "Vitamin_D", "Vitamin_E", 
                   "Vitamin_K", "Calcium", "Phosphorus", "Magnesium", "Zinc", "Copper", 
                   "Sodium", "Potassium", "Selenium", "Moisture")

# Step A: Filter out rows with missing Nutrients (Complete Case for Diet)
data_hybrid <- data_calc[complete.cases(data_calc[, nutrient_cols]), ]

cat("Sample size after filtering missing nutrients:", nrow(data_hybrid), "\n")

# Step B: Impute remaining Clinical Variables
impute_cols <- c("Systolic_BP", "Diastolic_BP", "Total_Cholesterol", "C_Reactive")

mice_input <- data_hybrid %>% 
  select(all_of(impute_cols), all_of(nutrient_cols), Age, BMI, Waist_circ, Triglycerides, HDL, Glucose)

set.seed(123)
imputed_object <- mice(mice_input, m = 1, maxit = 5, method = 'pmm', seed = 123, printFlag = FALSE)
imputed_values <- complete(imputed_object)

# Update dataset
data_hybrid[, impute_cols] <- imputed_values[, impute_cols]

# ==================================================
# 6. Final Selection
# ==================================================

data_hybrid_final <- data_hybrid %>%
  select(
    CKD_Binary,
    TyG, LAP, VAI,
    Age, BMI, Waist_circ, Systolic_BP, Diastolic_BP, Total_Cholesterol, C_Reactive,
    Triglycerides, HDL, Glucose,
    all_of(nutrient_cols)
  )

cat("Final Dimensions:", dim(data_hybrid_final), "\n")