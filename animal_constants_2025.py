### Economic parameters for dairy cattle in 2025 ###
# Milk prices
MILK_PRICE = 18.8 # per cwt, average of 2024 Nov to 2025 Oct (12 months) from USDA uniform milk price https://mymarketnews.ams.usda.gov/filerepo/sites/default/files/3351/2025-11-01/1293713/ams_3351_00065.pdf 
# Feed cost
FEED_COST = 0.24 # unit: kg of DM (https://www.sciencedirect.com/science/article/pii/S0022030224007811#:~:text=Marginal%20Revenue%20and%20Cost,by%20the%20differing%20regression%20estimates)

# Replacement cost
REPLACEMENT_COST = 2757 # per hd, USDA AMS National Dairy Comprehensive Report https://mymarketnews.ams.usda.gov/viewReport/2957, 2024 Nov to 2025 Oct: mean of the 4 months with a reported replacement price (fresh cow: Nov 2024 2488.56, May 2025 3020.55, Sep 2025 2600.00; T3 bred heifer: Feb 2025 2920.19); the other 8 months are N/A
# Calf price
CALF_PRICE = 806 # per hd; mean of No. 1 bull and No. 1 heifer calves (0-14 d), data months 2024 Nov to 2025 Oct, USDA AMS https://mymarketnews.ams.usda.gov/viewReport/2957; reported in $/cwt, a 100-lb (45 kg) calf is assumed, so $/hd = $/cwt
# Slaughter prices 
SLAUGHTER_PRICE = 2.79 # per kg live weight; mean dressed price of boner (85% lean) and cutter (90% lean) cows, carcasses 500 lb and up, data months 2024 Nov to 2025 Oct, USDA AMS https://mymarketnews.ams.usda.gov/viewReport/2957 ($275.3/cwt), x 46% dressing (Holstein cull cows, Moreira et al. 2021, https://doi.org/10.1093/jas/skaa401) = $126.6/cwt = 2.79/kg
MANUTURE_BODY_WEIGHT = 740.1 # kg, according to Manfei repro paper: https://www.sciencedirect.com/science/article/pii/S0022030223001145#bib66
# Breeding cost
BREED_COST_PER_INSEM = 25 # Li et al. 2023: https://www.sciencedirect.com/science/article/pii/S0022030223001145#bib66 ($15/straw + $10/AI service)

### Transitional probabilities and other parameters ###
# Reproduction
CONCEPTION_RATE = {1: 0.34, 2: 0.3, 3: 0.29, 4: 0.28, 5: 0.26, 6: 0.24, 7: 0.22, 8: 0.20, 9: 0.18, 10: 0.16, 11: 0.14, 12: 0.12} #https://digitalcommons.unl.edu/cgi/viewcontent.cgi?article=1297&context=usdaarsfacpub&utm_source=chatgpt.com (Table 7), extrapolate for parity 7-12 by assuming a drop of 0.02 per parity after parity 6.
CONCEPTION_RATE_DROP = 0.02 # on average, drop 2% per insemination, https://digitalcommons.unl.edu/cgi/viewcontent.cgi?article=1297&context=usdaarsfacpub&utm_source=chatgpt.com (Table 7)

# Death
DEATH_RATE = [0, 0.1725, 0.2244, 0.3154, 0.3725, 0.4117, 0.4949, 0.5072, 0.5496, 0.5940, 0.6386, 0.6834, 0.7285] #unit: %; https://www.sciencedirect.com/science/article/pii/S0022030208710865 #Table 2

# # General Disease
# DISEASE_RISK = [0, 0.15, 0.18, 0.2, 0.2, 0.23, 0.25, 0.28, 0.3, 0.3, 0.32, 0.35, 0.35] # from health to sick per month by parity
# # probabily too high for a monthly rate. https://pmc.ncbi.nlm.nih.gov/articles/PMC7114122/ is a potential source (table 5. about 86% incidence rate for all diseases per year, so ~7% per month)
# RECOVER_RATE = 0.6 # after treatment, 60% can recover (https://www.mdpi.com/2624-862X/2/4/45: only 10% to 40% recovered, no diff between treating or not treating)
# SICK_DEATH_RATE_MULTIPLIER = 2 #sick, twice of the normal dealth rate (https://www.journalofdairyscience.org/article/S0022-0302(11)00508-X/fulltext, table 5 and 6, but primiparous cows have a higher dealth rate compared to healthy cows, like 10: 1, multiparous has about 2:1)
# SICK_MILK_PRODUCTION_MULTIPLIER = 0.7 # general milk production drop about 30% (https://www.sciencedirect.com/science/article/pii/S0022030204731926#tbl4)
# SICK_SLAUGHTER_PRICE_MULTIPLIER = 0.9 # slaughter price 90% of healthy cow (https://pmc.ncbi.nlm.nih.gov/articles/PMC8281100/; https://www.sciencedirect.com/science/article/pii/S0022030218308075)
# SICK_CONCEPTION_RATE_MULTIPLIER = 0.9 #https://www.sciencedirect.com/science/article/pii/S002203022400821X, ~0.26% to 14.67% increase in calving interval depends on disease (Table 4)
# # Disease treatment cost
# TREATMENT_COST_PER_MONTH = 98.9 # average of 7 diseases from https://www.sciencedirect.com/science/article/pii/S0022030216308992#tbl8

# Disease - Mastitis
MASTITIS_TREATMENT_COST_PER_MONTH = 78 # https://www.sciencedirect.com/science/article/pii/S0022030216308992#tbl8
MASTITIS_DISEASE_RISK = [0, 0.012, 0.022, 0.032, 0.042, 0.042, 0.042, 0.042, 0.042, 0.042, 0.042, 0.042, 0.042] # Bar et al. 2008 (https://doi.org/10.3168/jds.2007-0573), Table 2: monthly risk of a first CM case, estimated from 16,145 lactations in 5 New York herds
                                                                                                        # parity 1: 0.03 in the first 30 d after calving, 0.01 afterward; parity 2: 0.04, 0.02; parity 3: 0.05, 0.03; parity 4+: 0.06, 0.04
                                                                                                        # mean over a 10-mo lactation = (first month + 9 x later months) / 10 = 0.012, 0.022, 0.032, 0.042 for parity 1, 2, 3, 4+ (parity 4 to 12 use the 4+ value)
                                                                                                        # (was Houben et al. 1994: 2.0%, 2.7%, 4.5% for parity 1 to 3, then x1.1 per parity with no source)
MASTITIS_RECOVER_RATE = 0.65 # Lago et al. 2011 (https://doi.org/10.3168/jds.2010-4046): bacteriological cure within 21 d after treatment was 71% (positive control) and 60% (on-farm culture-based treatment); 0.65 is about their mean
MASTITIS_SICK_DEATH_RATE_MULTIPLIER = 2.3 #sick, twice of the normal dealth rate (https://www.journalofdairyscience.org/article/S0022-0302(11)00508-X/fulltext, table 5 and 6, but primiparous cows have a higher dealth rate compared to healthy cows, like 10: 1, multiparous has about 2:1)
MASTITIS_SICK_MILK_PRODUCTION_MULTIPLIER = 0.88 # calibrated to Bar et al. 2007 (https://doi.org/10.3168/jds.2007-0145): first-lactation cows lost 164 kg and older cows 253 kg of milk in the 2 mo after CM diagnosis; with 65% monthly recovery a case lasts 1/0.65 = 1.54 mo, so m = 1 - loss / (1.54 x monthly milk in mo 3-4 of lactation, around the median week of a first case) = 0.905 (parity 1), 0.880 (parity 2), 0.889 (parity 3) (was 0.46 from Ameni et al. 2022, the daily yield of treated cows on one farm)
MASTITIS_SICK_SLAUGHTER_PRICE_MULTIPLIER = 0.95 # slight decrease (https://pmc.ncbi.nlm.nih.gov/articles/PMC8281100/; https://www.sciencedirect.com/science/article/pii/S0022030218308075)
MASTITIS_SICK_CONCEPTION_RATE_MULTIPLIER = 0.75 # Fuenzalida et al. 2015 (https://doi.org/10.3168/jds.2014-8997), 4 Wisconsin herds, 3,144 cows: pregnancies per AI at first service were 33.8% in cows with CM from 3 d before to 32 d after AI and 44.9% in healthy cows, 33.8 / 44.9 = 0.75 (adjusted odds ratio 0.67; the model multiplies a probability, so the ratio of proportions is used) (was 0.68 from Rasmussen et al. 2024, Table 4, +8.42% calving interval)
                                                # assume a 400 days calving interval for healthy cows, then the conception rate drop is about 4% (400 days vs 433.7 days) for mastitis cows
                                                # assume Baseline conception rate = 0.3 and estus cycle = 21 days
                                                # solve eqn: 21(1/cr_mas -1) = 21(1/0.3 -1)
                                                # we get cr_mas = 0.203
                                                # multiplier = 0.203/0.3 = 0.677

# Lactation curve
WOODS_PARAMETERS = [[15.72, 22.06, 21.92], [0.2433, 0.235, 0.2627], [0.002445, 0.003642, 0.004041]] # [a], [b], and [c], each list have 3 values for parity 1, 2, and 3+, based on Manfei 2022 paper. Mean + parity adjustment
MILK_PRODUCTION_DISCOUNT_FACTOR_FROM_P3_DICTIONARY={4: 1.035, 5: 1.049, 6: 1.046, 7: 1.036, 8: 1.018, 9: 0.995, 10: 0.957, 11: 0.918, 12: 0.88} # same lactation curve shape as P3+ above, but different height (https://www.sciencedirect.com/science/article/pii/S2666910225000924?via%3Dihub#tbl1fn1) they have P1 to P10, P11 and P12 are estimated by extrapolation. 

# --- Production level (persistent per-cow milk multiplier) ---
# prod_level scales the whole Wood's curve (hence milk income and DMI/feed cost).
# Drawn once at first calving, held constant for the cow's life, resampled at replacement.
# SD from the between-cow (animal) variance component of 305-d milk yield in US Holsteins:
#   sqrt(1,236,877) / 10,210 = 1,112 / 10,210 = 0.11   (Li et al., 2022, Table 6)
PRODUCTION_MULT_MEAN = 1.0
PRODUCTION_MULT_SD   = 0.11
PRODUCTION_MULT_MIN  = 0.67   # ~ -3 SD, truncation floor
PRODUCTION_MULT_MAX  = 1.33   # ~ +3 SD, truncation ceiling
