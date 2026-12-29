# Data Provenance

This document records the authoritative primary sources, file schemas, and row counts for real empirical public health datasets available in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`) and published tariff / life-table constants embedded in `qaly-core`.

## 1. Empirical Public Health Datasets (`$REAL_DATA_DIR`)

### 1.1 CDC / NCHS USALEEP Census-Tract Life Expectancy (`cdc_usaleep_real.csv`)
- **Primary Agency Source:** National Center for Health Statistics (NCHS), Centers for Disease Control and Prevention (CDC), in collaboration with the Robert Wood Johnson Foundation and NAPHSIS — *U.S. Small-Area Life Expectancy Estimates Project (USALEEP)*, 2010–2015 abridged period life tables.
- **Reference Methodology:** Arias E, Escobedo LA, Kennedy J, Fu C, Cisewski J. (2018). *U.S. Small-Area Life Expectancy Estimates Project: Methodology and Results Summary*. Vital and Health Statistics, Series 2, No. 181. Hyattsville, MD: National Center for Health Statistics.
- **Fleet File:** `$REAL_DATA_DIR/cdc_usaleep_real.csv` (1,137,880 bytes; **20,000** data rows + 1 header row).
- **Schema:**
  - `tract_fips_10` (11-digit 2010 Census tract FIPS)
  - `state_fips` (2-digit state FIPS)
  - `county_fips_10` (5-digit county FIPS)
  - `tract_code_10` (6-digit tract code)
  - `le_birth_yr` (abridged life-table life expectancy at birth $e_0$, years)
  - `se_le_birth_yr` (Chiang-based standard error of $e_0$, years)
  - `abridged_lt_flag` (estimation flag: 1 = observed, 2 = predicted, 3 = hybrid observed/predicted)
  - `usaleep_period` (`2010-2015`)
  - `tract_vintage` (`2010`)
- **Usage in `qaly-rs`:** Empirical validation of abridged period life-table life expectancy at birth $e_0$, Chiang variance/SE calculations, and population-level YLL / life-expectancy Monte Carlo uncertainty propagation.

### 1.2 CDC PLACES / ACS Small-Area Health & Social Determinants (`cdc_places_acs_real.csv`)
- **Primary Agency Source:** Centers for Disease Control and Prevention (CDC) *PLACES: Local Data for Better Health* (Census Tract SDOH / ACS 5-year estimates, 2017–2021).
- **Fleet File:** `$REAL_DATA_DIR/cdc_places_acs_real.csv` (2,737,007 bytes; **20,000** data rows + 1 header row).
- **Schema:**
  - `acs_period` (`2017-2021`)
  - `state_abbr`, `state_desc`, `county_name`, `county_fips`, `tract_fips`
  - `measure_id` (`AGE65`, `BROAD`, `CROWD`, `HCOST`, `NOHSDP`, `POV150`, `REMNRTY`, `SNGPNT`, `UNEMP`)
  - `measure_name`, `short_question_text`
  - `data_value` (estimated percentage prevalence, 0–100)
  - `moe` (U.S. Census Bureau ACS 5-year 90% margin of error, percentage points; $\text{SE} = \text{MOE} / z_{0.95} = \text{MOE} / 1.6448536269514722$)
  - `total_population` (tract population denominator)
- **Usage in `qaly-rs`:** Empirical census-tract prevalence, population denominators, and margin-of-error inputs for small-area disease/risk burden and ALDVMM covariate mapping benchmarks alongside deterministic 20-age-group × 50-cause GBD benchmark tables.

## 2. Published Normative Constants Embedded in `qaly-core`

| Constant Table | Primary Citation | Verification Checksum |
|---|---|---|
| US EQ-5D-5L Value Set | Pickard AS et al. (2019), *Value in Health* 22(8): 931–941 | `U(11111)=1.000`, `U(11112)=0.943`, `U(55555)=-0.573` |
| UK (England) EQ-5D-5L Value Set | Devlin NJ et al. (2018), *Health Economics* 27(1): 7–22 | `U(11111)=1.000`, `U(12111)=U(11211)=0.950`, `U(55555)=-0.285` |
| Germany EQ-5D-5L Value Set | Ludwig K, Graf von der Schulenburg JM, Greiner W (2018), *PharmacoEconomics* 36(6): 663–674 | `U(11111)=1.000`, `U(21111)=0.974`, `U(55555)=-0.661` |
| GBD 2010 Standard Reference Life Table | Murray CJL et al. (2012), *The Lancet* 380(9859): 2197–2223 | `e*(0)=86.02`, `e*(1)=85.21`, `e*(85)=7.61`, `e*(105)=1.56` |

## 3. Git Size Discipline

Raw empirical CSV files in `$REAL_DATA_DIR` are never committed verbatim if $> 500\text{ KB}$; `benchmarks/data/*.csv` is listed in `.gitignore`. Any benchmark extract generated locally stays under 500 KB or outside version control.
