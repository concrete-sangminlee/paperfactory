"""Curated catalogue of public research datasets for the supported fields.

PaperFactory supports five civil-engineering fields (see CLAUDE.md):
``structural_engineering``, ``construction_automation``, ``building_materials``,
``structural_reliability`` and ``building_engineering``.  Every entry below is a
real, publicly reachable dataset or database whose landing page was checked on
the ``verified`` date; ``license`` is what the provider states (or "see provider
terms" when the landing page names none) and ``citation_doi`` is the DOI the
provider asks users to cite (Crossref or DataCite registered).

This is static metadata (a catalogue), not a downloader: Step 1 uses it to find
datasets and Step 3 to prefer public data over synthetic data.  When nothing
matches a topic, search the general repositories in ``general_repositories()``.
"""

import copy
import difflib
import re

VERIFIED = "2026-12-08"

# The five fields of CLAUDE.md, then sub-fields kept for compatibility.
FIELDS = {
    "structural_engineering": "Structural engineering (RC, steel, composite, seismic, wind)",
    "construction_automation": "Construction management / automation (AI, smart construction)",
    "building_materials": "Building materials (concrete, steel, composites, sustainable)",
    "structural_reliability": "Structural reliability (probabilistic safety, risk)",
    "building_engineering": "Building engineering (energy, indoor environment, performance)",
    "wind_engineering": "Wind engineering (sub-field of structural engineering)",
    "earthquake_engineering": "Earthquake engineering (sub-field of structural engineering)",
    "structural_health_monitoring": "Structural health monitoring and inspection",
    "seismology": "Seismology / strong-motion networks",
    "coastal_engineering": "Coastal engineering / storm surge",
}
MAIN_FIELDS = tuple(list(FIELDS)[:5])

_FIELD_ALIASES = {
    "structural": "structural_engineering",
    "construction": "construction_automation",
    "construction_management": "construction_automation",
    "smart_construction": "construction_automation",
    "materials": "building_materials",
    "construction_materials": "building_materials",
    "reliability": "structural_reliability",
    "risk": "structural_reliability",
    "building": "building_engineering",
    "building_energy": "building_engineering",
    "energy": "building_engineering",
    "wind": "wind_engineering",
    "seismic": "earthquake_engineering",
    "seismic_design": "earthquake_engineering",
    "earthquake": "earthquake_engineering",
    "shm": "structural_health_monitoring",
}

ACCESS_LEVELS = ("open", "registration", "request")
REQUIRED_KEYS = (
    "name",
    "organization",
    "url",
    "description",
    "fields",
    "keywords",
    "data_type",
    "data_types",
    "format",
    "access",
    "license",
    "verified",
)

_SEE_TERMS = "see provider terms"

SOURCES = {
    # ── Structural engineering: wind ────────────────────────────────────────
    "tpu": {
        "name": "TPU Aerodynamic Database",
        "organization": "Tokyo Polytechnic University",
        "url": "https://db.wind.arch.t-kougei.ac.jp/",
        "description": "Wind tunnel measurement data for low-rise and high-rise building models. "
        "Includes mean and fluctuating pressure coefficients, time series data.",
        "data_type": "experimental (wind tunnel)",
        "data_types": ["wind_pressure_coefficients", "time_series", "mean_values", "peak_values"],
        "building_types": ["flat_roof", "gable_roof", "hip_roof", "high_rise"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "CSV, MAT, online query",
        "fields": ["structural_engineering", "wind_engineering"],
        "keywords": [
            "wind",
            "wind pressure",
            "pressure coefficient",
            "aerodynamic",
            "low-rise",
            "high-rise",
            "wind tunnel",
            "wind load",
            "roof pressure",
            "tpu",
        ],
    },
    "nist_aero": {
        "name": "NIST Aerodynamic Database",
        "organization": "National Institute of Standards and Technology",
        "url": "https://www.nist.gov/el/mssd/nist-aerodynamic-database",
        "description": "Wind pressure time series on gable-roof low-rise building models from "
        "the University of Western Ontario boundary-layer wind tunnel; used for "
        "database-assisted design.",
        "data_type": "experimental (wind tunnel)",
        "data_types": ["wind_pressure_coefficients", "time_series"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "Binary, MATLAB",
        "fields": ["structural_engineering", "wind_engineering"],
        "keywords": [
            "wind",
            "wind pressure",
            "low-rise",
            "aerodynamic",
            "gable roof",
            "database assisted design",
            "nist",
        ],
    },
    # ── Structural engineering: earthquake ──────────────────────────────────
    "peer_nga": {
        "name": "PEER NGA-West2 Ground Motion Database",
        "organization": "Pacific Earthquake Engineering Research Center",
        "url": "https://ngawest2.berkeley.edu/",
        "description": "Comprehensive database of recorded ground motions from shallow crustal "
        "earthquakes in active tectonic regions worldwide.",
        "data_type": "recorded ground motions",
        "data_types": ["acceleration_time_series", "response_spectra", "ground_motion_parameters"],
        "access": "registration",
        "access_note": "free account required to download records",
        "license": _SEE_TERMS,
        "format": "AT2, CSV",
        "fields": ["structural_engineering", "earthquake_engineering"],
        "keywords": [
            "earthquake",
            "seismic",
            "ground motion",
            "spectral",
            "response spectrum",
            "response spectra",
            "ground acceleration",
            "accelerogram",
            "record selection",
            "shake",
        ],
    },
    "cesmd": {
        "name": "Center for Engineering Strong Motion Data",
        "organization": "USGS / California Geological Survey",
        "url": "https://www.strongmotioncenter.org/",
        "description": "Instrumented building and bridge response records from earthquakes. "
        "Includes structural response at multiple floor levels.",
        "data_type": "recorded structural response",
        "data_types": ["structural_response", "floor_acceleration", "building_records"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "V1/V2 COSMOS format",
        "fields": [
            "structural_engineering",
            "earthquake_engineering",
            "structural_health_monitoring",
        ],
        "keywords": [
            "instrumented",
            "building response",
            "floor acceleration",
            "structural health monitoring",
            "system identification",
        ],
    },
    "designsafe": {
        "name": "DesignSafe-CI (NHERI) Data Depot",
        "organization": "Natural Hazards Engineering Research Infrastructure",
        "url": "https://www.designsafe-ci.org/",
        "description": "Shared data repository for natural hazards research. Includes wind, "
        "earthquake, storm surge, and tsunami datasets (experimental, simulation, field).",
        "data_type": "multi-hazard repository",
        "data_types": ["multi_hazard", "experimental", "simulation", "field_data"],
        "access": "registration",
        "access_note": "published datasets are browsable; a free account is needed to download",
        "license": "varies by dataset (stated on each published project)",
        "format": "Various",
        "fields": [
            "structural_engineering",
            "wind_engineering",
            "earthquake_engineering",
            "coastal_engineering",
        ],
        "keywords": [
            "natural hazard",
            "multi hazard",
            "wind",
            "earthquake",
            "tsunami",
            "storm surge",
            "hurricane",
            "shake table",
            "nheri",
            "designsafe",
        ],
    },
    "knet": {
        "name": "K-NET / KiK-net",
        "organization": "National Research Institute for Earth Science and Disaster "
        "Resilience (NIED)",
        "url": "https://www.kyoshin.bosai.go.jp/",
        "description": "Japanese strong-motion seismograph network. Over 1,700 stations "
        "recording acceleration data from earthquakes across Japan.",
        "data_type": "recorded ground motions",
        "data_types": ["acceleration_time_series", "ground_motion_parameters"],
        "access": "registration",
        "license": _SEE_TERMS,
        "format": "ASCII, WIN format",
        "fields": ["structural_engineering", "earthquake_engineering", "seismology"],
        "keywords": [
            "earthquake",
            "seismic",
            "strong motion",
            "japanese earthquake",
            "k net",
            "kik net",
            "nied",
        ],
    },
    "cosmos": {
        "name": "COSMOS Virtual Data Center",
        "organization": "Consortium of Organizations for Strong-Motion Observation Systems",
        "url": "https://www.strongmotioncenter.org/vdc/",
        "description": "Global collection of processed strong-motion records from "
        "international networks.",
        "data_type": "recorded ground motions",
        "data_types": ["acceleration_time_series", "response_spectra"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "COSMOS V1/V2",
        "fields": ["structural_engineering", "earthquake_engineering"],
        "keywords": ["strong motion", "earthquake", "accelerogram", "cosmos"],
    },
    # ── Structural engineering: member tests and bridges ────────────────────
    "peer_spd": {
        "name": "UW-PEER Structural Performance Database (RC columns)",
        "organization": "University of Washington / PEER",
        "url": "https://depts.washington.edu/columdat/main.htm",
        "description": "Cyclic lateral-load tests of reinforced concrete columns (418 tests: 253 "
        "rectangular, 165 spiral/hoop-reinforced) with geometry, materials, reinforcement, "
        "axial load, force-displacement histories and damage observations.",
        "data_type": "experimental (member tests)",
        "data_types": ["force_displacement", "test_properties", "damage_observations"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "TXT (tab-delimited), WK1 spreadsheets",
        "fields": ["structural_engineering", "earthquake_engineering"],
        "keywords": [
            "reinforced concrete column",
            "rc column",
            "column test",
            "cyclic loading",
            "cyclic behavior",
            "cyclic test",
            "force displacement",
            "hysteretic",
            "hysteresis",
            "drift capacity",
            "plastic hinge",
            "column database",
        ],
        "citation": "Cite the original test references listed in the database and the "
        "user's manual (Berry, Parrish and Eberhard).",
    },
    "aci369_columns": {
        "name": "ACI 369 Rectangular Column Database",
        "organization": "NEES / DataCenterHub (Ghannoum et al.)",
        "url": "https://datacenterhub.org/resources/255",
        "description": "Spreadsheet of cyclic tests on rectangular RC columns (geometry, "
        "reinforcement, material strengths, drift ratios, lateral and shear capacity) with "
        "lateral load-deflection files; basis of ACI 369 modelling parameters.",
        "data_type": "experimental (member tests)",
        "data_types": ["test_properties", "force_displacement", "drift_ratios"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "XLSX, CSV",
        "fields": ["structural_engineering", "earthquake_engineering"],
        "keywords": [
            "reinforced concrete column",
            "rc column",
            "rectangular column",
            "column database",
            "shear failure",
            "drift capacity",
            "modeling parameters",
            "modelling parameters",
            "seismic assessment",
            "aci 369",
        ],
        "citation_doi": "10.4231/D36688J50",
    },
    "nbi": {
        "name": "FHWA National Bridge Inventory (NBI) ASCII files",
        "organization": "U.S. Federal Highway Administration",
        "url": "https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm",
        "description": "Annual inventory and inspection records (condition ratings, geometry, "
        "materials, traffic, year built) for U.S. highway bridges, 1992 onwards.",
        "data_type": "inventory / inspection records",
        "data_types": ["condition_ratings", "inventory", "inspection_records"],
        "access": "open",
        "access_note": "not for route-clearance use (per FHWA)",
        "license": _SEE_TERMS,
        "format": "ASCII (fixed-width)",
        "fields": ["structural_engineering", "structural_reliability"],
        "keywords": [
            "national bridge inventory",
            "nbi",
            "bridge inventory",
            "bridge condition",
            "condition rating",
            "bridge inspection",
            "bridge deterioration",
            "deterioration model",
            "highway bridge",
            "bridge management",
        ],
    },
    "ltbp_infobridge": {
        "name": "LTBP InfoBridge",
        "organization": "U.S. Federal Highway Administration (Long-Term Bridge Performance)",
        "url": "https://infobridge.fhwa.dot.gov/",
        "description": "Web portal for U.S. bridge data: bridge selection and mapping, "
        "performance history and forecast, condition transitions and deck preservation.",
        "data_type": "inventory / performance records",
        "data_types": ["condition_history", "performance_forecast", "inventory"],
        "access": "open",
        "access_note": "registration terms not stated on the landing page",
        "license": _SEE_TERMS,
        "format": "Web portal, CSV/XLSX export",
        "fields": ["structural_engineering", "structural_reliability"],
        "keywords": [
            "ltbp",
            "infobridge",
            "bridge performance",
            "bridge deterioration",
            "bridge condition",
            "condition rating",
            "bridge deck",
            "bridge preservation",
            "deterioration model",
        ],
    },
    # ── Inspection images (SHM / construction automation / materials) ──────
    "sdnet2018": {
        "name": "SDNET2018 concrete crack images",
        "organization": "Utah State University",
        "url": "https://digitalcommons.usu.edu/all_datasets/48/",
        "description": "Over 56,000 annotated 256x256 images of cracked and uncracked concrete "
        "bridge decks, walls and pavements for crack classification.",
        "data_type": "images (classification)",
        "data_types": ["images", "crack_labels"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "JPG",
        "fields": [
            "structural_engineering",
            "construction_automation",
            "building_materials",
            "structural_health_monitoring",
        ],
        "keywords": [
            "crack",
            "cracking",
            "crack detection",
            "concrete crack",
            "crack classification",
            "bridge deck",
            "pavement crack",
            "visual inspection",
            "sdnet",
        ],
        "citation_doi": "10.15142/T3TD19",
    },
    "codebrim": {
        "name": "CODEBRIM concrete defect bridge images",
        "organization": "Goethe University Frankfurt (Mundt et al.)",
        "url": "https://zenodo.org/records/2620293",
        "description": "Bridge inspection images with bounding boxes for multi-target concrete "
        "defect classification (crack, spallation, efflorescence, exposed bars, corrosion "
        "stain).",
        "data_type": "images (multi-label classification, detection)",
        "data_types": ["images", "bounding_boxes", "defect_labels"],
        "access": "open",
        "license": "Other (Non-Commercial), see license.md in the record",
        "format": "JPG, XML",
        "fields": [
            "structural_engineering",
            "construction_automation",
            "building_materials",
            "structural_health_monitoring",
        ],
        "keywords": [
            "concrete defect",
            "crack",
            "spalling",
            "spallation",
            "efflorescence",
            "exposed rebar",
            "exposed reinforcement",
            "corrosion stain",
            "concrete bridge",
            "bridge inspection",
            "defect classification",
            "codebrim",
        ],
        "citation_doi": "10.5281/zenodo.2620293",
    },
    "metu_crack": {
        "name": "Concrete Crack Images for Classification",
        "organization": "Middle East Technical University (Ozgenel), Mendeley Data",
        "url": "https://data.mendeley.com/datasets/5y9wdsg2zt/2",
        "description": "40,000 RGB images (227x227) of concrete surfaces from METU campus "
        "buildings, 20,000 with cracks and 20,000 without.",
        "data_type": "images (binary classification)",
        "data_types": ["images", "crack_labels"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "JPG",
        "fields": [
            "structural_engineering",
            "construction_automation",
            "structural_health_monitoring",
        ],
        "keywords": [
            "crack",
            "cracking",
            "crack detection",
            "concrete crack",
            "crack classification",
            "surface crack",
            "visual inspection",
        ],
        "citation_doi": "10.17632/5y9wdsg2zt.2",
    },
    # ── Construction management / automation ────────────────────────────────
    "shwd": {
        "name": "Safety Helmet Wearing Dataset (SHWD)",
        "organization": "njvisionpower (GitHub)",
        "url": "https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset",
        "description": "7,581 images with 9,044 helmet-wearing heads and 111,514 bare heads in "
        "Pascal VOC format for safety-helmet detection.",
        "data_type": "images (object detection)",
        "data_types": ["images", "bounding_boxes"],
        "access": "open",
        "access_note": "images collected from web search and SCUT-HEAD",
        "license": "MIT (repository)",
        "format": "JPG, Pascal VOC XML",
        "fields": ["construction_automation"],
        "keywords": [
            "safety helmet",
            "hard hat",
            "hardhat",
            "helmet detection",
            "helmet wearing",
            "ppe",
            "personal protective equipment",
            "site safety",
            "construction safety",
            "worker safety",
        ],
    },
    "pictor_ppe": {
        "name": "Pictor-PPE (Pictor-v3)",
        "organization": "University of Houston / Texas A&M (Nath, Behzadan, Paal)",
        "url": "https://github.com/ciber-lab/pictor-ppe",
        "description": "1,472 crowd-sourced and web-mined construction images with 4,726 workers "
        "labelled for hat and vest compliance (worker, hat, vest).",
        "data_type": "images (object detection)",
        "data_types": ["images", "bounding_boxes"],
        "access": "open",
        "access_note": "download via the Google Drive folder linked from the README",
        "license": _SEE_TERMS,
        "format": "JPG, annotations",
        "fields": ["construction_automation"],
        "keywords": [
            "ppe",
            "personal protective equipment",
            "safety vest",
            "hard hat",
            "helmet",
            "site safety",
            "construction safety",
            "construction worker",
            "worker detection",
        ],
        "citation_doi": "10.1016/j.autcon.2020.103085",
    },
    "acid": {
        "name": "ACID - Advanced Construction Image Dataset",
        "organization": "ACID group (Xiao and Kang)",
        "url": "https://www.acidb.net/",
        "description": "10,000 labelled images of 10 construction machine types (excavator, "
        "dozer, wheel loader, dump truck, cranes ...) for detection, instance segmentation "
        "and image captioning.",
        "data_type": "images (detection, segmentation, captioning)",
        "data_types": ["images", "bounding_boxes", "masks", "captions"],
        "access": "request",
        "access_note": "Google form; link sent within a week; research use only",
        "license": "CC BY 4.0 annotations; no commercial use (as stated by provider)",
        "format": "JPG, annotations",
        "fields": ["construction_automation"],
        "keywords": [
            "construction machine",
            "construction machinery",
            "construction equipment",
            "heavy equipment",
            "equipment detection",
            "excavator",
            "wheel loader",
            "dump truck",
            "tower crane",
            "earthmoving",
            "construction site image",
        ],
        "citation_doi": "10.1061/(ASCE)CP.1943-5487.0000945",
    },
    # ── Building materials ──────────────────────────────────────────────────
    "uci_concrete": {
        "name": "UCI Concrete Compressive Strength",
        "organization": "UCI Machine Learning Repository (Yeh)",
        "url": "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength",
        "description": "1,030 concrete mixes: cement, slag, fly ash, water, superplasticizer, "
        "aggregates and age (8 inputs) with measured compressive strength.",
        "data_type": "tabular (experimental)",
        "data_types": ["mix_proportions", "compressive_strength"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "XLS",
        "fields": ["building_materials"],
        "keywords": [
            "compressive strength",
            "concrete strength",
            "high performance concrete",
            "mix design",
            "mix proportion",
            "fly ash",
            "blast furnace slag",
            "superplasticizer",
            "water cement ratio",
            "water binder ratio",
        ],
        "citation_doi": "10.24432/C5PK67",
        "paper_doi": "10.1016/S0008-8846(98)00165-3",
    },
    "uci_slump": {
        "name": "UCI Concrete Slump Test",
        "organization": "UCI Machine Learning Repository (Yeh)",
        "url": "https://archive.ics.uci.edu/dataset/182/concrete+slump+test",
        "description": "103 concrete mixes (7 mix-proportion inputs) with slump, flow and "
        "28-day compressive strength.",
        "data_type": "tabular (experimental)",
        "data_types": ["mix_proportions", "slump", "flow", "compressive_strength"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "CSV",
        "fields": ["building_materials"],
        "keywords": [
            "slump",
            "workability",
            "fresh concrete",
            "concrete flow",
            "fly ash",
            "superplasticizer",
        ],
        "citation_doi": "10.24432/C5FG7D",
    },
    "ec3": {
        "name": "EC3 Embodied Carbon in Construction Calculator (EPD database)",
        "organization": "Building Transparency",
        "url": "https://www.buildingtransparency.org/",
        "description": "Free, open-access database of digitised environmental product "
        "declarations (EPDs) for construction materials, to compare embodied carbon.",
        "data_type": "EPD database",
        "data_types": ["epd", "global_warming_potential"],
        "access": "registration",
        "access_note": "free account; API access under separate terms",
        "license": _SEE_TERMS,
        "format": "Web app, API",
        "fields": ["building_materials", "building_engineering"],
        "keywords": [
            "embodied carbon",
            "global warming potential",
            "environmental product declaration",
            "epd",
            "life cycle assessment",
            "lca",
            "carbon footprint",
            "low carbon",
            "sustainable material",
            "sustainable construction material",
        ],
    },
    # ── Structural reliability ──────────────────────────────────────────────
    "rprepo": {
        "name": "RPrepo reliability problem repository",
        "organization": "TNO (Rozsas and Slobbe)",
        "url": "https://rprepo.readthedocs.io/",
        "description": "Benchmark structural reliability problems (limit-state functions with "
        "reference failure probabilities) and the Black-box Reliability Challenge 2019.",
        "data_type": "benchmark problems",
        "data_types": ["limit_state_functions", "reference_failure_probabilities"],
        "access": "open",
        "license": "MIT",
        "format": "Python/Matlab code, documentation",
        "fields": ["structural_reliability"],
        "keywords": [
            "reliability analysis",
            "reliability method",
            "failure probability",
            "probability of failure",
            "reliability index",
            "limit state function",
            "subset simulation",
            "importance sampling",
            "form sorm",
            "active learning reliability",
            "kriging reliability",
        ],
        "citation": "Rozsas A., Slobbe A. (2019). Repository and Black-box Reliability "
        "Challenge 2019. https://gitlab.com/rozsasarpi/rprepo/",
    },
    "jcss_pmc": {
        "name": "JCSS Probabilistic Model Code",
        "organization": "Joint Committee on Structural Safety",
        "url": "https://www.jcss-lc.org/jcss-probabilistic-model-code/",
        "description": "Probabilistic models (distributions, parameters) for loads (self "
        "weight, live, snow, wind, earthquake, fire ...) and resistances (concrete, steel, "
        "timber, soil, model uncertainty) with basis of design and examples.",
        "data_type": "probabilistic models (document)",
        "data_types": ["load_models", "resistance_models", "model_uncertainty"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "PDF",
        "fields": ["structural_reliability"],
        "keywords": [
            "structural reliability",
            "reliability analysis",
            "reliability based",
            "probabilistic model",
            "partial safety factor",
            "partial factor",
            "code calibration",
            "model uncertainty",
            "resistance model",
            "load model",
            "target reliability",
            "jcss",
        ],
    },
    "nist_extreme_winds": {
        "name": "NIST Extreme Winds and Wind Effects on Structures",
        "organization": "National Institute of Standards and Technology",
        "url": "https://www.itl.nist.gov/div898/winds/homepage.htm",
        "description": "Extreme wind speed data sets and analyses, database-assisted design "
        "tools and extreme-value software for wind effects on structures.",
        "data_type": "wind climate data, software",
        "data_types": ["extreme_wind_speeds", "software"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "Text, software",
        "fields": ["structural_reliability", "wind_engineering"],
        "keywords": [
            "extreme wind",
            "wind speed",
            "wind climate",
            "extreme value",
            "return period",
            "mean recurrence interval",
            "hurricane wind",
        ],
    },
    "usgs_hazard": {
        "name": "USGS Earthquake Hazard Toolbox (NSHM)",
        "organization": "U.S. Geological Survey",
        "url": "https://earthquake.usgs.gov/nshmp/",
        "description": "Web applications for querying and computing seismic hazard (hazard "
        "curves, uniform hazard spectra, disaggregation) from the USGS National Seismic "
        "Hazard Models.",
        "data_type": "hazard model outputs",
        "data_types": ["hazard_curves", "uniform_hazard_spectra", "disaggregation"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "Web app, JSON/CSV",
        "fields": ["structural_reliability", "earthquake_engineering"],
        "keywords": [
            "seismic hazard",
            "hazard curve",
            "probabilistic seismic hazard",
            "psha",
            "uniform hazard",
            "disaggregation",
            "seismic risk",
            "fragility",
            "nshm",
        ],
    },
    # ── Building engineering ────────────────────────────────────────────────
    "bdg2": {
        "name": "Building Data Genome 2 (ASHRAE GEPIII)",
        "organization": "BUDS Lab / ASHRAE Great Energy Predictor III",
        "url": "https://github.com/buds-lab/building-data-genome-project-2",
        "description": "Two years (2016-2017) of hourly whole-building meter data from 3,053 "
        "meters in 1,636 non-residential buildings (electricity, chilled water, steam, hot "
        "water, ...), with weather and metadata.",
        "data_type": "time series (measured)",
        "data_types": ["hourly_meter_data", "weather", "building_metadata"],
        "access": "open",
        "license": "CC BY-SA 4.0",
        "format": "CSV",
        "fields": ["building_engineering"],
        "keywords": [
            "energy consumption",
            "energy use",
            "energy prediction",
            "energy forecasting",
            "load forecasting",
            "electricity consumption",
            "meter data",
            "smart meter",
            "building energy",
            "great energy predictor",
            "ashrae",
        ],
        "citation_doi": "10.1038/s41597-020-00712-x",
    },
    "uci_energy_efficiency": {
        "name": "UCI Energy Efficiency",
        "organization": "UCI Machine Learning Repository (Tsanas and Xifara)",
        "url": "https://archive.ics.uci.edu/dataset/242/energy+efficiency",
        "description": "768 simulated residential building shapes (8 geometric/glazing inputs) "
        "with heating and cooling loads.",
        "data_type": "tabular (simulation)",
        "data_types": ["building_geometry", "heating_load", "cooling_load"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "XLSX",
        "fields": ["building_engineering"],
        "keywords": [
            "heating load",
            "cooling load",
            "energy efficiency",
            "energy performance",
            "building energy",
            "glazing area",
            "building shape",
        ],
        "citation_doi": "10.24432/C51307",
        "paper_doi": "10.1016/j.enbuild.2012.03.003",
    },
    "eulp": {
        "name": "End-Use Load Profiles for the U.S. Building Stock (ResStock/ComStock)",
        "organization": "NREL / DOE Open Energy Data Initiative (OEDI)",
        "url": "https://data.openei.org/submissions/4520",
        "description": "Calibrated 15-minute end-use load profiles for U.S. residential and "
        "commercial building stock from the ResStock and ComStock models, aggregate and "
        "per building.",
        "data_type": "time series (calibrated simulation)",
        "data_types": ["load_profiles", "building_characteristics"],
        "access": "open",
        "license": "CC BY 4.0",
        "format": "Parquet, CSV (AWS S3 data lake)",
        "fields": ["building_engineering"],
        "keywords": [
            "load profile",
            "end use",
            "building stock",
            "resstock",
            "comstock",
            "urban building energy",
            "demand response",
            "building energy",
            "energy model",
        ],
        "citation_doi": "10.25984/1876417",
    },
    "doe_reference_buildings": {
        "name": "DOE Commercial Reference Buildings",
        "organization": "U.S. Department of Energy",
        "url": "https://www.energy.gov/cmei/buildings/commercial-reference-buildings",
        "description": "EnergyPlus models of 16 commercial building types in 16 climate zones "
        "(new, post-1980 and pre-1980 construction) for whole-building energy analysis.",
        "data_type": "simulation models",
        "data_types": ["energyplus_models"],
        "access": "open",
        "license": _SEE_TERMS,
        "format": "EnergyPlus IDF",
        "fields": ["building_engineering"],
        "keywords": [
            "energyplus",
            "reference building",
            "prototype building",
            "building energy simulation",
            "energy simulation",
            "energy model",
            "commercial building",
        ],
    },
    "cbecs": {
        "name": "Commercial Buildings Energy Consumption Survey (CBECS)",
        "organization": "U.S. Energy Information Administration",
        "url": "https://www.eia.gov/consumption/commercial/",
        "description": "National sample survey of U.S. commercial buildings: building "
        "characteristics, energy consumption, expenditures and end uses (2018 and 2012 "
        "public-use microdata).",
        "data_type": "survey microdata",
        "data_types": ["building_characteristics", "energy_consumption", "end_use"],
        "access": "open",
        "license": "public domain (U.S. government); acknowledge EIA as source",
        "format": "CSV, SAS",
        "fields": ["building_engineering"],
        "keywords": [
            "commercial building",
            "cbecs",
            "energy use intensity",
            "eui",
            "energy benchmarking",
            "energy consumption survey",
            "building characteristics",
        ],
    },
    "recs": {
        "name": "Residential Energy Consumption Survey (RECS)",
        "organization": "U.S. Energy Information Administration",
        "url": "https://www.eia.gov/consumption/residential/",
        "description": "National sample survey of U.S. housing units: household "
        "characteristics, energy consumption and expenditures (public-use microdata).",
        "data_type": "survey microdata",
        "data_types": ["household_characteristics", "energy_consumption"],
        "access": "open",
        "license": "public domain (U.S. government); acknowledge EIA as source",
        "format": "CSV, SAS",
        "fields": ["building_engineering"],
        "keywords": [
            "residential energy",
            "household energy",
            "residential building",
            "recs",
            "energy consumption survey",
        ],
    },
    "ashrae_thermal_comfort": {
        "name": "ASHRAE Global Thermal Comfort Database II",
        "organization": "UC Berkeley CBE / ASHRAE (Dryad)",
        "url": "https://datadryad.org/dataset/doi:10.6078/D1F671",
        "description": "About 109,000 rows of paired subjective thermal comfort votes and "
        "indoor/outdoor measurements from field studies worldwide (v2.1).",
        "data_type": "tabular (field measurements, surveys)",
        "data_types": ["thermal_sensation_votes", "indoor_climate", "outdoor_climate"],
        "access": "open",
        "license": "CC0 1.0 (Dryad)",
        "format": "CSV",
        "fields": ["building_engineering"],
        "keywords": [
            "thermal comfort",
            "thermal sensation",
            "pmv",
            "ppd",
            "adaptive comfort",
            "occupant comfort",
            "indoor environment",
            "indoor environmental quality",
            "ieq",
            "ashrae",
        ],
        "citation_doi": "10.6078/D1F671",
        "paper_doi": "10.1016/j.buildenv.2018.06.022",
    },
}

# General repositories to search when no curated source fits a topic.
GENERAL_REPOSITORIES = [
    {
        "name": "DesignSafe Data Depot (published projects)",
        "url": "https://www.designsafe-ci.org/data/browser/public/",
        "note": "natural hazards, structural tests and simulations",
    },
    {
        "name": "DataCenterHub",
        "url": "https://datacenterhub.org/",
        "note": "structural and materials test data (former NEES datasets)",
    },
    {
        "name": "Mendeley Data",
        "url": "https://data.mendeley.com/",
        "note": "datasets attached to Elsevier journal articles",
    },
    {"name": "Zenodo", "url": "https://zenodo.org/", "note": "general research data (DOIs)"},
]


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[-_/]+", " ", str(text or "").lower()).split())


def _keyword_pattern(keyword: str) -> re.Pattern:
    words = _normalize(keyword).split()
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(rf"\b{body}(?:e?s)?\b")


_KEYWORD_PATTERNS = {
    key: [(kw, _keyword_pattern(kw)) for kw in s["keywords"]] for key, s in SOURCES.items()
}


def _with_key(key: str) -> dict:
    """Return an independent copy of a source's metadata, including its key."""
    source = copy.deepcopy(SOURCES[key])
    source["key"] = key
    source.setdefault("verified", VERIFIED)
    return source


def resolve_field(field: str) -> str:
    """Return the canonical field name for ``field`` (case, '-'/' ' and aliases allowed).

    Raises ``ValueError`` naming the valid fields (and the closest one) otherwise.
    """
    norm = re.sub(r"[\s\-]+", "_", str(field or "").strip().lower())
    norm = _FIELD_ALIASES.get(norm, norm)
    if norm in FIELDS:
        return norm
    close = difflib.get_close_matches(norm, list(FIELDS) + list(_FIELD_ALIASES), n=1)
    hint = f" Did you mean '{_FIELD_ALIASES.get(close[0], close[0])}'?" if close else ""
    raise ValueError(f"Unknown field '{field}'.{hint} Valid fields: {', '.join(FIELDS)}")


def list_fields() -> list:
    """Return ``[{"field", "description", "count"}]`` for every field of the catalogue."""
    return [
        {
            "field": f,
            "description": desc,
            "count": sum(f in s["fields"] for s in SOURCES.values()),
        }
        for f, desc in FIELDS.items()
    ]


def list_sources(field: str = None) -> list:
    """List available data sources, optionally filtered by field.

    Parameters
    ----------
    field : str, optional
        Filter by field: one of the five main fields (``structural_engineering``,
        ``construction_automation``, ``building_materials``, ``structural_reliability``,
        ``building_engineering``), a sub-field (``wind_engineering``,
        ``earthquake_engineering`` ...) or an alias (``materials``, ``reliability`` ...).
        An unknown field raises ``ValueError``.

    Returns
    -------
    list[dict]
        Source metadata dicts (independent copies, each with its ``key``).
    """
    if field is not None:
        field = resolve_field(field)
    return [
        _with_key(key)
        for key, s in SOURCES.items()
        if field is None or field in s.get("fields", [])
    ]


def get_source(key: str) -> dict:
    """Get metadata for a specific data source (an independent copy)."""
    if key not in SOURCES:
        available = ", ".join(SOURCES.keys())
        raise KeyError(f"Unknown source '{key}'. Available: {available}")
    return _with_key(key)


def general_repositories() -> list:
    """General data repositories to search when no curated source matches a topic."""
    return copy.deepcopy(GENERAL_REPOSITORIES)


def suggest_sources(topic: str, field: str = None, limit: int = None) -> list:
    """Suggest relevant data sources for a research topic.

    Keywords are phrases matched on whole words (plural "s"/"es" allowed) after
    folding case and treating "-" / "_" as spaces; generic words such as
    "pressure", "roof", "concrete" or "building" never match on their own.

    Parameters
    ----------
    topic : str
        Research topic description.
    field : str, optional
        Keep only sources of this field (see ``list_sources``).
    limit : int, optional
        Return at most this many sources.

    Returns
    -------
    list[dict]
        Matching sources, most relevant first.  ``relevance_score`` is the number of
        matched keywords (``matched_keywords``); ties are broken by the number of
        matched words (longer phrases are more specific), then catalogue order.
        Empty when nothing matches; see ``general_repositories()``.
    """
    if field is not None:
        field = resolve_field(field)
    topic_norm = _normalize(topic)
    results = []

    for order, (key, patterns) in enumerate(_KEYWORD_PATTERNS.items()):
        if field is not None and field not in SOURCES[key]["fields"]:
            continue
        matched = [kw for kw, pattern in patterns if pattern.search(topic_norm)]
        if matched:
            source = _with_key(key)
            source["relevance_score"] = len(matched)
            source["matched_keywords"] = matched
            specificity = sum(len(_normalize(kw).split()) for kw in matched)
            results.append((-len(matched), -specificity, order, source))

    results.sort(key=lambda x: x[:3])
    ranked = [r[3] for r in results]
    return ranked[:limit] if limit is not None else ranked
