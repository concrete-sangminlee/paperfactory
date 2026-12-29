"""Offline ISO 4 journal-title abbreviation for reference lists.

Elsevier ("Eng. Struct."), Elsevier Vancouver ("Eng Struct"), ASCE and MDPI
reference styles abbreviate journal names, while APA (KSCE) and ACI print them
in full.  This module converts between the two forms without network access:

* a curated table of common civil-engineering journals (full name <-> ISO 4
  abbreviation, as registered in the ISSN LTWA-based lists);
* a rule-based fallback for other titles that abbreviates the most common
  words with their LTWA (List of Title Word Abbreviations, issn.org) forms and drops
  articles, conjunctions and prepositions.  Single-word titles ("Buildings",
  "Sensors") are never abbreviated (ISO 4 rule).

The fallback is deliberately modest: a word missing from the table is kept as
written, so an unknown title is never mangled -- at worst it is left longer
than the official abbreviation.

>>> abbreviate("Engineering Structures")
'Eng. Struct.'
>>> abbreviate("Engineering Structures", dots=False)
'Eng Struct'
>>> expand("J. Wind Eng. Ind. Aerodyn.")
'Journal of Wind Engineering and Industrial Aerodynamics'
"""

from __future__ import annotations

import re

__all__ = ["JOURNALS", "abbreviate", "expand", "is_abbreviated", "same_journal"]

JOURNALS: dict[str, str] = {
    "ACI Materials Journal": "ACI Mater. J.",
    "ACI Structural Journal": "ACI Struct. J.",
    "ACM Transactions on Programming Languages and Systems": "ACM Trans. Program. Lang. Syst.",
    "Advanced Engineering Informatics": "Adv. Eng. Inform.",
    "Advances in Structural Engineering": "Adv. Struct. Eng.",
    "Applied Energy": "Appl. Energy",
    "Applied Mechanics Reviews": "Appl. Mech. Rev.",
    "Applied Sciences": "Appl. Sci.",
    "Automation in Construction": "Autom. Constr.",
    "Boundary-Layer Meteorology": "Bound.-Layer Meteorol.",
    "Building and Environment": "Build. Environ.",
    "Building Simulation": "Build. Simul.",
    "Bulletin of Earthquake Engineering": "Bull. Earthq. Eng.",
    "Bulletin of the Seismological Society of America": "Bull. Seismol. Soc. Am.",
    "Cement and Concrete Composites": "Cem. Concr. Compos.",
    "Cement and Concrete Research": "Cem. Concr. Res.",
    "Composite Structures": "Compos. Struct.",
    "Composites Part B: Engineering": "Compos. Part B Eng.",
    "Computer Methods in Applied Mechanics and Engineering": "Comput. Methods Appl. Mech. Eng.",
    "Computer-Aided Civil and Infrastructure Engineering": "Comput.-Aided Civ. Infrastruct. Eng.",
    "Computational Mechanics": "Comput. Mech.",
    "Computers & Structures": "Comput. Struct.",
    "Construction and Building Materials": "Constr. Build. Mater.",
    "Earthquake Engineering & Structural Dynamics": "Earthq. Eng. Struct. Dyn.",
    "Earthquake Spectra": "Earthq. Spectra",
    "Energy and Buildings": "Energy Build.",
    "Engineering Structures": "Eng. Struct.",
    "Finite Elements in Analysis and Design": "Finite Elem. Anal. Des.",
    "Fire Safety Journal": "Fire Saf. J.",
    "Frontiers in Built Environment": "Front. Built Environ.",
    "International Journal for Numerical Methods in Engineering": "Int. J. Numer. Methods Eng.",
    "International Journal of Solids and Structures": "Int. J. Solids Struct.",
    "Journal of Bridge Engineering": "J. Bridge Eng.",
    "Journal of Building Engineering": "J. Build. Eng.",
    "Journal of Cleaner Production": "J. Clean. Prod.",
    "Journal of Composites for Construction": "J. Compos. Constr.",
    "Journal of Computing in Civil Engineering": "J. Comput. Civ. Eng.",
    "Journal of Construction Engineering and Management": "J. Constr. Eng. Manag.",
    "Journal of Constructional Steel Research": "J. Constr. Steel Res.",
    "Journal of Earthquake Engineering": "J. Earthq. Eng.",
    "Journal of Engineering Mechanics": "J. Eng. Mech.",
    "Journal of Materials in Civil Engineering": "J. Mater. Civ. Eng.",
    "Journal of Performance of Constructed Facilities": "J. Perform. Constr. Facil.",
    "Journal of Sound and Vibration": "J. Sound Vib.",
    "Journal of Structural Engineering": "J. Struct. Eng.",
    "Journal of Wind Engineering and Industrial Aerodynamics": "J. Wind Eng. Ind. Aerodyn.",
    "KSCE Journal of Civil Engineering": "KSCE J. Civ. Eng.",
    "Magazine of Concrete Research": "Mag. Concr. Res.",
    "Materials and Structures": "Mater. Struct.",
    "Mechanical Systems and Signal Processing": "Mech. Syst. Signal Process.",
    "Natural Hazards and Earth System Sciences": "Nat. Hazards Earth Syst. Sci.",
    "Natural Hazards Review": "Nat. Hazards Rev.",
    "Probabilistic Engineering Mechanics": "Probab. Eng. Mech.",
    "Proceedings of the Institution of Civil Engineers": "Proc. Inst. Civ. Eng.",
    "Reliability Engineering & System Safety": "Reliab. Eng. Syst. Saf.",
    "Renewable and Sustainable Energy Reviews": "Renew. Sustain. Energy Rev.",
    "Smart Materials and Structures": "Smart Mater. Struct.",
    "Soil Dynamics and Earthquake Engineering": "Soil Dyn. Earthq. Eng.",
    "Steel and Composite Structures": "Steel Compos. Struct.",
    "Structural Control and Health Monitoring": "Struct. Control Health Monit.",
    "Structural Health Monitoring": "Struct. Health Monit.",
    "Structural Safety": "Struct. Saf.",
    "Structure and Infrastructure Engineering": "Struct. Infrastruct. Eng.",
    "Sustainable Cities and Society": "Sustain. Cities Soc.",
    "Thin-Walled Structures": "Thin-Walled Struct.",
    "Wind and Structures": "Wind Struct.",
    "Journal of Korean Society of Steel Construction": "J. Korean Soc. Steel Constr.",
    "Journal of the Architectural Institute of Korea": "J. Archit. Inst. Korea",
    "Journal of the Earthquake Engineering Society of Korea": "J. Earthq. Eng. Soc. Korea",
    "Journal of the Korea Concrete Institute": "J. Korea Concr. Inst.",
    "Journal of the Korea Institute for Structural Maintenance and Inspection": (
        "J. Korea Inst. Struct. Maint. Insp."
    ),
    "Journal of the Computational Structural Engineering Institute of Korea": (
        "J. Comput. Struct. Eng. Inst. Korea"
    ),
    "Journal of the Korea Institute of Building Construction": "J. Korea Inst. Build. Constr.",
    "Journal of the Korean Society of Hazard Mitigation": "J. Korean Soc. Hazard Mitig.",
    "Korean Journal of Construction Engineering and Management": "Korean J. Constr. Eng. Manag.",
    "Journal of the Wind Engineering Institute of Korea": "J. Wind Eng. Inst. Korea",
    "Structural Engineering and Mechanics": "Struct. Eng. Mech.",
    "Earthquakes and Structures": "Earthq. Struct.",
    "International Journal of Highway Engineering": "Int. J. Highw. Eng.",
    "Journal of Korean Tunnelling and Underground Space Association": (
        "J. Korean Tunn. Undergr. Sp. Assoc."
    ),
    "Tunnelling and Underground Space Technology": "Tunn. Undergr. Space Technol.",
    "Engineering, Construction and Architectural Management": "Eng. Constr. Archit. Manag.",
    "CMC-Computers, Materials & Continua": "CMC-Comput. Mater. Contin.",
    "Journal of Architectural Conservation": "J. Archit. Conserv.",
    "Journal of Machine Learning Research": "J. Mach. Learn. Res.",
    "Nature Communications": "Nat. Commun.",
    "Expert Systems with Applications": "Expert Syst. Appl.",
    "Case Studies in Construction Materials": "Case Stud. Constr. Mater.",
    "Engineering Fracture Mechanics": "Eng. Fract. Mech.",
    "Neural Networks": "Neural Netw.",
    "Journal of the Structural Division": "J. Struct. Div.",
    "Solar Energy": "Sol. Energy",
    "Machine Learning": "Mach. Learn.",
    "Scientific Reports": "Sci. Rep.",
    "Transportation Research Record": "Transp. Res. Rec.",
    "Journal of Meteorology": "J. Meteorol.",
    "Physics of Fluids": "Phys. Fluids",
}

LTWA: dict[str, str] = {
    "accident": "Accid.",
    "acoustics": "Acoust.",
    "additive": "Addit.",
    "advanced": "Adv.",
    "advances": "Adv.",
    "aerodynamics": "Aerodyn.",
    "aerospace": "Aerosp.",
    "american": "Am.",
    "analysis": "Anal.",
    "analytical": "Anal.",
    "annals": "Ann.",
    "annual": "Annu.",
    "applications": "Appl.",
    "applied": "Appl.",
    "arabian": "Arab.",
    "architectural": "Archit.",
    "architecture": "Archit.",
    "archives": "Arch.",
    "artificial": "Artif.",
    "assessment": "Assess.",
    "association": "Assoc.",
    "astronautica": "Astronaut.",
    "australian": "Aust.",
    "automation": "Autom.",
    "automotive": "Automot.",
    "behavior": "Behav.",
    "behaviour": "Behav.",
    "biomedical": "Biomed.",
    "brazilian": "Braz.",
    "building": "Build.",
    "buildings": "Build.",
    "bulletin": "Bull.",
    "business": "Bus.",
    "calorimetry": "Calorim.",
    "canadian": "Can.",
    "catalysis": "Catal.",
    "cement": "Cem.",
    "ceramic": "Ceram.",
    "ceramics": "Ceram.",
    "characterization": "Charact.",
    "chemical": "Chem.",
    "chemistry": "Chem.",
    "chinese": "Chin.",
    "civil": "Civ.",
    "cleaner": "Clean.",
    "climate": "Clim.",
    "coastal": "Coast.",
    "coatings": "Coat.",
    "combustion": "Combust.",
    "communication": "Commun.",
    "communications": "Commun.",
    "composite": "Compos.",
    "composites": "Compos.",
    "compounds": "Compd.",
    "computational": "Comput.",
    "computer": "Comput.",
    "computers": "Comput.",
    "computing": "Comput.",
    "concrete": "Concr.",
    "condensed": "Condens.",
    "conference": "Conf.",
    "conservation": "Conserv.",
    "constructed": "Constr.",
    "construction": "Constr.",
    "constructional": "Constr.",
    "conversion": "Convers.",
    "corrosion": "Corros.",
    "critical": "Crit.",
    "crystal": "Cryst.",
    "current": "Curr.",
    "decision": "Decis.",
    "deformation": "Deform.",
    "degradation": "Degrad.",
    "design": "Des.",
    "development": "Dev.",
    "digital": "Digit.",
    "division": "Div.",
    "durability": "Durab.",
    "dynamics": "Dyn.",
    "earthquake": "Earthq.",
    "ecological": "Ecol.",
    "economics": "Econ.",
    "education": "Educ.",
    "efficiency": "Effic.",
    "electrical": "Electr.",
    "electrochemical": "Electrochem.",
    "electronic": "Electron.",
    "electronics": "Electron.",
    "emerging": "Emerg.",
    "engineering": "Eng.",
    "engineers": "Eng.",
    "environment": "Environ.",
    "environmental": "Environ.",
    "environments": "Environ.",
    "equipment": "Equip.",
    "european": "Eur.",
    "evaluation": "Eval.",
    "experimental": "Exp.",
    "exploration": "Explor.",
    "explosion": "Explos.",
    "facilities": "Facil.",
    "failure": "Fail.",
    "foundation": "Found.",
    "foundations": "Found.",
    "fracture": "Fract.",
    "frontiers": "Front.",
    "functional": "Funct.",
    "geological": "Geol.",
    "geology": "Geol.",
    "geomechanics": "Geomech.",
    "geomorphology": "Geomorphol.",
    "geophysical": "Geophys.",
    "geophysics": "Geophys.",
    "geoscience": "Geosci.",
    "geosciences": "Geosci.",
    "geosynthetics": "Geosynth.",
    "geotechnica": "Geotech.",
    "geotechnical": "Geotech.",
    "geotechnics": "Geotech.",
    "geotechnology": "Geotechnol.",
    "geotextiles": "Geotext.",
    "global": "Glob.",
    "graphics": "Graph.",
    "hazardous": "Hazard.",
    "heritage": "Herit.",
    "highway": "Highw.",
    "housing": "Hous.",
    "human": "Hum.",
    "hydraulic": "Hydraul.",
    "hydraulics": "Hydraul.",
    "hydrodynamics": "Hydrodyn.",
    "hydrology": "Hydrol.",
    "industrial": "Ind.",
    "industries": "Ind.",
    "industry": "Ind.",
    "informatics": "Inform.",
    "information": "Inf.",
    "infrastructure": "Infrastruct.",
    "innovation": "Innov.",
    "innovative": "Innov.",
    "inorganic": "Inorg.",
    "inspection": "Insp.",
    "institute": "Inst.",
    "institution": "Inst.",
    "instrumentation": "Instrum.",
    "integrated": "Integr.",
    "integrity": "Integr.",
    "intelligence": "Intell.",
    "intelligent": "Intell.",
    "interaction": "Interact.",
    "interdisciplinary": "Interdiscip.",
    "international": "Int.",
    "iranian": "Iran.",
    "japan": "Jpn.",
    "japanese": "Jpn.",
    "journal": "J.",
    "knowledge": "Knowl.",
    "languages": "Lang.",
    "learning": "Learn.",
    "letters": "Lett.",
    "lighting": "Light.",
    "logic": "Log.",
    "machine": "Mach.",
    "machinery": "Mach.",
    "magazine": "Mag.",
    "magnetic": "Magn.",
    "management": "Manag.",
    "manufacturing": "Manuf.",
    "marine": "Mar.",
    "maritime": "Marit.",
    "materials": "Mater.",
    "mathematical": "Math.",
    "mathematics": "Math.",
    "measurement": "Meas.",
    "measurements": "Meas.",
    "mechanical": "Mech.",
    "mechanics": "Mech.",
    "metallurgical": "Metall.",
    "metals": "Met.",
    "meteorology": "Meteorol.",
    "methods": "Methods",
    "microscopy": "Microsc.",
    "mineral": "Miner.",
    "mining": "Min.",
    "mitigation": "Mitig.",
    "modeling": "Model.",
    "modelling": "Model.",
    "models": "Model.",
    "molecular": "Mol.",
    "monitoring": "Monit.",
    "multidisciplinary": "Multidiscip.",
    "nanomaterials": "Nanomater.",
    "nanoscience": "Nanosci.",
    "nanotechnology": "Nanotechnol.",
    "natural": "Nat.",
    "nature": "Nat.",
    "naval": "Nav.",
    "network": "Netw.",
    "networks": "Netw.",
    "nondestructive": "Nondestruct.",
    "nuclear": "Nucl.",
    "numerical": "Numer.",
    "observations": "Obs.",
    "occupational": "Occup.",
    "operational": "Oper.",
    "operations": "Oper.",
    "optical": "Opt.",
    "optics": "Opt.",
    "optimization": "Optim.",
    "organic": "Org.",
    "performance": "Perform.",
    "periodical": "Period.",
    "perspectives": "Perspect.",
    "philosophical": "Philos.",
    "physical": "Phys.",
    "physics": "Phys.",
    "piping": "Pip.",
    "planning": "Plan.",
    "pollution": "Pollut.",
    "polymer": "Polym.",
    "polymers": "Polym.",
    "practice": "Pract.",
    "prediction": "Predict.",
    "pressure": "Press.",
    "prevention": "Prev.",
    "probabilistic": "Probab.",
    "problems": "Probl.",
    "proceedings": "Proc.",
    "processes": "Process.",
    "processing": "Process.",
    "product": "Prod.",
    "production": "Prod.",
    "products": "Prod.",
    "progress": "Prog.",
    "properties": "Prop.",
    "protection": "Prot.",
    "purification": "Purif.",
    "quality": "Qual.",
    "quarterly": "Q.",
    "railway": "Railw.",
    "reasoning": "Reason.",
    "recognition": "Recognit.",
    "record": "Rec.",
    "recycling": "Recycl.",
    "reduction": "Reduct.",
    "refrigeration": "Refrig.",
    "regions": "Reg.",
    "rehabilitation": "Rehabil.",
    "reliability": "Reliab.",
    "renewable": "Renew.",
    "reports": "Rep.",
    "research": "Res.",
    "resilience": "Resil.",
    "resource": "Resour.",
    "resources": "Resour.",
    "review": "Rev.",
    "reviews": "Rev.",
    "safety": "Saf.",
    "science": "Sci.",
    "sciences": "Sci.",
    "scientific": "Sci.",
    "security": "Secur.",
    "seismic": "Seism.",
    "seismological": "Seismol.",
    "selected": "Sel.",
    "semiconductor": "Semicond.",
    "sensing": "Sens.",
    "sensor": "Sens.",
    "sensors": "Sens.",
    "separation": "Sep.",
    "simulation": "Simul.",
    "social": "Soc.",
    "society": "Soc.",
    "solar": "Sol.",
    "stability": "Stab.",
    "statistical": "Stat.",
    "stochastic": "Stoch.",
    "structural": "Struct.",
    "structure": "Struct.",
    "structures": "Struct.",
    "studies": "Stud.",
    "study": "Stud.",
    "surface": "Surf.",
    "surfaces": "Surf.",
    "sustainability": "Sustain.",
    "sustainable": "Sustain.",
    "symposium": "Symp.",
    "system": "Syst.",
    "systems": "Syst.",
    "technical": "Tech.",
    "techniques": "Tech.",
    "technologies": "Technol.",
    "technology": "Technol.",
    "testing": "Test.",
    "theoretical": "Theor.",
    "thermal": "Therm.",
    "thermodynamics": "Thermodyn.",
    "topics": "Top.",
    "transactions": "Trans.",
    "transfer": "Transf.",
    "transport": "Transp.",
    "transportation": "Transp.",
    "treatment": "Treat.",
    "tribology": "Tribol.",
    "tunnelling": "Tunn.",
    "turbulence": "Turbul.",
    "underground": "Undergr.",
    "university": "Univ.",
    "utilities": "Util.",
    "vehicular": "Veh.",
    "ventilation": "Vent.",
    "vibration": "Vib.",
    "visual": "Vis.",
    "visualization": "Vis.",
    "welding": "Weld.",
    "wireless": "Wirel.",
}

_ARXIV_MARK = "arXiv:"
_SOCIETY_TAIL_RE = re.compile(
    r"(?<!(?i: of))(?<!(?i: the))(?<!Proc)(?<!Proc\.)(?<!Trans)(?<!Trans\.)"
    r",?\s+(?:ASCE|ASME|ACI|IEEE|KSCE|KSSC|KCI)$"
)

_OMIT = {"a", "an", "the", "and", "&", "of", "in", "on", "for", "to", "at", "by", "with"}
_LOWER_CASE = {"de", "del", "der", "des", "du", "e", "et", "für", "la", "und", "y"}


def _key(name: str) -> str:
    """Comparison key: case-, period-, '&'/'and'- and space-insensitive."""
    text = str(name or "").lower().replace("&", " and ")
    text = re.sub(r"[.\s]+", " ", text)
    text = re.sub(r"\s*-\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip(" ,;:")


_BY_FULL = {_key(full): (full, abbr) for full, abbr in JOURNALS.items()}
_BY_ABBR = {_key(abbr): (full, abbr) for full, abbr in JOURNALS.items()}


def _lookup(name: str):
    key = _key(name)
    return _BY_FULL.get(key) or _BY_ABBR.get(key)


def _strip_dots(abbr: str) -> str:
    """'Eng. Struct.' -> 'Eng Struct'; 'Comput.-Aided' -> 'Comput-Aided'."""
    return re.sub(r"\s+", " ", abbr.replace(".", "")).strip()


def _rule_based(name: str) -> str:
    words = name.replace("&", " & ").split()
    if len(words) <= 1:
        return name.strip()
    out = []
    for i, word in enumerate(words):
        bare = word.strip(",;:")
        low = bare.lower()
        section = bare == "A" and (i == len(words) - 1 or words[i - 1] == "Part")
        if low in _OMIT and (i > 0 or low == "the") and not section:
            continue
        if "-" in bare:
            pieces = bare.split("-")
            out.append("-".join(LTWA.get(p.lower(), p) for p in pieces))
            continue
        if i and low not in _LOWER_CASE:
            bare = bare[:1].upper() + bare[1:]
        out.append(LTWA.get(low, bare))
    return " ".join(out)


def abbreviate(name: str, dots: bool = True) -> str:
    """ISO 4 abbreviation of a journal name (already-abbreviated names are kept).

    *dots=False* gives the period-free form used by Elsevier Vancouver and
    Wiley/NLM styles ("Eng Struct").
    """
    name = str(name or "").strip()
    if not name:
        return ""
    if _ARXIV_MARK in name:
        return name
    hit = _lookup(name)
    abbr = hit[1] if hit else _rule_based(name)
    return abbr if dots else _strip_dots(abbr)


def expand(name: str) -> str:
    """Full journal name for a known abbreviation (unknown names are returned as is)."""
    name = str(name or "").strip()
    hit = _lookup(name)
    return hit[0] if hit else name


def is_abbreviated(name: str) -> bool:
    """True when *name* looks like an abbreviated title ("Eng. Struct.", "Eng Struct")."""
    name = str(name or "").strip()
    if not name:
        return False
    hit = _lookup(name)
    if hit:
        return _key(name) == _key(hit[1]) and _key(hit[0]) != _key(hit[1])
    words = [w for w in re.split(r"[\s\-]+", name) if w]
    if any(re.fullmatch(r"[A-Z][a-z]{0,10}\.", w) for w in words):
        return True
    stripped = {_strip_dots(v).lower() for v in LTWA.values()} - set(LTWA)
    alpha = [w for w in words if w.isalpha()]
    return len(alpha) > 1 and all(w.lower() in stripped for w in alpha)


def same_journal(a: str, b: str) -> bool:
    """True when two journal names denote the same journal (full or abbreviated)."""
    if not a or not b:
        return False
    a, b = (_SOCIETY_TAIL_RE.sub("", re.sub(r"^The\s+", "", name.strip())) for name in (a, b))
    if _key(a) == _key(b):
        return True
    return _key(abbreviate(a, dots=False)) == _key(abbreviate(b, dots=False))
