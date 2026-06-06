"""Curated variant catalog for metabolic-syndrome pharmacogenomics.

Two flavours of finding:

* **Star-allele genes** (CYP2C9, CYP2C19, SLCO1B1) — PharmCAT is the
  source of truth. We carry their key haplotype-defining variants here
  for the *fallback* simplified caller used when PharmCAT isn't
  available. PharmCAT call results override the simplified ones.

* **Single-SNP risk variants** (TCF7L2, KCNJ11, PPARG, GLP1R, SLC22A1,
  SLC47A1, ABCC8) — not in CPIC guidelines but with strong
  metabolic-syndrome literature. Reported as risk-allele counts (0/1/2)
  with interpretation strings.

References: PharmCAT v3 (PharmGKB), CPIC guidelines, dbSNP. Numbers and
interpretations are paraphrased — not for clinical use without further
validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StarAlleleVariant:
    """One variant that defines a star allele (e.g. CYP2C9*2 = rs1799853)."""
    rsid: str
    chrom: str
    position: int  # GRCh38
    ref: str
    alt: str
    allele_name: str  # the star allele the alt variant defines, e.g. "*2"


@dataclass
class StarAlleleGene:
    gene: str
    variants: list[StarAlleleVariant]
    # phenotype map: count of (any) reduced-function alleles → phenotype
    phenotype_for_diplotype: dict[str, str]
    activity_score_for_diplotype: dict[str, float]
    affected_drugs: list[str]
    description: str


@dataclass
class SnpVariant:
    rsid: str
    gene: str
    chrom: str
    position: int  # GRCh38
    ref: str
    alt: str
    risk_allele: str
    trait: str
    drug_implications: list[str]
    affected_drugs: list[str]
    # interpretation[genotype_letters] = text. Genotype letters always
    # written with ref allele first alphabetically? No — we'll match both
    # orders at lookup time.
    interpretation: dict[str, str]


# ---------------------------------------------------------------------------
# Star-allele genes (CPIC-style)
# ---------------------------------------------------------------------------

# CYP2C9 — sulfonylureas, NSAIDs, warfarin. *2/*3 are the most common
# reduced-function variants.
CYP2C9 = StarAlleleGene(
    gene="CYP2C9",
    variants=[
        StarAlleleVariant("rs1799853", "10", 94942290, "C", "T", "*2"),
        StarAlleleVariant("rs1057910", "10", 94981296, "A", "C", "*3"),
    ],
    phenotype_for_diplotype={
        "*1/*1": "Normal Metabolizer",
        "*1/*2": "Intermediate Metabolizer",
        "*1/*3": "Intermediate Metabolizer",
        "*2/*2": "Intermediate Metabolizer",
        "*2/*3": "Poor Metabolizer",
        "*3/*3": "Poor Metabolizer",
    },
    activity_score_for_diplotype={
        "*1/*1": 2.0, "*1/*2": 1.5, "*1/*3": 1.0,
        "*2/*2": 1.0, "*2/*3": 0.5, "*3/*3": 0.0,
    },
    affected_drugs=["glimepiride", "glipizide", "glyburide", "warfarin", "celecoxib"],
    description="Hepatic metabolism of sulfonylureas. Poor/Intermediate metabolizers may need dose reduction.",
)

# CYP2C19 — clopidogrel, PPIs, voriconazole, citalopram.
CYP2C19 = StarAlleleGene(
    gene="CYP2C19",
    variants=[
        StarAlleleVariant("rs4244285", "10", 94781859, "G", "A", "*2"),
        StarAlleleVariant("rs4986893", "10", 94780653, "G", "A", "*3"),
        StarAlleleVariant("rs12248560", "10", 94761900, "C", "T", "*17"),
    ],
    phenotype_for_diplotype={
        "*1/*1": "Normal Metabolizer",
        "*1/*17": "Rapid Metabolizer",
        "*17/*17": "Ultra-rapid Metabolizer",
        "*1/*2": "Intermediate Metabolizer",
        "*1/*3": "Intermediate Metabolizer",
        "*2/*17": "Intermediate Metabolizer",
        "*2/*2": "Poor Metabolizer",
        "*2/*3": "Poor Metabolizer",
        "*3/*3": "Poor Metabolizer",
    },
    activity_score_for_diplotype={
        "*1/*1": 2.0, "*1/*17": 2.5, "*17/*17": 3.0,
        "*1/*2": 1.0, "*1/*3": 1.0, "*2/*17": 1.5,
        "*2/*2": 0.0, "*2/*3": 0.0, "*3/*3": 0.0,
    },
    affected_drugs=["clopidogrel", "PPIs", "voriconazole", "citalopram"],
    description="Activates clopidogrel. Poor metabolizers see reduced platelet inhibition.",
)

# SLCO1B1 — statin hepatic uptake. *5 (rs4149056 C allele) reduces function.
SLCO1B1 = StarAlleleGene(
    gene="SLCO1B1",
    variants=[
        StarAlleleVariant("rs4149056", "12", 21176804, "T", "C", "*5"),
    ],
    phenotype_for_diplotype={
        "*1/*1": "Normal Function",
        "*1/*5": "Decreased Function",
        "*5/*5": "Poor Function",
    },
    activity_score_for_diplotype={
        "*1/*1": 2.0, "*1/*5": 1.0, "*5/*5": 0.0,
    },
    affected_drugs=["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin"],
    description="Statin hepatic uptake transporter. Decreased function raises plasma statin and SAMS risk.",
)

STAR_ALLELE_GENES: dict[str, StarAlleleGene] = {
    g.gene: g for g in [CYP2C9, CYP2C19, SLCO1B1]
}


# ---------------------------------------------------------------------------
# Single-SNP metabolic-syndrome variants
# ---------------------------------------------------------------------------

SNP_VARIANTS: list[SnpVariant] = [
    SnpVariant(
        rsid="rs7903146",
        gene="TCF7L2",
        chrom="10", position=112998590,
        ref="C", alt="T",
        risk_allele="T",
        trait="Type-2-diabetes risk (β-cell function)",
        drug_implications=[
            "TT carriers tend to respond less well to sulfonylureas.",
            "Lifestyle and metformin responses broadly preserved.",
        ],
        affected_drugs=["sulfonylureas", "metformin"],
        interpretation={
            "CC": "No risk allele — baseline T2D risk.",
            "CT": "One risk allele — ~1.4× increased T2D risk.",
            "TT": "Two risk alleles — ~2× increased T2D risk and reduced β-cell function.",
        },
    ),
    SnpVariant(
        rsid="rs5219",
        gene="KCNJ11",
        chrom="11", position=17387083,
        ref="C", alt="T",
        risk_allele="T",
        trait="Pancreatic β-cell K-ATP channel (Kir6.2 E23K)",
        drug_implications=[
            "K23 homozygotes show reduced first-phase insulin secretion.",
            "Sulfonylurea response may be diminished; consider GLP-1 RA or insulin earlier.",
        ],
        affected_drugs=["sulfonylureas", "GLP-1 RA"],
        interpretation={
            "CC": "E23/E23 — wild-type.",
            "CT": "Heterozygous E23/K23.",
            "TT": "K23/K23 — reduced insulin secretion, higher T2D risk.",
        },
    ),
    SnpVariant(
        rsid="rs1801282",
        gene="PPARG",
        chrom="3", position=12351626,
        ref="C", alt="G",
        risk_allele="C",  # Pro12 (vs Ala = protective)
        trait="Adipocyte differentiation / insulin sensitivity (Pro12Ala)",
        drug_implications=[
            "Ala12 carriers tend to respond better to thiazolidinediones.",
            "Lifestyle/weight intervention response is preserved.",
        ],
        affected_drugs=["pioglitazone", "rosiglitazone"],
        interpretation={
            "CC": "Pro12/Pro12 — modestly higher T2D risk.",
            "CG": "Heterozygous Pro12/Ala12 — partially protective.",
            "GG": "Ala12/Ala12 — most protective phenotype.",
        },
    ),
    SnpVariant(
        rsid="rs6923761",
        gene="GLP1R",
        chrom="6", position=39046794,
        ref="G", alt="A",
        risk_allele="A",  # Ser168
        trait="GLP-1 receptor signaling (Gly168Ser)",
        drug_implications=[
            "Ser168 carriers may show altered glycemic and weight response to GLP-1 RA.",
            "Reported associations: blunted weight loss in some studies, faster glycemic response in others.",
        ],
        affected_drugs=["semaglutide", "liraglutide", "tirzepatide", "exenatide"],
        interpretation={
            "GG": "Gly168/Gly168 — reference GLP-1 RA response.",
            "AG": "Heterozygous Gly168/Ser168.",
            "AA": "Ser168/Ser168 — altered GLP-1 receptor signaling.",
        },
    ),
    SnpVariant(
        rsid="rs628031",
        gene="SLC22A1",
        chrom="6", position=160158324,
        ref="A", alt="G",
        risk_allele="A",  # Met408 (reduced uptake)
        trait="Hepatic metformin uptake (OCT1 Met408Val)",
        drug_implications=[
            "Met408 carriers have reduced metformin uptake into hepatocytes.",
            "May require higher metformin doses, or alternative agent.",
        ],
        affected_drugs=["metformin"],
        interpretation={
            "AA": "Met408/Met408 — reduced OCT1 function, lower metformin efficacy.",
            "AG": "Heterozygous Met408/Val408.",
            "GG": "Val408/Val408 — normal OCT1 function.",
        },
    ),
    SnpVariant(
        rsid="rs622342",
        gene="SLC22A1",
        chrom="6", position=160148581,
        ref="A", alt="C",
        risk_allele="C",
        trait="Metformin response (OCT1 intronic)",
        drug_implications=[
            "C carriers have been linked to a smaller HbA1c reduction on metformin.",
        ],
        affected_drugs=["metformin"],
        interpretation={
            "AA": "Reference — typical metformin response.",
            "AC": "Heterozygous — modestly reduced response.",
            "CC": "Reduced metformin HbA1c reduction reported.",
        },
    ),
    SnpVariant(
        rsid="rs2289669",
        gene="SLC47A1",
        chrom="17", position=19565393,
        ref="G", alt="A",
        risk_allele="A",
        trait="Hepatic metformin efflux (MATE1)",
        drug_implications=[
            "A carriers tend toward better metformin glycemic response (slower hepatic efflux).",
        ],
        affected_drugs=["metformin"],
        interpretation={
            "GG": "GG — normal MATE1 function.",
            "AG": "Heterozygous — modestly better metformin response.",
            "AA": "AA — best-reported metformin HbA1c reduction.",
        },
    ),
    SnpVariant(
        rsid="rs757110",
        gene="ABCC8",
        chrom="11", position=17392104,
        ref="A", alt="C",
        risk_allele="C",  # Ala1369 (Ser/Ala)
        trait="Sulfonylurea receptor (SUR1 Ser1369Ala)",
        drug_implications=[
            "Ala1369 carriers tend to respond better to gliclazide than non-carriers.",
        ],
        affected_drugs=["gliclazide", "glimepiride", "glyburide"],
        interpretation={
            "AA": "Ser1369/Ser1369 — reference.",
            "AC": "Heterozygous.",
            "CC": "Ala1369/Ala1369 — improved gliclazide response reported.",
        },
    ),
]


# Index helpers ----------------------------------------------------------------

ALL_RSIDS: set[str] = set()
for sa in STAR_ALLELE_GENES.values():
    for v in sa.variants:
        ALL_RSIDS.add(v.rsid)
for sv in SNP_VARIANTS:
    ALL_RSIDS.add(sv.rsid)

SNP_BY_RSID: dict[str, SnpVariant] = {v.rsid: v for v in SNP_VARIANTS}
STAR_VARIANT_BY_RSID: dict[str, tuple[StarAlleleGene, StarAlleleVariant]] = {}
for gene in STAR_ALLELE_GENES.values():
    for v in gene.variants:
        STAR_VARIANT_BY_RSID[v.rsid] = (gene, v)


GENES_OF_INTEREST = [
    "SLC22A1", "SLC47A1", "TCF7L2", "GLP1R", "KCNJ11",
    "ABCC8", "PPARG", "CYP2C9", "CYP2C19", "SLCO1B1",
]


def normalize_genotype(ref: str, alt: str, gt: str) -> str | None:
    """Convert a VCF GT field ("0/0", "0/1", "1|1", etc.) into the
    two-letter genotype using ref/alt alleles (e.g. "CT").

    Returns None for missing or non-biallelic genotypes.
    """
    if not gt:
        return None
    sep = "|" if "|" in gt else "/"
    parts = gt.split(sep)
    if len(parts) != 2:
        return None
    out = []
    for p in parts:
        if p == "0":
            out.append(ref)
        elif p == "1":
            out.append(alt)
        else:
            return None
    return "".join(sorted(out))


def genotype_lookup(table: dict[str, str], genotype: str) -> str | None:
    """Lookup that's tolerant to allele ordering ("CT" vs "TC")."""
    if not genotype:
        return None
    if genotype in table:
        return table[genotype]
    rev = genotype[::-1]
    if rev in table:
        return table[rev]
    sorted_g = "".join(sorted(genotype))
    if sorted_g in table:
        return table[sorted_g]
    return None
