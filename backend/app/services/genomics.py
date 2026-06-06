"""VCF processing for pharmacogenomic findings.

Two-track pipeline:

1. **PharmCAT** (when configured) — runs the official PharmGKB pipeline
   against the patient's VCF, parses the JSON report, and emits findings
   for CYP2C9 / CYP2C19 / SLCO1B1 (and any other gene PharmCAT supports).
   Enable by setting one of:

   * ``PHARMCAT_MODE=jar`` + ``PHARMCAT_JAR=/abs/path/to/pharmcat.jar``
   * ``PHARMCAT_MODE=docker`` + ``PHARMCAT_DOCKER_IMAGE=pgkb/pharmcat`` (default)

   Requires Java 17+ (jar mode) or Docker (docker mode).

2. **Direct SNP lookup** (always runs) — parses the VCF for the rsIDs in
   :mod:`app.ml.genomics_variants`, calls genotypes, and emits findings
   for the metabolic-syndrome single-SNP risk variants (TCF7L2, KCNJ11,
   PPARG, GLP1R, SLC22A1, SLC47A1, ABCC8). Also runs a simplified
   star-allele caller as a *fallback* for CYP2C9 / CYP2C19 / SLCO1B1 when
   PharmCAT isn't available — clearly labeled as such.

Both tracks produce :class:`PharmacogenomicsMetrics`-shaped dicts that
get persisted as ``pharmacogenomics`` observations, one per gene.
"""
from __future__ import annotations

import gzip
import json
import logging
import subprocess
import tempfile
from datetime import date
from pathlib import Path
from typing import Iterable

from app.config import get_settings
from app.ml.genomics_variants import (
    ALL_RSIDS,
    GENES_OF_INTEREST,
    SNP_BY_RSID,
    STAR_ALLELE_GENES,
    STAR_VARIANT_BY_RSID,
    SnpVariant,
    StarAlleleGene,
    genotype_lookup,
    normalize_genotype,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VCF parsing
# ---------------------------------------------------------------------------

def _open_vcf(path: Path):
    """Yield text lines from a VCF, transparently handling gzip."""
    if path.suffix in (".gz", ".bgz") or path.name.endswith(".vcf.gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def parse_genotypes(path: Path, rsids: Iterable[str]) -> dict[str, dict]:
    """Scan a VCF and pull genotype + position metadata for the given rsIDs.

    Returns a dict keyed by rsID:
        {
          "rs7903146": {
            "chrom": "10", "pos": 112998590,
            "ref": "C", "alt": "T",
            "gt_raw": "0/1", "genotype": "CT"
          },
          ...
        }

    Missing rsIDs are omitted (so the caller can detect "not in VCF").
    Only the first sample column is used when multiple samples are present.
    """
    targets = {r.lower() for r in rsids}
    found: dict[str, dict] = {}
    sample_idx: int | None = None
    with _open_vcf(path) as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                # FORMAT column is index 8; first sample is 9.
                if len(cols) >= 10:
                    sample_idx = 9
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            chrom, pos, ident, ref, alt = parts[0], parts[1], parts[2], parts[3], parts[4]
            # ID may be ";"-delimited; check each token
            id_tokens = [t.lower() for t in ident.split(";") if t and t != "."]
            matched_rsid = next((t for t in id_tokens if t in targets), None)
            if not matched_rsid:
                continue
            if sample_idx is None or len(parts) <= sample_idx or len(parts) < 9:
                # No sample data — can't call genotype, but record presence
                found[matched_rsid] = {
                    "chrom": chrom, "pos": int(pos),
                    "ref": ref, "alt": alt,
                    "gt_raw": None, "genotype": None,
                }
                continue
            fmt = parts[8].split(":")
            sample = parts[sample_idx].split(":")
            try:
                gt_pos = fmt.index("GT")
            except ValueError:
                continue
            if gt_pos >= len(sample):
                continue
            gt_raw = sample[gt_pos]
            # Take only the first ALT for multi-allelic sites (rare for SNPs we track)
            alt0 = alt.split(",")[0]
            genotype = normalize_genotype(ref, alt0, gt_raw)
            found[matched_rsid] = {
                "chrom": chrom, "pos": int(pos),
                "ref": ref, "alt": alt0,
                "gt_raw": gt_raw, "genotype": genotype,
            }
    return found


# ---------------------------------------------------------------------------
# Simplified star-allele caller (used when PharmCAT not available)
# ---------------------------------------------------------------------------

def _call_simplified_diplotype(gene: StarAlleleGene, calls: dict[str, dict]) -> dict | None:
    """Build a *simplified* diplotype from observed star-defining variants.

    Logic: each chromosome can carry at most one star-allele variant
    given the gene's catalog here. For each defining variant the patient
    is heterozygous for, we count one chromosome carrying that allele;
    homozygous variants take both. Remaining chromosomes default to *1.

    Returns a dict ready to slot into PharmacogenomicsMetrics, or None if
    no defining variant is found.
    """
    alleles: list[str] = []  # accumulator of star allele names

    for v in gene.variants:
        call = calls.get(v.rsid.lower())
        if not call or not call.get("genotype"):
            continue
        gt = call["genotype"]
        alt = v.alt
        ref = v.ref
        # Count alt alleles in the genotype string
        n_alt = sum(1 for ch in gt if ch == alt)
        for _ in range(n_alt):
            alleles.append(v.allele_name)

    # Pad with *1 to two chromosomes if needed
    while len(alleles) < 2:
        alleles.append("*1")
    # If we somehow over-counted (heterozygous calls on two variants on
    # the same chromosome are unphased), keep first two.
    alleles = sorted(alleles[:2])
    diplotype = "/".join(alleles)

    phenotype = gene.phenotype_for_diplotype.get(diplotype) or "Indeterminate"
    activity = gene.activity_score_for_diplotype.get(diplotype)

    return {
        "gene": gene.gene,
        "diplotype": diplotype,
        "phenotype": phenotype,
        "activity_score": activity,
        "affected_drugs": list(gene.affected_drugs),
        "drug_implications": _drug_implications_for(gene, phenotype),
        "interpretation": gene.description,
        "source": "snp-lookup",
    }


def _drug_implications_for(gene: StarAlleleGene, phenotype: str) -> list[str]:
    """Phenotype-aware drug guidance strings (CPIC-style, paraphrased)."""
    p = phenotype.lower()
    if gene.gene == "CYP2C9":
        if "poor" in p:
            return [
                "Significant reduction in sulfonylurea clearance — start with the lowest dose and titrate slowly.",
                "Warfarin: consider an alternative anticoagulant or reduce starting dose ~50%.",
            ]
        if "intermediate" in p:
            return [
                "Modest reduction in sulfonylurea clearance — start at the lower end of the dose range.",
                "Warfarin: lower-than-typical maintenance dose anticipated.",
            ]
        return ["Standard dosing for CYP2C9 substrates."]
    if gene.gene == "CYP2C19":
        if "poor" in p:
            return [
                "Clopidogrel: alternative antiplatelet (prasugrel or ticagrelor) recommended — reduced active metabolite.",
                "PPIs: standard dosing usually fine; potential for higher plasma levels.",
            ]
        if "intermediate" in p:
            return ["Clopidogrel: consider alternative antiplatelet if high-risk PCI."]
        if "ultra" in p or "rapid" in p:
            return [
                "Clopidogrel: enhanced active metabolite — standard dosing.",
                "PPIs: may need higher dose for acid suppression.",
            ]
        return ["Standard dosing for CYP2C19 substrates."]
    if gene.gene == "SLCO1B1":
        if "poor" in p:
            return [
                "Simvastatin: avoid doses >20 mg or switch to pravastatin / rosuvastatin.",
                "High risk of statin-associated muscle symptoms (SAMS).",
            ]
        if "decreased" in p:
            return [
                "Simvastatin: consider doses ≤40 mg or alternative statin.",
                "Moderate risk of SAMS.",
            ]
        return ["Standard statin dosing."]
    return []


# ---------------------------------------------------------------------------
# Single-SNP findings (always run)
# ---------------------------------------------------------------------------

def _snp_finding(variant: SnpVariant, call: dict) -> dict:
    gt = call.get("genotype")
    interpretation = genotype_lookup(variant.interpretation, gt or "")
    risk_count = sum(1 for ch in (gt or "") if ch == variant.risk_allele) if gt else None
    phenotype = None
    if risk_count == 2:
        phenotype = "Homozygous risk"
    elif risk_count == 1:
        phenotype = "Heterozygous"
    elif risk_count == 0:
        phenotype = "Reference"
    return {
        "gene": variant.gene,
        "rsid": variant.rsid,
        "chrom": variant.chrom,
        "position": variant.position,
        "genotype": gt,
        "risk_allele": variant.risk_allele,
        "risk_allele_count": risk_count,
        "phenotype": phenotype,
        "trait": variant.trait,
        "drug_implications": list(variant.drug_implications),
        "affected_drugs": list(variant.affected_drugs),
        "interpretation": interpretation or "Genotype interpretation not in lookup table.",
        "source": "snp-lookup",
    }


# ---------------------------------------------------------------------------
# PharmCAT integration (optional)
# ---------------------------------------------------------------------------

def pharmcat_mode() -> str:
    return (get_settings().pharmcat_mode or "disabled").lower()


def _pharmcat_command(vcf_path: Path, out_dir: Path) -> list[str] | None:
    s = get_settings()
    mode = (s.pharmcat_mode or "disabled").lower()
    if mode == "jar":
        jar = s.pharmcat_jar
        if not jar or not Path(jar).exists():
            logger.warning("PHARMCAT_MODE=jar but PHARMCAT_JAR not set / not found: %r", jar)
            return None
        java_bin = s.pharmcat_java or "java"
        return [
            java_bin, "-jar", jar,
            "-vcf", str(vcf_path),
            "-o", str(out_dir),
            "-reporterJson",
        ]
    if mode == "docker":
        image = s.pharmcat_docker_image or "pgkb/pharmcat:latest"
        return [
            "docker", "run", "--rm",
            "-v", f"{vcf_path.parent}:/data",
            "-v", f"{out_dir}:/out",
            image,
            "-vcf", f"/data/{vcf_path.name}",
            "-o", "/out",
            "-reporterJson",
        ]
    return None


# ---------------------------------------------------------------------------
# PharmCAT preprocessor
#
# PharmCAT requires every position in its catalog to appear in the input VCF
# (it treats missing positions as "No Result"). Raw lab VCFs only contain
# variant sites and therefore can't drive PharmCAT directly. The official
# Python preprocessor (``pharmcat_vcf_preprocessor``) fills the gaps with
# reference-homozygous calls and ensures the chromosome naming is correct.
#
# We replicate that minimal behaviour here in pure Python so the integration
# works on a vanilla Windows install (no htslib/bgzip/tabix needed).
# Multi-allelic remapping is handled: if the patient's VCF uses a different
# ALT-allele ordering than the PharmCAT positions file, the patient's GT is
# remapped to PharmCAT's indexing.
# ---------------------------------------------------------------------------

def _normalize_chrom(c: str) -> str:
    """Map "1", "chr1", "MT", "M" → PharmCAT's "chr1", "chrM" convention."""
    if not c:
        return c
    c = c.strip()
    if not c.startswith("chr"):
        c = "chr" + c
    if c == "chrMT":
        c = "chrM"
    return c


def _remap_gt(patient_gt: str, patient_alts: list[str], pharmcat_alts: list[str]) -> str:
    """Remap a GT string from patient ALT indexing to PharmCAT ALT indexing.

    Both VCFs share the REF allele (index 0); ALT indices differ when the
    two files list different ALT alleles or list them in a different order.
    Falls back to "0/0" on any inconsistency.
    """
    if not patient_gt or patient_gt in (".", "./.", ".|."):
        return "0/0"
    sep = "|" if "|" in patient_gt else "/"
    parts = patient_gt.split(sep)
    out_parts: list[str] = []
    for p in parts:
        if p in (".", ""):
            return "0/0"
        try:
            idx = int(p)
        except ValueError:
            return "0/0"
        if idx == 0:
            out_parts.append("0")
            continue
        if idx - 1 >= len(patient_alts):
            return "0/0"
        allele = patient_alts[idx - 1]
        try:
            new_idx = pharmcat_alts.index(allele) + 1
        except ValueError:
            # Patient's allele not in PharmCAT's ALT list for this position
            out_parts.append("0")
            continue
        out_parts.append(str(new_idx))
    return sep.join(out_parts)


def _index_patient_calls(patient_vcf: Path) -> dict[tuple[str, int], dict]:
    """Index patient calls by (chrom, position).

    Each value carries the REF, ALT list, and the patient's GT string so
    we can match by REF and remap by ALT ordering.
    """
    calls: dict[tuple[str, int], dict] = {}
    with _open_vcf(patient_vcf) as fh:
        sample_idx: int | None = None
        for line in fh:
            if not line or line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 10:
                    sample_idx = 9
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            try:
                chrom = _normalize_chrom(parts[0])
                pos = int(parts[1])
                ref = parts[3]
                alts = parts[4].split(",") if parts[4] != "." else []
            except (ValueError, IndexError):
                continue
            gt = "0/0"
            if sample_idx is not None and len(parts) > sample_idx and len(parts) >= 9:
                fmt = parts[8].split(":")
                sample = parts[sample_idx].split(":")
                try:
                    gt_pos = fmt.index("GT")
                    gt = sample[gt_pos]
                except (ValueError, IndexError):
                    pass
            calls[(chrom, pos)] = {"ref": ref, "alts": alts, "gt": gt}
    return calls


def preprocess_vcf_for_pharmcat(patient_vcf: Path, positions_vcf: Path, out_path: Path) -> tuple[int, int]:
    """Fill PharmCAT positions template with patient calls.

    Returns ``(positions_total, positions_with_patient_call)``.
    """
    patient_calls = _index_patient_calls(patient_vcf)
    matched = 0
    total = 0

    def _open_text(p: Path):
        if str(p).endswith((".gz", ".bgz")):
            return gzip.open(p, "rt", encoding="utf-8", errors="replace")
        return open(p, "rt", encoding="utf-8", errors="replace")

    with _open_text(positions_vcf) as posf, open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for line in posf:
            if line.startswith("##"):
                out.write(line)
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                # Force a single sample column named "PATIENT" — PharmCAT
                # is happy with any sample name.
                cols = cols[:9] + ["PATIENT"]
                out.write("\t".join(cols) + "\n")
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 8:
                continue
            total += 1
            chrom = _normalize_chrom(cols[0])
            try:
                pos = int(cols[1])
            except ValueError:
                continue
            ref = cols[3]
            pharmcat_alts = cols[4].split(",") if cols[4] != "." else []

            gt = "0/0"
            pc = patient_calls.get((chrom, pos))
            if pc and pc["ref"] == ref:
                gt = _remap_gt(pc["gt"], pc["alts"], pharmcat_alts)
                if gt != "0/0":
                    matched += 1

            # Ensure FORMAT column is "GT" and emit exactly one sample col
            if len(cols) < 9:
                cols.extend(["GT", gt])
            else:
                cols = cols[:8] + ["GT", gt]
            out.write("\t".join(cols) + "\n")
    return total, matched


def run_pharmcat(vcf_path: Path) -> dict | None:
    """Invoke PharmCAT and return its parsed JSON report, or None if
    disabled / failing. Never raises — falls back to None.
    """
    s = get_settings()
    if (s.pharmcat_mode or "disabled").lower() == "disabled":
        return None
    with tempfile.TemporaryDirectory(prefix="metnav_pharmcat_") as tmp:
        out_dir = Path(tmp)
        # Preprocess: merge patient calls into PharmCAT's positions
        # template so every required position is present.
        runnable_vcf = vcf_path
        if s.pharmcat_preprocess and s.pharmcat_positions and Path(s.pharmcat_positions).exists():
            try:
                preprocessed = out_dir / "preprocessed.vcf"
                total, matched = preprocess_vcf_for_pharmcat(
                    vcf_path, Path(s.pharmcat_positions), preprocessed
                )
                logger.info(
                    "PharmCAT preprocessor: matched %d / %d positions from %s",
                    matched, total, vcf_path.name,
                )
                runnable_vcf = preprocessed
            except Exception as e:
                logger.warning("PharmCAT preprocessing failed: %s — falling back to raw VCF", e)
        elif s.pharmcat_preprocess:
            logger.warning(
                "PHARMCAT_PREPROCESS=true but PHARMCAT_POSITIONS not set or file missing — "
                "skipping preprocessing. Real lab VCFs will likely yield 'No Result'."
            )

        cmd = _pharmcat_command(runnable_vcf, out_dir)
        if not cmd:
            return None
        logger.info("Invoking PharmCAT: %s", " ".join(cmd))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.warning("PharmCAT invocation failed: %s", e)
            return None
        if r.returncode != 0:
            logger.warning("PharmCAT exited %d. stderr: %s", r.returncode, r.stderr[:1000])
            return None
        candidates = list(out_dir.glob("*.report.json"))
        if not candidates:
            logger.warning("PharmCAT produced no report.json under %s", out_dir)
            return None
        try:
            with open(candidates[0], "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as e:
            logger.warning("Could not parse PharmCAT report: %s", e)
            return None


def _drug_names(drugs: object) -> list[str]:
    """Extract a flat list of drug name strings from PharmCAT's
    ``relatedDrugs`` (list of {name, id} dicts) or any other shape we
    might receive.
    """
    if not drugs:
        return []
    out: list[str] = []
    for d in drugs:
        if isinstance(d, dict):
            name = d.get("name") or d.get("drugName")
            if name:
                out.append(str(name))
        elif isinstance(d, str):
            out.append(d)
    return out


def parse_pharmcat_report(report: dict) -> list[dict]:
    """Translate the PharmCAT JSON report into our finding shape.

    PharmCAT v3.x report layout::

        {
          "genes": {
            "CYP2C9": {
              "geneSymbol": "CYP2C9",
              "recommendationDiplotypes": [
                {"label": "*1/*1",
                 "phenotypes": ["Normal Metabolizer"],
                 "activityScore": "2.0",
                 "allele1": {...}, "allele2": {...}}
              ],
              "sourceDiplotypes": [...],     # the matcher's top hit(s)
              "relatedDrugs": [{"name": "warfarin", "id": "PA..."}, ...],
              ...
            }, ...
          },
          ...
        }
    """
    findings: list[dict] = []
    genes_block = report.get("genes") or {}
    # Older versions wrapped in {"CPIC": {...}} — tolerate it.
    if isinstance(genes_block, dict) and "CPIC" in genes_block and isinstance(genes_block["CPIC"], dict):
        genes_block = genes_block["CPIC"]

    if isinstance(genes_block, dict):
        items = list(genes_block.items())
    elif isinstance(genes_block, list):
        items = [((g.get("geneSymbol") or g.get("gene")), g) for g in genes_block if isinstance(g, dict)]
    else:
        items = []

    for gene_name, payload in items:
        if not gene_name or gene_name not in GENES_OF_INTEREST:
            continue
        if not isinstance(payload, dict):
            continue

        # PharmCAT exposes both `sourceDiplotypes` (raw matcher hits)
        # and `recommendationDiplotypes` (what the reporter uses).
        # Prefer the recommendation, fall back to source.
        diplo_obj: dict | None = None
        for key in ("recommendationDiplotypes", "sourceDiplotypes"):
            arr = payload.get(key)
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                diplo_obj = arr[0]
                break

        diplotype = None
        phenotype = None
        activity = None
        if diplo_obj:
            diplotype = diplo_obj.get("label") or diplo_obj.get("name")
            phenos = diplo_obj.get("phenotypes")
            if isinstance(phenos, list) and phenos:
                phenotype = str(phenos[0])
            elif isinstance(payload.get("phenotypes"), list) and payload["phenotypes"]:
                phenotype = str(payload["phenotypes"][0])
            try:
                activity = float(diplo_obj.get("activityScore"))
            except (TypeError, ValueError):
                activity = None

        drugs = _drug_names(payload.get("relatedDrugs"))
        gene_def = STAR_ALLELE_GENES.get(gene_name)
        findings.append({
            "gene": gene_name,
            "diplotype": diplotype,
            "phenotype": phenotype or "Indeterminate",
            "activity_score": activity,
            "affected_drugs": drugs or (list(gene_def.affected_drugs) if gene_def else []),
            "drug_implications": _drug_implications_for(gene_def, phenotype or "") if gene_def else [],
            "interpretation": gene_def.description if gene_def else None,
            "source": "pharmcat",
        })
    return findings


# ---------------------------------------------------------------------------
# Top-level processor
# ---------------------------------------------------------------------------

def process_vcf(vcf_path: Path) -> dict:
    """Run both tracks and produce a finding list ready for persistence.

    Returns:
        {
          "findings": [ {pharmacogenomics finding}, ... ],
          "pharmcat_used": bool,
          "summary": str,
          "rsids_observed": int,
          "rsids_total": int,
        }
    """
    pharmcat_report = run_pharmcat(vcf_path)
    pharmcat_findings: list[dict] = []
    if pharmcat_report:
        pharmcat_findings = parse_pharmcat_report(pharmcat_report)

    # Single-SNP findings — always run
    genotypes = parse_genotypes(vcf_path, ALL_RSIDS)
    snp_findings: list[dict] = []
    for rsid_low, call in genotypes.items():
        variant = SNP_BY_RSID.get(rsid_low) or SNP_BY_RSID.get(rsid_low.lower())
        if variant and call.get("genotype"):
            snp_findings.append(_snp_finding(variant, call))

    # Simplified star-allele calling ONLY for genes PharmCAT didn't already cover.
    pharmcat_genes = {f["gene"] for f in pharmcat_findings}
    star_findings: list[dict] = []
    for gene in STAR_ALLELE_GENES.values():
        if gene.gene in pharmcat_genes:
            continue
        finding = _call_simplified_diplotype(gene, genotypes)
        if finding:
            star_findings.append(finding)

    findings = pharmcat_findings + star_findings + snp_findings
    summary = (
        f"{'PharmCAT + ' if pharmcat_findings else ''}simplified PGx caller produced "
        f"{len(findings)} gene findings across {len(GENES_OF_INTEREST)} target genes "
        f"({len(genotypes)} of {len(ALL_RSIDS)} target rsIDs observed in the VCF)."
    )
    return {
        "findings": findings,
        "pharmcat_used": bool(pharmcat_findings),
        "summary": summary,
        "rsids_observed": len(genotypes),
        "rsids_total": len(ALL_RSIDS),
    }


# ---------------------------------------------------------------------------
# Persistence — translate findings into Observation rows
# ---------------------------------------------------------------------------

def findings_to_observation_payloads(
    findings: list[dict], observed_on: date | None = None, source_label: str = "vcf"
) -> list[dict]:
    """Map findings into the shape consumed by Observation(...)."""
    from app.models.observations import ObservationCategory
    observed_on = observed_on or date.today()
    out: list[dict] = []
    for f in findings:
        metrics = {k: v for k, v in f.items() if k != "category"}
        out.append({
            "category": ObservationCategory.pharmacogenomics,
            "observed_on": observed_on,
            "source": f.get("source") or source_label,
            "confidence": 0.95 if f.get("source") == "pharmcat" else 0.85,
            "metrics": metrics,
        })
    return out


# ---------------------------------------------------------------------------
# Bridge: PGx findings → Module 2 ML response-class flags
#
# `process_vcf` writes findings to the `pharmacogenomics` category. The
# Module 2 PatientProfile (see ml/profile.py) reads `glp1_response_class`
# and `metformin_response_class` from the `genomic` category. Without a
# bridge the ML intervention-response model never sees the PGx signal.
#
# This module derives the two response-class flags from the same findings
# and emits ONE `genomic` observation tagged source="vcf-derived" so a
# re-upload can cleanly delete and replace only the derived row, leaving
# any externally-loaded PRS observations untouched.
#
# Genes covered:
#   - GLP1R rs6923761 (Gly168Ser)        → glp1_response_class
#   - SLC22A1 rs628031 (OCT1 Met408Val)  → metformin_response_class (worst)
#   - SLC22A1 rs622342 (intronic)        → metformin_response_class (worst)
#
# SLC47A1 (MATE1, rs2289669) is intentionally excluded — its "risk allele"
# is associated with BETTER metformin response (slower hepatic efflux),
# not worse, so it doesn't belong in a "poor responder" mapping.
# ---------------------------------------------------------------------------


def _glp1_class_from_finding(finding: dict) -> str | None:
    """Map a GLP1R SNP finding → glp1_response_class for Module 2.

    Risk allele count (rs6923761 Ser168):
        2 → "poor"          (altered receptor signaling)
        1 → "intermediate"
        0 → None            (normal; emit nothing, ML default is "normal")
    """
    if finding.get("gene") != "GLP1R":
        return None
    count = finding.get("risk_allele_count")
    if count == 2:
        return "poor"
    if count == 1:
        return "intermediate"
    return None


def _metformin_class_from_findings(findings: list[dict]) -> str | None:
    """Combine SLC22A1 variants → metformin_response_class.

    Take the worst of rs628031 and rs622342: if either has 2 risk alleles
    the patient is "poor"; if either has 1 they're "intermediate"; else
    no class (normal).
    """
    worst = 0  # 0 normal, 1 intermediate, 2 poor
    for f in findings:
        if f.get("gene") != "SLC22A1":
            continue
        count = f.get("risk_allele_count")
        if isinstance(count, int) and count > worst:
            worst = count
    if worst == 2:
        return "poor"
    if worst == 1:
        return "intermediate"
    return None


def derive_response_classes(findings: list[dict]) -> dict[str, str]:
    """Translate PGx findings → ML response-class flags (empty if none).

    Output keys map directly to Module 2's PatientProfile metric keys:
    ``glp1_response_class`` and ``metformin_response_class``. Values are
    one of ``"poor" | "intermediate"``; "normal" is implicit (omitted) so
    the ML defaults handle it without us writing a zero-information row.
    """
    out: dict[str, str] = {}
    for f in findings:
        cls = _glp1_class_from_finding(f)
        if cls:
            out["glp1_response_class"] = cls
            break  # one GLP1R finding expected per patient
    met_cls = _metformin_class_from_findings(findings)
    if met_cls:
        out["metformin_response_class"] = met_cls
    return out


def derive_genomic_observation_payload(
    findings: list[dict], observed_on: date | None = None
) -> dict | None:
    """Build a `genomic` Observation payload from PGx findings, or None.

    Returns None when no actionable response-class data is derivable —
    callers should skip persistence in that case rather than write an
    empty row.
    """
    from app.models.observations import ObservationCategory

    metrics = derive_response_classes(findings)
    if not metrics:
        return None
    return {
        "category": ObservationCategory.genomic,
        "observed_on": observed_on or date.today(),
        "source": "vcf-derived",
        # Less certain than a curated PRS panel; high enough to be used.
        "confidence": 0.7,
        "metrics": metrics,
    }
