"""Generate a synthetic VCF covering the 10 metabolic-syndrome target genes.

Run: python _smoke/make_vcf.py > _smoke/demo.vcf

The mock VCF gives Marcus Bauer a profile relevant to a GLP-1 candidate:
- heterozygous T2D risk (TCF7L2 CT, KCNJ11 CT)
- Ala12 PPARG carrier (TZD-responsive)
- altered GLP1R (AG)
- reduced metformin uptake (SLC22A1 Met408 AA)
- improved metformin response (SLC47A1 AA)
- CYP2C9 *1/*2 (intermediate)
- CYP2C19 *1/*17 (rapid)
- SLCO1B1 *1/*5 (decreased function — statin caution)
- ABCC8 heterozygous
"""
import sys
sys.path.insert(0, ".")

from app.ml.genomics_variants import (
    SNP_VARIANTS, STAR_ALLELE_GENES
)

# Patient-specific genotypes: for each variant, choose how many alt alleles (0/1/2).
SCENARIO = {
    # Star-allele variants
    "rs1799853": 1,   # CYP2C9*2  → *1/*2
    "rs1057910": 0,   # CYP2C9*3  → none
    "rs4244285": 0,   # CYP2C19*2 → none
    "rs4986893": 0,   # CYP2C19*3 → none
    "rs12248560": 1,  # CYP2C19*17 → *1/*17
    "rs4149056": 1,   # SLCO1B1*5 → *1/*5
    # Single-SNP risk variants
    "rs7903146": 1,   # TCF7L2 CT (one risk allele)
    "rs5219": 1,      # KCNJ11 CT
    "rs1801282": 1,   # PPARG CG (Pro/Ala carrier)
    "rs6923761": 1,   # GLP1R AG
    "rs628031": 2,    # SLC22A1 AA (Met408/Met408 — reduced metformin uptake)
    "rs622342": 1,    # SLC22A1 AC
    "rs2289669": 2,   # SLC47A1 AA (best metformin response)
    "rs757110": 1,    # ABCC8 AC
}

VARIANTS = []
for sv in SNP_VARIANTS:
    VARIANTS.append((sv.rsid, sv.chrom, sv.position, sv.ref, sv.alt))
for gene in STAR_ALLELE_GENES.values():
    for v in gene.variants:
        VARIANTS.append((v.rsid, v.chrom, v.position, v.ref, v.alt))

# Sort by chromosome (string sort is fine here) then position
def chrom_sort(c):
    try:
        return (0, int(c))
    except ValueError:
        return (1, c)

VARIANTS.sort(key=lambda r: (chrom_sort(r[1]), r[2]))

print("##fileformat=VCFv4.2")
print("##reference=GRCh38")
print('##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">')
print('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
print("##source=metnav-demo")
print("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE01")
seen = set()
for rsid, chrom, pos, ref, alt in VARIANTS:
    if rsid in seen:
        continue
    seen.add(rsid)
    n_alt = SCENARIO.get(rsid, 0)
    gt = {0: "0/0", 1: "0/1", 2: "1/1"}[n_alt]
    print(f"{chrom}\t{pos}\t{rsid}\t{ref}\t{alt}\t99\tPASS\tGENE=.\tGT\t{gt}")
