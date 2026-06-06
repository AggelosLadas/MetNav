# Pharmacogenomics — VCF upload & PharmCAT integration

MetNav supports per-patient VCF upload. Findings are persisted as
`pharmacogenomics` observations (one per gene) and surfaced on the
patient detail page.

## What gets called

The processor runs two tracks in parallel and merges the result:

### Track 1 — PharmCAT (optional, recommended)

When [PharmCAT](https://github.com/PharmGKB/PharmCAT) is configured, we
invoke it as a subprocess. PharmCAT is the source of truth for
CPIC-genotyped star-allele genes — at minimum **CYP2C9**, **CYP2C19**,
**SLCO1B1** (which are in the user's list). PharmCAT also handles the
full haplotype phasing and complex diplotype calls that the simplified
fallback can't.

Configure via env:

```
PHARMCAT_MODE=jar
PHARMCAT_JAR=/path/to/tools/pharmcat-3.2.0-all.jar
PHARMCAT_JAVA=/path/to/tools/jdk-21.0.11+10/bin/java   # optional; default "java"
# or
PHARMCAT_MODE=docker
PHARMCAT_DOCKER_IMAGE=pgkb/pharmcat:latest
```

`jar` mode needs Java 17+. `docker` mode just needs Docker on the host.
Use forward slashes in `.env` paths on Windows.

### Portable install used in this repo (Windows, no admin)

```powershell
$tools = "C:\path\to\tools"
New-Item -ItemType Directory -Force $tools | Out-Null

# Java 21 (Temurin) — portable extract
$url = "https://api.adoptium.net/v3/binary/latest/21/ga/windows/x64/jdk/hotspot/normal/eclipse?project=jdk"
Invoke-WebRequest -Uri $url -OutFile "$tools\temurin-21.zip" -UseBasicParsing
Expand-Archive "$tools\temurin-21.zip" -DestinationPath $tools -Force
Remove-Item "$tools\temurin-21.zip"

# PharmCAT JAR (latest GitHub release)
$release = Invoke-RestMethod "https://api.github.com/repos/PharmGKB/PharmCAT/releases/latest"
$asset = $release.assets | Where-Object { $_.name -like "pharmcat-*-all.jar" } | Select-Object -First 1
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile (Join-Path $tools $asset.name) -UseBasicParsing
```

Verified PharmCAT 3.2.0 + Temurin 21.0.11 produces real diplotypes (e.g.
CYP2C9 \*1/\*1 → Normal Metabolizer) in ~4 s per run.

### Track 2 — Direct SNP lookup (always runs)

A pure-Python VCF reader scans for the rsIDs in
`backend/app/ml/genomics_variants.py` and produces findings for the
seven metabolic-syndrome single-SNP genes that PharmCAT doesn't cover:

| Gene | rsIDs | Trait |
|------|-------|-------|
| TCF7L2 | rs7903146 | T2D risk; sulfonylurea responsiveness |
| KCNJ11 | rs5219 | β-cell K-ATP channel (E23K) |
| PPARG | rs1801282 | Insulin sensitivity (Pro12Ala) |
| GLP1R | rs6923761 | GLP-1 receptor (Gly168Ser) |
| SLC22A1 | rs628031, rs622342 | Metformin uptake (OCT1) |
| SLC47A1 | rs2289669 | Metformin efflux (MATE1) |
| ABCC8 | rs757110 | Sulfonylurea receptor (SUR1) |

When PharmCAT is **disabled**, a simplified star-allele caller also runs
for **CYP2C9** (rs1799853, rs1057910), **CYP2C19** (rs4244285,
rs4986893, rs12248560), **SLCO1B1** (rs4149056) — covered explicitly
with phenotype + activity-score maps in the variant catalog. This is
labeled `source: "snp-lookup"` in the UI to distinguish from
`source: "pharmcat"` findings.

## API

`POST /api/patients/{id}/genomics/vcf`
multipart-form `file` field, accepts `.vcf` and `.vcf.gz`. Removes any
prior pharmacogenomics observations for the patient, runs both tracks,
persists findings. Returns:

```json
{
  "document_id": 3,
  "status": "extracted",
  "summary": "...",
  "pharmcat_used": false,
  "findings_added": 10,
  "rsids_observed": 14,
  "rsids_total": 14,
  "pharmcat_mode": "disabled"
}
```

`GET /api/patients/{id}/genomics/report`
returns the latest finding per gene with diplotype/genotype, phenotype,
activity score, affected drugs, and clinical implications.

## UI

Patient detail page has:

* **Genome (VCF) upload** card on the right column (sits below
  Documents).
* **Pharmacogenomics** table below the category cards. Phenotypes are
  color-coded: red for poor metabolizer / homozygous risk, amber for
  intermediate / decreased function, purple for rapid / ultra-rapid,
  emerald for normal / reference.

## VCF preprocessing (built in)

PharmCAT requires every position in its catalog (~1200 positions) to
appear in the input VCF — missing positions cause it to report
`Unknown/Unknown` ("No Result"). Real lab VCFs only contain variant
sites, so a "fill missing positions with reference-homozygous"
preprocessor is required.

MetNav ships a pure-Python preprocessor that does exactly this. On every
VCF upload, when `PHARMCAT_PREPROCESS=true`:

1. The patient's calls are indexed by `(chrom, pos)` with chromosome
   names normalized to PharmCAT's `chrN` convention (`1` → `chr1`,
   `MT` → `chrM`).
2. We stream PharmCAT's positions template (`pharmcat_positions_X.Y.Z.vcf`)
   line by line. For each position:
   * If the patient has a call at the same `chrom`/`pos`/`REF`, the
     patient's GT is remapped to PharmCAT's ALT-allele indexing and
     written through (handles multi-allelic positions correctly).
   * Otherwise we emit `GT 0/0` (reference homozygous).
3. The resulting VCF is passed to PharmCAT.

The patient's *original* VCF is still parsed by the direct-SNP track in
parallel, so the seven metabolic-syndrome single-SNP genes are also
covered regardless of PharmCAT's reach.

Configure:

```
PHARMCAT_PREPROCESS=true                # default; set to false to skip
PHARMCAT_POSITIONS=/path/to/tools/pharmcat_positions_3.2.0.vcf
```

Download the positions file once (matching your PharmCAT JAR version):

```powershell
$release = Invoke-RestMethod "https://api.github.com/repos/PharmGKB/PharmCAT/releases/latest"
$pos = $release.assets | Where-Object { $_.name -like "pharmcat_positions_*.vcf" -and $_.name -notlike "*uniallelic*" } | Select-Object -First 1
Invoke-WebRequest -Uri $pos.browser_download_url -OutFile (Join-Path $tools $pos.name) -UseBasicParsing
```

### Calling caveats

PharmCAT 3.x is strict about ambiguous evidence. A sparsely-populated
VCF (e.g. only a few variant sites carried over from a panel test) may
still produce `Unknown/Unknown` for complex genes like CYP2C19 *17 or
CYP2D6 even after preprocessing — the matcher needs supporting
positions to disambiguate. For comprehensive WGS / WES VCFs this is a
non-issue. CYP2C9, SLCO1B1, and most other CPIC genes call cleanly with
even partial coverage.

## Smoke test

A synthetic VCF generator lives at
`backend/_smoke/make_vcf.py` and produces a 14-variant file covering
every rsID in the catalog. Verified live: uploading the 14-variant
synthetic VCF with `PHARMCAT_PREPROCESS=true` produces real PharmCAT
diplotypes for CYP2C9 (\*1/\*2 Intermediate Metabolizer) and SLCO1B1
(\*1/\*1 Normal Function), plus all seven metabolic-syndrome single-SNP
findings from the direct-lookup track.
