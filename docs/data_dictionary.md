# Data dictionary

## Original measurement columns

| Column | Meaning used by the original code | Unit |
|---|---|---|
| `LL(m)` | Liquid/main-channel width w_l | m |
| `LG(m)` | Gas-inlet/branch width w_g | m |
| `V(pa·s)` | Liquid dynamic viscosity mu | Pa s |
| `ST(N/m)` | Surface tension sigma | N/m |
| `QL(ml/min)` | Liquid volume flow rate Q_l | mL/min |
| `QG(ml/min)` | Gas volume flow rate Q_g | mL/min |
| `LG(um)` | Gas-bubble length L_g | micrometres |
| `LL(um)` | Liquid-slug length L_l | micrometres |
| `type` | Supplied YES/NO circulation label | categorical |

## Feature construction

The original code assumes effective channel depth h=1 mm and liquid density
rho=1000 kg/m^3. Convert flow rates to m^3/s and measured lengths to metres.
Nominal definitions are U_l=Q_l/(w_l h), U_g=Q_g/(w_g h),
Re=rho U_l w_l/mu, Ca=mu U_l/sigma, lambda=w_g/w_l,
phi=Q_g/Q_l and chi=U_g/U_l. `logRe`, `logCa`, `logLam`, `logPhi`,
`logChi` are base-10 logs and are the five fitted model inputs. We is calculated
but excluded from the fitted input list.

Dimensionless targets are Ll_star=L_l/w_l, Lg_star=L_g/w_l and
Lsum_star=Ll_star+Lg_star. Their fitted targets use natural logarithms.
The original code adds EPS=1e-12 to selected denominators and log arguments;
`src/taylor_flow_ml/features.py` preserves this implementation exactly.

`group_id` combines w_l, w_g, mu and sigma. It is used by the holdout split and
group-aware cross-validation. `type=YES` is encoded as `y_circulation=1`, with
NO encoded as zero. Original labels have not been reassigned.

## Metadata files

- `vof_image_manifest.csv`: 596 image paths, paired-case IDs, original names,
  inferred parameters, SHA-256 checksums and file sizes.
- `vof_case_index.csv`: 298 original cases, each linking one phase-fraction
  image and one pathline image.
- `image_directory_mapping.csv`: six original family/width directories and
  their standardized directory prefixes.
- `models/model_registry.csv`: 24 model paths, original labels, target
  transformations and checksums.

Blank inferred-parameter cells mean that the corresponding parameter was not
assigned from that filename. They do not represent zero. Ratio orientation is
explicitly unverified. Family labels do not encode a fully specified geometry.
