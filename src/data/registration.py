"""Recalage rigide T1 → T2 (SimpleITK, information mutuelle de Mattes).

Dans IXI, la T1 (coupes sagittales) et la T2 (coupes axiales) sont acquises séparément :
il faut amener la T1 dans la grille de la T2 avant de former des paires pour Pix2Pix.
La T2 sert d'espace de référence (image fixe) car ses coupes axiales sont natives.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk

OUTSIDE = -1e6  # valeur sentinelle des voxels T2 non couverts par la T1


@dataclass
class RegistrationResult:
    t1_in_t2: sitk.Image          # T1 rééchantillonnée dans la grille de la T2
    t1_header: sitk.Image         # T1 placée par les seuls en-têtes (avant recalage), pour le contrôle visuel
    t2: sitk.Image                # T2 (image fixe), inchangée
    metric: float                 # valeur finale de l'information mutuelle (plus négatif = mieux)
    init_metric: float            # même métrique avant optimisation (position des en-têtes)
    params: tuple                 # 3 rotations (rad) + 3 translations (mm)
    iterations: int
    stop: str


def _read(path: Path) -> sitk.Image:
    return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)


def register_t1_to_t2(
    t1_path: Path,
    t2_path: Path,
    sampling: float = 0.05,
    seed: int = 42,
    threads: int | None = None,
) -> RegistrationResult:
    """Recalage rigide 6 degrés de liberté, multi-résolution (×4, ×2, ×1).

    Initialisation : position donnée par les en-têtes NIfTI (repère scanner commun),
    les deux séquences étant acquises dans la même session.
    """
    if threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    fixed, moving = _read(t2_path), _read(t1_path)

    # Le centre de rotation est placé au centre de la T2 ; translation initiale nulle
    # (on fait confiance au repère scanner des en-têtes).
    init = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    init = sitk.Euler3DTransform(init)
    init.SetTranslation((0.0, 0.0, 0.0))

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(sampling, seed)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=300, relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetInitialTransform(init, inPlace=False)

    init_metric = reg.MetricEvaluate(fixed, moving)
    transform = reg.Execute(fixed, moving)

    # Valeur hors champ de vue de la T1 = OUTSIDE, pour pouvoir écarter ces voxels ensuite
    t1_in_t2 = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, OUTSIDE, sitk.sitkFloat32)
    t1_header = sitk.Resample(moving, fixed, init, sitk.sitkLinear, OUTSIDE, sitk.sitkFloat32)
    final = transform.GetNthTransform(0) if isinstance(transform, sitk.CompositeTransform) else transform
    return RegistrationResult(
        t1_in_t2=t1_in_t2,
        t1_header=t1_header,
        t2=fixed,
        metric=float(reg.GetMetricValue()),
        init_metric=float(init_metric),
        params=tuple(float(p) for p in final.GetParameters()),
        iterations=int(reg.GetOptimizerIteration()),
        stop=reg.GetOptimizerStopConditionDescription(),
    )


def to_ras_arrays(result: RegistrationResult, t2_path: Path) -> dict[str, np.ndarray]:
    """Volumes recalés en tableaux numpy orientés RAS (axe 2 = axial).

    La T1 recalée partage la grille de voxels de la T2 : on lui applique donc l'affine
    NIfTI de la T2, puis la même réorientation canonique que `load_slice` (app).
    Retourne t1, t2, t1_header (avant recalage), coverage (voxels couverts par la T1) et dz (mm).
    """
    import nibabel as nib

    t2_nii = nib.load(str(t2_path))
    affine = t2_nii.affine

    def ras(img: sitk.Image) -> np.ndarray:
        arr = np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))  # (z,y,x) → (i,j,k)
        return np.asarray(nib.as_closest_canonical(nib.Nifti1Image(arr, affine)).dataobj, dtype=np.float32)

    t1, t1_header, t2 = ras(result.t1_in_t2), ras(result.t1_header), ras(result.t2)
    coverage = t1 > OUTSIDE / 2
    t1[~coverage] = 0.0
    t1_header[t1_header <= OUTSIDE / 2] = 0.0
    dz = float(nib.as_closest_canonical(t2_nii).header.get_zooms()[2])  # épaisseur de coupe axiale (mm)
    return {"t1": t1, "t2": t2, "t1_header": t1_header, "coverage": coverage, "dz": dz}
