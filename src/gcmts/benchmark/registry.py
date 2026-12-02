"""Method registry with provenance, interface and ambiguity metadata.

Every method that can appear in a protocol cell is registered here exactly once.
The registry is the executable counterpart of ``PROVENANCE.md``: a row records
the declared provenance, the actual implementation provenance, the returned
object/ambiguity class, the native metric and the forward/abduction interface.
The runner refuses to build a method that is not in this table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from gcmts.benchmark.suites import SuiteSpec
from gcmts.causal_representation_learning.methods import (
    APPEX,
    CDHM,
    CEGEN,
    CITRISImage,
    CITRISNF,
    CtrlNS,
    CaDRe,
    CaRiNG,
    DAGVAE,
    DCL,
    DiffCausalDiscovery,
    GCIM,
    GradientFlowSDE,
    HasanSDE,
    IDOL,
    IVAEOfficial,
    iCITRISImage,
    iSSM,
    LatentSDEWang,
    LEAPOfficial,
    MOSAICOfficial,
    NCTRLOfficial,
    RegimeSSM,
    SlowVAE,
    SNICA,
    TDRLOfficial,
    UDA,
)
from gcmts.effect_estimation.methods import (
    CITEVAE,
    CTVN,
    CaTSG,
    CaTSGGraph,
    CausalTransformer,
    CEPAE,
    CRN,
    ChronosZeroShot,
    EDTS,
    FedCausalDiff,
    GANITE,
    LCD,
    PatchTST,
    PFDBDCM,
    TNCMVAE,
    VGANCHG,
    WuIPTW,
    chronos_available,
)

__all__ = [
    "MethodRecord",
    "METHODS",
    "get_method",
    "method_names",
    "methods_for_cell",
    "registry_rows",
]


@dataclass(frozen=True)
class MethodRecord:
    """Executable metadata for one benchmark method."""

    name: str
    family: str
    cells: tuple[str, ...]
    factory: Callable[[SuiteSpec, str], Any]
    declared_provenance: str
    implementation_provenance: str
    role: str
    interface: str
    ambiguity_class: str
    native_metrics: tuple[str, ...]
    source: str
    notes: str = ""
    available: Callable[[], bool] = lambda: True

    @property
    def available_now(self) -> bool:
        try:
            return bool(self.available())
        except Exception:
            return False


def _u_dim(spec: SuiteSpec, cell: str) -> int:
    return spec.n_regimes if cell == "C1-obs" else 0


def _image(spec: SuiteSpec) -> tuple[int, int, int] | None:
    return spec.image_shape


def _crl_iVAE(spec: SuiteSpec, cell: str) -> Any:
    return IVAEOfficial(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        u_dim=_u_dim(spec, cell),
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_LEAP(spec: SuiteSpec, cell: str) -> Any:
    return LEAPOfficial(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        max_lag=1,
        u_dim=_u_dim(spec, cell),
        length=spec.horizon,
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_TDRL(spec: SuiteSpec, cell: str) -> Any:
    d = spec.latent_dim
    fix = max(1, d // 3)
    dyn = max(1, d // 3)
    obs = max(1, d - fix - dyn)
    return TDRLOfficial(
        observed_dim=spec.observed_dim,
        latent_fix_dim=fix,
        latent_dyn_dim=dyn,
        latent_obs_dim=obs,
        u_dim=_u_dim(spec, cell),
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_NCTRL(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return NCTRLOfficial(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_regimes=max(spec.n_regimes, 2),
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_ctrlns(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CtrlNS(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_regimes=max(spec.n_regimes, 2),
        image_shape=_image(spec),
    )


def _crl_uda(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return UDA(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_domains=max(spec.n_regimes, 2),
        image_shape=_image(spec),
    )


def _crl_cdhm(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CDHM(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_regimes=max(spec.n_regimes, 2),
        n_labels=max(spec.n_regimes, 0),
        image_shape=_image(spec),
    )


def _crl_regime(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return RegimeSSM(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_regimes=max(spec.n_regimes, 2),
        image_shape=_image(spec),
    )


def _crl_gcim(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return GCIM(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_domains=max(spec.n_regimes, 2),
        n_descriptors=2 * spec.latent_dim + 1,
        image_shape=_image(spec),
    )


def _crl_dag(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return DAGVAE(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _crl_dcl(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return DCL(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _crl_snica(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return SNICA(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _crl_caring(spec: SuiteSpec, cell: str) -> Any:
    del cell
    lag_dim = spec.observed_dim * 2 if spec.observed_dim < spec.latent_dim else 0
    return CaRiNG(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        lag_dim=lag_dim,
        image_shape=_image(spec),
    )


def _crl_idol(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return IDOL(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _crl_diff(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return DiffCausalDiscovery(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _crl_mosaic(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return MOSAICOfficial(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        u_dim=max(spec.n_regimes, 0),
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_cadre(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CaDRe(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        u_dim=max(spec.n_regimes, 0),
        image_shape=_image(spec),
        obs_noise=1.0,
    )


def _crl_appex(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return APPEX(observed_dim=spec.observed_dim)


def _crl_gradient(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return GradientFlowSDE(observed_dim=spec.observed_dim)


def _crl_hasan(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return HasanSDE(observed_dim=spec.observed_dim, latent_dim=spec.latent_dim)


def _crl_latent_wang(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return LatentSDEWang(observed_dim=spec.observed_dim, latent_dim=spec.latent_dim)


def _crl_cegen(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CEGEN(observed_dim=spec.observed_dim)


def _crl_citris(spec: SuiteSpec, cell: str) -> Any:
    del cell
    image = _image(spec)
    if image is None:
        raise ValueError("CITRIS requires an image suite.")
    return CITRISImage(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_vars=spec.n_targets or spec.latent_dim,
        image_shape=image,
    )


def _crl_icitris(spec: SuiteSpec, cell: str) -> Any:
    del cell
    image = _image(spec)
    if image is None:
        raise ValueError("iCITRIS requires an image suite.")
    return iCITRISImage(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_vars=spec.n_targets or spec.latent_dim,
        image_shape=image,
    )


def _crl_citris_nf(spec: SuiteSpec, cell: str) -> Any:
    del cell
    image = _image(spec)
    if image is None:
        raise ValueError("CITRIS-NF requires an image suite.")
    return CITRISNF(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_targets=spec.n_targets or spec.latent_dim,
        image_shape=image,
    )


def _crl_issm(spec: SuiteSpec, cell: str) -> Any:
    del cell
    image = _image(spec)
    if image is None:
        raise ValueError("iSSM requires an image suite.")
    return iSSM(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        n_targets=spec.n_targets or spec.latent_dim,
        image_shape=image,
    )


def _crl_slowvae(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return SlowVAE(
        observed_dim=spec.observed_dim,
        latent_dim=spec.latent_dim,
        image_shape=_image(spec),
    )


def _ctee_ganite(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return GANITE(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        noise_dim=max(spec.latent_dim, 3),
    )


def _ctee_wu(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return WuIPTW(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
    )


def _ctee_crn(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CRN(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
        horizon=spec.horizon,
    )


def _ctee_transformer(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CausalTransformer(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
    )


def _ctee_edts(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return EDTS(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
        horizon=spec.horizon,
    )


def _ctee_cepae(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CEPAE(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
    )


def _ctee_cite(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CITEVAE(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
    )


def _ctee_ctvn(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CTVN(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
    )


def _ctee_ctvn_graph(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CTVN(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
        graph_conditioned=True,
    )


def _ctee_catsg(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CaTSG(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
        n_steps=8,
    )


def _ctee_catsg_graph(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return CaTSGGraph(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
        n_steps=8,
    )


def _ctee_fed(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return FedCausalDiff(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
        n_steps=8,
    )


def _ctee_pfd(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return PFDBDCM(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
        n_steps=8,
    )


def _ctee_vgan(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return VGANCHG(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        max_len=spec.horizon,
    )


def _ctee_tncm(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return TNCMVAE(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
    )


def _ctee_lcd(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return LCD(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        latent_dim=max(spec.latent_dim, 4),
        n_steps=8,
    )


def _obs_patchtst(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return PatchTST(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
    )


def _obs_chronos(spec: SuiteSpec, cell: str) -> Any:
    del cell
    return ChronosZeroShot(
        observed_dim=spec.observed_dim,
        treatment_dim=spec.treatment_dim,
        horizon=spec.horizon,
        allow_fallback=False,
    )


METHODS: dict[str, MethodRecord] = {
    # --- C1-obs ---------------------------------------------------------
    "LEAP": MethodRecord(
        "LEAP", "crl", ("C1-obs", "C1-hid", "C6"),
        _crl_LEAP, "off", "off", "method", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "https://github.com/weiranyao/LEAP (vendored)",
        "official adapter; u observed in C1-obs and withheld in C1-hid/C6",
    ),
    "TDRL": MethodRecord(
        "TDRL", "crl", ("C1-obs", "C1-hid", "C6"),
        _crl_TDRL, "off", "off", "method", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "https://github.com/yao-ml/TDRL (vendored)",
        "official adapter; u observed in C1-obs and withheld in C1-hid/C6",
    ),
    "iVAE": MethodRecord(
        "iVAE", "crl", ("C1-obs", "C6"),
        _crl_iVAE, "off", "off", "method", "encode/decode/transition",
        "permutation + linear demixing", ("mcc", "r2_diag", "dci"),
        "https://github.com/ilkhem/iVAE (vendored)",
        "official adapter; auxiliary regime u observed",
    ),
    "CDHM": MethodRecord(
        "CDHM", "crl", ("C1-obs",),
        _crl_cdhm, "ad", "ad", "diagnostic", "encode/decode/transition",
        "unknown", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation",
        "diagnostic row; excluded from M and the model confidence set",
    ),
    # --- C1-hid ---------------------------------------------------------
    "NCTRL": MethodRecord(
        "NCTRL", "crl", ("C1-hid", "C6"),
        _crl_NCTRL, "off", "off", "method", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "https://github.com/xiangchensong/nctrl (vendored)",
        "official adapter; regime hidden",
    ),
    "CtrlNS": MethodRecord(
        "CtrlNS", "crl", ("C1-hid",),
        _crl_ctrlns, "off", "ad", "method", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    "UDA": MethodRecord(
        "UDA", "crl", ("C1-hid",),
        _crl_uda, "ad", "ad", "method", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation", "unknown-domain HMM",
    ),
    "Regime-SSM": MethodRecord(
        "Regime-SSM", "crl", ("C1-hid",),
        _crl_regime, "ad", "ad", "diagnostic", "encode/decode/transition",
        "unknown", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation", "diagnostic row",
    ),
    "GCIM": MethodRecord(
        "GCIM", "crl", ("C1-hid",),
        _crl_gcim, "ad", "ad", "diagnostic", "encode/decode/transition",
        "unknown", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation", "diagnostic row; descriptor condition recorded",
    ),
    "DAG-VAE": MethodRecord(
        "DAG-VAE", "crl", ("C1-hid",),
        _crl_dag, "ad", "ad", "diagnostic", "encode/decode/transition",
        "permutation + component-wise invertible", ("mcc", "r2_diag", "dci"),
        "paper-faithful implementation", "diagnostic row",
    ),
    # --- C2 -------------------------------------------------------------
    "DCL": MethodRecord(
        "DCL", "crl", ("C2",),
        _crl_dcl, "ad", "ad", "method", "encode/decode",
        "linear demixing", ("mcc", "r2", "dci"),
        "paper-faithful implementation", "contrastive temporal encoder",
    ),
    "SNICA": MethodRecord(
        "SNICA", "crl", ("C2",),
        _crl_snica, "ad", "ad", "method", "encode/decode",
        "permutation + component-wise invertible", ("mcc", "r2", "dci"),
        "paper-faithful implementation", "sparse nonstationary ICA",
    ),
    "CaRiNG": MethodRecord(
        "CaRiNG", "crl", ("C2",),
        _crl_caring, "ad", "ad", "method", "encode/decode",
        "permutation + component-wise invertible", ("mcc", "r2", "dci"),
        "paper-faithful implementation", "time-lag augmented non-invertible mixing",
    ),
    # --- C3 -------------------------------------------------------------
    "MOSAIC": MethodRecord(
        "MOSAIC", "crl", ("C3",),
        _crl_mosaic, "off", "off", "method", "encode/decode/transition",
        "observed graph; support up to permutation", ("shd", "auprc"),
        "https://github.com/shichengfan/MOSAIC (vendored)",
        "official adapter; support@k diagnostic",
    ),
    "CaDRe": MethodRecord(
        "CaDRe", "crl", ("C3",),
        _crl_cadre, "ad", "ad", "method", "encode/decode/transition",
        "observed graph; support up to permutation", ("shd", "auprc"),
        "paper-faithful implementation", "module sensitivity graph",
    ),
    "IDOL": MethodRecord(
        "IDOL", "crl", ("C3",),
        _crl_idol, "off", "ad", "method", "encode/decode/transition",
        "instantaneous + lagged graph", ("shd", "auprc"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    "Diff. causal discovery": MethodRecord(
        "Diff. causal discovery", "crl", ("C3",),
        _crl_diff, "ad", "ad", "diagnostic", "encode/decode/transition",
        "markov equivalence", ("shd", "auprc"),
        "paper-faithful implementation", "diagnostic row",
    ),
    # --- C4 -------------------------------------------------------------
    "APPEX": MethodRecord(
        "APPEX", "sde", ("C4",),
        _crl_appex, "off", "ad", "method", "encode/decode/transition",
        "linear demixing", ("shd", "coefficient_error"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    "Gradient-flow SDE": MethodRecord(
        "Gradient-flow SDE", "sde", ("C4",),
        _crl_gradient, "ad", "ad", "method", "encode/decode/transition",
        "linear demixing", ("shd", "coefficient_error"),
        "paper-faithful implementation", "away-from-equilibrium Hessian",
    ),
    "Hasan SDE": MethodRecord(
        "Hasan SDE", "sde", ("C4",),
        _crl_hasan, "ad", "ad", "method", "encode/decode/transition",
        "permutation + isometry", ("shd", "coefficient_error"),
        "paper-faithful implementation", "latent sub-block; isometry penalty",
    ),
    "CEGEN": MethodRecord(
        "CEGEN", "sde", ("C4",),
        _crl_cegen, "ad", "ad", "diagnostic", "encode/decode",
        "unknown", ("w2",),
        "paper-faithful implementation", "observation-space W2 diagnostic",
    ),
    "Latent SDE (Wang)": MethodRecord(
        "Latent SDE (Wang)", "sde", ("C4",),
        _crl_latent_wang, "ad", "ad", "diagnostic", "encode/decode/transition",
        "markov equivalence", ("shd", "coefficient_error"),
        "paper-faithful implementation", "diagnostic row",
    ),
    # --- C5 -------------------------------------------------------------
    "CITRIS": MethodRecord(
        "CITRIS", "crl", ("C5",),
        _crl_citris, "off", "off", "method", "encode/decode",
        "permutation + element-wise monotone", ("mcc", "r2_diag", "isolation"),
        "https://github.com/phlippe/CITRIS (vendored)", "official image adapter",
    ),
    "iCITRIS": MethodRecord(
        "iCITRIS", "crl", ("C5",),
        _crl_icitris, "off", "off", "method", "encode/decode",
        "permutation + element-wise monotone", ("mcc", "r2_diag", "isolation"),
        "https://github.com/phlippe/CITRIS (vendored)", "official image adapter",
    ),
    "CITRIS-NF": MethodRecord(
        "CITRIS-NF", "crl", ("C5",),
        _crl_citris_nf, "off", "ad", "method", "encode/decode",
        "permutation + element-wise monotone", ("mcc", "r2_diag", "isolation"),
        "paper-faithful implementation",
        "declared off; joint flow adapter (official module needs a pretrained autoencoder)",
    ),
    "iSSM": MethodRecord(
        "iSSM", "crl", ("C5",),
        _crl_issm, "off", "ad", "method", "encode/decode",
        "permutation + element-wise monotone", ("mcc", "r2_diag", "isolation"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    # --- C6 -------------------------------------------------------------
    "SlowVAE": MethodRecord(
        "SlowVAE", "crl", ("C6",),
        _crl_slowvae, "ad", "ad", "method", "encode/decode",
        "permutation + component-wise monotone", ("mcc", "r2_diag", "isolation"),
        "paper-faithful implementation", "sparse slow temporal prior",
    ),
    # --- C7-obs ---------------------------------------------------------
    "GANITE": MethodRecord(
        "GANITE", "ctee", ("C7-obs",),
        _ctee_ganite, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "counterfactual supervision rejected",
    ),
    "Wu-IPTW": MethodRecord(
        "Wu-IPTW", "ctee", ("C7-obs",),
        _ctee_wu, "off", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    "CRN": MethodRecord(
        "CRN", "ctee", ("C7-obs",),
        _ctee_crn, "base", "base", "baseline", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "shared-protocol baseline", "adversarially balanced recurrent baseline",
    ),
    "Causal Transformer": MethodRecord(
        "Causal Transformer", "ctee", ("C7-obs",),
        _ctee_transformer, "base", "base", "baseline", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "shared-protocol baseline", "causal transformer baseline",
    ),
    "EDTS": MethodRecord(
        "EDTS", "ctee", ("C7-obs",),
        _ctee_edts, "off", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation",
        "declared off; implemented as paper-faithful ad (no author code wired)",
    ),
    "CEPAE": MethodRecord(
        "CEPAE", "ctee", ("C7-obs",),
        _ctee_cepae, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "conditional-entropy penalised autoencoder",
    ),
    "CITE-VAE": MethodRecord(
        "CITE-VAE", "ctee", ("C7-obs",),
        _ctee_cite, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "invariant/responsive split",
    ),
    "CTVN": MethodRecord(
        "CTVN", "ctee", ("C7-obs",),
        _ctee_ctvn, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "treatment/outcome/confounder split",
    ),
    "CaTSG": MethodRecord(
        "CaTSG", "ctee", ("C7-obs",),
        _ctee_catsg, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "environment-guided diffusion",
    ),
    "Fed-CausalDiff": MethodRecord(
        "Fed-CausalDiff", "ctee", ("C7-obs",),
        _ctee_fed, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "centralised single-site adapter",
    ),
    # --- C7-graph -------------------------------------------------------
    "PFD-BDCM": MethodRecord(
        "PFD-BDCM", "ctee", ("C7-graph",),
        _ctee_pfd, "ad", "ad", "method", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "dynamic backdoor diffusion",
    ),
    "VGAN-CHG": MethodRecord(
        "VGAN-CHG", "ctee", ("C7-graph",),
        _ctee_vgan, "sur", "sur", "diagnostic", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "compact surrogate", "diagnostic only; not rankable",
    ),
    "CaTSG (graph-conditioned)": MethodRecord(
        "CaTSG (graph-conditioned)", "ctee", ("C7-graph",),
        _ctee_catsg_graph, "ad", "ad", "ablation", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "graph summary in the environment encoder",
    ),
    "CTVN (graph-conditioned)": MethodRecord(
        "CTVN (graph-conditioned)", "ctee", ("C7-graph",),
        _ctee_ctvn_graph, "ad", "ad", "ablation", "abduction/action/prediction",
        "individual effect", ("pehe", "cf_mae", "mmd2"),
        "paper-faithful implementation", "graph-conditioned decoder",
    ),
    # --- C8 -------------------------------------------------------------
    "TNCM-VAE": MethodRecord(
        "TNCM-VAE", "ctee", ("C8",),
        _ctee_tncm, "ad", "ad", "method", "abduction/action/prediction",
        "known mechanism", ("mmd2", "cf_mae", "pehe"),
        "paper-faithful implementation", "AR(1)/OU shared-noise counterfactual",
    ),
    "LCD": MethodRecord(
        "LCD", "ctee", ("C8",),
        _ctee_lcd, "ad", "ad", "diagnostic", "abduction/action/prediction",
        "known mechanism", ("mmd2", "cf_mae", "pehe"),
        "paper-faithful implementation", "diagnostic row",
    ),
    # --- observational controls ----------------------------------------
    "PatchTST": MethodRecord(
        "PatchTST", "observational", ("C7-obs",),
        _obs_patchtst, "base", "base", "level_1_observational_baseline",
        "forecast", "not applicable", ("ood_mse", "ood_mae"),
        "paper-faithful implementation", "OOD forecast control; never CTEE-ranked",
    ),
    "Chronos (zero-shot)": MethodRecord(
        "Chronos (zero-shot)", "observational", ("C7-obs",),
        _obs_chronos, "base", "base", "level_1_observational_baseline",
        "forecast", "not applicable", ("ood_mse", "ood_mae"),
        "official adapter (optional dependency)", "requires the `chronos` package",
        available=chronos_available,
    ),
}


def get_method(name: str) -> MethodRecord:
    if name not in METHODS:
        raise KeyError(f"method {name!r} is not registered")
    return METHODS[name]


def method_names(cell: str | None = None) -> list[str]:
    if cell is None:
        return sorted(METHODS)
    return sorted(name for name, record in METHODS.items() if cell in record.cells)


def methods_for_cell(cell: str) -> list[MethodRecord]:
    return [METHODS[name] for name in method_names(cell)]


def registry_rows() -> list[dict[str, Any]]:
    """Serialise the registry for the audit table and ``PROVENANCE.md``."""

    return [
        {
            "method": record.name,
            "family": record.family,
            "cells": ",".join(record.cells),
            "declared_provenance": record.declared_provenance,
            "implementation_provenance": record.implementation_provenance,
            "role": record.role,
            "interface": record.interface,
            "ambiguity_class": record.ambiguity_class,
            "native_metrics": ",".join(record.native_metrics),
            "source": record.source,
            "available": record.available_now,
            "notes": record.notes,
        }
        for record in METHODS.values()
    ]
