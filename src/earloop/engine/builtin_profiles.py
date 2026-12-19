from __future__ import annotations

from .types import PerceptualParams, PipelineConfig, SavedProfile


MLP_FREQUENCIES_23 = [
    20.0, 50.0, 83.0, 120.0, 159.5102997, 200.0437622, 254.0482178,
    308.5627136, 383.0, 443.8639832, 622.0435181, 798.0671387,
    1000.0, 1485.9825439, 1875.0, 2368.0808105, 3389.6481934,
    4365.3632812, 6934.2607422, 8568.9951172, 12000.0, 14000.0, 16000.0,
]

LEGACY_BUILTIN_PROFILE_IDS = frozenset({"wave", "night", "soft", "preset-v-shape"})
BUILTIN_PROFILE_IDS = frozenset({"preset-bass-boost", "preset-detail", "preset-vocal-clarity"})

# Scaled contract archetypes passed through model_b_contract_controllable_mlp.npz.
BUILTIN_PROFILE_Z_CONTRACTS = {
    "preset-bass-boost": [0.5775, 0.5075, -0.0875, 0.0525, -0.07, 0.035, 0.0875, -0.1225],
    "preset-detail": [0.4, 0.35, -0.15, -0.1, 0.05, 0.1, 0.45, 0.55],
    "preset-vocal-clarity": [-0.125, -0.075, -0.15, 0.05, 0.55, 0.475, 0.225, 0.175],
}


def _pipeline() -> PipelineConfig:
    return PipelineConfig(
        model_id="logistic-distance-preference-v6",
        eq_id="23-band-eq-v6",
        mapper_id="numpy-model-b-contract-controllable-mlp",
        generator_id="contract-pair-generator-v6",
        strategy_id="phase_aware_feedback",
    )


def builtin_profiles() -> list[SavedProfile]:
    return [
        SavedProfile(
            profile_id="preset-bass-boost",
            name="Усиление баса",
            params=PerceptualParams(0.35, -0.20, -0.03, 0.04, -0.01, -0.05),
            pipeline_config=_pipeline(),
            frequencies=list(MLP_FREQUENCIES_23),
            eq_db=[
                2.16009, 6.160132, 6.405064, 5.597872, 4.121603, 2.671409,
                1.368224, 0.635227, 0.229381, 0.156633, 0.220981, 0.243218,
                0.129718, -0.102901, -0.208406, -0.211793, -0.135085,
                -0.124272, -0.096724, -0.02141, 0.110677, 0.091759, 0.017662,
            ],
            preamp_db=-6.4,
            z_contract=list(BUILTIN_PROFILE_Z_CONTRACTS["preset-bass-boost"]),
        ),
        SavedProfile(
            profile_id="preset-detail",
            name="Детальный",
            params=PerceptualParams(0.24, 0.04, 0.02, 0.19, -0.06, 0.21),
            pipeline_config=_pipeline(),
            frequencies=list(MLP_FREQUENCIES_23),
            eq_db=[
                -0.6234967, 2.3448784, 2.5299034, 1.8538134, 0.8676355,
                -0.1068525, -0.8810729, -1.3033159, -1.5201879, -1.4769313,
                -1.1680245, -0.7992615, -0.4231301, 0.2221359, 0.7599952,
                1.3534325, 2.1269467, 2.7890449, 3.8467577, 4.5118136,
                5.4120626, 5.7768416, 5.9182334,
            ],
            preamp_db=-6.0,
            z_contract=[0.4, 0.35, -0.15, -0.1, 0.05, 0.1, 0.45, 0.55],
        ),
        SavedProfile(
            profile_id="preset-vocal-clarity",
            name="Чёткий вокал",
            params=PerceptualParams(-0.06, 0.11, 0.23, 0.09, -0.02, 0.07),
            pipeline_config=_pipeline(),
            frequencies=list(MLP_FREQUENCIES_23),
            eq_db=[
                -0.756421, -1.915835, -1.765681, -1.476535, -1.35098,
                -1.243603, -1.150812, -1.057676, -0.91347, -0.727843,
                -0.255268, 0.159489, 0.596244, 1.460778, 2.111644, 2.786949,
                3.562465, 3.936005, 3.775102, 3.450914, 2.948772, 2.773987,
                2.673553,
            ],
            preamp_db=-3.9,
            z_contract=list(BUILTIN_PROFILE_Z_CONTRACTS["preset-vocal-clarity"]),
        ),
    ]
