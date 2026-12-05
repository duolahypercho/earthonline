"""Shared constants, Rocketbox Bip01 reference rig, morph maps, Phase 1 catalog,
and fast NumPy PNG I/O for Earth Online's Unified Digital-Human DNA pipeline.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# The pack's inputs and output: `external/human-dna`, or the folder EO_HUMAN_DNA_ROOT names.
EXTERNAL_HUMAN_DNA = Path(os.environ["EO_HUMAN_DNA_ROOT"]) if os.environ.get("EO_HUMAN_DNA_ROOT") else REPO_ROOT / "external" / "human-dna"
GENERATED_DIR = EXTERNAL_HUMAN_DNA / "generated"
WORK_DIR = GENERATED_DIR / "_work"
LPS_SCAN_DIR = EXTERNAL_HUMAN_DNA / "scans" / "lpshead"

# Exact 55 joints expected by `eo_agents::rocketbox::JOINTS` (index 0..54).
BIP01_JOINTS: list[str] = [
    "Bip01 Pelvis",
    "Bip01 Spine",
    "Bip01 Spine1",
    "Bip01 Spine2",
    "Bip01 Neck",
    "Bip01 Head",
    "Bip01 MJaw",
    "Bip01 LEye",
    "Bip01 REye",
    "Bip01 L Clavicle",
    "Bip01 L UpperArm",
    "Bip01 L Forearm",
    "Bip01 L Hand",
    "Bip01 L Finger0",
    "Bip01 L Finger01",
    "Bip01 L Finger02",
    "Bip01 L Finger1",
    "Bip01 L Finger11",
    "Bip01 L Finger12",
    "Bip01 L Finger2",
    "Bip01 L Finger21",
    "Bip01 L Finger22",
    "Bip01 L Finger3",
    "Bip01 L Finger31",
    "Bip01 L Finger32",
    "Bip01 L Finger4",
    "Bip01 L Finger41",
    "Bip01 L Finger42",
    "Bip01 R Clavicle",
    "Bip01 R UpperArm",
    "Bip01 R Forearm",
    "Bip01 R Hand",
    "Bip01 R Finger0",
    "Bip01 R Finger01",
    "Bip01 R Finger02",
    "Bip01 R Finger1",
    "Bip01 R Finger11",
    "Bip01 R Finger12",
    "Bip01 R Finger2",
    "Bip01 R Finger21",
    "Bip01 R Finger22",
    "Bip01 R Finger3",
    "Bip01 R Finger31",
    "Bip01 R Finger32",
    "Bip01 R Finger4",
    "Bip01 R Finger41",
    "Bip01 R Finger42",
    "Bip01 L Thigh",
    "Bip01 L Calf",
    "Bip01 L Foot",
    "Bip01 L Toe0",
    "Bip01 R Thigh",
    "Bip01 R Calf",
    "Bip01 R Foot",
    "Bip01 R Toe0",
]

BIP01_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(BIP01_JOINTS)}

# Exact Rocketbox Bip01 node hierarchy & local rest rotations (glTF Y-up, +Z fwd, +X left).
# `Bip01` root sits at [0, hip_y, 0] with scale 0.01 (cm child space) matching all 326
# Rocketbox clips (`eo_agents::motion::rb_local`) and 100STYLE retargeting.
ROCKETBOX_BIP01_NODES: list[tuple[str, str | None, list[float], list[float], list[float]]] = [
    # (name, parent, ref_t, ref_r_xyzw, ref_s)
    ("Bip01", None, [0.0, 0.923290, 0.0], [0.0, -0.7071063, 0.0, 0.7071074], [0.01, 0.01, 0.01]),
    ("Bip01 Pelvis", "Bip01", [0.0, 0.0, 0.0], [0.7071068, 0.7071068, 0.0, 0.0], [1.0, 1.0, 1.0]),
    ("Bip01 Spine", "Bip01 Pelvis", [12.0263, -0.1606, 0.0], [0.0, 0.0, -0.010899, 0.999941], [1.0, 1.0, 1.0]),
    ("Bip01 Spine1", "Bip01 Spine", [12.4082, -0.0097, 0.0], [0.0, 0.0, -0.043022, 0.999074], [1.0, 1.0, 1.0]),
    ("Bip01 Spine2", "Bip01 Spine1", [12.1921, -0.0098, 0.0], [0.0, 0.0, -0.026139, 0.999658], [1.0, 1.0, 1.0]),
    ("Bip01 Neck", "Bip01 Spine2", [17.1538, -2.7090, 0.0], [0.0, 0.0, 0.190705, 0.981647], [1.0, 1.0, 1.0]),
    ("Bip01 Head", "Bip01 Neck", [7.0301, 0.0001, 0.0], [0.0, 0.0, -0.032494, 0.999472], [1.0, 1.0, 1.0]),
    ("Bip01 MJaw", "Bip01 Head", [3.0539, 1.1510, 0.0], [0.001205, -0.004261, 0.764102, 0.645080], [1.0, 1.0, 1.0]),
    ("Bip01 LEye", "Bip01 Head", [10.2078, 7.0271, 3.0000], [0.0, 0.0, 0.645031, 0.764156], [1.0, 1.0, 1.0]),
    ("Bip01 REye", "Bip01 Head", [10.2078, 7.0271, -3.0000], [0.0, 0.0, 0.645031, 0.764156], [1.0, 1.0, 1.0]),
    ("Bip01 L Clavicle", "Bip01 Neck", [-4.6311, 2.6462, 7.6505], [0.605815, -0.150809, 0.771291, 0.123912], [1.0, 1.0, 1.0]),
    ("Bip01 L UpperArm", "Bip01 L Clavicle", [9.8386, 0.0, 0.0], [0.076166, 0.250374, 0.008960, 0.965107], [1.0, 1.0, 1.0]),
    ("Bip01 L Forearm", "Bip01 L UpperArm", [25.2676, 0.0, 0.0], [0.0, 0.0, -0.202900, 0.979200], [1.0, 1.0, 1.0]),
    ("Bip01 L Hand", "Bip01 L Forearm", [24.0157, 0.0, 0.0], [-0.673946, 0.093119, 0.068769, 0.729655], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger0", "Bip01 L Hand", [3.1262, 0.5255, -3.0716], [0.706837, 0.307514, -0.015978, 0.636837], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger01", "Bip01 L Finger0", [2.6739, 0.0, 0.0], [0.0, 0.0, 0.123998, 0.992283], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger02", "Bip01 L Finger01", [3.7912, 0.0, 0.0], [0.0, 0.0, 0.027955, 0.999609], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger1", "Bip01 L Hand", [9.3619, -0.1040, -1.7137], [0.031864, -0.034432, 0.025759, 0.998567], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger11", "Bip01 L Finger1", [3.7778, 0.0, 0.0], [0.0, 0.0, 0.104798, 0.994494], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger12", "Bip01 L Finger11", [2.2382, 0.0, 0.0], [0.0, 0.0, 0.066495, 0.997787], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger2", "Bip01 L Hand", [9.3696, -0.4604, 0.3779], [-0.118391, -0.078248, 0.078411, 0.986769], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger21", "Bip01 L Finger2", [4.2761, 0.0, 0.0], [0.0, 0.0, 0.064237, 0.997935], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger22", "Bip01 L Finger21", [2.8383, 0.0, 0.0], [0.0, 0.0, 0.141578, 0.989927], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger3", "Bip01 L Hand", [8.8191, 0.0143, 2.5355], [-0.138860, -0.071504, 0.089074, 0.983703], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger31", "Bip01 L Finger3", [3.8855, 0.0, 0.0], [0.0, 0.0, 0.094007, 0.995571], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger32", "Bip01 L Finger31", [2.1747, 0.0, 0.0], [0.0, 0.0, 0.078346, 0.996926], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger4", "Bip01 L Hand", [7.9360, 0.8855, 4.1669], [-0.290783, -0.111587, 0.187224, 0.931633], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger41", "Bip01 L Finger4", [2.9916, 0.0, 0.0], [0.0, 0.0, 0.048995, 0.998799], [1.0, 1.0, 1.0]),
    ("Bip01 L Finger42", "Bip01 L Finger41", [1.6002, 0.0, 0.0], [0.0, 0.0, 0.003045, 0.999995], [1.0, 1.0, 1.0]),
    ("Bip01 R Clavicle", "Bip01 Neck", [-4.6311, 2.6463, -7.6505], [-0.605815, 0.150807, 0.771292, 0.123914], [1.0, 1.0, 1.0]),
    ("Bip01 R UpperArm", "Bip01 R Clavicle", [9.8386, 0.0, 0.0], [-0.076166, -0.250374, 0.008960, 0.965107], [1.0, 1.0, 1.0]),
    ("Bip01 R Forearm", "Bip01 R UpperArm", [25.2676, 0.0, 0.0], [0.0, 0.0, -0.202900, 0.979200], [1.0, 1.0, 1.0]),
    ("Bip01 R Hand", "Bip01 R Forearm", [24.0157, 0.0, 0.0], [0.673946, -0.093118, 0.068769, 0.729655], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger0", "Bip01 R Hand", [3.1262, 0.5256, 3.0716], [-0.706837, -0.307514, -0.015978, 0.636837], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger01", "Bip01 R Finger0", [2.6739, 0.0, 0.0], [0.0, 0.0, 0.123998, 0.992283], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger02", "Bip01 R Finger01", [3.7912, 0.0, 0.0], [0.0, 0.0, 0.027955, 0.999609], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger1", "Bip01 R Hand", [9.3619, -0.1041, 1.7137], [-0.031864, 0.034432, 0.025759, 0.998567], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger11", "Bip01 R Finger1", [3.7778, 0.0, 0.0], [0.0, 0.0, 0.104798, 0.994494], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger12", "Bip01 R Finger11", [2.2382, 0.0, 0.0], [0.0, 0.0, 0.066495, 0.997787], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger2", "Bip01 R Hand", [9.3696, -0.4605, -0.3779], [0.118391, 0.078248, 0.078411, 0.986769], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger21", "Bip01 R Finger2", [4.2761, 0.0, 0.0], [0.0, 0.0, 0.064237, 0.997935], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger22", "Bip01 R Finger21", [2.8384, 0.0, 0.0], [0.0, 0.0, 0.141578, 0.989927], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger3", "Bip01 R Hand", [8.8192, 0.0143, -2.5354], [0.138860, 0.071503, 0.089075, 0.983703], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger31", "Bip01 R Finger3", [3.8855, 0.0, 0.0], [0.0, 0.0, 0.094007, 0.995572], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger32", "Bip01 R Finger31", [2.1747, 0.0, 0.0], [0.0, 0.0, 0.078346, 0.996926], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger4", "Bip01 R Hand", [7.9360, 0.8855, -4.1669], [0.290783, 0.111587, 0.187224, 0.931633], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger41", "Bip01 R Finger4", [2.9915, 0.0, 0.0], [0.0, 0.0, 0.048995, 0.998799], [1.0, 1.0, 1.0]),
    ("Bip01 R Finger42", "Bip01 R Finger41", [1.6002, 0.0, 0.0], [0.0, 0.0, 0.003045, 0.999995], [1.0, 1.0, 1.0]),
    ("Bip01 L Thigh", "Bip01 Spine", [-12.0269, -0.1016, 8.8368], [0.045471, -0.988882, -0.139377, 0.024877], [1.0, 1.0, 1.0]),
    ("Bip01 L Calf", "Bip01 L Thigh", [42.6060, 0.0, 0.0], [0.0, 0.0, -0.000546, 1.0], [1.0, 1.0, 1.0]),
    ("Bip01 L Foot", "Bip01 L Calf", [40.0454, 0.0, 0.0], [0.014779, -0.027895, 0.040908, 0.998664], [1.0, 1.0, 1.0]),
    ("Bip01 L Toe0", "Bip01 L Foot", [9.9695, 13.3708, 0.0], [0.0, 0.0, 0.707107, 0.707107], [1.0, 1.0, 1.0]),
    ("Bip01 R Thigh", "Bip01 Spine", [-12.0269, -0.1016, -8.8368], [-0.045471, 0.988882, -0.139374, 0.024877], [1.0, 1.0, 1.0]),
    ("Bip01 R Calf", "Bip01 R Thigh", [42.6060, 0.0, 0.0], [0.0, 0.0, -0.000546, 1.0], [1.0, 1.0, 1.0]),
    ("Bip01 R Foot", "Bip01 R Calf", [40.0454, 0.0, 0.0], [-0.014778, 0.027895, 0.040908, 0.998664], [1.0, 1.0, 1.0]),
    ("Bip01 R Toe0", "Bip01 R Foot", [9.9695, 13.3708, 0.0], [0.0, 0.0, 0.707107, 0.707107], [1.0, 1.0, 1.0]),
]

# MPFB2 game_engine bone -> Bip01 joint mapping (52 body/hand/leg bones; Jaw/LEye/REye assigned anatomically).
GAME_ENGINE_TO_BIP01: dict[str, str] = {
    "Root": "Bip01 Pelvis",
    "pelvis": "Bip01 Pelvis",
    "spine_01": "Bip01 Spine",
    "spine_02": "Bip01 Spine1",
    "spine_03": "Bip01 Spine2",
    "neck_01": "Bip01 Neck",
    "head": "Bip01 Head",
    "clavicle_l": "Bip01 L Clavicle",
    "upperarm_l": "Bip01 L UpperArm",
    "lowerarm_l": "Bip01 L Forearm",
    "hand_l": "Bip01 L Hand",
    "thumb_01_l": "Bip01 L Finger0",
    "thumb_02_l": "Bip01 L Finger01",
    "thumb_03_l": "Bip01 L Finger02",
    "index_01_l": "Bip01 L Finger1",
    "index_02_l": "Bip01 L Finger11",
    "index_03_l": "Bip01 L Finger12",
    "middle_01_l": "Bip01 L Finger2",
    "middle_02_l": "Bip01 L Finger21",
    "middle_03_l": "Bip01 L Finger22",
    "ring_01_l": "Bip01 L Finger3",
    "ring_02_l": "Bip01 L Finger31",
    "ring_03_l": "Bip01 L Finger32",
    "pinky_01_l": "Bip01 L Finger4",
    "pinky_02_l": "Bip01 L Finger41",
    "pinky_03_l": "Bip01 L Finger42",
    "clavicle_r": "Bip01 R Clavicle",
    "upperarm_r": "Bip01 R UpperArm",
    "lowerarm_r": "Bip01 R Forearm",
    "hand_r": "Bip01 R Hand",
    "thumb_01_r": "Bip01 R Finger0",
    "thumb_02_r": "Bip01 R Finger01",
    "thumb_03_r": "Bip01 R Finger02",
    "index_01_r": "Bip01 R Finger1",
    "index_02_r": "Bip01 R Finger11",
    "index_03_r": "Bip01 R Finger12",
    "middle_01_r": "Bip01 R Finger2",
    "middle_02_r": "Bip01 R Finger21",
    "middle_03_r": "Bip01 R Finger22",
    "ring_01_r": "Bip01 R Finger3",
    "ring_02_r": "Bip01 R Finger31",
    "ring_03_r": "Bip01 R Finger32",
    "pinky_01_r": "Bip01 R Finger4",
    "pinky_02_r": "Bip01 R Finger41",
    "pinky_03_r": "Bip01 R Finger42",
    "thigh_l": "Bip01 L Thigh",
    "calf_l": "Bip01 L Calf",
    "foot_l": "Bip01 L Foot",
    "ball_l": "Bip01 L Toe0",
    "thigh_r": "Bip01 R Thigh",
    "calf_r": "Bip01 R Calf",
    "foot_r": "Bip01 R Foot",
    "ball_r": "Bip01 R Toe0",
}

# Exact 67 canonical morph names (`eo_agents::morphs::CORE_MORPH_NAMES`).
CORE_MORPH_NAMES: list[str] = [
    "AA_VI_00_Sil",
    "AA_VI_01_PP",
    "AA_VI_02_FF",
    "AA_VI_03_TH",
    "AA_VI_04_DD",
    "AA_VI_05_KK",
    "AA_VI_06_CH",
    "AA_VI_07_SS",
    "AA_VI_08_nn",
    "AA_VI_09_RR",
    "AA_VI_10_aa",
    "AA_VI_11_E",
    "AA_VI_12_I",
    "AA_VI_13_O",
    "AA_VI_14_U",
    "AK_01_BrowDownLeft",
    "AK_02_BrowDownRight",
    "AK_03_BrowInnerUp",
    "AK_04_BrowOuterUpLeft",
    "AK_05_BrowOuterUpRight",
    "AK_06_CheekPuff",
    "AK_07_CheekSquintLeft",
    "AK_08_CheekSquintRight",
    "AK_09_EyeBlinkLeft",
    "AK_10_EyeBlinkRight",
    "AK_11_EyeLookDownLeft",
    "AK_12_EyeLookDownRight",
    "AK_13_EyeLookInLeft",
    "AK_14_EyeLookInRight",
    "AK_15_EyeLookOutLeft",
    "AK_16_EyeLookOutRight",
    "AK_17_EyeLookUpLeft",
    "AK_18_EyeLookUpRight",
    "AK_19_EyeSquintLeft",
    "AK_20_EyeSquintRight",
    "AK_21_EyeWideLeft",
    "AK_22_EyeWideRight",
    "AK_23_JawForward",
    "AK_24_JawLeft",
    "AK_25_JawOpen",
    "AK_26_JawRight",
    "AK_27_MouthClose",
    "AK_28_MouthDimpleLeft",
    "AK_29_MouthDimpleRight",
    "AK_30_MouthFrownLeft",
    "AK_31_MouthFrownRight",
    "AK_32_MouthFunnel",
    "AK_33_MouthLeft",
    "AK_34_MouthLowerDownLeft",
    "AK_35_MouthLowerDownRight",
    "AK_36_MouthPressLeft",
    "AK_37_MouthPressRight",
    "AK_38_MouthPucker",
    "AK_39_MouthRight",
    "AK_40_MouthRollLower",
    "AK_41_MouthRollUpper",
    "AK_42_MouthShrugLower",
    "AK_43_MouthShrugUpper",
    "AK_44_MouthSmileLeft",
    "AK_45_MouthSmileRight",
    "AK_46_MouthStretchLeft",
    "AK_47_MouthStretchRight",
    "AK_48_MouthUpperUpLeft",
    "AK_49_MouthUpperUpRight",
    "AK_50_NoseSneerLeft",
    "AK_51_NoseSneerRight",
    "AK_52_TongueOut",
]

# Mapping from canonical 67 morph names -> MPFB2 user target relative paths under `targets/`.
CORE_MORPH_TO_MPFB_TARGET: dict[str, str] = {
    "AA_VI_00_Sil": "visemes/sil_00.target",
    "AA_VI_01_PP": "visemes/p_b_m_21.target",
    "AA_VI_02_FF": "visemes/f_v_18.target",
    "AA_VI_03_TH": "visemes/th_dh_17.target",
    "AA_VI_04_DD": "visemes/d_t_n_19.target",
    "AA_VI_05_KK": "visemes/k_g_ng_20.target",
    "AA_VI_06_CH": "visemes/sh_ch_jh_zh_16.target",
    "AA_VI_07_SS": "visemes/s_z_15.target",
    "AA_VI_08_nn": "visemes/d_t_n_19.target",
    "AA_VI_09_RR": "visemes/r_13.target",
    "AA_VI_10_aa": "visemes/aa_02.target",
    "AA_VI_11_E": "visemes/ey_eh_uh_04.target",
    "AA_VI_12_I": "visemes/y_iy_ih_ix_06.target",
    "AA_VI_13_O": "visemes/ow_08.target",
    "AA_VI_14_U": "visemes/w_uw_07.target",
    "AK_01_BrowDownLeft": "faceunits/browDownLeft.target",
    "AK_02_BrowDownRight": "faceunits/browDownRight.target",
    "AK_03_BrowInnerUp": "faceunits/browInnerUp.target",
    "AK_04_BrowOuterUpLeft": "faceunits/browOuterUpLeft.target",
    "AK_05_BrowOuterUpRight": "faceunits/browOuterUpRight.target",
    "AK_06_CheekPuff": "faceunits/cheekPuff.target",
    "AK_07_CheekSquintLeft": "faceunits/cheekSquintLeft.target",
    "AK_08_CheekSquintRight": "faceunits/cheekSquintRight.target",
    "AK_09_EyeBlinkLeft": "faceunits/eyeBlinkLeft.target",
    "AK_10_EyeBlinkRight": "faceunits/eyeBlinkRight.target",
    "AK_11_EyeLookDownLeft": "faceunits/eyeLookDownLeft.target",
    "AK_12_EyeLookDownRight": "faceunits/eyeLookDownRight.target",
    "AK_13_EyeLookInLeft": "faceunits/eyeLookInLeft.target",
    "AK_14_EyeLookInRight": "faceunits/eyeLookInRight.target",
    "AK_15_EyeLookOutLeft": "faceunits/eyeLookOutLeft.target",
    "AK_16_EyeLookOutRight": "faceunits/eyeLookOutRight.target",
    "AK_17_EyeLookUpLeft": "faceunits/eyeLookUpLeft.target",
    "AK_18_EyeLookUpRight": "faceunits/eyeLookUpRight.target",
    "AK_19_EyeSquintLeft": "faceunits/eyeSquintLeft.target",
    "AK_20_EyeSquintRight": "faceunits/eyeSquintRight.target",
    "AK_21_EyeWideLeft": "faceunits/eyeWideLeft.target",
    "AK_22_EyeWideRight": "faceunits/eyeWideRight.target",
    "AK_23_JawForward": "faceunits/jawForward.target",
    "AK_24_JawLeft": "faceunits/jawLeft.target",
    "AK_25_JawOpen": "faceunits/jawOpen.target",
    "AK_26_JawRight": "faceunits/jawRight.target",
    "AK_27_MouthClose": "faceunits/mouthClose.target",
    "AK_28_MouthDimpleLeft": "faceunits/mouthDimpleLeft.target",
    "AK_29_MouthDimpleRight": "faceunits/mouthDimpleRight.target",
    "AK_30_MouthFrownLeft": "faceunits/mouthFrownLeft.target",
    "AK_31_MouthFrownRight": "faceunits/mouthFrownRight.target",
    "AK_32_MouthFunnel": "faceunits/mouthFunnel.target",
    "AK_33_MouthLeft": "faceunits/mouthLeft.target",
    "AK_34_MouthLowerDownLeft": "faceunits/mouthLowerDownLeft.target",
    "AK_35_MouthLowerDownRight": "faceunits/mouthLowerDownRight.target",
    "AK_36_MouthPressLeft": "faceunits/mouthPressLeft.target",
    "AK_37_MouthPressRight": "faceunits/mouthPressRight.target",
    "AK_38_MouthPucker": "faceunits/mouthPucker.target",
    "AK_39_MouthRight": "faceunits/mouthRight.target",
    "AK_40_MouthRollLower": "faceunits/mouthRollLower.target",
    "AK_41_MouthRollUpper": "faceunits/mouthRollUpper.target",
    "AK_42_MouthShrugLower": "faceunits/mouthShrugLower.target",
    "AK_43_MouthShrugUpper": "faceunits/mouthShrugUpper.target",
    "AK_44_MouthSmileLeft": "faceunits/mouthSmileLeft.target",
    "AK_45_MouthSmileRight": "faceunits/mouthSmileRight.target",
    "AK_46_MouthStretchLeft": "faceunits/mouthStretchLeft.target",
    "AK_47_MouthStretchRight": "faceunits/mouthStretchRight.target",
    "AK_48_MouthUpperUpLeft": "faceunits/mouthUpperUpLeft.target",
    "AK_49_MouthUpperUpRight": "faceunits/mouthUpperUpRight.target",
    "AK_50_NoseSneerLeft": "faceunits/noseSneerLeft.target",
    "AK_51_NoseSneerRight": "faceunits/noseSneerRight.target",
    "AK_52_TongueOut": "faceunits/tongueOut.target",
}

# Strict canonical primitive material names in order 0..5.
CANONICAL_PRIMITIVE_NAMES: list[str] = [
    "dna_face_skin",     # 0: M_ROLE_FACE_SKIN (ALL .eohair roots attach here)
    "dna_lips",          # 1: M_ROLE_LIPS
    "dna_body_skin",     # 2: M_ROLE_BODY_SKIN
    "dna_sclera",        # 3: M_ROLE_SCLERA
    "dna_cornea_iris",   # 4: M_ROLE_CORNEA_IRIS | HERO_ATTR_IS_CORNEA
    "dna_teeth_gums",    # 5: M_ROLE_TEETH
]

# Phase 1: 6 diverse San Francisco DNA identities (Player == Every NPC).
# MPFB2 macro `age`: 0.50 = young adult (~24), 0.70 = middle-age (~48), 0.85 = mature (~58).
# Macro `height` stays at 0.50 so all 55 Bip01 limb joints remain aligned within <1.5 cm;
# per-identity `height_m` drives uniform scale cleanly without knee/elbow hinge drift.
# Every identity carries subtle realistic 1-2 mm natural facial asymmetry via MPFB2 `asym/`.
PHASE1_IDENTITIES: list[dict[str, Any]] = [
    {
        "id": "sf_f_young_east_asian",
        "morph_name": "DNA_ID_sf_f_young_east_asian",
        "sex": "female",
        "age": 24,
        "height_m": 1.65,
        "macro": {
            "gender": 0.06,
            "age": 0.50,
            "muscle": 0.42,
            "weight": 0.36,
            "proportions": 0.52,
            "height": 0.50,
            "cupsize": 0.42,
            "firmness": 0.62,
            "race": {"asian": 0.86, "caucasian": 0.10, "african": 0.04},
        },
        "user_targets": [],
        "asym_targets": [
            ("asym/asym-eye-1-l.target.gz", 0.05),
            ("asym/asym-cheek-1-r.target.gz", 0.05),
            ("asym/asym-mouth-1-l.target.gz", 0.04),
        ],
        "default_skin": "skin_fair_warm_young",
        "default_groom": "hair_ponytail_swept",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_trench_knit",
        "default_iris_idx": 4,  # dark brown
    },
    {
        "id": "sf_m_adult_latino",
        "morph_name": "DNA_ID_sf_m_adult_latino",
        "sex": "male",
        "age": 34,
        "height_m": 1.77,
        "macro": {
            "gender": 0.90,
            "age": 0.56,
            "muscle": 0.58,
            "weight": 0.50,
            "proportions": 0.52,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.22, "caucasian": 0.58, "african": 0.20},
        },
        "user_targets": [
            ("nose/jujube_nose_straight_columella.target", 0.14),
        ],
        "asym_targets": [
            ("asym/asym-brown-1-l.target.gz", 0.06),
            ("asym/asym-nose-1-r.target.gz", 0.05),
            ("asym/asym-jaw-1-l.target.gz", 0.05),
        ],
        "default_skin": "skin_tan_bronze_adult",
        "default_groom": "hair_textured_fade",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_trimmed_box",
        "default_outfit": "outfit_sf_denim_henley",
        "default_iris_idx": 0,  # warm brown
    },
    {
        "id": "sf_f_adult_black",
        "morph_name": "DNA_ID_sf_f_adult_black",
        "sex": "female",
        "age": 32,
        "height_m": 1.70,
        "macro": {
            "gender": 0.10,
            "age": 0.54,
            "muscle": 0.50,
            "weight": 0.46,
            "proportions": 0.54,
            "height": 0.50,
            "cupsize": 0.52,
            "firmness": 0.58,
            "race": {"asian": 0.05, "caucasian": 0.12, "african": 0.83},
        },
        "user_targets": [],
        "asym_targets": [
            ("asym/asym-eye-2-r.target.gz", 0.05),
            ("asym/asym-cheek-2-l.target.gz", 0.05),
            ("asym/asym-ear-1-l.target.gz", 0.05),
        ],
        "default_skin": "skin_deep_melanin_adult",
        "default_groom": "hair_coiled_afro_taper",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_blazer_shirt",
        "default_iris_idx": 4,  # deep espresso brown
    },
    {
        "id": "sf_m_mature_white",
        "morph_name": "DNA_ID_sf_m_mature_white",
        "sex": "male",
        "age": 56,
        "height_m": 1.80,
        "macro": {
            "gender": 0.92,
            "age": 0.76,
            "muscle": 0.48,
            "weight": 0.56,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.05, "caucasian": 0.90, "african": 0.05},
        },
        "user_targets": [
            ("nose/jujube_greek_statue_nose.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-brown-2-r.target.gz", 0.06),
            ("asym/asym-cheek-1-l.target.gz", 0.06),
            ("asym/asym-mouth-2-r.target.gz", 0.05),
        ],
        "default_skin": "skin_fair_mature_weathered",
        "default_groom": "hair_mature_side_part",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_full_textured",
        "default_outfit": "outfit_sf_puffer_hoodie",
        "default_iris_idx": 6,  # steel blue
    },
    {
        "id": "sf_f_mature_south_asian",
        "morph_name": "DNA_ID_sf_f_mature_south_asian",
        "sex": "female",
        "age": 48,
        "height_m": 1.63,
        "macro": {
            "gender": 0.12,
            "age": 0.68,
            "muscle": 0.44,
            "weight": 0.50,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.42, "caucasian": 0.36, "african": 0.22},
        },
        "user_targets": [
            ("nose/jujube_nose_straight_columella.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-eye-3-l.target.gz", 0.05),
            ("asym/asym-cheek-2-r.target.gz", 0.05),
            ("asym/asym-ear-2-r.target.gz", 0.05),
        ],
        "default_skin": "skin_medium_olive_mature",
        "default_groom": "hair_wavy_bob",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_cardigan_blouse",
        "default_iris_idx": 7,  # warm chestnut
    },
    {
        "id": "sf_m_young_mixed",
        "morph_name": "DNA_ID_sf_m_young_mixed",
        "sex": "male",
        "age": 26,
        "height_m": 1.75,
        "macro": {
            "gender": 0.88,
            "age": 0.52,
            "muscle": 0.62,
            "weight": 0.46,
            "proportions": 0.54,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.20, "caucasian": 0.35, "african": 0.45},
        },
        "user_targets": [],
        "asym_targets": [
            ("asym/asym-eye-1-r.target.gz", 0.05),
            ("asym/asym-brown-1-r.target.gz", 0.05),
            ("asym/asym-nose-2-l.target.gz", 0.04),
        ],
        "default_skin": "skin_brown_warm_young",
        "default_groom": "hair_curly_crop",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_short_stubble",
        "default_outfit": "outfit_sf_bomber_polo",
        "default_iris_idx": 1,  # hazel
    },
    # --- Phase 2 City-Wide Variety Identities (indices 6..15 -> 16 total SF citizens!) ---
    {
        "id": "sf_f_young_white_freckled",
        "morph_name": "DNA_ID_sf_f_young_white_freckled",
        "sex": "female",
        "age": 22,
        "height_m": 1.68,
        "macro": {
            "gender": 0.04,
            "age": 0.48,
            "muscle": 0.44,
            "weight": 0.38,
            "proportions": 0.54,
            "height": 0.50,
            "cupsize": 0.45,
            "firmness": 0.64,
            "race": {"asian": 0.04, "caucasian": 0.92, "african": 0.04},
        },
        "user_targets": [
            ("nose/jujube_nostril_shrink.target", 0.10),
        ],
        "asym_targets": [
            ("asym/asym-eye-2-l.target.gz", 0.05),
            ("asym/asym-cheek-1-r.target.gz", 0.04),
            ("asym/asym-mouth-1-r.target.gz", 0.04),
        ],
        "default_skin": "skin_fair_freckled_young",
        "default_groom": "hair_long_layered_waves",
        "default_eyebrow": "brow_soft_feathered",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_coral_tee_leggings",
        "default_iris_idx": 3,  # bright green
    },
    {
        "id": "sf_m_young_east_asian",
        "morph_name": "DNA_ID_sf_m_young_east_asian",
        "sex": "male",
        "age": 26,
        "height_m": 1.75,
        "macro": {
            "gender": 0.88,
            "age": 0.50,
            "muscle": 0.54,
            "weight": 0.42,
            "proportions": 0.52,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.88, "caucasian": 0.08, "african": 0.04},
        },
        "user_targets": [
            ("nose/mindfront_nose_alar_crease.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-eye-1-l.target.gz", 0.05),
            ("asym/asym-jaw-1-r.target.gz", 0.05),
            ("asym/asym-nose-1-l.target.gz", 0.04),
        ],
        "default_skin": "skin_light_warm_asian_young",
        "default_groom": "hair_korean_two_block",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_slate_tee_jeans",
        "default_iris_idx": 4,  # dark espresso
    },
    {
        "id": "sf_f_adult_latina",
        "morph_name": "DNA_ID_sf_f_adult_latina",
        "sex": "female",
        "age": 31,
        "height_m": 1.65,
        "macro": {
            "gender": 0.08,
            "age": 0.54,
            "muscle": 0.48,
            "weight": 0.48,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.54,
            "firmness": 0.58,
            "race": {"asian": 0.24, "caucasian": 0.58, "african": 0.18},
        },
        "user_targets": [
            ("cheek/elvs_high_chubby_cheekbones_1.target", 0.14),
            ("nose/jujube_nose_straight_columella.target", 0.10),
        ],
        "asym_targets": [
            ("asym/asym-brown-1-r.target.gz", 0.05),
            ("asym/asym-cheek-2-l.target.gz", 0.05),
            ("asym/asym-mouth-2-l.target.gz", 0.04),
        ],
        "default_skin": "skin_olive_golden_adult",
        "default_groom": "hair_sleek_lob_center",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_full_dramatic",
        "default_beard": None,
        "default_outfit": "outfit_sf_emerald_blouse_slacks",
        "default_iris_idx": 1,  # warm hazel
    },
    {
        "id": "sf_m_adult_black_athletic",
        "morph_name": "DNA_ID_sf_m_adult_black_athletic",
        "sex": "male",
        "age": 36,
        "height_m": 1.85,
        "macro": {
            "gender": 0.94,
            "age": 0.58,
            "muscle": 0.68,
            "weight": 0.52,
            "proportions": 0.54,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.04, "caucasian": 0.10, "african": 0.86},
        },
        "user_targets": [
            ("nose/elvs_nose_widening_1.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-brown-2-l.target.gz", 0.06),
            ("asym/asym-cheek-1-r.target.gz", 0.05),
            ("asym/asym-ear-1-r.target.gz", 0.05),
        ],
        "default_skin": "skin_deep_espresso_adult",
        "default_groom": "hair_high_top_fade",
        "default_eyebrow": "brow_bold_dense",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_goatee_trimmed",
        "default_outfit": "outfit_sf_charcoal_sweater_chinos",
        "default_iris_idx": 4,  # deep espresso
    },
    {
        "id": "sf_f_young_south_asian",
        "morph_name": "DNA_ID_sf_f_young_south_asian",
        "sex": "female",
        "age": 25,
        "height_m": 1.61,
        "macro": {
            "gender": 0.06,
            "age": 0.50,
            "muscle": 0.42,
            "weight": 0.42,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.48,
            "firmness": 0.62,
            "race": {"asian": 0.44, "caucasian": 0.34, "african": 0.22},
        },
        "user_targets": [
            ("nose/habanero_nostril_alar_rounding.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-eye-3-r.target.gz", 0.05),
            ("asym/asym-cheek-1-l.target.gz", 0.04),
            ("asym/asym-mouth-1-l.target.gz", 0.04),
        ],
        "default_skin": "skin_warm_caramel_young",
        "default_groom": "hair_high_bun_chignon",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_full_dramatic",
        "default_beard": None,
        "default_outfit": "outfit_sf_mustard_jacket_slim",
        "default_iris_idx": 0,  # warm brown
    },
    {
        "id": "sf_m_adult_middle_eastern",
        "morph_name": "DNA_ID_sf_m_adult_middle_eastern",
        "sex": "male",
        "age": 41,
        "height_m": 1.78,
        "macro": {
            "gender": 0.92,
            "age": 0.62,
            "muscle": 0.56,
            "weight": 0.54,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.16, "caucasian": 0.68, "african": 0.16},
        },
        "user_targets": [
            ("nose/jujube_greek_statue_nose.target", 0.16),
            ("ears/mindfront_ear_details.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-brown-1-l.target.gz", 0.05),
            ("asym/asym-nose-1-r.target.gz", 0.06),
            ("asym/asym-jaw-1-l.target.gz", 0.05),
        ],
        "default_skin": "skin_olive_golden_adult",
        "default_groom": "hair_swept_pompadour",
        "default_eyebrow": "brow_bold_dense",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_full_groomed",
        "default_outfit": "outfit_sf_navy_blazer_chinos",
        "default_iris_idx": 7,  # warm chestnut
    },
    {
        "id": "sf_f_mature_white_silver",
        "morph_name": "DNA_ID_sf_f_mature_white_silver",
        "sex": "female",
        "age": 63,
        "height_m": 1.67,
        "macro": {
            "gender": 0.14,
            "age": 0.80,
            "muscle": 0.40,
            "weight": 0.52,
            "proportions": 0.48,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.42,
            "race": {"asian": 0.06, "caucasian": 0.88, "african": 0.06},
        },
        "user_targets": [
            ("nose/jujube_nose_straight_columella.target", 0.10),
        ],
        "asym_targets": [
            ("asym/asym-eye-2-r.target.gz", 0.05),
            ("asym/asym-cheek-2-r.target.gz", 0.05),
            ("asym/asym-mouth-2-r.target.gz", 0.05),
        ],
        "default_skin": "skin_fair_mature_weathered",
        "default_groom": "hair_silver_pixie_cut",
        "default_eyebrow": "brow_soft_feathered",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_plum_cardigan_trousers",
        "default_iris_idx": 2,  # light blue
    },
    {
        "id": "sf_m_senior_east_asian",
        "morph_name": "DNA_ID_sf_m_senior_east_asian",
        "sex": "male",
        "age": 66,
        "height_m": 1.71,
        "macro": {
            "gender": 0.88,
            "age": 0.82,
            "muscle": 0.42,
            "weight": 0.48,
            "proportions": 0.50,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.84, "caucasian": 0.12, "african": 0.04},
        },
        "user_targets": [
            ("ears/mindfront_ear_in.target", 0.10),
        ],
        "asym_targets": [
            ("asym/asym-brown-2-r.target.gz", 0.05),
            ("asym/asym-cheek-1-l.target.gz", 0.06),
            ("asym/asym-nose-2-l.target.gz", 0.05),
        ],
        "default_skin": "skin_tan_mature_asian",
        "default_groom": "hair_receding_silver_crop",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": None,
        "default_outfit": "outfit_sf_oatmeal_shirt_slacks",
        "default_iris_idx": 4,  # dark brown
    },
    {
        "id": "sf_f_young_black_curls",
        "morph_name": "DNA_ID_sf_f_young_black_curls",
        "sex": "female",
        "age": 21,
        "height_m": 1.70,
        "macro": {
            "gender": 0.06,
            "age": 0.48,
            "muscle": 0.52,
            "weight": 0.44,
            "proportions": 0.54,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.64,
            "race": {"asian": 0.06, "caucasian": 0.14, "african": 0.80},
        },
        "user_targets": [
            ("cheek/elvs_high_chubby_cheekbones_1.target", 0.12),
        ],
        "asym_targets": [
            ("asym/asym-eye-1-r.target.gz", 0.05),
            ("asym/asym-cheek-2-l.target.gz", 0.04),
            ("asym/asym-ear-2-l.target.gz", 0.05),
        ],
        "default_skin": "skin_rich_mahogany_young",
        "default_groom": "hair_braided_crown_curls",
        "default_eyebrow": "brow_natural_arch",
        "default_eyelash": "lash_full_dramatic",
        "default_beard": None,
        "default_outfit": "outfit_sf_cobalt_tee_shorts",
        "default_iris_idx": 4,  # deep espresso
    },
    {
        "id": "sf_m_adult_white_nordic",
        "morph_name": "DNA_ID_sf_m_adult_white_nordic",
        "sex": "male",
        "age": 44,
        "height_m": 1.84,
        "macro": {
            "gender": 0.92,
            "age": 0.64,
            "muscle": 0.58,
            "weight": 0.52,
            "proportions": 0.52,
            "height": 0.50,
            "cupsize": 0.50,
            "firmness": 0.50,
            "race": {"asian": 0.04, "caucasian": 0.92, "african": 0.04},
        },
        "user_targets": [
            ("nose/jujube_greek_statue_nose.target", 0.14),
        ],
        "asym_targets": [
            ("asym/asym-eye-3-l.target.gz", 0.05),
            ("asym/asym-jaw-1-r.target.gz", 0.05),
            ("asym/asym-brown-1-r.target.gz", 0.05),
        ],
        "default_skin": "skin_fair_cool_adult",
        "default_groom": "hair_shaggy_surfer_flow",
        "default_eyebrow": "brow_full_straight",
        "default_eyelash": "lash_curved_natural",
        "default_beard": "beard_mustache_chevron",
        "default_outfit": "outfit_sf_rust_flannel_jeans",
        "default_iris_idx": 2,  # blue
    },
]

# Phase 1: 6 non-repeating 4K photographic skin sets combining CC0 MakeHuman skins + LPS 4K DSLR detail.
PHASE1_SKINS: list[dict[str, Any]] = [
    {
        "id": "skin_fair_warm_young",
        "res": 4096,
        "melanin": 62,
        "age_tier": 0,
        "sex_hint": "female",
        "has_freckles": True,
        "default_iris_idx": 4,
        "source_skin": "young_asian_female/young_lightskinned_female_diffuse3.png",
        "secondary_skin": "toigo_light_skin_female_freckles/young_lightskinned_female_diffuse_freckles.png",
        "secondary_blend": 0.22,
        "tone_mul": [0.97, 0.99, 1.00],
        "pore_strength": 1.12,
        "wrinkle_strength": 0.30,
        "roughness_bias": -0.02,
    },
    {
        "id": "skin_tan_bronze_adult",
        "res": 4096,
        "melanin": 122,
        "age_tier": 1,
        "sex_hint": "male",
        "has_freckles": False,
        "default_iris_idx": 0,
        "source_skin": "toigo_light_skin_male_bronze/young_lightskinned_male_diffuse_Bronze.png",
        "secondary_skin": "middleage_asian_male/middleage_lightskinned_male_diffuse2.png",
        "secondary_blend": 0.25,
        "tone_mul": [0.92, 0.91, 0.90],
        "pore_strength": 1.34,
        "wrinkle_strength": 0.72,
        "roughness_bias": 0.00,
    },
    {
        "id": "skin_deep_melanin_adult",
        "res": 4096,
        "melanin": 212,
        "age_tier": 1,
        "sex_hint": "female",
        "has_freckles": False,
        "default_iris_idx": 4,
        "source_skin": "young_african_female/young_darkskinned_female_diffuse.png",
        "secondary_skin": "middleage_african_female/middleage_darkskinned_female_diffuse.png",
        "secondary_blend": 0.25,
        "tone_mul": [0.95, 0.95, 0.96],
        "pore_strength": 1.00,
        "wrinkle_strength": 0.45,
        "roughness_bias": 0.03,
    },
    {
        "id": "skin_fair_mature_weathered",
        "res": 4096,
        "melanin": 52,
        "age_tier": 2,
        "sex_hint": "male",
        "has_freckles": True,
        "default_iris_idx": 6,
        "source_skin": "old_caucasian_male/old_lightskinned_male_diffuse.png",
        "secondary_skin": "mindfront_aksel_skin/Aksel_Skin_diffuse.png",
        "secondary_blend": 0.35,
        "tone_mul": [0.96, 0.98, 1.00],
        "pore_strength": 1.32,
        "wrinkle_strength": 1.15,
        "roughness_bias": 0.03,
    },
    {
        "id": "skin_medium_olive_mature",
        "res": 4096,
        "melanin": 144,
        "age_tier": 2,
        "sex_hint": "female",
        "has_freckles": False,
        "default_iris_idx": 7,
        "source_skin": "cutoff3d_indian_female_enhanced/indian_skin3e.png",
        "secondary_skin": "onlytheghosts_middle_aged_eurasian_female/middleage_eurasian_female_diffuse.png",
        "secondary_blend": 0.30,
        "tone_mul": [0.94, 0.94, 0.92],
        "pore_strength": 1.08,
        "wrinkle_strength": 0.85,
        "roughness_bias": 0.01,
    },
    {
        "id": "skin_brown_warm_young",
        "res": 4096,
        "melanin": 176,
        "age_tier": 0,
        "sex_hint": "male",
        "has_freckles": False,
        "default_iris_idx": 1,
        "source_skin": "young_african_male/young_darkskinned_male_diffuse.png",
        "secondary_skin": "toigo_light_skin_male_bronze/young_lightskinned_male_diffuse_Bronze.png",
        "secondary_blend": 0.32,
        "tone_mul": [0.98, 0.98, 0.97],
        "pore_strength": 1.05,
        "wrinkle_strength": 0.38,
        "roughness_bias": 0.02,
    },
    # --- Phase 2 Non-Repeating 4K Photographic Skin Sets (indices 6..13 -> 14 total!) ---
    {
        "id": "skin_fair_freckled_young",
        "res": 4096,
        "melanin": 46,
        "age_tier": 0,
        "sex_hint": "female",
        "has_freckles": True,
        "default_iris_idx": 3,
        "source_skin": "toigo_light_skin_female_freckles/young_lightskinned_female_diffuse_freckles.png",
        "secondary_skin": "darthfurby_caucasian_female/darthfurby_caucasian_female.png",
        "secondary_blend": 0.24,
        "tone_mul": [0.98, 0.98, 0.99],
        "pore_strength": 1.16,
        "wrinkle_strength": 0.28,
        "roughness_bias": -0.02,
    },
    {
        "id": "skin_light_warm_asian_young",
        "res": 4096,
        "melanin": 74,
        "age_tier": 0,
        "sex_hint": "male",
        "has_freckles": False,
        "default_iris_idx": 4,
        "source_skin": "young_asian_male/young_lightskinned_male_diffuse3.png",
        "secondary_skin": "young_asian_female/young_lightskinned_female_diffuse3.png",
        "secondary_blend": 0.20,
        "tone_mul": [0.96, 0.98, 0.99],
        "pore_strength": 1.18,
        "wrinkle_strength": 0.34,
        "roughness_bias": -0.01,
    },
    {
        "id": "skin_olive_golden_adult",
        "res": 4096,
        "melanin": 108,
        "age_tier": 1,
        "sex_hint": "unisex",
        "has_freckles": False,
        "default_iris_idx": 1,
        "source_skin": "callharvey3d_midtoned_female/harvey_midtoned_female_diffuse.png",
        "secondary_skin": "toigo_light_skin_female_bronze/young_lightskinned_female_diffuse_Bronze.png",
        "secondary_blend": 0.30,
        "tone_mul": [0.94, 0.94, 0.92],
        "pore_strength": 1.24,
        "wrinkle_strength": 0.64,
        "roughness_bias": 0.00,
    },
    {
        "id": "skin_deep_espresso_adult",
        "res": 4096,
        "melanin": 226,
        "age_tier": 1,
        "sex_hint": "male",
        "has_freckles": False,
        "default_iris_idx": 4,
        "source_skin": "mindfront_skin_male_african_middleage/skin_male_african_middleage.png",
        "secondary_skin": "young_african_male/young_darkskinned_male_diffuse.png",
        "secondary_blend": 0.25,
        "tone_mul": [0.94, 0.94, 0.95],
        "pore_strength": 1.10,
        "wrinkle_strength": 0.56,
        "roughness_bias": 0.04,
    },
    {
        "id": "skin_warm_caramel_young",
        "res": 4096,
        "melanin": 154,
        "age_tier": 0,
        "sex_hint": "female",
        "has_freckles": False,
        "default_iris_idx": 0,
        "source_skin": "cutoff3d_indian_female_enhanced/indian_skin3e.png",
        "secondary_skin": "young_african_female/young_darkskinned_female_diffuse.png",
        "secondary_blend": 0.14,
        "tone_mul": [0.96, 0.95, 0.93],
        "pore_strength": 1.06,
        "wrinkle_strength": 0.34,
        "roughness_bias": 0.01,
    },
    {
        "id": "skin_tan_mature_asian",
        "res": 4096,
        "melanin": 96,
        "age_tier": 2,
        "sex_hint": "male",
        "has_freckles": False,
        "default_iris_idx": 4,
        "source_skin": "old_asian_male/old_lightskinned_male_diffuse2.png",
        "secondary_skin": "middleage_asian_male/middleage_lightskinned_male_diffuse2.png",
        "secondary_blend": 0.35,
        "tone_mul": [0.95, 0.96, 0.96],
        "pore_strength": 1.28,
        "wrinkle_strength": 1.12,
        "roughness_bias": 0.02,
    },
    {
        "id": "skin_rich_mahogany_young",
        "res": 4096,
        "melanin": 204,
        "age_tier": 0,
        "sex_hint": "female",
        "has_freckles": False,
        "default_iris_idx": 4,
        "source_skin": "young_african_female/young_darkskinned_female_diffuse.png",
        "secondary_skin": "young_african_male/young_darkskinned_male_diffuse.png",
        "secondary_blend": 0.18,
        "tone_mul": [0.97, 0.96, 0.96],
        "pore_strength": 1.02,
        "wrinkle_strength": 0.32,
        "roughness_bias": 0.03,
    },
    {
        "id": "skin_fair_cool_adult",
        "res": 4096,
        "melanin": 56,
        "age_tier": 1,
        "sex_hint": "male",
        "has_freckles": True,
        "default_iris_idx": 2,
        "source_skin": "middleage_caucasian_male/middleage_lightskinned_male_diffuse.png",
        "secondary_skin": "mindfront_aksel_skin/Aksel_Skin_diffuse.png",
        "secondary_blend": 0.26,
        "tone_mul": [0.96, 0.98, 1.00],
        "pore_strength": 1.28,
        "wrinkle_strength": 0.72,
        "roughness_bias": 0.01,
    },
]

# Phase 1 + Phase 2: 40 modular thickened tailored pieces -> 26 curated SF outfits (`sex_hint` tagged!).
# cloth_kind matches eo_agents: 0=cotton, 1=knit, 2=denim, 3=wool
PHASE1_WARDROBE_PIECES: list[dict[str, Any]] = [
    # --- Phase 1 Pieces (indices 0..17, preserved bit-for-bit!) ---
    {"id": "upper_trench_knit", "slot": "upper", "sex_hint": "unisex", "style": "trench_knit", "cloth_kind": 3, "default_dye_rgb": [0.46, 0.38, 0.28], "inner_rgb": [0.11, 0.12, 0.14], "fabric": "twill_wool"},
    {"id": "upper_denim_jacket", "slot": "upper", "sex_hint": "male", "style": "denim_henley", "cloth_kind": 2, "default_dye_rgb": [0.14, 0.21, 0.34], "inner_rgb": [0.68, 0.67, 0.65], "fabric": "raw_denim"},
    {"id": "upper_wool_blazer", "slot": "upper", "sex_hint": "unisex", "style": "wool_blazer", "cloth_kind": 3, "default_dye_rgb": [0.15, 0.17, 0.21], "inner_rgb": [0.82, 0.84, 0.87], "fabric": "herringbone_wool"},
    {"id": "upper_quilted_jacket", "slot": "upper", "sex_hint": "unisex", "style": "quilted_hoodie", "cloth_kind": 0, "default_dye_rgb": [0.16, 0.24, 0.21], "inner_rgb": [0.24, 0.25, 0.27], "fabric": "quilted_ripstop"},
    {"id": "upper_knit_cardigan", "slot": "upper", "sex_hint": "female", "style": "knit_cardigan", "cloth_kind": 1, "default_dye_rgb": [0.44, 0.22, 0.19], "inner_rgb": [0.85, 0.82, 0.77], "fabric": "ribbed_knit"},
    {"id": "upper_twill_bomber", "slot": "upper", "sex_hint": "unisex", "style": "twill_bomber", "cloth_kind": 0, "default_dye_rgb": [0.22, 0.26, 0.20], "inner_rgb": [0.12, 0.14, 0.18], "fabric": "cotton_twill"},
    {"id": "lower_slim_trousers", "slot": "lower", "sex_hint": "unisex", "style": "slim_trousers", "cloth_kind": 3, "default_dye_rgb": [0.13, 0.14, 0.16], "fabric": "twill_wool"},
    {"id": "lower_tailored_chinos", "slot": "lower", "sex_hint": "male", "style": "tailored_chinos", "cloth_kind": 0, "default_dye_rgb": [0.48, 0.42, 0.33], "fabric": "cotton_twill"},
    {"id": "lower_dress_slacks", "slot": "lower", "sex_hint": "unisex", "style": "dress_slacks", "cloth_kind": 3, "default_dye_rgb": [0.17, 0.18, 0.22], "fabric": "herringbone_wool"},
    {"id": "lower_selvedge_jeans", "slot": "lower", "sex_hint": "unisex", "style": "selvedge_jeans", "cloth_kind": 2, "default_dye_rgb": [0.10, 0.14, 0.24], "fabric": "raw_denim"},
    {"id": "lower_wide_trousers", "slot": "lower", "sex_hint": "unisex", "style": "wide_trousers", "cloth_kind": 3, "default_dye_rgb": [0.26, 0.23, 0.21], "fabric": "twill_wool"},
    {"id": "lower_cargo_trousers", "slot": "lower", "sex_hint": "unisex", "style": "cargo_trousers", "cloth_kind": 0, "default_dye_rgb": [0.24, 0.25, 0.21], "fabric": "cotton_twill"},
    {"id": "shoe_chelsea_boot", "slot": "footwear", "sex_hint": "unisex", "style": "chelsea_boot", "cloth_kind": 0, "default_dye_rgb": [0.10, 0.08, 0.07], "fabric": "pebbled_leather"},
    {"id": "shoe_low_sneaker", "slot": "footwear", "sex_hint": "unisex", "style": "low_sneaker", "cloth_kind": 0, "default_dye_rgb": [0.76, 0.74, 0.70], "fabric": "cotton_twill"},
    {"id": "shoe_oxford_derby", "slot": "footwear", "sex_hint": "unisex", "style": "oxford_derby", "cloth_kind": 0, "default_dye_rgb": [0.18, 0.11, 0.07], "fabric": "pebbled_leather"},
    {"id": "shoe_sf_runner", "slot": "footwear", "sex_hint": "unisex", "style": "sf_runner", "cloth_kind": 1, "default_dye_rgb": [0.20, 0.22, 0.26], "fabric": "ribbed_knit"},
    {"id": "shoe_leather_loafer", "slot": "footwear", "sex_hint": "unisex", "style": "leather_loafer", "cloth_kind": 0, "default_dye_rgb": [0.24, 0.12, 0.09], "fabric": "pebbled_leather"},
    {"id": "shoe_lug_boot", "slot": "footwear", "sex_hint": "unisex", "style": "lug_boot", "cloth_kind": 0, "default_dye_rgb": [0.30, 0.21, 0.13], "fabric": "pebbled_leather"},
    # --- Phase 2 New Modular Uppers (14 pieces -> 20 total uppers!) ---
    {"id": "upper_coral_scoop_tee", "slot": "upper", "sex_hint": "female", "style": "scoop_tee", "cloth_kind": 0, "default_dye_rgb": [0.58, 0.24, 0.19], "fabric": "cotton_jersey"},
    {"id": "upper_cobalt_scoop_tee", "slot": "upper", "sex_hint": "female", "style": "scoop_tee", "cloth_kind": 0, "default_dye_rgb": [0.13, 0.25, 0.48], "fabric": "cotton_jersey"},
    {"id": "upper_slate_crew_tee", "slot": "upper", "sex_hint": "unisex", "style": "crew_tee", "cloth_kind": 0, "default_dye_rgb": [0.24, 0.28, 0.33], "fabric": "cotton_jersey"},
    {"id": "upper_ivory_crew_tee", "slot": "upper", "sex_hint": "unisex", "style": "crew_tee", "cloth_kind": 0, "default_dye_rgb": [0.74, 0.72, 0.67], "fabric": "cotton_jersey"},
    {"id": "upper_forest_fitted_tee", "slot": "upper", "sex_hint": "male", "style": "fitted_tee", "cloth_kind": 0, "default_dye_rgb": [0.12, 0.23, 0.17], "fabric": "cotton_jersey"},
    {"id": "upper_burgundy_fitted_tee", "slot": "upper", "sex_hint": "male", "style": "fitted_tee", "cloth_kind": 0, "default_dye_rgb": [0.34, 0.11, 0.14], "fabric": "cotton_jersey"},
    {"id": "upper_emerald_silk_blouse", "slot": "upper", "sex_hint": "female", "style": "silk_blouse", "cloth_kind": 1, "default_dye_rgb": [0.11, 0.29, 0.24], "fabric": "silk_cotton"},
    {"id": "upper_cream_silk_blouse", "slot": "upper", "sex_hint": "female", "style": "silk_blouse", "cloth_kind": 1, "default_dye_rgb": [0.72, 0.67, 0.58], "fabric": "silk_cotton"},
    {"id": "upper_rust_flannel_shirt", "slot": "upper", "sex_hint": "male", "style": "flannel_shirt", "cloth_kind": 0, "default_dye_rgb": [0.46, 0.20, 0.12], "fabric": "brushed_flannel"},
    {"id": "upper_oatmeal_oxford_shirt", "slot": "upper", "sex_hint": "unisex", "style": "oxford_shirt", "cloth_kind": 0, "default_dye_rgb": [0.64, 0.59, 0.50], "fabric": "oxford_cotton"},
    {"id": "upper_charcoal_crew_knit", "slot": "upper", "sex_hint": "unisex", "style": "crew_knit", "cloth_kind": 1, "default_dye_rgb": [0.16, 0.17, 0.19], "fabric": "merino_knit"},
    {"id": "upper_plum_crew_knit", "slot": "upper", "sex_hint": "female", "style": "crew_knit", "cloth_kind": 1, "default_dye_rgb": [0.30, 0.15, 0.24], "fabric": "cashmere_knit"},
    {"id": "upper_navy_wool_blazer", "slot": "upper", "sex_hint": "unisex", "style": "wool_blazer", "cloth_kind": 3, "default_dye_rgb": [0.11, 0.16, 0.28], "fabric": "herringbone_wool"},
    {"id": "upper_mustard_field_jacket", "slot": "upper", "sex_hint": "unisex", "style": "field_jacket", "cloth_kind": 3, "default_dye_rgb": [0.54, 0.39, 0.14], "fabric": "twill_wool"},
    {"id": "upper_espresso_field_jacket", "slot": "upper", "sex_hint": "unisex", "style": "field_jacket", "cloth_kind": 3, "default_dye_rgb": [0.22, 0.15, 0.11], "fabric": "twill_wool"},
    {"id": "upper_sage_chambray_shirt", "slot": "upper", "sex_hint": "male", "style": "chambray_shirt", "cloth_kind": 2, "default_dye_rgb": [0.26, 0.34, 0.27], "fabric": "chambray"},
    # --- Phase 2 New Modular Lowers (6 pieces -> 12 total lowers!) ---
    {"id": "lower_athletic_leggings", "slot": "lower", "sex_hint": "female", "style": "athletic_leggings", "cloth_kind": 1, "default_dye_rgb": [0.09, 0.09, 0.11], "fabric": "matte_jersey"},
    {"id": "lower_denim_shorts", "slot": "lower", "sex_hint": "female", "style": "denim_shorts", "cloth_kind": 2, "default_dye_rgb": [0.17, 0.26, 0.40], "fabric": "raw_denim"},
    {"id": "lower_navy_dress_slacks", "slot": "lower", "sex_hint": "unisex", "style": "dress_slacks", "cloth_kind": 3, "default_dye_rgb": [0.11, 0.15, 0.25], "fabric": "herringbone_wool"},
    {"id": "lower_stone_chinos", "slot": "lower", "sex_hint": "male", "style": "tailored_chinos", "cloth_kind": 0, "default_dye_rgb": [0.56, 0.52, 0.44], "fabric": "cotton_twill"},
    {"id": "lower_black_denim_jeans", "slot": "lower", "sex_hint": "unisex", "style": "selvedge_jeans", "cloth_kind": 2, "default_dye_rgb": [0.09, 0.10, 0.12], "fabric": "raw_denim"},
    {"id": "lower_olive_cargo_pants", "slot": "lower", "sex_hint": "unisex", "style": "cargo_trousers", "cloth_kind": 0, "default_dye_rgb": [0.19, 0.23, 0.17], "fabric": "cotton_twill"},
    # --- Phase 2 New Footwear (4 pieces -> 10 total footwear!) ---
    {"id": "shoe_espresso_slipon", "slot": "footwear", "sex_hint": "unisex", "style": "espresso_slipon", "cloth_kind": 0, "default_dye_rgb": [0.19, 0.12, 0.08], "fabric": "pebbled_leather"},
    {"id": "shoe_tan_suede_boot", "slot": "footwear", "sex_hint": "unisex", "style": "chelsea_boot", "cloth_kind": 0, "default_dye_rgb": [0.46, 0.33, 0.20], "fabric": "suede_leather"},
    {"id": "shoe_white_court_sneaker", "slot": "footwear", "sex_hint": "unisex", "style": "court_sneaker", "cloth_kind": 0, "default_dye_rgb": [0.76, 0.75, 0.72], "fabric": "cotton_canvas"},
    {"id": "shoe_oxblood_loafer", "slot": "footwear", "sex_hint": "unisex", "style": "leather_loafer", "cloth_kind": 0, "default_dye_rgb": [0.27, 0.09, 0.09], "fabric": "pebbled_leather"},
]

PHASE1_OUTFITS: list[dict[str, str]] = [
    # --- Phase 1 Curated Outfits (indices 0..5, preserved bit-for-bit!) ---
    {"id": "outfit_sf_trench_knit", "sex_hint": "unisex", "upper": "upper_trench_knit", "lower": "lower_slim_trousers", "footwear": "shoe_chelsea_boot"},
    {"id": "outfit_sf_denim_henley", "sex_hint": "male", "upper": "upper_denim_jacket", "lower": "lower_tailored_chinos", "footwear": "shoe_low_sneaker"},
    {"id": "outfit_sf_blazer_shirt", "sex_hint": "unisex", "upper": "upper_wool_blazer", "lower": "lower_dress_slacks", "footwear": "shoe_oxford_derby"},
    {"id": "outfit_sf_puffer_hoodie", "sex_hint": "unisex", "upper": "upper_quilted_jacket", "lower": "lower_selvedge_jeans", "footwear": "shoe_sf_runner"},
    {"id": "outfit_sf_cardigan_blouse", "sex_hint": "female", "upper": "upper_knit_cardigan", "lower": "lower_wide_trousers", "footwear": "shoe_leather_loafer"},
    {"id": "outfit_sf_bomber_polo", "sex_hint": "unisex", "upper": "upper_twill_bomber", "lower": "lower_cargo_trousers", "footwear": "shoe_lug_boot"},
    # --- Phase 2 City-Wide SF Outfits (indices 6..25 -> 26 total outfits!) ---
    {"id": "outfit_sf_coral_tee_leggings", "sex_hint": "female", "upper": "upper_coral_scoop_tee", "lower": "lower_athletic_leggings", "footwear": "shoe_white_court_sneaker"},
    {"id": "outfit_sf_slate_tee_jeans", "sex_hint": "unisex", "upper": "upper_slate_crew_tee", "lower": "lower_black_denim_jeans", "footwear": "shoe_low_sneaker"},
    {"id": "outfit_sf_emerald_blouse_slacks", "sex_hint": "female", "upper": "upper_emerald_silk_blouse", "lower": "lower_slim_trousers", "footwear": "shoe_oxblood_loafer"},
    {"id": "outfit_sf_charcoal_sweater_chinos", "sex_hint": "male", "upper": "upper_charcoal_crew_knit", "lower": "lower_stone_chinos", "footwear": "shoe_tan_suede_boot"},
    {"id": "outfit_sf_mustard_jacket_slim", "sex_hint": "female", "upper": "upper_mustard_field_jacket", "lower": "lower_athletic_leggings", "footwear": "shoe_chelsea_boot"},
    {"id": "outfit_sf_navy_blazer_chinos", "sex_hint": "male", "upper": "upper_navy_wool_blazer", "lower": "lower_stone_chinos", "footwear": "shoe_oxford_derby"},
    {"id": "outfit_sf_plum_cardigan_trousers", "sex_hint": "female", "upper": "upper_plum_crew_knit", "lower": "lower_wide_trousers", "footwear": "shoe_espresso_slipon"},
    {"id": "outfit_sf_oatmeal_shirt_slacks", "sex_hint": "unisex", "upper": "upper_oatmeal_oxford_shirt", "lower": "lower_navy_dress_slacks", "footwear": "shoe_espresso_slipon"},
    {"id": "outfit_sf_cobalt_tee_shorts", "sex_hint": "female", "upper": "upper_cobalt_scoop_tee", "lower": "lower_denim_shorts", "footwear": "shoe_white_court_sneaker"},
    {"id": "outfit_sf_rust_flannel_jeans", "sex_hint": "male", "upper": "upper_rust_flannel_shirt", "lower": "lower_selvedge_jeans", "footwear": "shoe_lug_boot"},
    {"id": "outfit_sf_ivory_tee_olive", "sex_hint": "unisex", "upper": "upper_ivory_crew_tee", "lower": "lower_olive_cargo_pants", "footwear": "shoe_sf_runner"},
    {"id": "outfit_sf_forest_tee_black", "sex_hint": "male", "upper": "upper_forest_fitted_tee", "lower": "lower_black_denim_jeans", "footwear": "shoe_white_court_sneaker"},
    {"id": "outfit_sf_burgundy_tee_chinos", "sex_hint": "male", "upper": "upper_burgundy_fitted_tee", "lower": "lower_tailored_chinos", "footwear": "shoe_espresso_slipon"},
    {"id": "outfit_sf_cream_blouse_navy", "sex_hint": "female", "upper": "upper_cream_silk_blouse", "lower": "lower_navy_dress_slacks", "footwear": "shoe_leather_loafer"},
    {"id": "outfit_sf_espresso_jacket_black", "sex_hint": "unisex", "upper": "upper_espresso_field_jacket", "lower": "lower_black_denim_jeans", "footwear": "shoe_tan_suede_boot"},
    {"id": "outfit_sf_sage_chambray_olive", "sex_hint": "male", "upper": "upper_sage_chambray_shirt", "lower": "lower_olive_cargo_pants", "footwear": "shoe_lug_boot"},
    {"id": "outfit_sf_navy_blazer_dress", "sex_hint": "unisex", "upper": "upper_navy_wool_blazer", "lower": "lower_navy_dress_slacks", "footwear": "shoe_oxblood_loafer"},
    {"id": "outfit_sf_coral_tee_shorts", "sex_hint": "female", "upper": "upper_coral_scoop_tee", "lower": "lower_denim_shorts", "footwear": "shoe_low_sneaker"},
    {"id": "outfit_sf_plum_knit_leggings", "sex_hint": "female", "upper": "upper_plum_crew_knit", "lower": "lower_athletic_leggings", "footwear": "shoe_tan_suede_boot"},
    {"id": "outfit_sf_charcoal_knit_slacks", "sex_hint": "unisex", "upper": "upper_charcoal_crew_knit", "lower": "lower_dress_slacks", "footwear": "shoe_chelsea_boot"},
]

# Phase 1 + Phase 2: 26 scalp hairstyles + 4 eyebrows + 2 curved eyelashes + 6 facial-hair grooms = 38 total!
GROOM_KIND_CODE: dict[str, int] = {
    "scalp_hair": 0,
    "eyebrow": 1,
    "eyelash": 2,
    "facial_stubble": 3,
    "facial_beard": 4,
}

PHASE1_GROOMS: list[dict[str, Any]] = [
    # --- Phase 1 Grooms (indices 0..11, preserved bit-for-bit!) ---
    {"id": "hair_ponytail_swept", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 28500, "verts_per_strand": 12, "default_color_lin": [0.022, 0.017, 0.014]},
    {"id": "hair_textured_fade", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 22000, "verts_per_strand": 8, "default_color_lin": [0.032, 0.022, 0.016]},
    {"id": "hair_coiled_afro_taper", "kind": "scalp_hair", "sex_hint": "unisex", "strand_count": 26000, "verts_per_strand": 10, "default_color_lin": [0.018, 0.015, 0.013]},
    {"id": "hair_mature_side_part", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 22000, "verts_per_strand": 9, "default_color_lin": [0.155, 0.152, 0.148]},
    {"id": "hair_wavy_bob", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 27500, "verts_per_strand": 11, "default_color_lin": [0.028, 0.016, 0.011]},
    {"id": "hair_curly_crop", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 23500, "verts_per_strand": 10, "default_color_lin": [0.032, 0.022, 0.015]},
    {"id": "brow_natural_arch", "kind": "eyebrow", "sex_hint": "female", "strand_count": 2150, "verts_per_strand": 5, "default_color_lin": [0.024, 0.018, 0.014]},
    {"id": "brow_full_straight", "kind": "eyebrow", "sex_hint": "male", "strand_count": 2350, "verts_per_strand": 5, "default_color_lin": [0.028, 0.020, 0.015]},
    {"id": "lash_curved_natural", "kind": "eyelash", "sex_hint": "unisex", "strand_count": 380, "verts_per_strand": 5, "default_color_lin": [0.012, 0.010, 0.009]},
    {"id": "beard_short_stubble", "kind": "facial_stubble", "sex_hint": "male", "strand_count": 5500, "verts_per_strand": 3, "default_color_lin": [0.028, 0.021, 0.016]},
    {"id": "beard_trimmed_box", "kind": "facial_beard", "sex_hint": "male", "strand_count": 9500, "verts_per_strand": 6, "default_color_lin": [0.030, 0.022, 0.016]},
    {"id": "beard_full_textured", "kind": "facial_beard", "sex_hint": "male", "strand_count": 12000, "verts_per_strand": 8, "default_color_lin": [0.145, 0.140, 0.136]},
    # --- Phase 2 New Scalp Hairstyles (indices 12..31 -> 26 total scalp hairstyles!) ---
    {"id": "hair_long_layered_waves", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24000, "verts_per_strand": 11, "default_color_lin": [0.185, 0.072, 0.026]},
    {"id": "hair_korean_two_block", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 22000, "verts_per_strand": 9, "default_color_lin": [0.016, 0.014, 0.013]},
    {"id": "hair_sleek_lob_center", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24500, "verts_per_strand": 11, "default_color_lin": [0.026, 0.018, 0.014]},
    {"id": "hair_high_top_fade", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 22000, "verts_per_strand": 9, "default_color_lin": [0.016, 0.014, 0.012]},
    {"id": "hair_high_bun_chignon", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24500, "verts_per_strand": 12, "default_color_lin": [0.018, 0.015, 0.013]},
    {"id": "hair_swept_pompadour", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 21500, "verts_per_strand": 9, "default_color_lin": [0.028, 0.019, 0.014]},
    {"id": "hair_silver_pixie_cut", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 21500, "verts_per_strand": 9, "default_color_lin": [0.220, 0.215, 0.210]},
    {"id": "hair_receding_silver_crop", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 19500, "verts_per_strand": 8, "default_color_lin": [0.125, 0.122, 0.118]},
    {"id": "hair_braided_crown_curls", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24500, "verts_per_strand": 10, "default_color_lin": [0.018, 0.014, 0.012]},
    {"id": "hair_shaggy_surfer_flow", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 23000, "verts_per_strand": 10, "default_color_lin": [0.255, 0.168, 0.072]},
    {"id": "hair_buzz_cut_fade", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 19000, "verts_per_strand": 5, "default_color_lin": [0.044, 0.030, 0.020]},
    {"id": "hair_french_bob_bangs", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24000, "verts_per_strand": 10, "default_color_lin": [0.078, 0.044, 0.025]},
    {"id": "hair_low_chignon_bun", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24000, "verts_per_strand": 12, "default_color_lin": [0.115, 0.068, 0.036]},
    {"id": "hair_slick_back_undercut", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 21500, "verts_per_strand": 9, "default_color_lin": [0.056, 0.034, 0.020]},
    {"id": "hair_curly_shag_lob", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24000, "verts_per_strand": 11, "default_color_lin": [0.275, 0.185, 0.082]},
    {"id": "hair_classic_ivy_league", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 20500, "verts_per_strand": 8, "default_color_lin": [0.195, 0.142, 0.082]},
    {"id": "hair_side_swept_pixie", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 21500, "verts_per_strand": 9, "default_color_lin": [0.092, 0.040, 0.026]},
    {"id": "hair_dreadlock_crop", "kind": "scalp_hair", "sex_hint": "unisex", "strand_count": 22500, "verts_per_strand": 10, "default_color_lin": [0.017, 0.014, 0.012]},
    {"id": "hair_shoulder_curtain_waves", "kind": "scalp_hair", "sex_hint": "female", "strand_count": 24500, "verts_per_strand": 11, "default_color_lin": [0.135, 0.082, 0.042]},
    {"id": "hair_salt_pepper_waves", "kind": "scalp_hair", "sex_hint": "male", "strand_count": 22000, "verts_per_strand": 9, "default_color_lin": [0.110, 0.106, 0.102]},
    # --- Phase 2 New Brows, Lashes & Facial Hair (indices 32..37 -> 38 total grooms!) ---
    {"id": "brow_soft_feathered", "kind": "eyebrow", "sex_hint": "female", "strand_count": 1950, "verts_per_strand": 5, "default_color_lin": [0.130, 0.085, 0.052]},
    {"id": "brow_bold_dense", "kind": "eyebrow", "sex_hint": "male", "strand_count": 2550, "verts_per_strand": 5, "default_color_lin": [0.022, 0.016, 0.013]},
    {"id": "lash_full_dramatic", "kind": "eyelash", "sex_hint": "female", "strand_count": 460, "verts_per_strand": 5, "default_color_lin": [0.010, 0.008, 0.008]},
    {"id": "beard_goatee_trimmed", "kind": "facial_beard", "sex_hint": "male", "strand_count": 6200, "verts_per_strand": 6, "default_color_lin": [0.020, 0.016, 0.013]},
    {"id": "beard_full_groomed", "kind": "facial_beard", "sex_hint": "male", "strand_count": 11500, "verts_per_strand": 7, "default_color_lin": [0.026, 0.019, 0.014]},
    {"id": "beard_mustache_chevron", "kind": "facial_beard", "sex_hint": "male", "strand_count": 3200, "verts_per_strand": 5, "default_color_lin": [0.175, 0.118, 0.055]},
]


# ---------------------------------------------------------------------------
# Coordinate & math helpers (Blender Z-up -Y fwd <-> glTF Y-up +Z fwd)
# ---------------------------------------------------------------------------

def blender_to_gltf_vec(v: np.ndarray) -> np.ndarray:
    """Right-handed -90 deg X rotation: (x, y, z)_blender -> (x, z, -y)_gltf."""
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = v[..., 2]
    out[..., 2] = -v[..., 1]
    return out


def gltf_to_blender_vec(v: np.ndarray) -> np.ndarray:
    """Inverse right-handed +90 deg X rotation: (x, y, z)_gltf -> (x, -z, y)_blender."""
    out = np.empty_like(v)
    out[..., 0] = v[..., 0]
    out[..., 1] = -v[..., 2]
    out[..., 2] = v[..., 1]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion product in glTF (x, y, z, w) convention."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_norm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def trs_to_mat4(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    rm = quat_to_mat3(r)
    m[:3, 0] = rm[:, 0] * s[0]
    m[:3, 1] = rm[:, 1] * s[1]
    m[:3, 2] = rm[:, 2] * s[2]
    m[:3, 3] = t
    return m


def compute_bip01_world(nodes: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Compute 4x4 world matrices for a list of Bip01 node dicts (parent before child)."""
    world: dict[str, np.ndarray] = {}
    for nd in nodes:
        local = trs_to_mat4(
            np.asarray(nd["t"], dtype=np.float64),
            np.asarray(nd["r"], dtype=np.float64),
            np.asarray(nd["s"], dtype=np.float64),
        )
        par = nd["parent"]
        world[nd["name"]] = world[par] @ local if par is not None else local
    return world


def fit_bip01_nodes_to_positions(target_world_gltf: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Build exact 56-node Rocketbox Bip01 hierarchy preserving Rocketbox local rest
    rotations `r` (0.00 deg axis error on all 326 Rocketbox clips!) while matching
    exact fitted world joint positions in glTF Y-up metres.
    """
    nodes: list[dict[str, Any]] = []
    world: dict[str, np.ndarray] = {}
    for name, parent, ref_t, ref_r, ref_s in ROCKETBOX_BIP01_NODES:
        r = quat_norm(np.asarray(ref_r, dtype=np.float64))
        s = np.asarray(ref_s, dtype=np.float64)
        if name == "Bip01":
            pelv = target_world_gltf.get("Bip01 Pelvis", np.array([0.0, ref_t[1], 0.0]))
            t = np.array([0.0, float(pelv[1]), 0.0], dtype=np.float64)
        elif name == "Bip01 Pelvis":
            pelv = target_world_gltf.get("Bip01 Pelvis")
            if pelv is not None:
                inv_p = np.linalg.inv(world[parent])
                t = (inv_p @ np.array([pelv[0], pelv[1], pelv[2], 1.0]))[:3]
            else:
                t = np.zeros(3, dtype=np.float64)
        elif name in target_world_gltf and parent is not None:
            p_world = np.asarray(target_world_gltf[name], dtype=np.float64)
            inv_p = np.linalg.inv(world[parent])
            t = (inv_p @ np.array([p_world[0], p_world[1], p_world[2], 1.0]))[:3]
        else:
            t = np.asarray(ref_t, dtype=np.float64)

        local = trs_to_mat4(t, r, s)
        world[name] = world[parent] @ local if parent is not None else local
        nodes.append({
            "name": name,
            "parent": parent,
            "t": [float(x) for x in t],
            "r": [float(x) for x in r],
            "s": [float(x) for x in s],
        })
    return nodes


# ---------------------------------------------------------------------------
# Fast deterministic PNG writer (pure stdlib + NumPy, zero external deps)
# ---------------------------------------------------------------------------

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png_bytes(img_u8: np.ndarray, compress_level: int = 3) -> bytes:
    """Encode a HxWx3 (RGB) or HxWx4 (RGBA) uint8 array (top-to-bottom) as PNG bytes."""
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx(3|4) uint8 array, got {arr.shape}")
    h, w, c = arr.shape
    color_type = 2 if c == 3 else 6
    # Use Sub filter (type 1) along rows for smaller, faster skin/normal PNGs,
    # or None filter (0) which compresses cleanly and rapidly with NumPy.
    raw = np.empty((h, 1 + w * c), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * c)
    idat = zlib.compress(raw.tobytes(), level=compress_level)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def write_png(path: str | os.PathLike[str], img_u8: np.ndarray, compress_level: int = 3) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(encode_png_bytes(img_u8, compress_level=compress_level))


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
