# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public API for DPSynth."""

# pylint: disable=g-importing-member,g-bad-import-order,g-import-not-at-top
__version__ = '0.5.0'

# Subpackages and legacy module aliases.
from dpsynth import core
from dpsynth import relational

domain = core.domain

# Domain and schema specification.
AttributeType = core.AttributeType
CategoricalAttribute = core.CategoricalAttribute
Constraint = core.Constraint
FreeFormTextAttribute = core.FreeFormTextAttribute
NumericalAttribute = core.NumericalAttribute
OpenSetCategoricalAttribute = core.OpenSetCategoricalAttribute
Schema = core.Schema

# Core mechanism lifecycle and utilities.
CalibratedMechanism = core.CalibratedMechanism
MechanismConfig = core.MechanismConfig
calibrate = core.calibrate
checkpoint = core.checkpoint
from_yaml = core.from_yaml
to_yaml = core.to_yaml
with_group_size = core.with_group_size

# Privacy and auditing reports.
AuditReport = core.AuditReport
PrivacyReport = core.PrivacyReport
TradeOffCurve = core.TradeOffCurve

# Base discrete mechanisms.
from dpsynth.statistical.base.aim import AIMConfig
from dpsynth.statistical.base.direct import DirectConfig
from dpsynth.statistical.base.independent import IndependentConfig
from dpsynth.statistical.base.mst import MSTConfig
from dpsynth.statistical.base.swift import SWIFTConfig
from dpsynth.statistical.discrete import DiscreteConfig
from dpsynth.statistical.discrete import DiscreteMechanism
from dpsynth.statistical.discrete import DiscreteSynthesizer

# Single-table tabular synthesis.
from dpsynth.statistical._tabular import DataGenerationResult
from dpsynth.statistical._tabular import TabularCodec
from dpsynth.statistical._tabular import TabularConfig
from dpsynth.statistical._tabular import TabularMechanism
from dpsynth.statistical._tabular import TabularSynthesizer
from dpsynth.statistical.postprocessing import generate_synthetic_data_from_marginals

# Multi-table relational synthesis.
ForeignKeyRelation = relational.ForeignKeyRelation
MultiDataGenerationResult = relational.MultiDataGenerationResult
MultiTableConfig = relational.MultiTableConfig
MultiTableMechanism = relational.MultiTableMechanism
MultiTableSynthesizer = relational.MultiTableSynthesizer

# Subpackages with optional heavyweight dependencies (such as dpsynth.pipeline,
# dpsynth.training, and dpsynth.adapters) are intentionally not imported here
# so they are loaded lazily only when explicitly imported by the caller.

# Route MBI callback logs (which use print-style formatting) to
# absl.logging.info.
from absl import logging
import mbi

if hasattr(mbi, 'callbacks') and hasattr(mbi.callbacks, 'set_log_fn'):
  mbi.callbacks.set_log_fn(
      lambda *args, sep=' ', **kwargs: logging.info(
          sep.join(str(a) for a in args)
      )
  )

__all__ = [
    'AIMConfig',
    'AttributeType',
    'AuditReport',
    'CalibratedMechanism',
    'CategoricalAttribute',
    'Constraint',
    'DataGenerationResult',
    'DirectConfig',
    'DiscreteMechanism',
    'DiscreteSynthesizer',
    'ForeignKeyRelation',
    'FreeFormTextAttribute',
    'IndependentConfig',
    'MSTConfig',
    'MechanismConfig',
    'MultiDataGenerationResult',
    'MultiTableMechanism',
    'MultiTableSynthesizer',
    'NumericalAttribute',
    'OpenSetCategoricalAttribute',
    'PrivacyReport',
    'SWIFTConfig',
    'Schema',
    'TabularCodec',
    'TabularMechanism',
    'TabularSynthesizer',
    'TradeOffCurve',
    'calibrate',
    'checkpoint',
    'from_yaml',
    'generate_synthetic_data_from_marginals',
    'relational',
    'to_yaml',
    'with_group_size',
]
