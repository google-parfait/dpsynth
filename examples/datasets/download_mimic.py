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

"""Downloads the MIMIC-IV Clinical Database Demo v2.2 tables from PhysioNet.

By default this script downloads the 9 open-access tables used by
``examples/summarize_mimic.py`` from the 100-patient MIMIC-IV Clinical
Database Demo v2.2 (~2.6 MB total, no credentials required) into
``examples/datasets/mimic/`` (preserving the ``hosp/`` and ``icu/`` layout).

The 100-patient demo is intended for quick end-to-end smoke tests. For realistic
privacy-utility evaluation on the full MIMIC-IV v3.1 dataset (which uses the
same ``hosp/`` and ``icu/`` file layout), obtain credentialed access on
PhysioNet:

1. Create a credentialed PhysioNet account:
   https://physionet.org/login/?next=/settings/credentialing/
2. Complete the CITI Data or Specimens Only Research training:
   https://physionet.org/content/mimiciv/view-required-training/3.1/#1
3. Sign the PhysioNet Credentialed Health Data Use Agreement and request access
   on the MIMIC-IV v3.1 dataset page:
   https://physionet.org/content/mimiciv/3.1/
4. Download the tables from PhysioNet (for example via the web UI or ``wget``
   with ``--user <username> --ask-password`` against
   ``https://physionet.org/files/mimiciv/3.1/``) preserving the
   ``hosp/*.csv.gz``
   and ``icu/icustays.csv.gz`` paths, then pass that root directory to
   ``--mimic_dir``.

Derived from the MIMIC-IV Clinical Database Demo v2.2 (Johnson et al.,
PhysioNet, https://physionet.org/content/mimic-iv-demo/2.2/), licensed under the
Open Data Commons Attribution License (ODC-By v1.0).
"""

from __future__ import annotations

import pathlib
from urllib import request

from absl import logging

_BASE_URL = 'https://physionet.org/files/mimic-iv-demo/2.2'
_OUTPUT_DIR = pathlib.Path(__file__).parent / 'mimic'

_TABLES = (
    'hosp/admissions.csv.gz',
    'hosp/patients.csv.gz',
    'hosp/drgcodes.csv.gz',
    'hosp/procedures_icd.csv.gz',
    'hosp/diagnoses_icd.csv.gz',
    'hosp/prescriptions.csv.gz',
    'hosp/microbiologyevents.csv.gz',
    'hosp/labevents.csv.gz',
    'icu/icustays.csv.gz',
)


def main() -> None:
  logging.set_verbosity(logging.INFO)
  for rel_path in _TABLES:
    dest = _OUTPUT_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    request.urlretrieve(f'{_BASE_URL}/{rel_path}', dest)
  logging.info('Downloaded %d MIMIC-IV tables to %s', len(_TABLES), _OUTPUT_DIR)


if __name__ == '__main__':
  main()
